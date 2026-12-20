"""A checkpointable FAS action. One network step, no polling loop or new id on a retry."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from finance_context_agent.clients.fas import FasClient, FasConnectFailed, FasError, FasPending


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # An old 'submit' checkpoint has no action_id and may already have sent a POST.
    action_id: str = ""
    send_token: str = ""
    fingerprint: str = ""
    retried: bool = False
    key: str
    owner: str
    thread: str
    job: str
    body: dict[str, Any]
    created: float
    phase: Literal["submit", "sending", "operation", "result", "reconcile"] = "submit"
    op: str = ""
    op_kind: str = ""
    analysis: str = ""
    blocked_reason: str = ""
    selection: dict[str, Any] = Field(default_factory=dict)
    loads: list[str] = Field(default_factory=list)
    load_receipts: list[dict] = Field(default_factory=list)
    accepted_snapshot: dict[str, Any] = Field(default_factory=dict)

    def body_digest(self) -> str:
        # FAS hashes the exact bytes serialized by FasClient._send.
        raw = json.dumps(self.body, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def receipt(self) -> dict:
        return {
            "key": self.key,
            "body": dict(self.body),
            "fingerprint": self.fingerprint,
            "op": self.op,
            "op_kind": self.op_kind,
            "accepted_snapshot": dict(self.accepted_snapshot),
        }


def safe_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256 or value in (".", ".."):
        return ""
    if any(c in value for c in "/?#\\") or any(ord(c) < 32 for c in value):
        return ""
    return value


def ref(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


class FasAdapter:
    """Keep headers, authentication, retry classification and timeouts in FasClient."""

    def __init__(self, fas: FasClient):
        self.fas = fas

    async def submit(self, a: Action):
        path = f"/v1/books/{quote(a.job, safe='')}/analyses"
        response = await self.fas._send(
            "POST",
            path,
            a.owner,
            time.monotonic() + self.fas._wait,
            key=a.key,
            json_body=a.body,
            retry=False,
        )
        if response.status_code != 202:
            return "", self.fas._json(response)
        body = self.fas._json(response) if response.content.strip() else {}
        op = body.get("id") if isinstance(body, dict) else None
        header = response.headers.get("operation-location") or response.headers.get("location", "")
        op_header = header.rstrip("/").rsplit("/", 1)[-1]
        if op_header and op and op != op_header:
            raise FasError(502, "operation_identity_mismatch")
        op = safe_id(op or op_header)
        if not op:
            raise FasPending(502, "accepted_without_operation_id")
        return op, body

    async def trace(self, owner: str, job: str, analysis: str, execution: str | None = None):
        path = f"/v1/books/{quote(job, safe='')}/analyses/{quote(analysis, safe='')}/traces"
        if execution is not None:
            path += "/" + quote(execution, safe="")
        return await self.fas._call("GET", path, owner, retry=False, pending_on_202=True)


def snapshot(report: dict) -> dict:
    versions = report.get("versions")
    versions = versions if isinstance(versions, dict) else {}
    return {
        k: v
        for k, v in {
            "build_key": report.get("build_key"),
            "state_seq": versions.get("state_seq"),
            "derive_key": versions.get("derive_key"),
            "builder_ref": report.get("builder_ref"),
        }.items()
        if v is not None
    }


def operation_info(a: Action, op: dict) -> None:
    if not isinstance(op, dict) or (op.get("id") and op["id"] != a.op):
        raise FasError(502, "operation_identity_mismatch")
    if op.get("job_id") and op["job_id"] != a.job:
        raise FasError(502, "operation_book_mismatch")
    kind = op.get("kind")
    if kind:
        if kind not in ("analysis", "book.load") or (a.op_kind and a.op_kind != kind):
            raise FasError(502, "operation_kind_mismatch")
        a.op_kind = kind


def reconcile(a: Action, reason: str, *, pending: bool = False) -> tuple[str, None, str]:
    a.phase, a.blocked_reason = "reconcile", reason
    return ("pending" if pending else "uncertain"), None, reason


def submission_error(a: Action, exc: FasError) -> tuple[str, None, str]:
    # Only a failed connection or an explicit admission refusal proves this attempt
    # did not start a job. The idempotency cache is neither durable nor queryable by key.
    refused = isinstance(exc, FasConnectFailed) or (
        exc.status == 429 and exc.code in ("rate_limited", "too_many_inflight")
    )
    if refused and not exc.maybe_sent:
        if a.retried:
            return "failed", None, "submission_not_started"
        a.phase, a.retried = "submit", True
        return "pending", None, "temporarily_unavailable"
    if exc.status == 409 and exc.code == "request_in_progress":
        return reconcile(a, "request_in_progress", pending=True)
    if isinstance(exc, FasPending) or exc.maybe_sent or exc.unavailable or exc.status >= 500:
        return reconcile(a, "temporarily_unavailable", pending=True)
    if exc.status in (401, 403):
        return "failed", None, "analysis_access_denied"
    if exc.status in (400, 404, 409, 422):
        return "failed", None, f"submission_rejected_{exc.status}"
    return reconcile(a, "submission_outcome_unknown")


def after_load(a: Action, result: Any) -> tuple[str, None, str]:
    if a.op in a.loads or len(a.loads) >= 2:
        return reconcile(a, "book_load_loop")
    if not isinstance(result, dict) or not safe_id(result.get("build_key")):
        return "uncertain", None, "book_load_snapshot_unknown"
    seq = result.get("state_seq")
    if (seq is not None and (type(seq) is not int or seq < 0)) or (
        result.get("derive_key") is not None and not safe_id(result["derive_key"])
    ):
        return "uncertain", None, "book_load_snapshot_unknown"
    fields = ("build_key", "derive_key", "state_seq")
    if any(
        result.get(k) is not None
        and k in a.accepted_snapshot
        and result[k] != a.accepted_snapshot[k]
        for k in fields
    ):
        return "uncertain", None, "book_load_snapshot_mismatch"
    a.loads.append(a.op)
    a.load_receipts.append(a.receipt())
    # A cold book gets its first pin from this load. Never replace a prior explicit pin.
    for field in fields:
        if result.get(field) is not None:
            a.accepted_snapshot.setdefault(field, result[field])
    a.body["build_key"] = a.accepted_snapshot["build_key"]
    if a.accepted_snapshot.get("state_seq") is not None:
        a.body["min_state_seq"] = a.accepted_snapshot["state_seq"]
    a.key = FasClient.ratios_after_load_key(a.key, a.op)
    a.phase, a.op, a.op_kind, a.created = "submit", "", "", time.time()
    a.retried, a.fingerprint = False, a.body_digest()
    return "pending", None, "book_ready_not_analysis"


async def step(
    a: Action, fas: FasClient, *, invocation_id: str = ""
) -> tuple[str, dict | None, str]:
    """Result is (state, report, reason). The caller saves the mutated action."""
    try:
        if a.phase == "reconcile":
            return "uncertain", None, a.blocked_reason or "submission_outcome_unknown"
        if a.phase == "submit":
            return "uncertain", None, "submission_checkpoint_required"
        if a.phase == "sending":
            if not invocation_id or a.send_token != invocation_id:
                return reconcile(a, "submission_outcome_unknown")
            a.send_token = ""
            if not a.action_id or a.fingerprint != a.body_digest():
                return reconcile(a, "submission_identity_mismatch")
            oid, body = await FasAdapter(fas).submit(a)
            if oid:
                a.op, a.op_kind = oid, ""
                operation_info(a, body if isinstance(body, dict) else {})
                a.phase = "operation"
                return "pending", None, "operation_accepted"
            if not isinstance(body, dict) or not safe_id(body.get("analysis_id")):
                return reconcile(a, "unconfirmed_analysis")
            a.phase, a.analysis = "result", body["analysis_id"]
            return "ready", body, ""
        if a.phase == "operation":
            if not safe_id(a.op):
                return reconcile(a, "accepted_without_operation_id")
            op = await fas.get_operation(a.owner, a.op)
            operation_info(a, op)
            status = op.get("status")
            if status in ("failed", "cancelled", "canceled", "expired"):
                error = op.get("error")
                code = safe_id(error.get("code")) if isinstance(error, dict) else ""
                return "failed", None, code or f"operation_{status}"
            if status in ("running", "pending", "accepted", "queued", "cancelling"):
                return "pending", None, "operation_running"
            if status != "succeeded":
                return "uncertain", None, "unconfirmed_operation_status"
            result = op.get("result")
            if a.op_kind == "book.load":
                return after_load(a, result)
            aid = safe_id(result.get("analysis_id")) if isinstance(result, dict) else ""
            if not aid:
                return "uncertain", None, "operation_without_analysis_id"
            a.phase, a.analysis = "result", aid
            return "pending", None, "analysis_result_ready"
        if not safe_id(a.analysis):
            return reconcile(a, "unconfirmed_analysis")
        body = await fas.get_analysis(a.owner, a.job, a.analysis)
        if not isinstance(body, dict) or body.get("analysis_id") != a.analysis:
            return "uncertain", None, "analysis_identity_mismatch"
        return "ready", body, ""
    except FasError as exc:
        if a.phase == "sending":
            return submission_error(a, exc)
        if exc.status in (401, 403):
            return "uncertain", None, "analysis_access_denied"
        if exc.status == 404:
            return "uncertain", None, "saved_object_unavailable"
        if isinstance(exc, FasPending) or exc.unavailable or exc.status in (429, 503, 504):
            return "pending", None, "temporarily_unavailable"
        return "uncertain", None, exc.code or "unconfirmed_fas_response"


def has_unfinished_analysis(memory: dict) -> bool:
    """Switching publications would discard both operation and deferred report IDs."""
    analysis = memory.get("fas_v2") or {}
    return bool(analysis.get("pending") or analysis.get("parked") or analysis.get("queue"))


def scoped_memory(ctx: Any) -> dict:
    """Never reuse pending or evidence issued for another chat/owner/book."""
    scope = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id]
    m = ctx.state.get("fas_v2", {})
    if not isinstance(m, dict) or m.get("scope") != scope:
        return {"scope": scope, "reports": {}, "views": {}, "actions": {}}
    return deepcopy(m)
