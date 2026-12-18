"""A checkpointable FAS action. One network step, no polling loop or new id on a retry."""

from __future__ import annotations

import hashlib
import time
from copy import deepcopy
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from finance_context_agent.clients.fas import FasClient, FasError, FasPending

# A write with uncertain delivery must not be replayed forever. Configure a shorter
# bound than the upstream Idempotency-Key retention, or require explicit reconciliation.
REPLAY_WINDOW = 300


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    owner: str
    thread: str
    job: str
    body: dict[str, Any]
    created: float
    phase: Literal["submit", "operation", "result", "reconcile"] = "submit"
    op: str = ""
    op_kind: str = ""
    analysis: str = ""
    blocked_reason: str = ""
    selection: dict[str, Any] = Field(default_factory=dict)
    loads: list[str] = Field(default_factory=list)
    accepted_snapshot: dict[str, Any] = Field(default_factory=dict)


def safe_id(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 256 or value in (".", ".."):
        return ""
    if any(c in value for c in "/?#\\") or any(ord(c) < 32 for c in value):
        return ""
    return value


def ref(prefix: str, *parts: str) -> str:
    import json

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
        body = self.fas._json(response)
        if response.status_code != 202:
            return "", body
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
        if kind not in {"analysis", "book.load"} or (a.op_kind and a.op_kind != kind):
            raise FasError(502, "operation_kind_mismatch")
        a.op_kind = kind


async def step(a: Action, fas: FasClient) -> tuple[str, dict | None, str]:
    """Result is (state, report, reason). The caller saves the mutated action."""
    try:
        if a.phase == "reconcile":
            return "uncertain", None, a.blocked_reason or "submission_outcome_unknown"
        if a.phase == "submit":
            if not 0 <= time.time() - a.created <= REPLAY_WINDOW:
                return "uncertain", None, "submission_outcome_unknown"
            oid, body = await FasAdapter(fas).submit(a)
            if oid:
                a.phase, a.op, a.op_kind = "operation", oid, ""
                operation_info(a, body if isinstance(body, dict) else {})
                return "pending", None, "operation_accepted"
            if not isinstance(body, dict) or not safe_id(body.get("analysis_id")):
                return "uncertain", None, "unconfirmed_analysis"
            a.analysis = body["analysis_id"]
            return "ready", body, ""
        if a.phase == "operation":
            op = await fas.get_operation(a.owner, a.op)
            operation_info(a, op)
            status = op.get("status")
            if status in {"failed", "cancelled", "canceled", "expired"}:
                return "failed", None, f"operation_{status}"
            if status in {"running", "pending", "accepted", "queued", "cancelling"}:
                return "pending", None, "operation_running"
            if status != "succeeded":
                return "uncertain", None, "unconfirmed_operation_status"
            if a.op_kind == "book.load":
                if a.op in a.loads or len(a.loads) >= 2:
                    return "uncertain", None, "book_load_loop"
                a.loads.append(a.op)
                a.key = FasClient.ratios_after_load_key(a.key, a.op)
                a.phase, a.op, a.op_kind, a.created = "submit", "", "", time.time()
                return "pending", None, "book_ready_not_analysis"
            result = op.get("result")
            aid = safe_id(result.get("analysis_id")) if isinstance(result, dict) else ""
            if not aid:
                return "uncertain", None, "operation_without_analysis_id"
            a.phase, a.analysis = "result", aid
            return "pending", None, "analysis_result_ready"
        body = await fas.get_analysis(a.owner, a.job, a.analysis)
        if not isinstance(body, dict) or body.get("analysis_id") != a.analysis:
            return "uncertain", None, "analysis_identity_mismatch"
        return "ready", body, ""
    except FasError as exc:
        if exc.status in (401, 403):
            return "failed", None, "analysis_access_denied"
        if a.phase == "submit" and exc.status in (400, 404, 409, 422):
            return "failed", None, f"submission_rejected_{exc.status}"
        if exc.status == 404:
            return "uncertain", None, "saved_object_unavailable"
        if isinstance(exc, FasPending) or exc.unavailable or exc.status in (429, 503, 504):
            return "pending", None, "temporarily_unavailable"
        return "uncertain", None, exc.code or "unconfirmed_fas_response"


def scoped_memory(ctx: Any) -> dict:
    """Never reuse pending or evidence issued for another chat/owner/book."""
    scope = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id]
    m = ctx.state.get("fas_v2", {})
    if not isinstance(m, dict) or m.get("scope") != scope:
        return {"scope": scope, "reports": {}, "views": {}, "actions": {}}
    return deepcopy(m)
