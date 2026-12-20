"""Client receipts kept in the same checkpoint as the turn, including interrupts.

The active receipt points at the graph's own output. Materialize that output when
the next input replaces it. No post-run checkpoint write can consume an interrupt
or leave a gap between graph completion and receipt persistence.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any
from uuid import uuid4

from finance_context_agent.session import (
    interrupts_of,
    message_completion,
    next_nodes,
    render_completion,
)

# Per dialogue, within the lifetime of its checkpoints. Never treat an evicted
# key as fresh. Once even the digest budget is full, require a new dialogue.
MAX_ANSWERS = 32
MAX_KEYS = 512


class ReplayError(Exception):
    def __init__(self, code: str, status: int = 409):
        self.status = status
        self.code = code


def fingerprint(messages: list, job_id: str | None) -> str:
    # Include inline file data and file references, exclude delivery options (SSE).
    content = json.dumps([messages, job_id], sort_keys=True, separators=(",", ":"))
    return sha256(content.encode()).hexdigest()


def _books(values: dict) -> list[str]:
    jobs = {values.get("job_id")}
    jobs.update(c.get("job_id") for c in values.get("citations") or [])
    if "list_books" in (values.get("steps") or []):
        jobs.update((values.get("memory") or {}).get("book_refs", {}).values())
    return sorted(j for j in jobs if j)


def completion(snapshot: Any, chat_id: str) -> dict:
    values = snapshot.values or {}
    result = render_completion(snapshot, thread_id=chat_id)
    result["citations"] = list(values.get("citations") or [])
    state = values.get("replay") or {}
    if key := state.get("active"):
        record = state["records"][key]
        result.update(id=record["id"], created=record["created"])
    return result


def _archive(snapshot: Any, chat_id: str, state: dict, analysis: dict) -> None:
    key = state.pop("active", None)
    if not key:
        return
    values = snapshot.values
    record = state["records"][key]
    record["jobs"] = sorted(set(record["jobs"]).union(_books(values)))
    result = completion(snapshot, chat_id)
    retryable = {"v2:operation_pending", "v2:operation_unavailable"}
    target = state.pop("poll_target", None) or analysis.get("target") or analysis.get("origin_key")
    if retryable.intersection(result["gaps"]) and target:
        record.update(target=target, thread_id=chat_id)
    else:
        record["answer"] = result


def settle(state: dict, origin: str, final: dict) -> dict:
    """An unrelated turn can finish a previously accepted analysis while draining the queue."""
    records = dict(state.get("records", {}))
    for key, record in records.items():
        if key == state.get("active") or record.get("target") != origin:
            continue
        answer = message_completion(
            final["draft"], thread_id=record["thread_id"], gaps=final["gaps"]
        )
        answer.update(
            id=record["id"],
            created=record["created"],
            citations=final["citations"],
            satisfactory=final["satisfactory"],
        )
        records[key] = {**record, "answer": answer}
        del records[key]["target"]
    return {**state, "records": records}


def _reserve(state: dict) -> None:
    records = state.setdefault("records", {})
    expired = state.setdefault("expired", [])
    if len(records) + len(expired) >= MAX_KEYS:
        raise ReplayError("idempotency_history_full")
    if len(records) >= MAX_ANSWERS:
        # Preserve live operations. Redis object iteration order is not an age.
        done = [k for k, r in records.items() if "answer" in r]
        if not done:
            raise ReplayError("idempotency_history_full")
        oldest = min(done, key=lambda k: records[k]["sequence"])
        del records[oldest]
        expired.append(oldest)


@dataclass
class Replay:
    state: dict
    key: str = ""
    answer: dict | None = None
    poll: bool = False
    continuing: bool = False
    uploads: list | None = None

    @property
    def repeated(self) -> bool:
        return bool(self.answer or self.poll or self.continuing or self.uploads)

    def required_jobs(self, snapshot: Any) -> set[str]:
        jobs = set(self.record["jobs"]) if self.repeated else set()
        # A derived chat may repeat an interrupt verbatim, even without a client key.
        # The proposed clarification itself can contain registry-only book titles.
        if not self.answer and (next_nodes(snapshot) or interrupts_of(snapshot)):
            jobs.update(_books(snapshot.values or {}))
        return jobs

    @property
    def record(self) -> dict:
        return self.state["records"][self.key]

    def intake_response(self, result: dict) -> dict:
        self.state.pop("active", None)
        self.record.pop("uploads", None)
        self.record["answer"] = result
        return self.state


def begin(
    snapshot: Any,
    chat_id: str,
    keys: list[str],
    digest: str,
    job_id: str | None,
) -> Replay:
    """Called under the authenticated dialogue lock, before intake or model calls."""
    if len(keys) > 1 or (keys and (not keys[0].strip() or "," in keys[0])):
        raise ReplayError("invalid_idempotency_key", 400)
    key = sha256(keys[0].strip().encode()).hexdigest() if keys else ""
    values = snapshot.values or {}
    state = deepcopy(values.get("replay") or {})
    active = state.get("active", "")
    analysis = (values.get("memory") or {}).get("fas_v2") or {}
    running = bool(next_nodes(snapshot)) and not interrupts_of(snapshot)
    if not running:
        _archive(snapshot, chat_id, state, analysis)
    # Before receipts, only the most recent keyed turn left an identifiable
    # digest. Its request (notably attachments) cannot be verified retroactively.
    old = values.get("turn_id") or ""
    if not state and len(old) == 64:
        state["expired"] = [old]
    if key and key in state.get("expired", []):
        raise ReplayError("idempotency_result_expired")
    replay = Replay(state, key)
    if key and key in state.get("records", {}):
        record = replay.record
        if record["fingerprint"] != digest:
            raise ReplayError("idempotency_conflict")
        if "answer" in record:
            replay.answer = record["answer"]
            return replay
        if "uploads" in record:
            if next_nodes(snapshot):
                raise ReplayError("pending_request_unavailable")
            replay.uploads = record["uploads"]
            return replay
        if running and active == key:
            replay.continuing = True
            return replay
        if "target" in record:
            target = record["target"]
            live = {analysis.get("origin_key"), *analysis.get("parked", {})}
            live.update(entry["key"] for entry in analysis.get("queue", []))
            if next_nodes(snapshot) or not target or target not in live:
                raise ReplayError("pending_request_unavailable")
            replay.poll = True
            state["poll_target"] = record.pop("target")
            state["active"] = key
            return replay
        raise ReplayError("unfinished_request")
    if running:
        if active or key:
            raise ReplayError("unfinished_turn_retry_previous_question")
        return replay
    if key:
        _reserve(state)
        book = job_id or values.get("job_id")
        state["active"] = key
        state["records"][key] = {
            "sequence": len(state["records"]) + len(state["expired"]),
            "fingerprint": digest,
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time.time()),
            "jobs": [book] if book else [],
        }
    return replay
