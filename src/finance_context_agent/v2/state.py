"""JSON-only LangGraph channels. Public session identity stays outside model arguments."""

from typing import Any, TypedDict


class State(TypedDict, total=False):
    schema_version: int
    compute_mode: str
    engine: str
    question: str
    task: dict
    job_id: str
    book_name: str
    pending_op: dict
    pending_view: dict
    memory: dict
    turn_id: str
    replay: dict
    call_ids: list[str]
    transcript: list[dict[str, Any]]
    facts: dict
    seen: list
    budget: int
    repairs: int
    call: dict
    outcome: str
    steps: list
    checked_clarification: bool
    deferred_ask: dict
    recovered_scope: dict
    last_direct_cell: dict | None
    user_question: str
    draft: str
    citations: list
    satisfactory: bool
    warnings: list
    gaps: list
    preceding_prompt: dict
    clarification: str
