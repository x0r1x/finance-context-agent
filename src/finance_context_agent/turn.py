"""Fields a new user turn overwrites. Book passport, axes and citations stay."""

from __future__ import annotations

from typing import Any

from finance_context_agent.settings import Settings, field_default


def new_turn_input(question: str, job_id: str | None = None) -> dict[str, Any]:
    """Start a turn. Dialog messages and the open book stay; this turn's proof does not."""
    payload: dict[str, Any] = {
        "question": question,
        "turn_messages": [],
        "pending_tools": [],
        "evidence": [],
        "calculations": [],
        "brief_values": [],
        "steps": [],
        "draft": "",
        "citations": [],
        "gaps": [],
        "satisfactory": False,
        "nudged": False,
        "nudge_now": False,
        "summary_nudged": False,
        "outside": False,
    }
    if job_id:
        payload["job_id"] = job_id
    return payload


def run_config(thread_id: str, settings: Settings | None = None) -> dict[str, Any]:
    limit = settings.recursion_limit if settings is not None else field_default("recursion_limit")
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": limit}
