"""One checkpoint value for server-observed history, deltas and turn receipts."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

import finance_context_agent.agent.verify.obligations as obligations
from finance_context_agent.agent.domain import Amend, Fact, Open, Record, Reply, Request
from finance_context_agent.agent.memory.scenario import Conflict, State
from finance_context_agent.agent.verify.claims import Report
from finance_context_agent.agent.verify.obligations import Coverage, coverage
from finance_context_agent.agent.verify.rendering import render
from finance_context_agent.request_id import current_request_id


class Turn(Record):
    request: Request
    job_id: str | None
    request_id: str | None = None
    question_check: Literal["current", "withdrawn"] = "current"
    reply: Reply
    verification: Report | None = None
    root: tuple[Fact, ...] = ()
    status: Literal["committed", "cancelled"] = "committed"
    delivery: Literal["unknown", "confirmed"] = "unknown"

    @property
    def request_coverage(self) -> Coverage:
        if self.question_check == "withdrawn":
            return "unresolved"
        status = coverage(self.request, self.verification)
        if status == "contract_met" and "ambiguous_ranking" in self.reply.gaps:
            return "partial"
        return status

    def for_replay(self) -> Turn:
        """The journal retains the evidence, but the caller must not receive a stale answer."""
        if self.question_check == "withdrawn":
            return self.model_copy(update={"verification": None})
        return self


_WITHDRAWN = Reply(
    text="Прежний ответ не подтверждает условия вопроса. Задайте вопрос заново.",
    gaps=("unconfirmed_request",),
)


def _withdraw(turn: Turn) -> bool:
    if turn.verification is not None and turn.request.requirements:
        try:
            obligations.check_plan(turn.request, turn.verification.plan, final=True)
        except obligations.QuestionMismatch:
            return True
    return False


class Pending(Record):
    request: Request
    preview: tuple[Fact, ...] = ()


class Journal(Record):
    format_version: Literal[1] = 1
    turns: tuple[Turn, ...] = ()
    pending: Pending | None = None

    @classmethod
    def read(cls, raw: str | None) -> Journal:
        # PR 1a checkpoints have no ledger. Malformed records must not silently reset it.
        if raw is None:
            return cls()
        journal = cls.model_validate_json(raw)
        if not {"format_version", "turns"} <= journal.model_fields_set:
            raise ValueError("incomplete journal")
        # Older keyed requests had no way to pin the intended metric. Keep
        # their evidence, but never replay the old amount as an unqualified
        # answer. Only upgrade an exact rendering of the original report.
        turns = []
        for turn in journal.turns:
            report = turn.verification
            if turn.question_check == "withdrawn":
                turns.append(turn)
                continue
            if (report and "question_check" not in turn.model_fields_set
                    and turn.reply == render(report) and _withdraw(turn)):
                # Keep the complete report which exactly reproduced the original text.
                # No rewrite of the source checkpoint, substitution of facts or recalculation.
                turns.append(turn.model_copy(update={
                    "question_check": "withdrawn", "reply": _WITHDRAWN,
                }))
                continue
            if (report and turn.request.requirements
                    and "excluded_rows" not in turn.request.model_fields_set
                    and turn.reply == render(report)):
                turn = turn.model_copy(update={"reply": render(report, request=turn.request)})
            turns.append(turn)
        updated = journal.model_copy(update={"turns": tuple(turns)})
        if any(new.question_check != old.question_check
               for old, new in zip(journal.turns, turns, strict=True)):
            # Validate the unmodified evidence against the original version
            # before exposing even a withdrawn receipt to a caller.
            updated.restore()
        return updated

    def find(self, request: Request) -> Turn | None:
        for turn in self.turns:
            if turn.request.key == request.key:
                if turn.request != request:
                    raise Conflict("intent reused with different parameters")
                return turn
        return None

    def restore(self) -> State:
        state = State()
        keys = set()
        for turn in self.turns:
            request = turn.request
            if request.key in keys:
                raise Conflict("repeated key in history")
            keys.add(request.key)
            action = request.action
            if isinstance(action, Open) and action.publication.job_id != turn.job_id:
                raise ValueError("wrong book in history")
            if turn.question_check == "withdrawn" and (
                turn.reply != _WITHDRAWN or not _withdraw(turn)
            ):
                raise ValueError("invalid withdrawn receipt")
            if report := turn.verification:
                origin = report.plan.origin
                if (action is not None or turn.status != "committed"
                        or origin.request_key != request.key
                        or origin.publication.job_id != turn.job_id):
                    raise ValueError("wrong verified turn")
                report.validate_saved(state.version(state.viewed))
                if (turn.question_check != "withdrawn"
                        and render(report, request=request) != turn.reply):
                    raise ValueError("verified reply changed")
            if turn.status == "cancelled":
                state.check_parent(request)
                state.revision += 1
            else:
                state.advance(request, turn.reply, turn.root)
                if turn.question_check == "withdrawn":
                    # Neither the rejected selection nor an older display may be reused.
                    state.display = state.displayed_at = None
        if self.pending:
            if (
                not isinstance(self.pending.request.action, Open)
                or self.pending.request.key in keys
            ):
                raise Conflict("invalid publication reservation")
            state.check_parent(self.pending.request)
        return state

    def append(self, turn: Turn, proposed: tuple[Fact, ...] | None = None) -> Journal:
        if turn.question_check != "current":
            raise Conflict("cannot publish a withdrawn answer")
        if self.pending and self.pending.request != turn.request:
            raise Conflict("publication change pending")
        updated = Journal(turns=(*self.turns, turn))
        state = updated.restore()
        if isinstance(turn.request.action, Amend) and proposed != state.current.facts:
            raise ValueError("proposed snapshot differs from applying all changes")
        return updated


def record_reply(
    raw: str | None, *, question: str, job_id: str | None, text: str, gaps: list[str],
) -> str:
    """Record a completed intake/status turn. No command is inferred from free text."""
    journal = Journal.read(raw)
    state = journal.restore()
    request = Request(
        key=uuid4().hex, expected_revision=state.revision, parent=state.active, question=question,
    )
    turn = Turn(
        request=request, request_id=current_request_id(), job_id=job_id,
        reply=Reply(text=text, gaps=tuple(gaps)),
    )
    return journal.append(turn).model_dump_json()
