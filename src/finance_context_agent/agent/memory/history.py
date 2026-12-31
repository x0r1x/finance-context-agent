"""One checkpoint value for server-observed history, deltas and turn receipts."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from finance_context_agent.agent.domain import Amend, Fact, Open, Record, Reply, Request, fact_index
from finance_context_agent.agent.memory.scenario import Conflict, State
from finance_context_agent.agent.positions.schema import Position as PublishedPosition
from finance_context_agent.agent.verify.claims import Report
from finance_context_agent.agent.verify.obligations import Coverage, coverage
from finance_context_agent.agent.verify.rendering import render, upgrade_ranked_reply
from finance_context_agent.request_id import current_request_id


class Turn(Record):
    request: Request
    job_id: str | None
    request_id: str | None = None
    reply: Reply
    verification: Report | None = None
    root: tuple[Fact, ...] = ()
    status: Literal["committed", "cancelled"] = "committed"
    delivery: Literal["unknown", "confirmed"] = "unknown"
    root_positions: tuple[PublishedPosition, ...] = ()

    @property
    def request_coverage(self) -> Coverage:
        return coverage(self.request, self.verification)


class Pending(Record):
    request: Request
    preview: tuple[Fact, ...] = ()
    root_positions: tuple[PublishedPosition, ...] = ()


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
            if (report and turn.request.requirements
                    and "excluded_rows" not in turn.request.model_fields_set
                    and turn.reply == render(report)):
                turn = turn.model_copy(update={"reply": render(report, request=turn.request)})
            if report and getattr(report.plan, "rankings", ()):
                reply = upgrade_ranked_reply(report, turn.request, turn.reply)
                turn = turn.model_copy(update={"reply": reply})
            turns.append(turn)
        return journal.model_copy(update={"turns": tuple(turns)})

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
            if report := turn.verification:
                origin = report.plan.origin
                if (action is not None or turn.status != "committed"
                        or origin.request_key != request.key
                        or origin.publication.job_id != turn.job_id):
                    raise ValueError("wrong verified turn")
                version = state.version(state.viewed)
                report.validate_saved(version)
                for ranking in getattr(report.plan, "rankings", ()):
                    ranking.check(version)
                if render(report, request=request) != turn.reply:
                    raise ValueError("verified reply changed")
            if turn.status == "cancelled":
                state.check_parent(request)
                state.revision += 1
            else:
                state.advance(request, turn.reply, turn.root)
        if self.pending:
            if (
                not isinstance(self.pending.request.action, Open)
                or self.pending.request.key in keys
            ):
                raise Conflict("invalid publication reservation")
            state.check_parent(self.pending.request)
            if self.pending.preview:
                fact_index(self.pending.request.action.publication, self.pending.preview)
        return state

    def append(self, turn: Turn, proposed: tuple[Fact, ...] | None = None) -> Journal:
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
