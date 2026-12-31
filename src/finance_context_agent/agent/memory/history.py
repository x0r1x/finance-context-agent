"""One checkpoint value for server-observed history, deltas and turn receipts."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import Field

import finance_context_agent.agent.domain as domain
import finance_context_agent.agent.verify.obligations as obligations
from finance_context_agent.agent.domain import Amend, Fact, Open, Record, Reply, Request
from finance_context_agent.agent.memory.scenario import Conflict, State
from finance_context_agent.agent.verify.claims import Report
from finance_context_agent.agent.verify.obligations import Coverage, coverage
from finance_context_agent.agent.verify.question import validate_prior_roles
from finance_context_agent.agent.verify.rendering import render
from finance_context_agent.request_id import current_request_id


class Turn(Record):
    request: Request
    job_id: str | None
    request_id: str | None = None
    # Only an explicit, non-switching navigation can present an earlier list again.
    redisplay_of: str | None = Field(default=None, exclude_if=lambda key: key is None)
    question_check: Literal["current", "withdrawn", "checked_v2"] = "checked_v2"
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

# The original v1 writer preceded the publication and position adapters.
_V1_FIELDS = {
    "request", "job_id", "request_id", "question_check", "reply", "verification",
    "root", "status", "delivery",
}


def _withdraw(turn: Turn) -> bool:
    if turn.verification is not None and turn.request.requirements:
        try:
            obligations.check_plan(turn.request, turn.verification.plan, final=True)
        except obligations.QuestionMismatch:
            return True
    return False


def check_display(request: Request, report: Report, state: State, *, replay: bool = False) -> None:
    # The new selection protocol is installed together with its plan schema.
    # Older schemas reject its fields on parsing. A partial upgrade must fail closed.
    if "selection_check" in type(report.plan).model_fields:
        obligations.check_display(request, report.plan, state, replay=replay)


class Pending(Record):
    request: Request
    preview: tuple[Fact, ...] = ()


class Journal(Record):
    format_version: Literal[1, 2] = 2
    turns: tuple[Turn, ...] = ()
    # A checkpoint may acquire a new pending command without changing any
    # existing turn. Reconstruct the same boundary on that write path.
    legacy_turns: int = Field(
        default_factory=lambda data: sum(
            t.question_check != "checked_v2" for t in data["turns"]
        ), ge=0, strict=True,
    )
    pending: Pending | None = None

    def _check_layout(self) -> None:
        if self.format_version != 2 or self.legacy_turns > len(self.turns):
            raise ValueError("invalid journal generation")
        for i, turn in enumerate(self.turns):
            if (i >= self.legacy_turns) != (turn.question_check == "checked_v2"):
                raise ValueError("question verification generation changed")

    @classmethod
    def read(cls, raw: str | None) -> Journal:
        # PR 1a checkpoints have no ledger. Malformed records must not silently reset it.
        if raw is None:
            return cls()
        journal = cls.model_validate_json(raw)
        if not {"format_version", "turns"} <= journal.model_fields_set:
            raise ValueError("incomplete journal")
        marked = ["question_check" in t.model_fields_set for t in journal.turns]
        if journal.format_version == 2:
            if "legacy_turns" not in journal.model_fields_set or not all(marked):
                raise ValueError("incomplete journal generation")
            journal._check_layout()
            return journal
        # Both v1 writers serialized entire journals. A lone injected
        # marker is neither a pre-check receipt nor a v1 checked receipt.
        if ("legacy_turns" in journal.model_fields_set or len(set(marked)) > 1
                or (any(marked) and any(
                    t.question_check == "checked_v2" or not _V1_FIELDS <= t.model_fields_set
                    for t in journal.turns
                ))):
            raise ValueError("inconsistent legacy journal")
        # Older keyed requests had no way to pin the intended metric. Keep
        # their evidence, but never replay the old amount as an unqualified
        # answer. Only upgrade an exact rendering of the original report.
        turns = []
        for turn in journal.turns:
            report = turn.verification
            if turn.question_check == "withdrawn":
                turns.append(turn)
                continue
            if report and turn.reply == render(report) and _withdraw(turn):
                if "question_check" in turn.model_fields_set:
                    # All structural and source checks must still pass.
                    # v1 lacked the final independent-quote check. Retire
                    # a newly prohibited selection only if v1 allowed it.
                    try:
                        obligations.check_plan(turn.request, report.plan)
                    except obligations.QuestionMismatch:
                        validate_prior_roles(turn.request.question, report.plan)
                # Keep the complete report which exactly reproduced the original text.
                # No rewrite of the source checkpoint, substitution of facts or recalculation.
                turns.append(turn.model_copy(update={
                    "question_check": "withdrawn", "reply": _WITHDRAWN,
                }))
                continue
            if "question_check" not in turn.model_fields_set:
                turn = turn.model_copy(update={"question_check": "current"})
            if (report and turn.request.requirements
                    and "excluded_rows" not in turn.request.model_fields_set
                    and turn.reply == render(report)):
                turn = turn.model_copy(update={"reply": render(report, request=turn.request)})
            turns.append(turn)
        updated = cls(turns=tuple(turns), pending=journal.pending)
        # Validate the original sources, lineage, scopes and neighboring
        # turns before exposing any part of an upgraded journal.
        updated.restore()
        return updated

    def find(self, request: Request) -> Turn | None:
        for turn in self.turns:
            if turn.request.key == request.key:
                if turn.request != request:
                    raise Conflict("intent reused with different parameters")
                return turn
        return None

    def check_previous(self, turn: Turn) -> None:
        """Check a historical ordinal against the display as it was before that answer."""
        if (turn.verification and turn.question_check != "withdrawn"
                and "selection_check" in type(turn.verification.plan).model_fields):
            before = Journal(turns=self.turns[:turn.request.expected_revision])
            check_display(turn.request, turn.verification, before.restore(), replay=True)

    def presentation(self, key: str, request: Request) -> Turn:
        """Resolve a previously issued list, never a selection inferred from the current book."""
        action = request.action
        if not isinstance(action, domain.Navigate) or action.switch:
            raise Conflict("expected a non-switching view")
        source = next((t for t in self.turns if t.request.key == key), None)
        if (
            not source or not source.verification or source.question_check == "withdrawn"
            or not source.reply.display or source.status != "committed"
            or source.verification.plan.origin.version != action.target
            or source.request.expected_revision >= request.expected_revision
        ):
            raise Conflict("no verified display in this version")
        return source

    def restore(self, *, disputed: set[str] | None = None) -> State:
        self._check_layout()
        state = State()
        keys = set()
        rejected: set[str] = set()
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
                if turn.question_check != "withdrawn":
                    try:
                        check_display(request, report, state, replay=True)
                    except obligations.QuestionMismatch:
                        # Keep the original receipt and continue to validate its
                        # provenance and text. Never make it the current display.
                        if report.plan.selection_check is not None:
                            raise
                        rejected.add(request.key)
                if (action is not None or turn.status != "committed"
                        or origin.request_key != request.key
                        or origin.publication.job_id != turn.job_id):
                    raise ValueError("wrong verified turn")
                report.validate_saved(state.version(state.viewed))
                if (turn.question_check != "withdrawn"
                        and render(report, request=request) != turn.reply):
                    raise ValueError("verified reply changed")
            if turn.redisplay_of is not None:
                source = self.presentation(turn.redisplay_of, request)
                if (turn.status != "committed" or turn.job_id != source.job_id
                        or turn.reply != Reply(text="") or turn.redisplay_of in rejected):
                    raise Conflict("invalid redisplay receipt")
                state.advance(request, Reply(text="", display=source.reply.display), turn.root)
            elif turn.status == "cancelled":
                state.check_parent(request)
                state.revision += 1
            else:
                state.advance(request, turn.reply, turn.root)
                if turn.question_check == "withdrawn" or request.key in rejected:
                    # Neither the rejected selection nor an older display may be reused.
                    state.display = state.displayed_at = None
        if disputed is not None:
            disputed.update(rejected)
        if self.pending:
            if (
                not isinstance(self.pending.request.action, Open)
                or self.pending.request.key in keys
            ):
                raise Conflict("invalid publication reservation")
            state.check_parent(self.pending.request)
        return state

    def append(self, turn: Turn, proposed: tuple[Fact, ...] | None = None) -> Journal:
        if turn.question_check != "checked_v2":
            raise Conflict("cannot publish a withdrawn or legacy answer")
        if self.pending and self.pending.request != turn.request:
            raise Conflict("publication change pending")
        updated = Journal(turns=(*self.turns, turn))
        disputed: set[str] = set()
        state = updated.restore(disputed=disputed)
        if turn.request.key in disputed:
            raise Conflict("cannot publish a disputed receipt")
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
