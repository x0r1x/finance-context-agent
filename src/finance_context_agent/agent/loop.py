"""Internal, read-only analytical turn. The caller supplies an authorized fixed catalogue."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from finance_context_agent.agent.adapters.analyst import (
    Message,
    Model,
    assistant,
    conversation,
    encode,
    selection_context,
    visible,
)
from finance_context_agent.agent.adapters.intent import RETRY, Selection, binding_tool
from finance_context_agent.agent.adapters.tool_schema import provider_tools, retry_options
from finance_context_agent.agent.domain import Reply, Request
from finance_context_agent.agent.memory.checkpoint import FALLBACK, ScenarioMemory
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.memory.scenario import Conflict, State
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.tools.operations import (
    Calculate,
    Finish,
    Rank,
    Read,
    Stop,
    execute,
    parse,
)
from finance_context_agent.agent.tools.progress import observation
from finance_context_agent.agent.verify.obligations import (
    QuestionMismatch,
    check_display,
    slice_gap,
)
from finance_context_agent.agent.verify.question import (
    direct_positions,
    literal_scope,
    missing_quotes,
)


@dataclass(frozen=True)
class ToolEvent:
    """Optional local telemetry, without account data, raw values or model prose."""

    name: str
    version: int
    arguments_digest: str
    result_digest: str
    took_ms: int


@dataclass
class Trace:
    intent_calls: int = 0
    model_calls: int = 0
    model_ms: int = 0
    events: list[ToolEvent] = field(default_factory=list)
    outcome: str = ""
    request_coverage: str = "unassessed"


def _digest(data: Any) -> str:
    return hashlib.sha256(encode(data).encode()).hexdigest()


def _elapsed(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


class _Progress:
    """Changing a call ID, order of arguments or unsupported text is not progress."""

    def __init__(self) -> None:
        self.found: set[str] = set()
        self.since_change: set[str] = set()

    def stalled(self, results: list[Message]) -> bool:
        # Use stable fact and calculation handles. Discard arbitrary draft values
        # and changing error strings so noise cannot keep a failed search alive.
        signals: set[str] = set()
        for result in results:
            if "error" in result:
                error = re.sub(r"^c[0-9]+: ", "", result["error"])
                if error.startswith("invalid arguments "):
                    error = error.rsplit("(", 1)[-1]
                signals.add("invalid:" + error)
            elif "problems" in result:
                signals.add(_digest(("review", sorted(
                    (d["key"], bool(d["binding"]), bool(d["value"]), bool(d["coverage"]))
                    for d in result["problems"]
                ))))
                signals.update(f"checked:{key}" for key in result["checked"])
            elif "rows" in result:
                # An empty result for a different query is an alternative checked.
                if "available_sheets" in result:
                    signals.add("unknown sheet")
                else:
                    signals.add(_digest(("search", result["terms"], result["sheet"])))
                for row in result["rows"]:
                    identities = sorted(
                        (p["position_id"], p["binding_id"]) for p in row.get("positions", ())
                    )
                    signals.add(_digest(("row", row.get("sheet"), row["row_key"], identities)))
            elif "observation" in result:
                signals.add(_digest(result["observation"]))
            elif "requirements" in result:
                signals.add(_digest(("selection", result["requirements"])))
            elif "planned" in result:
                signals.add(_digest(("plan", result["bindings"])))
            else:
                signals.add("overview")
        signature = _digest(sorted(signals))
        if signals - self.found:
            self.found.update(signals)
            self.since_change.clear()
        elif signature in self.since_change:
            return True
        self.since_change.add(signature)
        return False


def _incomplete(run: Investigation) -> bool:
    if run.plan is None:
        return False
    direct = direct_positions(run.plan)
    return bool(
        run.request.requirements and missing_quotes(run.request.question, run.plan)
        or len(direct) == len(run.plan.claims)
        and literal_scope(run.request.question).incomplete(direct)
    )


def _requirements(request: Request) -> list[Message]:
    return [visible(r.model_dump(mode="json")) for r in request.requirements]


async def _step(
    run: Investigation, call: Message, single: bool, trace: Trace | None,
    selection: Selection | None,
) -> tuple[Message, str | None]:
    start = time.monotonic()
    name = call["name"]
    outcome = None
    arguments = call.get("arguments")
    tool = None
    try:
        if call.get("error"):
            raise ValueError("invalid tool arguments")
        if not single and name in {
            "bind_question", "plan_claims", "revise_claims", "finish", "stop",
        }:
            raise ValueError("call planning, finish or stop in a separate message")
        if selection and name == "bind_question":
            candidate = selection.propose(arguments, run.accepted, observations=len(run.sources))
            changed = candidate != run.request
            if changed:
                run.reselect(candidate)
            result = {"requirements": _requirements(run.request),
                      "excluded_rows": run.request.excluded_rows, "plan_reset": changed}
        else:
            if (selection and not run.request.requirements
                    and name in {"plan_claims", "revise_claims", "finish"}):
                raise ValueError("bind_question required before planning")
            tool = parse(name, arguments)
            arguments = tool.model_dump(mode="json")
            result = await execute(run, tool)
            if isinstance(tool, Finish) and not result["problems"]:
                if selection and _incomplete(run):
                    result["error"] = "incomplete selection or missing part of the question"
                else:
                    outcome = "claims_verified"
            if isinstance(tool, Stop):
                outcome = tool.reason
    except ValidationError:
        result = {"error": "invalid or duplicate references"}
    except ValueError as exc:
        result = {"error": str(exc)}
    retry_options(run, name, result)
    if (selection and name in {"bind_question", "plan_claims", "revise_claims", "finish"}
            and ("error" in result or result.get("problems"))):
        result["retry"] = RETRY
    if trace is not None:
        trace.events.append(ToolEvent(
            name, run.version.number, _digest(arguments), _digest(result), _elapsed(start),
        ))
    if "error" not in result:
        if isinstance(tool, Read | Rank | Calculate):
            result["_progress"] = {"observation": observation(run, tool, result)}
        elif "planned" in result and run.plan:
            result["_progress"] = {
                "planned": True,
                "bindings": sorted(
                    (c.key, c.left, c.operation, c.right, c.cross_period, c.require_full_scope)
                    for c in run.plan.claims
                ),
            }
    return result, outcome


async def _investigate(
    run: Investigation, model: Model, messages: list[Message], trace: Trace | None,
    selection: Selection | None,
) -> str:
    tools = provider_tools()
    if selection:
        tools.append(binding_tool())
    progress = _Progress()
    while True:
        # Check the lease and current permission again before exposing more data.
        await run.turn.history()
        start = time.monotonic()
        if trace is not None:
            trace.model_calls += 1
        try:
            reply = await model.complete(messages=list(messages), tools=tools)
        finally:
            if trace is not None:
                trace.model_ms += _elapsed(start)
        calls = reply.get("tool_calls") or []
        # Withdraw disputed values even when another argument or call makes
        # the entire message invalid. Only a valid finish may grant acceptance.
        for call in calls:
            if call.get("name") == "finish":
                run.withdraw(call.get("arguments"))
        if not calls or len({c["id"] for c in calls}) != len(calls):
            if progress.stalled([{"error": "invalid message"}]):
                return "no_progress"
            messages.append({
                "role": "user",
                "content": "Используй инструменты с уникальными id. Для отказа вызови stop.",
            })
            continue
        messages.append(assistant(calls))
        results = []
        for call in calls:
            result, outcome = await _step(run, call, len(calls) == 1, trace, selection)
            if outcome is not None:
                return outcome
            results.append(result.pop("_progress", result))
            messages.append({
                "role": "tool", "tool_call_id": call["id"], "content": encode(result),
            })
        if progress.stalled(results):
            return "no_progress"


def _fallback(request: Request, book: Book, state: State, reason: str) -> Reply:
    # The older positions checkpoint cannot validate locator-specific receipts.
    if hasattr(Journal, "check_previous") or (
        book.publication and book.publication.schema_version != "positions-1"
    ):
        if gap := slice_gap(request, book=book, state=state):
            return gap
    return Reply(text=FALLBACK[reason], gaps=(reason,))


async def run_analysis(
    memory: ScenarioMemory, request: Request, book: Book, model: Model, *,
    trace: Trace | None = None, intent_model: Model | None = None,
) -> Turn:
    """Run outside any existing chat lease, after opening a pinned publication.

    Transport errors and cancellation propagate. Retrying the same request retrieves
    the committed turn without asking the model. Pinned evidence is revalidated.
    For free questions use run_question. The lower-level protocol also accepts
    existing caller-bound contracts and unassessed research proposals.
    """
    if request.action is not None:
        raise Conflict("analysis requires a read-only request")
    async with memory.analysis_turn() as turn:
        journal = await turn.history()
        if intent_model is not None:
            if request.requirements or request.excluded_rows or request.unresolved_conditions:
                raise Conflict("cannot replace caller-supplied requirements")
            # Recover the exact contract sealed at publication. Never reuse
            # a free, unassessed amount as a checked answer after a restart.
            existing = next((t for t in journal.turns if t.request.key == request.key), None)
            if existing:
                if existing.verification and not existing.request.requirements:
                    raise Conflict("prior analysis had no question contract")
                request = request.model_copy(update={
                    "requirements": existing.request.requirements,
                    "excluded_rows": existing.request.excluded_rows,
                })
        if previous := journal.find(request):
            if previous.status != "committed":
                raise Conflict("cancelled request")
            if previous.verification:
                if previous.verification.plan.origin.publication != book.publication:
                    raise Conflict("wrong publication for replay")
            elif previous.reply.gaps == ("unconfirmed_in_slice",):
                before = Journal(turns=journal.turns[:request.expected_revision])
                turn.check_catalogue(book)
                if previous.reply != slice_gap(request, book=book, state=before.restore()):
                    raise Conflict("unconfirmed slice changed")
            elif not any(
                previous.reply == Reply(text=text, gaps=(code,))
                for code, text in FALLBACK.items()
            ):
                raise Conflict("not an analytical receipt")
            try:
                await turn.check_replay(previous, book)
                # Also protect readers of earlier journals. Their historical
                # rendering is retained, never upgraded to a new confirmation.
                if previous.verification and previous.question_check != "withdrawn":
                    before = Journal(turns=journal.turns[:request.expected_revision])
                    prior, _ = selection_context(before)
                    check_display(request, previous.verification.plan, prior, replay=True)
            except QuestionMismatch:
                if trace is not None:
                    trace.outcome = "ambiguous"
                    trace.request_coverage = "unresolved"
                return previous.model_copy(update={
                    "reply": Reply(text=FALLBACK["ambiguous"], gaps=("unconfirmed_request",)),
                    "verification": None, "question_check": "withdrawn",
                })
            if trace is not None:
                trace.outcome = "replayed"
                trace.request_coverage = previous.request_coverage
            return previous.for_replay()
        state, _ = selection_context(journal)
        state.check_parent(request)
        selected = state.version(state.viewed)
        if book.publication is None or book.publication != selected.publication:
            raise Conflict("wrong or unbound publication")
        turn.check_catalogue(book)
        run = Investigation(turn, request, book, selected, state=state)
        messages = conversation(journal, selected, request.question)
        selection = None
        if intent_model is not None:
            turn.origin(request, selected)
            selection = Selection(journal, selected, book, request)
            start = time.monotonic()
            if trace is not None:
                trace.intent_calls += 1
                trace.model_calls += 1
            try:
                ready = await selection.start(intent_model, journal, selected, messages)
            finally:
                if trace is not None:
                    trace.model_ms += _elapsed(start)
            await turn.history()
            if not ready:
                if trace is not None:
                    trace.outcome = "ambiguous"
                return await turn.commit(request, _fallback(request, book, state, "ambiguous"))
            run.reselect(selection.request)
        if run.request.requirements:
            label = ("Начальная привязка результатов" if selection
                     else "Обязательные результаты запроса")
            messages[0]["content"] += "\n" + label + " " + encode(_requirements(run.request))
        if run.request.excluded_rows or run.request.unresolved_conditions:
            messages[0]["content"] += "\nОграничения запроса " + encode({
                "excluded_rows": run.request.excluded_rows,
                "unresolved_conditions": run.request.unresolved_conditions,
            })
        reason = await _investigate(run, model, messages, trace, selection)
        if reason != "claims_verified":
            run.retain_partial()
        request = run.request
        if selection:
            if not request.requirements and reason != "no_progress":
                reason = "ambiguous"
            turn._seal_question(run.original, request)
        if run.plan is not None and run.accepted and not run.disputed:
            if reason == "claims_verified" and _incomplete(run):
                # Preserve the proven part under the ordinary partial-answer
                # contract. A valid computation is not a separate quotation.
                reason = "insufficient_data"
            if reason != "claims_verified":
                run.plan = run.plan.model_copy(update={"stopped": reason})
            # Verify once more at the write boundary. The committed text and citations
            # come from checked fields, never from the model's message.
            saved = await turn.commit_verified(
                request, plan=run.plan, book=book, citations=run.citations,
                calculations=tuple(run.calculations.values()), drafts=run.submission,
            )
        else:
            saved = await turn.commit(request, _fallback(request, book, state, reason))
        if trace is not None:
            trace.outcome = reason
            trace.request_coverage = saved.request_coverage
        return saved


async def run_question(
    memory: ScenarioMemory, request: Request, book: Book, model: Model, *,
    trace: Trace | None = None, interpreter: Model | None = None,
) -> Turn:
    """Ask about a supplied slice. Interpret free text in a separate model context."""
    return await run_analysis(
        memory, request, book, model, trace=trace,
        intent_model=interpreter if interpreter is not None else model,
    )
