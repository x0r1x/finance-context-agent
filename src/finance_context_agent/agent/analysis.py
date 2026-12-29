"""Bind an internal calculation to the authorized, displayed scenario of one turn."""

from collections.abc import Mapping

from finance_context_agent.agent.domain import Calculation, Evidence, Request
from finance_context_agent.agent.memory.checkpoint import AnalysisTurn, ScenarioMemory
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, read_rows
from finance_context_agent.agent.tools.calculate import calculate


async def calculate_for_turn(
    memory: ScenarioMemory | AnalysisTurn,
    request: Request,
    book: Book,
    *,
    version: int,
    expression: str,
    positions: Mapping[str, tuple[str, str]],
    execution_id: str,
    method_version: str,
    expected_periods: Mapping[str, str] | None = None,
) -> Calculation:
    """Resolve (row_key, period) references. No caller-supplied values enter arithmetic.

    Pass the result to ScenarioMemory.commit_verified with the independent plan
    and draft. A raw Reply.calculations record alone does not certify any statement.
    """
    journal = await memory.history()
    if journal.pending or request.action is not None or journal.find(request):
        raise Conflict("expected a new read-only turn")
    state = journal.restore()
    state.check_parent(request)
    selected = state.version(state.viewed)
    if version != selected.number or book.publication != selected.publication:
        raise Conflict("wrong scenario or publication")
    bindings: dict[str, Evidence] = {}
    for name, position in positions.items():
        if not isinstance(position, tuple) or len(position) != 2:
            raise ValueError("expected a row key and period")
        row_key, period = position
        point = read_rows(book, selected, (row_key,), (period,))
        if len(point.evidence) != 1:
            raise ValueError("unconfirmed operand")
        bindings[name] = point.evidence[0]
    result = calculate(
        expression, bindings, execution_id=execution_id, method_version=method_version,
        expected_periods=expected_periods,
    )
    return result.model_copy(update={"origin": memory.origin(request, selected)})
