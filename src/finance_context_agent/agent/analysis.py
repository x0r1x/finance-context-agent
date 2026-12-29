"""Bind an internal calculation to the authorized, displayed scenario of one turn."""

from collections.abc import Mapping

from finance_context_agent.agent.domain import (
    Calculation,
    Evidence,
    FactKey,
    FactReference,
    Request,
    fact_index,
)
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
    positions: Mapping[str, FactKey],
    execution_id: str,
    method_version: str,
    expected_periods: Mapping[str, str] | None = None,
) -> Calculation:
    """Resolve full references, or the original key on a legacy controlled book.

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
    if selected.publication.key is not None:
        # The catalogue contains the raw values from the Open turn, even when a
        # subsequent edit changed the scenario. Never accept changed source data.
        published = fact_index(book.publication, (f for row in book.rows for f in row.facts))
        base = selected
        while not journal.turns[base.number - 1].root:
            base = state.version(base.parent)
        original = fact_index(selected.publication, base.facts)
        for position in positions.values():
            if not isinstance(position, FactReference):
                raise ValueError("explicit position and binding required")
            old, fresh = original.get(position), published.get(position)
            if (not old or not fresh or old.source != fresh.source
                    or old.value.as_tuple() != fresh.value.as_tuple()):
                raise ValueError("unconfirmed operand or changed original")
    bindings: dict[str, Evidence] = {}
    for name, position in positions.items():
        if isinstance(position, FactReference):
            point = read_rows(book, selected, references=(position,))
        elif not isinstance(position, tuple) or len(position) != 2:
            raise ValueError("expected a row key and period")
        else:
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
