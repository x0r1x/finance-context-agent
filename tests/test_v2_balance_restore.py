"""A plausible alternative, or even the right minimum, cannot stand in for proof."""

import pytest

from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_row_search import Pages, row, session
from tests.test_v2_scope_dialogue import (
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    read,
    reduce,
    send,
)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "query,label,valid",
    [
        (
            "Ограниченные денежные средства на конец периода",
            "Денежные средства на конец периода",
            False,
        ),
        ("Денежные средства и их эквиваленты", "Денежные средства", False),
        ("Restricted cash", "Cash", False),
        ("Денежные средства в кассе", "Денежные средства", False),
        ("Денежные средства и их эквиваленты", "Денежные средства и их эквиваленты", True),
        ("Cash and cash equivalents", "Cash and cash equivalents", True),
        ("Денежные средства", "Займы", False),
        ("Денежные средства и их эквиваленты на конец периода", "Займы на конец периода", False),
        (
            "Денежные средства на конец периода",
            "Ограниченные денежные средства на конец периода",
            False,
        ),
        (
            "Денежные средства на конец периода",
            "Денежные средства на конец периода, кроме вкладов",
            False,
        ),
        ("Cash balance at year end", "Loans at year end", False),
        ("Денежные средства", "Cash", True),
        ("Денежные средства на конец периода", "Займы на конец периода", False),
        ("Денежные средства на конец периода", "Cash BOP", False),
        ("Денежные средства на конец периода", "Cash flow", False),
        ("Денежные средства на конец периода", "Cash EOP", True),
        ("Денежные средства на начало периода", "Cash BOP", True),
        ("Денежные средства на начало периода", "Cash EOP", False),
    ],
)
async def test_balance_alternative_is_only_a_search_hint(reverse, query, label, valid):
    pages = Pages()
    key = "last" if reverse else "first"
    pages.rows = [row(key, label, "Свод"), row("other", "Кредиты на конец периода", "История")]
    if reverse:
        pages.rows.reverse()
    question = f"Какие {query.lower()} за 2025 год?"
    async with session(pages, question) as ctx:
        lookup = await execute_data(
            "find_rows", dict(query=query, alternatives=[label]), ctx, scoped=True
        )
        ctx.state = lookup["state"]
        [choice] = [r for r in lookup["data"]["rows"] if r["label"] == label]
        result = await execute_data(
            "read_series", dict(row_ref=choice["ref"], part=1, periods=["2025"]), ctx, scoped=True
        )
        if valid:
            assert result["status"] == "ok", result
            assert result["facts"][0]["citations"][0]["label"] == label
        else:
            assert not result.get("facts") and result["status"] != "ok"
            assert pages.calls["observations"] == 0


@pytest.mark.parametrize("wire", ["json", "native"])
@pytest.mark.parametrize(
    "question,parent,valid",
    [
        ("Верни 2025. Где теперь минимум?", True, True),
        ("Включи обратно 2025 год. Какой теперь минимум?", True, True),
        ("Верни 2026. Где теперь минимум?", True, False),
        ("Снова учти данные за 2025 год. Какой теперь минимум?", True, False),
        ("Включи 2025 год обратно в выборку. Где минимум?", False, False),
        ("Верни 2025. Где теперь минимум?", False, False),
        ("Верни в выборку 2025 год. Где минимум?", False, False),
        ("Верни 2025. Где минимум чистого денежного потока?", True, False),
        ("Не верни 2025. Где минимум?", True, False),
        ("Верни 2025 в выборку.", True, False),
    ],
)
async def test_undo_requires_exact_parent_after_restart(wire, question, parent, valid):
    results, saver = [], MemorySaver()
    # A stale minimum can have the right value if a different year was removed.
    parser = Annual(reverse=wire == "json", first=50)
    done = finish(wire, results)

    def drop(messages):
        current = focus(messages)
        [scope] = current["scopes"]
        [period] = current["parameters"]
        args = {
            "scope": scope["scope_ref"],
            "expr": {"min": scope["series_ref"]},
            "select": [{"exclude": {"periods": period}}],
        }
        return action(wire, "compute", args, "drop")

    gw = Gateway([*read(wire), done, drop, done])
    app = application(parser, gw, saver, wire)
    assert (await send(app, OPEN, "start"))["satisfactory"]
    trimmed = await send(app, "Какой минимум без 2025 года?", "trim")
    assert trimmed["satisfactory"] and len(trimmed["citations"]) == 4, results[-1]
    app = application(parser, Gateway([reduce(wire, "min", parent=parent), done]), saver, wire)
    restored = await send(app, question, "again")
    assert restored["satisfactory"] == valid, (restored, results[-1])
    if valid:
        assert {i["period_id"] for i in restored["citations"]} == set(YEARS)
        assert {i["period_id"] for i in results[-1]["data"]["inputs"]} == set(YEARS)


@pytest.mark.parametrize(
    "text,label,expected",
    [
        ("Сколько составила EBITDA без субсидий за 2025 год?", "EBITDA без субсидий", True),
        ("Какая EBITDA без субсидий за 2025 год?", "EBITDA без субсидий", True),
        ("Какой CAPEX за 2025 год?", "CAPEX", True),
        ("Какая EBITDA с субсидиями за 2025 год?", "EBITDA без субсидий", False),
        ("Покажи выручку за 2025 год.", "Выручка", True),
        ("За 2025 год покажи выручку.", "Выручка", True),
        ("Включи в выборку данные за 2025 год. Какой теперь минимум?", "Выручка", False),
        ("Снова учти данные за 2025 год. Какой теперь минимум?", "Выручка", False),
    ],
)
def test_a_point_request_has_to_account_for_the_whole_instruction(text, label, expected):
    from finance_context_agent.v2.tools.scope_request import independent_point

    assert independent_point(text.casefold(), label, "2025") is expected


@pytest.mark.parametrize(
    "text,valid",
    [
        ("Какой остаток денежных средств за 2031 год?", True),
        ("И уже остаток денежных средств?", True),
        ("Теперь остаток денежных средств?", True),
        ("И уже ограниченный остаток денежных средств?", False),
        ("Какой остаток денежных средств по договору за 2031 год?", False),
    ],
)
def test_cash_balance_preserves_qualifiers_but_not_question_words(text, valid):
    from finance_context_agent.v2.tools.data_contract import Gap
    from finance_context_agent.v2.tools.selection import check_subject

    target = dict(label="Остаток денежных средств", sheet="Прогноз")
    try:
        check_subject({"quote": text}, target, [target], scoped=True)
    except Gap:
        assert not valid
    else:
        assert valid
