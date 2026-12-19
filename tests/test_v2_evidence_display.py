"""Observable answer controls: same label, different path; no invented row or value."""

from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.tools.question_scope import format_money
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Gateway, Legacy, Lock, chat, final_list, fn


@pytest.mark.parametrize("reversed_order", [False, True])
async def test_chat_two_scoped_rows_keep_labels_period_value_and_cell_together(reversed_order):
    p = Parser()
    cases = [("Розница", "L26", "0", "zero_explicit"), ("Опт", "L8", "7400", "cached")]
    leaf, sheet, period = "Остаток", "Склад", "2024Q1"
    p.rows = [
        dict(row_key=key, label=leaf, sheet=sheet, label_path=["Хранение", key, leaf])
        for key, *_ in reversed(cases)
    ]
    p.obs = [
        point(period=period, value=value, status=status, cell=cell)
        | {"source": {"sheet": sheet, "cell": cell}, "row_key": key, "label": leaf}
        for key, cell, value, status in cases
    ]
    chosen = cases[::-1] if reversed_order else cases
    args = {
        "rows": [{"sheet": sheet, "label": leaf, "section": key} for key, *_ in chosen],
        "periods": [period],
    }
    model = Gateway([fn("read_table", args, "t"), final_list])
    reg = MemoryBookRegistry({"local:local": ["a"]})
    settings = Settings(agent_engine="v2", v2_tool_mode="native", auth_disabled=True)
    graph = build_v2_graph(p, model, MemorySaver(), settings, registry=reg)
    app = create_app(settings, graph=Legacy(), v2_graph=graph, registry=reg, lock=Lock())
    q = f"На листе «{sheet}» покажи {leaf} для разделов Розница и Опт за {period}."
    body = (await chat(app, q, job="a")).json()
    assert body["satisfactory"]
    lines = body["choices"][0]["message"]["content"].splitlines()
    assert len(lines) == 2
    for (key, cell, value, _), line, cite in zip(chosen, lines, body["citations"], strict=True):
        assert all(token in line for token in (key, leaf, period, f"{sheet}!{cell}", value, "RUB"))
        assert line.count(leaf) == 1
        assert (cite["cell"], cite["row_key"], cite["label_path"]) == (
            cell,
            key,
            ["Хранение", key, leaf],
        )


@pytest.mark.parametrize(
    ("format_instruction", "expected"),
    [
        ("с двумя знаками после запятой", "+1,40"),
        ("с тремя знаками после запятой", "+1,400"),
        ("округли до одного знака", "+1,4"),
        ("с четырьмя знаками после запятой", "+1,4000"),
        ("с 0 знаков после запятой", "+1"),
        ("с тремя примечаниями", "+1.4"),
    ],
)
def test_confirmed_money_format_never_changes_raw_amount(format_instruction, expected):
    q = "Покажи в млн рублей со знаком, " + format_instruction
    assert format_money(q, Decimal(1_400_000), ("money", "RUB")) == expected + " млн RUB"
    assert format_money(q, Decimal(1_400_000), ("money", "EUR")) is False


async def test_difference_keeps_sources_even_when_two_balances_are_equal():
    from types import SimpleNamespace

    from tests.test_v2_data import Registry, tool

    p = Parser()
    q = "Разность резервов за 2032 в млн рублей со знаком и тремя знаками после запятой."
    context = SimpleNamespace(
        parser=p,
        registry=Registry(),
        client="local",
        user_id="1",
        thread_id="t",
        job_id="b1",
        state={},
        question=q,
    )
    p.rows = [
        {"sheet": "Отчет", "row_key": str(i), "label": "Резерв", "label_path": ["Банк", group]}
        for i, group in enumerate(["Запад", "Восток"])
    ]
    p.obs = [
        point(period="2032", value="150", cell=cell)
        | {"source": {"sheet": "Отчет", "cell": cell}, "label": "Резерв", "row_key": str(i)}
        for i, cell in enumerate(["M35", "M4"])
    ]

    async def read(sections):
        return await tool(
            context,
            "read_table",
            rows=[dict(sheet="Отчет", label="Резерв", section=s) for s in sections],
            periods=["2032"],
        )

    ambiguous = await read([None])
    assert ambiguous["status"] == "ambiguous" and not ambiguous["facts"]
    missing = await read(["Север"])
    assert missing["status"] == "missing" and not missing["facts"]
    data = await read(["Восток", "Запад"])
    refs = [r["observations"][0]["ref"] for r in data["data"]["rows"]]
    calc = await tool(context, "compute", operation="difference", refs=refs)
    assert calc["data"]["value"] == "0"
    text = calc["facts"][0]["text"]
    assert "0,000 млн RUB" in text
    assert "Отчет!M4 (Банк / Восток / Резерв, 2032)" in text
    assert "Отчет!M35 (Банк / Запад / Резерв, 2032)" in text
    assert [c["value"] for c in calc["facts"][0]["citations"]] == ["150", "150"]
