"""Равенство из строк книги, написанное человеком: сходится ли оно по периодам."""

import pytest
from langgraph.types import Command

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice
from finance_context_agent.row_identity import parse_identity
from finance_context_agent.turn import run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn

STOCK, IN, OUT = "Запас (склад)", "Поступило: - Всего", "Списано"
ASKED = f"Проверь: {STOCK} на начало + {IN} - {OUT} = {STOCK} на листе Склад"


def _store(rows, *, sheets=("Склад",), formulas=None):
    parser = FakeParser()
    parser.axes = [
        {"id": sheet, "sheet": sheet, "grain": "year",
         "periods": [{"period_key": str(year)} for year in range(2031, 2034)]} for sheet in sheets
    ]
    parser.rows["job-1"] = []
    for sheet in sheets:
        for label, values in rows.items():
            key = f"{sheet}|{label}"
            parser.rows["job-1"].append(
                catalog_row(key, label, sheet=sheet, axis=[sheet], kind="fact"))
            found = [
                observation(key, str(2031 + at), value, f"{'BCD'[at]}{len(label)}", label=label)
                for at, value in enumerate(values)
            ]
            for item in found:
                text = (formulas or {}).get((label, item["period_id"]))
                if text:
                    item["formula"] = {"text": text, "precedents": []}
            parser.observations["job-1", key] = found
    return parser


async def _check(parser, question=ASKED):
    return (await _turn(_graph(parser, ScriptedModel(), None), question)).values


@pytest.mark.parametrize("out", [("0", "2", "5"), ("0", "-2", "-5")])
async def test_the_broken_year_comes_first_whatever_sign_the_book_keeps(out):
    values = await _check(_store({STOCK: ("10", "13", "20"), IN: ("0", "5", "7"), OUT: out}))
    assert values["draft"].startswith("**Не сходится: 2033.** Слева 15, справа 20, расхождение -5.")
    assert "**Сходится: 2032.**" in values["draft"]
    assert "Не проверено, нет всех значений: 2031" in values["draft"]
    assert values["satisfactory"] and not values["gaps"]


async def test_one_formula_in_two_rows_of_the_broken_year_is_named():
    values = await _check(_store(
        {STOCK: ("10", "8", "8"), IN: ("0", "2", "0"), OUT: ("0", "2", "0")},
        formulas={(IN, "2032"): "=K1-K2", (OUT, "2032"): "=K1-K2"},
    ))
    assert f"«{IN}» и «{OUT}» одна и та же формула" in values["draft"]
    assert "**Сходится: 2033.**" in values["draft"]


async def test_two_sheets_with_the_same_rows_are_asked_and_not_mixed():
    parser = _store({STOCK: ("1", "1", "1"), IN: ("0", "0", "0"), OUT: ("0", "0", "0")},
                    sheets=("Склад", "План"))
    values = await _check(parser, ASKED.removesuffix(" на листе Склад"))
    assert not values["satisfactory"] and "Склад" in values["draft"] and "План" in values["draft"]
    assert parser.observation_calls == []


async def test_the_section_that_has_every_row_settles_a_repeated_label():
    parser = _store({STOCK: ("10", "12", "14"), IN: ("2", "2", "2"), OUT: ("0", "0", "0")})
    for row in parser.rows["job-1"]:
        row["label_path"] = ["Движение"]
    parser.rows["job-1"].append({
        **catalog_row("other", OUT, sheet="Склад", axis=["Склад"], kind="fact"),
        "label_path": ["Потери"],
    })
    values = await _check(parser)
    assert values["draft"].startswith("**Сходится: 2032, 2033.**")
    for row in parser.rows["job-1"]:
        row["label_path"] = ["Движение"] if row["label"] != STOCK else ["Итоги"]
    values = await _check(parser)
    assert not values["satisfactory"] and f"несколько строк с подписью «{OUT}»" in values["draft"]


async def test_numbers_stay_in_the_units_of_the_book_and_known_scales_are_brought_together():
    parser = _store({STOCK: ("10", "12", "14"), IN: ("2", "2", "3"), OUT: ("0", "0", "0")})
    for points in parser.observations.values():
        for item in points:
            item |= {"scale_factor": 1000, "unit": {"scale": "k", "currency": "RUB"}}
    values = await _check(parser)
    assert "**Не сходится: 2033.** Слева 15, справа 14, расхождение 1." in values["draft"]
    assert "Единицы: тыс. руб." in values["draft"]
    for item in parser.observations["job-1", f"Склад|{IN}"]:
        item |= {"value": str(int(item["value"]) * 1000), "scale_factor": 1,
                 "unit": {"scale": "unit", "currency": "RUB"}}
    values = await _check(parser)
    assert "Слева 15 000, справа 14 000, расхождение 1 000" in values["draft"]
    for item in parser.observations["job-1", f"Склад|{IN}"]:
        item["unit"] = {"scale": "unit", "currency": "USD"}
    values = await _check(parser)
    assert values["gaps"] == ["operation_units_differ"]


async def test_a_year_with_no_values_at_all_is_not_called_a_gap():
    parser = _store({STOCK: ("10", "12", "14"), IN: ("0", "2", "2"), OUT: ("0", "0", "0")})
    parser.axes[0]["periods"].insert(0, {"period_key": "2030"})
    assert "Не проверено, нет всех значений: 2031." in (await _check(parser))["draft"]


async def test_units_known_for_some_cells_are_disclosed():
    parser = _store({STOCK: ("10", "12", "14"), IN: ("2", "2", "2"), OUT: ("0", "0", "0")})
    parser.observations["job-1", f"Склад|{IN}"][1] |= {
        "scale_factor": 1000, "unit": {"scale": "k", "currency": "RUB"},
    }
    draft = (await _check(parser))["draft"]
    assert draft.startswith("**Сходится: 2032, 2033.**") and "подписаны не у всех ячеек" in draft


async def test_the_same_gap_every_year_is_one_line():
    parser = _store({STOCK: ("10", "15", "20"), IN: ("2", "2", "2"), OUT: ("0", "0", "0")})
    draft = (await _check(parser))["draft"]
    assert draft.startswith("**Не сходится: 2032, 2033.** Расхождение везде одно и то же: -3.")


async def test_a_cut_read_is_not_called_a_check():
    parser = _store({STOCK: ("10", "12", "14"), IN: ("2", "2", "2"), OUT: ("0", "0", "0")})
    whole = parser.get_observations

    async def cut(*args, **kwargs):
        return {**await whole(*args, **kwargs), "truncated": True}

    parser.get_observations = cut
    values = await _check(parser)
    assert values["gaps"] == ["rows_read_failed"] and "Сходится" not in values["draft"]


async def test_a_row_that_is_negative_by_itself_is_subtracted_as_written():
    parser = _store({STOCK: ("10", "17", "20"), IN: ("5", "5", "1"), OUT: ("-1", "-2", "-2")})
    values = await _check(parser)
    assert values["draft"].startswith("**Сходится: 2032, 2033.**"), values["draft"]
    assert "знак учтён" not in values["draft"]


async def test_a_small_gap_is_shown_as_a_number():
    parser = _store({STOCK: ("10", "12.004", "14.004"), IN: ("2", "2", "2"), OUT: ("0", "0", "0")})
    assert "расхождение -0.004" in (await _check(parser))["draft"]


def test_only_a_fully_read_equation_is_checked():
    labels = [STOCK, IN, OUT]
    terms = parse_identity(ASKED, labels)
    assert [(t.label, t.sign, t.opening, t.left) for t in terms] == [
        (STOCK, 1, True, True), (IN, 1, False, True), (OUT, -1, False, True),
        (STOCK, 1, False, False),
    ]
    assert parse_identity(f"{STOCK} на начало + прочее - {OUT} = {STOCK}", labels) is None
    assert parse_identity(f"прочее + {IN} - {OUT} = {STOCK}", labels) is None
    assert parse_identity(f"{IN} - {OUT} = {STOCK} + прочее", labels) is None
    assert parse_identity(f"Чему равно {STOCK} - 2032?", labels) == []
    assert parse_identity(f"{STOCK} = ?", labels) == []
    assert parse_identity("Что делает формула =A1+B1?", labels) == []


class _Picks(FakeRanker):
    """Сверку долга просят всегда; подписи каждой роли заданы словарём ``roles``."""

    reconcile = "debt"

    def __init__(self, **roles):
        super().__init__()
        self.roles = roles

    async def choose_many(self, state, questions):
        if not set(questions) <= set(self.roles):
            return await super().choose_many(state, questions)
        return {
            role: Choice("none", {
                key: 0.9 if text in self.roles[role] else 0.01 for key, text in menu.items()
            }) for role, (_head, menu) in questions.items()
        }


def _debt(balance, **extra):
    return _store({
        "Остаток кредита": balance, "Выборка": ("0", "5", "7"), "Возврат": ("0", "2", "5"),
        "Чужая строка": ("9", "1", "4"), "Нули": ("0", "0", "0"), **extra,
    })


async def _ask_debt(parser, ranker, question="Сходится ли долг в модели?"):
    graph = _graph(parser, ScriptedModel(), ranker)
    return graph, (await _turn(graph, question)).values


async def test_a_plain_question_finds_the_rows_and_names_the_broken_year():
    parser = _debt(("10", "13", "15"))
    parser.axes[0]["periods"].append({"period_key": "2034"})
    for label, value in (("Остаток кредита", "99"), ("Выборка", "1"), ("Возврат", "1")):
        parser.observations["job-1", f"Склад|{label}"].append(
            observation(f"Склад|{label}", "2034", value, f"E{len(label)}", label=label))
    _graph_, values = await _ask_debt(parser, _Picks(
        balance=["Остаток кредита"], inflow=["Выборка", "Чужая строка"], outflow=["Возврат"],
    ))
    assert values["draft"].startswith("**Не сходится: 2034.**"), values["draft"]
    assert "Остаток кредита на начало + Выборка - Возврат = Остаток кредита" in values["draft"]
    assert "Строки подобрал сам" in values["draft"] and values["satisfactory"]


@pytest.mark.parametrize("roles", [
    # Чужая строка: почти ничего не сходится, значит неверен выбор, а не книга.
    {"balance": ["Остаток кредита"], "inflow": ["Чужая строка"], "outflow": ["Возврат"]},
    # Нули сойдутся с чем угодно и ничего не докажут.
    {"balance": ["Нули"], "inflow": ["Нули"], "outflow": ["Нули"]},
    {"balance": ["Остаток кредита"], "inflow": [], "outflow": ["Возврат"]},
])
async def test_unproven_rows_never_blame_the_book(roles):
    _graph_, values = await _ask_debt(_debt(("10", "13", "15")), _Picks(**roles))
    assert "Не сходится" not in values["draft"] and "Не смог уверенно" in values["draft"]
    assert values["gaps"] == ["row_not_found"] and not values["satisfactory"]


async def test_two_proven_balances_are_a_menu_and_the_choice_is_checked():
    graph, values = await _ask_debt(
        _debt(("10", "13", "15"), **{"Кредит банка": ("20", "23", "25")}),
        _Picks(balance=["Остаток кредита", "Кредит банка"], inflow=["Выборка"],
               outflow=["Возврат"]),
    )
    asked = values["user_question"]
    assert "1. " in asked and "2. " in asked and "Кредит банка - лист Склад" in asked
    number = "1" if asked.index("Кредит банка") < asked.index("Остаток кредита") else "2"
    await graph.ainvoke(Command(resume=number), run_config("thread-1"), durability="sync")
    draft = (await graph.aget_state(run_config("thread-1"))).values["draft"]
    assert "**Сходится: 2032, 2033.**" in draft and "= Кредит банка." in draft, draft


async def test_rows_in_different_units_are_not_offered():
    parser = _debt(("10", "13", "15"), **{"Возврат, шт": ("0", "2", "5")})
    for label, kind in (("Остаток кредита", "money"), ("Выборка", "money"), ("Возврат", "money"),
                        ("Возврат, шт", "ratio")):
        for item in parser.observations["job-1", f"Склад|{label}"]:
            item["unit"] = {"kind": kind}
    _graph_, values = await _ask_debt(parser, _Picks(
        balance=["Остаток кредита"], inflow=["Выборка"], outflow=["Возврат, шт", "Возврат"],
    ))
    assert values["draft"].startswith("**Сходится: 2032, 2033.**"), values["draft"]
    assert "Возврат, шт" not in values["draft"]


async def test_a_broken_row_is_not_hidden_behind_a_whole_one():
    parser = _debt(("10", "13", "15"), **{"Кредит банка": ("20", "23", "25")})
    parser.axes[0]["periods"].append({"period_key": "2034"})
    for label, value in (("Остаток кредита", "15"), ("Кредит банка", "99"), ("Выборка", "1"),
                         ("Возврат", "1")):
        parser.observations["job-1", f"Склад|{label}"].append(
            observation(f"Склад|{label}", "2034", value, f"E{len(label)}", label=label))
    _graph_, values = await _ask_debt(parser, _Picks(
        balance=["Остаток кредита", "Кредит банка"], inflow=["Выборка"], outflow=["Возврат"],
    ))
    assert values["draft"].startswith("**Сходится: 2032, 2033, 2034.**"), values["draft"]
    assert "«Кредит банка» (лист Склад) - не сходится 2034" in values["draft"]


async def test_a_failed_choice_of_rows_is_named_as_such():
    class Down(_Picks):
        async def choose_many(self, state, questions):
            if set(questions) <= set(self.roles):
                raise ModelError("503", status=503)
            return await super().choose_many(state, questions)

    _graph_, values = await _ask_debt(
        _debt(("10", "13", "15")), Down(balance=[], inflow=[], outflow=[]))
    assert "Сервис выбора недоступен" in values["draft"]
    assert any(gap.startswith("clm_unavailable") for gap in values["gaps"])
