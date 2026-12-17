"""Продолжение запроса: спрошенное отдельно от доказательств, повтор на новом периоде.

Книги синтетические, формулировки продолжений не из прогонов: смысл решает CLM, код их не разбирает.
"""

from __future__ import annotations

from typing import Any

import pytest

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.prior_context import context_of, next_context
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel, observation
from tests.test_graph import _graph, _turn
from tests.test_operations import _book, _obs, _row

SHEET = "Факт_2023"
STRUCTURE = {"values": 0.02, "structure": 0.95, "reading": 0.03}


# --- спрошенное отдельно от доказательств -------------------------------------------------------


def _cell(row: str, label: str, value: str, period: str = "2022", cell: str = "C5") -> dict:
    return {**observation(row, period, value, cell, label=label), "job_id": "job-1", "sheet": SHEET}


def _context(evidence: list[dict], steps: list[dict], old: Any = None) -> dict:
    built = context_of(
        job_id="job-1", question="Покажи строку за 2022", asked="Покажи строку за 2022", plan=None,
        steps=steps, evidence=evidence, satisfactory=True, labels=[],
        citations=[
            {"row_key": e["row_key"], "period_id": e["period_id"], "cell": e["source"]["cell"],
             "job_id": "job-1", "sheet": e["sheet"]}
            for e in evidence
        ],
    )
    return next_context(old, built)


def _read(label: str) -> dict:
    return {"kind": "tool", "name": "read_cells", "part": label}


@pytest.mark.parametrize("extra", ["after", "before", "twice"])
def test_a_metric_input_shown_beside_the_asked_row_is_not_an_operand(extra):
    asked = _cell("p", "Отгрузки", "48")
    shown = _cell("x", "Штрафы", "7", cell="G9")
    evidence = {
        "after": [asked, shown], "before": [shown, asked], "twice": [dict(asked), shown, asked],
    }[extra]
    metric = {"kind": "metric", "metric": "coverage"}
    first = _context(evidence, [metric, _read("Отгрузки")])
    second = _context([_cell("f", "Возвраты", "64", cell="E5")], [_read("Возвраты")], first)
    assert second["confirmed"]["previous_value"]["row_key"] == "p"


def test_two_asked_rows_in_one_turn_are_not_reduced_to_one():
    both = [_cell("p", "Отгрузки", "48"), _cell("x", "Штрафы", "7", cell="G9")]
    first = _context(both, [_read("Отгрузки"), _read("Штрафы")])
    second = _context([_cell("f", "Возвраты", "64", cell="E5")], [_read("Возвраты")], first)
    assert "previous_value" not in second["confirmed"]


# --- повтор на новом периоде --------------------------------------------------------------------


class _Dialogue:
    def __init__(
        self, verdict: str = "yes", *, formula: bool = True, second: bool = True,
        roles: tuple[str, str] = ("compared", "base"),
    ) -> None:
        years = [("2022", "48"), ("2023", "50")]
        returns = [("2022", "64"), ("2023", "40")] if second else [("2022", "64")]
        self.parser = _book(
            [_row("p", "Отгрузки"), _row("f", "Возвраты")],
            {"p": _obs("p", years, cells="CD"), "f": _obs("f", returns, cells="EF")},
        )
        for items in self.parser.observations.values():
            for item in items:
                item["source"]["sheet"] = SHEET
        self.parser.traces[("job-1", "p")] = {
            "origin": "p", "direction": "dependents", "depth": 1, "stopped": "complete",
            "nodes": [
                {"node_id": f"{SHEET}!C5", "row_key": "p", "depth": 0},
                {"node_id": f"{SHEET}!G8", "row_key": "ratio", "depth": 1},
            ],
            "edges": [{"source": f"{SHEET}!G8", "target": f"{SHEET}!C5", "kind": "ref"}],
        }
        if formula:
            cells = []
            for period, cell, text in (("2022", "G8", "=C5/E5"), ("2023", "H8", "=D5/F5")):
                item = observation("ratio", period, None, cell, status="empty")
                item["source"]["sheet"] = SHEET
                item["formula"]["text"] = text
                cells.append(item)
            self.parser.observations[("job-1", "ratio")] = cells
        self.repeats: list[str] = []
        self.follow = "yes"
        self.ranker = FakeRanker()
        ordinary = self.ranker.choose_many

        async def choose_many(question: str, menu: dict) -> dict:
            def sure(picks: dict[str, str]) -> dict:
                return {k: Choice(v, {v: 0.99}) for k, v in picks.items() if k in menu}

            if set(menu) == {"follow"}:
                key = self.follow
                return {"follow": Choice(key, {key: 0.99, "no" if key == "yes" else "yes": 0.01})}
            if "0" in menu:
                if "прошлый запрос ещё раз" in menu["0"][0]:
                    self.repeats.append(menu["0"][0])
                    if verdict == "boom":
                        raise TimeoutError
                    return {k: Choice(verdict, {verdict: 0.99}) for k in menu}
                return {k: Choice("yes", {"yes": 0.99}) for k in menu}
            if "role_1" in menu:
                return sure({"role_1": roles[0], "role_2": roles[1]})
            if "kind" in menu:
                return sure({"kind": "row", "then": "none", "operation": "none"})
            return await ordinary(question, menu)

        self.ranker.choose_many = choose_many
        settings = Settings(_env_file=None, router_enabled=True, reference_crosscheck_enabled=True)
        self.graph = _graph(
            self.parser, ScriptedModel().push_text("Не получилось."), self.ranker, settings
        )

    async def say(self, question: str) -> Any:
        return (await _turn(self.graph, question)).values

    async def ratio(
        self, tail: str = " и укажи формулу из книги.", operation: str = "отношение",
    ) -> Any:
        await self.say("Покажи Отгрузки за 2022")
        await self.say("Покажи Возвраты за 2022")
        return await self.say(f"Посчитай их {operation}{tail}")


REPEATS = ["Сделай так же для 2023", "теперь тоже самое но 2023 год", "А за 2023?"]


@pytest.mark.parametrize("question", REPEATS)
async def test_the_calculation_is_run_again_on_the_new_period(question):
    talk = _Dialogue()
    first = await talk.ratio()
    assert "| 2022 | 48 | 64 | в 0.75 раз |" in first["draft"]
    again = await talk.say(question)
    assert "| 2023 | 50 | 40 | в 1.25 раз |" in again["draft"]
    assert "0.75" not in again["draft"] and "!G8" not in again["draft"]
    assert "!H8): =D5/F5" in again["draft"]
    assert {c["cell"] for c in again["citations"]} >= {"D5", "F5"}
    assert again["satisfactory"]


async def test_a_repeated_calculation_can_be_repeated_back():
    talk = _Dialogue()
    await talk.ratio()
    await talk.say("Сделай так же для 2023")
    back = await talk.say("и снова для 2022")
    assert "| 2022 | 48 | 64 | в 0.75 раз |" in back["draft"]
    assert "| 2023 |" not in back["draft"]


async def test_the_formula_is_not_added_when_it_was_not_asked():
    talk = _Dialogue()
    await talk.ratio(tail=".")
    again = await talk.say("Сделай так же для 2023")
    assert "| 2023 | 50 | 40 | в 1.25 раз |" in again["draft"]
    assert "Формула в файле" not in again["draft"]


@pytest.mark.parametrize("roles", [("compared", "base"), ("base", "compared")])
@pytest.mark.parametrize(
    ("operation", "straight", "reverse"),
    [("отношение", "в 1.25 раз", "в 0.8 раз"), ("разность", "| +10 |", "| -10 |"),
     ("долю", "125%", "80%")],
)
async def test_the_repeat_keeps_the_operation_and_the_order(roles, operation, straight, reverse):
    talk = _Dialogue(roles=roles)
    await talk.ratio(tail=".", operation=operation)
    again = await talk.say("Сделай так же для 2023")
    assert (straight if roles[0] == "compared" else reverse) in again["draft"]


@pytest.mark.parametrize("verdict", ["no", "unclear", "boom"])
async def test_an_unconfirmed_repeat_does_not_calculate(verdict):
    talk = _Dialogue(verdict)
    await talk.ratio()
    again = await talk.say("Сделай так же для 2023")
    assert talk.repeats
    assert "1.25" not in again["draft"] and "0.75" not in again["draft"]


async def test_a_period_without_one_operand_names_it_and_keeps_old_numbers_out():
    talk = _Dialogue(second=False)
    await talk.ratio()
    again = await talk.say("Сделай так же для 2023")
    assert "0.75" not in again["draft"] and "64" not in again["draft"]
    assert "Возвраты" in again["draft"]
    assert not again["satisfactory"]


@pytest.mark.parametrize("question", [
    "А за 2023Q1?", "А за I квартал 2023?", "А за март 2023?", "А за 1 полугодие 2023?",
    "А за 2023-03?", "А за 31.03.2023?", "А за 2023 год без четвёртого квартала?",
    "А за 2023 и за 1 квартал 2023?", "А за 9 месяцев 2023?",
])
async def test_a_period_the_book_does_not_have_is_not_replaced_by_the_year(question):
    talk = _Dialogue()
    await talk.ratio(tail=".")
    again = await talk.say(question)
    assert not again["satisfactory"] and again["gaps"], again["draft"]
    assert "в 1.25 раз" not in again["draft"]


@pytest.mark.parametrize("period", ["2023Q1", "2023-03", "2023-03-31"])
async def test_a_plain_row_is_not_read_for_the_year_instead_of_the_named_key(period):
    again = await _Dialogue().say(f"Покажи Отгрузки за {period}")
    assert not again["satisfactory"] and "| 50 |" not in again["draft"]


MARCH = [
    "за 03.2023", "03.2023", "за 03/2023", "на 31.03.2023", "на 31.03.23", "за мар 2023",
    "мар. 2023", "за 2023M03", "за 2023.03", "на 31 марта 2023", "март 2023", "за март 2023 года",
]


@pytest.mark.parametrize("period", [*MARCH, "на 15.03.2023", "на 15 марта 2023", "янв и фев 2023"])
async def test_a_month_or_a_date_is_not_replaced_by_the_year(period):
    plain = await _Dialogue().say(f"Покажи Отгрузки {period}")
    assert not plain["satisfactory"] and "| 50 |" not in plain["draft"], plain["draft"]
    talk = _Dialogue()
    await talk.ratio(tail=".")
    again = await talk.say(f"А {period}?")
    assert not again["satisfactory"] and "в 1.25 раз" not in again["draft"], again["draft"]


@pytest.mark.parametrize("period", MARCH)
async def test_a_monthly_book_reads_the_named_month(period):
    talk = _Dialogue()
    talk.parser.axes = [{
        "id": "A!r1", "grain": "month",
        "periods": [{"period_key": f"2023-{m:02}", "start_date": f"2023-{m:02}-01"}
                    for m in (1, 2, 3)],
    }]
    talk.parser.observations[("job-1", "p")] = _obs(
        "p", [("2023-01", "11"), ("2023-02", "22"), ("2023-03", "33")], cells="CDE")
    plain = await talk.say(f"Покажи Отгрузки {period}")
    assert "| 33 |" in plain["draft"] and "| 22 |" not in plain["draft"], plain["draft"]
    assert plain["satisfactory"]


@pytest.mark.parametrize(("period", "shown"), [
    ("за 02.2023 и 03.2023", "22 33"), ("за февраль и март 2023", "22 33"),
    ("за янв. 2023, 03.2023", "11 33"), ("с 11.2022 по 01.2023", "9 8 11"),
    ("за январь-март 2023", "11 22 33"), ("31.01.2023 - 31.03.2023", "11 22 33"),
])
async def test_a_monthly_book_reads_every_named_month_and_no_other(period, shown):
    talk = _Dialogue()
    months = ["2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04"]
    values = ["9", "8", "11", "22", "33", "44"]
    talk.parser.axes = [{"id": "A!r1", "grain": "month", "periods": [
        {"period_key": m, "start_date": f"{m}-01"} for m in months]}]
    talk.parser.observations[("job-1", "p")] = _obs(
        "p", list(zip(months, values, strict=True)), cells="CDEFGH")
    plain = await talk.say(f"Покажи Отгрузки {period}")
    assert [v for v in values if f"| {v} |" in plain["draft"]] == shown.split(), plain["draft"]
    assert plain["satisfactory"]


@pytest.mark.parametrize(("period", "absent"), [
    ("за март и июнь 2023", "июнь 2023"), ("с 02.2023 по 04.2023", "апрель 2023"),
])
async def test_a_month_the_book_lacks_is_named_and_not_dropped(period, absent):
    talk = _Dialogue()
    months = ["2023-02", "2023-03"]
    talk.parser.axes = [{"id": "A!r1", "grain": "month", "periods": [
        {"period_key": m, "start_date": f"{m}-01"} for m in months]}]
    talk.parser.observations[("job-1", "p")] = _obs(
        "p", [("2023-02", "22"), ("2023-03", "33")], cells="DE")
    plain = await talk.say(f"Покажи Отгрузки {period}")
    assert f"period_month_absent:{absent}" in plain["gaps"] and not plain["satisfactory"]


@pytest.mark.parametrize("period", ["за 2023", "на 31.12.2023", "на 31.12.23", "на 2023-12-31",
                                    "на 31 декабря 2023", "за 2023 г."])
async def test_the_year_and_its_last_day_still_read_the_year(period):
    plain = await _Dialogue().say(f"Покажи Отгрузки {period}")
    assert plain["satisfactory"] and "| 50 |" in plain["draft"], plain["draft"]


@pytest.mark.parametrize("question", ["А за 2023Q1?", "А за I квартал 2023?"])
async def test_a_quarter_the_book_has_is_read_as_that_quarter(question):
    talk = _Dialogue()
    await talk.ratio(tail=".")
    talk.parser.axes[0]["periods"] = [
        *talk.parser.axes[0]["periods"], {"period_key": "2023Q1", "year": "2023"},
    ]
    for key, value in (("p", "12"), ("f", "24")):
        talk.parser.observations[("job-1", key)] += _obs(key, [("2023Q1", value)], cells="K")
    again = await talk.say(question)
    assert "в 0.5 раз" in again["draft"] and "1.25" not in again["draft"]
    assert again["satisfactory"]


async def test_a_named_row_or_a_new_topic_is_not_a_repeat():
    talk = _Dialogue()
    await talk.ratio()
    named = await talk.say("Покажи Возвраты за 2023")
    assert talk.repeats == []
    assert "40" in named["draft"] and "1.25" not in named["draft"]
    talk = _Dialogue()
    await talk.ratio()
    talk.follow = "no"
    await talk.say("Сделай так же для 2023")
    assert talk.repeats == []


@pytest.mark.parametrize("question", REPEATS)
async def test_a_question_with_its_own_operation_is_run_again_in_full(question):
    talk = _Dialogue()
    first = await talk.say("Во сколько раз Отгрузки больше Возвраты за 2022?")
    assert "в 0.75 раз" in first["draft"]
    again = await talk.say(question)
    assert "в 1.25 раз" in again["draft"] and "0.75" not in again["draft"]
    back = await talk.say("и снова для 2022")
    assert "в 0.75 раз" in back["draft"] and "1.25" not in back["draft"]


async def test_a_turn_without_a_calculation_pays_no_extra_check():
    talk = _Dialogue()
    await talk.say("Покажи Отгрузки за 2022")
    await talk.say("Сделай так же для 2023")
    assert talk.repeats == []


# --- реплика без нового предмета ----------------------------------------------------------------


class _Remark:
    """Прошлый ход - изменение одной строки за промежуток. CLM решает, тот ли это предмет."""

    def __init__(self, verdict: str = "yes", keep: str = "yes") -> None:
        self.parser = _book(
            [_row("p", "Отгрузки"), _row("f", "Возвраты")],
            {"p": _obs("p", [("2022", "40"), ("2023", "48"), ("2024", "50")], cells="CDE"),
             "f": _obs("f", [("2022", "64"), ("2023", "70"), ("2024", "40")], cells="FGH")},
        )
        self.asked: list[str] = []
        self.ranker = FakeRanker()
        ordinary = self.ranker.choose_many

        async def choose_many(question: str, menu: dict) -> dict:
            if set(menu) == {"follow"}:
                return {"follow": Choice("yes", {"yes": 0.99, "no": 0.01})}
            if "0" in menu and "те же, что в прошлом запросе" in menu["0"][0]:
                self.asked.append(menu["0"][0])
                if verdict == "boom":
                    raise TimeoutError
                said = {"0": verdict, "1": keep}
                return {k: Choice(said[k], {said[k]: 0.99}) for k in menu}
            if "0" in menu:
                return {k: Choice("yes", {"yes": 0.99}) for k in menu}
            if "kind" in menu:
                picks = {"kind": "row", "then": "none", "operation": "none"}
                return {k: Choice(v, {v: 0.99}) for k, v in picks.items() if k in menu}
            return await ordinary(question, menu)

        self.ranker.choose_many = choose_many
        settings = Settings(_env_file=None, router_enabled=True, reference_crosscheck_enabled=True)
        self.graph = _graph(
            self.parser, ScriptedModel().push_text("Не получилось."), self.ranker, settings
        )

    async def say(self, question: str) -> Any:
        return (await _turn(self.graph, question)).values


RANGE = "На сколько процентов выросли Отгрузки с 2022 по 2024?"


@pytest.mark.parametrize("question", ["а по шагам?", "А пошагово?", "покажи подробнее"])
async def test_a_remark_without_a_new_subject_keeps_the_row_and_its_years(question):
    talk = _Remark()
    first = await talk.say(RANGE)
    assert "+25.00%" in first["draft"], first["draft"]
    again = await talk.say(question)
    assert len(talk.asked) == 1
    assert "+20.00%" in again["draft"] and "+4.17%" in again["draft"], again["draft"]
    assert "64" not in again["draft"] and again["satisfactory"], again["gaps"]


async def test_a_remark_the_model_does_not_tie_to_the_row_keeps_no_old_numbers():
    talk = _Remark("no")
    await talk.say(RANGE)
    again = await talk.say("а по шагам?")
    assert len(talk.asked) == 1
    assert "+20.00%" not in again["draft"] and not again["satisfactory"]


async def test_a_remark_that_changes_the_request_is_not_the_old_request():
    talk = _Remark(keep="no")
    await talk.say(RANGE)
    again = await talk.say("а в среднем за год?")
    assert len(talk.asked) == 1
    assert "+20.00%" not in again["draft"] and not again["satisfactory"]


async def test_a_failed_check_of_the_remark_is_said():
    talk = _Remark("boom")
    await talk.say(RANGE)
    again = await talk.say("а по шагам?")
    assert any(gap.startswith("clm_unavailable") for gap in again["gaps"]), again["gaps"]
    assert "+20.00%" not in again["draft"]


async def test_a_named_row_needs_no_check_of_the_remark():
    talk = _Remark()
    await talk.say(RANGE)
    await talk.say("а Возвраты?")
    assert talk.asked == []


@pytest.mark.parametrize("question", ["а в 2023?", "А за 2023 и 2024?"])
async def test_a_new_period_is_read_by_the_code_without_the_remark_check(question):
    talk = _Remark()
    await talk.say(RANGE)
    again = await talk.say(question)
    assert talk.asked == []
    assert "+25.00%" not in again["draft"], again["draft"]
