"""Контракт периода: календарная дата разбирается раньше относительного якоря.

Формы календарного периода: квартал года, полугодие, конец года, целый год и диапазон лет,
отрицательное уточнение («без …», «кроме …»), перечисление через «или». Оси синтетические:
квартальная 2020Q1–2035Q4 и годовая 2020–2025. Календарный период CLM не зовут: строгий
выбор падает на любом вызове.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import pytest

from finance_context_agent.anchors import (
    AnchorChoice,
    parse_offset,
    period_phrases,
)
from finance_context_agent.period_ask import period_question, period_scope
from finance_context_agent.periods import (
    canonical_period_text,
    normalize_quarter_lists,
    resolve_periods,
)
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _ranker, _turn

QUARTERS = [f"{y}Q{q}" for y in range(2020, 2036) for q in range(1, 5)]  # 2020Q1–2035Q4
BOOK_AXES = [
    {"id": "Сводка!r10", "grain": "quarter", "periods": [{"period_key": k} for k in QUARTERS]},
    {"id": "Допущения!r2", "grain": "year",
     "periods": [{"period_key": str(y)} for y in range(2020, 2026)]},
]
Q_IDS = ["Сводка!r10"]
Y_IDS = ["Допущения!r2"]


async def _strict_chooser(phrase: str, _anchors: Any) -> AnchorChoice:
    raise AssertionError(f"календарный период ушёл в CLM: {phrase!r}")


async def _scope(question: str, axes=BOOK_AXES, ids=Q_IDS, **kwargs):
    return await period_scope(
        question, parser=FakeParser(), job_id="job-1", chooser=_strict_chooser,
        axis_ids=ids, axes_reader=_reader(axes), **kwargs,
    )


def _reader(axes):
    async def read(_job: str):
        return axes
    return read


# --- 1. Разбор один раз: календарный строго по оси, без CLM ---


@pytest.mark.parametrize(
    ("question", "ids", "keys"),
    [
        # квартал года; полугодие из отрицательного уточнения — не второй период
        ("Какой остаток на счетах именно за второй квартал 2022 года, без "
         "второго полугодия?", Q_IDS, ["2022Q2"]),
        ("Прибыль в третьем квартале 2022 года, кроме первого полугодия", Q_IDS, ["2022Q3"]),
        ("Прибыль за 3 квартал 2022", Q_IDS, ["2022Q3"]),
        ("Прибыль в IV квартале 2023 года", Q_IDS, ["2023Q4"]),
        # полугодие — два квартала своего года
        ("Прибыль за второе полугодие 2022 года", Q_IDS, ["2022Q3", "2022Q4"]),
        # конец года — последний период года на оси строки
        ("На конец 2022 года какой остаток кредитов показывает лист?",
         Q_IDS, ["2022Q4"]),
        ("На конец 2022 года какой остаток кредитов показывает лист?",
         Y_IDS, ["2022"]),
        ("Долг на конец 2023 г.", Q_IDS, ["2023Q4"]),
    ],
)
async def test_a_calendar_period_is_resolved_on_the_axis_without_the_clm(question, ids, keys):
    scope = await _scope(question, ids=ids)
    assert scope.keys == keys and not scope.reply and scope.gaps == []


@pytest.mark.parametrize(
    "question",
    [
        "Проверь план за 2023 год на листе «Итоги»: выручка минус затраты равна марже?",
        "Каков оборот за 2027 год до скидок и после них в модели?",
        "Сколько осталось от поступлений за 2027 год после выплат?",
        "Выручка за 2023–2025 годы",
        "Выручка с 2023 по 2025",
        "Выручка в 2023 году",
    ],
)
async def test_a_whole_year_or_range_is_left_to_the_year_path_not_the_clm(question):
    scope = await _scope(question)
    assert scope == await _scope("") and scope.keys == []


@pytest.mark.parametrize(
    ("text", "phrases"),
    [
        ("за 2027 год", []),
        ("на конец 2022 года какой остаток кредитов", []),
        ("за 2023 год на листе итогов", []),
        ("за 2 года", ["за 2 года"]),
        ("за пять лет", ["за пять лет"]),
        ("маржа за последние три года", ["последние три года"]),
        ("третий год эксплуатации", ["третий год эксплуатации"]),
    ],
)
def test_a_year_number_is_a_date_and_a_small_number_is_a_count(text, phrases):
    found = period_phrases(text)
    assert bool(found) == bool(phrases)
    pairs = zip(found, phrases, strict=True)
    assert all(any(word in phrase for word in want.split()) for phrase, want in pairs)


@pytest.mark.parametrize(
    ("text", "offset"),
    [("за 2027 год", None), ("за 2023 лет", None), ("за 2 года", 2), ("за 10 лет", 10)],
)
def test_parse_offset_does_not_take_a_year_for_a_count(text, offset):
    found = parse_offset(text)
    assert (found.count if found else None) == offset


def test_the_phrase_window_stops_at_a_calendar_year():
    assert period_phrases("первый год эксплуатации 2033 какую долю") == ["первый год эксплуатации"]


# --- нет периода на оси: свой текст и gap, не «весь ряд» ---


@pytest.mark.parametrize(
    ("question", "ids", "gap"),
    [
        ("Прибыль в третьем квартале 2040 года", Q_IDS, "period_quarter_absent:2040Q3"),
        ("На конец 2040 года запасы", Q_IDS, "period_year_absent:2040"),
    ],
)
async def test_a_calendar_period_absent_from_the_axis_is_named(question, ids, gap):
    scope = await _scope(question, ids=ids)
    assert scope.reply and scope.gaps == [gap] and scope.keys == []


async def test_a_year_that_the_axis_does_not_have_for_year_end_names_the_year(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    scope = await _scope("На конец 2040 года запасы", ids=Y_IDS)
    assert "нет 2040 года" in scope.reply and scope.asked
    assert any("period calendar absent kind=year_end" in r.getMessage() for r in caplog.records)


# --- контрпримеры: относительное идёт в CLM, календарное не мешает ---


async def test_a_relative_phrase_still_goes_to_the_clm_next_to_a_calendar_year():
    asked: list[str] = []

    async def chooser(phrase, anchors):
        asked.append(phrase)
        return AnchorChoice("chosen", next(a for a in anchors if a.id == "axis_last"))

    scope = await period_scope(
        "маржа за последние 2 года и на конец 2022 года", parser=FakeParser(), job_id="job-1",
        chooser=chooser, axis_ids=Y_IDS, axes_reader=_reader(BOOK_AXES),
    )
    assert asked == ["последние 2 года"] and scope.keys == ["2022", "2024", "2025"]


@pytest.mark.parametrize("question", ["Покажи маржа за 2 года", "маржа на третий год эксплуатации"])
async def test_a_count_or_ordinal_is_still_relative(question):
    asked: list[str] = []

    async def chooser(phrase, anchors):
        asked.append(phrase)
        return AnchorChoice("none")

    scope = await period_scope(
        question, parser=FakeParser(), job_id="job-1", chooser=chooser,
        axis_ids=Y_IDS, axes_reader=_reader(BOOK_AXES),
    )
    assert len(asked) == 1 and scope.reply


async def test_a_date_in_a_file_name_is_not_a_period():
    scope = await _scope("Выручка по plan_2023.xlsx на конец 2023 года")
    assert scope.keys == ["2023Q4"] and not scope.reply
    assert "2023" not in period_question("Выручка по plan_2023.xlsx")


@pytest.mark.parametrize("question", ["Сколько раз маржа ниже 2000", "где значение выше 2000"])
async def test_a_threshold_2000_is_a_number_not_a_year(question):
    assert (await _scope(question)).keys == []


@pytest.mark.parametrize(
    "question",
    [
        "Прибыль без субсидий в 2027 году",
        "Прибыль за 2022 год кроме субсидий",
        "Выручка за последний год без учёта налога",
    ],
)
def test_an_exclusion_that_is_not_a_part_of_a_year_does_not_eat_the_period(question):
    kept = period_question(question)
    assert normalize_quarter_lists(question)[1] == []
    assert any(word in kept for word in ("2027", "2022", "последний год"))


async def test_two_parts_with_different_years_are_each_their_own_year():
    for text, year in (("маржа за 2029", "2029"), ("выручка за 2033", "2033")):
        assert (await _scope(text)).keys == []
        assert year in period_question(text)
    first = period_question("маржа за 2029")
    assert "2033" not in first


# --- отрицательное уточнение ---


async def test_an_exclusion_inside_the_named_quarter_is_noted_not_silently_dropped(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    # исключение не пересекается с кварталом (Q1, Q2 против Q3): оно выполнено, gap нет
    scope = await _scope("Прибыль за третий квартал 2022 года, без первого полугодия")
    assert scope.keys == ["2022Q3"] and scope.gaps == [] and scope.note == ""
    assert any("period exclusion dropped count=1" in r.getMessage() for r in caplog.records)
    assert any("period calendar resolved kind=quarters keys=1" in r.getMessage()
               for r in caplog.records)
    # исключаемое пересекается с названным: не применено, названо словами и gap
    scope = await _scope("Прибыль за первое полугодие 2022 года, без первого квартала")
    assert scope.gaps == ["period_exclusion_not_applied"] and "не применено" in scope.note


# --- год на оси с долями года и пути графа ---


def test_a_year_on_a_quarter_axis_is_all_its_quarters_not_one():
    axes = [{"id": "q", "grain": "quarter", "periods": [{"period_key": k} for k in QUARTERS]}]
    keys, error = resolve_periods([{"year": "2023"}], axes, ["q"])
    assert error is None and keys == ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
    keys, error = resolve_periods([{"year": "2040"}], axes, ["q"])
    assert keys == [] and error == "none"


AXES_GRAPH = [{"id": "Facts!r4", "grain": "quarter",
               "periods": [{"period_key": f"{y}Q{q}"} for y in (2022, 2023) for q in range(1, 5)]},
              {"id": "Years!r4", "grain": "year",
               "periods": [{"period_key": "2022"}, {"period_key": "2023"}]}]
VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}


def _book(axis: str, keys: list[str]) -> FakeParser:
    parser = FakeParser()
    parser.axes = AXES_GRAPH
    parser.rows["job-1"] = [catalog_row("np", "Чистая прибыль", sheet="Итоги", axis=[axis])]
    parser.observations[("job-1", "np")] = [
        observation("np", key, str(100 + n), f"A{n}") for n, key in enumerate(keys)
    ]
    return parser


async def _ask(question: str, axis: str, keys: list[str]):
    parser = _book(axis, keys)
    ranker = _ranker(("values", VALUES))
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), question)
    return snap, parser, ranker


def _no_anchor_asked(ranker) -> bool:
    return all("anchor" not in call.get("questions", {}) for call in ranker.calls)


async def test_a_named_quarter_with_a_negative_half_year_is_one_period_through_the_graph():
    keys = [f"2022Q{q}" for q in range(1, 5)]
    snap, parser, ranker = await _ask(
        "Чистая прибыль именно за третий квартал 2022 года, без первого полугодия?",
        "Facts!r4",
        keys,
    )
    assert parser.observation_calls[-1]["period_ids"] == ["2022Q3"]
    assert "| 2022Q3 |" in snap.values["draft"] and "2022Q1" not in snap.values["draft"]
    assert not snap.values["gaps"] and _no_anchor_asked(ranker)


async def test_end_of_year_on_a_quarter_axis_is_the_last_quarter():
    snap, parser, ranker = await _ask(
        "Чистая прибыль на конец 2022 года, какая она?", "Facts!r4",
        [f"2022Q{q}" for q in range(1, 5)],
    )
    assert parser.observation_calls[-1]["period_ids"] == ["2022Q4"]
    assert not snap.values["gaps"] and _no_anchor_asked(ranker)


@pytest.mark.parametrize(
    "question",
    ["Сверь чистая прибыль за 2023 год на листе: прибыль минус налоги",
     "Сколько составляла чистая прибыль на конец 2023 года?"],
)
async def test_a_year_on_a_year_axis_is_that_year_and_never_a_count(question):
    snap, parser, ranker = await _ask(question, "Years!r4", ["2022", "2023"])
    assert parser.observation_calls[-1]["period_ids"] == ["2023"]
    assert "period_offset_truncated" not in " ".join(snap.values["gaps"])
    assert not snap.values["gaps"] and _no_anchor_asked(ranker)


async def test_a_flow_for_a_year_on_a_quarter_axis_shows_every_quarter_not_december():
    keys = [f"2023Q{q}" for q in range(1, 5)]
    snap, parser, ranker = await _ask("Чистая прибыль за 2023 год", "Facts!r4", keys)
    assert parser.observation_calls[-1]["period_ids"] == keys
    assert _no_anchor_asked(ranker)


async def test_a_quarter_the_axis_lacks_is_named_through_the_graph():
    snap, _parser, ranker = await _ask(
        "Чистая прибыль в третьем квартале 2033 года", "Facts!r4", ["2022Q1"]
    )
    assert "period_quarter_absent:2033Q3" in snap.values["gaps"] and _no_anchor_asked(ranker)


@pytest.mark.parametrize(
    ("question", "keys", "gaps"),
    [
        ("Прибыль за второе полугодие 2022, не первое полугодие", ["2022Q3", "2022Q4"], []),
        ("Прибыль за третий квартал 2022, кроме третьего квартала", ["2022Q3"],
         ["period_exclusion_not_applied"]),
    ],
)
async def test_a_negative_clarification_is_never_a_second_period_and_never_silent(
    question, keys, gaps
):
    scope = await _scope(question)
    assert scope.keys == keys and scope.gaps == gaps and not scope.reply


async def test_a_follow_up_year_replaces_the_period_and_does_not_touch_the_subject():
    # «А в 2025?» — календарный год: CLM не зовётся, период берёт путь года; предмет (строку или
    # показатель) выбирает прошлый ход, этот разбор его не читает и не меняет.
    assert (await _scope("А в 2023?")).keys == []
    assert "2023" in period_question("А в 2023?")
    assert (await _scope("А на конец 2023?")).keys == ["2023Q4"]


# --- правка по проверке на тихие сбои ---


@pytest.mark.parametrize(
    ("question", "keys"),
    [
        ("Выручка без НДС за 3 квартал 2027", ["2027Q3"]),
        ("Прибыль без субсидий за 3 квартал 2027", ["2027Q3"]),
        ("Выручка без учета резервов за второе полугодие 2027", ["2027Q3", "2027Q4"]),
        ("Выручка без НДС в 2 квартале 2027", ["2027Q2"]),
    ],
)
async def test_a_without_x_before_a_preposition_is_not_an_exclusion(question, keys):
    scope = await _scope(question)
    assert scope.keys == keys and scope.gaps == [] and not scope.reply
    assert any(key in period_question(question) for key in keys)


@pytest.mark.parametrize(
    ("question", "excluded"),
    [
        ("Выручка 2023 без 3 квартала", ["2023Q3"]),
        ("Выручка в 2023 году кроме первого полугодия", ["2023Q1", "2023Q2"]),
        ("Выручка 2023, не первое полугодие", ["2023Q1", "2023Q2"]),
    ],
)
async def test_a_year_with_an_exclusion_is_its_quarters_minus_the_excluded(question, excluded):
    scope = await _scope(question)
    assert scope.excluded_keys == excluded and scope.gaps == [] and scope.note == ""


async def test_a_year_exclusion_on_a_year_only_axis_is_noted():
    scope = await _scope("Выручка в 2023 году кроме первого полугодия", ids=Y_IDS)
    assert scope.excluded_keys == [] and scope.gaps == ["period_exclusion_not_applied"]


async def test_a_year_with_an_exclusion_shows_the_rest_through_the_graph():
    keys = [f"2023Q{q}" for q in range(1, 5)]
    snap, parser, ranker = await _ask("Чистая прибыль 2023 без 3 квартала", "Facts!r4", keys)
    assert parser.observation_calls[-1]["period_ids"] == ["2023Q1", "2023Q2", "2023Q4"]
    assert not snap.values["gaps"] and _no_anchor_asked(ranker)


@pytest.mark.parametrize(
    "question",
    ["Чистая прибыль 2023Q3", "Чистая прибыль 2022Q1"],
)
async def test_a_quarter_the_row_axis_lacks_is_a_miss_not_the_year(question):
    snap, _parser, _ranker = await _ask(question, "Years!r4", ["2022", "2023"])
    assert any(g.startswith("row_period_miss") for g in snap.values["gaps"])
    assert "| 2023 |" not in snap.values["draft"] and "| 2022 |" not in snap.values["draft"]


async def test_a_missing_exact_quarter_does_not_remove_a_separately_asked_year():
    snap, parser, _ = await _ask(
        "Чистая прибыль за 2023Q3 и 2022", "Years!r4", ["2022", "2023"],
    )
    assert parser.observation_calls[-1]["period_ids"] == ["2022"]
    assert "row_period_absent:2023Q3" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "| 2022 |" in snap.values["draft"] and "| 2023 |" not in snap.values["draft"]


@pytest.mark.parametrize(
    ("question", "ids", "keys"),
    [
        ("Прибыль во втором или третьем квартале 2022", Q_IDS, ["2022Q2", "2022Q3"]),
        ("Прибыль во втором, третьем или четвёртом квартале 2022", Q_IDS,
         ["2022Q2", "2022Q3", "2022Q4"]),
        ("Запасы на конец 2022 и 2023 года", Q_IDS, ["2022Q4", "2023Q4"]),
        ("Запасы на конец 2022 и 2023 года", Y_IDS, ["2022", "2023"]),
        ("Запасы на конец 2022 или 2023", Y_IDS, ["2022", "2023"]),
    ],
)
async def test_an_enumeration_with_or_names_every_period(question, ids, keys):
    assert (await _scope(question, ids=ids)).keys == keys


# --- формы записи каждого правила: одна грамматика (periods.canonical_period_text) ---

Q4_2026 = ["2026Q4"]

FORMS = [
    # год: целый год — путь года, периоды здесь не выбираются
    ("Выручка в 2031-м", Q_IDS, []),
    # грамматика: маркер, номер и год с любой стороны, любые разделители
    ("Выручка 2026h1", Q_IDS, ["2026Q1", "2026Q2"]),
    ("Выручка 2026 H1", Q_IDS, ["2026Q1", "2026Q2"]),
    ("Выручка 2026-H1", Q_IDS, ["2026Q1", "2026Q2"]),
    ("Выручка 2026-Q3", Q_IDS, ["2026Q3"]),
    ("Выручка Q3-2026", Q_IDS, ["2026Q3"]),
    ("Выручка Q3/2026", Q_IDS, ["2026Q3"]),
    ("Выручка 3Q26", Q_IDS, ["2026Q3"]),
    ("Выручка 1-й кв 2025", Q_IDS, ["2025Q1"]),
    ("Выручка 1 квартал '25", Q_IDS, ["2025Q1"]),
    ("Выручка Q2.2027", Q_IDS, ["2027Q2"]),
    ("Выручка кв 4/2026", Q_IDS, ["2026Q4"]),
    ("Выручка четвёртый кв. 2029", Q_IDS, ["2029Q4"]),
    ("Выручка 2030 H2", Q_IDS, ["2030Q3", "2030Q4"]),
    ("Выручка 2-е п/г 2028", Q_IDS, ["2028Q3", "2028Q4"]),
    ("Выручка 2031 3 кв", Q_IDS, ["2031Q3"]),
    ("Остаток на конец 2027 и ICR на конец 2028", Q_IDS, ["2027Q4", "2028Q4"]),
    ("Остаток 2029 год на конец", Q_IDS, ["2029Q4"]),
    ("Остаток на 31 декабря 2028", Q_IDS, ["2028Q4"]),
    ("Выручка по итогам 2027 г.", Q_IDS, []),
    ("Выручка 2026 года", Q_IDS, []),
    # квартал
    ("Выручка Q3 2025", Q_IDS, ["2025Q3"]),
    ("Выручка 3кв. 2025", Q_IDS, ["2025Q3"]),
    ("Выручка III кв. 2025", Q_IDS, ["2025Q3"]),
    ("Выручка 4 кв-л 2026", Q_IDS, Q4_2026),
    ("Выручка Q4'26", Q_IDS, Q4_2026),
    ("Выручка кв.2 2028", Q_IDS, ["2028Q2"]),
    ("Выручка 3Q 2025", Q_IDS, ["2025Q3"]),
    # полугодие
    ("Выручка 1П 2024", Q_IDS, ["2024Q1", "2024Q2"]),
    ("Выручка в первом полугодии 2029-го", Q_IDS, ["2029Q1", "2029Q2"]),
    ("Выручка H2 2028", Q_IDS, ["2028Q3", "2028Q4"]),
    ("Выручка второе п/г 2026", Q_IDS, ["2026Q3", "2026Q4"]),
    ("Выручка 1-е полугодие 2030", Q_IDS, ["2030Q1", "2030Q2"]),
    # конец года
    ("Остаток на 31.12.2026", Q_IDS, ["2026Q4"]),
    ("Остаток на конец года 2027", Q_IDS, ["2027Q4"]),
    ("Остаток на конец года 2024", Y_IDS, ["2024"]),
    ("Остаток на 31 декабря 2025", Y_IDS, ["2025"]),
    ("Остаток в конце года 2028", Q_IDS, ["2028Q4"]),
]


@pytest.mark.parametrize(("question", "ids", "keys"), FORMS)
async def test_a_calendar_form_is_resolved_without_the_clm(question, ids, keys):
    scope = await _scope(question, ids=ids)
    assert scope.keys == keys and not scope.reply and scope.gaps == []


@pytest.mark.parametrize(
    ("question", "excluded"),
    [
        ("Выручка за 2026 г. за вычетом IV квартала", ["2026Q4"]),
        ("Выручка 2027 кроме 1-го квартала", ["2027Q1"]),
        ("Выручка 2027 без учёта 2 квартала", ["2027Q2"]),
        ("Выручка 2028 за исключением второго полугодия", ["2028Q3", "2028Q4"]),
    ],
)
async def test_a_year_minus_a_quarter_in_other_wording(question, excluded):
    scope = await _scope(question)
    assert scope.excluded_keys == excluded and scope.gaps == [] and scope.note == ""


@pytest.mark.parametrize(
    ("question", "labels"),
    [
        ("Выручка за 3 квартала", ()),
        ("Выручка за 2 квартала подряд", ()),
        ("Выручка H1 в год открытия", ()),
        ("Остаток на 31.12", ()),
        ("Покажи отчёт report_Q3.xlsx", ()),
        ("Остаток по счёту 2027", ("Остаток по счёту 2027",)),
        ("Покажи Q3 2025 по файлу", ("Q3 2025",)),
    ],
)
async def test_a_count_or_a_label_or_a_file_name_is_not_a_calendar_form(question, labels):
    text = period_question(question, labels)
    assert not re.search(r"\d{4}Q\d|на конец|\d+ полугодие", text)
    assert normalize_quarter_lists(canonical_period_text(text))[1] == []


def test_periods_in_question_reads_a_half_year_written_as_h1():
    from finance_context_agent.graph import _periods_in_question

    rows = [{"period_id": f"2026Q{n}"} for n in (1, 2, 3)]
    assert _periods_in_question("Выручка H1 2026", rows) == [("2026H1", ["2026Q1", "2026Q2"])]
    quarter = _periods_in_question("Выручка 3кв. 2026", rows)
    assert quarter == [("2026Q3", ["2026Q3"])]


def test_canonical_text_is_for_the_rules_and_the_clm_gets_the_written_words():
    from finance_context_agent.periods import canonicalize

    source = "прибыль 2023 за вычетом 2 кв-л 2023 и Q3 2025"
    canon = canonicalize(source)
    assert "без" in canon.text and "вычетом" not in canon.text
    assert canon.restore(canon.text) == source
    start = canon.text.index("без")
    assert canon.source[slice(*canon.origin(start, start + 3))] == "за вычетом"


async def test_the_clm_phrase_and_the_exclusion_note_keep_the_users_words():
    asked: list[str] = []

    async def chooser(phrase, anchors):
        asked.append(phrase)
        return AnchorChoice("chosen", next(a for a in anchors if a.id == "axis_last"))

    scope = await period_scope(
        "Прибыль за 1П 2023, за вычетом 1 кв-л 2023, и за последние 2 года", parser=FakeParser(),
        job_id="job-1", chooser=chooser, axis_ids=Q_IDS, axes_reader=_reader(BOOK_AXES),
    )
    assert asked == ["последние 2 года"]
    assert "за вычетом" in scope.note and "без" not in scope.note


@pytest.mark.parametrize(
    ("question", "marker"),
    [
        ("Выручка Q3 (2026)", "quarter"),  # скобки грамматика не знает
        ("Выручка за 2 квартала 2025", "quarter"),  # количество с годом: не угадываем
        ("Выручка за 2 полугодия (2027)", "half"),
        ("Остаток на конец (2027)", "year_end"),
    ],
)
async def test_a_year_marker_form_the_grammar_does_not_know_is_asked_not_the_whole_year(
    question, marker, caplog
):
    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    scope = await _scope(question)
    assert scope.gaps == ["period_form_unrecognized"] and scope.keys == [] and scope.asked
    assert "Не понял, какая часть года" in scope.reply
    logged = [
        r.getMessage() for r in caplog.records if "period form unrecognized" in r.getMessage()
    ]
    assert logged == [f"period form unrecognized marker={marker}"]
    assert "Выручка" not in logged[0]


async def test_a_number_without_a_preposition_is_an_ordinal_with_one_it_is_a_count():
    assert (await _scope("Выручка 3 квартала 2025")).keys == ["2025Q3"]
    assert (await _scope("Выручка за 3 квартал 2025")).keys == ["2025Q3"]
    assert (await _scope("Выручка за 2 квартала 2025")).gaps == ["period_form_unrecognized"]


def test_two_prepositions_do_not_double_in_a_part_question():
    from finance_context_agent.periods import question_with_periods

    assert question_with_periods("остаток за", ["на конец 2027"]) == "остаток за на конец 2027"


@pytest.mark.parametrize(
    "question",
    [
        "В каком квартале 2017 года выручка впервые превысила 1?",
        "В каком месяце 2020 года прибыль была максимальной?",
        "В каком полугодии 2019 года поток отрицательный?",
        "Выручка по кварталам 2018 года",
        "Выручка за все кварталы 2017",
        "Show revenue by quarter 2021",
    ],
)
async def test_a_marker_without_a_value_is_the_grain_not_an_unrecognized_period(question):
    scope = await _scope(question)
    assert "period_form_unrecognized" not in scope.gaps


@pytest.mark.parametrize(
    "question",
    [
        "Выручка в 3-ем кв-ле 2018",
        "Выручка за 2 полугодия (2027)",
        "Выручка в третьем квартале (2018)",
        "Выручка во II кв-ле 2019",
    ],
)
async def test_a_marker_with_a_value_the_grammar_does_not_know_is_still_asked(question):
    scope = await _scope(question)
    assert scope.gaps == ["period_form_unrecognized"]
