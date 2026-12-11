"""Названный лист — обязательный источник, пятый круг: имена, несколько листов, список показателей.

Классы, а не примеры ревью: явно названный лист («лист «X»») узнаётся при любой длине и форме
имени; каждый названный лист — свой исход; список показателей читает названный лист для каждого;
сбой поиска не выдаётся за доказанное отсутствие строки; «есть на другом листе» не отменяет
поиск по смыслу на названном.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.sheets import sheet_filter
from tests.fakes import ScriptedModel, catalog_row
from tests.test_named_sheet_source import VALUES, _book, _meaning, _ranker
from tests.test_router import _ask, _both, _fas, _graph

SHEET_NAMES = ["Q", "QA", "Lake_Inputs", "Lake Inputs", "Сценарий 2", "Север", "A1", "Итого"]


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


# --- имя листа любой длины и формы ---


@pytest.mark.parametrize("sheet", SHEET_NAMES)
def test_an_explicit_sheet_is_a_source_whatever_the_length_of_its_name(sheet):
    catalog = [catalog_row("a", "Поступления", sheet=sheet), catalog_row("b", "Прочее", sheet="Z9")]
    found = sheet_filter(f"Покажи поступления на листе «{sheet}»", catalog)
    assert found.sheets == {sheet} and not found.missing, found


@pytest.mark.parametrize("quoted", ["Lake Inputs", "lake_inputs", "LAKE INPUTS", "Lake_Inputs"])
def test_the_quoted_name_is_compared_by_the_one_book_key_not_by_the_literal(quoted):
    catalog = [catalog_row("a", "Поступления", sheet="Lake_Inputs")]
    found = sheet_filter(f"Покажи поступления на листе «{quoted}»", catalog)
    assert found.sheets == {"Lake_Inputs"} and not found.missing, found


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("existing", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_every_named_sheet_has_its_own_outcome_whatever_the_order(count, existing, reverse):
    if existing > count:
        pytest.skip("существующих больше названных")
    names = [f"Лист{i}" for i in range(count)]
    present = names[:existing]
    asked = list(reversed(names)) if reverse else names
    catalog = [catalog_row(f"r{i}", "Поступления", sheet=sheet) for i, sheet in enumerate(present)]
    catalog.append(catalog_row("z", "Прочее", sheet="Прочий"))
    question = "Покажи поступления " + " и ".join(f"на листе «{name}»" for name in asked)
    found = sheet_filter(question, catalog)
    assert found.sheets == set(present)
    assert list(found.missing) == [name for name in asked if name not in present]


def test_a_short_word_in_a_question_is_not_a_sheet_without_the_quotes():
    catalog = [catalog_row("a", "Поступления", sheet="Q"), catalog_row("b", "Прочее", sheet="QA")]
    assert not sheet_filter("Покажи поступления Q за 2022", catalog).sheets


# --- список показателей читает названный лист ---


@pytest.mark.parametrize("sheet", ["Lake_Inputs", "Lake Inputs"])
async def test_each_metric_in_a_list_reads_the_named_sheet_in_any_form_of_its_name(sheet):
    parser = _book(
        ("d", "DSCR", "Lake_Inputs", "1.21", []), ("i", "ICR", "Lake_Inputs", "2.41", []),
        ("x", "DSCR", "Ocean", "9.99", []),
    )
    fas = _fas()
    snap = await _ask(
        _graph(_both(), fas=fas, parser=parser), f"Покажи DSCR и ICR за 2016 на листе «{sheet}»"
    )
    assert not fas.ratio_calls
    assert {"d", "i"} == {item["row_key"] for item in snap.values["citations"]}
    assert "9.99" not in snap.values["draft"]


async def test_a_listed_metric_without_a_row_on_the_named_sheet_is_not_calculated_silently():
    parser = _book(("d", "DSCR", "Lake_Inputs", "1.21", []), ("i", "ICR", "Ocean", "2.41", []))
    fas = _fas()
    snap = await _ask(
        _graph(_both(), fas=fas, parser=parser, model=ScriptedModel().push_text("")),
        "Покажи DSCR и ICR за 2016 на листе «Lake_Inputs»",
    )
    assert not fas.ratio_calls, snap.values["draft"]
    assert snap.values["satisfactory"] is False, snap.values["draft"]


# --- синоним на названном листе и подпись с другого листа ---


@pytest.mark.parametrize("quoted", ["Lake Inputs", "Lake_Inputs", "lake inputs"])
async def test_an_exact_name_elsewhere_does_not_veto_the_synonym_on_the_named_sheet(quoted):
    synonym = "Запас обслуживания займа"
    parser = _book(
        ("external", "DSCR", "Ocean", "9.99", []),
        ("local", synonym, "Lake_Inputs", "1.29", []),
        ("decoy", "Арендная плата", "Lake_Inputs", "120", []),
    )
    ranker = _ranker(*_meaning(synonym, 0.9)).push("values", VALUES)
    fas = _fas()
    snap = await _ask(
        _graph(ranker, fas=fas, parser=parser), f"Покажи DSCR за 2016 на листе «{quoted}»"
    )
    assert [call["row_key"] for call in parser.observation_calls] == ["local"]
    assert not fas.ratio_calls
    assert "1.29" in snap.values["draft"] and snap.values["satisfactory"] is True


async def test_a_verified_absence_names_the_other_sheet_and_offers_the_calculation():
    parser = _book(
        ("external", "DSCR", "Ocean", "9.99", []),
        ("b", "Выручка", "Lake_Inputs", "100", []),
        ("c", "Расходы", "Lake_Inputs", "70", []),
    )
    ranker = _ranker(*_meaning("Выручка", 0.1))
    fas = _fas()
    snap = await _ask(
        _graph(ranker, fas=fas, parser=parser), "Покажи DSCR за 2016 на листе «Lake Inputs»"
    )
    assert not fas.ratio_calls
    assert "Ocean" in snap.values["draft"] and "посчитай" in snap.values["draft"]
    assert "9.99" not in snap.values["draft"]
    assert any(g.startswith("named_source_without_value:") for g in snap.values["gaps"])
    assert snap.values["satisfactory"] is False


# --- сбой поиска не доказывает отсутствие ---


@pytest.mark.parametrize("stage", ["pick", "verify"])
async def test_a_failed_search_is_not_reported_as_proven_absence(stage, caplog):
    parser = _book(
        ("local", "Запас обслуживания займа", "Lake_Inputs", "1.29", []),
        ("decoy", "Арендная плата", "Lake_Inputs", "120", []),
    )
    # Сбой CLM на выборе строки или на её проверке: подделка не знает ответа, который тест не
    # задал, и отвечает ``ModelError`` (``FakeRanker.choose_many``, «row meaning not scripted»).
    ranker = _ranker(*_meaning("Запас обслуживания займа", 0.9)[: 0 if stage == "pick" else 1])
    fas = _fas()
    snap = await _ask(
        _graph(ranker, fas=fas, parser=parser, model=ScriptedModel().push_text("")),
        "Покажи DSCR за 2016 на листе «Lake_Inputs»",
    )
    text = snap.values["draft"].casefold()
    assert not fas.ratio_calls
    assert "готовой строки показателя «dscr» нет" not in text
    assert any(g.startswith("named_source_unchecked:") for g in snap.values["gaps"])
    assert not any(g.startswith("named_source_without_value:") for g in snap.values["gaps"])
    assert snap.values["satisfactory"] is False
    assert any(
        r.levelno >= logging.WARNING and "named sheet unchecked" in r.getMessage()
        for r in caplog.records
    )


async def test_a_named_sheet_note_that_is_skipped_says_why_in_the_log(caplog):
    parser = _book(("d", "DSCR", "Lake_Inputs", "1.21", []))
    snap = await _ask(
        _graph(_both(), fas=_fas(), parser=parser), "Покажи DSCR за 2099 на листе «Lake_Inputs»"
    )
    assert snap.values["gaps"], snap.values["draft"]
    assert any(
        "named sheet note skipped reason=other_gaps kinds=" in r.getMessage()
        for r in caplog.records
    )
