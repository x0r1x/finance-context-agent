"""Логи пути «строка»: каждый выход ``_row_turn`` и ветка ``_phrase_choices`` пишут причину."""

from __future__ import annotations

import logging

import pytest

from finance_context_agent import graph as graph_module
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserError
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _heading, _live_fact, _project_irr_parser, _turn

BOOKS = {"books": 0.9, "other": 0.05}
SECRET = "СЕКРЕТНАЯФРАЗА"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Только INFO: норма пишется на уровне INFO, не WARNING."""
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warns(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def _row_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in _lines(caplog) if line.startswith("row ")]


def _ranker() -> FakeRanker:
    return FakeRanker().push("books", BOOKS)


def _level(caplog: pytest.LogCaptureFixture, prefix: str) -> str:
    return next(r.levelname for r in caplog.records if r.getMessage().startswith(prefix))


# --- выходы в начале ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "job", "reason"),
    [
        ("Привет", "job-1", "greeting"),
        # Обзор с открытой книгой отвечает ход обзора; к ходу строки он доходит без книги.
        ("Дай обзор книги", None, "summary"),
        ("какие книги у меня есть", "job-1", "book_list"),
    ],
)
async def test_a_skipped_row_turn_names_the_check(
    question: str, job: str | None, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _project_irr_parser()
    # Без книги обзор уходит в цикл модели; ответов про запас: точное число вызовов не важно.
    model = ScriptedModel().push_text("Ответ.").push_text("Ответ.")
    await _turn(_graph(parser, model, _ranker()), question, job=job)
    assert f"row skip reason={reason}" in _infos(caplog)
    assert _level(caplog, "row skip reason=") == "INFO"


async def test_no_book_and_no_file_name_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("Ответ.")
    await _turn(_graph(FakeParser(), model, _ranker()), "Что с DSCR", job=None)
    assert "row skip reason=no_book" in _infos(caplog)


async def test_a_reply_of_the_named_book_opening_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _turn(
        _graph(FakeParser(), ScriptedModel(), _ranker()), "покажи DSCR в нет.xlsx", job=None
    )
    assert snap.values["draft"]
    assert "row skip reason=open_reply" in _infos(caplog)


# --- вопрос пользователю ------------------------------------------------------------------------


async def test_a_dual_question_on_the_original_text_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _turn(
        _graph(_project_irr_parser(), ScriptedModel(), _ranker()),
        "выведи из листа Ratios Project IRR",
    )
    assert "лейбл Project IRR" in snap.values["user_question"]
    assert "row ask reason=dual stage=question" in _infos(caplog)


async def test_a_dual_question_on_the_translation_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("выведи из листа Ratios Project IRR")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "лейбл Project IRR" in snap.values["draft"]
    assert "row ask reason=dual stage=translated" in _infos(caplog)


# --- совпадение ---------------------------------------------------------------------------------


async def test_a_match_by_labels_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), _ranker()), "покажи DSCR")
    assert "row matched count=1 via=labels" in _infos(caplog)


async def test_a_match_by_section_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_module, "labels_named", lambda *args, **kwargs: [])
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), _ranker()), "хедер Project IRR")
    assert "row matched count=2 via=section" in _infos(caplog)


async def test_a_match_by_translated_labels_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("show DSCR")
    await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "row matched count=1 via=translated_labels" in _infos(caplog)


async def test_a_match_by_translated_section_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_module, "labels_named", lambda *args, **kwargs: [])
    model = ScriptedModel().push_text("хедер Project IRR")
    await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "row matched count=2 via=translated_section" in _infos(caplog)


# --- не нашли -----------------------------------------------------------------------------------


async def test_not_found_after_a_translation_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("something else")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert "row not_found catalog=3 roles=0 translated=yes" in _infos(caplog)


async def test_not_found_with_an_empty_translation_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert "row not_found catalog=3 roles=0 translated=empty" in _infos(caplog)


async def test_an_empty_catalog_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = []
    model = ScriptedModel().push_text("Ответ.")
    await _turn(_graph(parser, model, _ranker()), "абракадабра")
    assert "row skip reason=empty_catalog" in _infos(caplog)


# --- _phrase_choices ----------------------------------------------------------------------------


def _phrase_parser() -> FakeParser:
    """Фраза «Ratios» — и имя листа, и подпись строки: варианты {sheet, label}."""
    parser = FakeParser()
    parser.rows["job-1"] = [
        _live_fact("ratios", "Ratios", sheet="Model"),
        _live_fact("other", "DSCR", sheet="Ratios"),
        _heading("h", "Прочее", sheet="Model"),
    ]
    return parser


async def test_a_failed_phrase_choice_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker().fail()
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    found = [r.getMessage() for r in warnings if "row phrase choice failed" in r.getMessage()]
    assert found, "нет строки лога row phrase choice failed"
    line = found[0]
    assert line == "row phrase choice failed cause=none status=None fallback=unresolved"
    assert "Ratios" not in line


async def test_an_undecided_phrase_is_logged_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker().push("sheet", {"sheet": 0.40, "label": 0.38})
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    found = [line for line in _infos(caplog) if line.startswith("row phrase undecided")]
    assert found, "нет строки лога row phrase undecided"
    line = found[0]
    # Лидер 0.40 при разрыве 0.02 не проходит порог: decide_margin отдаёт меню.
    assert line == "row phrase undecided act=menu options=2"
    assert "Ratios" not in line


# --- в логе нет текста пользователя -------------------------------------------------------------


async def test_row_lines_carry_no_user_text(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text(SECRET.lower())
    await _turn(_graph(_project_irr_parser(), model, _ranker()), SECRET)
    lines = _row_lines(caplog)
    assert lines
    assert not any(SECRET.casefold() in line.casefold() for line in lines)
    assert not any("DSCR" in line or "Project IRR" in line for line in lines)



class _StatusRanker(FakeRanker):
    async def choose(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        criteria = args[1]
        if set(criteria) != {"sheet", "label"}:
            return await super().choose(*args, **kwargs)
        raise ModelError("busy", status=503) from ValueError("down")


async def test_a_failed_phrase_choice_logs_the_numeric_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _StatusRanker().push("books", BOOKS)
    snap = await _turn(
        _graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios"
    )
    assert snap.values["satisfactory"] is False
    assert "clm_unavailable:row_phrase" in snap.values["gaps"]
    assert "row phrase choice failed cause=ValueError status=503 fallback=unresolved" in _lines(
        caplog
    )


async def test_a_phrase_without_a_ranker_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), None), "выведи Ratios")
    assert "row phrase skip reason=no_ranker" in _infos(caplog)


async def test_no_ranker_and_no_phrases_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), None), "покажи DSCR")
    assert not any(line.startswith("row phrase skip") for line in _infos(caplog))


async def test_a_key_outside_the_criteria_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker().push("header", {"header": 0.95, "sheet": 0.01})
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "row phrase choice ignored reason=key_outside_criteria options=2" in warnings
    assert not any(line.startswith("row phrase undecided") for line in _infos(caplog))


# --- _catalog_failure: оба вызова ---------------------------------------------------------------


@pytest.mark.parametrize("code", ["report_not_ready", "not_found"])
async def test_a_known_catalog_code_on_the_row_path_is_info(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _project_irr_parser()
    parser.error = ParserError(409, code)
    await _turn(_graph(parser, ScriptedModel(), _ranker()), "покажи DSCR")
    assert f"catalog read skipped code={code}" in _infos(caplog)
    assert not any(r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("code", ["report_not_ready", "not_found"])
async def test_a_known_catalog_code_on_the_influence_path_is_info(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _project_irr_parser()
    parser.error = ParserError(409, code)
    ranker = FakeRanker()
    await _turn(_graph(parser, ScriptedModel(), ranker), "На что влияет DSCR?")
    assert f"catalog read skipped code={code}" in _infos(caplog)


# --- чтение найденной строки: _read_row и _scalar_lines -----------------------------------------


def _scalar_parser(
    *, context: dict | None = None, key: str = "gla", axis: list[str] | None = None
) -> FakeParser:
    """Скаляр без осей: строка каталога kind=fact, axis_ids=[], наблюдений нет."""
    parser = FakeParser()
    row = catalog_row(key, "Gross area")
    row["axis_ids"] = list(axis or [])
    row["kind"] = "fact"
    row["disposition"] = None
    parser.rows["job-1"] = [row]
    parser.context = context
    return parser


def _context(*cells: dict, key: str = "gla", label: str = "Gross area") -> dict:
    row = {"row_key": key, "label": label, "sheet": "Model", "cells": [*cells]}
    return {"blocks": [{"rows": [row]}]}


async def _read(parser: FakeParser, question: str = "покажи Gross area", ranker=None) -> None:
    await _turn(_graph(parser, ScriptedModel(), ranker or _ranker()), question)


async def test_a_scalar_missing_in_the_context_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=_context(key="other")))
    lines = _infos(caplog)
    assert "row read items=0 kept=0 cut=no" in lines
    expected = (
        "row scalar rows=1 found=0 missing_in_context=1 no_figures=0 no_label=0 no_first=0"
    )
    assert expected in lines
    assert "row read not_found rows=1 raw=0 empty_rows=1 scalar=no aspect=values" in lines


async def test_a_scalar_without_figures_is_counted(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=_context({"role": "unit", "cached_value": "sf"})))
    expected = "row scalar rows=1 found=0 missing_in_context=0 no_figures=1 no_label=0 no_first=0"
    assert expected in _infos(caplog)


async def test_a_found_scalar_is_counted(caplog: pytest.LogCaptureFixture) -> None:
    parser = _scalar_parser(context=_context({"role": "value", "cached_value": "1500"}))
    await _read(parser)
    lines = _infos(caplog)
    expected = (
        "row scalar rows=1 found=1 missing_in_context=0 no_figures=0 no_label=0 no_first=0"
    )
    assert expected in lines
    assert not any(line.startswith("row read not_found") for line in lines)


async def test_a_failed_context_read_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=None))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "row scalar context failed status=404 code=not_found fallback=no_scalar" in warnings


async def test_a_period_question_skips_a_row_without_an_axis(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _read(_scalar_parser(context=None), "покажи Gross area за 2026")
    assert "row read skip reason=asks_period_no_axis" in _infos(caplog)


async def test_a_row_with_an_axis_and_no_periods_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _read(_scalar_parser(context=None, axis=["forecast"]))
    assert "row read period_miss keys=0 missed=yes" in _infos(caplog)


async def test_a_row_without_a_key_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=None, key=""))
    assert "row read skip reason=no_row_key" in _infos(caplog)


async def test_a_formula_aspect_without_data_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    ranker = (
        _ranker()
        .push("structure", {"values": 0.02, "structure": 0.95, "reading": 0.03})
        .push("formula", {"formula": 0.90, "inputs": 0.05, "adjustments": 0.05})
    )
    await _read(_scalar_parser(context=None), "формула Gross area", ranker)
    assert "row read not_found aspect=formula raw=0" in _infos(caplog)


async def test_a_failed_aspect_choice_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=None), ranker=_ranker().fail())
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "row aspect choice failed cause=none status=None fallback=words" in warnings


# --- второй круг ревью --------------------------------------------------------------------------


async def test_a_blank_and_a_cut_observation_page_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _scalar_parser(context=None)
    parser.observations[("job-1", "gla")] = [
        observation("gla", "Y1", "10", "E1"),
        observation("gla", "Y2", "", "E2", status="empty"),
    ]
    parser.force_truncated = True
    await _read(parser)
    assert "row read items=2 kept=1 cut=yes" in _infos(caplog)


async def test_a_year_that_is_not_on_the_axis_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    parser = _scalar_parser(context=None, axis=["forecast"])
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2030"}]}]
    await _read(parser, "покажи Gross area за 2026")
    assert "row periods miss reason=unresolved error=none axis_ids=1" in _infos(caplog)


async def test_an_axis_without_periods_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _read(_scalar_parser(context=None, axis=["forecast"]))
    assert "row periods miss reason=no_keys axis_ids=1" in _infos(caplog)


_FLAT = {"values": 0.34, "structure": 0.33, "reading": 0.33}


async def test_a_low_margin_aspect_narrows_and_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _read(_scalar_parser(context=None), ranker=_ranker().push("values", _FLAT))
    lines = _infos(caplog)
    assert "row aspect narrow options=2" in lines
    assert "row aspect fallback reason=low_margin stage=coarse" in lines


async def test_an_aspect_key_outside_the_menu_is_logged_and_narrowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker().push("bogus", {"bogus": 0.95, "values": 0.03, "structure": 0.02})
    await _read(_scalar_parser(context=None), ranker=ranker)
    lines = _infos(caplog)
    assert "row aspect choice ignored reason=unknown_choice stage=coarse" in lines
    # Как до логов: ключ вне меню не обрывает выбор, меню сужается.
    assert "row aspect narrow options=2" in lines


async def test_an_aspect_without_a_ranker_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_scalar_parser(context=None), ScriptedModel(), None), "покажи Gross area")
    assert "row aspect fallback reason=no_ranker stage=coarse" in _infos(caplog)


async def test_a_fine_aspect_that_misses_is_logged_at_its_stage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        _ranker()
        .push("structure", {"values": 0.02, "structure": 0.95, "reading": 0.03})
        .push("formula", {"formula": 0.34, "inputs": 0.33, "adjustments": 0.33})
    )
    await _read(_scalar_parser(context=None), "формула Gross area", ranker)
    assert "row aspect fallback reason=low_margin stage=fine" in _infos(caplog)


async def test_a_scalar_without_a_first_figure_is_counted(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_module, "_scalar_figures", lambda source: {"first": ""})
    await _read(_scalar_parser(context=_context({"role": "value", "cached_value": "1"})))
    assert (
        "row scalar rows=1 found=0 missing_in_context=0 no_figures=0 no_label=0 no_first=1"
        in _infos(caplog)
    )


async def test_a_scalar_without_a_label_is_counted(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    nameless = {"row_key": "gla", "label": "", "sheet": "Model", "axis_ids": [], "kind": "fact"}
    monkeypatch.setattr(graph_module, "labels_named", lambda *args, **kwargs: [nameless])
    context = _context({"role": "value", "cached_value": "1"}, label="")
    await _read(_scalar_parser(context=context))
    assert (
        "row scalar rows=1 found=0 missing_in_context=0 no_figures=0 no_label=1 no_first=0"
        in _infos(caplog)
    )
