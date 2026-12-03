"""Логи пути «строка»: каждый выход ``_row_turn`` и ветка ``_phrase_choices`` пишут причину."""

from __future__ import annotations

import logging

import pytest

from finance_context_agent import graph as graph_module
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserError
from tests.fakes import FakeParser, FakeRanker, ScriptedModel
from tests.test_graph import _graph, _heading, _live_fact, _project_irr_parser, _turn

BOOKS = {"books": 0.9, "other": 0.05}
SECRET = "СЕКРЕТНАЯФРАЗА"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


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
    assert f"row skip reason={reason}" in _lines(caplog)
    assert _level(caplog, "row skip reason=") == "INFO"


async def test_no_book_and_no_file_name_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("Ответ.")
    await _turn(_graph(FakeParser(), model, _ranker()), "Что с DSCR", job=None)
    assert "row skip reason=no_book" in _lines(caplog)


async def test_a_reply_of_the_named_book_opening_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _turn(
        _graph(FakeParser(), ScriptedModel(), _ranker()), "покажи DSCR в нет.xlsx", job=None
    )
    assert snap.values["draft"]
    assert "row skip reason=open_reply" in _lines(caplog)


# --- вопрос пользователю ------------------------------------------------------------------------


async def test_a_dual_question_on_the_original_text_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _turn(
        _graph(_project_irr_parser(), ScriptedModel(), _ranker()),
        "выведи из листа Ratios Project IRR",
    )
    assert "лейбл Project IRR" in snap.values["draft"]
    assert "row ask reason=dual stage=question" in _lines(caplog)


async def test_a_dual_question_on_the_translation_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("выведи из листа Ratios Project IRR")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "лейбл Project IRR" in snap.values["draft"]
    assert "row ask reason=dual stage=translated" in _lines(caplog)


# --- совпадение ---------------------------------------------------------------------------------


async def test_a_match_by_labels_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), _ranker()), "покажи DSCR")
    assert "row matched count=1 via=labels" in _lines(caplog)


async def test_a_match_by_section_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_module, "labels_named", lambda *args, **kwargs: [])
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), _ranker()), "хедер Project IRR")
    assert "row matched count=2 via=section" in _lines(caplog)


async def test_a_match_by_translated_labels_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("show DSCR")
    await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "row matched count=1 via=translated_labels" in _lines(caplog)


async def test_a_match_by_translated_section_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_module, "labels_named", lambda *args, **kwargs: [])
    model = ScriptedModel().push_text("хедер Project IRR")
    await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert "row matched count=2 via=translated_section" in _lines(caplog)


# --- не нашли -----------------------------------------------------------------------------------


async def test_not_found_after_a_translation_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("something else")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert "row not_found catalog=3 roles=0 translated=yes" in _lines(caplog)


async def test_not_found_with_an_empty_translation_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("")
    snap = await _turn(_graph(_project_irr_parser(), model, _ranker()), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert "row not_found catalog=3 roles=0 translated=empty" in _lines(caplog)


async def test_an_empty_catalog_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = []
    model = ScriptedModel().push_text("Ответ.")
    await _turn(_graph(parser, model, _ranker()), "абракадабра")
    assert "row skip reason=empty_catalog" in _lines(caplog)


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
    assert line == "row phrase choice failed code=ModelError status=None fallback=unresolved"
    assert "Ratios" not in line


async def test_an_undecided_phrase_is_logged_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker().push("sheet", {"sheet": 0.40, "label": 0.38})
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    found = [line for line in _lines(caplog) if line.startswith("row phrase undecided")]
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
        raise ModelError("busy", status=503)


async def test_a_failed_phrase_choice_logs_the_numeric_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _StatusRanker().push("books", BOOKS)
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    assert "row phrase choice failed code=ModelError status=503 fallback=unresolved" in _lines(
        caplog
    )


async def test_a_phrase_without_a_ranker_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), None), "выведи Ratios")
    assert "row phrase skip reason=no_ranker" in _lines(caplog)


async def test_no_ranker_and_no_phrases_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _turn(_graph(_project_irr_parser(), ScriptedModel(), None), "покажи DSCR")
    assert not any(line.startswith("row phrase skip") for line in _lines(caplog))


async def test_a_key_outside_the_criteria_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker().push("header", {"header": 0.95, "sheet": 0.01})
    await _turn(_graph(_phrase_parser(), ScriptedModel().push_text("x"), ranker), "выведи Ratios")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "row phrase choice ignored reason=key_outside_criteria options=2" in warnings
    assert not any(line.startswith("row phrase undecided") for line in _lines(caplog))


# --- _catalog_failure: оба вызова ---------------------------------------------------------------


@pytest.mark.parametrize("code", ["report_not_ready", "not_found"])
async def test_a_known_catalog_code_on_the_row_path_is_info(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _project_irr_parser()
    parser.error = ParserError(409, code)
    await _turn(_graph(parser, ScriptedModel(), _ranker()), "покажи DSCR")
    assert f"catalog read skipped code={code}" in _lines(caplog)
    assert not any(r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("code", ["report_not_ready", "not_found"])
async def test_a_known_catalog_code_on_the_influence_path_is_info(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _project_irr_parser()
    parser.error = ParserError(409, code)
    ranker = FakeRanker().push("other", {"other": 0.95, "books": 0.01})
    await _turn(_graph(parser, ScriptedModel(), ranker), "На что влияет DSCR?")
    assert f"catalog read skipped code={code}" in _lines(caplog)
