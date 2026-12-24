"""Слот «книга» у части вопроса: часть читается из названной книги (фаза 6в, шаг 6).

Книги синтетические: открытая «Halyard Model.xlsx», остальные «Solar Financial Model.xlsx» и
«Other Plan.xlsx». Ключи показателей из каталога сервиса анализа (.tmp/fas_metrics_catalog.json).
"""

from __future__ import annotations

import logging

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.parts import slot_values
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, ScriptedModel
from tests.test_metric_row import _analysis, _book, _fas, _lines, _ranker, _warnings
from tests.test_router import JOB, _ask

SOLAR, OTHER, DRAFT, STRANGER = "job-2", "job-3", "job-4", "job-9"
NAMES = {
    JOB: "Halyard Model.xlsx",
    SOLAR: "Solar Financial Model.xlsx",
    OTHER: "Other Plan.xlsx",
}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _books_fas() -> FakeFas:
    """Свои значения у каждой книги: перепутанная книга видна в ответе."""
    fas = _fas()
    for job, shift in ((SOLAR, 3.0), (OTHER, 5.0)):
        for index, key in enumerate(("dscr", "icr")):
            base = _analysis(key, index)
            for row in base["result_data"]["ratios"]:
                row["value_f"] = row["value_f"] + shift
            fas.job_analyses[(job, key)] = base
    return fas


def _graph(ranker, fas, *, mine: tuple[str, ...] = (JOB, SOLAR, OTHER), parser=None, analyst=None):
    parser = parser or _book()
    for job, name in NAMES.items():
        parser.jobs.append({"job_id": job, "source_filename": name, "status": "succeeded"})
    parser.jobs.append({"job_id": DRAFT, "source_filename": "Draft.xlsx", "status": "running"})
    parser.jobs.append(
        {"job_id": STRANGER, "source_filename": "Stranger.xlsx", "status": "succeeded"}
    )
    registry = MemoryBookRegistry({owner_key("local", "local"): [*mine, DRAFT]})
    return build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=registry,
        ranker=ranker,
        fas=fas,
        analyst=analyst,
    )


def _jobs(fas: FakeFas) -> list[tuple[str, list[str]]]:
    return [(call["job_id"], call["metrics"]) for call in fas.ratio_calls]


def book_values(question: str, names: list[str]):
    return slot_values(question, names, [], [])[1]


def _keys(items):
    from finance_context_agent.select import book_key

    return [book_key(item.text) for item in items]


def test_a_book_is_named_by_its_own_name_or_by_the_first_words_after_a_marker() -> None:
    names = list(NAMES.values())
    found = book_values("DSCR по Solar и ICR из Halyard Model", names)
    # В слот идёт настоящее имя из списка книг.
    assert [item.text for item in found] == ["Solar Financial Model.xlsx", "Halyard Model.xlsx"]
    # Слово из середины имени, без маркера, не книга: «model» есть в названиях двух книг.
    assert book_values("Model DSCR за 2030", names) == []
    assert _keys(book_values("DSCR в Other Plan.xlsx", names)) == ["other plan.xlsx"]


async def test_all_parts_are_read_from_the_one_named_book(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr", ["icr"]), fas), "DSCR и ICR по Solar за 2030")
    assert {job for job, _ in _jobs(fas)} == {SOLAR}
    text = snap.values["draft"]
    assert "4.3" in text and "5.3" in text  # DSCR 1,30 + 3 и ICR 2,30 + 3 книги Solar
    assert "Solar Financial Model.xlsx" in text
    said = "router part subject=dscr slot=book value=Solar Financial Model.xlsx via=own"
    assert said in _lines(caplog)


async def test_each_part_is_read_from_its_own_book(caplog: pytest.LogCaptureFixture) -> None:
    fas = _books_fas()
    graph = _graph(_ranker("dscr", ["icr"]), fas)
    snap = await _ask(graph, "DSCR по Solar и ICR по Other Plan за 2030")
    assert sorted(_jobs(fas)) == [(SOLAR, ["dscr"]), (OTHER, ["icr"])]
    text = snap.values["draft"]
    assert "4.3" in text and "7.3" in text
    assert not _warnings(caplog)


async def test_a_part_may_name_the_open_book_beside_another() -> None:
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr", ["icr"]), fas), "DSCR по Solar и ICR по Halyard за 2030"
    )
    assert sorted(_jobs(fas)) == [(JOB, ["icr"]), (SOLAR, ["dscr"])]
    assert "2.3" in snap.values["draft"] and "4.3" in snap.values["draft"]


async def test_a_book_that_is_not_found_is_a_gap_of_its_part_only() -> None:
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr", ["icr"]), fas),
        "DSCR по Missing.xlsx и ICR по Halyard за 2030",
    )
    values = snap.values
    assert "part_book_not_found:missing.xlsx" in values["gaps"]
    assert "Missing.xlsx" in values["draft"]
    assert "2.3" in values["draft"]  # ICR открытой книги отвечен
    assert _jobs(fas) == [(JOB, ["icr"])]


async def test_a_foreign_book_is_not_found_and_a_building_one_is_not_ready() -> None:
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr", ["icr"]), fas),
        "DSCR по Stranger.xlsx и ICR по Draft.xlsx за 2030",
    )
    gaps = snap.values["gaps"]
    assert "part_book_not_found:stranger.xlsx" in gaps
    assert "part_book_not_ready:draft.xlsx" in gaps
    assert fas.ratio_calls == []


async def test_the_book_budget_is_in_the_formula() -> None:
    settings = Settings(_env_file=None)
    assert settings.books_worst(0) == 0
    one = settings.books_worst(1)
    # Список книг один раз читает основа: один показатель без книг уже включает его.
    assert settings.metric_list_worst(1) == (
        2 * settings.fas_wait_sec
        + 3 * settings.parser_timeout_sec
        + 5 * settings.ranker_timeout_sec  # тема, прошлый ход, имя, роутер, «больше нет»
    )
    assert one == (
        settings.parser_timeout_sec
        + settings.ranker_timeout_sec
        + settings.fas_wait_sec
        + settings.parser_timeout_sec
    )
    assert settings.metric_list_worst(1, books=1) == settings.metric_list_worst(1) + one
    assert settings.metric_list_limit(1, 1, 0, 1) <= settings.metric_list_limit(1, 1, 0, 0)
    assert settings.part_books_limit() >= 1


async def test_two_books_and_a_part_without_one_are_asked_in_the_chat() -> None:
    # «DSCR по Solar, ICR по Halyard и NPV»: чья книга у NPV, неясно, часть без книги не читается.
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr"), fas), "DSCR по Solar, ICR по Halyard и NPV"
    )
    names = "Solar Financial Model.xlsx, Halyard Model.xlsx"
    assert f"В вопросе несколько значений (книги: {names})" in snap.values["draft"]
    assert "part_slot_ambiguous:book" in snap.values["gaps"]
    assert fas.ratio_calls == []


# --- Ревью: источник данных не подменяется молча ---


def _graph_open(ranker, fas, open_name: str, others: dict[str, str]):
    """Открытая книга с заданным именем и другие готовые, плюс одна в сборке."""
    from tests.fakes import FakeParser  # noqa: F401

    parser = _book()
    for job, name in {JOB: open_name, **others}.items():
        parser.jobs.append({"job_id": job, "source_filename": name, "status": "succeeded"})
    parser.jobs.append({"job_id": DRAFT, "source_filename": "Draft Plan.xlsx", "status": "running"})
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB, *others, DRAFT]})
    return build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=registry,
        ranker=ranker,
        fas=fas,
    )


async def test_a_name_that_is_part_of_the_open_book_name_is_not_the_open_book() -> None:
    # «Plan.xlsx» входит в «Solar Plan.xlsx», но это не она: нет такой книги, а не «открытая».
    fas = _books_fas()
    snap = await _ask(
        _graph_open(_ranker("dscr", ["icr"]), fas, "Solar Plan.xlsx", {SOLAR: "Other Plan.xlsx"}),
        "DSCR по Plan.xlsx и ICR по Other Plan.xlsx за 2030",
    )
    assert "part_book_not_found:plan.xlsx" in snap.values["gaps"]
    assert (JOB, ["dscr"]) not in _jobs(fas)


async def test_a_part_without_its_own_book_is_read_from_the_open_one_and_signed() -> None:
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr", ["icr"]), fas), "DSCR по Solar за 2026 и ICR за 2030"
    )
    assert sorted(_jobs(fas)) == [(JOB, ["icr"]), (SOLAR, ["dscr"])]
    text = snap.values["draft"]
    assert "По книге «Solar Financial Model.xlsx»" in text
    assert "По книге «Halyard Model.xlsx»" in text  # открытая тоже подписана


async def test_a_contrast_marker_keeps_the_book_to_its_own_part() -> None:
    fas = _books_fas()
    await _ask(_graph(_ranker("icr", ["dscr"]), fas), "ICR, а DSCR по Solar за 2030")
    assert sorted(_jobs(fas)) == [(JOB, ["icr"]), (SOLAR, ["dscr"])]


async def test_an_unknown_name_after_a_marker_is_named_and_the_open_book_is_shown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR по книге Stranger за 2030")
    text = snap.values["draft"]
    said = (
        "Книгу «Stranger» среди ваших готовых не нашёл — показываю по открытой "
        "«Halyard Model.xlsx»."
    )
    assert said in text
    assert "part_book_not_found:stranger" in snap.values["gaps"]
    assert _jobs(fas) == [(JOB, ["dscr"])]


async def test_a_book_in_the_build_is_not_ready_not_missing() -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR по книге Draft за 2030")
    assert "part_book_not_ready:draft" in snap.values["gaps"]


async def test_a_parser_failure_on_the_book_list_is_a_word_and_a_gap() -> None:
    import httpx

    parser = _book()
    fas = _books_fas()
    graph = _graph(_ranker("dscr"), fas, parser=parser)
    original = parser.list_jobs

    async def broken(**kwargs):
        raise httpx.ConnectError("down")

    parser.list_jobs = broken  # type: ignore[method-assign]
    snap = await _ask(graph, "DSCR по Other Plan.xlsx за 2030")
    parser.list_jobs = original  # type: ignore[method-assign]
    assert "part_book_unavailable:other plan.xlsx" in snap.values["gaps"]
    assert fas.ratio_calls == []


async def test_the_book_list_is_read_once_per_turn() -> None:
    parser = _book()
    fas = _books_fas()
    graph = _graph(_ranker("dscr", ["icr"]), fas, parser=parser)
    snap = await _ask(graph, "DSCR по Solar и ICR по Other Plan за 2030")
    assert snap.values["gaps"] == []
    ready = [call for call in parser.list_calls if call["status"] == "succeeded"]
    assert len(ready) == 1


# --- Второй круг ревью ---


async def test_an_underscore_name_is_the_open_book_not_a_missing_one() -> None:
    fas = _books_fas()
    snap = await _ask(
        _graph_open(_ranker("dscr", ["icr"]), fas, "Solar Plan.xlsx", {SOLAR: "Other Plan.xlsx"}),
        "DSCR по Solar_Plan.xlsx и ICR по Other Plan.xlsx за 2030",
    )
    assert snap.values["gaps"] == []
    assert sorted(_jobs(fas)) == [(JOB, ["dscr"]), (SOLAR, ["icr"])]


async def test_the_real_book_name_is_shown_not_the_lowercase_key() -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR по Missing_Book.xlsx за 2030")
    assert "Missing_Book.xlsx" in snap.values["draft"]
    assert "part_book_not_found:missing book.xlsx" in snap.values["gaps"]


async def test_a_word_without_a_book_sign_is_read_from_the_open_book_without_listing() -> None:
    parser = _book()
    fas = _books_fas()
    snap = await _ask(
        _graph(_ranker("dscr"), fas, parser=parser), "DSCR в Казахстане за 2030"
    )
    assert snap.values["gaps"] == [] and _jobs(fas) == [(JOB, ["dscr"])]
    assert "По книге" not in snap.values["draft"]
    fresh = _book()
    snap = await _ask(_graph(_ranker("dscr"), _books_fas(), parser=fresh), "DSCR за 2030")
    assert fresh.list_calls == []


async def test_an_explicit_book_word_names_a_missing_book() -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR по книге Stranger за 2030")
    assert "part_book_not_found:stranger" in snap.values["gaps"]
    assert "«Halyard Model.xlsx»" in snap.values["draft"]


async def test_naming_only_the_open_book_still_signs_the_answer() -> None:
    fas = _books_fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR по Halyard за 2030")
    assert "По книге «Halyard Model.xlsx»" in snap.values["draft"]


async def test_the_parser_failure_text_tells_down_from_an_error() -> None:
    import httpx

    from finance_context_agent.clients.parser import ParserError

    cases = ((httpx.ConnectError("down"), "недоступен"), (ParserError(502, "bad"), "ошибкой"))
    for exc, word in cases:
        parser = _book()
        graph = _graph(_ranker("dscr"), _books_fas(), parser=parser)

        async def broken(*, _exc=exc, **kwargs):
            raise _exc

        parser.list_jobs = broken  # type: ignore[method-assign]
        snap = await _ask(graph, "DSCR по Other Plan.xlsx за 2030")
        assert "part_book_unavailable:other plan.xlsx" in snap.values["gaps"]
        assert word in snap.values["draft"]


def test_the_why_mode_names_an_ignored_book() -> None:
    from finance_context_agent.parts import mode_books_note

    note, gap = mode_books_note(["solar_plan.xlsx"], "Halyard Model.xlsx")
    assert "Разбор «почему» делаю по открытой книге «Halyard Model.xlsx»" in note
    assert "«solar_plan.xlsx» не учёл" in note
    assert gap == "part_book_unsupported_mode:solar plan.xlsx"
