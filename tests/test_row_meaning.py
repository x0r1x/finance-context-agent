"""Строка по смыслу (фаза 6б, шаги 1–2): слова → выбор CLM частями → проверка ``p(yes)``."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import ValidationError

from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row
from tests.test_graph import _graph, _turn
from tests.test_row_aspect_empty import BOOKS, _context, _fact, _gaps

_VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _hotel() -> FakeParser:
    """Синтетическая книга: подписи по-английски, вопросы ниже — по-русски."""
    parser = FakeParser()
    rows = [
        _fact("occ", "Occupancy rate"),
        _fact("pay", "Payment term, дн"),
        _fact("park", "Parking income, annual"),
        _fact("adr", "Average daily rate"),
    ]
    rows[0]["label_path"] = ["Hotel KPIs", "Occupancy rate"]
    parser.rows["job-1"] = rows
    parser.context = _context("occ", "Occupancy rate", "71")
    return parser


def _pick(label: str, top: float = 0.9) -> dict[str, tuple[str, dict[str, float]]]:
    return {"row": (label, {label: top})}


def _verify(p_yes: float) -> dict[str, tuple[str, dict[str, float]]]:
    return {"verify": ("yes" if p_yes >= 0.5 else "no", {"yes": p_yes, "no": 1 - p_yes})}


def _ranker(
    pick: str | None, p_yes: float | None = None, *, values: bool = True
) -> FakeRanker:
    ranker = FakeRanker().push("books", BOOKS)
    if pick is not None:
        ranker.push_answers(_pick(pick))
    if p_yes is not None:
        ranker.push_answers(_verify(p_yes))
        if p_yes >= 0.6 and values:
            # Строка принята без вопроса (``row_verify_sure``): дальше спрашивают значения.
            ranker.push("values", _VALUES)
    return ranker


def _row_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [
        call
        for call in ranker.calls
        if any(name.startswith("row") or name == "verify" for name in call.get("questions", {}))
    ]


# --- строка найдена по смыслу -------------------------------------------------------------------


async def test_a_paraphrase_finds_the_row_by_meaning(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker("Occupancy rate", 0.9)
    snap = await _turn(
        _graph(_hotel(), ScriptedModel(), ranker), "какая загрузка номерного фонда"
    )
    assert "71" in snap.values["draft"]
    assert "row_not_found" not in _gaps(snap)
    assert "row_absent" not in _gaps(snap)
    options = _row_calls(ranker)[0]["questions"]["row"]
    assert options["Occupancy rate"] == "Occupancy rate (лист Model; раздел Hotel KPIs)"
    # Раздела нет — «раздел» в тексте варианта не пишется.
    assert options["Payment term, дн"] == "Payment term, дн (лист Model)"
    lines = _infos(caplog)
    assert "row meaning candidates=4 parts=1" in lines
    assert any(line.startswith("row meaning pick p=0.900 gap=") for line in lines)
    assert "row verify outcome=sure p=0.90" in lines
    assert "row matched count=1 via=meaning" in lines


async def test_a_word_form_of_a_long_label_is_found_by_meaning() -> None:
    parser = _hotel()
    parser.context = _context("park", "Parking income, annual", "540")
    ranker = _ranker("Parking income, annual", 0.8)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "сколько приносит парковка")
    assert "540" in snap.values["draft"]
    # Значение из контекста книги без цитаты ячейки: причина названа (#31).
    assert _gaps(snap) == ["citation:none"]


async def test_units_in_words_find_the_label_with_an_abbreviation() -> None:
    parser = _hotel()
    parser.context = _context("pay", "Payment term, дн", "45")
    ranker = _ranker("Payment term, дн", 0.85)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "срок оплаты в днях")
    assert "45" in snap.values["draft"]


async def test_the_floor_itself_asks_and_the_sure_floor_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Нижний порог — уже не ответ, а вопрос человеку (docs/architecture.md §8, «Строка по смыслу»).
    ranker = _ranker("Occupancy rate", 0.25)
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "загрузка отеля")
    assert snap.next == ("ask_user",)
    assert "row_absent" not in _gaps(snap)
    assert "row verify outcome=ask p=0.25" in _infos(caplog)
    ranker = _ranker("Occupancy rate", 0.8)
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "загрузка отеля", thread="t2")
    assert "71" in snap.values["draft"]
    assert "row verify outcome=sure p=0.80" in _infos(caplog)


async def test_every_row_with_the_chosen_label_is_found(caplog: pytest.LogCaptureFixture) -> None:
    parser = _hotel()
    # Тот же лист и раздел: строки неразличимы по месту, читаются обе. Другой лист или раздел —
    # уточнение (tests/test_review34.py).
    twin = _fact("occ2", "Occupancy rate")
    twin["label_path"] = list(parser.rows["job-1"][0]["label_path"])
    parser.rows["job-1"].append(twin)
    ranker = _ranker("Occupancy rate", 0.9)
    await _turn(_graph(parser, ScriptedModel(), ranker), "какая загрузка номерного фонда")
    options = _row_calls(ranker)[0]["questions"]["row"]
    # Одна подпись — один вариант, а найденных строк две.
    assert list(options).count("Occupancy rate") == 1
    assert "row matched count=2 via=meaning" in _infos(caplog)


async def test_a_long_catalog_is_chosen_in_two_requests(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    rows = [_fact(f"k{i}", f"Line item {i} total") for i in range(30)]
    rows.append(_fact("occ", "Occupancy rate"))
    parser.rows["job-1"] = rows
    parser.context = _context("occ", "Occupancy rate", "71")
    ranker = FakeRanker().push("books", BOOKS)
    ranker.push_answers(
        {
            "row_1": ("Line item 0 total", {"Line item 0 total": 0.6}),
            "row_2": ("Occupancy rate", {"Occupancy rate": 0.7}),
        }
    )
    ranker.push_answers(_pick("Occupancy rate"))
    ranker.push_answers(_verify(0.9))
    ranker.push("values", _VALUES)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "загрузка отеля")
    first, second, check = _row_calls(ranker)
    assert sorted(first["questions"]) == ["row_1", "row_2"]
    assert list(second["questions"]) == ["row"]
    assert set(second["questions"]["row"]) == {"Line item 0 total", "Occupancy rate"}
    assert list(check["questions"]) == ["verify"]
    assert "row meaning candidates=31 parts=2" in _infos(caplog)
    # Выбор строки не называет себя выбором показателя в логе.
    assert "row parts count=2 rows=31" in _infos(caplog)
    assert not [line for line in _infos(caplog) if line.startswith("metric parts")]
    assert "71" in snap.values["draft"]


# --- строки нет ----------------------------------------------------------------------------------


async def test_an_absent_row_is_said_so_and_names_the_nearest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("Average daily rate")
    ranker.push_answers(_verify(0.05))
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "чистая прибыль на акцию")
    text = snap.values["draft"]
    assert not text.startswith("Не понял")
    assert "строки" in text and "нет" in text
    assert "Average daily rate" in text
    assert _gaps(snap) == ["row_absent"]
    assert snap.values["satisfactory"] is False
    assert snap.values["citations"] == []
    assert "row verify outcome=absent p=0.05" in _infos(caplog)


async def test_an_absent_row_does_not_ask_the_translator() -> None:
    # У ScriptedModel нет ответов: вызов перевода упал бы с AssertionError.
    ranker = _ranker("Average daily rate")
    ranker.push_answers(_verify(0.1))
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "чистая прибыль на акцию")
    assert _gaps(snap) == ["row_absent"]


async def test_a_no_without_a_yes_probability_is_an_absent_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Клиент CLM обязан прислать вероятность только выбранного варианта (clients/ranker.py
    # ``_choice``): ответ «нет» без вероятности «да» — это «строки нет», а не сбой.
    ranker = _ranker("Average daily rate")
    ranker.push_answers({"verify": ("no", {"no": 0.9})})
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "чистая прибыль на акцию")
    assert _gaps(snap) == ["row_absent"]
    assert "row verify outcome=absent p=0.00" in _infos(caplog)


async def test_the_row_the_clm_chose_is_the_leader_on_a_tie() -> None:
    # Лидер — выбор CLM (``choice``), а не наибольшая вероятность с разбором ничьей по подписи.
    ranker = FakeRanker().push("books", BOOKS)
    tie = {"Occupancy rate": 0.5, "Parking income, annual": 0.5}
    ranker.push_answers({"row": ("Occupancy rate", tie)})
    ranker.push_answers(_verify(0.9))
    ranker.push("values", _VALUES)
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "загрузка номерного фонда")
    assert "71" in snap.values["draft"]
    verify = [call for call in _row_calls(ranker) if "verify" in call["questions"]][0]
    assert "Occupancy rate" in verify["questions"]["verify"]["yes"]


async def test_the_absent_reply_says_it_looked_among_rows_with_values() -> None:
    # Заголовки, скрытые и проверочные строки не варианты: «строки нет» — только среди строк
    # со значениями, иначе ответ ложен для вопроса о разделе или заголовке.
    ranker = _ranker("Average daily rate")
    ranker.push_answers(_verify(0.05))
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "чистая прибыль на акцию")
    assert "строк со значениями" in snap.values["draft"]


# --- выбрать нечем -------------------------------------------------------------------------------


async def test_a_failed_clm_falls_back_to_translation_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ответа на «строку по смыслу» тест не задал: для ``FakeRanker`` это сбой CLM.
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("Occupancy rate")
    snap = await _turn(_graph(_hotel(), model, ranker), "загрузка номерного фонда")
    assert "71" in snap.values["draft"]
    assert "row meaning failed stage=pick error=ModelError fallback=translate" in _warnings(caplog)
    assert "row matched count=1 via=translated_labels" in _infos(caplog)


async def test_a_missing_verify_result_can_enter_legacy_translation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_answers(_pick("Occupancy rate"))
    model = ScriptedModel().push_text("Occupancy rate")
    snap = await _turn(_graph(_hotel(), model, ranker), "загрузка номерного фонда")
    assert "71" in snap.values["draft"]
    failed = "row meaning failed stage=verify error=ModelError fallback=translate"
    assert failed in _warnings(caplog)


async def test_a_failed_clm_and_an_unreadable_translation_stay_unclear() -> None:
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("zzz")
    snap = await _turn(_graph(_hotel(), model, ranker), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert _gaps(snap) == ["row_not_found"]


async def test_without_a_ranker_the_old_translation_path_works(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("Occupancy rate")
    snap = await _turn(_graph(_hotel(), model), "загрузка номерного фонда")
    assert "71" in snap.values["draft"]
    assert not any(line.startswith("row meaning") for line in _infos(caplog))

    unclear = await _turn(
        _graph(_hotel(), ScriptedModel().push_text("zzz")), "абракадабра", thread="t2"
    )
    assert unclear.values["draft"].startswith("Не понял, какую строку")
    assert _gaps(unclear) == ["row_not_found"]


async def test_too_many_labels_skip_the_step_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact(f"k{i}", f"Statement {i} entry") for i in range(651)]
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("zzz")
    snap = await _turn(_graph(parser, model, ranker), "абракадабра")
    assert "row meaning skipped reason=too_many_options count=651 candidates=0" in _warnings(caplog)
    assert _row_calls(ranker) == []
    assert _gaps(snap) == ["row_choice_capacity"]
    assert snap.values["satisfactory"] is False


async def test_the_limit_itself_is_still_chosen_by_meaning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact(f"k{i}", f"Statement {i} entry") for i in range(650)]
    ranker = FakeRanker().push("books", BOOKS)
    leaders = {f"Statement {(n - 1) * 25} entry" for n in range(1, 27)}
    ranker.push_answers(
        {f"row_{n}": (label, {label: 0.5}) for n, label in enumerate(sorted(leaders), start=1)}
    )
    ranker.push_answers(_pick("Statement 0 entry"))
    ranker.push_answers(_verify(0.05))
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "абракадабра")
    assert "row meaning candidates=650 parts=26" in _infos(caplog)
    assert _gaps(snap) == ["row_absent"]


# --- слова нашли строку: CLM по смыслу молчит ----------------------------------------------------


async def test_words_that_find_the_row_never_ask_the_meaning_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push("values", _VALUES)
    snap = await _turn(_graph(_hotel(), ScriptedModel(), ranker), "покажи Occupancy rate")
    assert "71" in snap.values["draft"]
    assert _row_calls(ranker) == []
    assert not any(line.startswith("row meaning") for line in _infos(caplog))


async def test_labels_without_two_letters_are_not_options() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row("a", "1", kind="fact"),
        catalog_row("b", "x", kind="fact"),
        _fact("occ", "Occupancy rate"),
    ]
    for row in parser.rows["job-1"]:
        row["disposition"] = None
    ranker = _ranker(None, 0.05)
    await _turn(_graph(parser, ScriptedModel(), ranker), "чистая прибыль на акцию")
    # Единственная подпись: запрос ``row`` не уходит, лидера проверяет ``verify``.
    assert all("row" not in call["questions"] for call in _row_calls(ranker))
    assert "verify" in _row_calls(ranker)[0]["questions"]


# --- настройка -----------------------------------------------------------------------------------


def test_the_verify_floor_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROW_VERIFY_FLOOR", raising=False)
    assert Settings(_env_file=None).row_verify_floor == 0.25
    assert Settings(_env_file=None, row_verify_floor="").row_verify_floor == 0.25
    assert Settings(_env_file=None, row_verify_floor=0.4).row_verify_floor == 0.4
    for bad in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, row_verify_floor=bad)


async def test_the_floor_setting_decides_the_outcome(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker("Occupancy rate")
    ranker.push_answers(_verify(0.3))
    graph = _graph(
        _hotel(), ScriptedModel(), ranker, settings=Settings(_env_file=None, row_verify_floor=0.5)
    )
    snap = await _turn(graph, "загрузка отеля")
    assert _gaps(snap) == ["row_absent"]
    assert "row verify outcome=absent p=0.30" in _infos(caplog)


# --- потребители явного признака ``row_not_found`` -----------------------------------------------


async def test_the_router_row_kind_says_the_row_is_absent() -> None:
    from tests.test_router import _graph as router_graph
    from tests.test_router import _ranker as router_ranker

    ranker = router_ranker("row")
    ranker.push_answers(_verify(0.05))
    from tests.test_router import _ask as router_ask

    snap = await router_ask(router_graph(ranker), "что-то странное")
    assert "такой строки в книге нет" in snap.values["draft"]
    assert "Traffic Evolution" in snap.values["draft"]
    assert _gaps(snap) == ["row_absent"]
    assert snap.values["satisfactory"] is False


async def test_a_metric_menu_still_replaces_an_absent_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tests.test_metric_turn import _analysis, _book, _fas, _ratio
    from tests.test_metric_turn import _graph as metric_graph
    from tests.test_metric_turn import _ranker as metric_ranker
    from tests.test_row_aspect_empty import _turn_metric

    fas = _fas(_analysis([_ratio("2015", 1.5)])).add_metric(
        "adscr", "Среднегодовой DSCR. Подробности после точки"
    )
    ranker = metric_ranker("dscr", {"dscr": 0.40, "icr": 0.30, "adscr": 0.26})
    ranker.push_answers(_verify(0.05))
    snap = await _turn_metric(metric_graph(fas, ranker, ScriptedModel(), _book()))
    assert snap.next == ("ask_user",)
    assert "row_absent" not in _gaps(snap)
    assert "metric ask options=3 reason=row_not_found" in _infos(caplog)
