"""«Почему» про строку: входы строки или строки, которые её читают (фаза 6б).

Трассы — настоящие ответы парсера на книге halyard (origin ``Model!D27``, глубина 2), подписи
строк — из каталога этой книги. Парсер отвечает на ``from=<ячейка>``, агент спрашивает по ключу
строки: в тестах ``origin`` документа заменён ключом строки, остальное — как ответил парсер.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph, walk_trace, why_direction
from finance_context_agent.routing import WHY_DIRECTION_CRITERIA
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, observation
from tests.test_router import BOOKS, JOB, _ask, _reply

FIXTURES = Path(__file__).parent / "fixtures"
ORIGIN = "Model|27|Model!r1"
FLOOR = Settings(_env_file=None).why_direction_floor
SWEEP = "Почему Cash available for sweep такой маленький?"
AFTER_MANDATORY = "Cash available after mandatory payments"
INPUT_MARK = "введённое значение"

# Подписи строк из каталога halyard (row_key строки трассы -> подпись, лист, раздел).
ROWS = {
    "Model|27|Model!r1": ("Cash available for sweep", "Model", "Cash flow"),
    "Model|26|Model!r1": (AFTER_MANDATORY, "Model", "Cash flow"),
    "Model|49|Model!r1": ("Repayment", "Model", "Revolver"),
    "Assumptions|11|Assumptions!r1": ("Excess cash flow sweep", "Assumptions", "Transaction"),
    "Model|29|Model!r1": ("Ending cash", "Model", "Cash flow"),
    "Model|24|Model!r1": ("Free cash flow (pre debt repayment)", "Model", "Cash flow"),
    "Assumptions|10|Assumptions!r1": ("Minimum cash", "Assumptions", "Transaction"),
    "Model|25|Model!r1": ("Mandatory amortization", "Model", "Cash flow"),
    "Model|47|Model!r1": ("Opening balance", "Model", "Revolver"),
    "Model|37|Model!r1": ("Optional prepayment", "Model", "Term Loan B"),
    "Model|44|Model!r1": ("Optional prepayment", "Model", "Senior Notes"),
    "Model|28|Model!r1": ("Optional prepayments", "Model", "Cash flow"),
    "Model|38|Model!r1": ("Closing balance", "Model", "Term Loan B"),
    "Model|45|Model!r1": ("Closing balance", "Model", "Senior Notes"),
}
METRIC = "dscr"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture, level: int = 0) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _trace(direction: str, **change: Any) -> dict[str, Any]:
    document = _fixture(f"trace_{direction}_halyard_D27.json")
    document["origin"] = ORIGIN
    document.update(change)
    return document


def _fact(key: str, label: str, sheet: str, section: str) -> dict[str, Any]:
    return {
        "row_key": key,
        "label": label,
        "sheet": sheet,
        "label_path": [section],
        "disposition": None,
        "kind": "fact",
        "axis_ids": [],
    }


def _parser(**changes: dict[str, Any]) -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [_fact(key, *meta) for key, meta in ROWS.items()]
    for direction in ("precedents", "dependents"):
        document = changes.get(direction) or _trace(direction)
        parser.direction_traces[(JOB, ORIGIN, direction)] = document
    parser.observations[(JOB, "Model|26|Model!r1")] = [
        observation("Model|26|Model!r1", "value-d", "29.8", "D26", label=AFTER_MANDATORY)
    ]
    parser.observations[(JOB, "Assumptions|11|Assumptions!r1")] = [
        observation(
            "Assumptions|11|Assumptions!r1",
            "value",
            "1",
            "C11",
            label="Excess cash flow sweep",
        )
    ]
    # Полный обход читает значения всех восьми входов, включая косвенные.
    for key, cell in [
        ("Model|49|Model!r1", "D49"), ("Model|29|Model!r1", "C29"),
        ("Model|24|Model!r1", "D24"), ("Assumptions|10|Assumptions!r1", "C10"),
        ("Model|25|Model!r1", "D25"), ("Model|47|Model!r1", "D47"),
    ]:
        parser.observations[JOB, key] = [observation(key, "value", "0", cell)]
    return parser


def _graph(
    ranker: FakeRanker,
    parser: FakeParser,
    *,
    fas: FakeFas | None = None,
    router: bool = True,
    rows: int = 8,
    model: ScriptedModel | None = None,
):
    return build_graph(
        parser,
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=router, max_dependent_rows=rows),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _direction(key: str, p: float) -> dict[str, tuple[str, dict[str, float]]]:
    """Ответ CLM на вопрос направления: выбран ``key`` с вероятностью ``p``."""
    other = "dependents" if key == "precedents" else "precedents"
    return {"direction": (key, {key: p, other: 1 - p})}


def _why(then: str = "none") -> FakeRanker:
    """Проверка темы и роутер: ``why`` без показателя."""
    return FakeRanker().push("books", BOOKS).push_route("why", then=then)


def _direction_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "direction" in call.get("questions", {})]


def _words(key: str, p: float = 0.9) -> dict[str, tuple[str, dict[str, float]]]:
    others = [item for item in ("1", "2", "new") if item != key]
    return {"words": (key, {key: p, **{item: (1 - p) / 2 for item in others}})}


# --- ход «из чего считается строка» ------------------------------------------------------------


async def test_the_inputs_of_the_sweep_row_not_the_rows_that_read_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), SWEEP)
    text = snap.values["draft"]
    assert text.startswith("Из чего считается строка «Cash available for sweep».")
    assert "Прямые входы" in text
    assert AFTER_MANDATORY in text
    assert "Repayment" in text
    assert "Excess cash flow sweep" in text
    # Optional prepayment сама читает sweep: это зависимая строка, а не вход.
    assert "Optional prepayment" not in text
    assert "Прямые зависимости" not in text
    assert parser.trace_calls == [
        {"job_id": JOB, "origin": ORIGIN, "direction": "precedents", "depth": 2}
    ]
    assert "why direction outcome=chosen chosen=precedents p=0.90" in _lines(caplog)
    walk = [line for line in _lines(caplog) if line.startswith("trace walk ")]
    assert walk == [
        "trace walk direction=precedents nodes=9 edges=9 stopped=input rows=8 blank=0 unexpanded=4"
    ]
    assert "маленький" not in "\n".join(_lines(caplog))


async def test_an_input_is_marked_and_deeper_inputs_go_under_their_row() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser()), SWEEP)
    text = snap.values["draft"]
    direct, _, deeper = text.partition("Входы через")
    assert f"Excess cash flow sweep\n\n{INPUT_MARK}" in direct
    # Входы глубже первого шага — под строкой, через которую достигнуты.
    assert f"Входы через {AFTER_MANDATORY}" in text
    assert "Входы через Repayment\n\nOpening balance" in text
    assert "Ending cash" in deeper
    # Minimum cash (Assumptions!C10) — тоже вход, глубже первого шага.
    assert text.count(INPUT_MARK) == 2
    # Вычисляемая строка без пометки.
    assert f"{AFTER_MANDATORY}\n\n{INPUT_MARK}" not in text
    step = next(step for step in snap.values["steps"] if step.get("kind") == "tool")
    assert step["name"] == "trace_precedents"
    assert step["direction"] == "precedents"


@pytest.mark.parametrize("payload", [
    {}, {"observations": {}}, {"observations": [{}]},
    {"observations": [observation("other", "value", "93", "B5")]},
])
async def test_an_invalid_input_read_leaves_a_gap_and_other_inputs(payload, monkeypatch) -> None:
    parser = _parser()
    read = parser.get_observations
    key = "Model|26|Model!r1"

    async def broken(*args, **kwargs):
        result = await read(*args, **kwargs)
        return payload if kwargs["row_key"] == key else result

    monkeypatch.setattr(parser, "get_observations", broken)
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, parser), SWEEP)
    assert f"observation:{key}" in snap.values["gaps"]
    assert "29.8" not in snap.values["draft"] and "| 1 |" in snap.values["draft"]
    assert "| 93 |" not in snap.values["draft"]
    assert len(parser.observation_calls) == 8


async def test_the_numbers_of_the_inputs_pass_the_same_check_as_dependents() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser()), SWEEP)
    text = snap.values["draft"]
    assert "29.8" in text
    # Значение входа взято из наблюдения книги, а не придумано текстом.
    cells = {item["cell"] for item in snap.values["evidence"] if "cell" in item}
    assert cells == set() or {"D26", "C11"} <= cells
    # Ответ неполный (нераскрытые узлы глубины 2), но цифры сверены: других gaps нет.
    assert [gap for gap in snap.values["gaps"] if not gap.startswith("trace:")] == []


def _small_trace(nodes: list[dict], edges: list[dict], stopped: str = "input") -> dict[str, Any]:
    return {
        "origin": ORIGIN,
        "direction": "precedents",
        "depth": 2,
        "stopped": stopped,
        "nodes": nodes,
        "edges": edges,
    }


def _cell(node_id: str, row_key: str, depth: int, node_type: str) -> dict[str, Any]:
    sheet, addr = node_id.split("!")
    return {
        "node_id": node_id,
        "sheet": sheet,
        "addr": addr,
        "row_key": row_key,
        "node_type": node_type,
        "depth": depth,
    }


_ORIGIN_CELL = _cell("Model!D27", ORIGIN, 0, "calculated")
_INPUT_CELL = _cell("Assumptions!C11", "Assumptions|11|Assumptions!r1", 1, "input")


async def test_the_complete_input_walk_has_no_gap_when_every_leaf_is_an_input() -> None:
    # stopped=input — норма обхода входов; полный он, только если нераскрытых узлов нет.
    document = _small_trace(
        [_ORIGIN_CELL, _INPUT_CELL],
        [{"source": "Model!D27", "target": "Assumptions!C11", "kind": "cross_sheet"}],
    )
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser(precedents=document)), SWEEP)
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("trace:")]
    assert snap.values["satisfactory"] is True


async def test_stopped_input_does_not_hide_nodes_the_walk_did_not_expand(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Настоящая трасса halyard: stopped=input, но узлы глубины 2 (C29, D24, D25, D47) не раскрыты.
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser()), SWEEP)
    assert "trace:depth" in snap.values["gaps"]
    assert "Обход входов остановлен на глубине" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    walk = [line for line in _lines(caplog) if line.startswith("trace walk ")]
    assert walk[0].endswith("blank=0 unexpanded=4")


async def test_a_blank_reference_is_named_with_a_gap() -> None:
    # =A1+B5, B5 пустая: ссылка на пустую ячейку видна в ответе.
    document = _small_trace(
        [_ORIGIN_CELL, _INPUT_CELL],
        [
            {"source": "Model!D27", "target": "Assumptions!C11", "kind": "cross_sheet"},
            {"source": "Model!D27", "target": "Model!B5", "kind": "ref"},
        ],
    )
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser(precedents=document)), SWEEP)
    assert "Ссылок на пустые ячейки: 1" in snap.values["draft"]
    assert "trace:blank" in snap.values["gaps"]


async def test_only_blank_references_do_not_say_no_inputs_were_found() -> None:
    document = _small_trace(
        [_ORIGIN_CELL],
        [{"source": "Model!D27", "target": "Model!B5", "kind": "ref"}],
        stopped="complete",
    )
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser(precedents=document)), SWEEP)
    assert "не найдено подтверждённых входов" not in snap.values["draft"]
    assert "Ссылок на пустые ячейки: 1" in snap.values["draft"]
    assert "trace:blank" in snap.values["gaps"]


async def test_an_input_walk_cut_by_the_depth_names_the_gap() -> None:
    parser = _parser(precedents=_trace("precedents", stopped="depth"))
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, parser), SWEEP)
    assert "trace:depth" in snap.values["gaps"]
    assert "Обход входов остановлен на глубине" in snap.values["draft"]


async def test_the_rows_cap_is_named_for_inputs_too() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser(), rows=4), SWEEP)
    assert "trace:rows" in snap.values["gaps"]
    assert "Показаны 4 из 8 найденных" in snap.values["draft"]


# --- направление решает CLM -------------------------------------------------------------------


async def test_the_dependents_direction_answers_with_the_rows_that_read_the_row() -> None:
    ranker = _why().push_answers(_direction("dependents", 0.9))
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), "Отчего Cash available for sweep такой маленький?")
    text = snap.values["draft"]
    assert "Прямые зависимости" in text
    assert "Optional prepayment" in text
    assert AFTER_MANDATORY not in text
    assert parser.trace_calls[0]["direction"] == "dependents"


async def test_what_affects_the_row_is_asked_for_inputs_by_the_model_not_by_words() -> None:
    # «что влияет на X» — это входы X; слова «на что влия» тут нет.
    question = "Что влияет на Cash available for sweep?"
    ranker = _why().push_answers(_direction("precedents", 0.8))
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), question)
    assert len(_direction_calls(ranker)) == 1
    assert AFTER_MANDATORY in snap.values["draft"]
    assert parser.trace_calls[0]["direction"] == "precedents"


async def test_what_depends_on_the_row_is_dependents_by_the_model() -> None:
    question = "Что зависит от Cash available for sweep?"
    ranker = _why().push_answers(_direction("dependents", 0.8))
    snap = await _ask(_graph(ranker, _parser()), question)
    assert "Optional prepayment" in snap.values["draft"]
    assert len(_direction_calls(ranker)) == 1


async def test_on_what_it_affects_is_dependents_without_a_model_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Прямая фраза «на что влияет» — зависимые строки, один раз и в одном месте (wants_influence).
    ranker = _why()
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), "На что влияет Cash available for sweep?")
    assert "Optional prepayment" in snap.values["draft"]
    assert _direction_calls(ranker) == []
    assert parser.trace_calls[0]["direction"] == "dependents"
    assert "why direction outcome=words chosen=dependents via=words" in _lines(caplog)


async def test_the_direction_question_shows_the_row_and_the_question_to_the_model() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    await _ask(_graph(ranker, _parser()), SWEEP)
    (call,) = _direction_calls(ranker)
    assert call["state"] == f"Строка книги: «Cash available for sweep»\nВопрос: {SWEEP}"
    assert call["questions"]["direction"] == WHY_DIRECTION_CRITERIA


async def test_a_row_that_is_not_in_the_book_does_not_ask_for_a_direction() -> None:
    ranker = _why()
    model = ScriptedModel().push_text("перевод")
    parser = _parser()
    await _ask(_graph(ranker, parser, model=model), "Почему Totally unknown line такая?")
    assert _direction_calls(ranker) == []
    assert parser.trace_calls == []


async def test_the_fallback_after_a_failed_analysis_asks_for_the_direction_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = FakeFas().add_metric(METRIC, "Коэффициент покрытия обслуживания долга")

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(502, "dependency_unavailable", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", metric="dscr")
        .push_answers({"named": ("yes", {"yes": 0.9, "no": 0.1})})
        .push_answers(_direction("precedents", 0.9))
    )
    parser = _parser()
    snap = await _ask(_graph(ranker, parser, fas=fas), SWEEP)
    assert "router path=why fallback=influence reason=fas_error status=502" in " ".join(
        _lines(caplog, logging.WARNING)
    )
    assert AFTER_MANDATORY in snap.values["draft"]
    assert parser.trace_calls[0]["direction"] == "precedents"
    assert len(_direction_calls(ranker)) == 1


async def test_without_the_router_a_why_question_is_not_a_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Правила по словам: «на что влияет» — зависимые строки (как раньше), остальное «почему» идёт
    # циклом модели, и модель трассу не вызывает: направлению решать некому, меню не нужно.
    parser = _parser()
    model = ScriptedModel().push_text("Ответ модели.")
    ranker = FakeRanker().push("books", BOOKS)
    await _ask(_graph(ranker, parser, router=False, model=model), SWEEP)
    assert parser.trace_calls == []
    assert _direction_calls(ranker) == []


# --- меню направления --------------------------------------------------------------------------


async def _menu(question: str = SWEEP, p: float = 0.3, *, then: str = "none"):
    ranker = _why(then).push_answers(_direction("precedents", p))
    parser = _parser()
    graph = _graph(ranker, parser, model=ScriptedModel().push_text("Ответ модели."))
    snap = await _ask(graph, question)
    return graph, ranker, parser, snap


async def test_below_the_floor_the_person_gets_a_two_item_text_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _graph_, _ranker, parser, snap = await _menu(p=FLOOR - 0.01)
    menu = snap.values["user_question"]
    assert "1. из чего считается строка «Cash available for sweep»" in menu
    assert "2. на что строка «Cash available for sweep» влияет" in menu
    assert "0" not in menu.replace("«", "")
    assert snap.values["ask"]["kind"] == "why_direction"
    assert snap.values["ask"]["origin"] == ORIGIN
    assert parser.trace_calls == []
    menu_log = f"why direction outcome=menu chosen=- p={FLOOR - 0.01:.2f} floor={FLOOR:.2f}"
    assert menu_log in _lines(caplog)


async def test_at_the_floor_the_direction_is_taken(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _why().push_answers(_direction("dependents", FLOOR))
    snap = await _ask(_graph(ranker, _parser()), SWEEP)
    assert snap.values["ask"] == {}
    assert "Optional prepayment" in snap.values["draft"]


@pytest.mark.parametrize(
    ("reply", "direction", "present", "absent"),
    [
        ("1", "precedents", AFTER_MANDATORY, "Optional prepayment"),
        ("2", "dependents", "Optional prepayment", AFTER_MANDATORY),
        (
            "на что строка «Cash available for sweep» влияет",
            "dependents",
            "Optional prepayment",
            AFTER_MANDATORY,
        ),
    ],
)
async def test_a_number_or_the_exact_label_picks_the_direction(
    reply: str,
    direction: str,
    present: str,
    absent: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph, ranker, parser, _snap = await _menu()
    snap = await _reply(graph, reply)
    assert present in snap.values["draft"]
    assert absent not in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert parser.trace_calls[-1]["direction"] == direction
    assert f"ask answered kind=why_direction choice={direction} via=code" in _lines(caplog)
    # Номер и подпись разбирает код: CLM слов не зовётся.
    assert not [call for call in ranker.calls if "words" in call.get("questions", {})]


@pytest.mark.parametrize(
    ("reply", "key", "direction"),
    [
        ("из чего считается", "1", "precedents"),
        ("на что влияет", "2", "dependents"),
        ("входы", "1", "precedents"),
    ],
)
async def test_words_pick_the_direction_through_the_model(
    reply: str, key: str, direction: str, caplog: pytest.LogCaptureFixture
) -> None:
    graph, ranker, parser, _snap = await _menu()
    ranker.push_answers(_words(key))
    snap = await _reply(graph, reply)
    assert parser.trace_calls[-1]["direction"] == direction
    assert snap.values["ask"] == {}
    (call,) = [c for c in ranker.calls if "words" in c.get("questions", {})]
    assert set(call["questions"]["words"]) == {"1", "2", "new"}
    assert f"pick by_words outcome=chosen p=0.90 kind=why_direction key={key}" in _lines(caplog)
    assert f"ask answered kind=why_direction choice={direction} via=words" in _lines(caplog)


async def test_a_new_question_instead_of_a_choice_is_a_new_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph, ranker, parser, _snap = await _menu()
    ranker.push_answers(_words("new"))
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})}).push_route("other")
    snap = await _reply(graph, "Что в книге вообще?")
    assert parser.trace_calls == []
    assert snap.values["question"] == "Что в книге вообще?"
    assert snap.values["ask"] == {}
    assert "ask closed reason=not_a_choice kind=why_direction" in _lines(caplog)


async def test_a_number_outside_the_menu_is_a_new_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph, ranker, parser, _snap = await _menu()
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})}).push_route("other")
    snap = await _reply(graph, "7")
    assert parser.trace_calls == []
    assert snap.values["question"] == "7"
    assert "ask closed reason=not_a_choice kind=why_direction" in _lines(caplog)


async def test_a_failed_model_gives_the_menu_and_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _why()
    ranker.fail()
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), SWEEP)
    assert snap.values["ask"]["kind"] == "why_direction"
    assert parser.trace_calls == []
    warnings = _lines(caplog, logging.WARNING)
    assert any(
        line.startswith("why direction outcome=failed chosen=- p=0.00") for line in warnings
    )


async def test_a_failed_menu_choice_still_lets_the_number_work() -> None:
    ranker = _why()
    ranker.fail()
    parser = _parser()
    graph = _graph(ranker, parser)
    await _ask(graph, SWEEP)
    snap = await _reply(graph, "1")
    assert AFTER_MANDATORY in snap.values["draft"]


@pytest.mark.parametrize("reply", ["1", "2"])
async def test_the_second_part_is_named_after_the_menu_and_without_it(reply: str) -> None:
    # «и ещё один показатель»: ход «почему» её не выполняет ни сразу, ни после меню.
    direct = _why("metric").push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(direct, _parser()), SWEEP)
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    graph, _ranker, _parser_, paused = await _menu(then="metric")
    assert paused.values["ask"]["then"] == "metric"
    snap = await _reply(graph, reply)
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]


async def test_the_menu_survives_to_the_next_message_and_is_not_asked_twice() -> None:
    graph, ranker, parser, snap = await _menu()
    assert snap.next == ("ask_user",)
    snap = await _reply(graph, "1")
    assert snap.next == ()
    assert len(_direction_calls(ranker)) == 1
    assert [call["direction"] for call in parser.trace_calls] == ["precedents"]


# --- обход в обе стороны: одно правило ---------------------------------------------------------


def _doc(direction: str, nodes: list[dict], edges: list[dict], **extra: Any) -> dict[str, Any]:
    return {
        "origin": "r0",
        "direction": direction,
        "depth": 2,
        "stopped": "complete",
        "nodes": nodes,
        "edges": edges,
        **extra,
    }


def _walk(direction: str, nodes: list[dict], edges: list[dict]) -> dict[str, Any]:
    return walk_trace(_doc(direction, nodes, edges), origin="r0", depth=2, direction=direction)


def _node(node_id: str, row_key: str, depth: int, node_type: str = "calculated") -> dict[str, Any]:
    sheet, addr = node_id.split("!")
    return {
        "node_id": node_id,
        "sheet": sheet,
        "addr": addr,
        "row_key": row_key,
        "node_type": node_type,
        "depth": depth,
    }


def test_the_same_edges_read_in_opposite_ways_by_direction() -> None:
    nodes = [_node("S!A1", "r0", 0), _node("S!B1", "r1", 1)]
    edges = [{"source": "S!A1", "target": "S!B1", "kind": "ref"}]
    forward = _walk("precedents", nodes, edges)
    assert [row["row_key"] for row in forward["rows"]] == ["r1"]
    # В обратном направлении от r0 никто не читает: тот же граф, другой ответ.
    back = _walk("dependents", nodes, edges)
    assert back["rows"] == []


def test_a_document_of_the_other_direction_is_a_schema_failure() -> None:
    nodes = [_node("S!A1", "r0", 0)]
    document = _doc("dependents", nodes, [])
    assert walk_trace(document, origin="r0", depth=2, direction="precedents")["schema"] is True
    assert walk_trace(document, origin="r0", depth=2, direction="both")["schema"] is True


def test_a_precedents_range_links_its_members_and_counts_the_cut() -> None:
    nodes = [
        _node("S!A1", "r0", 0),
        _node("S!C5", "r5", 1),
        _node("S!C6", "r5", 1),
        _node("S!Z9", "r9", 1),
    ]
    edges = [
        {
            "source": "S!A1",
            "target": "S!C5:C60",
            "kind": "range",
            "members_total": 56,
            "members_shown": 2,
        }
    ]
    walked = _walk("precedents", nodes, edges)
    assert [row["row_key"] for row in walked["rows"]] == ["r5"]
    # Z9 вне границ диапазона, связи с ним нет.
    assert walked["unreached"] == ["r9"]
    assert "trace:members" in walked["gaps"]
    assert "показано 2 из 56" in " ".join(walked["texts"])


def test_a_full_range_has_no_cut_gap() -> None:
    nodes = [_node("S!A1", "r0", 0), _node("S!C5", "r5", 1)]
    edges = [
        {
            "source": "S!A1",
            "target": "S!C5:C6",
            "kind": "range",
            "members_total": 2,
            "members_shown": 2,
        }
    ]
    walked = _walk("precedents", nodes, edges)
    assert walked["gaps"] == []
    assert [row["row_key"] for row in walked["rows"]] == ["r5"]


def test_an_edge_to_a_blank_cell_is_counted_and_is_not_a_gap() -> None:
    nodes = [_node("S!A1", "r0", 0)]
    edges = [{"source": "S!A1", "target": "S!B1", "kind": "ref"}]
    walked = _walk("precedents", nodes, edges)
    assert walked["gaps"] == []
    assert walked["blank"] == 1


def test_an_input_row_is_marked_only_when_every_reached_cell_is_an_input() -> None:
    nodes = [
        _node("S!A1", "r0", 0),
        _node("S!B1", "r1", 1, "input"),
        _node("S!B2", "r2", 1, "input"),
        _node("S!C2", "r2", 1, "calculated"),
    ]
    edges = [
        {"source": "S!A1", "target": "S!B1", "kind": "ref"},
        {"source": "S!A1", "target": "S!B2", "kind": "ref"},
        {"source": "S!A1", "target": "S!C2", "kind": "ref"},
    ]
    walked = _walk("precedents", nodes, edges)
    by_key = {row["row_key"]: row["input"] for row in walked["rows"]}
    assert by_key == {"r1": True, "r2": False}


# --- сам вопрос CLM ----------------------------------------------------------------------------


async def test_why_direction_outcomes_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    ranker = FakeRanker().push_answers(_direction("dependents", 0.9))
    assert await why_direction(ranker, "Q", "Row", FLOOR) == ("dependents", "chosen")
    ranker = FakeRanker().push_answers(_direction("dependents", 0.4))
    assert await why_direction(ranker, "Q", "Row", FLOOR) == ("", "menu")
    assert await why_direction(FakeRanker().fail(), "Q", "Row", FLOOR) == ("", "failed")
    assert await why_direction(None, "Q", "Row", FLOOR) == ("", "failed")
    unknown = FakeRanker().push_answers({"direction": ("both", {"both": 0.99})})
    assert await why_direction(unknown, "Q", "Row", FLOOR) == ("", "failed")
    lines = _lines(caplog)
    assert "why direction outcome=chosen chosen=dependents p=0.90" in lines
    assert "why direction outcome=menu chosen=- p=0.40 floor=0.80" in lines
    warnings = _lines(caplog, logging.WARNING)
    assert sum(line.startswith("why direction outcome=failed") for line in warnings) == 3


def test_the_direction_floor_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHY_DIRECTION_FLOOR", raising=False)
    assert Settings(_env_file=None).why_direction_floor == 0.8
    assert Settings(_env_file=None, why_direction_floor="").why_direction_floor == 0.8
    assert Settings(_env_file=None, why_direction_floor=0.7).why_direction_floor == 0.7


async def test_explicit_cell_sources_walk_the_row_to_inputs() -> None:
    settings = Settings(_env_file=None)
    parser = _parser(precedents=_trace("precedents", depth=settings.trace_deep_depth))
    ranker = _why()
    snap = await _ask(
        _graph(ranker, parser),
        "Покажи Cash available for sweep и укажи, из каких ячеек он получился",
    )

    assert parser.trace_calls == [
        {
            "job_id": JOB,
            "origin": ORIGIN,
            "direction": "precedents",
            "depth": settings.trace_deep_depth,
        }
    ]
    assert _direction_calls(ranker) == []
    assert INPUT_MARK in snap.values["draft"]
    assert snap.values["satisfactory"] is True
