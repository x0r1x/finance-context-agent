"""Роли операндов операции: план части от CLM, проверка кодом (docs/architecture.md §8).

Книги синтетические. Класс: у доли, отношения и разности есть база и 1..N сравниваемых; кандидатов
находит код, роль каждого и «вместе или по отдельности» выбирает CLM (``FakeRanker.push_plan`` —
верный план), код проверяет план по книге (целое доли доказано формулой ячеек) и считает.
Формулировка вопроса роли не задаёт: связки и падежи речи код не разбирает. План неверный или
неуверенный — уточнение с кандидатами, а не число.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.clients.ranker import Choice, Margins
from finance_context_agent.operations import (
    OP_DIFF,
    OP_RATIO,
    OP_SHARE,
    OperandHints,
    RolePlan,
    composed_of,
    operand_pairs,
)
from finance_context_agent.routing import build_roles, roles_questions, roles_state
from tests.fakes import ScriptedModel, observation
from tests.test_graph import _graph, _ranker, _turn
from tests.test_operations import VALUES, _book, _obs, _row

PARTS = ["Сегмент Альфа", "Сегмент Бета", "Сегмент Гамма", "Сегмент Дельта", "Сегмент Эпсилон"]
TOTAL = "Итого по группе"
MARGINS = Margins(pick_floor=0.6, pick_gap=0.2, menu_floor=0.2, menu_cap=4)


def _rows(count: int, *, structure: bool = False):
    """Части (10, 20, ...) и итог 100; при ``structure`` формула итога складывает части."""
    rows = [_row(f"p{i}", PARTS[i]) for i in range(count)] + [_row("t", TOTAL)]
    seen = {f"p{i}": _obs(f"p{i}", [("2022", str(10 * (i + 1)))]) for i in range(count)}
    total = observation("t", "2022", "100", "B9")
    if structure:
        total["formula"] = {
            "text": "=" + "+".join(f"B{i + 1}" for i in range(count)),
            "precedents": [
                {"cell": f"B{i + 1}", "label": PARTS[i], "depth": 1, "row_key": f"p{i}",
                 "period_id": "2022"}
                for i in range(count)
            ],
        }
    seen["t"] = [total]
    return _book(rows, seen)


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " и " + names[-1]


async def _run(parser, question, hook=None):
    """Ход чтения строк; ``hook(ranker)`` планирует ответы CLM после выбора вида показа."""
    ranker = _ranker(("values", VALUES))
    if hook is not None:
        hook(ranker)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), question)
    return snap, ranker


def _plan(base: str, compared: list[str], **extra: str) -> dict[str, str]:
    return {base: "base", **{name: "compared" for name in compared}, **extra}


# --- исполнение верного плана: любое число операндов, база где угодно ---


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("base_at", ["first", "middle", "last"])
async def test_a_correct_plan_gives_a_share_of_every_part_whatever_the_wording(count, base_at):
    names = [*PARTS[:count]]
    at = {"first": 0, "middle": len(names) // 2, "last": len(names)}[base_at]
    names.insert(at, TOTAL)
    # Вопрос без связок: роли знает только план.
    question = f"Доли за 2022: {_listed(names)}"
    snap, _ = await _run(
        _rows(count), question, lambda r: r.push_plan(_plan(TOTAL, PARTS[:count]))
    )
    text = snap.values["draft"]
    for i in range(count):
        assert f"| 2022 | {10 * (i + 1)}.00 | 100.00 | {10 * (i + 1)}.00% |" in text, text
    assert not snap.values["gaps"], snap.values["gaps"]
    assert snap.values["satisfactory"] is True


@pytest.mark.parametrize("count", [1, 2, 3, 4])
async def test_a_correct_plan_makes_the_total_the_compared_row_when_the_question_says_so(count):
    names = [TOTAL, *PARTS[:count]]
    snap, _ = await _run(
        _rows(count), f"{_listed(names)}: доли за 2022",
        lambda r: r.push_plan(_plan(PARTS[0], [TOTAL, *PARTS[1:count]])),
    )
    assert "| 2022 | 100.00 | 10.00 | 1000.00% |" in snap.values["draft"]
    assert "Доля больше 100%" in snap.values["draft"]


async def test_a_row_the_plan_calls_a_mention_is_not_an_operand():
    snap, _ = await _run(
        _rows(3), f"Доли {_listed([PARTS[0], PARTS[1], PARTS[2], TOTAL])} за 2022",
        lambda r: r.push_plan(_plan(TOTAL, [PARTS[0], PARTS[1]], **{PARTS[2]: "mention"})),
    )
    text = snap.values["draft"]
    assert "доля (Сегмент Альфа от Итого" in text and "доля (Сегмент Бета от Итого" in text
    assert "Сегмент Гамма от" not in text and "от Сегмент Гамма" not in text


@pytest.mark.parametrize("count", [1, 2, 3])
async def test_a_ratio_has_the_compared_rows_as_numerators(count):
    snap, _ = await _run(
        _rows(count), f"Во сколько раз {_listed([TOTAL, *PARTS[:count]])} за 2022",
        lambda r: r.push_plan(_plan(PARTS[0], [TOTAL, *PARTS[1:count]])),
    )
    assert "| 2022 | 100.00 | 10.00 | в 10.00 раз |" in snap.values["draft"]
    assert not snap.values["gaps"]


async def test_a_difference_is_the_compared_row_minus_the_base():
    snap, _ = await _run(
        _rows(1), f"Разница {PARTS[0]} и {TOTAL} за 2022",
        lambda r: r.push_plan(_plan(TOTAL, [PARTS[0]])),
    )
    assert "| 2022 | 10.00 | 100.00 | -90.00 |" in snap.values["draft"]
    snap, _ = await _run(
        _rows(1), f"Разница {PARTS[0]} и {TOTAL} за 2022",
        lambda r: r.push_plan(_plan(PARTS[0], [TOTAL])),
    )
    assert "| 2022 | 100.00 | 10.00 | +90.00 |" in snap.values["draft"]


@pytest.mark.parametrize("count", [2, 3, 4])
async def test_compared_rows_asked_together_are_summed_against_the_base(count):
    snap, _ = await _run(
        _rows(count), f"Какую долю вместе дают {_listed(PARTS[:count])} в {TOTAL} за 2022?",
        lambda r: r.push_plan(_plan(TOTAL, PARTS[:count]), together="together"),
    )
    total = sum(10 * (i + 1) for i in range(count))
    assert f"| 2022 | {total}.00 | 100.00 | {total}.00% |" in snap.values["draft"]
    assert not snap.values["gaps"]
    steps = [s for s in snap.values["steps"] if s.get("operation") == "share"]
    assert len(steps) == 1 and set(steps[0]["operands"]) == {*PARTS[:count], TOTAL}


# --- план неверный или неуверенный: уточнение, а не число ---


@pytest.mark.parametrize("count", [2, 3, 4])
async def test_a_plan_that_the_book_contradicts_asks(count):
    snap, _ = await _run(
        _rows(count, structure=True), f"Доли {_listed([*PARTS[:count], TOTAL])} за 2022",
        lambda r: r.push_plan(_plan(PARTS[0], [*PARTS[1:count], TOTAL])),
    )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "Структура книги" in snap.values["draft"]
    assert "| доля (" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("count", [2, 3, 4])
async def test_an_unsure_plan_asks_with_every_candidate(count):
    names = [*PARTS[:count], TOTAL]
    snap, _ = await _run(
        _rows(count), f"Доли {_listed(names)} за 2022",
        lambda r: r.push_plan(_plan(TOTAL, PARTS[:count]), top=0.4),
    )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert all(f"«{name}»" in snap.values["draft"] for name in names)
    assert "%" not in snap.values["draft"].replace("100%", "")


@pytest.mark.parametrize("count", [2, 3, 4])
async def test_an_unsure_plan_is_not_replaced_by_the_structure_it_asks(count):
    # Книга доказала целое, но группировку и полярность называет только план CLM: нет плана -
    # уточнение без числа.
    snap, _ = await _run(
        _rows(count, structure=True), f"Доли {_listed([*PARTS[:count], TOTAL])} за 2022",
        lambda r: r.push_plan(_plan(TOTAL, PARTS[:count]), top=0.4),
    )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "| доля (" not in snap.values["draft"] and snap.values["satisfactory"] is False


async def test_the_summed_or_separate_choice_is_asked_when_the_plan_is_unsure_about_it():
    sure = {"base": 0.05, "compared": 0.9, "mention": 0.05}
    snap, _ = await _run(
        _rows(3), f"Доли {_listed([*PARTS[:3], TOTAL])} за 2022",
        lambda r: r.push_answers({
            **{f"role_{i}": ("compared", sure) for i in (1, 2, 3)},
            "role_4": ("base", {"base": 0.9, "compared": 0.05, "mention": 0.05}),
            "together": ("separate", {"separate": 0.5, "together": 0.5}),
        }),
    )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "вместе" in snap.values["draft"] and "отдельно" in snap.values["draft"]
    assert "| доля (" not in snap.values["draft"]


async def test_a_failed_model_leaves_only_the_structure_and_logs_it(caplog):
    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        snap, _ = await _run(
            _rows(2), f"Доли {_listed([*PARTS[:2], TOTAL])} за 2022", lambda r: r.fail()
        )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert any("operand roles failed" in r.getMessage() for r in caplog.records)


async def test_a_failed_model_asks_even_when_the_whole_is_proved(caplog):
    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        snap, _ = await _run(
            _rows(2, structure=True), f"Доли {_listed([*PARTS[:2], TOTAL])} за 2022",
            lambda r: r.fail(),
        )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "10.00%" not in snap.values["draft"]
    assert any("operand roles failed" in r.getMessage() for r in caplog.records)


async def test_no_model_at_all_asks_instead_of_guessing_the_direction(caplog):
    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        snap = await _turn(
            _graph(_rows(1), ScriptedModel(), None), f"Разница {PARTS[0]} и {TOTAL} за 2022"
        )
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "+" not in snap.values["draft"] and "-90" not in snap.values["draft"]
    assert any("operand roles skipped reason=no_ranker" in r.getMessage() for r in caplog.records)


# --- одинаковые подписи на разных листах: роль по листу, а не по порядку ---


@pytest.mark.parametrize("swap", [False, True])
async def test_the_same_label_on_two_sheets_takes_roles_from_the_plan(swap):
    parser = _book(
        [_row("a", "Поступления", "Север"), _row("b", "Поступления", "Юг")],
        {"a": _obs("a", [("2022", "20")]), "b": _obs("b", [("2022", "80")])},
    )
    base, part = ("Юг", "Север") if not swap else ("Север", "Юг")
    snap, ranker = await _run(
        parser, "Какая доля Поступления на листе Север в Поступления на листе Юг за 2022?",
        lambda r: r.push_plan({f"Поступления|{base}": "base", f"Поступления|{part}": "compared"}),
    )
    value = {"Север": "20", "Юг": "80"}
    share = f"| 2022 | {value[part]}.00 | {value[base]}.00 |"
    assert share in snap.values["draft"], snap.values["draft"]
    assert any("лист «Север»" in call["state"] for call in ranker.calls), ranker.calls


# --- чистая функция плана ---


def _hints(parts: dict[str, dict[str, set[str]]] | None = None) -> OperandHints:
    return OperandHints({
        name: {p: frozenset(items) for p, items in by_period.items()}
        for name, by_period in (parts or {}).items()
    })


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("kind", [OP_SHARE, OP_RATIO, OP_DIFF])
def test_every_compared_operand_gets_its_own_pair_against_the_base(count, kind):
    names = [f"p{i}" for i in range(count)] + ["whole"]
    roles = RolePlan({**{f"p{i}": "compared" for i in range(count)}, "whole": "base"}, (), False)
    plan = operand_pairs(kind, names, _hints(), ["2022"], roles)
    assert list(plan.pairs) == [(f"p{i}", "whole") for i in range(count)]


def test_a_difference_of_two_rows_without_any_plan_is_not_ordered_by_mention():
    plan = operand_pairs(OP_DIFF, ["a", "b"], _hints(), ["2022"], None)
    assert plan.candidates == ("a", "b") and not plan.pairs


@pytest.mark.parametrize("kind", [OP_SHARE, OP_RATIO, OP_DIFF])
def test_no_plan_and_no_structure_is_a_question_for_every_operation(kind):
    plan = operand_pairs(kind, ["a", "b", "c"], _hints(), ["2022"], None)
    assert plan.candidates == ("a", "b", "c") and plan.reason == "none_visible"
    unsure = RolePlan({}, ("a", "b", "c"), None)
    assert operand_pairs(kind, ["a", "b", "c"], _hints(), ["2022"], unsure).reason == "uncertain"


def test_a_plan_with_two_bases_or_none_is_a_question():
    two = RolePlan({"a": "base", "b": "base", "c": "compared"}, (), False)
    none = RolePlan({"a": "compared", "b": "compared"}, (), False)
    assert operand_pairs(OP_SHARE, ["a", "b", "c"], _hints(), ["p"], two).reason == "roles_shape"
    assert operand_pairs(OP_SHARE, ["a", "b"], _hints(), ["p"], none).reason == "roles_shape"


def test_the_structure_must_hold_for_every_period_of_the_calculation():
    parts = {"t": {"p1": {"a", "b"}, "p2": {"a"}}}
    plan = RolePlan({"a": "compared", "b": "compared", "t": "base"}, (), False)
    names = ["a", "b", "t"]
    assert operand_pairs(OP_SHARE, names, _hints(parts), ["p1"], plan).via == "model"
    unsure = RolePlan({}, ("a", "b", "t"), None)
    assert operand_pairs(OP_SHARE, names, _hints(parts), ["p1"], unsure).candidates
    conflict = RolePlan({"a": "base", "b": "compared", "t": "compared"}, (), False)
    assert operand_pairs(OP_SHARE, names, _hints(parts), ["p1"], conflict).reason == "conflict"
    # Структура молчит по p2: названная планом база принимается, как явный итог.
    assert operand_pairs(OP_SHARE, names, _hints(parts), ["p1", "p2"], plan).via == "model"
    assert operand_pairs(OP_SHARE, names, _hints(parts), ["p1", "p2"], unsure).candidates


def test_composed_of_matches_inputs_by_row_key_not_by_label():
    keys = {"t": "T", "a": "A", "b": "B", "c": "C"}
    parts = composed_of({"t": {"p1": frozenset({"A", "B", "X"})}}, keys)
    assert parts == {"t": {"p1": frozenset({"a", "b"})}}


# --- разбор ответа CLM ---


def _choice(key: str, top: float, keys: tuple[str, ...]) -> Choice:
    rest = (1 - top) / (len(keys) - 1)
    return Choice(key, {k: (top if k == key else rest) for k in keys})


ROLE_KEYS = ("base", "compared", "mention")


def test_a_role_is_taken_only_over_the_margins_and_otherwise_stays_unsure():
    answers = {
        "role_1": _choice("base", 0.9, ROLE_KEYS),
        "role_2": _choice("compared", 0.5, ROLE_KEYS),
        "role_3": _choice("mention", 0.95, ROLE_KEYS),
        "together": _choice("together", 0.9, ("separate", "together")),
    }
    plan = build_roles(answers, ["a", "b", "c"], MARGINS)
    assert plan.roles == {"a": "base", "c": "mention"}
    assert plan.unsure == ("b",) and plan.together is True


def test_a_missing_answer_is_unsure_and_the_together_choice_is_optional():
    plan = build_roles({}, ["a", "b"], MARGINS)
    assert plan.roles == {} and plan.unsure == ("a", "b") and plan.together is None


@pytest.mark.parametrize("count", [1, 2, 3, 26])
def test_the_questions_are_one_per_row_and_the_together_choice_starts_at_three(count):
    questions = roles_questions(count)
    assert [n for n in questions if n.startswith("role_")] == [
        f"role_{i}" for i in range(1, count + 1)
    ]
    assert ("together" in questions) == (count >= 3)


def test_the_state_lists_every_row_with_its_sheet_and_the_asked_operation():
    state = roles_state("Доля A в B?", ["share"], [("A", "Север"), ("B", "")])
    assert "Вопрос: Доля A в B?" in state and "доля" in state
    assert "1. «A», лист «Север»" in state and "2. «B»" in state
    assert "лист" not in state.splitlines()[-1]


# --- формулировка роли не задаёт: тот же план при любом обороте и любой связке ---

WORDINGS = [
    "Какой процент от {b} дают {p}",
    "{p} приходится на {b}: какая доля",
    "Какая доля {p} не входит в {b}",
    "Доля {p} относительно {b}, если считать по-другому",
    "{p} представляют собой в совокупности какую долю от {b}",
]


@pytest.mark.parametrize("wording", WORDINGS)
@pytest.mark.parametrize("count", [1, 2, 3])
async def test_the_plan_not_the_wording_names_the_roles(wording, count):
    question = wording.format(b=TOTAL, p=_listed(PARTS[:count])) + " за 2022?"
    snap, ranker = await _run(
        _rows(count), question, lambda r: r.push_plan(_plan(TOTAL, PARTS[:count]))
    )
    for i in range(count):
        assert f"| 2022 | {10 * (i + 1)}.00 | 100.00 | {10 * (i + 1)}.00% |" in snap.values["draft"]
    # CLM видит вопрос целиком: отрицание и связку читает она, а не код.
    assert any(f"Вопрос: {question}" in call["state"] for call in ranker.calls)


@pytest.mark.parametrize("mid", ["меньше чем", "ниже в сравнении с"])
async def test_a_difference_keeps_the_sign_the_plan_gives(mid):
    question = f"На сколько {PARTS[0]} {mid} {TOTAL} за 2022?"
    snap, _ = await _run(
        _rows(1), question, lambda r: r.push_plan(_plan(TOTAL, [PARTS[0]]))
    )
    assert "| 2022 | 10.00 | 100.00 | -90.00 |" in snap.values["draft"]


# --- края ---


@pytest.mark.parametrize("extra", [1, 3])
def test_a_pair_names_the_periods_beyond_its_calculation_cap(extra):
    from finance_context_agent.aggregates import CALC_CAP
    from finance_context_agent.operations import operation_outcome

    names = ["Комиссия", "Сборы"]
    rows = {n: [(str(1800 + i), v) for i in range(CALC_CAP + extra)]
            for n, v in zip(names, ["20", "80"], strict=True)}
    roles = RolePlan({"Комиссия": "compared", "Сборы": "base"}, (), None)
    out = operation_outcome([OP_SHARE], names, rows, {}, str, roles=roles)
    assert "operation_periods_cut" in out.gaps
    assert str(1800 + CALC_CAP + extra - 1) in out.text


@pytest.mark.parametrize("missing", [("Пошлина", "Сборы"), ("Аренда", "Взносы"), ("Сборы",)])
def test_a_failed_pair_names_its_own_operands_even_if_a_neighbor_succeeded(missing):
    from finance_context_agent.operations import operation_outcome

    parts = ["Пошлина", "Сборы", "Аренда", "Взносы"]
    names = [*parts, "Поступления"]
    roles = RolePlan({**dict.fromkeys(parts, "compared"), "Поступления": "base"}, (), False)
    series = {n: [("2022", None if n in missing else "80")] for n in names}
    out = operation_outcome([OP_SHARE], names, series, {}, str, roles=roles)
    assert len(out.calc_steps) == len(parts) - len(missing)
    for name in missing:
        assert f"«{name}»" in out.text, out.text
    assert len(set(out.gaps)) >= len(missing), out.gaps


@pytest.mark.parametrize("count", [9, 10, 13])
async def test_the_count_of_unshown_candidates_passes_the_grounding_of_the_answer(count):
    names = [f"Статья {chr(1040 + i)}" for i in range(count)]
    parser = _book(
        [_row(f"s{i}", name) for i, name in enumerate(names)],
        {f"s{i}": _obs(f"s{i}", [("2022", "40")]) for i in range(count)},
    )
    snap, _ = await _run(
        parser, f"Какая доля по строкам {_listed(names)} за 2022?",
        lambda r: r.push_plan(dict.fromkeys(names, "compared"), top=0.4),
    )
    draft = snap.values["draft"]
    assert f"и ещё {count - 8}" in draft, draft
    assert not any(str(g).startswith("number:") for g in snap.values["gaps"]), snap.values["gaps"]


# --- структура прочитана не до конца: ответ называет причину ---


@pytest.mark.parametrize("reason,word", [
    ("depth", "глубин"), ("reads", "лимит чтений"), ("failed", "не удалось прочитать"),
])
def test_an_unread_structure_is_named_in_the_clarification(reason, word):
    from finance_context_agent.operations import operand_hints, operation_outcome

    names = ["a", "b", "t"]
    out = operation_outcome(
        [OP_SHARE], names, {n: [("2022", "1")] for n in names}, {}, str,
        hints=operand_hints(unread=(reason,)),
    )
    assert word in out.text and "operation_base_unclear" in out.gaps


# --- явный итог без доказанной суммы допустим как база, если её назвал план ---


@pytest.mark.parametrize("formula", ["=B5+B6-B7", ""])
async def test_a_net_or_manual_total_is_a_valid_base_when_the_plan_names_it(formula):
    rows = [_row("a", "Сборы"), _row("b", "Взносы"), _row("t", "Чистые поступления")]
    values = {row["row_key"]: [observation(row["row_key"], "2022", value, f"B{idx}",
                                          label=row["label"])]
              for idx, (row, value) in enumerate(zip(rows, ["20", "30", "40"], strict=True), 5)}
    if formula:
        values["t"][0]["formula"] = {
            "text": formula,
            "precedents": [{"row_key": k, "label": label, "cell": f"B{i}", "depth": 1,
                            "period_id": "2022"}
                           for i, (k, label) in enumerate(
                               [("a", "Сборы"), ("b", "Взносы"), ("x", "Прочие")], 5)],
        }
    snap, _ = await _run(
        _book(rows, values), "Какая доля Сборы и Взносы в Чистые поступления за 2022?",
        lambda r: r.push_plan(_plan("Чистые поступления", ["Сборы", "Взносы"])),
    )
    draft = snap.values["draft"]
    assert "50.00%" in draft and "75.00%" in draft and snap.values["satisfactory"], draft


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize(
    "template",
    ["Какую долю вместе дают {a} в {t} за 2022", "Какая доля {a} не входит в {t} за 2022"],
)
async def test_no_plan_means_no_number_whatever_the_book_proves(count, template):
    # Книга доказала целое, но «вместе» и «не входит» знает только CLM: без плана — вопрос.
    question = template.format(a=" и ".join(PARTS[:count]), t=TOTAL)
    snap, _ = await _run(_rows(count, structure=True), question, lambda r: r.fail())
    assert "operation_base_unclear" in snap.values["gaps"], snap.values["draft"]
    assert "%" not in snap.values["draft"] and snap.values["satisfactory"] is False
