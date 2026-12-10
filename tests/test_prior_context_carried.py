"""Слоты из прошлого хода, пятый круг: частично названный период, операция над значениями, потолок.

Классы, а не примеры ревью: всё, что ход взял из прошлого вопроса, а не из слов человека, названо в
ответе (в том числе год к «за Q4» и «в четвёртом», предметы и периоды значений); сброс контекста
по потолку не теряет предметы молча; сбой чтения слотов называется в логе.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.coverage import carried_of
from finance_context_agent.prior_context import (
    MAX_PERIODS,
    MAX_SUBJECTS,
    carried_note,
    context_of,
    continue_question,
    operation_over_confirmed,
)
from tests.fakes import observation
from tests.test_prior_context import _ctx
from tests.test_router import JOB
from tests.test_values_operation import _book, _follow

OPERATIONS = [("diff", "разница"), ("share", "доля"), ("change", "изменение")]


# --- слот периода назван не целиком ---


@pytest.mark.parametrize(("previous", "question", "expected", "year"), [
    (["q2 2026"], "А в четвёртом?", "q4 2026", "2026"),
    (["q2 2026"], "А за Q4?", "q4 2026", "2026"),
    (["q1 2024"], "А в третьем квартале?", "q3 2024", "2024"),
    (["q3 2030"], "А за 1 кв?", "q1 2030", "2030"),
    (["h1 2025"], "А во втором?", "h2 2025", "2025"),
])
@pytest.mark.parametrize(("kind", "word"), OPERATIONS)
@pytest.mark.parametrize("sheet", [[], ["Архив"], ["Лист один", "Лист два"]])
def test_a_period_named_by_its_number_discloses_the_year_and_every_other_slot(
    previous, question, expected, year, kind, word, sheet
):
    ctx = _ctx(
        "Покажи статьи", periods=previous, operations=[kind], sheets=sheet,
        subjects=[{"kind": "row", "key": "Сальдо"}],
    )
    got = continue_question(ctx, question, labels=[], subject_named=False)
    assert expected in got.question.casefold(), got
    note = carried_note(got.carried)
    assert year in note and "Год периода взят из прошлого вопроса" in note, note
    assert word in note and "Сальдо" in note, note
    assert all(name in note for name in sheet), note


def test_a_period_named_with_its_year_discloses_no_borrowed_year():
    ctx = _ctx("Покажи статьи", periods=["q2 2026"], operations=["diff"])
    got = continue_question(ctx, "А за Q4 2027?", labels=[], subject_named=False)
    assert "Год периода" not in carried_note(got.carried)


@pytest.mark.parametrize("question", ["А за Q4?", "А прибыль за Q4?"])
def test_a_new_subject_with_a_bare_quarter_discloses_the_year_too(question):
    ctx = _ctx("Покажи Сальдо за Q2 2026", periods=["q2 2026"], operations=[])
    got = continue_question(ctx, question, labels=["прибыль"], subject_named=False)
    if got.question:
        assert "Год периода взят" in carried_note(got.carried)


# --- потолок подтверждённых значений ---


def _values(subjects: int, years: int):
    labels = [f"Предмет номер {i}" for i in range(subjects)]
    values = [
        observation(f"r{i}", str(2000 + y), "50", f"{'BCDEFGHIJKLMNOPQ'[y]}{i + 5}", label=label)
        for i, label in enumerate(labels)
        for y in range(years)
    ]
    for item in values:
        item["sheet"] = "Архив"
        item["source"]["sheet"] = "Архив"
    citations = [
        {**item["source"], "row_key": item["row_key"], "period_id": item["period_id"]}
        for item in values
    ]
    question = f"Покажи {', '.join(labels)} за 2000–{2000 + years - 1}"
    ctx = context_of(
        job_id=JOB, question=question, asked=question, plan=None, steps=[], evidence=values,
        citations=citations, satisfactory=True, labels=labels,
    )
    return ctx, labels, question


@pytest.mark.parametrize("subjects", [1, 3, 4, 5, MAX_SUBJECTS])
@pytest.mark.parametrize("years", [1, 7, MAX_PERIODS])
async def test_every_subject_within_the_cap_stays_available_whatever_the_number_of_years(
    subjects, years
):
    ctx, labels, question = _values(subjects, years)
    assert not ctx["values_cut"]
    assert len(ctx["values"]) == subjects * years
    result = await operation_over_confirmed(
        "А доля?", ctx, job_id=JOB, prior_user=question,
    )
    assert result is not None
    if subjects > 1:
        assert "operation_base_unclear" in result.gaps
        assert all(f"«{label}»" in result.text for label in labels[:8]), result.text


@pytest.mark.parametrize(("subjects", "years"), [(MAX_SUBJECTS + 1, 2), (2, MAX_PERIODS + 1),
                                                  (MAX_SUBJECTS + 3, MAX_PERIODS + 3)])
async def test_a_context_over_the_cap_says_so_and_is_not_used_for_a_partial_operation(
    subjects, years, caplog
):
    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        ctx, _labels, question = _values(subjects, years)
        result = await operation_over_confirmed(
            "А доля?", ctx, job_id=JOB, prior_user=question,
        )
    assert ctx["values_cut"] is True
    assert result is None
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("prior context values cut") for m in messages), messages
    assert any("skipped reason=values_cut" in m for m in messages), messages
    assert all("Предмет номер" not in m for m in messages)


# --- операция над подтверждёнными значениями называет перенесённое ---


@pytest.mark.parametrize("follow", ["Во сколько раз?", "А в процентах?", "На сколько выросла?"])
async def test_an_operation_over_confirmed_values_names_the_period_and_the_subject(follow):
    parser = _book(
        [("f", "Факт", "2024", "100", "B2", "k"), ("f", "Факт", "2025", "150", "C2", "k")]
    )
    snap = await _follow(parser, "Покажи Выручка региона за 2024 и 2025", follow)
    draft = snap.values["draft"]
    assert "Период взят из прошлого вопроса" in draft, draft
    assert "Предмет взят из прошлого вопроса" in draft, draft
    assert "number:" not in " ".join(snap.values["gaps"]), snap.values["gaps"]
    assert snap.values["plan"]["carried"]


# --- слоты в состоянии плана ---


@pytest.mark.parametrize("raw", ["мусор", ["a"], 5])
def test_a_carried_value_of_the_wrong_type_is_dropped_with_a_warning(raw, caplog):
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        assert carried_of(raw) == {}
    assert any("plan carried dropped reason=not_dict" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", ["2024", 5, {"a": 1}, None])
def test_a_slot_that_is_not_a_list_is_dropped_with_its_name_in_the_log(bad, caplog):
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        found = carried_of({"period": ["2024"], "sheet": bad})
    assert found == {"period": ["2024"]}
    assert any("reason=not_list slot=sheet" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("raw", [None, {}])
def test_no_carried_slots_is_normal_and_silent(raw, caplog):
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        assert carried_of(raw) == {}
    assert not caplog.records
