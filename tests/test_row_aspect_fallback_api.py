"""Регрессии на границе решения CLM и уже разобранной команды."""
from __future__ import annotations

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice
from tests.test_bound_row_commands_api import _AspectRanker, _chat, _ranker, _series


class _SoftFailureRanker(_AspectRanker):
    async def choose(self, state, criteria, **kwargs):
        if "values" in criteria:
            self.aspects.append(set(criteria))
            if self.selection == "unavailable":
                raise ModelError("Не отвечает", status=503)
            keys = ("values", "reading", "structure")
            return Choice("values", {k: v for k, v in zip(keys, (.38, .36, .26), strict=True)})
        return await super().choose(state, criteria, **kwargs)


def _soft_ranker(router, failure):
    ranker = _SoftFailureRanker(failure).push("books", {"books": .97, "other": .01})
    if router:
        ranker.push_route("row")
    return ranker


def _labeled_series(label):
    parser = _series(["2022", "2023", "2024"])
    parser.rows["job-1"][0]["label"] = label
    return parser


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("failure", ["low_margin", "unavailable"])
@pytest.mark.parametrize(("label", "question", "expected"), [
    ("Резерв", "Выведи Резерв за 2022–2024.", ""),
    ("Выплаты", "За 2022–2024 покажите Выплаты.", ""),
    ("Резерв", "Резерв: покажи значения с 2022 по 2024.", ""),
    ("Хранение", "Покажи ряд Хранение за 2022–2024.", ""),
    ("Приток", "Приток: максимум с 2022 по 2024?", "максимум"),
    ("Расходы", "Расходы: среднее за 2022–2024?", "среднее"),
])
async def test_proved_command_survives_aspect_transport_or_margin(
    router, failure, label, question, expected,
):
    parser = _labeled_series(label)
    body, answer = await _chat(parser, _soft_ranker(router, failure), router, question)
    assert body["satisfactory"] is True, body
    assert {key for call in parser.observation_calls for key in call["period_ids"]} == {
        "2022", "2023", "2024",
    }
    assert len(body["citations"]) == 3
    assert not expected or any(f"{expected} —" in line for line in answer.splitlines())


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("failure", "gap"), [
    ("low_margin", "operation_kind_unconfirmed"),
    ("unavailable", "clm_unavailable:operation"),
    ("operation_unresolved", "operation_kind_unconfirmed"),
])
async def test_no_invented_command_for_a_residual_question(router, failure, gap):
    parser = _labeled_series("Резерв")
    ranker = (
        _ranker(router, failure) if failure == "operation_unresolved"
        else _soft_ranker(router, failure)
    )
    body, _ = await _chat(
        parser, ranker, router, "Покажи, как Резерв менялся за 2022–2024?",
    )
    assert body["satisfactory"] is False
    assert gap in body["gaps"]
    assert not body["citations"] and not parser.observation_calls


@pytest.mark.parametrize("router", [False, True])
async def test_explicit_none_does_not_override_or_fall_back_to_available_read(router):
    parser = _labeled_series("Приток")
    body, _ = await _chat(
        parser, _ranker(router, "operation_unresolved"), router, "Приток за 2022–2024.",
    )
    assert body["satisfactory"] is False
    assert "operation_kind_unconfirmed" in body["gaps"]
    assert not body["citations"] and not parser.observation_calls


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("label", "question", "take", "winner"), [
    ("Резерв", "Когда Резерв с 2022 по 2024 был выше всего? Нужны год и сумма.",
     "range_max", "2024"),
    ("Хранение", "Хранение за 2022–2024: какой был минимум? Укажи сумму и год.",
     "range_min", "2022"),
    ("Приток", "Где Приток за 2022–2024 максимальный? Нужны сумма, год.",
     "values", "2024"),
])
async def test_period_and_amount_are_projections_of_one_extremum(
    router, label, question, take, winner,
):
    parser = _labeled_series(label)
    body, answer = await _chat(parser, _ranker(router, take), router, question)
    assert body["satisfactory"] is True, body
    assert any("мум" in line and winner in line for line in answer.splitlines())
    assert "сумма —" not in answer and len(body["citations"]) == 3


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("take", ["values", "range_min"])
async def test_amount_projection_does_not_make_an_unknown_aggregation_ready(router, take):
    parser = _labeled_series("Транспорт")
    body, answer = await _chat(
        parser, _ranker(router, take), router,
        "Транспорт с 2022 по 2024: какое значение было самым маленьким? Нужны год и сумма.",
    )
    assert "сумма —" not in answer
    if take == "values":
        assert body["satisfactory"] is False and not body["citations"]
        assert "operation_kind_unconfirmed" in body["gaps"]
    else:
        assert body["satisfactory"] is True
        assert "минимум" in answer and "2022" in answer


@pytest.mark.parametrize("router", [False, True])
async def test_real_sum_request_remains_a_sum(router):
    parser = _labeled_series("Перевозка")
    body, answer = await _chat(
        parser, _ranker(router, "values"), router, "Посчитайте сумму Перевозка за 2022–2024.",
    )
    assert body["satisfactory"] is True
    assert any("сумма — 303" in line for line in answer.splitlines())



@pytest.mark.parametrize("router", [False, True])
async def test_an_independent_sum_is_not_erased_by_a_projection(router):
    parser = _labeled_series("Перевозка")
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Максимум Перевозка за 2022–2024: нужны год и сумма. "
        "Также посчитай сумму за 2022–2024.",
    )
    assert body["satisfactory"] is False
    assert "aggregate_operation_unresolved" in body["gaps"]
    assert not body["citations"] and not parser.observation_calls
    assert "максимум —" not in answer and "сумма —" not in answer
