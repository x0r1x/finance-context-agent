"""Keep a selected meaning and an independently accepted meaning distinct."""

from types import SimpleNamespace

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice, Margins
from finance_context_agent.operations import ROLE_BASE, ROLE_COMPARED, RolePlan, operand_pairs
from finance_context_agent.prior_context import reference_menu, resolve_reference
from finance_context_agent.reference_check import ReferenceCheck, confirm_reference
from finance_context_agent.routing import check_roles
from finance_context_agent.settings import Settings

MARGINS = Margins.from_settings(Settings(_env_file=None))


class Scripted:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = []

    async def choose_many(self, question, menu):
        self.calls.append((question, tuple(menu)))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        assert set(step) == set(menu)
        return {
            key: Choice(pick, {candidate: float(candidate == pick) for candidate in menu[key][1]})
            for key, pick in step.items()
        }


@pytest.mark.parametrize(
    ("reply", "status"),
    [("yes", "resolved"), ("no", "ambiguous"), ("unclear", "ambiguous"), ("error", "failed")],
)
async def test_single_candidate_is_rechecked_after_choice(reply, status):
    ranker = Scripted({"different_period": "no"},
                      ModelError("503") if reply == "error" else {"0": reply})
    result = await resolve_reference(
        ranker, {"status": "confirmed", "periods": ["2036"]},
        "Оставим как было или тут нужен другой срез?", MARGINS, enabled=False, crosscheck=True,
    )
    assert result.status == status
    assert [slots for _, slots in ranker.calls] == [("different_period",), ("0",)]
    assert result.periods == (("2036",) if reply == "yes" else ())
    assert not ranker.steps


async def test_ambiguous_first_choice_and_explicit_year_have_no_second_call():
    ranker = Scripted({"different_period": "unavailable"})
    ctx = {"status": "confirmed", "periods": ["2036"]}
    result = await resolve_reference(
        ranker, ctx, "Что там дальше?", MARGINS, enabled=False, crosscheck=True,
    )
    assert result.status == "ambiguous"
    assert len(ranker.calls) == 1
    result = await resolve_reference(
        ranker, ctx, "Возьми лучше за август 2020", MARGINS, enabled=False, crosscheck=True,
    )
    assert result.periods == ("2020-08",)
    assert len(ranker.calls) == 1


@pytest.mark.parametrize("axis", [(), ("2024-02",), ("2026-02",)])
async def test_calendar_candidate_is_exact_and_checked(axis):
    ctx = {"status": "confirmed", "periods": ["2024-02"]}
    enabled = "2026-02" in axis
    args = {"enabled": False, "crosscheck": True, "calendar_year": "2026", "axis": axis}
    question = "Сколько же вышло за февраль нынешнего года?"
    offered = reference_menu(ctx, question, **args)
    assert ("calendar" in offered["different_period"][1]) is enabled
    ranker = Scripted(*([{"different_period": "calendar"}, {"0": "yes"}] if enabled else [
        {"different_period": "yes"},
    ]))
    choice = await resolve_reference(ranker, ctx, question, MARGINS, **args)
    if enabled:
        assert choice.status == "resolved"
        assert choice.periods == ("2026-02",)
    else:
        assert choice.status == "outside_context"
        assert not choice.periods
    assert not ranker.steps


def test_same_year_not_duplicated_and_empty_context_has_no_binary():
    args = {"enabled": False, "crosscheck": True, "calendar_year": "2026", "axis": ("2026",)}
    assert not reference_menu({}, "А сколько?", **args)
    menu = reference_menu({"status": "confirmed", "periods": ["2026"]}, "За этот год?", **args)
    assert "calendar" not in menu["different_period"][1]


async def test_roles_batch_and_veto_prevent_arithmetic_without_swapping():
    plan = RolePlan({"a": ROLE_COMPARED, "b": ROLE_BASE})
    names = {"a": "оплата за доставку", "b": "выручка"}
    ranker = Scripted({"0": "yes", "1": "no"})
    choice = await check_roles(
        ranker, "А сколько выручки к оплате?", ["ratio"], names, {}, plan, MARGINS,
        (ReferenceCheck("period", "menu", "за прошлый подтверждённый квартал"),),
    )
    assert choice.verification == "no"
    assert len(ranker.calls) == 1
    assert ranker.calls[0][1] == ("0", "1")
    assert not operand_pairs("ratio", list(names), SimpleNamespace(), roles=choice).pairs


async def test_missing_verifier_answer_is_typed_failure():
    class Empty:
        async def choose_many(self, text, menu):
            return {}

    assert await confirm_reference(
        Empty(), "Сколько там?", (ReferenceCheck("period", "binary", "тот же год"),),
        MARGINS,
    ) == "error"


def test_router_reference_budget_includes_extra_parser_and_model_time():
    settings = Settings(_env_file=None, router_enabled=True)
    assert settings.reference_worst() == (
        settings.compare_books_worst(0) + settings.parser_timeout_sec
        + 4 * settings.ranker_timeout_sec
    )
    assert settings.reference_worst() < settings.lock_ttl_sec


async def test_unmentioned_period_has_no_fallback_to_two_old_periods():
    ranker = Scripted({"operation": "none", "period": "unmentioned"})
    result = await resolve_reference(
        ranker, {"status": "confirmed", "periods": ["2036", "2037"]},
        "По выручке пока не выбираем окно и не считаем.", MARGINS, crosscheck=True,
    )
    assert result.status == "ambiguous"
    assert not result.periods
    assert result.candidates == ("2036", "2037")
    assert len(ranker.calls) == 1
