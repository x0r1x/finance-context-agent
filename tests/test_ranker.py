import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import (
    Margins,
    TooManyOptionsError,
    _choice,
    _hold,
    _sheets,
)
from finance_context_agent.settings import Settings

_MARGINS = Margins.from_settings(Settings(_env_file=None))


def test_too_many_options_is_a_model_error_of_its_own_type() -> None:
    assert issubclass(TooManyOptionsError, ModelError)

_CRITERIA = {"billing": "Charges and invoices", "technical": "Bugs and outages"}
_PICK = {"choice": "billing", "probabilities": {"billing": 0.9, "technical": 0.1}}


def test_official_answers_key_is_a_choice() -> None:
    choice = _choice({"model": "clm-latest", "answers": {"pick": _PICK}}, _CRITERIA)
    assert choice.key == "billing"
    assert choice.probabilities == {"billing": 0.9, "technical": 0.1}


def test_questions_key_still_wins_when_both_are_present() -> None:
    body = {
        "questions": {"pick": _PICK},
        "answers": {
            "pick": {
                "choice": "technical",
                "probabilities": {"billing": 0.1, "technical": 0.9},
            }
        },
    }
    assert _choice(body, _CRITERIA).key == "billing"


def test_a_body_without_either_key_is_rejected() -> None:
    with pytest.raises(ModelError, match="ranker schema"):
        _choice({"model": "clm-latest"}, _CRITERIA)


def test_sheets_score_is_read_beside_the_pick() -> None:
    body = {
        "questions": {
            "pick": _PICK,
            "act": {"probabilities": {"values": 0.109, "sheets": 0.891}},
        }
    }
    choice = _choice(body, _CRITERIA)
    choice.sheets = _sheets(body)
    assert choice.key == "billing"
    assert choice.sheets == 0.891


def test_questions_key_wins_for_the_act_too() -> None:
    body = {
        "questions": {"act": {"probabilities": {"sheets": 0.891, "values": 0.109}}},
        "answers": {"act": {"probabilities": {"sheets": 0.1, "values": 0.9}}},
    }
    assert _sheets(body) == 0.891


def test_a_pick_without_an_act_is_rejected_by_the_sheets_reader() -> None:
    with pytest.raises(ModelError, match="ranker schema"):
        _sheets({"questions": {"pick": _PICK}})


def test_hold_score_is_read_beside_the_pick() -> None:
    body = {
        "questions": {
            "pick": _PICK,
            "hold": {"probabilities": {"cell": 0.067, "hold": 0.933}},
        }
    }
    choice = _choice(body, _CRITERIA)
    choice.hold = _hold(body)
    assert choice.key == "billing"
    assert choice.hold == 0.933


def test_questions_key_wins_for_the_hold_too() -> None:
    body = {
        "questions": {"hold": {"probabilities": {"hold": 0.933, "cell": 0.067}}},
        "answers": {"hold": {"probabilities": {"hold": 0.1, "cell": 0.9}}},
    }
    assert _hold(body) == 0.933


def test_a_pick_without_a_hold_is_rejected_by_the_hold_reader() -> None:
    with pytest.raises(ModelError, match="ranker schema"):
        _hold({"questions": {"pick": _PICK}})


# Протокол /v1/systemone (vLLM structured decisions): не больше 26 вариантов на вопрос,
# варианты подписываются буквами A–Z. Больше — сервер отвечает 400.
@pytest.mark.parametrize(("count", "sent"), [(26, True), (27, False)])
async def test_more_than_26_options_are_not_sent(count: int, sent: bool) -> None:
    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200, json={"answers": {"pick": {"choice": "o0", "probabilities": {"o0": 1.0}}}}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
    criteria = {f"o{i}": f"вариант {i}" for i in range(count)}
    if sent:
        assert (await ranker.choose("вопрос", criteria)).key == "o0"
    else:
        with pytest.raises(TooManyOptionsError):
            await ranker.choose("вопрос", criteria)
    assert bool(calls) is sent


async def test_choose_many_sends_every_question_in_one_request() -> None:
    import json

    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "kind": {"choice": "metric", "probabilities": {"metric": 0.8, "other": 0.2}},
                    "metric": {"choice": "dscr", "probabilities": {"dscr": 0.6, "icr": 0.4}},
                }
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
    answers = await ranker.choose_many(
        "вопрос",
        {
            "kind": ("О чём вопрос?", {"metric": "показатель", "other": "другое"}),
            "metric": ("Какой показатель?", {"dscr": "DSCR", "icr": "ICR"}),
        },
    )
    assert len(calls) == 1
    sent = json.loads(calls[0].content)
    assert sent["state"] == "вопрос"
    assert sent["questions"]["kind"] == {
        "type": "choice",
        "instructions": "О чём вопрос?",
        "criteria": {"metric": "показатель", "other": "другое"},
    }
    assert list(sent["questions"]) == ["kind", "metric"]
    assert answers["kind"].key == "metric"
    assert answers["metric"].probabilities == {"dscr": 0.6, "icr": 0.4}


async def test_choose_many_refuses_a_question_with_more_than_26_options() -> None:
    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    calls: list[httpx.Request] = []
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(500))
    )
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
    many = {f"o{i}": "x" for i in range(27)}
    with pytest.raises(TooManyOptionsError):
        await ranker.choose_many("в", {"kind": ("?", {"a": "a"}), "metric": ("?", many)})
    assert calls == []


async def test_choose_many_rejects_a_missing_answer() -> None:
    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"answers": {"kind": _PICK_KIND}})
        )
    )
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
    with pytest.raises(ModelError, match="ranker schema"):
        await ranker.choose_many(
            "в", {"kind": ("?", {"metric": "m", "other": "o"}), "metric": ("?", {"dscr": "d"})}
        )


_PICK_KIND = {"choice": "metric", "probabilities": {"metric": 0.8, "other": 0.2}}


@pytest.mark.parametrize("many", [False, True])
async def test_a_body_that_is_not_json_is_a_model_error(many: bool) -> None:
    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="<html>oops</html>"))
    )
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
    with pytest.raises(ModelError, match="ranker bad json") as caught:
        if many:
            await ranker.choose_many("в", {"kind": ("?", {"a": "a"})})
        else:
            await ranker.choose("в", {"a": "a"})
    assert caught.value.status == 200
    assert "oops" in caught.value.body


# --- Вероятности вне [0, 1] не принимаются ---------------------------------------------------


@pytest.mark.parametrize("bad", [1.5, -0.5, float("nan"), float("inf"), float("-inf")])
def test_a_probability_outside_the_unit_range_in_a_pick_is_rejected(bad: float) -> None:
    pick = {"choice": "billing", "probabilities": {"billing": bad, "technical": 0.1}}
    with pytest.raises(ModelError, match="ranker schema"):
        _choice({"answers": {"pick": pick}}, _CRITERIA)


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), float("inf")])
def test_a_score_outside_the_unit_range_beside_the_pick_is_rejected(bad: float) -> None:
    with pytest.raises(ModelError, match="ranker schema"):
        _sheets({"answers": {"act": {"probabilities": {"sheets": bad, "values": 0.1}}}})
    with pytest.raises(ModelError, match="ranker schema"):
        _hold({"answers": {"hold": {"probabilities": {"hold": bad}}}})


def test_the_edges_of_the_unit_range_are_accepted() -> None:
    pick = {"choice": "billing", "probabilities": {"billing": 1.0, "technical": 0.0}}
    assert _choice({"answers": {"pick": pick}}, _CRITERIA).probabilities["billing"] == 1.0
    assert _sheets({"answers": {"act": {"probabilities": {"sheets": 0.0}}}}) == 0.0


def test_a_huge_integer_is_a_model_error_not_an_overflow(caplog: pytest.LogCaptureFixture) -> None:
    pick = {"choice": "billing", "probabilities": {"billing": 10**400, "technical": 0.1}}
    with caplog.at_level("WARNING", logger="finance_context_agent.clients.ranker"):
        with pytest.raises(ModelError, match="ranker schema"):
            _choice({"answers": {"pick": pick}}, _CRITERIA)
        with pytest.raises(ModelError, match="ranker schema"):
            _sheets({"answers": {"act": {"probabilities": {"sheets": 10**400}}}})
    messages = [r.getMessage() for r in caplog.records]
    assert "ranker bad probability reason=out_of_range name=billing" in messages
    assert "ranker bad probability reason=out_of_range name=sheets" in messages


async def test_a_refusal_logs_one_line_without_the_echoed_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import json
    import logging

    import httpx

    from finance_context_agent.clients.ranker import RankerClient

    echo = "СЕКРЕТНЫЙ ВОПРОС ПОЛЬЗОВАТЕЛЯ про чистую прибыль"
    cases = [
        json.dumps(
            {
                "detail": [
                    {"type": "missing", "loc": ["body", "questions"], "input": echo, "msg": echo}
                ]
            },
            ensure_ascii=False,
        ),
        echo * 3,
        json.dumps({"error": echo}),
    ]
    for body in cases:
        caplog.clear()
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request, b=body: httpx.Response(422, text=b))
        )
        ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=_MARGINS)
        with caplog.at_level(logging.INFO), pytest.raises(ModelError):
            await ranker.choose_many("в", {"more": ("?", {"a": "a"})})
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "СЕКРЕТНЫЙ" not in caplog.text and "status=422" in warnings[0]
        assert "options=1" in warnings[0]
        if body is cases[0]:
            assert "detail=missing@body.questions" in warnings[0]
        if body is cases[1]:
            assert "non_json len=" in warnings[0]
