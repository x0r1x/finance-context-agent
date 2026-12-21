"""Годовые варианты коэффициента: итог, отказы и связи между ходами."""

from __future__ import annotations

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice
from finance_context_agent.coefficient_rows import prove_ratio, ratio_refs, signed_conditions
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn


class Choices(FakeRanker):
    def __init__(self) -> None:
        super().__init__()
        self.fail_variant = False
        self.continuations = 0

    async def choose(self, question, criteria, **kwargs):
        if "books" in criteria:
            return Choice("books", {"books": .99})
        if "read_book" in criteria:
            return Choice("read_book", {"read_book": .99})
        return await super().choose(question, criteria, **kwargs)

    async def choose_many(self, text, questions):
        def answer(key):
            return Choice(key, {key: .99})

        if "series_operation" in questions:
            return {"series_operation": answer("minimum" if "минимум" in text else "value")}
        if "series_output" in questions:
            ratio = "FCB: ratio." in text and "переоценки" not in text
            result = "stored_ratio" if ratio else "unknown"
            return {"series_output": answer(result)}
        if "series_continue" in questions:
            self.continuations += 1
            return {"series_continue": answer("change_variant")}
        if questions and all(n.startswith("variant_") for n in questions):
            if self.fail_variant:
                raise ModelError("503", status=503)
            query = text.split("Запрос: ")[-1]
            return {
                name: answer(
                    "applies" if ("резерв" in query) == ("резерв" in prompt) else "different"
                )
                for name, (prompt, _) in questions.items()
            }
        return await super().choose_many(text, questions)


def _book(*, missing=False):
    p = FakeParser()
    p.axes = [{"id": "annual", "grain": "year",
               "periods": [{"period_key": str(y)} for y in range(2031, 2034)]}]
    for job, delta in (("job-1", 0), ("job-2", 4)):
        rows = []
        for i, label in enumerate(("PLX план", "PLX резерв"), 4):
            key = f"План|{i}|annual"
            rows.append(catalog_row(
                key, label, sheet="План", axis=["annual"], kind="fact", label_path=["Годовой ряд"],
            ))
            values = []
            for year, col, amount in ((2033, "F", 3), (2031, "D", 2), (2032, "E", 2)):
                if missing and year == 2032:
                    continue
                point = observation(key, str(year), str(amount + delta + i - 4), f"{col}{i}")
                point.update({"unit": {"kind": "ratio"}, "scale_factor": 1})
                point["source"]["sheet"] = "План"
                point["timeline"] = {"axis_id": "annual"}
                values.append(point)
            p.observations[job, key] = values
        p.rows[job] = rows
    return p


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("missing", [False, True])
async def test_minimum_needs_all_years_and_names_ties(router, missing):
    p = _book(missing=missing)
    g = _graph(p, ScriptedModel(), Choices(), Settings(router_enabled=router))
    answer = (await _turn(g, "Минимум PLX план за 2031–2033? минимум когда?")).values
    if missing:
        assert answer["gaps"] == ["coefficient_series_unproven"]
        assert not answer["satisfactory"] and not answer["citations"]
    else:
        assert answer["satisfactory"] and not answer["gaps"]
        assert "2 раз (год: 2031, 2032)" in answer["draft"]
        assert "3 раз" not in answer["draft"]
        assert {c["cell"] for c in answer["citations"]} == {"D4", "E4", "F4"}
    assert {q["row_key"] for q in p.observation_calls} == {"План|4|annual"}


@pytest.mark.parametrize("router", [False, True])
async def test_variant_retry_keeps_confirmed_period_but_new_turn_does_not_inherit(router):
    p, ranker = _book(), Choices()
    graph = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    first = (await _turn(graph, "PLX план за 2031?")).values
    assert first["satisfactory"] and "2 раз" in first["draft"]
    ranker.fail_variant = True
    broken = (await _turn(graph, "А резерв?")).values
    assert not broken["satisfactory"] and not broken["citations"]
    assert broken["gaps"] == ["clm_unavailable:row"]
    ranker.fail_variant = False
    follow = (await _turn(graph, "А резерв?")).values
    assert follow["satisfactory"] and "2031: 3 раз" in follow["draft"]
    own = (await _turn(graph, "PLX план за 2033?")).values
    empty = (await _turn(graph, "PLX план за 2033?", thread="new")).values
    # Для смены книги тот же граф, но контекст по job не подходит.
    switched = (await _turn(graph, "PLX план за 2033?", job="job-2")).values
    assert own["draft"] == empty["draft"] and own["satisfactory"] and empty["satisfactory"]
    assert switched["satisfactory"] and "2033: 7 раз" in switched["draft"]
    assert ranker.continuations == 2


def _amount(raw):
    return {"value": raw, "value_status": "cached", "scale_factor": 1000,
            "unit": {"kind": "money", "currency": "RUB"}}


@pytest.mark.parametrize(
    ("invert", "a", "b", "result"),
    [(True, "-4", "-6", "proved"), (False, "4", "6", "proved"),
     (True, "4", "6", "sign"), (False, "4", "-4", "zero"),
     (False, "4", "5", "mismatch")],
)
def test_formula_sign_and_zero_are_not_inferred_from_matching_labels(invert, a, b, result):
    assert prove_ratio(_amount("2"), [_amount("20"), _amount(a), _amount(b)], invert) == result


def test_references_and_signed_conditions_are_formal():
    item = {"source": {"cell": "D14"}, "formula": {"text": '=IFERROR(R[-3]C/-(R[1]C+R[2]C),"—")'}}
    assert ratio_refs(item) == (True, ((11, 4), (15, 4), (16, 4)))
    item["formula"]["text"] = "=D11/-(D15+D16)"
    assert ratio_refs(item) == (True, ((11, 4), (15, 4), (16, 4)))
    item["formula"]["text"] = "=D14/-(D15+D16)"
    assert ratio_refs(item) is None
    assert signed_conditions("Трафик − 7,5%, тариф +3%") == signed_conditions("-7.5% +3%")
    assert signed_conditions("Трафик +7.5%, тариф +3%") != signed_conditions("-7.5% +3%")


@pytest.mark.parametrize("status", ["ok", "pending", "429", "500"])
async def test_existing_service_path_uses_one_requested_metric_and_respects_status(status):
    from time import time

    from finance_context_agent.clients.fas import FasError, FasOperationHeld, FasPending
    from tests import test_metric_turn as metric

    parser = FakeParser()
    base = metric._fas(metric._analysis([metric._ratio("2015", 1.8829626812)]))
    original = base.ratios
    calls = []

    async def ratios(user, job_id, metrics, *, key):
        calls.append((job_id, metrics, key))
        if status == "pending":
            raise FasOperationHeld("accepted-1", time())
        if status == "429":
            raise FasPending(429, "rate_limited")
        if status == "500":
            raise FasError(500, "internal_error")
        return await original(user, job_id, metrics, key=key)

    base.ratios = ratios
    graph = metric._graph(base, metric._ranker(), parser=parser)
    if status == "500":
        with pytest.raises(FasError) as err:
            await metric._turn(graph)
        assert err.value.status == 500
    else:
        response = (await metric._turn(graph)).values
        if status == "ok":
            assert response["satisfactory"] and response["citations"]
        else:
            assert not response["satisfactory"] and not response["citations"]
            assert response["gaps"] == [
                "fas_pending:dscr" if status == "pending" else "fas_rate_limited:dscr"
            ]
            if status == "pending":
                assert response["pending_op"]["op_id"] == "accepted-1"
            else:
                assert not response.get("pending_op")
    assert len(calls) == 1 and calls[0][0:2] == (metric.JOB, ["dscr"]) and calls[0][2]
    assert not parser.observation_calls


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("kind", [None, "rate", "percent"])
async def test_untyped_or_percentage_series_never_gets_a_ratio_unit(router, kind):
    p = _book()
    for points in p.observations.values():
        for point in points:
            point["unit"]["kind"] = kind
    graph = _graph(p, ScriptedModel(), Choices(), Settings(router_enabled=router))
    answer = (await _turn(graph, "PLX план за 2031?")).values
    assert "2 раз" not in answer["draft"]
    assert answer["satisfactory"] is False
    assert not answer["citations"]


@pytest.mark.parametrize("router", [False, True])
async def test_hidden_and_excluded_variants_are_not_numeric_candidates(router):
    p = _book()
    original = p.rows["job-1"]
    for i, marker in enumerate((("hidden", True), ("disposition", "excluded")), 7):
        row = dict(original[0], row_key=f"План|{i}|annual", **{marker[0]: marker[1]})
        original.append(row)
    graph = _graph(p, ScriptedModel(), Choices(), Settings(router_enabled=router))
    answer = (await _turn(graph, "PLX план за 2031?")).values
    assert answer["satisfactory"] is True
    assert {q["row_key"] for q in p.observation_calls} == {"План|4|annual"}


@pytest.mark.parametrize("router", [False, True])
async def test_an_unsupported_formula_does_not_prove_a_methodological_constraint(router):
    p = _book()
    for cell in p.observations["job-1", "План|4|annual"]:
        cell["formula"]["text"] = "=AVERAGE(D21:D28)"
    graph = _graph(p, ScriptedModel(), Choices(), Settings(router_enabled=router))
    answer = (await _turn(graph, "PLX план за 2031 без переоценки запасов?")).values
    assert answer["satisfactory"] is False
    assert "2 раз" not in answer["draft"]
    assert not answer["citations"]


@pytest.mark.parametrize("router", [False, True])
async def test_two_changes_do_not_reintroduce_the_first_choice(router):
    class Sequence(Choices):
        def __init__(self):
            super().__init__()
            self.previous = []

        async def choose_many(self, text, questions):
            if "series_continue" in questions:
                self.previous.append(text)
            return await super().choose_many(text, questions)

    p, ranker = _book(), Sequence()
    graph = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    assert (await _turn(graph, "PLX план за 2031?")).values["satisfactory"]
    assert "3 раз" in (await _turn(graph, "А резерв?")).values["draft"]
    second = (await _turn(graph, "Верни плановый вариант.")).values
    assert second["satisfactory"] and "2 раз" in second["draft"]
    assert "Последний подтверждённый вариант: PLX резерв" in ranker.previous[-1]
    assert "PLX план за 2031?" not in ranker.previous[-1]
    separate = (await _turn(graph, "PLX резерв за 2033?")).values
    assert "2033: 4 раз" in separate["draft"] and ranker.continuations == 2


def test_abbreviation_collision_is_not_merged():
    from finance_context_agent.coefficient_rows import families, request_tokens

    rows = [
        catalog_row(f"row-{i}", f"{code} {qualifier}", sheet="План", axis=["a"], kind="fact")
        for i, (code, qualifier) in enumerate(
            [("ABC", "план"), ("ABC", "резерв"), ("ABK", "план"), ("ABK", "резерв")]
        )
    ]
    assert set(families(rows, request_tokens("АБК"))) == {"abc", "abk"}


async def test_real_ranker_wire_reports_only_book_evidence_for_stored_ratio():
    import json

    import httpx

    from finance_context_agent.clients.ranker import Margins, RankerClient

    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        choices = {}
        for name, descriptor in body["questions"].items():
            options = descriptor["criteria"]
            key = {
                "pick": "books",
                "check_asked": "other",
                "series_operation": "value",
                "series_output": "stored_ratio",
            }.get(name)
            if name.startswith("variant_"):
                key = "applies" if "PLX план" in descriptor["instructions"] else "different"
            assert key in options
            choices[name] = {"choice": key, "probabilities": {key: .99}}
        return httpx.Response(200, json={"questions": choices})

    settings = Settings(router_enabled=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        ranker = RankerClient("http://mock.rank", "", "model", http,
                              margins=Margins.from_settings(settings))
        answer = (await _turn(_graph(_book(), ScriptedModel(), ranker, settings),
                              "PLX план за 2031?")).values
    assert answer["satisfactory"]
    slots = [next(iter(body["questions"])) for body in bodies]
    assert slots == ["check_asked", "pick", "series_operation", "variant_0", "series_output"]
    evidence = bodies[-1]["state"]
    assert "PLX план" in evidence and "Метка единицы FCB: ratio" in evidence
    assert "D4" not in evidence and "2 раз" not in evidence and "expected" not in evidence


@pytest.mark.parametrize("kind", ["rate", "percent"])
async def test_confirmed_rate_uses_the_selected_ordinary_row_not_a_ratio(kind):
    class Rate(Choices):
        async def choose_many(self, text, questions):
            if "series_output" in questions:
                return {"series_output": Choice("ordinary_rate", {"ordinary_rate": .99})}
            return await super().choose_many(text, questions)

    p = _book()
    for points in p.observations.values():
        for point in points:
            point["unit"]["kind"] = kind
            point["value"] = f'{point["value"]}%'
    answer = (await _turn(_graph(p, ScriptedModel(), Rate()), "PLX план за 2031?")).values
    assert "раз" not in answer["draft"]
    assert "2%" in answer["draft"]
    assert {c["cell"] for c in answer["citations"]} == {"D4"}


@pytest.mark.parametrize("status", ["ok", "pending", "429", "500"])
async def test_fas_wire_keeps_pending_and_does_not_replace_failures(status):
    import json

    import httpx

    from finance_context_agent.clients.fas import FasClient, FasError
    from tests import test_metric_turn as metric
    from tests.test_fas import _problem

    calls = []

    def respond(request):
        path = request.url.path
        calls.append((request.method, path))
        assert request.headers["X-User-Id"] == "local:local"
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        if path == "/v1/metrics":
            return httpx.Response(200, json={"indicators": {
                "dscr": {
                    "status": "active", "definition": "Коэффициент покрытия обслуживания долга",
                },
                "icr": {"status": "active", "definition": "Коэффициент покрытия процентов"},
            }})
        if path == "/v1/operations/accepted-1":
            return httpx.Response(200, json={"id": "accepted-1", "status": "running"})
        assert (request.method, path) == ("POST", "/v1/books/job-1/analyses")
        assert request.headers.get("Idempotency-Key")
        assert json.loads(request.content) == {"type": "ratios", "metrics": ["dscr"]}
        if status == "pending":
            return httpx.Response(202, json={"id": "accepted-1", "status": "running"})
        if status == "429":
            return _problem(429, "rate_limited", retryable=True, retry_after=60)
        if status == "500":
            return _problem(500, "internal_error")
        return httpx.Response(200, json=metric._analysis([metric._ratio("2015", 1.8829626812)]))

    parser = FakeParser()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        fas = FasClient("http://mock.fas", client=http, wait=.2, op_wait=0.0)
        graph = metric._graph(fas, metric._ranker(), parser=parser)
        if status == "500":
            with pytest.raises(FasError) as failure:
                await metric._turn(graph)
            assert failure.value.status == 500
        else:
            answer = (await metric._turn(graph)).values
            if status == "ok":
                assert answer["satisfactory"] and answer["citations"]
            elif status == "429":
                assert not answer["satisfactory"] and not answer["citations"]
                assert answer["gaps"] == ["fas_rate_limited:dscr"] and not answer.get("pending_op")
            else:
                assert not answer["satisfactory"] and answer["pending_op"]["op_id"] == "accepted-1"
                repeat = (await metric._turn(graph)).values
                assert not repeat["satisfactory"] and not repeat["citations"]
    assert calls.count(("POST", "/v1/books/job-1/analyses")) == 1
    assert not parser.observation_calls


class ScopedChoices(Choices):
    scope_calls = 0

    async def choose_many(self, text, questions):
        if "series_definition" in questions:
            self.scope_calls += 1
            _, offered = questions["series_definition"]
            assert "Сценарий 4" in offered["table"]
            choice = next(k for k, v in offered.items() if k != "table" and "PLX план" in v)
            return {"series_definition": Choice(choice, {choice: .99})}
        assert not any(n.startswith("variant_") for n in questions)
        return await super().choose_many(text, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_metric_scope_is_resolved_before_coefficient_variant(router, reverse):
    p = _book()
    p.rows["job-1"].append(catalog_row(
        "План|10|annual", "Сценарий 4", sheet="План", axis=["annual"],
        kind="fact", label_path=["Матрица стрессов", "PLX по режимам"],
    ))
    if reverse:
        p.rows["job-1"].reverse()
    ranker = ScopedChoices()
    graph = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    answer = (await _turn(graph, "PLX план за 2031?")).values
    assert answer["satisfactory"]
    assert {c["cell"] for c in answer["citations"]} == {"D4"}
    assert ranker.scope_calls == 1


async def test_a_threshold_question_is_not_asked_what_it_wants():
    """«В какие годы ниже 3 с 2031 по 2032» - отбор лет, а не «значение или минимум»."""
    class Unsure(Choices):
        async def choose_many(self, text, questions):
            assert "series_operation" not in questions
            return await super().choose_many(text, questions)

    draft = (await _turn(
        _graph(_book(), ScriptedModel(), Unsure()), "В какие годы PLX план ниже 3 с 2031 по 2032?",
    )).values["draft"]
    assert "PLX план ниже 3: 2031 — 2.00; 2032 — 2.00" in draft, draft
