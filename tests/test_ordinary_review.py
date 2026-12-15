import pytest

from finance_context_agent.clients.fas import FasPending
from finance_context_agent.settings import Settings
from tests import test_metric_row as mixed
from tests import test_metric_turn as metric
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_calendar_period import VALUES, _book
from tests.test_graph import _graph, _heading, _turn

BOOKS = {"books": 0.96, "other": 0.01}


async def _annual(question, router, years=("2022", "2023")):
    parser = _book("Years!r4", list(years))
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    return await _turn(graph, question), parser


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("expression", "result"), [
    ("в 2023 к 2022", "+1.00%"),
    ("в 2022 к 2023", "-0.99%"),
    ("с 2022 по 2023", "+1.00%"),
])
async def test_explicit_period_roles_in_percentage(router, expression, result):
    snap, parser = await _annual(
        f"На сколько процентов изменилась Чистая прибыль {expression}?", router,
    )
    assert snap.values["satisfactory"] is True
    assert result in snap.values["draft"]
    assert {c["cell"] for c in snap.values["citations"]} == {"A0", "A1"}
    assert set(parser.observation_calls[-1]["period_ids"]) == {"2022", "2023"}


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("repeat", ["", "в "])
async def test_conjoined_short_years_keep_both_values_and_delta(router, repeat):
    snap, parser = await _annual(
        f"Чистая прибыль в 22-м и {repeat}23-м: посчитай разницу", router,
    )
    assert parser.observation_calls[-1]["period_ids"] == ["2022", "2023"]
    assert {c["cell"] for c in snap.values["citations"]} == {"A0", "A1"}
    assert snap.values["satisfactory"] is True
    assert "+1.00" in snap.values["draft"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("question", [
    "DSCR и Total Revenue за 2030",
    "Total Revenue за 2030 и DSCR за 2030",
    "DSCR и Total Revenue",
])
@pytest.mark.parametrize("waiting", [False, True])
async def test_independent_results_with_no_separate_dates(router, question, waiting):
    fas = mixed._fas()

    if waiting:
        async def busy(*_args, **_kwargs):
            raise FasPending(429, "rate_limited")
        fas.ratios = busy

    if router:
        snap = await mixed._ask(mixed._graph(mixed._ranker("dscr"), fas), question)
    else:
        snap = await metric._turn(
            metric._graph(fas, metric._ranker(), parser=mixed._book()), question,
        )
    assert "| Total Revenue | 2030 | 333 |" in snap.values["draft"]
    assert snap.values["satisfactory"] is not waiting
    if waiting:
        assert "fas_rate_limited:dscr" in snap.values["gaps"]
    else:
        assert "| 2030 | 1.30 |" in snap.values["draft"]


@pytest.mark.parametrize("router", [False, True])
async def test_translated_dual_uses_same_value_aspect(router):
    parser = _book("Years!r4", ["2022", "2023"])
    parser.rows["job-1"].append(_heading("head", "Чистая прибыль", sheet="Итоги"))
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    model = ScriptedModel().push_text("Чистая прибыль за 2023")
    snap = await _turn(
        _graph(parser, model, ranker, Settings(router_enabled=router)),
        "Покажи чистый итог за 2023",
    )
    assert model.seen
    assert snap.values["satisfactory"] is True
    assert {c["cell"] for c in snap.values["citations"]} == {"A1"}


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("kind", ["axis", "linked", "same_value", "conflict"])
async def test_competing_places_require_axis_or_provenance(kind, router):
    from tests.fakes import catalog_row, observation

    parser = _book("Years!r4", ["2022", "2023"])
    parser.rows["job-1"][0]["sheet"] = "Primary"
    parser.rows["job-1"][0]["label"] = "Operating income"
    for item in parser.observations[("job-1", "np")]:
        item["source"]["sheet"] = "Primary"
        item["formula"]["class"] = ""
    others = ["2022"] if kind == "axis" else ["2022", "2023"]
    parser.axes = [*parser.axes, {
        "id": "copy-axis", "grain": "year",
        "periods": [{"period_key": period} for period in others],
    }]
    parser.rows["job-1"].insert(
        0, catalog_row("copy", "Operating income", sheet="Copy", axis=["copy-axis"]),
    )
    copies = []
    for period in others:
        value = "100" if period == "2022" else "101"
        if kind == "conflict":
            value = "199"
        obs = observation("copy", period, value, "E1", label="Operating income")
        obs["source"]["sheet"] = "Copy"
        if kind in {"linked", "conflict"}:
            obs["formula"]["text"] = "=Primary!A1"
        copies.append(obs)
    parser.observations[("job-1", "copy")] = copies
    # Вариант один по подписи, модель не выбирает лист за проверяемый код.
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push_answers({"verify": ("yes", {"yes": 0.96, "no": 0.03})})
    if kind in {"axis", "linked"}:
        ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router)),
        "Чему равна операционная прибыль за 2023?",
    )
    if kind in {"axis", "linked"}:
        assert snap.values["satisfactory"] is True
        assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"A1"}
        assert "| 101 |" in snap.values["draft"]
    else:
        assert snap.values["ask"]["kind"] == "row_place"
        assert not snap.values["citations"]
        assert not snap.values["satisfactory"]


@pytest.mark.parametrize("router", [False, True])
async def test_unclear_comparison_wording_can_confirm_percent(router):
    parser = _book("Years!r4", ["2022", "2023"])
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES).push_answers(
        {"operation": ("change_percent", {"change_percent": 0.96, "none": 0.01})},
    )
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router)),
        "Чистая прибыль изменилась в 2023 к 2022, процентный результат?",
    )
    assert snap.values["satisfactory"] is True
    assert "+1.00%" in snap.values["draft"]
    assert {c["cell"] for c in snap.values["citations"]} == {"A0", "A1"}


async def test_rules_keep_formally_separate_row_with_semantically_confirmed_metric():
    parser = mixed._book()
    fas = mixed._fas()

    async def busy(*_args, **_kwargs):
        raise FasPending(429, "rate_limited")

    fas.ratios = busy
    yes = {"named": ("yes", {"yes": 0.96, "no": 0.01})}
    ranker = metric._ranker().push_answers(yes).push_answers(yes)
    snap = await metric._turn(
        metric._graph(fas, ranker, parser=parser), "Какая Total Revenue и дскр в 2030?",
    )
    assert "| Total Revenue | 2030 | 333 |" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert "fas_rate_limited:dscr" in snap.values["gaps"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("asked", "expected"), [
    ("разница в 2023 к 2022", "+1.00"),
    ("во сколько раз в 2023 к 2022", "1.01 раз"),
])
async def test_two_period_roles_are_shared_by_absolute_and_ratio(router, asked, expected):
    snap, parser = await _annual(f"Чистая прибыль, {asked}?", router)
    assert snap.values["satisfactory"] is True
    assert expected in snap.values["draft"]
    assert set(parser.observation_calls[-1]["period_ids"]) == {"2022", "2023"}


async def test_full_period_axis_must_keep_quarter_and_cumulative_row_separate():
    from tests.fakes import catalog_row, observation

    parser = _book("Facts!r4", ["2022Q1", "2022Q2"])
    parser.rows["job-1"][0]["label"] = "Чистая прибыль за квартал"
    parser.rows["job-1"].append(
        catalog_row("cum", "Накопленная прибыль", sheet="Итоги", axis=["Facts!r4"]),
    )
    parser.observations[("job-1", "cum")] = [
        observation("cum", "2022Q2", "201", "X2", label="Накопленная прибыль"),
    ]
    ranker = FakeRanker().push("books", BOOKS).push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker)
    snap = await _turn(graph, "Накопленная прибыль во втором квартале 2022")
    assert snap.values["satisfactory"] is True
    assert {c["cell"] for c in snap.values["citations"]} == {"X2"}
    assert "| 201 |" in snap.values["draft"] and "| 101 |" not in snap.values["draft"]


@pytest.mark.parametrize("router", [False, True])
async def test_range_extremum_is_an_output_not_just_a_list_of_values(router):
    parser = _book("Years!r4", ["2022", "2023"])
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push("range_max", {"range_max": 0.96, "values": 0.01})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router)),
        "Чистая прибыль с 2022 по 2023: где была самой большой и сколько?",
    )
    assert snap.values["satisfactory"] is True
    assert "максимум" in snap.values["draft"].casefold()
    assert any("2023" in line and "101" in line and "максимум" in line
               for line in snap.values["draft"].splitlines())


@pytest.mark.parametrize("router", [False, True])
async def test_bound_periods_survive_place_confirmation(router):
    from tests.fakes import catalog_row, observation
    from tests.test_review34 import _resume

    parser = _book("Years!r4", ["2021", "2022", "2023", "2024"])
    parser.axes = [{
        "id": "Years!r4", "grain": "year",
        "periods": [{"period_key": period} for period in ("2021", "2022", "2023", "2024")],
    }]
    parser.rows["job-1"][0]["label"] = "Operating income"
    parser.rows["job-1"].append(
        catalog_row("alternative", "Operating income", sheet="Other", axis=["Years!r4"]),
    )
    parser.observations[("job-1", "alternative")] = [
        observation("alternative", "2022", "20", "B2", label="Operating income"),
        observation("alternative", "2023", "50", "C2", label="Operating income"),
    ]
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push_answers({"verify": ("yes", {"yes": 0.96, "no": 0.03})})
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    before = await _turn(graph, "Операционная прибыль в 22-м и 23-м, посчитай разницу")
    chosen = next(opt for opt in before.values["ask"]["options"] if opt["sheet"] == "Итоги")
    ranker.push("values", VALUES)
    after = await _resume(graph, str(chosen["n"]))
    assert after.values["satisfactory"] is True
    assert {c["cell"] for c in after.values["citations"]} == {"A1", "A2"}
    assert "+1.00" in after.values["draft"]
    assert parser.observation_calls[-1]["period_ids"] == ["2022", "2023"]


async def test_zero_base_keeps_sources_but_does_not_invent_percent():
    parser = _book("Years!r4", ["2022", "2023"])
    parser.observations[("job-1", "np")][0].update(value="0", normalized_value="0")
    ranker = FakeRanker().push("books", BOOKS).push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "На сколько процентов изменилась Чистая прибыль в 2023 к 2022?",
    )
    assert snap.values["satisfactory"] is False
    assert "operation_zero_base" in snap.values["gaps"]
    assert {c["cell"] for c in snap.values["citations"]} == {"A0", "A1"}
    assert "%" not in snap.values["draft"]


def test_coordination_does_not_consume_amount_percentage_or_bare_rank():
    from finance_context_agent.periods import bind_short_years

    axes = [{"periods": [{"period_key": "2022"}, {"period_key": "2023"}]}]
    question = "Сумма за 22-м и 23 млн, 24%, номер 25"
    assert bind_short_years(question, axes) == "Сумма за 2022 и 23 млн, 24%, номер 25"


async def test_named_input_is_not_the_confirmed_calculation_result():
    from tests.fakes import FakeFas, catalog_row, observation

    fas = FakeFas().add_metric("inventory_turnover", "Оборачиваемость запасов")
    async def busy(*_args, **_kwargs):
        raise FasPending(429, "rate_limited")
    fas.ratios = busy

    parser = _book("Years!r4", ["2022", "2023"])
    parser.rows["job-1"] = [catalog_row("stock", "Запасы", axis=["Years!r4"])]
    parser.observations[("job-1", "stock")] = [observation("stock", "2022", "912", "K12")]
    ranker = (
        FakeRanker().push("books", BOOKS)
        .push_metric("inventory_turnover", {"inventory_turnover": 0.96})
        .push_answers({"named": ("yes", {"yes": 0.96, "no": 0.01})})
    )
    snap = await metric._turn(
        metric._graph(fas, ranker, parser=parser), "Сколько оборотов сделали запасы в 2022?",
    )
    assert snap.values["satisfactory"] is False
    assert "fas_rate_limited:inventory_turnover" in snap.values["gaps"]
    assert "912" not in snap.values["draft"]
    assert not snap.values["citations"]
