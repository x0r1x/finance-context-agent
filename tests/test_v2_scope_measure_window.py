"""Keep verified periods while changing the operation, then replace the measure."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_data import Parser, point
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, focus, previous, send

YEARS = [str(y) for y in range(2030, 2036)]
KEPT = YEARS[:2] + YEARS[4:]
RU = (
    "Дай весь годовой ряд операционной прибыли с листа «Порт».",
    "Первые два года прогноза пропусти. Где теперь минимум и сколько?",
    "На оставшихся годах перечисли все пики с одинаковой максимальной суммой.",
    "Что с минимумом выручки за эти же годы?",
    "Верни горизонт целиком и пересчитай минимум выручки.",
)
EN = (
    "Show the entire annual series of operating profit.",
    "Exclude the first two forecast years. Minimum?",
    "For the remaining years, list years with the highest value.",
    "Minimum revenue for the same years?",
    "Restore the entire horizon and recalculate the revenue minimum.",
)


class Window(Parser):
    def __init__(self, english=False):
        super().__init__()
        self.sheet = "East" if english else "Порт"
        self.profit, self.sales = (
            ("Operating profit", "Revenue") if english else ("Операционная прибыль", "Выручка")
        )
        columns = "BCDEFG" if english else "RQPONM"
        self.rows = []
        for label, row, values in [
            (self.profit, "47" if english else "17", [16, 6, 7, 11, 16, 11]),
            (self.sales, "11" if english else "24", [240, 305, 265, 195, 330, 210]),
        ]:
            axis = "axis-" + row
            self.rows.append(dict(row_key=row, label=label, sheet=self.sheet, axis_ids=[axis]))
            for year, col, value in zip(YEARS, columns, values, strict=True):
                self.obs.append(
                    point(year, value=str(value))
                    | {
                        "label": label,
                        "row_key": row,
                        "scenario": "actual" if year in YEARS[:2] else "forecast",
                        "source": {"sheet": self.sheet, "cell": col + row},
                        "timeline": {
                            "axis_id": axis,
                            "start_date": f"{year}-01-01",
                            "end_date": f"{year}-12-31",
                        },
                    }
                )
        if english:
            self.rows.reverse()
        else:
            self.obs.reverse()

    async def get_summary(self, job):
        return {"sheets": sorted({row["sheet"] for row in self.rows})}, self.etag

    async def get_axes(self, job):
        axes = []
        for row in self.rows:
            periods = [
                {"period_key": o["period_id"], **o["timeline"], "flags": {o["scenario"]: True}}
                for o in self.obs
                if o["row_key"] == row["row_key"]
            ]
            axes.append(
                dict(id=row["axis_ids"][0], sheet=row["sheet"], grain="year", periods=periods)
            )
        return {"axes": axes}, self.etag


def read(wire, parser, label, years, opening=None):
    args = {"query": label, "sheet": parser.sheet}
    if opening:
        args["task"] = [{"quote": opening, "sheet": parser.sheet, "label": label}]

    def fetch(messages):
        [row] = previous(messages)["data"]["rows"]
        args = {"part": 1, "row_ref": row["ref"], "periods": years}
        return action(wire, "read_series", args, "read")

    return [action(wire, "find_rows", args, "search"), fetch]


def compute(wire, op, *, saved=False, exclude=False):
    def calculate(messages):
        context = focus(messages)
        ref = context["scopes"][0] if saved else previous(messages)["data"]["refs"]
        args = {"scope": ref["scope_ref"], "expr": {op: ref["series_ref"]}}
        if exclude:
            [count] = context["parameters"]
            rule = {
                "first": count,
                "by": "year",
                "from": "selection",
                "where": {"phase": "forecast"},
            }
            args["select"] = [{"exclude": rule}]
        return action(wire, "compute", args, "compute")

    return calculate


async def narrow(parser, wire, questions):
    done = finish(wire, [])
    gateway = Gateway(
        [
            *read(wire, parser, parser.profit, YEARS[::-1], questions[0]),
            done,
            compute(wire, "min", saved=True, exclude=True),
            done,
        ]
    )
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, questions[0], "open"))["satisfactory"]
    low = await send(app, questions[1], "filter")
    assert low["satisfactory"] and {c["period_id"] for c in low["citations"]} == set(KEPT)
    assert "6 тыс." in low["choices"][0]["message"]["content"]
    return app, gateway


@pytest.mark.parametrize("wire,questions", [("native", RU), ("json", EN)])
async def test_same_selection_new_extremum_new_measure_and_full_horizon(wire, questions):
    parser, results = Window(questions == EN), []
    app, gateway = await narrow(parser, wire, questions)
    done = finish(wire, results)
    gateway.replies.extend([compute(wire, "max", saved=True), done])
    high = await send(app, questions[2], "high")
    assert high["satisfactory"], (high, results[-1])
    extreme = results[-1]["data"]
    assert extreme["coverage"]["used"] == KEPT and extreme["value"] == "16000"
    assert extreme["periods"] == ["2030", "2034"]
    body = high["choices"][0]["message"]["content"]
    assert {c["period_id"] for c in high["citations"]} == set(KEPT)
    assert "16 тыс." in body
    for c in high["citations"]:
        if c["period_id"] in extreme["periods"]:
            assert f"{parser.sheet}!{c['cell']}" in body

    for turn, years, amount, hit in [(3, KEPT, "210000", "2035"), (4, YEARS, "195000", "2033")]:
        gateway.replies.extend(
            [*read(wire, parser, parser.sales, years), compute(wire, "min"), done]
        )
        answer = await send(app, questions[turn], f"turn-{turn}")
        assert answer["satisfactory"], (answer, results[-1])
        result = results[-1]["data"]
        assert result["coverage"]["used"] == years and result["value"] == amount
        assert result["periods"] == [hit]
        assert {c["period_id"] for c in answer["citations"]} == set(years)
        assert {c["label"] for c in answer["citations"]} == {parser.sales}
        assert result["refs"]["series_ref"] != extreme["refs"]["series_ref"]
        assert result["refs"]["parent_ref"] is None
        [winning] = [c for c in answer["citations"] if c["period_id"] == hit]
        assert f"{parser.sheet}!{winning['cell']}" in answer["choices"][0]["message"]["content"]
        assert int(winning["value"]) * winning["scale_factor"] == int(amount)


async def test_cannot_switch_back_using_the_first_rows_old_observations():
    parser, wire, results = Window(), "native", []
    app, gateway = await narrow(parser, wire, RU)
    done = finish(wire, results)
    gateway.replies.extend([*read(wire, parser, parser.sales, KEPT), compute(wire, "min"), done])
    assert (await send(app, RU[3], "switch"))["satisfactory"]
    [old] = focus(gateway.history[-1])["scopes"]
    args = {"scope": old["scope_ref"], "expr": {"min": old["series_ref"]}}
    gateway.replies.extend([action(wire, "compute", args, "stale"), done, done, done])
    answer = await send(app, "А минимум операционной прибыли за те же годы?", "back")
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("page", [KEPT, KEPT[1:], YEARS])
async def test_transfer_after_exploration_requires_a_new_exact_scope(first, page):
    parser, wire = Window(), "native"
    app, gateway = await narrow(parser, wire, RU)
    saved = {}

    def remember(messages):
        saved.update(previous(messages)["data"]["refs"])
        return explore

    def calculate(messages):
        refs = saved or previous(messages)["data"]["refs"]
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        return action(wire, "compute", args, "min")

    args = {"rows": [{"sheet": parser.sheet, "label": parser.sales}], "periods": YEARS[::-1]}
    explore = action(wire, "read_table", args, "explore")
    page_actions = read(wire, parser, parser.sales, page)
    gateway.replies.extend([*page_actions, remember] if first else [explore, *page_actions])
    gateway.replies.extend([calculate, finish(wire, [])])
    answer = await send(app, RU[3], "sales")
    assert answer["satisfactory"] == (page == KEPT), answer
    if page == KEPT:
        assert {c["cell"] for c in answer["citations"]} == {"R24", "Q24", "N24", "M24"}
    else:
        assert not answer["citations"]


@pytest.mark.parametrize(
    "change",
    ["annual-iso", "quarter-iso", "perimeter", "report", "scenario", "phase", "gap", "sheet"],
)
async def test_same_periods_are_proved_against_the_new_source(change):
    parser, wire, results = Window(), "native", []
    sales = [o for o in parser.obs if o["label"] == parser.sales]
    sheet = parser.sheet
    periods = KEPT
    if change.endswith("-iso"):
        for obs in sales:
            if change == "quarter-iso":
                obs["timeline"]["start_date"] = obs["period_id"] + "-10-01"
            obs["period_id"] += "-12-31"
        periods = [year + "-12-31" for year in KEPT]
    elif change == "sheet":
        sheet = parser.rows[1]["sheet"] = "Другой"
        for obs in sales:
            obs["source"]["sheet"] = sheet
    elif change == "gap":
        sales[0].update(value=None, value_status="empty")
    elif change == "phase":
        sales[0].update(scenario="actual")
    elif change == "scenario":
        sales[0].update(phase="forecast", scenario="stress")
    else:
        sales[0][change] = "Group"
    app, gateway = await narrow(parser, wire, RU)
    args = {"rows": [{"sheet": sheet, "label": parser.sales}], "periods": periods}

    def calculate(messages):
        rows = previous(messages)["data"].get("rows") or [{}]
        if not (refs := rows[0].get("refs")):
            return finish(wire, results)(messages)
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        return action(wire, "compute", args, "min")

    gateway.replies.extend(
        [action(wire, "read_table", args, "read"), calculate, finish(wire, results)]
    )
    answer = await send(app, RU[3], "sales")
    assert answer["satisfactory"] == (change == "annual-iso"), (answer, results)
    if change == "annual-iso":
        assert {c["period_id"] for c in answer["citations"]} == set(periods)
        assert results[-1]["data"]["value"] == "210000"
    else:
        assert not answer["citations"]


@pytest.mark.parametrize(
    "question,accepted",
    [
        ("Перечисли годы с наибольшим значением за те же годы.", True),
        ("А что с максимумом на этой же выборке?", True),
        ("На оставшихся годах перечисли пики с максимальной суммой субсидий.", False),
        ("На тех же годах максимум, но с субсидиями.", False),
        ("А теперь максимум с субсидиями?", False),
        ("And the maximum without subsidies?", False),
        ("А что с максимумом капитальных затрат за те же годы?", False),
        ("Что с максимумом за те же годы по дивидендам?", False),
        ("List periods with the highest amount of subsidies for the same years.", False),
        ("List peaks without subsidies for the remaining years. Maximum?", False),
        ("А что с максимумом выручки на оставшихся годах?", False),
        ("Верни горизонт целиком и пересчитай максимум.", False),
    ],
)
async def test_result_description_does_not_authorize_using_the_wrong_row_or_window(
    question, accepted
):
    app, gateway = await narrow(Window(), "native", RU)
    gateway.replies.extend([compute("native", "max", saved=True), finish("native", [])])
    answer = await send(app, question, "same")
    assert answer["satisfactory"] == accepted, answer
    if not accepted:
        assert not answer["citations"]


@pytest.mark.parametrize(
    "question",
    [
        "Не возвращай горизонт целиком. Пересчитай минимум.",
        "Не восстанавливай полный горизонт. Где минимум?",
        "Не надо сейчас возвращать весь горизонт. Где минимум?",
        "Возвращать горизонт целиком не нужно. Где минимум?",
        "Never restore the entire horizon. Minimum?",
        "Do not restore the entire horizon. Minimum?",
    ],
)
async def test_negated_restore_cannot_authorize_expansion(question):
    parser, wire = Window(), "native"
    app, gateway = await narrow(parser, wire, RU)
    gateway.replies.extend(
        [*read(wire, parser, parser.profit, YEARS), compute(wire, "min"), finish(wire, [])]
    )
    answer = await send(app, question, "restore")
    assert not answer["satisfactory"] and not answer["citations"]
