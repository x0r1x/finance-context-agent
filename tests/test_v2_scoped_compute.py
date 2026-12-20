"""Read snapshot -> strict scoped computation. No model or HTTP adapters."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from finance_context_agent.v2.tools.coverage import source_ref
from finance_context_agent.v2.tools.data_contract import Gap, ScopedCompute
from finance_context_agent.v2.tools.scope_select import select
from finance_context_agent.v2.tools.scoped_compute import (
    _align,
    calculate_scoped,
    parameters,
    save_scope,
)

YEARS = ["2023", "2024", "2025", "2026", "2027"]
QUESTION = "Теперь без первых двух прогнозных лет. Где минимум?"


def snapshot(
    values=(100, 120, 65, 90, 110),
    *,
    reverse=False,
    window=YEARS,
    scenario=None,
    missing_key=None,
    undated=False,
    grain=None,
    missing_phase=False,
    iso=False,
    missing_header=None,
    quote="Ряд EBITDA за годы модели",
):
    st = {"identity": ["tenant", "analyst", "thread", "book", "version", "catalog"], "obs": {}}
    headers, observed, bound = [], {}, {}
    sheet = "Inputs" if reverse else "План"
    cells = ["Z49", "Q49", "M49", "F49", "B49"] if reverse else [c + "12" for c in "DEFGH"]
    for index, key in enumerate(YEARS):
        phase = "actual" if index == 0 else "forecast"
        timeline = {
            "start_date": key + "-01-01",
            "end_date": key + "-12-31",
            "flags": {phase: True},
        }
        if undated is True or undated == key:
            timeline = {"flags": {"прогноз": index != 0, "факт": index == 0}}
        if missing_phase:
            timeline["flags"] = {}
            phase = None
        actual = key + "-12-31" if iso else key
        if missing_header != key:
            headers.append({**timeline, "period_key": actual})
        if key not in window or key == missing_key:
            continue
        value = values[index]
        c = {
            "job_id": "book",
            "snapshot": "version",
            "sheet": sheet,
            "cell": cells[index],
            "label": "EBITDA без субсидий",
            "row_key": "ebitda",
            "period_id": actual,
            "phase": phase,
            "scenario": "stress" if scenario == key else "base",
            "timeline": {**timeline, "axis_id": "fy"},
            "unit": {"kind": "money", "scale": "m", "currency": "RUB"},
            "scale_factor": 1000000,
            "value": value,
            "value_status": "empty" if value is None else "cached",
        }
        key = actual
        observed[key] = {**c, "source": {"cell": c["cell"]}}
        if value is not None:
            bound[key] = source_ref(c)
            st["obs"][bound[key]] = {"citation": c, "usable": True, "turn": "read"}
    keys = window[::-1] if reverse else window
    if iso:
        keys = [k + "-12-31" for k in keys]
    coverage = {
        "part": 1,
        "sheet": sheet,
        "row_key": "ebitda",
        "snapshot": "version",
        "dimensions": {"axis_id": "fy"},
        "expected": keys,
        "required": keys,
        "bound": bound,
        "unavailable": [k for k in keys if k not in bound],
    }
    for item in st["obs"].values():
        item["coverage"] = coverage
    row_axes = [{"id": "fy", "grain": grain, "periods": headers[::-1] if reverse else headers}]
    data = save_scope(
        st,
        "book",
        "version",
        coverage,
        row_axes,
        observed,
        quote,
        {},
        missing=[f"{k}: нет данных" for k in keys if k not in bound],
    )
    return st, data["refs"], bound, coverage


def edge(q=QUESTION, origin="calendar", action="exclude"):
    ref = next(k for k, p in parameters(q).items() if p["unit"] == "year")
    return {action: {"first": ref, "by": "year", "from": origin, "where": {"phase": "forecast"}}}


def run(st, refs, q=QUESTION, steps=None, expr=None, task=None):
    call = ScopedCompute.model_validate(
        {
            "scope": refs["scope_ref"],
            "select": steps or [],
            "expr": expr or {"min": refs["series_ref"]},
        }
    )
    return calculate_scoped(call, st, "book", "version", q, task or {"turn": "calc"})


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("first", "last", "result", "periods"),
    [
        (100, 110, "90000000", ["2026"]),
        (75, 110, "75000000", ["2023"]),
        (100, 90, "90000000", ["2026", "2027"]),
        (None, 110, "90000000", ["2026"]),
        (100, None, "90000000", ["2026"]),
    ],
)
def test_ordered_scope_replay_ties_and_restore(reverse, first, last, result, periods):
    st, root, _, coverage = snapshot((first, 120, 65, 90, last), reverse=reverse)
    frozen = deepcopy(st)
    task = {"turn": "calc", "reads": [coverage]}
    out = run(st, root, steps=[edge()], task=task)
    assert out == run(st, root, steps=[edge()], task=task)
    data = out["data"]
    assert (data["value"], data["periods"]) == (result, periods)
    assert out["status"] == ("partial" if None in (first, last) else "ok")
    assert data["coverage"]["used"] == [
        k for k in ("2023", "2026", "2027") if k in coverage["bound"]
    ]
    assert list(data["coverage"]["excluded"]) == ["2024", "2025"]
    assert set(data["coverage"]["unknown"]) == set(coverage["unavailable"])
    if first == 100 and last == 110:
        assert ("Inputs!F49" if reverse else "План!G12") in out["facts"][0]["text"]
    child = data["refs"]
    assert child["parent_ref"] == root["scope_ref"]
    assert len(st["scopes"]) == 2
    assert st["series"] == frozen["series"]
    assert st["scopes"][root["scope_ref"]] == frozen["scopes"][root["scope_ref"]]
    other = run(st, child, "А максимум?", expr={"max": child["series_ref"]})["data"]
    assert other["refs"]["scope_ref"] == child["scope_ref"]
    assert other["refs"]["result_ref"] != child["result_ref"]
    assert other["value"] == str(max(x for x in (first, 90, last) if x) * 1000000)
    assert run(st, root, "Сними исключение")["data"]["value"] == "65000000"


@pytest.mark.parametrize(
    ("origin", "value"), [("calendar", "90000000"), ("selection", "110000000")]
)
def test_calendar_not_window(origin, value):
    st, root, *_ = snapshot(window=YEARS[2:])
    q = "Find the minimum excluding the first two forecast years."
    assert run(st, root, q, [edge(q, origin)])["data"]["value"] == value


def test_omitted_read_year_still_required_even_after_narrower_retry():
    st, root, *_ = snapshot(window=YEARS[1:], quote="Покажи последние пять лет")
    out = run(st, root, steps=[edge()])
    assert out["status"] == "partial"
    assert out["facts"][0]["missing_keys"] == ["2023"]


@pytest.mark.parametrize(
    "q",
    [
        "Где минимум за 2026 и 2027 годы?",
        "Where is the minimum for 2026 and 2027?",
        "Минимум за 2023, 2026 и 2027?",
    ],
)
def test_listed_periods_are_a_required_set(q):
    st, root, *_ = snapshot()
    with pytest.raises(Gap):
        run(st, root, q)
    [key] = parameters(q)
    result = run(st, root, q, [{"keep": {"periods": key}}])
    assert result["data"]["value"] == "90000000"
    assert result["data"]["coverage"]["used"] == parameters(q)[key]["value"]


@pytest.mark.parametrize(
    "q",
    [
        "Не ограничивайся 2026–2027. Где минимум?",
        "Не оставляй только 2026–2027.",
        "Do not keep 2026 and 2027 only.",
    ],
)
def test_negation_does_not_issue_a_positive_selection(q):
    st, root, *_ = snapshot()
    assert not parameters(q)
    with pytest.raises(Gap, match="отрицании"):
        run(st, root, q)


def test_switch_of_counting_origin_requires_original_scope():
    st, root, *_ = snapshot(window=YEARS[2:])
    q1 = "Убери первые два прогнозных года всей модели."
    q2 = "Теперь убери первые два прогнозных года внутри окна."
    child = run(st, root, q1, [edge(q1)])["data"]["refs"]
    for proposal in ([], [edge(q2, "selection")]):
        with pytest.raises(Gap, match="отсчёта"):
            run(st, child, q2, proposal)
    assert run(st, root, q2, [edge(q2, "selection")])["data"]["value"] == "110000000"


def test_scenario_and_stale_or_cross_scope_refs():
    st, root, bound, _ = snapshot(scenario="2026")
    with pytest.raises(Gap, match="сценари"):
        run(st, root, steps=[edge()])
    with pytest.raises(Gap, match="принадлежит"):
        run(st, root, "Минимум", expr={"min": "r_" + "f" * 24})
    old = deepcopy(st)
    old["identity"][2] = "other"
    with pytest.raises(Gap, match="сессии"):
        run(old, root)
    st["obs"][bound["2023"]]["citation"]["value"] = 9999
    with pytest.raises(Gap, match="недоступно"):
        run(st, root)


@pytest.mark.parametrize(
    "expr",
    [
        {"median": "r_" + "0" * 24},
        {"min": "../read.xlsx"},
        {"min": "r_" + "0" * 24, "max": "r_" + "0" * 24},
        {"sub": ["obs_" + "1" * 24]},
        {"pct_change": [1, 2]},
        {"min": {"sub": ["a", "b"]}},
    ],
)
def test_only_known_operands_and_single_operation(expr):
    with pytest.raises(ValidationError):
        ScopedCompute(scope="s_" + "3" * 24, expr=expr)


@pytest.mark.parametrize(
    ("op", "order", "value"),
    [
        ("pct_change", ["2027", "2023"], "0.25"),
        ("pct_change", ["2023", "2027"], "-0.2"),
        ("sub", ["2027", "2023"], "20000000"),
        ("sub", ["2023", "2027"], "-20000000"),
    ],
)
def test_fraction_and_order(op, order, value):
    st, root, bound, _ = snapshot((80, 120, 65, 90, 100))
    args = [bound[k] for k in order]
    out = run(st, root, "Сравни два периода", expr={op: args})
    assert out["status"] == "ok"
    assert out["data"]["value"] == value
    assert [v["ref"] for v in out["data"]["inputs"]] == args
    expected = ["current", "base"] if op == "pct_change" else ["minuend", "subtrahend"]
    assert [v["role"] for v in out["data"]["inputs"]] == expected


@pytest.mark.parametrize("base", [0, -10])
def test_non_positive_base(base):
    st, root, bound, _ = snapshot((base, 120, 65, 90, 100))
    with pytest.raises(Gap, match="база"):
        run(st, root, "Изменение", expr={"pct_change": [bound["2027"], bound["2023"]]})


@pytest.mark.parametrize(
    "q,count",
    [
        ("Без первых трёх кварталов", 3),
        ("Без первого года", 1),
        ("Без первого одного года", 1),
        ("Keep the last two months", 2),
    ],
)
def test_ordinal_count(q, count):
    [p] = parameters(q).values()
    assert p["value"] == count


def test_required_rule_cannot_be_omitted_reversed_repeated_or_reapplied():
    st, root, *_ = snapshot()
    with pytest.raises(Gap, match="условия отбора"):
        run(st, root)
    with pytest.raises(Gap, match="уже применено"):
        run(st, root, steps=[edge(), edge(origin="selection")])
    with pytest.raises(Gap, match="фаза"):
        run(st, root, steps=[{"exclude": {**edge()["exclude"], "where": {"phase": "actual"}}}])
    selected = run(st, root, steps=[edge()])["data"]["refs"]
    with pytest.raises(Gap, match="уже применено"):
        run(st, selected, steps=[edge(origin="selection")])


def test_known_exclusion_can_discard_an_unknown_without_waiving_unrelated_gaps():
    st, root, _, coverage = snapshot(missing_key="2024")
    out = run(st, root, steps=[edge()], task={"reads": [coverage]})
    assert out["status"] == "ok"
    assert out["data"]["coverage"]["used"] == ["2023", "2026", "2027"]


def test_equal_values_do_not_justify_inverting_roles_and_only_endpoints_are_needed():
    st, root, bound, coverage = snapshot((100, 120, None, 90, 100))
    q = "Изменение с 2023 по 2027"
    task = {"reads": [coverage]}
    with pytest.raises(Gap, match="Порядок"):
        run(st, root, q, expr={"pct_change": [bound["2023"], bound["2027"]]}, task=task)
    out = run(st, root, q, expr={"pct_change": [bound["2027"], bound["2023"]]}, task=task)
    assert out["data"]["coverage"]["unused"] == YEARS[1:4]
    assert out["status"] == "ok"
    assert out["data"]["value"] == "0"


def test_keep_range_then_exclude_and_anchor():
    st, root, *_ = snapshot()
    q = "Оставь 2025–2027, убери первые два прогнозных года внутри окна."
    keep = {
        "keep": {"periods": next(k for k, p in parameters(q).items() if p["unit"] == "periods")}
    }
    with pytest.raises(Gap, match="отсчёта"):
        run(st, root, q, [keep, edge(q)])
    assert run(st, root, q, [keep, edge(q, "selection")])["data"]["periods"] == ["2027"]
    with pytest.raises(Gap):
        run(st, root, q, [edge(q, "selection"), keep])


def test_phase_and_last():
    st, root, *_ = snapshot()
    q = "Оставь прогноз"
    assert run(st, root, q, [{"keep": {"phase": "forecast"}}])["data"]["periods"] == ["2025"]
    q = "Оставь последние два года"
    step = {"keep": {"last": next(iter(parameters(q))), "by": "year", "from": "selection"}}
    assert run(st, root, q, [step])["data"]["coverage"]["used"] == YEARS[-2:]


@pytest.mark.parametrize(
    ("question", "by", "keys"),
    [
        ("Оставь первый год", "year", ["a", "b"]),
        ("Keep the first quarter", "quarter", ["a"]),
        ("Keep the first month", "month", ["a"]),
    ],
)
def test_grouping_uses_dates_not_positions(question, by, keys):
    points = {
        "a": {"start_date": "2031-09-01", "end_date": "2031-09-30"},
        "b": {"start_date": "2031-10-01", "end_date": "2031-10-31"},
        "c": {"start_date": "2032-01-01", "end_date": "2032-01-31"},
    }
    rule = {"keep": {"first": next(iter(parameters(question))), "by": by, "from": "calendar"}}
    selected, _, _ = select(
        {"selected": list(points), "excluded": {}},
        dict(reversed(list(points.items()))),
        [rule],
        question,
    )
    assert selected == keys


def test_unknown_phase_cannot_shift_ordinal():
    st, root, *_ = snapshot(missing_key="2023")
    st["series"][root["series_ref"]]["calendar"]["2023"]["phase"] = None
    with pytest.raises(Gap, match="фаза"):
        run(st, root, steps=[edge()])


def test_two_points_cannot_close_a_wider_obligation_without_an_explicit_pair():
    st, root, bound, coverage = snapshot()
    out = run(
        st,
        root,
        "Сравни годы",
        expr={"sub": [bound["2027"], bound["2023"]]},
        task={"reads": [coverage]},
    )
    assert out["status"] == "partial"
    assert set(out["data"]["coverage"]["unknown"]) == set(YEARS[1:4])


def test_bound_resource_failure_keeps_previous_results():
    st, root, *_ = snapshot()
    st["results"] = {str(n): {} for n in range(64)}
    with pytest.raises(Gap, match="лимит"):
        run(st, root, "Минимум")
    assert st["results"] == {str(n): {} for n in range(64)}


@pytest.mark.parametrize(
    "q",
    [
        "Где минимум за 2026–2027?",
        "Минимум с 2026 по 2027",
        "Minimum from 2026 to 2027",
        "Minimum 2026-2027",
        "Минимум в 2026—2027 гг.",
    ],
)
def test_stated_window_must_match_or_be_selected(q):
    st, root, *_ = snapshot(reverse=True)
    with pytest.raises(Gap, match="Отбор"):
        run(st, root, q)
    [(ref, p)] = parameters(q).items()
    assert p["value"] == YEARS[-2:]
    data = run(st, root, q, [{"keep": {"periods": ref}}])["data"]
    assert data["coverage"]["used"] == YEARS[-2:]
    assert data["value"] == "90000000"
    narrow, subset, *_ = snapshot(window=YEARS[-2:])
    assert run(narrow, subset, q)["data"]["value"] == "90000000"
    short, single, *_ = snapshot(window=YEARS[-1:])
    with pytest.raises(Gap, match="запрошенных лет"):
        run(short, single, q, [{"keep": {"periods": ref}}])


@pytest.mark.parametrize(
    "q",
    [
        "Теперь без первых 2 прогнозных лет. Где минимум?",
        "Exclude the first two forecast years. Minimum?",
        "Убери первые два прогнозных года всей модели.",
    ],
)
def test_ordinal_alias_does_not_drop_the_next_group(q):
    st, root, *_ = snapshot()
    child = run(st, root, steps=[edge()])["data"]["refs"]
    with pytest.raises(Gap):
        run(st, child, q, [edge(q, "selection")])
    assert run(st, child, q)["data"]["value"] == "90000000"
    assert len(st["scopes"]) == 2


@pytest.mark.parametrize(
    "q",
    [
        "Не убирай первые два прогнозных года. Где минимум?",
        "Не исключайте первые два года прогноза.",
        "Do not remove the first two forecast years.",
        "Don't exclude the first 2 years.",
    ],
)
def test_negated_selector_cannot_turn_into_keep(q):
    st, root, *_ = snapshot()
    assert not parameters(q)
    for steps in [[], [edge()]]:
        with pytest.raises(Gap, match="отрицании") as err:
            run(st, root, q, steps)
        assert err.value.status == "ambiguous"


@pytest.mark.parametrize("op", ["sub", "pct_change"])
def test_implicit_range_is_an_ordered_pair_for_binary_operations(op):
    st, root, bound, _ = snapshot()
    q = "Change from 2026 to 2027"
    pair = [bound["2027"], bound["2026"]]
    assert run(st, root, q, expr={op: pair})["status"] == "ok"
    with pytest.raises(Gap, match="Порядок"):
        run(st, root, q, expr={op: pair[::-1]})


@pytest.mark.parametrize(
    "q",
    [
        "Без первых двух прогнозов внутри окна 2025–2027. Где минимум?",
        "Без первых двух прогнозных лет внутри окна 2025–2027. Где минимум?",
        "Exclude the first two forecasts within the window 2025–2027.",
    ],
)
@pytest.mark.parametrize("window", [YEARS, YEARS[2:]])
def test_window_precedes_the_ordinal_it_qualifies(q, window):
    st, root, *_ = snapshot(window=window)
    [(ref, p), _] = parameters(q).items()
    assert p["value"] == YEARS[2:]
    keep = {"keep": {"periods": ref}}
    out = run(st, root, q, [keep, edge(q, "selection")])
    assert out["data"]["value"] == "110000000"
    assert out["data"]["coverage"]["used"] == ["2027"]
    with pytest.raises(Gap):
        run(st, root, q, [keep, edge(q, "calendar")])
    if window == YEARS:
        with pytest.raises(Gap):
            run(st, root, q, [edge(q, "selection")])


def test_unread_calendar_member_cannot_be_dropped_by_keep():
    q = "Оставь последние три прогнозных года. Где минимум?"
    st, root, *_ = snapshot(window=YEARS[1:-1], quote=q)
    rule = {"last": next(iter(parameters(q))), "by": "year", "where": {"phase": "forecast"}}
    with pytest.raises(Gap, match="2027") as err:
        run(st, root, q, [{"keep": {**rule, "from": "calendar"}}])
    assert err.value.status == "partial"
    assert run(st, root, q, [{"keep": {**rule, "from": "selection"}}])["status"] == "ok"
    full, all_years, *_ = snapshot(values=(100, 120, 65, 90, 30), window=YEARS[1:], quote=q)
    out = run(full, all_years, q, [{"keep": {**rule, "from": "calendar"}}])
    assert out["data"]["periods"] == ["2027"]


@pytest.mark.parametrize("op", ["sub", "pct_change"])
@pytest.mark.parametrize(
    "q",
    [
        "Изменение с 2023 года по 2027 год",
        "На сколько изменилась EBITDA в 2027 году к 2023 году?",
        "Change in 2027 compared with 2023",
    ],
)
def test_direction_survives_period_nouns(q, op):
    st, root, bound, _ = snapshot()
    pair = [bound["2027"], bound["2023"]]
    data = run(st, root, q, expr={op: pair})["data"]
    assert data["value"] == ("10000000" if op == "sub" else "0.1")
    with pytest.raises(Gap, match="Порядок"):
        run(st, root, q, expr={op: pair[::-1]})


def test_quarter_and_year_on_one_axis_are_not_comparable():
    st, root, bound, _ = snapshot()
    calendar = st["series"][root["series_ref"]]["calendar"]
    calendar["2025Q1"] = {**calendar.pop("2025"), "end_date": "2025-03-31"}
    citations = [st["obs"][bound[k]]["citation"] for k in YEARS]
    with pytest.raises(Gap, match="частоты"):
        _align(citations, calendar, sorted(calendar))


@pytest.mark.parametrize("number", [0, 33, 100])
def test_bad_count_does_not_silently_remove_the_filter(number):
    st, root, *_ = snapshot()
    with pytest.raises(Gap):
        run(st, root, f"Оставь последние {number} лет")


@pytest.mark.parametrize(
    "q",
    [
        "Оставь прогноз и убери первый год. Где минимум?",
        "Keep forecast and exclude the first year. Minimum?",
    ],
)
def test_phase_cannot_move_after_ordinal(q):
    st, root, *_ = snapshot(values=(100, 20, 65, 90, 110))
    phase = {"keep": {"phase": "forecast"}}
    first = {"exclude": {"first": next(iter(parameters(q))), "by": "year", "from": "selection"}}
    result = run(st, root, q, [phase, first])["data"]
    assert result["value"] == "65000000"
    for wrong in [[first, phase], [first], [phase]]:
        with pytest.raises(Gap):
            run(st, root, q, wrong)


@pytest.mark.parametrize("reverse", [False, True])
def test_confirmed_ordinal_year_axis_never_fabricates_dates(reverse):
    st, root, *_ = snapshot(undated=True, grain="year", reverse=reverse)
    out = run(st, root, steps=[edge()])
    assert out["status"] == "ok"
    assert out["data"]["periods"] == ["2026"]
    assert out["data"]["coverage"]["used"] == ["2023", "2026", "2027"]
    assert all(
        "start_date" not in c["timeline"] and "end_date" not in c["timeline"]
        for c in out["facts"][0]["citations"]
    )
    child = out["data"]["refs"]
    assert (
        run(st, child, "Максимум", expr={"max": root["series_ref"]})["data"]["value"] == "110000000"
    )
    assert run(st, root, "Минимум")["data"]["value"] == "65000000"


@pytest.mark.parametrize(
    "options",
    [
        {"grain": None},
        {"grain": "quarter"},
        {"missing_phase": True},
        {"undated": "2025"},
        {"missing_header": "2025"},
        {"iso": True},
    ],
)
def test_undated_period_needs_unique_annual_axis_and_known_phase(options):
    st, root, *_ = snapshot(**({"undated": True, "grain": "year"} | options))
    with pytest.raises(Gap):
        run(st, root, "Минимум")


@pytest.mark.parametrize("iso", [False, True])
@pytest.mark.parametrize("header", [None, "2025"])
@pytest.mark.parametrize(
    "q",
    [
        "Где минимум с 2023 года по 2027 год?",
        "Где минимум за 2023–2027?",
        "Оставь 2023–2027. Где минимум?",
    ],
)
def test_unread_year_gap_in_annual_window(iso, header, q):
    st, root, *_ = snapshot(window=YEARS[:2] + YEARS[3:], iso=iso, missing_header=header, quote=q)
    [param] = parameters(q)
    out = run(st, root, q, [{"keep": {"periods": param}}])
    assert out["status"] == "partial"
    assert out["facts"][0]["missing_keys"] == ["2025-12-31" if iso and not header else "2025"]


def test_verified_annual_alias_preserves_the_original_key():
    q = "Оставь 2023–2027. Где минимум?"
    st, root, *_ = snapshot(iso=True, quote=q)
    data = run(st, root, q, [{"keep": {"periods": next(iter(parameters(q)))}}])["data"]
    assert data["periods"] == ["2025-12-31"]
    assert data["value"] == "65000000"


@pytest.mark.parametrize(
    "q",
    [
        "Минимум за 2025Q1–2025Q4",
        "Оставь 2025Q1–2025Q4",
        "Minimum from Q1 to Q4",
    ],
)
def test_unsupported_quarter_range_is_not_a_list(q):
    with pytest.raises(Gap, match="кварталов"):
        select({"selected": ["2025Q1", "2025Q4"], "excluded": {}}, {}, [], q)
    listed = "Оставь 2025Q1 и 2025Q4"
    chosen, _, _ = select(
        {"selected": ["2025Q1", "2025Q4"], "excluded": {}},
        {"2025Q1": {}, "2025Q4": {}},
        [{"keep": {"periods": next(iter(parameters(listed)))}}],
        listed,
    )
    assert chosen == ["2025Q1", "2025Q4"]


def test_last_calendar_year_does_not_lose_unread_quarter():
    q = "Оставь последний год. Где минимум?"
    quarters = {
        f"2025Q{i + 1}": {"start_date": f"2025-{3 * i + 1:02}-01", "end_date": f"2025-{end}"}
        for i, end in enumerate(("03-31", "06-30", "09-30", "12-31"))
    }
    rule = {"last": next(iter(parameters(q))), "by": "year", "from": "calendar"}
    with pytest.raises(Gap, match="2025Q3") as err:
        select(
            {"selected": ["2025Q1", "2025Q2", "2025Q4"], "excluded": {}},
            quarters,
            [{"keep": rule}],
            q,
        )
    assert err.value.status == "partial"
