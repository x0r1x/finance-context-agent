"""Accepted requirements, one published calendar, incomplete and reordered reads."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from finance_context_agent.v2.admission import admit
from finance_context_agent.v2.tools import scope_calendar, scope_select, scoped_compute
from finance_context_agent.v2.tools.coverage import source_ref
from finance_context_agent.v2.tools.data_contract import Gap, ScopedCompute

YEARS = [str(y) for y in range(2030, 2036)]
REST = [YEARS[0], *YEARS[2:]]


def accepted(question, turn="a"):
    context = SimpleNamespace(
        question=question, turn_id=turn, job_id="b", task={"turn": turn, "reads": []}
    )
    return admit(context, SimpleNamespace())


def ledger(*, reversed_axis=False, empty=(), tie=False):
    cells = (
        ["C49", "F49", "J49", "M49", "Y49", "AF49"]
        if reversed_axis
        else [f"{letter}17" for letter in "RQPONM"]
    )
    sheet = "Отчёт" if reversed_axis else "Порт"
    st = {"identity": ["client", "user", "thread", "b", "snap", "catalog"], "obs": {}}
    headers, sources = [], {}
    for i, (year, cell) in enumerate(zip(YEARS, cells, strict=True)):
        phase = "actual" if i == 0 else "forecast"
        header = {
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "flags": {phase: True},
        }
        headers.append({"period_key": year, **header})
        sources[year] = {
            "job_id": "b",
            "snapshot": "snap",
            "sheet": sheet,
            "row_key": "profit",
            "label": "Операционная прибыль",
            "period_id": year,
            "cell": cell,
            "phase": phase,
            "scenario": "base",
            "timeline": {**header, "axis_id": "axis"},
            "unit": {"kind": "money", "scale": "k", "currency": "RUB"},
            "scale_factor": 1000,
            "value_status": "empty" if year in empty else "cached",
            "value": None if year in empty else [16, 6, 7, 11, 16, 7 if tie else 11][i],
        }
    if reversed_axis:
        headers.reverse()
    return st, [{"id": "axis", "grain": "year", "periods": headers}], sources


def read(book, task, requested):
    st, axes, sources = book
    seen, bound = {}, {}
    for key in requested:
        c = sources[key]
        seen[key] = {**c, "source": {"sheet": c["sheet"], "cell": c["cell"]}}
        if c["value"] is not None:
            bound[key] = source_ref(c)
            st["obs"][bound[key]] = {"turn": task["turn"], "citation": c, "usable": True}
    req = task["requirements"][0]
    coverage = {
        "part": 1,
        "row_key": "profit",
        "sheet": sources[YEARS[0]]["sheet"],
        "label": "Операционная прибыль",
        "snapshot": "snap",
        "expected": requested,
        "required": requested,
        "unavailable": [k for k in requested if k not in bound],
        "bound": bound,
        "dimensions": {"axis_id": "axis", "scenario": "base"} if bound else {},
        "forbidden_inputs": req["forbidden_inputs"],
        "excluded_outputs": req["excluded_outputs"],
    }
    saved = scope_calendar.save_scope(
        st,
        "b",
        "snap",
        coverage,
        axes,
        seen,
        req["quote"],
        task,
        requested=requested,
        independent=True,
    )
    task["reads"].append(st["series"][saved["refs"]["series_ref"]]["coverage"])
    return saved


def calculate(book, task, saved, *, steps=None, expr=None, initial=True):
    req = task["requirements"][0]
    refs = saved["refs"]
    if steps is None:
        steps = scope_select.expected_steps("", requirement=req)
    call = ScopedCompute(
        scope=refs["scope_ref"], expr=expr or {"min": refs["series_ref"]}, select=steps
    )
    return scoped_compute.calculate_scoped(
        call, book[0], "b", "snap", req["quote"], task, initial=initial
    )


def prevent_reinterpretation(monkeypatch):
    def rejected(*args, **kwargs):
        pytest.fail("execution reparsed the accepted request")

    for module in (scope_calendar, scope_select, scoped_compute):
        for name in (
            "operations",
            "horizon_phase",
            "year_horizon",
            "requested_year_count",
            "all_years",
            "annual_values",
            "selection_subject",
            "requests_matches",
            "ordered_roles",
            "parameters",
            "_ordered_conditions",
            "check_selection_intent",
        ):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, rejected)


@pytest.mark.parametrize("reversed_axis", [True, False])
@pytest.mark.parametrize(
    "phrase", ["Исключи 2031 год", "Исключи только 2031 год", "Exclude only 2031"]
)
@pytest.mark.parametrize("empty", [[], ["2031"]])
def test_excluded_year_is_not_an_input(monkeypatch, reversed_axis, phrase, empty):
    book = ledger(reversed_axis=reversed_axis, empty=empty)
    st, _, sources = book
    task = accepted(f"{phrase}. Minimum?")
    req = task["requirements"][0]
    prevent_reinterpretation(monkeypatch)
    saved = read(book, task, YEARS[::-1])
    binding = st["series"][saved["refs"]["series_ref"]]["binding"]
    assert binding["revision"] == req["revision"]
    assert binding["required"] == REST
    assert list(binding["excluded"]) == ["2031"]
    assert not binding["unread"] and not binding["missing"]
    refs, displayed = scope_calendar.display_selection(st, saved, req["quote"], requirement=req)
    assert displayed == REST
    scope_calendar.check_saved_selection(st, refs["scope_ref"])
    result = calculate(book, task, saved)
    assert result["status"] == "ok"
    proof = result["facts"][0]
    assert proof["requirement"]["revision"] == req["revision"]
    assert proof["requirement"]["periods"] == REST
    assert proof["extrema_refs"] == [source_ref(sources["2032"])]
    assert result["data"]["value"] == "7000"
    assert result["data"]["periods"] == ["2032"]
    assert [i["cell"] for i in proof["inputs"]] == [sources[k]["cell"] for k in REST]
    assert all(i["role"] == "candidate" for i in proof["inputs"])
    assert [c["period_id"] for c in proof["citations"]] == REST
    assert ("Отчёт!J49" if reversed_axis else "Порт!P17") in proof["text"]
    assert result == calculate(book, task, saved)
    with pytest.raises(Gap):
        calculate(book, task, saved, steps=[])
    [key] = saved["parameters"]
    with pytest.raises(Gap):
        calculate(book, task, saved, steps=[{"keep": {"periods": key}}])


@pytest.mark.parametrize("gap", [None, "empty", "unread"])
@pytest.mark.parametrize("reverse", [False, True])
def test_split_pages_require_all_remaining_candidates_and_report_ties(gap, reverse):
    book = ledger(tie=True, reversed_axis=reverse, empty=["2034"] if gap == "empty" else [])
    task = accepted("Исключи только 2031 год. Где минимум?")
    pages = [YEARS[::2], YEARS[1::2]]
    if gap == "unread":
        pages[0] = pages[0][:-1]
    if reverse:
        pages.reverse()
    first = read(book, task, pages[0])
    second = read(book, task, pages[1])
    binding = book[0]["series"][second["refs"]["series_ref"]]["binding"]
    assert binding["missing"] == (["2034"] if gap == "empty" else [])
    assert binding["unread"] == (["2034"] if gap == "unread" else [])
    out = calculate(book, task, second)
    assert out["status"] == ("partial" if gap else "ok")
    assert list(out["data"]["coverage"]["unknown"]) == (["2034"] if gap else [])
    assert out["data"]["periods"] == ["2032", "2035"]
    assert out["facts"][0]["extrema_refs"] == [source_ref(book[2][y]) for y in ("2032", "2035")]
    # New data cannot retroactively complete the earlier result's handle.
    assert calculate(book, task, first)["status"] == "partial"


@pytest.mark.parametrize("operation", ["sub", "pct_change"])
def test_pair_checks_both_roles_even_for_equal_amounts(operation, monkeypatch):
    question = "2034 minus 2030" if operation == "sub" else "Percentage change from 2030 to 2034"
    task = accepted(question)
    book = ledger(empty=["2031", "2032", "2033"], reversed_axis=True)
    refs = [source_ref(book[2][k]) for k in ("2034", "2030")]
    prevent_reinterpretation(monkeypatch)
    saved = read(book, task, YEARS)
    with pytest.raises(Gap, match="Порядок"):
        calculate(book, task, saved, steps=[], expr={operation: refs[::-1]})
    out = calculate(book, task, saved, steps=[], expr={operation: refs})
    assert out["status"] == "ok"
    assert out["data"]["value"] == "0"
    assert out["facts"][0]["requirement"]["periods"] == ["2034", "2030"]
    assert [p["role"] for p in out["data"]["inputs"]] == scope_calendar.OPERAND_ROLES[operation]


def test_changed_revision_or_scenario_cannot_complete_another_page():
    book = ledger()
    task = accepted("Minimum for all years?")
    read(book, task, YEARS[::2])
    next_task = accepted("Minimum for all years?", "b")
    next_task["reads"] = deepcopy(task["reads"])
    saved = read(book, next_task, YEARS[1::2])
    assert calculate(book, next_task, saved)["status"] == "partial"
    book = ledger()
    task = accepted("Minimum for all years?")
    read(book, task, YEARS[::2])
    for key in YEARS[1::2]:
        book[2][key]["scenario"] = "stress"
    with pytest.raises(Gap, match="Несовместимые"):
        read(book, task, YEARS[1::2])


def test_an_old_handle_remains_subject_to_the_new_binding():
    book = ledger()
    opened = accepted("Покажи весь годовой ряд.")
    saved = read(book, opened, YEARS)
    next_task = accepted("Убери первые два прогнозных года. Где минимум?", "b")
    out = calculate(book, next_task, saved, initial=False)
    assert out["data"]["coverage"]["used"] == ["2030", "2033", "2034", "2035"]
    assert out["facts"][0]["requirement"]["revision"] == next_task["requirements"][0]["revision"]
    altered = book[0]["scopes"][out["data"]["refs"]["scope_ref"]]
    altered["selected"].remove("2034")
    with pytest.raises(Gap):
        scope_calendar.check_saved_selection(book[0], out["data"]["refs"]["scope_ref"])


@pytest.mark.parametrize("first_blank", [False, True])
def test_page_with_only_an_excluded_blank_can_come_last(first_blank):
    book = ledger(empty=["2031"])
    task = accepted("Исключи 2031 год. Где минимум?")
    pages = [["2031"], REST] if first_blank else [REST, ["2031"]]
    for page in pages:
        saved = read(book, task, page)
    out = calculate(book, task, saved)
    assert out["status"] == "ok"
    assert out["data"]["coverage"]["used"] == REST
    assert out["data"]["periods"] == ["2032"]


@pytest.mark.parametrize("failure", ["blank", "missing_cache", "missing_source", "axis"])
def test_a_failed_retry_cannot_recover_its_target_from_the_previous_page(failure):
    book = ledger()
    task = accepted("Где минимум за все годы?")
    read(book, task, YEARS)
    point = book[2]["2031"]
    point.update(value=None, value_status="empty")
    if failure == "missing_cache":
        point["value_status"] = "missing_cache"
    if failure == "axis":
        point["timeline"]["axis_id"] = "other"
    if failure == "missing_source":
        point["timeline"].pop("axis_id")
    if failure in {"axis", "missing_source"}:
        assert not scope_calendar.save_scope(
            book[0],
            "b",
            "snap",
            task["reads"][0],
            book[1],
            {"2031": point},
            "Где минимум за все годы?",
            task,
            requested=["2031"],
            independent=True,
        )
        return
    saved = read(book, task, ["2031"])
    if failure == "missing_cache":
        with pytest.raises(Gap, match="Нет чисел"):
            calculate(book, task, saved)
    else:
        out = calculate(book, task, saved)
        assert out["status"] == "partial"
        assert list(out["data"]["coverage"]["unknown"]) == ["2031"]


def test_excluded_blank_from_another_report_cannot_certify_the_page():
    book = ledger(empty=["2031"])
    task = accepted("Исключи 2031 год. Где минимум?")
    read(book, task, REST)
    book[2]["2031"]["report"] = "group"
    with pytest.raises(Gap, match="Несовместимые"):
        read(book, task, ["2031"])
