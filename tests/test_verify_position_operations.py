import hashlib
from copy import deepcopy
from datetime import date
from decimal import Decimal, localcontext

import pytest

from finance_context_agent.agent.verify.position_operations import (
    Component,
    Edit,
    Policy,
    Request,
    Result,
    RowScope,
    Threshold,
    evaluate,
    verify_result,
)
from finance_context_agent.agent.verify.positions import Snapshot, verify_raw
from tests.test_verify_positions import (
    DICTIONARIES,
    EUR,
    MONEY,
    RELEASE,
    USD,
    capture,
    check,
    position,
    tag,
)


def inputs(operation, *items, **options):
    refs = tuple(item.ref for item in items)
    policy = Policy(
        version="local/1", producer_version=RELEASE.producer_version,
        supported=frozenset({(operation, MONEY)}),
        calendars={("calendar", "annual"), ("calendar", "monthly")},
        concepts={"freight", "revenue"}, perimeters={"group", "shop"},
        additive=tuple(Component(ref=r, leaves={r.position_id}) for r in refs),
    )
    request = Request(
        execution_id="execution-A", scenario_version="initial", policy_version=policy.version,
        operation=operation, refs=refs, method_version="position-arithmetic/1",
        evaluator_version="position-exact/1", **options,
    )
    return request, dict(saved=items, resolved=items, policy=policy, dictionaries=DICTIONARIES)


def row_scope(*items):
    records = "".join(f"{s.ref.position_id}:expense\n" for s in items)
    return RowScope(
        release=RELEASE, row_key="charges", period_id="2044", state="complete", exclusions=(),
        total=len(items), members_sha256=hashlib.sha256(records.encode("ascii")).hexdigest(),
    )


@pytest.mark.parametrize(
    "multiplier, base, expected", [("1", "431", 438), ("1000", "431000", 431007)]
)
def test_scale_once_and_reject_reapplication(multiplier, base, expected):
    left = capture(position(raw="431", multiplier=multiplier, base=base))
    right = capture(position("G", raw="7"))
    request, kwargs = inputs("sum", left, right)
    with localcontext() as ctx:
        ctx.prec = 2
        answer = evaluate(request, **kwargs)
    assert answer.value == expected
    restored = Result.model_validate_json(answer.model_dump_json())
    assert verify_result(restored, expected=request, **kwargs) == answer
    for value in (Decimal(expected * 1000), Decimal(-expected)):
        with pytest.raises(ValueError, match="result_or_citation_mismatch"):
            verify_result(answer.model_copy(update={"value": value}), expected=request, **kwargs)


def test_sum_requires_positive_disjointness_evidence_for_each_component():
    items = capture(position()), capture(position("G"))
    request, kwargs = inputs("sum", *items)
    policy = kwargs["policy"]
    component, other = policy.additive
    total = other.model_copy(update={"leaves": component.leaves | other.leaves})
    for additive in ((), (component,), (component, total)):
        kwargs["policy"] = policy.model_copy(update={"additive": additive})
        with pytest.raises(ValueError, match="missing_or_overlapping_components"):
            evaluate(request, **kwargs)
    request, kwargs = inputs("sum", items[0], items[0])
    with pytest.raises(ValueError, match="repeated_position"):
        evaluate(request, **kwargs)


@pytest.mark.parametrize("left, right", [
    (position(unit=USD), position("G")),
    (position(kind="price", den=("physical", "kg")), position("G", kind="price",
                                                              den=("physical", "t"))),
    (position(kind="fx", den=USD), position("G", kind="fx", unit=USD, den=EUR)),
])
def test_equal_number_distinct_currency_or_denominator(left, right):
    assert check(left).base == check(right).base
    request, kwargs = inputs("sum", capture(left), capture(right))
    with pytest.raises(ValueError, match="incompatible_units"):
        evaluate(request, **kwargs)


def test_valid_unit_cannot_authorize_an_unsupported_operation():
    left, right = position(unit=USD), position("Y", unit=USD)
    assert check(left).dimension.numerator == USD
    request, kwargs = inputs("sum", capture(left), capture(right))
    with pytest.raises(ValueError, match="unsupported_operation"):
        evaluate(request, **kwargs)


@pytest.mark.parametrize("field, value", [
    ("perimeter", "shop"), ("role", "plan"), ("scenario", "downside"), ("basis", "stock"),
    ("concept", "revenue"), ("basis", "other"),
])
def test_simple_sum_cannot_silently_change_context(field, value):
    other = position("M")
    other["bindings"][0][field]["value"] = value
    request, kwargs = inputs("sum", capture(position()), capture(other))
    with pytest.raises(ValueError, match="context"):
        evaluate(request, **kwargs)


def test_missing_context_blocks_only_the_dependent_operation():
    body = position()
    body["bindings"][0]["role"] = tag(None, state="unknown")
    assert check(body).base == 26
    request, kwargs = inputs("sum", capture(body), capture(position("M")))
    with pytest.raises(ValueError, match="unproven_context"):
        evaluate(request, **kwargs)


def test_recover_edited_point_without_inventing_calendar_or_changing_book():
    body = position("T", raw="6", multiplier="10", base="60")
    body["evidence"][1]["text"] = "Inbound freight"
    body["bindings"][0]["time"] = tag(None, "date", state="unknown")
    item = capture(body)
    request, kwargs = inputs("value", item)
    edit = Edit(
        key="event", author="tester", ref=item.ref, space="base", dimension=MONEY,
        operation="set", before="60", amount="-175", after="-175",
    )
    changed = request.model_copy(update={
        "scenario_version": "updated", "edits": (edit,), "execution_id": "new",
    })
    for expected, value in [(request, 60), (changed, -175), (request, 60)]:
        result = Result.model_validate_json(evaluate(expected, **kwargs).model_dump_json())
        checked = verify_result(result, expected=expected, **kwargs)
        assert checked.value == value
        source = checked.operands[0].source
        assert source.raw == "6" and source.base == 60
        assert source.time is None and source.headers[0].text == "Inbound freight"
    with pytest.raises(ValueError, match="request_mismatch"):
        verify_result(result, expected=changed, **kwargs)
    request, kwargs = inputs("value", item, capture(position()))
    with pytest.raises(ValueError, match="single_point_required"):
        evaluate(request, **kwargs)


@pytest.mark.parametrize("label, sheet, col", [
    ("  Сбор за перевозку, без НДС  ", "Восток", "AK"),
    ("Inbound freight net of VAT", "West", "S"),
])
def test_rule_scope_is_rechecked_before_authorizing_a_scaled_result(label, sheet, col):
    body = position(col, "47.60", multiplier="100", base="4760")
    body["sheet"] = sheet
    for witness in body["evidence"]:
        witness["sheet"] = sheet
    body["evidence"][1]["text"] = label
    unit = body["evidence"][3]
    unit.update(sheet="U", text="100 EUR", cell="G4", range="G4:L4")
    rule = dict(unit, id="scale", kind="rule", rule="scaling/2", text=None)
    body["evidence"].append(rule)
    measure = body["bindings"][0]["measure"]
    measure["storage_multiplier"]["refs"] = ["scale"]
    measure["base"]["refs"].append("scale")
    release = RELEASE.model_copy(update={"sheet_order": (sheet, "U")})
    item = capture(body, release)
    request, kwargs = inputs("value", item)
    result = Result.model_validate_json(evaluate(request, **kwargs).model_dump_json())
    checked = verify_result(result, expected=request, **kwargs)
    assert checked.value == 4760 and checked.operands[0].source.headers[0].text == label
    assert {w.sheet for w in checked.operands[0].source.unit_sources} == {"U"}
    listed = release.model_copy(update={"sheets_complete": False})
    assert check(body, release=listed).base == 4760
    for complete, status in [(True, "sheet_contradiction"), (False, "sheet_unconfirmed")]:
        scoped = release.model_copy(update={"sheet_order": (sheet,), "sheets_complete": complete})
        evidence = capture(body, scoped)
        restricted, args = inputs("value", evidence)
        with pytest.raises(ValueError, match=status):
            evaluate(restricted, **args)
        assert verify_raw(evidence, evidence).raw == "47.60"

    # Both the archived row and the ID response make the same false statement.
    # Neither a valid unit nor a matching arithmetical result repairs this rule.
    rule["sheet"] = "Other"
    kwargs.update(saved=(capture(body, release),), resolved=(capture(deepcopy(body), release),))
    with pytest.raises(ValueError, match="sheet_contradiction"):
        verify_result(result, expected=request, **kwargs)
    assert verify_raw(kwargs["saved"][0], kwargs["resolved"][0]).raw == "47.60"


def test_display_evidence_is_part_of_replay_even_at_equal_base():
    body = position("T", "400")
    request, kwargs = inputs("value", capture(body))
    valid = evaluate(request, **kwargs)
    body["evidence"][4]["cell"] = "U23"
    kwargs.update(saved=(capture(body),), resolved=(capture(deepcopy(body)),))
    limited = evaluate(request, **kwargs)
    assert limited.value == valid.value == 400
    assert limited.operands[0].source.display_divisor is None
    assert verify_result(limited, expected=request, **kwargs) == limited
    with pytest.raises(ValueError, match="result_or_citation_mismatch"):
        verify_result(valid, expected=request, **kwargs)


def test_one_retry_key_per_target_and_author_across_the_entire_scenario_log():
    first, second = capture(position("C", "44")), capture(position("Z", "44"))
    edit = Edit(
        key="turn-a", author="owner", ref=first.ref, space="base", dimension=MONEY,
        operation="add", before="44", amount="6", after="50",
    )
    peer = edit.model_copy(update={"ref": second.ref})
    next_edit = edit.model_copy(update={"key": "turn-b", "before": "50", "after": "56"})
    request, kwargs = inputs("sum", first, second, edits=(edit, peer, next_edit))
    result = evaluate(request, **kwargs)
    assert result.value == 106
    replay = Request.model_validate_json(request.model_dump_json())
    restored = Result.model_validate_json(result.model_dump_json())
    kwargs["saved"] = tuple(
        Snapshot.model_validate_json(i.model_dump_json()) for i in (first, second)
    )
    assert verify_result(restored, expected=replay, **kwargs) == result
    retry = next_edit.model_copy(update={"key": "turn-a"})
    noop = edit.model_copy(update={"amount": "0", "after": "44"})
    for edits in (
        (edit, retry),
        (edit, peer, retry),
        (edit, next_edit, retry.model_copy(update={"before": "56", "after": "62"})),
        (edit, peer, retry.model_copy(update={"operation": "set", "amount": "56"})),
        (edit, peer.model_copy(update={"author": "stranger"})),
        (noop, noop),
    ):
        bad = replay.model_copy(update={"edits": edits})
        with pytest.raises(ValueError, match="edit_key_conflict"):
            evaluate(bad, **kwargs)
        forged = restored.model_copy(update={"request": bad})
        with pytest.raises(ValueError, match="edit_key_conflict"):
            verify_result(forged, expected=bad, **kwargs)
        with pytest.raises(ValueError, match="request_mismatch"):
            verify_result(forged, expected=replay, **kwargs)


@pytest.mark.parametrize("operation", ["sum", "difference"])
def test_decimal_span_includes_both_raw_edit_products(operation):
    def edited(col, value):
        point = capture(position(col, "0", multiplier=value, base="0"))
        edit = Edit(
            key="set", author="owner", ref=point.ref, space="raw", dimension=MONEY,
            operation="set", before="0", amount=value, after=value,
        )
        return point, edit

    high, left = edited("BR", "1e1000")
    low, right = edited("CM", "1e-1000")
    request, kwargs = inputs(operation, high, low, edits=(left, right))
    expected = (
        "1" + "0" * 2000 + "." + "0" * 1999 + "1"
        if operation == "sum" else "9" * 2000 + "." + "9" * 2000
    )
    with localcontext() as ctx:
        ctx.prec, ctx.Emax, ctx.Emin = 2, 8, -8
        answer = evaluate(request, **kwargs)
        restored = Result.model_validate_json(answer.model_dump_json())
        assert verify_result(restored, expected=request, **kwargs).value == Decimal(expected)
        with pytest.raises(ValueError, match="result_or_citation_mismatch"):
            rounded = answer.model_copy(update={"value": Decimal("1e2000")})
            verify_result(rounded, expected=request, **kwargs)


def test_annual_and_monthly_flows_and_forged_duration():
    for mutation, reason in [
        ({"days": 365}, "time_bounds"),
        ({"days": 31, "frequency": "monthly", "end": "2044-02-01"}, "incompatible_periods"),
    ]:
        body = position()
        body["bindings"][0]["time"]["value"].update(mutation)
        request, kwargs = inputs("sum", capture(body), capture(position("M")))
        with pytest.raises(ValueError, match=reason):
            evaluate(request, **kwargs)


def test_explicit_variance_has_direction_and_sign():
    target = position("P", raw="31")
    target["bindings"][0]["role"]["value"] = "plan"
    actual, plan = capture(position()), capture(target)
    request, kwargs = inputs("actual_minus_plan", actual, plan)
    assert evaluate(request, **kwargs).value == -5
    request, kwargs = inputs("actual_minus_plan", plan, actual)
    with pytest.raises(ValueError, match="variance_direction"):
        evaluate(request, **kwargs)


def test_ratio_on_one_date_requires_exact_division_and_specific_book():
    def balance(col, raw, release=RELEASE):
        body = position(col, raw=raw)
        binding = body["bindings"][0]
        binding["time"]["value"].update(kind="instant", days=0, end="2044-01-01")
        binding["basis"]["value"] = "stock"
        return capture(body, release)

    request, kwargs = inputs("ratio", balance("A", "41"), balance("J", "20"))
    result = evaluate(request, **kwargs)
    assert result.value == Decimal("2.05")
    assert result.dimension.kind == "ratio"
    other = RELEASE.model_copy(update={"key": (*RELEASE.key[:2], "elsewhere", *RELEASE.key[3:])})
    for right, reason in [
        (balance("J", "-0"), "zero_denominator"),
        (balance("J", "3"), "inexact_ratio"),
        (balance("J", "20", other), "mixed_publications"),
    ]:
        request, kwargs = inputs("ratio", balance("A", "41"), right)
        with pytest.raises(ValueError, match=reason):
            evaluate(request, **kwargs)


def test_fresh_resolution_and_independent_order_for_equal_values():
    a, b = capture(position()), capture(position("Y"))
    request, kwargs = inputs("difference", a, b)
    result = evaluate(request, **kwargs)
    assert result.value == 0
    for patch in (
        {"refs": (b.ref, a.ref)}, {"evaluator_version": "other"}, {"scenario_version": "other"},
        {"policy_version": "other"}, {"method_version": "other"}, {"execution_id": "other"},
        {"operation": "sum"},
    ):
        forged = result.model_copy(update={"request": request.model_copy(update=patch)})
        with pytest.raises(ValueError, match="request_mismatch"):
            verify_result(forged, expected=request, **kwargs)
    for patch in (
        {"operands": result.operands[::-1]},
        {"dimension": result.dimension.model_copy(update={"numerator": USD})},
    ):
        with pytest.raises(ValueError, match="result_or_citation_mismatch"):
            verify_result(result.model_copy(update=patch), expected=request, **kwargs)
    kwargs["resolved"] = (a, capture(position("Y", raw="26.0")))
    with pytest.raises(ValueError, match="position_changed"):
        verify_result(result, expected=request, **kwargs)


def test_maximum_needs_all_members_and_keeps_ties_or_explicitly_limits_scope():
    items = tuple(
        capture(position(f"A{col}", raw=str(i))) for i, col in enumerate("ABCDEFG")
    )
    # Go beyond one page without repeating a physical address.
    items += tuple(capture(position("B" + col, raw="10")) for col in "ABCDEFGHIJKLMNOPQRSTUV")
    items += tuple(capture(position("C" + col, raw="10")) for col in "ABCDEFGHIJKLMNOPQRS")
    items += (capture(position("DZ", raw="88")),)
    assert len(items) == 49
    scope = row_scope(*items)
    request, kwargs = inputs("maximum", *items, scope=scope)
    assert evaluate(request, **kwargs).selected == (items[-1].ref,)
    for patch in (
        {"members_sha256": "0" * 64}, {"state": "partial", "exclusions": ("hidden area",)},
        {"row_key": "other"}, {"total": 48},
    ):
        altered = request.model_copy(update={"scope": scope.model_copy(update=patch)})
        with pytest.raises(ValueError, match="scope"):
            evaluate(altered, **kwargs)
    request, kwargs = inputs("maximum", *items[:48], scope=scope)
    with pytest.raises(ValueError, match="incomplete_scope"):
        evaluate(request, **kwargs)
    request, kwargs = inputs("maximum", items[9], items[7], scope="shown")
    answer = evaluate(request, **kwargs)
    assert answer.value == 10
    assert answer.selected == (items[9].ref, items[7].ref)
    assert answer.request.scope == "shown"


def test_only_proven_empty_filter_can_support_absence():
    scope = row_scope()
    scope.require_complete(())
    for patch in ({"state": "partial"}, {"exclusions": ("other sheet",)}, {"total": 1}):
        with pytest.raises(ValueError, match="incomplete_scope"):
            scope.model_copy(update=patch).require_complete(())


def test_filter_replay_retains_threshold_and_edit_space_separate_from_the_book():
    left = capture(position(raw="-2", multiplier="1000", base="-2000"))
    right = capture(position("G", raw="1000"))
    scope = row_scope(left, right)
    edit = Edit(
        key="edit-1", author="tester", ref=left.ref, space="raw", dimension=MONEY,
        operation="add", before="-2", amount="2", after="0",
    )
    other = Edit(
        key="edit-2", author="tester", ref=right.ref, space="base", dimension=MONEY,
        operation="add", before="1000", amount="-2000", after="-1000",
    )
    answers = []
    for limit in ("0", "1"):
        threshold = Threshold(operator="lt", threshold=limit, space="base", dimension=MONEY)
        request, kwargs = inputs("filter", left, right, scope=scope, threshold=threshold)
        assert evaluate(request, **kwargs).selected == (left.ref,)
        updated = request.model_copy(update={"scenario_version": "updated", "edits": (edit, other)})
        answer = evaluate(updated, **kwargs)
        assert answer.operands[0].source.base == -2000
        assert answer.operands[0].base == 0
        assert verify_result(answer, expected=updated, **kwargs) == answer
        answers.append(answer)
    assert answers[0].selected == (right.ref,)
    assert answers[1].selected == (left.ref, right.ref)
    with pytest.raises(ValueError, match="request_mismatch"):
        verify_result(answers[0], expected=answers[1].request, **kwargs)
    for patch, reason in [
        ({"after": "1"}, "edit_result"), ({"before": "3", "after": "5"}, "edit_parent"),
        ({"space": "base"}, "edit_parent"),
    ]:
        altered = updated.model_copy(update={"edits": (edit.model_copy(update=patch),)})
        with pytest.raises(ValueError, match=reason):
            evaluate(altered, **kwargs)


def test_explicit_raw_threshold_is_scaled_once_and_never_confused_with_base():
    item = capture(position(raw="3", multiplier="1000", base="3000"))
    threshold = Threshold(operator="lt", threshold="4", space="raw", dimension=MONEY)
    request, kwargs = inputs("filter", item, scope=row_scope(item), threshold=threshold)
    result = evaluate(request, **kwargs)
    assert result.selected == (item.ref,)
    base = threshold.model_copy(update={"space": "base"})
    changed = request.model_copy(update={"threshold": base})
    assert evaluate(changed, **kwargs).selected == ()
    with pytest.raises(ValueError, match="request_mismatch"):
        verify_result(result, expected=changed, **kwargs)


def test_per_period_threshold_accepts_a_leap_year_but_checks_each_duration_and_frequency():
    bodies = []
    for col, year, value in (("D", 2031, "-4"), ("F", 2032, "2"), ("J", 2033, "-8")):
        body = position(col, value)
        start, end = date(year, 1, 1), date(year + 1, 1, 1)
        binding = body["bindings"][0]
        binding["time"]["value"].update(
            start=start.isoformat(), end=end.isoformat(), days=(end - start).days,
        )
        binding["period_id"]["value"] = body["evidence"][2]["text"] = str(year)
        bodies.append(body)
    items = tuple(map(capture, bodies))
    scope = row_scope(*items).model_copy(update={"period_id": None})
    predicate = Threshold(operator="lt", threshold="0", space="base", dimension=MONEY)
    request, kwargs = inputs(
        "filter", *items, scope=scope, threshold=predicate, across_periods=True,
    )
    assert evaluate(request, **kwargs).selected == (items[0].ref, items[2].ref)
    with pytest.raises(ValueError, match="incompatible_periods"):
        evaluate(request.model_copy(update={"across_periods": False}), **kwargs)
    maximum, rank = inputs("maximum", *items, scope=scope, across_periods=True)
    with pytest.raises(ValueError, match="incompatible_periods"):
        evaluate(maximum, **rank)
    leap = bodies[1]["bindings"][0]["time"]["value"]
    for change, error in [
        ({"days": 365}, "time_bounds"),
        ({"days": 31, "end": "2032-02-01", "frequency": "monthly"}, "incompatible_periods"),
    ]:
        leap.update(change)
        kwargs["saved"] = kwargs["resolved"] = tuple(map(capture, bodies))
        with pytest.raises(ValueError, match=error):
            evaluate(request, **kwargs)
