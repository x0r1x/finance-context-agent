"""Shape, relational integrity, coverage and numeric eligibility are distinct checks."""

import json
from copy import deepcopy
from decimal import Decimal, localcontext

import httpx
import pytest

from finance_context_agent.agent.positions.reading import Assignment, Reading
from finance_context_agent.agent.positions.schema import PositionQuery, Response, parse
from finance_context_agent.agent.positions.transport import PublicationUnavailable
from tests.positions_cases import (
    PIN,
    QUERY,
    ROUTE,
    UNITS,
    absent,
    confirmed,
    document,
    opened,
    position,
)


def reading(doc):
    raw = json.dumps(doc).encode()
    response = parse(Response, raw)
    return Reading(
        schema_version=response.schema_version,
        assignment=Assignment(
            route=ROUTE, publication_id="edition-one", revision=1, endpoint_sha256="e" * 64,
            schema_version="positions-1", producer_version="test-v2",
        ),
        publication=response.publication, selection=response.selection, coverage=response.coverage,
        members_sha256=response.page.members_sha256, positions=response.positions,
    )


@pytest.mark.parametrize("fault", [
    "version", "extra", "missing", "state", "empty", "number", "bool", "untyped",
    "formula", "date", "duration", "slot", "reason", "repeat",
])
def test_strict_shape(fault):
    p = position()
    doc = document([p])
    b = p["bindings"][0]
    if fault == "version":
        doc["schema_version"] = "positions-2"
    if fault == "extra":
        p["source"]["fallback"] = 1
    if fault == "missing":
        del p["source"]["reason"]
    if fault == "state":
        b["role"]["state"] = "missing"
    if fault == "empty":
        b["axis_id"]["refs"] = []
    if fault == "number":
        p["source"]["raw"] = 1.23
    if fault == "bool":
        p["hidden"]["column"] = 1
    if fault == "untyped":
        p["source"]["raw"] = None
    if fault == "formula":
        p["source"]["origin"] = "formula"
    if fault in {"date", "duration"}:
        start = "20320101" if fault == "date" else "2032-01-01"
        b["time"] = confirmed(dict(kind="interval", start=start, end="2033-01-01", frequency="y",
                                   calendar="standard", days=365 if fault == "duration" else 366),
                              "year")
    if fault == "slot":
        b["slot"]["value"] = True
    if fault == "reason":
        b["scenario"]["reason"] = None
    if fault == "repeat":
        b["header_refs"].append("year")
    with pytest.raises(ValueError, match="structure"):
        reading(doc)


def test_duplicate_nested_key_fails_before_coercion():
    raw = json.dumps(document([position()])).replace('"raw":', '"raw":"7","raw":', 1)
    with pytest.raises(ValueError, match="structure"):
        parse(Response, raw.encode())


@pytest.mark.parametrize("fault", [
    "primary", "owner", "matched", "label", "header", "unknown", "duplicate", "address",
    "range", "conflict",
])
def test_well_formed_but_broken_evidence(fault):
    p = position()
    b = p["bindings"][0]
    if fault == "primary":
        p["primary"]["value"] = "missing"
    if fault == "owner":
        b["owner_id"] = absent()
    if fault == "matched":
        p["matched"] = []
    if fault == "label":
        b["header_refs"].remove("label")
    if fault == "header":
        b["header_refs"].append("missing")
    if fault == "unknown":
        b["measure"]["numerator"]["refs"] = ["missing"]
    if fault == "duplicate":
        p["evidence"].append(p["evidence"][0])
    if fault == "address":
        p["evidence"][0]["cell"] = "XFE1"
    if fault == "range":
        p["evidence"][0]["range"] = "D1:D9"
    if fault == "conflict":
        p["evidence"].append({**p["evidence"][0], "id": "copy"})
        b["role"] = {**absent("conflict"), "refs": ["source", "copy"]}
    doc = document([p])
    parse(Response, json.dumps(doc).encode())
    with pytest.raises(ValueError):
        reading(doc)


def test_address_and_unique_physical_id():
    p = position()
    p["cell"] = p["evidence"][0]["cell"] = "XFD1048576"
    assert reading(document([p])).positions[0].cell == "XFD1048576"
    for points in ([position(1), position()], [position(), {**position(1), "cell": "D9"}]):
        with pytest.raises(ValueError, match="unordered"):
            reading(document(points))


async def test_alternative_only_is_not_primary_even_with_same_number():
    p = position()
    alternative = deepcopy(p["bindings"][0])
    alternative["binding_id"] = "other"
    p["bindings"][0]["row_key"]["value"] = "unrelated"
    p["bindings"].append(alternative)
    direct = PositionQuery(position_id="id-0")

    async def handle(request):
        by_id = "position_id" in request.url.params
        p["matched"] = ["bind_0", "other"] if by_id else ["other"]
        return httpx.Response(200, headers=PIN, json=document([p], direct if by_id else QUERY))

    async with opened(handle) as reader:
        row = await reader.read(QUERY)
        with pytest.raises(ValueError, match="primary"):
            row.reference("id-0")
        single = await reader.read(direct)
        assert row.reference("id-0", physical=True) == single.reference("id-0", physical=True)
        assert single.reference("id-0").binding_id == "bind_0"


def test_only_physical_reference_without_a_binding():
    p = position()
    p.update(primary=absent(), bindings=[], matched=[])
    page = reading(document([p], PositionQuery(position_id="id-0")))
    ref = page.reference("id-0", physical=True)
    assert page.resolve(ref).source.raw == "8.50"
    with pytest.raises(ValueError, match="primary"):
        page.reference("id-0")
    with pytest.raises(ValueError, match="numeric"):
        page.base(ref, UNITS)


@pytest.mark.parametrize("fault", ["value", "cell", "id", "version"])
async def test_facts_must_be_stable_beyond_membership(fault):
    doc = document([position()])

    async def handle(request):
        return httpx.Response(200, headers=PIN, json=doc)

    async with opened(handle) as reader:
        await reader.read(QUERY)
        if fault == "value":
            doc["positions"][0] = position(raw="8.500")
        if fault == "cell":
            doc["positions"][0]["evidence"][3]["cell"] = "A1"
        if fault == "id":
            doc = document([{**position(), "position_id": "new"}])
        if fault == "version":
            doc["publication"]["producer_version"] = "new"
        with pytest.raises(PublicationUnavailable):
            await reader.read(QUERY)


def test_verified_blank_and_gap_in_axis_are_different():
    p = position()
    p["source"].update(origin="none", type="blank", cache="empty", raw=None)
    p["bindings"][0]["measure"]["base"] = absent("not_applicable")
    full = reading(document([p]))
    full.check_slots(frozenset({("axis", 0)}))
    empty = reading(document([]))
    with pytest.raises(ValueError, match="slot"):
        empty.check_slots(frozenset({("axis", 0)}))
    doc = document([])
    doc["coverage"]["state"] = "partial"
    with pytest.raises(ValueError, match="structure"):
        reading(doc)
    doc["coverage"]["exclusions"] = ["hidden sheet"]
    assert reading(doc).coverage.state == "partial"
    assert empty.coverage.state == "complete"


@pytest.mark.parametrize(("raw", "multiplier", "base"), [
    ("-0", "1", "0"), ("1.7e-3", "1000", "1.7"), ("9" * 128, "1", "9" * 128),
    ("7e1000", "1", "7e1000"), ("7e-1000", "1", "7e-1000"),
    ("-9007199254740993.01", "1000", "-9007199254740993010"),
])
def test_exact_raw_base_and_independent_display(raw, multiplier, base):
    p = position(raw=raw)
    measure = p["bindings"][0]["measure"]
    measure["storage_multiplier"]["value"] = multiplier
    measure["base"]["value"] = base
    measure["display_divisor"]["value"] = "0"
    page = reading(document([p]))
    ref = page.reference("id-0")
    assert page.resolve(ref).source.raw == raw
    assert page.base(ref, UNITS) == Decimal(base)
    with pytest.raises(ValueError, match="divisor"):
        page.display_divisor(ref)


@pytest.mark.parametrize("raw", ["9" * 129, "7e1001", "7e-1001", "NaN", "inf", "01", ".12"])
def test_decimal_profile_applies_even_when_values_match(raw):
    with pytest.raises(ValueError, match="structure"):
        reading(document([position(raw=raw)]))


@pytest.mark.parametrize("fault", [
    "unknown", "family", "case", "code", "price", "zero", "base", "missing", "text", "conflict",
    "source", "unsupported_formula", "denominator",
])
def test_bad_measure_does_not_taint_neighbor_or_create_default_units(fault):
    p = position()
    measure = p["bindings"][0]["measure"]
    unit = measure["numerator"]["value"]
    if fault == "unknown":
        measure["storage_multiplier"] = absent()
    if fault == "family":
        unit["family"] = "physical"
    if fault == "case":
        unit["code"] = "usd"
    if fault == "code":
        unit["code"] = "XYZ"
    if fault == "price":
        measure["kind"]["value"] = "price"
    if fault == "zero":
        measure["storage_multiplier"]["value"] = measure["base"]["value"] = "0"
    if fault == "base":
        measure["base"]["value"] = "8500"
    if fault == "missing":
        p["source"].update(origin="formula", formula="=B2", cache="missing",
                           type="unknown", raw=None, reason="uncached")
    if fault == "text":
        p["source"].update(type="text", raw="00850")
    if fault == "conflict":
        measure["storage_multiplier"] = {**absent("conflict"), "refs": ["unit", "label"]}
    if fault == "source":
        p["evidence"][0]["cell"] = "D10"
    if fault == "unsupported_formula":
        p["source"].update(origin="formula", formula="=E2+E3")
    if fault == "denominator":
        measure["denominator"]["refs"] = []
    page = reading(document([p, position(1, "EUR")]))
    with pytest.raises(ValueError):
        page.base(page.reference("id-0"), UNITS)
    good = page.reference("id-1")
    assert page.base(good, UNITS) == Decimal("8.50")
    with pytest.raises(ValueError, match="dictionary"):
        page.base(good, {"other": UNITS["test-v2"]})


@pytest.mark.parametrize(("kind", "family", "code", "valid"), [
    ("fx", "currency", "EUR", True), ("fx", "currency", "USD", False),
    ("fx", "currency", "XYZ", False), ("price", "physical", "kg", True),
    ("price", "physical", "USD", False), ("price", "currency", "EUR", False),
])
def test_denominator_family_code_and_role(kind, family, code, valid):
    p = position()
    measure = p["bindings"][0]["measure"]
    measure["kind"]["value"] = kind
    measure["denominator"] = confirmed(dict(family=family, code=code), "unit")
    page = reading(document([p]))
    ref = page.reference("id-0")
    if valid:
        assert page.base(ref, UNITS) == Decimal("8.50")
    else:
        with pytest.raises(ValueError):
            page.base(ref, UNITS)


@pytest.mark.parametrize("key", ["row_key", "period_id"])
def test_uncertain_alternative_can_only_support_a_partial_answer(key):
    p = position()
    alternative = deepcopy(p["bindings"][0])
    alternative.update(binding_id="alternative")
    alternative[key] = absent()
    p["bindings"].append(alternative)
    doc = document([p])
    with pytest.raises(ValueError, match="uncertain binding"):
        reading(doc)
    doc["coverage"].update(state="partial", exclusions=["unresolved alternative"])
    page = reading(doc)
    assert page.base(page.reference("id-0"), UNITS) == Decimal("8.50")
    assert page.positions[0].matched == ("bind_0",)
    if key == "period_id":
        alternative["row_key"]["value"] = "Оплата за вычетом НДС"
    else:
        alternative["period_id"]["value"] = "2038"
    assert reading(document([p])).coverage.state == "complete"


@pytest.mark.parametrize("header", [1, 2])
@pytest.mark.parametrize("text", ["", "  \t\u00a0", None])
def test_blank_signature_does_not_confirm_a_header(header, text):
    p = position()
    p["evidence"][header]["text"] = text
    with pytest.raises(ValueError, match="header"):
        reading(document([p]))


@pytest.mark.parametrize("with_primary", [False, True])
@pytest.mark.parametrize("text", [None, "  ", "?", ""])
@pytest.mark.parametrize(("field", "header"), [("row_key", "label"), ("period_id", "year")])
def test_unknown_alternative_never_erases_a_physical_cell_or_an_independent_primary(
    with_primary, text, field, header,
):
    p = position()
    item = next(e for e in p["evidence"] if e["id"] == header)
    p["evidence"].append({**item, "id": "uncertain", "cell": "A4", "text": text})
    alternative = deepcopy(p["bindings"][0])
    alternative["binding_id"] = "secondary"
    alternative["header_refs"] = [
        "uncertain" if key == header else key for key in alternative["header_refs"]
    ]
    for key in (field, "owner_id", "series_id"):
        alternative[key] = {**absent(), "refs": ["uncertain"]}
    if not with_primary:
        p.update(primary=absent(), bindings=[], matched=[])
    p["bindings"].append(alternative)
    p["matched"].append("secondary")
    page = reading(document([p], PositionQuery(position_id="id-0")))
    cell = page.resolve(page.reference("id-0", physical=True))
    assert cell.source.raw == "8.50"
    assert cell.bindings[-1].owner_id.state == "unknown"
    assert cell.evidence[-1].text == text
    if with_primary:
        assert page.base(page.reference("id-0"), UNITS) == Decimal("8.50")
    else:
        with pytest.raises(ValueError, match="primary"):
            page.reference("id-0")


@pytest.mark.parametrize("field", ["kind", "numerator", "denominator", "storage_multiplier"])
@pytest.mark.parametrize("refs", [["year"], ["format"], ["unit", "label"]])
def test_period_label_or_format_is_not_unit_evidence(field, refs):
    p = position()
    p["bindings"][0]["measure"][field]["refs"] = refs
    page = reading(document([p, position(1, "EUR")]))
    ref = page.reference("id-0")
    assert page.resolve(ref).source.raw == "8.50"
    with pytest.raises(ValueError, match="measure evidence"):
        page.base(ref, UNITS)
    assert page.base(page.reference("id-1"), UNITS) == Decimal("8.50")


@pytest.mark.parametrize("text", [None, " ", "долл. США"])
def test_rule_alone_does_not_establish_the_unit(text):
    p = position()
    tag = p["evidence"][3]
    tag.update(text=text, kind="rule" if text is None else "unit")
    page = reading(document([p]))
    if text and text.strip():
        assert page.base(page.reference("id-0"), UNITS) == Decimal("8.50")
    else:
        with pytest.raises(ValueError, match="evidence"):
            page.base(page.reference("id-0"), UNITS)


@pytest.mark.parametrize(("sheet", "caption", "other"), [
    ("Аренда", "  Арендные платежи без НДС  ", "Я"), ("Ops", "  Rent net of VAT  ", "Units"),
])
@pytest.mark.parametrize(("kind", "complete", "error"), [
    ("local", None, None), ("local", False, None), ("declared", True, None),
    ("declared", False, None), ("foreign", True, "absent"), ("foreign", False, "established"),
    ("rule", True, "absent"), ("base", True, "absent"),
])
async def test_measure_evidence_is_scoped_to_the_known_sheets(
    sheet, caption, other, kind, complete, error,
):
    p = position(raw="17.25")
    p["sheet"] = sheet
    for item in p["evidence"]:
        item["sheet"] = sheet
    p["evidence"][1]["text"] = caption
    unit = p["evidence"][3]
    unit.update(sheet=other if kind in {"declared", "foreign"} else sheet, text="USD 000")
    rule = {**unit, "id": "scale", "kind": "rule", "text": None, "rule": "local-scale-v1"}
    if kind in {"rule", "base"}:
        rule["sheet"] = other
    p["evidence"].append(rule)
    measure = p["bindings"][0]["measure"]
    measure["storage_multiplier"] = confirmed("1000", "unit" if kind == "base" else "scale")
    measure["base"] = confirmed("17250", "source", "unit", "scale")
    order = (sheet, other) if kind == "declared" else (sheet,)
    route = ROUTE.model_copy(update={"sheet_order": order, "sheets_complete": complete})
    direct = PositionQuery(position_id=p["position_id"])

    async def handle(request):
        query = direct if "position_id" in request.url.params else QUERY
        return httpx.Response(200, headers=PIN, json=document([p], query))

    async with opened(handle, route=route) as reader:
        for query in (QUERY, direct):
            page = await reader.read(query)
            ref = page.reference("id-0")
            assert page.resolve(ref).source.raw == "17.25"
            assert page.resolve(ref).evidence[1].text == caption
            if error:
                with pytest.raises(ValueError, match=error):
                    page.base(ref, UNITS)
            else:
                assert page.base(ref, UNITS) == Decimal("17250")


@pytest.mark.parametrize("case", [
    "unknown", "label", "year", "neighbour", "sheet", "empty", "outside", "local", "covered",
])
def test_unproved_format_never_changes_the_independent_base(case):
    p = position()
    measure = p["bindings"][0]["measure"]
    divisor = confirmed("1000", "format")
    tag = p["evidence"][4]
    tag["text"] = "#,##0,"
    if case == "unknown":
        divisor = absent()
    elif case in {"label", "year"}:
        divisor["refs"] = [case]
    elif case == "neighbour":
        tag["cell"] = "E9"
    elif case == "sheet":
        tag["sheet"] = "Other"
    elif case == "empty":
        tag["text"] = "   "
    elif case in {"outside", "covered"}:
        tag.update(cell="C8", range="C8:E9" if case == "covered" else "C8:E8")
    measure["display_divisor"] = divisor
    page = reading(document([p]))
    ref = page.reference("id-0")
    assert page.base(ref, UNITS) == Decimal("8.50")
    if case in {"local", "covered"}:
        assert page.display_divisor(ref) == 1000
    else:
        with pytest.raises(ValueError, match="divisor"):
            page.display_divisor(ref)


@pytest.mark.parametrize("raw", ["1e-500", "-9e-1000", "5.321e1000"])
def test_base_product_is_independent_of_callers_exponent_bounds(raw):
    with localcontext() as outer:
        outer.prec, outer.Emin, outer.Emax = 2, -128, 128
        p = position(raw=raw)
        page = reading(document([p]))
        assert page.base(page.reference("id-0"), UNITS) == Decimal(raw)
        p["bindings"][0]["measure"]["base"]["value"] = "0"
        bad = reading(document([p]))
        with pytest.raises(ValueError, match="incorrect base"):
            bad.base(bad.reference("id-0"), UNITS)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("sheet", "other", "raw", "label"), [
    ("Расчёты", "Справочник", "46.20", "Выплаты контрагентам без НДС"),
    ("Costs", "M", "37.50", "Payments excluding VAT"),
])
@pytest.mark.parametrize(("case", "error"), [
    ("declared", None), ("local", None), ("missing_text", None),
    ("owner", "absent"), ("partial", "not established"), ("primary", "absent"),
    ("series", "absent"), ("mixed", "absent"), ("source", "contradicts"),
    ("lexeme", "contradicts"), ("second_source", "contradicts"),
])
async def test_fact_identity_requires_scoped_binding_and_consistent_literal(
    reverse, sheet, other, raw, label, case, error,
):
    p, neighbor = position(raw=raw), position(1, "EUR")
    for point in (p, neighbor):
        point["sheet"] = sheet
        for e in point["evidence"]:
            e["sheet"] = sheet
    source, caption = p["evidence"][:2]
    caption["text"] = label
    binding = p["bindings"][0]
    measure = binding["measure"]
    measure["storage_multiplier"]["value"] = "100"
    measure["base"]["value"] = str(Decimal(raw) * 100)
    p["evidence"][3]["text"] = "100 USD"
    if case in {"owner", "partial", "primary", "series", "mixed", "declared"}:
        p["evidence"].append({**caption, "id": "group", "sheet": other, "kind": "context"})
        target = {"primary": p["primary"], "series": binding["series_id"]}.get(
            case, binding["owner_id"]
        )
        target["refs"] = ["label", "group"] if case == "mixed" else ["group"]
    if case == "missing_text":
        source["text"] = None
    if case == "source":
        source["text"] = "12.34"
    if case == "lexeme":
        source["text"] = raw.rstrip("0")
    if case == "second_source":
        p["evidence"].append({**source, "id": "extra", "text": "12.34"})
        measure["base"]["refs"].append("extra")
    order = (sheet, other) if case == "declared" else (sheet,)
    route = ROUTE.model_copy(update={"sheet_order": order, "sheets_complete": case != "partial"})
    direct = PositionQuery(position_id=p["position_id"])

    async def handle(request):
        doc = document([p], direct) if "position_id" in request.url.params else document(
            [p, neighbor]
        )
        return httpx.Response(200, headers=PIN, json=doc)

    async with opened(handle, route=route) as reader:
        for query in ((direct, QUERY) if reverse else (QUERY, direct)):
            page = await reader.read(query)
            physical = page.reference("id-0", physical=True)
            assert page.resolve(physical).source.raw == raw
            if query == QUERY:
                assert page.base(page.reference("id-1"), UNITS) == Decimal("8.50")
            if error is None:
                assert page.base(page.reference("id-0"), UNITS) == Decimal(raw) * 100
            else:
                with pytest.raises(ValueError, match=error):
                    page.reference("id-0")
                supplied = physical.model_copy(update={"binding_id": binding["binding_id"]})
                with pytest.raises(ValueError, match=error):
                    page.base(supplied, UNITS)
