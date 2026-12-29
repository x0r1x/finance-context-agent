"""Shape, relational integrity, coverage and numeric eligibility are distinct checks."""

import json
from copy import deepcopy
from decimal import Decimal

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
        assignment=Assignment(route=ROUTE, publication_id="edition-one", revision=1),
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
