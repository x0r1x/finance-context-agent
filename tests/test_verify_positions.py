from copy import deepcopy
from decimal import Decimal, localcontext

import pytest

from finance_context_agent.agent.verify.positions import (
    Dimension,
    Release,
    Snapshot,
    verify_position,
)

RELEASE = Release(
    key=("publisher", "workspace", "book", "a" * 64, "publication-a"),
    source_sha256="b" * 64, producer_version="sample/2",
)
EUR = ("currency", "EUR")
USD = ("currency", "USD")
MONEY = Dimension(kind="money", numerator=EUR)
DICTIONARIES = {
    "sample/1": frozenset({USD}),
    "sample/2": frozenset({
        EUR, USD, ("physical", "kg"), ("physical", "t"), ("count", "box"), ("one", "1"),
    }),
}


def tag(value, *refs, state="confirmed"):
    return {
        "state": state, "value": value, "refs": list(refs),
        "reason": None if state == "confirmed" else "source limitation",
    }


def position(col="D", raw="26", *, multiplier="1", base=None, unit=EUR, kind="money", den=None):
    sheet, cell = "Сезон", f"{col}23"

    def witness(key, category, at, text):
        return {
            "id": key, "kind": category, "sheet": sheet, "cell": at,
            "text": text, "range": None, "rule": "sample-rule",
        }

    def quantity(parts):
        return tag(dict(zip(("family", "code"), parts, strict=True)), "units")

    binding = {
        "binding_id": "expense",
        "owner_id": tag("freight", "label"), "series_id": tag("costs-" + col, "label"),
        "row_key": tag("charges", "label"), "axis_id": tag("axis-" + col, "date"),
        "slot": tag(0, "date"), "period_id": tag("2044", "date"),
        "time": tag({
            "kind": "interval", "start": "2044-01-01", "end": "2045-01-01",
            "days": 366, "calendar": "calendar", "frequency": "annual",
        }, "date"),
        "role": tag("actual", "context"), "scenario": tag("baseline", "context"),
        "perimeter": tag("group", "context"), "basis": tag("flow", "context"),
        "concept": tag("freight", "context"),
        "header_refs": ["label", "date"],
        "measure": {
            "kind": tag(kind, "units"), "numerator": quantity(unit),
            "denominator": quantity(den) if den else tag(None, "units", state="not_applicable"),
            "storage_multiplier": tag(multiplier, "units"),
            "display_divisor": tag("1", "format"),
            "base": tag(base if base is not None else raw, "value", "units"),
        },
    }
    return {
        "position_id": "item-" + col, "sheet": sheet, "cell": cell,
        "hidden": {"sheet": False, "row": False, "column": False},
        "source": {
            "origin": "literal", "type": "number", "cache": "cached",
            "raw": raw, "formula": None, "reason": None,
        },
        "evidence": [
            witness("value", "cell", cell, raw),
            witness("label", "label", "A23", "Фрахт, без НДС"),
            witness("date", "period", col + "22", "2044"),
            witness("units", "unit", col + "20", unit[1]),
            witness("format", "format", cell, "General"),
            witness("context", "context", "A19", "Group freight charges"),
        ],
        "primary": tag("expense", "label", "date"),
        "bindings": [binding], "matched": ["expense"],
    }


def capture(body, release=RELEASE, binding_id="expense"):
    return Snapshot.capture(release, body, binding_id)


def check(body, *, release=RELEASE):
    return verify_position(capture(body, release), capture(deepcopy(body), release),
                           dictionaries=DICTIONARIES)


def test_primary_must_match_but_matched_is_request_specific():
    body = position()
    other = deepcopy(body["bindings"][0])
    other.update(binding_id="alternate", row_key=tag("shipping", "label"))
    body["bindings"].insert(0, other)
    saved = capture(body)
    body["matched"] = ["alternate", "expense"]
    resolved = capture(body)
    cited = verify_position(saved, resolved, dictionaries=DICTIONARIES)
    assert cited.headers[0].text == "Фрахт, без НДС"
    assert cited.headers[1].cell == "D22"
    assert cited.unit_sources[0].cell == "D20"
    assert cited.ref.binding_id == "expense"
    body["matched"] = ["alternate"]
    with pytest.raises(ValueError, match="binding_selection"):
        verify_position(capture(body), resolved, dictionaries=DICTIONARIES)
    with pytest.raises(ValueError, match="binding_selection"):
        verify_position(capture(body, binding_id="alternate"),
                        capture(dict(body, matched=["expense", "alternate"]),
                                binding_id="alternate"), dictionaries=DICTIONARIES)


@pytest.mark.parametrize("path, replacement", [
    (("source", "raw"), "26.0"), (("source", "type"), "text"),
    (("hidden", "column"), True), (("cell",), "D25"),
    (("evidence", 3, "cell"), "G20"), (("evidence", 1, "text"), "Freight"),
    (("bindings", 0, "owner_id", "value"), "other"),
    (("bindings", 0, "period_id", "value"), "2045"),
    (("bindings", 0, "measure", "numerator", "value", "code"), "USD"),
])
def test_equal_number_or_membership_cannot_hide_changed_position(path, replacement):
    body = position()
    old = capture(body)
    obj = body
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = replacement
    with pytest.raises(ValueError, match="position_changed"):
        verify_position(old, capture(body), dictionaries=DICTIONARIES)


def test_same_id_is_scoped_and_citations_keep_exact_original_text():
    body = position("Z")
    old = capture(body)
    for release in (
        RELEASE.model_copy(update={"key": ("new", *RELEASE.key[1:])}),
        RELEASE.model_copy(update={"source_sha256": "f" * 64}),
        RELEASE.model_copy(update={"producer_version": "sample/1"}),
    ):
        with pytest.raises(ValueError, match="position_changed"):
            verify_position(old, capture(body, release), dictionaries=DICTIONARIES)
    cited = check(body)
    for patch in ({"cell": "D23"}, {"headers": cited.headers[::-1]}, {"raw": "26.0"}):
        with pytest.raises(ValueError, match="citation_mismatch"):
            verify_position(old, old, dictionaries=DICTIONARIES,
                            citation=cited.model_copy(update=patch))


@pytest.mark.parametrize("field, replacement, error", [
    ("owner_id", tag(None, state="unknown"), "unconfirmed_owner_id"),
    ("period_id", tag("2044", "label"), "header_source"),
    ("slot", tag(1, "missing"), "witness_reference"),
    ("axis_id", tag("first"), "unconfirmed_axis_id"),
])
def test_selected_binding_requires_its_own_evidence(field, replacement, error):
    body = position()
    body["bindings"][0][field] = replacement
    with pytest.raises(ValueError, match=error):
        check(body)


@pytest.mark.parametrize("raw, multiplier, base", [
    ("-9007199254740995.09", "1000", "-9007199254740995090"),
    ("2.35e-3", "1000", "2.35"), ("-0", "1", "0"),
    ("8" * 128, "1", "8" * 128), ("41E+1000", "1", "41e1000"),
    ("6E-1000", "1", "6e-1000"),
])
def test_exact_lexeme_scale_and_profile_are_independent_of_ambient_context(raw, multiplier, base):
    with localcontext() as context:
        context.prec = 2
        evidence = check(position(raw=raw, multiplier=multiplier, base=base))
    assert evidence.raw == raw
    assert evidence.base == Decimal(base)


@pytest.mark.parametrize("bad", [
    "1e-1001", "41e1001", "7" * 129, "01", "1_000", "1.", "+1", "NaN", "Infinity", "1\n",
    0, 0.4, None, False,
])
def test_invalid_numeric_raw_is_never_a_number_even_for_matching_base(bad):
    with pytest.raises(ValueError, match="decimal_profile"):
        check(position(raw=bad))


@pytest.mark.parametrize("state", ["unknown", "conflict", "not_applicable"])
def test_scale_is_never_implied_by_a_neighbour(state):
    body = position()
    binding = body["bindings"][0]
    binding["measure"]["storage_multiplier"] = tag(None, "units", "context", state=state)
    with pytest.raises(ValueError, match="unconfirmed_storage_multiplier:" + state):
        check(body)
    assert check(position("Q")).multiplier == 1


def test_zero_or_wrong_scale_and_unavailable_base():
    for multiplier, base in (("0", "0"), ("-1", "-26"), ("1000", "26000000")):
        with pytest.raises(ValueError, match="storage_multiplier|base_mismatch"):
            check(position(multiplier=multiplier, base=base))
    body = position(raw="1e900", multiplier="1e900")
    body["bindings"][0]["measure"]["base"] = tag(None, state="unknown")
    with pytest.raises(ValueError, match="unconfirmed_base"):
        check(body)


def test_display_divisor_does_not_change_the_base():
    body = position(raw="1456000")
    for divisor, expected in (("1000", 1000), ("0", None), ("-15", None)):
        body["bindings"][0]["measure"]["display_divisor"] = tag(divisor, "format")
        assert check(body).display_divisor == expected
        assert check(body).base == 1456000
    fraction = position(raw="0.15", kind="fraction", unit=("one", "1"))
    fraction["bindings"][0]["measure"]["display_divisor"] = tag("0.01", "format")
    assert check(fraction).base == Decimal("0.15")


def test_dictionary_is_pinned_to_producer_and_both_unit_roles():
    versions = (("next", "producer_dictionary_missing"), ("sample/1", "unit_dictionary"))
    for version, error in versions:
        with pytest.raises(ValueError, match=error):
            check(position(), release=RELEASE.model_copy(update={"producer_version": version}))
    for unit in (("currency", "eur"), ("currency", "XYZ"), ("physical", "EUR")):
        with pytest.raises(ValueError, match="unit_dictionary"):
            check(position(unit=unit))
    for kind, den in (("price", None), ("price", USD), ("fx", EUR), ("money", USD)):
        with pytest.raises(ValueError, match="unit_shape|unconfirmed_unit"):
            check(position(kind=kind, den=den))
    fx = check(position(raw="83", multiplier="0.01", base="0.83", kind="fx", den=USD))
    assert fx.base == Decimal("0.83")
    assert fx.dimension.denominator == USD


@pytest.mark.parametrize("origin, cache, kind, raw", [
    ("literal", "cached", "text", "00026"), ("literal", "cached", "date", "0"),
    ("literal", "cached", "dash", "-"), ("none", "empty", "blank", None),
    ("literal", "error", "error", "#N/A"), ("formula", "missing", "unknown", None),
    ("formula", "empty", "text", ""), ("unread", "unread", "unknown", None),
    ("formula", "cached", "number", "0"),
])
def test_only_a_supported_cached_number_can_supply_zero(origin, cache, kind, raw):
    body = position(raw="0")
    assert check(body).base == 0
    body["source"].update(origin=origin, cache=cache, type=kind, raw=raw,
                          formula="=F3" if origin == "formula" else None)
    with pytest.raises(ValueError, match="source_required"):
        check(body)
