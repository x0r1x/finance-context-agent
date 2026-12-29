"""Offline verification of two schema-checked positions-1 reads.

The caller selects the saved fact, checks access and resolves its physical ID
again in the assigned publication. Neither a row key nor a number identifies it.
"""

import json
import re
from collections.abc import Mapping
from decimal import Context, Decimal, Inexact, InvalidOperation, Overflow
from typing import Annotated, Any, Literal, Self

from pydantic import Field

from finance_context_agent.agent.domain import Name, Number, Record

type Unit = tuple[Literal["currency", "physical", "count", "one"], Name]
type Dictionaries = Mapping[str, frozenset[Unit]]
type _Object = dict[str, Any]
type _Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Release(Record):
    """Trusted publisher, session, registry book, job and publication, plus provenance."""

    key: tuple[Name, Name, Name, _Hash, Name]
    source_sha256: _Hash
    producer_version: Name


class Reference(Record):
    release: Release
    position_id: Name
    binding_id: Name


class Snapshot(Record):
    """Own a copy before any other request or mutation of the transport model."""

    ref: Reference
    matched: tuple[Name, ...]
    content: str

    @classmethod
    def capture(cls, release: Release, position: _Object, binding_id: str) -> Self:
        body = dict(position)
        matched = body.pop("matched")
        return cls(
            ref=Reference(
                release=release, position_id=body["position_id"], binding_id=binding_id,
            ),
            matched=matched,
            content=json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False),
        )


class Witness(Record):
    id: Name
    kind: Name
    sheet: Name
    cell: Name
    range: Name | None
    text: str | None
    rule: Name


class Dimension(Record):
    kind: Name
    numerator: Unit
    denominator: Unit | None = None


class Period(Record):
    kind: Literal["instant", "interval"]
    start: Name
    end: Name
    frequency: Name
    calendar: Name
    days: int = Field(ge=0, strict=True)


class Citation(Record):
    """One proven numeric source. Unknown comparison axes stay unknown."""

    ref: Reference
    sheet: Name
    cell: Name
    headers: tuple[Witness, ...]
    unit_sources: tuple[Witness, ...]
    owner_id: Name
    series_id: Name
    row_key: Name
    axis_id: Name
    slot: int = Field(ge=0, strict=True)
    period_id: Name
    time: Period | None
    role: Name | None
    scenario: Name | None
    perimeter: Name | None
    basis: Name | None
    concept: Name | None
    raw: str
    multiplier: Number
    base: Number
    display_divisor: Number | None
    dimension: Dimension


def decimal_value(text: str) -> Decimal:
    """The wire profile bounds the written exponent, not Decimal.adjusted()."""
    if not isinstance(text, str) or len(text) > 128:
        raise ValueError("decimal_profile")
    match = re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE]([+-]?[0-9]+))?", text)
    if not match or abs(int(match[1] or 0)) > 1000:
        raise ValueError("decimal_profile")
    return Decimal(text)


def exact_context() -> Context:
    # One wire value occupies at most 128 places either side of an exponent
    # in [-1000, 1000]. Include both tails for sums and a carry. Never round.
    return Context(prec=2 * (1000 + 128) + 1, traps=[Inexact, InvalidOperation, Overflow])


def _confirmed(tag: _Object, field: str) -> Any:
    if tag["state"] != "confirmed" or tag["value"] is None or not tag["refs"]:
        raise ValueError(f"unconfirmed_{field}:{tag['state']}")
    return tag["value"]


def _unit(tag: _Object, dictionary: frozenset[Unit]) -> Unit:
    value = _confirmed(tag, "unit")
    family, code = value["family"], value["code"]
    if (
        (family, code) not in dictionary
        or family == "currency" and not re.fullmatch("[A-Z]{3}", code)
        or family == "one" and code != "1"
    ):
        raise ValueError("unit_dictionary")
    return family, code


_SIMPLE = {"money": "currency", "quantity": "physical", "count": "count", "fraction": "one"}


def _dimension(measure: _Object, dictionary: frozenset[Unit]) -> Dimension:
    kind = _confirmed(measure["kind"], "kind")
    num = _unit(measure["numerator"], dictionary)
    denominator = measure["denominator"]
    if kind in _SIMPLE:
        if (
            num[0] != _SIMPLE[kind] or denominator["state"] != "not_applicable"
            or denominator["value"] is not None or not denominator["refs"]
            or not denominator["reason"]
        ):
            raise ValueError("unit_shape")
        return Dimension(kind=kind, numerator=num)
    den = _unit(denominator, dictionary)
    if not (
        kind == "price" and num[0] == "currency" and den[0] in {"physical", "count"}
        or kind == "fx" and num[0] == den[0] == "currency" and num != den
        or kind == "ratio"
    ):
        raise ValueError("unit_shape")
    return Dimension(kind=kind, numerator=num, denominator=den)


def _display(tag: _Object) -> Decimal | None:
    # An unusable display format is independent of a proven base value.
    if tag["state"] != "confirmed":
        return None
    try:
        value = decimal_value(_confirmed(tag, "display_divisor"))
    except ValueError:
        return None
    return value if value > 0 else None


def _binding(saved: Snapshot, resolved: Snapshot, position: _Object) -> _Object:
    wanted = saved.ref.binding_id
    bindings = {item["binding_id"]: item for item in position["bindings"]}
    if (
        position["position_id"] != saved.ref.position_id
        or len(bindings) != len(position["bindings"])
        or _confirmed(position["primary"], "primary") != wanted
        or wanted not in saved.matched
        or len(saved.matched) != len(set(saved.matched))
        or not set(saved.matched) <= bindings.keys()
        or set(resolved.matched) != bindings.keys()
        or len(resolved.matched) != len(bindings)
    ):
        raise ValueError("binding_selection")
    return bindings[wanted]


def _sources(
    position: _Object, binding: _Object,
) -> tuple[tuple[Witness, ...], tuple[Witness, ...]]:
    witnesses = tuple(Witness.model_validate(w) for w in position["evidence"])
    by_id = {w.id: w for w in witnesses}
    measure = binding["measure"]
    tags = [position["primary"], *measure.values()]
    tags.extend(v for k, v in binding.items() if k not in {"binding_id", "header_refs", "measure"})
    if len(by_id) != len(witnesses) or any(not set(t["refs"]) <= by_id.keys() for t in tags):
        raise ValueError("witness_reference")
    headers = tuple(by_id[key] for key in binding["header_refs"])
    for field, kind in (("row_key", "label"), ("period_id", "period")):
        if not any(w.kind == kind and w.id in binding[field]["refs"] and w.text for w in headers):
            raise ValueError("header_source")
    if not any(
        w.kind == "cell" and w.sheet == position["sheet"] and w.cell == position["cell"]
        and w.id in measure["base"]["refs"] and w.text in (None, position["source"]["raw"])
        for w in witnesses
    ):
        raise ValueError("value_source")
    unit_ids = set()
    for field in ("kind", "numerator", "denominator", "storage_multiplier"):
        refs = measure[field]["refs"]
        if not any(by_id[key].kind in {"unit", "rule"} for key in refs):
            raise ValueError("unit_source")
        unit_ids.update(refs)
    return headers, tuple(w for w in witnesses if w.id in unit_ids)


def _derive(saved: Snapshot, resolved: Snapshot, dictionaries: Dictionaries) -> Citation:
    if saved.ref != resolved.ref or saved.content != resolved.content:
        raise ValueError("position_changed")
    position = json.loads(saved.content)
    binding = _binding(saved, resolved, position)
    source = position["source"]
    if source["type"] != "number" or source["cache"] != "cached":
        raise ValueError("numeric_source_required")
    # This verifier has no trace proof for formula-derived measures yet.
    if source["origin"] != "literal" or source["formula"] is not None:
        raise ValueError("literal_source_required")
    raw = decimal_value(source["raw"])
    dictionary = dictionaries.get(saved.ref.release.producer_version)
    if dictionary is None:
        raise ValueError("producer_dictionary_missing")
    measure = binding["measure"]
    dimension = _dimension(measure, dictionary)
    multiplier = decimal_value(_confirmed(measure["storage_multiplier"], "storage_multiplier"))
    if multiplier <= 0:
        raise ValueError("storage_multiplier")
    base = decimal_value(_confirmed(measure["base"], "base"))
    if exact_context().multiply(raw, multiplier) != base:
        raise ValueError("base_mismatch")
    headers, unit_sources = _sources(position, binding)
    required = ("owner_id", "series_id", "row_key", "axis_id", "slot", "period_id")
    context = ("time", "role", "scenario", "perimeter", "basis", "concept")
    return Citation(
        ref=saved.ref, sheet=position["sheet"], cell=position["cell"],
        headers=headers, unit_sources=unit_sources, raw=source["raw"],
        multiplier=multiplier, base=base, dimension=dimension,
        display_divisor=_display(measure["display_divisor"]),
        **{key: _confirmed(binding[key], key) for key in required},
        **{
            k: _confirmed(binding[k], k) if binding[k]["state"] == "confirmed" else None
            for k in context
        },
    )


def verify_position(
    saved: Snapshot, resolved: Snapshot, *, dictionaries: Dictionaries,
    citation: Citation | None = None,
) -> Citation:
    """Rebuild from the saved selection and independent direct-ID read, excluding matched."""
    try:
        actual = _derive(saved, resolved, dictionaries)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed_position") from exc
    if citation is not None and actual != citation:
        raise ValueError("citation_mismatch")
    return actual
