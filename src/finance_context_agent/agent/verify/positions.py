"""Offline verification of two schema-checked positions-1 reads.

The caller selects the saved fact, checks access and resolves its physical ID
again in the assigned publication. Neither a row key nor a number identifies it.
"""

import json
import re
from collections.abc import Mapping
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, Inexact, InvalidOperation, Overflow
from typing import Annotated, Any, Literal, Self

from pydantic import Field, StrictBool

from finance_context_agent.agent.domain import Name, Number, Record
from finance_context_agent.agent.tools.range import _coordinates

type Unit = tuple[Literal["currency", "physical", "count", "one"], Name]
type Dictionaries = Mapping[str, frozenset[Unit]]
type _Object = dict[str, Any]
type _Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

_MAX_LEXEME = 128
_MAX_EXPONENT = 1000


class Release(Record):
    """Trusted publisher, session, registry book, job and publication, plus provenance."""

    key: tuple[Name, Name, Name, _Hash, Name]
    source_sha256: _Hash
    producer_version: Name
    sheet_order: tuple[Name, ...] = ()
    # A nonempty order defaults to the whole workbook. Mark a partial list
    # explicitly. Without a list, only the observed sheet is established.
    sheets_complete: StrictBool | None = None

    def require_sheet(self, sheet: str, *, observed: str) -> None:
        if sheet in self.sheet_order:
            return
        complete = bool(self.sheet_order) if self.sheets_complete is None else self.sheets_complete
        if complete:
            raise ValueError("sheet_contradiction")
        if sheet != observed:
            raise ValueError("sheet_unconfirmed")


class Reference(Record):
    release: Release
    position_id: Name
    binding_id: Name | None  # None can authorize a physical quote only.


class Snapshot(Record):
    """Own a copy before any other request or mutation of the transport model."""

    ref: Reference
    matched: tuple[Name, ...]
    content: str

    @classmethod
    def capture(cls, release: Release, position: _Object, binding_id: str | None) -> Self:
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

    def covers(self, cell: str) -> bool:
        """A merged-cell witness names its top-left anchor."""
        top, left = _coordinates(self.cell)
        if self.range is None:
            return self.cell == cell
        anchor, colon, end = self.range.partition(":")
        if not colon or anchor != self.cell:
            return False
        bottom, right = _coordinates(end)
        row, col = _coordinates(cell)
        return top <= row <= bottom and left <= col <= right


class RawCitation(Record):
    """A cached literal at a physical address, without any financial interpretation."""

    release: Release
    position_id: Name
    sheet: Name
    cell: Name
    raw: str
    scope: Literal["raw_only"] = "raw_only"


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
    display_sources: tuple[Witness, ...] = ()
    dimension: Dimension


def decimal_value(text: str) -> Decimal:
    """The wire profile bounds the written exponent, not Decimal.adjusted()."""
    if not isinstance(text, str) or len(text) > _MAX_LEXEME:
        raise ValueError("decimal_profile")
    match = re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE]([+-]?[0-9]+))?", text)
    if not match or abs(int(match[1] or 0)) > _MAX_EXPONENT:
        raise ValueError("decimal_profile")
    return Decimal(text)


def exact_context(terms: int = 2) -> Context:
    # Each wire operand spans at most +/- (1000 + 128) places. A raw edit
    # times its multiplier can reach twice that on *either* side of zero.
    # Reserve carry digits for every term of a sum of such products.
    precision = 4 * (_MAX_EXPONENT + _MAX_LEXEME) + len(str(terms))
    return Context(
        prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[Inexact, InvalidOperation, Overflow],
    )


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


def _display(
    tag: _Object, evidence: dict[str, Witness], point: RawCitation,
) -> tuple[Decimal | None, tuple[Witness, ...]]:
    # Format evidence is cell-specific. A valid unit header can be remote,
    # but even a valid neighbouring format cannot authorize this divisor.
    try:
        value = decimal_value(_confirmed(tag, "display_divisor"))
        refs = tuple(evidence[key] for key in tag["refs"])
        if value > 0 and all(
            w.kind == "format" and w.sheet == point.sheet and w.covers(point.cell)
            and (w.text is None or w.text.strip())
            for w in refs
        ):
            return value, refs
    except ValueError:
        pass
    return None, ()


def _literal(saved: Snapshot, resolved: Snapshot) -> tuple[RawCitation, _Object]:
    if saved.ref != resolved.ref or saved.content != resolved.content:
        raise ValueError("position_changed")
    position = json.loads(saved.content)
    source = position["source"]
    if position["position_id"] != saved.ref.position_id:
        raise ValueError("position_changed")
    if source["type"] != "number" or source["cache"] != "cached":
        raise ValueError("numeric_source_required")
    # This verifier has no trace proof for formula-derived measures yet.
    if source["origin"] != "literal" or source["formula"] is not None:
        raise ValueError("literal_source_required")
    decimal_value(source["raw"])
    point = RawCitation(
        release=saved.ref.release, position_id=saved.ref.position_id,
        sheet=position["sheet"], cell=position["cell"], raw=source["raw"],
    )
    point.release.require_sheet(point.sheet, observed=point.sheet)
    _coordinates(point.cell)
    return point, position


def verify_raw(saved: Snapshot, resolved: Snapshot) -> RawCitation:
    """Recheck the physical literal only. Never imply a unit, scale, label or period."""
    try:
        point, _ = _literal(saved, resolved)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed_position") from exc
    return point


def _binding(saved: Snapshot, position: _Object) -> _Object:
    wanted = saved.ref.binding_id
    bindings = {item["binding_id"]: item for item in position["bindings"]}
    if (
        wanted is None or len(bindings) != len(position["bindings"])
        or _confirmed(position["primary"], "primary") != wanted
        or wanted not in saved.matched
        or len(saved.matched) != len(set(saved.matched))
        or not set(saved.matched) <= bindings.keys()
    ):
        raise ValueError("binding_selection")
    return bindings[wanted]


def _sources(
    point: RawCitation, position: _Object, binding: _Object, evidence: dict[str, Witness],
) -> tuple[tuple[Witness, ...], tuple[Witness, ...]]:
    measure = binding["measure"]
    attributes = [
        v for k, v in binding.items() if k not in {"binding_id", "header_refs", "measure"}
    ]
    tags = [position["primary"], *attributes, *measure.values()]
    if any(not set(t["refs"]) <= evidence.keys() for t in tags):
        raise ValueError("witness_reference")

    def supported(key: str) -> Witness:
        witness = evidence[key]
        point.release.require_sheet(witness.sheet, observed=point.sheet)
        # The merged range describes the witness itself, not the extent of
        # the unit rule. The producer can explicitly cite a different sheet.
        if not witness.covers(witness.cell):
            raise ValueError("witness_anchor")
        return witness

    headers = tuple(supported(key) for key in binding["header_refs"])
    if any(w.kind in {"label", "period"} and not (w.text and w.text.strip()) for w in headers):
        raise ValueError("header_source")
    for field, kind in (("row_key", "label"), ("period_id", "period")):
        if not any(w.kind == kind and w.id in binding[field]["refs"] for w in headers):
            raise ValueError("header_source")
    for tag in (position["primary"], *attributes):
        if tag["state"] == "confirmed":
            for key in tag["refs"]:
                supported(key)

    base_refs = [supported(key) for key in measure["base"]["refs"]]
    cells = [w for w in base_refs if w.kind == "cell"]
    if not cells or any(
        w.sheet != point.sheet or w.cell != point.cell or w.text not in (None, point.raw)
        for w in cells
    ):
        raise ValueError("value_source")

    unit_ids = set()
    for field in ("kind", "numerator", "denominator", "storage_multiplier"):
        refs = measure[field]["refs"]
        if not refs or any(supported(key).kind not in {"unit", "rule"} for key in refs):
            raise ValueError("unit_source")
        unit_ids.update(refs)
    sources = tuple(w for key, w in evidence.items() if key in unit_ids)
    units = [w for w in sources if w.kind == "unit"]
    if not units or any(not w.text or not w.text.strip() for w in units):
        raise ValueError("unit_source")
    return headers, sources


def _derive(
    saved: Snapshot, point: RawCitation, position: _Object, dictionaries: Dictionaries,
) -> Citation:
    binding = _binding(saved, position)
    dictionary = dictionaries.get(point.release.producer_version)
    if dictionary is None:
        raise ValueError("producer_dictionary_missing")
    measure = binding["measure"]
    dimension = _dimension(measure, dictionary)
    multiplier = decimal_value(_confirmed(measure["storage_multiplier"], "storage_multiplier"))
    if multiplier <= 0:
        raise ValueError("storage_multiplier")
    base = decimal_value(_confirmed(measure["base"], "base"))
    evidence = {w.id: w for w in map(Witness.model_validate, position["evidence"])}
    if len(evidence) != len(position["evidence"]):
        raise ValueError("witness_reference")
    headers, unit_sources = _sources(point, position, binding, evidence)
    if exact_context().multiply(Decimal(point.raw), multiplier) != base:
        raise ValueError("base_mismatch")
    divisor, formats = _display(measure["display_divisor"], evidence, point)
    required = ("owner_id", "series_id", "row_key", "axis_id", "slot", "period_id")
    context = ("time", "role", "scenario", "perimeter", "basis", "concept")
    return Citation(
        ref=saved.ref, sheet=point.sheet, cell=point.cell,
        headers=headers, unit_sources=unit_sources, raw=point.raw,
        multiplier=multiplier, base=base, dimension=dimension,
        display_divisor=divisor, display_sources=formats,
        **{key: _confirmed(binding[key], key) for key in required},
        **{
            k: _confirmed(binding[k], k) if binding[k]["state"] == "confirmed" else None
            for k in context
        },
    )


def inspect_position(saved: Snapshot, *, dictionaries: Dictionaries) -> Citation:
    """Provisional tool input only. Does not authorize a receipt or a replay."""
    point, position = _literal(saved, saved)
    return _derive(saved, point, position, dictionaries)


def verify_position(
    saved: Snapshot, resolved: Snapshot, *, dictionaries: Dictionaries,
    citation: Citation | None = None,
) -> Citation:
    """Rebuild from the saved selection and independent direct-ID read, excluding matched."""
    try:
        point, position = _literal(saved, resolved)
        bindings = {b["binding_id"] for b in position["bindings"]}
        if set(resolved.matched) != bindings or len(resolved.matched) != len(bindings):
            raise ValueError("binding_selection")
        actual = _derive(saved, point, position, dictionaries)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed_position") from exc
    if citation is not None and actual != citation:
        raise ValueError("citation_mismatch")
    return actual
