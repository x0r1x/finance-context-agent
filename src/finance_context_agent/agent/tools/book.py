"""Read an immutable catalogue. Only confirmed positions can supply scenario evidence."""

from __future__ import annotations

import re

from pydantic import Field, model_validator

from finance_context_agent.agent.domain import Evidence, Fact, Name, Publication, Record
from finance_context_agent.agent.memory.scenario import Version


class _Header(Record):
    row_key: Name
    sheet: Name
    label: str
    path: tuple[Name, ...] = ()
    gaps: tuple[Name, ...] = ()


class Row(_Header):
    """Periods include blanks and unknown measures. Only usable points belong in facts."""

    facts: tuple[Fact, ...] = ()
    periods: tuple[Name, ...] = Field(
        default_factory=lambda data: tuple(f.source.period for f in data["facts"])
    )

    @model_validator(mode="after")
    def check_positions(self) -> Row:
        if re.fullmatch(r"r\d+", self.row_key):
            raise ValueError("temporary row reference")
        remaining = set(self.periods)
        if len(remaining) != len(self.periods):
            raise ValueError("ambiguous period")
        for fact in self.facts:
            pos = fact.source
            if (pos.sheet, pos.row_key) != (self.sheet, self.row_key) or (
                pos.period not in remaining
            ):
                raise ValueError("ambiguous or misplaced fact")
            remaining.remove(pos.period)
        return self


class MissingPoint(Record):
    """A located exclusion, not a fact and never a calculation input."""

    row_key: Name
    sheet: Name
    cell: Name
    period: Name | None
    reason: Name


class Book(Record):
    publication: Publication | None
    rows: tuple[Row, ...]
    gaps: tuple[Name, ...] = ()
    missing: tuple[MissingPoint, ...] = Field(default=(), exclude_if=lambda x: not x)

    @model_validator(mode="after")
    def check_catalogue(self) -> Book:
        if self.publication is None and (not self.gaps or any(row.facts for row in self.rows)):
            raise ValueError("unbound catalogue requires gaps and cannot contain facts")
        if len({row.row_key for row in self.rows}) != len(self.rows):
            raise ValueError("ambiguous row key")
        return self


class Overview(Record):
    publication: Publication | None
    sheets: tuple[str, ...]
    periods: tuple[str, ...]
    row_count: int
    gaps: tuple[str, ...]


class Hit(_Header):
    periods: tuple[str, ...]


class Matches(Record):
    publication: Publication | None
    rows: tuple[Hit, ...]
    total: int
    next_offset: int | None
    gaps: tuple[str, ...]


class Reading(Record):
    evidence: tuple[Evidence, ...] = ()
    gaps: tuple[str, ...]


def book_overview(book: Book) -> Overview:
    return Overview(
        publication=book.publication, row_count=len(book.rows), gaps=book.gaps,
        sheets=tuple(dict.fromkeys(r.sheet for r in book.rows)),
        periods=tuple(dict.fromkeys(p for r in book.rows for p in r.periods)),
    )


def search_terms(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))


def find_rows(
    book: Book, query: str | None, *, sheet: str | None = None, limit: int = 20, offset: int = 0,
) -> Matches:
    """Lexical candidates only. The total covers this filter on the available index."""
    terms = search_terms(query) if query is not None else []
    if (query is not None and not terms) or limit < 1 or offset < 0:
        raise ValueError("invalid search or page")
    scope = [r for r in book.rows if sheet is None or r.sheet == sheet]
    gaps = book.gaps
    if sheet is not None and not scope:
        gaps += ("unknown sheet",)
    matches = scope
    if terms:
        matches = []
        for row in scope:
            words = search_terms(" ".join((row.label, *row.path, row.sheet)))
            if all(any(word.startswith(term) for word in words) for term in terms):
                matches.append(row)
    page = matches[offset:offset + limit]
    if len(page) < len(matches):
        gaps += ("partial page",)
    return Matches(
        publication=book.publication, total=len(matches), gaps=gaps,
        rows=tuple(Hit.model_validate(row, from_attributes=True) for row in page),
        next_offset=offset + limit if offset + limit < len(matches) else None,
    )


def read_rows(
    book: Book, version: Version, row_keys: tuple[str, ...], periods: tuple[str, ...] | None = None,
) -> Reading:
    """Read exact IDs in request order. None selects every period, including hidden ones."""
    if book.publication is None:
        return Reading(gaps=book.gaps)
    if book.publication != version.publication:
        return Reading(gaps=book.gaps + ("publication mismatch",))
    for ids in (row_keys, periods):
        if ids is not None and (isinstance(ids, str) or len(set(ids)) != len(ids)):
            raise ValueError("invalid or duplicate selection")
    rows = {row.row_key: row for row in book.rows}
    points = {(f.source.row_key, f.source.period): f for f in version.facts}
    if len(points) != len(version.facts):
        return Reading(gaps=book.gaps + ("ambiguous scenario",))

    gaps = list(book.gaps)
    evidence = []
    for key in row_keys:
        row = rows.get(key)
        if row is None:
            gaps.append(f"unknown row {key}")
            continue
        gaps.extend(row.gaps)
        if not row.periods:
            gaps.append(f"no periods for {key}")
        sources = dict.fromkeys(row.periods)
        sources.update((f.source.period, f.source) for f in row.facts)
        for period in row.periods if periods is None else periods:
            point = points.get((key, period))
            if period not in sources:
                gaps.append(f"unknown period {key}/{period}")
            elif point is None or point.source != sources[period]:
                gaps.append(f"unconfirmed point {key}/{period}")
            else:
                evidence.append(Evidence(version=version.number, fact=point))
    return Reading(evidence=tuple(evidence), gaps=tuple(gaps))


def rank_rows(
    book: Book, version: Version, row_keys: tuple[str, ...], period: str, *,
    descending: bool = True, limit: int = 10,
) -> Reading:
    """Rank an explicit set by signed values in one period. Ties retain request order."""
    if limit < 1:
        raise ValueError("invalid limit")
    result = read_rows(book, version, row_keys, (period,))
    if len(result.evidence) != len(row_keys):
        return Reading(gaps=result.gaps)
    measures = {
        (pos.unit, pos.scale, pos.axis, pos.basis)
        for pos in (item.fact.source for item in result.evidence)
    }
    if len(measures) > 1:
        return Reading(gaps=result.gaps + ("incompatible measures or periods",))
    ranked = sorted(result.evidence, key=lambda item: item.fact.value, reverse=descending)
    return Reading(evidence=tuple(ranked[:limit]), gaps=result.gaps)
