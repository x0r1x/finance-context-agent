"""Read an immutable catalogue. Only confirmed positions can supply scenario evidence."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque

from pydantic import Field, model_validator

from finance_context_agent.agent.domain import (
    Context,
    Evidence,
    Fact,
    FactReference,
    Name,
    PositionID,
    Publication,
    Ranking,
    Record,
    fact_index,
)
from finance_context_agent.agent.memory.scenario import Version


class _Header(Record):
    row_key: Name
    sheet: Name
    label: str
    path: tuple[Name, ...] = ()
    gaps: tuple[Name, ...] = ()


class Candidate(Context):
    """A point within this catalogue, without any authority to open a publication."""

    position_id: PositionID
    binding_id: PositionID
    period: Name
    cell: Name
    unit: Name


class Row(_Header):
    """Periods include blanks and unknown measures. Only usable points belong in facts."""

    facts: tuple[Fact, ...] = ()
    periods: tuple[Name, ...] = Field(
        default_factory=lambda data: tuple(f.source.period for f in data["facts"])
    )

    @model_validator(mode="after")
    def check_positions(self) -> Row:
        bound = bool(self.facts) and all(f.source.reference for f in self.facts)
        if not bound and re.fullmatch(r"r\d+", self.row_key):
            raise ValueError("temporary row reference")
        remaining = Counter(self.periods)
        if not bound and len(remaining) != len(self.periods):
            raise ValueError("ambiguous period")
        if len({f.source.key for f in self.facts}) != len(self.facts):
            raise ValueError("duplicate point")
        for fact in self.facts:
            pos = fact.source
            if (pos.sheet, pos.row_key) != (self.sheet, self.row_key) or (
                not remaining[pos.period]
            ):
                raise ValueError("ambiguous or misplaced fact")
            remaining[pos.period] -= 1
        return self

    @property
    def positions(self) -> tuple[Candidate, ...]:
        return tuple(
            Candidate(
                position_id=ref.position_id, binding_id=ref.binding_id,
                period=f.source.period, cell=f.source.cell, unit=f.source.unit,
                **f.source.model_dump(include=set(Context.model_fields)),
            )
            for f in self.facts if (ref := f.source.reference)
        )


class Book(Record):
    publication: Publication | None
    rows: tuple[Row, ...]
    gaps: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def check_catalogue(self) -> Book:
        if self.publication is None and (not self.gaps or any(row.facts for row in self.rows)):
            raise ValueError("unbound catalogue requires gaps and cannot contain facts")
        if self.publication:
            fact_index(self.publication, (f for row in self.rows for f in row.facts))
        scoped = self.publication is not None and self.publication.key is not None
        if len({(row.sheet if scoped else "", row.row_key) for row in self.rows}) != len(self.rows):
            raise ValueError("ambiguous row key")
        return self

    def resolve_legacy(self, saved: Fact, *, publication: Publication) -> FactReference:
        """Return a new link only upon proof of a unique match in the original publication."""
        source = saved.source
        if (publication != self.publication or not publication.key or self.gaps
                or source.reference is not None):
            raise ValueError("unproven original publication or scope")
        rows = [r for r in self.rows if r.row_key == source.row_key]
        if any(r.gaps or len(r.periods) != len(r.facts) for r in rows):
            raise ValueError("incomplete row coverage")
        matches = [f for r in rows for f in r.facts if f.source.period == source.period]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous original point")
        fact = matches[0]
        ref = fact.source.reference
        # A legacy record has no role, visibility or raw_literal fields. Check
        # every saved attribute against the sole candidate in the proven scope.
        # A different spelling cannot be inferred from a normalized Decimal.
        recorded = source.model_dump(exclude_none=True)
        literal = source.raw_literal or str(saved.value)
        if (not ref or ref.publication != publication.key
                or not source.owner or not source.axis
                or recorded != fact.source.model_dump(include=set(recorded))
                or fact.source.raw_literal is not None and literal != fact.source.raw_literal
                or saved.value.as_tuple() != fact.value.as_tuple()):
            raise ValueError("original evidence changed")
        return ref


class Overview(Record):
    publication: Publication | None
    sheets: tuple[str, ...]
    periods: tuple[str, ...]
    row_count: int
    gaps: tuple[str, ...]


class Hit(_Header):
    periods: tuple[str, ...]
    positions: tuple[Candidate, ...] = ()


class Matches(Record):
    publication: Publication | None
    rows: tuple[Hit, ...]
    total: int
    next_offset: int | None
    gaps: tuple[str, ...]


class Reading(Record):
    evidence: tuple[Evidence, ...] = ()
    gaps: tuple[str, ...]
    ranking: Ranking | None = None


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


def _filtered(
    book: Book, row_keys: tuple[str, ...], periods: tuple[str, ...] | None, gaps: list[str],
) -> list[Fact]:
    rows = defaultdict(list)
    for row in book.rows:
        rows[row.row_key].append(row)
    result = []
    for key in row_keys:
        if key not in rows:
            gaps.append(f"unknown row {key}")
            continue
        known = {p for row in rows[key] for p in row.periods}
        for period in periods or ():
            if period not in known:
                gaps.append(f"unknown period {key}/{period}")
        for row in rows[key]:
            gaps.extend(row.gaps)
            if not row.periods:
                gaps.append(f"no periods for {key}")
            # The same label can occur on several axes or slots, even within one row.
            by_period = defaultdict(deque)
            for f in row.facts:
                by_period[f.source.period].append(f)
            slots = row.periods
            if periods is not None:
                counts = Counter(slots)
                slots = tuple(p for p in periods for _ in range(counts[p]))
            for period in slots:
                if by_period[period]:
                    result.append(by_period[period].popleft())
                else:
                    gaps.append(f"unconfirmed point {key}/{period}")
    return result


def read_rows(
    book: Book, version: Version, row_keys: tuple[str, ...] = (),
    periods: tuple[str, ...] | None = None, *,
    references: tuple[FactReference, ...] | None = None,
) -> Reading:
    """Filters return all hits, including hidden slots. Explicit links retain request order."""
    if book.publication is None:
        return Reading(gaps=book.gaps)
    if book.publication != version.publication:
        return Reading(gaps=book.gaps + ("publication mismatch",))
    for ids in (row_keys, periods, references):
        if ids is not None and (isinstance(ids, str) or len(set(ids)) != len(ids)):
            raise ValueError("invalid or duplicate selection")
    gaps = list(book.gaps)
    try:
        points = fact_index(version.publication, version.facts, original=False)
    except ValueError:
        return Reading(gaps=book.gaps + ("ambiguous scenario",))
    if references is None:
        selected = _filtered(book, row_keys, periods, gaps)
    else:
        if not references or book.publication.key is None:
            raise ValueError("expected bound positions")
        catalogue = {}
        for row in book.rows:
            if row_keys and row.row_key not in row_keys:
                continue
            for fact in row.facts:
                source = fact.source
                if periods is not None and source.period not in periods:
                    continue
                if source.reference in catalogue:
                    return Reading(gaps=book.gaps + ("ambiguous catalogue",))
                catalogue[source.reference] = row, fact
        selected = []
        for ref in references:
            if not isinstance(ref, FactReference) or ref not in catalogue:
                gaps.append("unknown reference for this selection")
                continue
            row, fact = catalogue[ref]
            gaps.extend(row.gaps)
            selected.append(fact)
        if (row_keys and set(row_keys) != {f.source.row_key for f in selected}
                or periods is not None and set(periods) != {f.source.period for f in selected}):
            gaps.append("requested filters not covered by references")
    evidence = []
    for candidate in selected:
        source = candidate.source
        point = points.get(source.key)
        if point is None or point.source != source:
            gaps.append(f"unconfirmed point {source.row_key}/{source.period}")
        else:
            evidence.append(Evidence(version=version.number, fact=point))
    return Reading(evidence=tuple(evidence), gaps=tuple(dict.fromkeys(gaps)))


def rank_rows(
    book: Book, version: Version, row_keys: tuple[str, ...], period: str, *,
    descending: bool = True, limit: int = 10, references: tuple[FactReference, ...] | None = None,
) -> Reading:
    """Rank an explicit set by signed values in one period. Ties retain request order."""
    if limit < 1:
        raise ValueError("invalid limit")
    result = read_rows(book, version, row_keys, (period,), references=references)
    positions = [e.fact.source for e in result.evidence]
    keys = [p.row_key for p in positions]
    if references is None:
        requested = set(row_keys)
        slots = sum(row.periods.count(period) for row in book.rows if row.row_key in requested)
        complete = slots == len(row_keys) and Counter(keys) == Counter(row_keys)
    else:
        complete = len(positions) == len(references) and set(keys) == set(row_keys)
    if not complete:
        return Reading(gaps=result.gaps or ("ambiguous candidates, supply explicit references",))
    cells = [p.reference.position_id for p in positions if p.reference]
    if len(cells) != len(set(cells)):
        return Reading(gaps=result.gaps + ("alternative bindings of the same cell",))
    measures = {pos.comparison_key for pos in positions}
    if len(measures) > 1 or None in measures:
        return Reading(gaps=result.gaps + ("incompatible measures or periods",))
    if not cells:
        ranked = sorted(result.evidence, key=lambda item: item.fact.value, reverse=descending)
        return Reading(evidence=tuple(ranked[:limit]), gaps=result.gaps)

    by_ref = {item.fact.source.reference: item for item in result.evidence}
    scope = tuple(by_ref)
    gaps = result.gaps
    if references is not None:
        requested = set(row_keys)
        slots = sum(row.periods.count(period) for row in book.rows if row.row_key in requested)
        if slots > len(scope):
            gaps += ("additional slots outside explicit selection",)
    ranking = version.rerank(Ranking(
        version=version.number, row_keys=row_keys, period=period, descending=descending,
        limit=limit, explicit=references is not None, scope=scope, ordered=scope,
        addresses=tuple((pos.sheet, pos.cell) for pos in positions),
        gaps=gaps, complete=not gaps,
    ))
    return Reading(
        evidence=tuple(by_ref[ref] for ref in ranking.ordered[:limit]), gaps=gaps, ranking=ranking,
    )
