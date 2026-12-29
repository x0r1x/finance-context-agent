"""Check a single citation against a pinned catalogue and a caller-selected scenario."""

from finance_context_agent.agent.domain import Evidence, Fact, Position, Publication, Record
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import Book


class Citation(Record):
    publication: Publication
    evidence: Evidence
    label: str


def _point(facts: tuple[Fact, ...], expected: Position, origin: str) -> Fact:
    reference = getattr(expected, "reference", None)
    if reference is not None:
        matches = [f for f in facts if f.source.reference == reference]
    else:
        matches = [
            fact for fact in facts
            if fact.source.row_key == expected.row_key and fact.source.period == expected.period
        ]
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous {origin} point")
    if matches[0].source != expected:
        raise ValueError(f"{origin} position mismatch")
    return matches[0]


def _checked_label(book: Book, version: Version, evidence: Evidence, expected: Position) -> str:
    if book.publication is None:
        raise ValueError("unbound catalogue")
    if book.publication != version.publication:
        raise ValueError("catalogue publication mismatch")
    if evidence.version != version.number:
        raise ValueError("scenario version mismatch")
    if evidence.fact.source != expected:
        raise ValueError("unexpected citation position")

    reference = getattr(expected, "reference", None)
    if reference is not None:
        rows = [
            row for row in book.rows
            if any(f.source.reference == reference for f in row.facts)
        ]
    else:
        rows = [row for row in book.rows if row.row_key == expected.row_key]
    if len(rows) != 1:
        raise ValueError("missing or ambiguous catalogue row")
    row = rows[0]
    count = row.periods.count(expected.period)
    if (
        (row.sheet, row.row_key) != (expected.sheet, expected.row_key)
        or not count or (reference is None and count != 1)
    ):
        raise ValueError("catalogue sheet or period mismatch")
    # A scenario can change the number while retaining the published position.
    _point(row.facts, expected, "catalogue")
    selected = _point(version.facts, expected, "scenario")
    if evidence.fact.value != selected.value:
        raise ValueError("scenario value mismatch")
    return row.label


def cite(book: Book, version: Version, evidence: Evidence) -> Citation:
    """Resolve the original row label for a confirmed scenario observation."""
    label = _checked_label(book, version, evidence, evidence.fact.source)
    return Citation(publication=version.publication, evidence=evidence, label=label)


def verify_citation(
    citation: Citation, *, book: Book, version: Version, expected: Position,
) -> None:
    """The caller resolves the permitted branch and the requested position independently."""
    if not isinstance(citation, Citation):
        raise ValueError("invalid citation")
    if citation.publication != version.publication:
        raise ValueError("citation publication mismatch")
    label = _checked_label(book, version, citation.evidence, expected)
    if citation.label != label:
        raise ValueError("citation label mismatch")
