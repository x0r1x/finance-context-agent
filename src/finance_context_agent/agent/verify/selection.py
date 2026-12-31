"""Distinguish a requested list from a fact obtained by ranking candidates."""

import re

from finance_context_agent.agent.domain import Request, Requirement
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.claims import Source

# Comparative syntax disqualifies a direct lookup. It never establishes
# a predicate, its scope or an ordering by itself.
_COMPARE = re.compile(
    r"[<>≤≥]|\b(?:compar\w*|rank\w*|top|bottom|most|least|high(?:er|est)|low(?:er|est)"
    r"|larg(?:er|est)|small(?:er|est)|min(?:imum)?|max(?:imum)?"
    r"|сравн\w*|ранж\w*|сам(?:ый|ая|ое|ые|ых)|наи(?:больш|меньш)\w*|выше|ниже"
    r"|больше|меньше|м(?:акси|ини)м\w*)\b", re.I,
)
_NEGATIVE = re.compile(r"\b(?:не|без|кроме|исключ\w*|not|no|except|without|exclud\w*)\b", re.I)
_CLAUSES = re.compile(r"[^;.?\n]+")


def _normal(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def named_in_request(
    question: str, source: Source, *, quote: str, book: Book | None = None, checked: bool = False,
) -> bool:
    """Check the original clause even if the interpreter quoted just the winner."""
    if question.count(quote) != 1:
        return False
    start = question.index(quote)
    end = start + len(quote)
    if ((start and question[start - 1].isalnum() and quote[0].isalnum())
            or (end < len(question) and question[end].isalnum() and quote[-1].isalnum())):
        return False
    point = source.position
    # Old receipts lack the catalogue needed to disambiguate a caption.
    names = {_normal(point.row_key), _normal(f"{point.sheet}!{point.cell}")}
    if book is not None or checked:
        names.update((_normal(source.label), _normal(point.cell)))
    if book is not None:
        for row in book.rows:
            if row.row_key != point.row_key or row.sheet != point.sheet:
                names.difference_update((_normal(row.label), _normal(row.row_key)))
                names.difference_update(_normal(f.source.cell) for f in row.facts)
    for clause in _CLAUSES.finditer(question):
        if _COMPARE.search(clause[0]) or _NEGATIVE.search(clause[0]):
            continue
        text = _normal(question[max(start, clause.start()):min(end, clause.end())])
        if any(name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) for name in names):
            return True
    return False


def direct_request(
    request: Request, item: Requirement, source: Source, book: Book | None, *,
    separately_ranked: bool,
) -> bool:
    if item.source_quote is not None:
        return named_in_request(request.question, source, quote=item.source_quote,
                                book=book, checked=book is None)
    # The caller can supply an exact list in a different language. A rank
    # question still needs its scope, including when the answer also quotes
    # the same point independently on another line.
    return separately_ranked or not any(
        not _NEGATIVE.search(part[:match.start()])
        for part in re.split(r"[,;.?\n]", request.question) for match in _COMPARE.finditer(part)
    )
