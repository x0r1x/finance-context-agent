"""Read literal selectors from the request, independently of any proposed fact."""

import re
from dataclasses import dataclass

from finance_context_agent.agent.domain import Position

_CELL = re.compile(
    r"(?<!\w)(?:(?:'([^']+)'|([\w.]+))!)?\$?([a-z]{1,3})\$?([1-9]\d{0,6})(?!\w)", re.I,
)
_YEAR = re.compile(r"(?:(?<!\w)|(?<=\bFY))((?:19|20|21)\d{2})(?!\d)", re.I)
# Explicit currency codes, not arbitrary uppercase financial abbreviations.
_UNIT = re.compile(
    r"\b(?:USD|EUR|RUB|GBP|CNY|JPY|CHF|CAD|AUD|KZT|BYN|UAH|TRY|INR|AED|HKD|UZS|AMD|"
    r"GEL|AZN|KRW|SEK|NOK|PLN|CZK|BRL|SGD|ZAR|MXN|NZD|DKK)\b", re.I,
)
_ITEM = (
    r"(?=\s+(?:позици\w*|строк\w*|значени\w*|оплат\w*|сумм\w*|"
    r"items?|rows?|amounts?|values?|payments?)\b)"
)
_BOTH = re.compile(rf"\b(?:об[ае]|обеих|обоих|две|два|both|two|2{_ITEM})\b", re.I)
_ONE = re.compile(rf"\b(?:одну|один|одно|one(?!\s+(?:shown|displayed))|1{_ITEM})\b", re.I)
_ORDER = re.compile(
    r"\b(?:сначала|сперва|затем|потом|first|then|starting with)\b", re.I,
)
_ORDINAL = re.compile(
    r"\b(?:(перв(?:ая|ую|ой|ого|ый|ое)|first|1st)"
    r"|(втор(?:ая|ую|ой|ого|ый|ое)|second|2nd)"
    r"|(трет(?:ья|ью|ьей|ий|ьего)|third|3rd))\b", re.I,
)


def ordinal(question: str) -> int | None:
    """An order instruction on a new list is not a pointer into an old one."""
    if _BOTH.search(question) or re.search(r"\b(?:then|затем|потом)\b", question, re.I):
        return None
    # Only an anaphoric ordinal or an explicit reference to a presentation.
    # Ordinals modifying nouns also occur in periods and original row labels.
    matches = [
        m for m in _ORDINAL.finditer(question) if (
            re.fullmatch(r"(?:\s+one)?[\s?.!,]*", question[m.end():], re.I)
            or re.search(
                r"\b(?:показан\w*|выведен\w*|списк\w*|shown|displayed|listed|list)\b",
                question, re.I,
            )
        )
    ]
    if len(matches) > 1:
        raise ValueError("ambiguous display reference")
    if not matches:
        return None
    return matches[0].lastindex


def _cells(text: str) -> tuple[tuple[str, str], ...]:
    result = []
    for m in _CELL.finditer(text):
        quoted, sheet, col, row = m.groups("")
        # Quarter and fiscal-year notation also happen to be valid addresses.
        if (re.fullmatch(r"(?:Q[1-4]|FY\d{2,4})", m[0], re.I)
                and not re.search(r"\b(?:ячейк\w*|адрес\w*|cell|address)\s+$",
                                  text[:m.start()], re.I)):
            continue
        result.append(((quoted or sheet).casefold(), col.upper() + row))
    return tuple(result)


def _ordered(values: tuple, i: int, size: int) -> tuple:
    if len(values) == size and size > 1:
        return (values[i],)
    return values


@dataclass(frozen=True)
class Locators:
    cells: tuple[tuple[str, str], ...]
    years: tuple[str, ...]
    units: tuple[str, ...]
    count: int | None
    ordered: bool

    @classmethod
    def read(cls, text: str) -> "Locators":
        cells = _cells(text)
        years = tuple(_YEAR.findall(text))
        units = tuple(s.upper() for s in _UNIT.findall(text) if s.upper() != "TRY" or s == "TRY")
        count = 2 if _BOTH.search(text) else 1 if _ONE.search(text) else None
        return cls(cells, years, units, count, bool(_ORDER.search(text)))

    def check(self, point: Position, index: int = 0, size: int = 1) -> None:
        years = _ordered(self.years, index, size)
        if years and not set(_YEAR.findall(point.period)).intersection(years):
            raise ValueError("wrong year in question")
        # "Both, USD first" constrains only the first item, while the year
        # still qualifies both. A second explicit locator is checked in order.
        first_only = self.ordered and size > 1 and index
        cells = _ordered(self.cells, index, size)
        if cells and not (first_only and len(self.cells) == 1) and not any(
            cell == point.cell.upper() and (not sheet or point.sheet.casefold() == sheet)
            for sheet, cell in cells
        ):
            raise ValueError("wrong cell in question")
        units = _ordered(self.units, index, size)
        if (units and not (first_only and len(self.units) == 1)
                and point.unit.upper() not in units):
            raise ValueError("wrong unit in question")

    def excludes(self, point: Position) -> bool:
        if not (self.cells or self.years or self.units):
            return False
        try:
            self.check(point)
        except ValueError:
            return False
        return True

    def incomplete(self, points: tuple[Position, ...]) -> bool:
        return (
            (self.count is not None and len(set(points)) < self.count)
            or any(not any(p.cell.upper() == cell and (not sheet or p.sheet.casefold() == sheet)
                           for p in points) for sheet, cell in self.cells)
            or any(not any(year in _YEAR.findall(p.period) for p in points) for year in self.years)
            or any(not any(p.unit.upper() == unit for p in points) for unit in self.units)
        )
