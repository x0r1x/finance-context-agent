"""Read literal selectors from the request, independently of any proposed fact."""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from finance_context_agent.agent.domain import Position

_CELL = re.compile(
    r"(?<!\w)(?:(?:'([^']+)'|([\w.]+))!)?\$?([a-z]{1,3})\$?([1-9]\d{0,6})(?!\w)", re.I,
)
_YEAR = re.compile(r"(?:(?<!\w)|(?<=\bFY))((?:19|20|21)\d{2})(?!\d)", re.I)
_PERIOD_CHANGE = re.compile(
    r"\b(?:рост\w*|прирост\w*|изменени\w*|предыдущ\w*|прошл\w*|"
    r"growth|change|previous|prior|yoy|year over year)\b", re.I,
)
_ONLY = re.compile(r"\b(?:только|исключительно|only|exclusively)\b", re.I)
# Monetary labels only. A code does not establish an exchange rate or validate
# the publisher's unit. Keep common English homographs out of prose.
_CODES = frozenset((
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL "
    "BSD BTN BWP BYN BZD CAD CDF CHF CLP CNH CNY COP CRC CUP CVE CZK DJF DKK DOP DZD "
    "EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS "
    "INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD "
    "LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK "
    "NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK "
    "SGD SHP SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH "
    "UGX USD UYU UZS VES VND VUV WST XAF XCD XCG XOF XPF YER ZAR ZMW ZWG"
).split())
_NAMES = {
    "RUB": r"руб(?:л(?:ь|я|ей|ях|ями|ю|ем))?|rur|r(?:ou|u)bles?",
    "USD": r"доллар(?:а|ов|ах|ами|ы)?\s+США|US\s+dollars?",
    "EUR": r"евро|euros?",
    "GBP": r"фунт(?:а|ов|ах|ы)?\s+стерлингов|pounds?\s+sterling",
    "THB": r"бат(?:а|ов|ах|ы)?|baht",
    "CNY": r"юан(?:ь|я|ей|ях|и)|yuan",
    "JPY": r"[ий]ен(?:а|ы|ах)?|yen",
    # Never equate dollars of an unspecified country to USD.
    "unknown": r"доллар(?:а|ов|ах|ами|ы)?|dollars?|фунт(?:а|ов|ах|ы)?|pounds?",
}
_UNIT = re.compile(
    r"(?<!\w)(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _NAMES.items())
    + r"|(?P<code>[a-z]{3}))(?!\w|!)|[₽€]|(?<!\w)\$(?![a-z]{1,3}\$?\d)", re.I,
)
_DENOMINATION = re.compile(r"\b(?:в|in|into|currency|валют\w*)\s+$", re.I)


def _unit_tokens(text: str) -> Iterator[tuple[re.Match[str], str]]:
    for m in _UNIT.finditer(text):
        if not m.lastgroup:
            yield m, {"₽": "RUB", "€": "EUR", "$": "unknown"}[m[0]]
        elif m.lastgroup != "code":
            yield m, m.lastgroup
        else:
            code = m[0].upper()
            slot = _DENOMINATION.search(text, max(0, m.start() - 32), m.start())
            if code in {"ALL", "TOP", "MAD", "TRY", "CUP", "PEN", "GEL", "MOP", "IRR"}:
                if not slot or not m[0].isupper():
                    continue
            if code in _CODES:
                yield m, code
            elif slot and m[0].isupper() and code not in {"VAT", "FCF", "NPV"}:
                yield m, "unknown"


_ITEM = (
    r"(?=\s+(?:позици\w*|строк\w*|значени\w*|оплат\w*|сумм\w*|"
    r"items?|rows?|amounts?|values?|payments?)\b)"
)
_BOTH = re.compile(rf"\b(?:об[ае]|обеих|обоих|две|два|both|two|2{_ITEM})\b", re.I)
_ONE = re.compile(rf"\b(?:одну|один|одно|one(?!\s+(?:shown|displayed))|1{_ITEM})\b", re.I)
_ORDER = re.compile(
    r"\b(?:сначала|сперва|затем|потом|начни(?:те)? с|начиная с|first|then|start(?:ing)? with)\b",
    re.I,
)
_CALENDAR = re.compile(
    r"\s+(?:квартал\w*|полугоди\w*|месяц\w*|год\w*|недел\w*|день|дня|"
    r"quarter|half|month|week|year|day)\b", re.I,
)
_ORDINAL = re.compile(
    r"\b(?:(перв(?:ая|ую|ой|ого|ый|ое)|first|1st)"
    r"|(втор(?:ая|ую|ой|ого|ый|ое)|second|2nd)"
    r"|(трет(?:ья|ью|ьей|ий|ьего)|third|3rd))\b", re.I,
)


def ordinal(question: str, *, presentation: bool = False) -> int | None:
    """An order instruction on a new list is not a pointer into an old one."""
    if (_BOTH.search(question) or re.search(r"\b(?:then|затем|потом)\b", question, re.I)
            or _order_field(question)):
        return None
    # Only an anaphoric ordinal or an explicit reference to a presentation.
    # Ordinals modifying nouns also occur in periods and original row labels.
    matches = [
        m for m in _ORDINAL.finditer(question) if (
            (presentation and not _CALENDAR.match(question, m.end()))
            or re.fullmatch(r"(?:\s+one)?[\s?.!,]*", question[m.end():], re.I)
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


def _order_field(text: str) -> str | None:
    """Only the locator governed by 'first' qualifies the head of a list."""
    order = _ORDER.search(text)
    if not order:
        return None
    # Account for 'first 2048' and '2048 first'. A field elsewhere in the
    # question still applies to every member, e.g. 'both in 2048, USD first'.
    after = text[order.end():]
    before = text[:order.start()]
    def matches(name: str, value: str) -> Iterator[re.Match[str]]:
        if name == "unit":
            return (m for m, _ in _unit_tokens(value))
        return (_YEAR if name == "year" else _CELL).finditer(value)

    for name in ("cell", "year", "unit"):
        match = next(matches(name, after), None)
        if match and re.fullmatch(
            r"\s*(?:(?:в|за|из|in|from|for)\s+)?", after[:match.start()], re.I,
        ):
            return name
        if order[0].casefold() == "first" and any(
            not before[m.end():].strip() for m in matches(name, before)
        ):
            return name
    return None


def _ordered(values: tuple, i: int, size: int, first_only: bool) -> tuple:
    if first_only and len(values) == 1 and i:
        return ()
    if len(values) == size and size > 1:
        return (values[i],)
    return values


@dataclass(frozen=True)
class Locators:
    cells: tuple[tuple[str, str], ...]
    years: tuple[str, ...]
    units: tuple[str, ...]
    count: int | None
    order_field: str | None
    prior_period: bool = False

    @classmethod
    def read(cls, text: str) -> "Locators":
        cells = _cells(text)
        years = tuple(_YEAR.findall(text))
        tokens = tuple(_unit_tokens(text))
        units = tuple(unit for _, unit in tokens)
        # Converting one denomination to another requires separate exchange
        # evidence. A quote in either unit is not a conversion.
        if any(
            a != b and re.fullmatch(r"\s*(?:в|to|into|→)\s*", text[x.end():y.start()], re.I)
            for (x, a), (y, b) in zip(tokens, tokens[1:], strict=False)
        ):
            units = ("unknown",)
        count = 2 if _BOTH.search(text) else 1 if _ONE.search(text) else None
        prior = bool(_PERIOD_CHANGE.search(text) and not _ONLY.search(text))
        return cls(cells, years, units, count, _order_field(text), prior)

    def check(self, point: Position, index: int = 0, size: int = 1) -> None:
        years = _ordered(self.years, index, size, self.order_field == "year")
        if years and not set(_YEAR.findall(point.period)).intersection(years):
            raise ValueError("wrong year in question")
        cells = _ordered(self.cells, index, size, self.order_field == "cell")
        if cells and not any(
            cell == point.cell.upper() and (not sheet or point.sheet.casefold() == sheet)
            for sheet, cell in cells
        ):
            raise ValueError("wrong cell in question")
        units = _ordered(self.units, index, size, self.order_field == "unit")
        if "unknown" in units or (units and point.unit.upper() not in units):
            raise ValueError("wrong unit in question")

    def matches(self, point: Position) -> bool:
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
