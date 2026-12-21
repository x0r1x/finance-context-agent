"""Calendar evidence shared by reads and clarification recovery."""

from __future__ import annotations

import calendar
import re
from datetime import date

from .data_contract import by_period, norm

_QUOTED = re.compile(r'«[^«»]+»|"[^"]+"|[„“][^“”]+[“”]')
YTD_PATTERN = (
    r"(?:(?:нараст(?:ающ\w*|\.)?|накоп(?:ленн\w*|ительн\w*|\.)?) итог\w*|"
    r"с начала года|year[ -]to[ -]date|ytd)"
)
_QUARTER = r"(?:(?:отдельно|только) за квартал|standalone[ -]quarter)"
_YEAR = (
    r"(?:(?:весь|полн\w+)\s+(?:\d{4}\s+)?(?:(?:календарн|финансов)\w+\s+)?"
    r"(?:\d{4}\s+)?(?:год(?:а|у|ом|ы|ов|ами|ах)?|лет|г(?=\.))"
    r"|(?:год(?:а|ы)?|г\.)\s+(?:целиком|полностью)"
    r"|(?:full|whole|complete|entire)[ -](?:\d{4}[ -])?(?:(?:calendar|fiscal|financial)[ -])?"
    r"(?:\d{4}[ -])?years?)"
)
_QUARTER_CONTEXT = re.compile(
    r"\b(?:\d{4}\s*[-/]?\s*)?[qк][1-4]\b|\b(?:квартал\w*|quarter)\b"
    r"|\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})\b"
)


def requested_basis(fragment: str) -> str | None:
    """Read one obligation. Unscoped modifiers in a compound cannot narrow a row."""
    plain = _QUOTED.sub("…", norm(fragment))
    plain = re.sub(r"^(?:и|and)\s+", "", plain)
    plain = re.sub(r"\b(нараст|накоп)\.(?= итог)", r"\1", plain)
    # In a dated interval the abbreviation is not a sentence boundary.
    plain = re.sub(r"(?<=\d{4} )г\.(?= (?:целиком|полностью)\b)", "год", plain)
    # Excluding YTD alone does not say whether a month, quarter or other span is wanted.
    text, negated = re.subn(rf"\b(?:не|not) {YTD_PATTERN}\b", " ", plain)
    if negated and not _QUARTER_CONTEXT.search(plain):
        return "unsupported"
    bases = {
        basis
        for basis, pattern in (
            ("standalone_quarter", _QUARTER),
            ("year_to_date", YTD_PATTERN),
            ("full_year", _YEAR),
        )
        if re.search(rf"\b{pattern}\b", text)
    }
    if negated:
        bases.add("standalone_quarter")
    if not bases:
        return None
    if len(bases) != 1 or re.search(
        r"\b(?:не|без|кроме|или|и|затем|также|сравн\w*|not|without|except|or|and|then|compare)\b"
        r"|[;!?](?=\s*\S)|\.(?=\s+\S)"
        rf"|,\s*(?!(?:{_QUARTER}|{YTD_PATTERN}|{_YEAR}|только)\b)[^\s.?!]",
        text,
    ):
        return "unsupported"
    return bases.pop()


_YEAR_KEY = re.compile(r"(?:19|20)\d{2}")
_QUARTER_KEY = re.compile(r"((?:19|20)\d{2})\s*[-/]?\s*[qк]\s*([1-4])", re.I)
_ISO_KEY = re.compile(r"\d{4}-\d{2}-\d{2}")
_PERIOD_TOKEN = r"\b(\d{4}(?:[qк][1-4]|-\d\d-\d\d)?)\b"
_INPUT_BAN = re.compile(
    r"\b(?:не (?:используй\w*|включай\w* в расчет|читай(?:те)?|бери(?:те)?|учитывай(?:те)?)|"
    r"(?:do not|don['’]t|never) (?:use|read|take))\b"
)
_RESTRICTIONS = {
    "forbidden_inputs": _INPUT_BAN.pattern + r"\s+",
    "excluded_outputs": r"\b(?:не выводи\w*|не показывай\w*|do not show)\s+",
}
_SINGLE_INPUT = re.compile(
    r"\s+" + _PERIOD_TOKEN + r"(?:\s+(?:год[ау]?|г|year|как вход))?\s*"
    rf"(?=$|[.!?;]|,\s*(?:{'|'.join(_RESTRICTIONS.values())}))"
)


def unresolved_input(text: str) -> bool:
    """Only a complete single-key clause has a proven input boundary."""
    return any(not _SINGLE_INPUT.match(text, ban.end()) for ban in _INPUT_BAN.finditer(text))


def split_restrictions(text):
    """Keep negative period clauses out of positive calendar requirements."""
    text = norm(text)
    limits = {}
    for field, prefix in _RESTRICTIONS.items():
        matches = re.findall(prefix + _PERIOD_TOKEN, text)
        if matches:
            limits[field] = [key.upper() for key in matches]
            text = re.sub(prefix + _PERIOD_TOKEN, " ", text)
    return text, limits


def without_excluded_keys(text, exclusions):
    # Remove only whole excluded keys. The year of an excluded quarter must
    # neither require that year nor erase a separately requested annual point.
    return re.sub(_PERIOD_TOKEN, lambda m: " " if m[1].upper() in exclusions else m[0], norm(text))


def explicit_dates(text: str) -> set[str]:
    dates = set(re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", text))
    for day, month, year in re.findall(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)", text):
        dates.add(f"{year}-{month.zfill(2)}-{day.zfill(2)}")
    return dates


_DATE = r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})(?!\d)"
_RANGE = re.compile(rf"\b(?:с|со|from)\s+({_DATE})\s+(?:по|до|to|through)\s+({_DATE})", re.I)


def canonical_dates(text: str) -> str:
    """Use one spelling for comparison, preserving the original citation."""
    return re.sub(_DATE, lambda m: explicit_dates(m[0]).pop(), text)


def date_constraints(text: str) -> tuple[set[tuple[str, str]], set[str]]:
    """A stated interval needs one witness. Two standalone dates can have two witnesses."""
    spans = {
        (explicit_dates(start).pop(), explicit_dates(end).pop())
        for start, end in _RANGE.findall(text)
    }
    return spans, explicit_dates(_RANGE.sub(" ", text))


def source_interval(source):
    timeline = source.get("timeline") or {}
    return timeline.get("start_date"), timeline.get("end_date")


def quarter_keys(text: str) -> set[str]:
    keys = {
        f"{y}Q{q}"
        for y, q in re.findall(r"\b((?:19|20)\d{2})\s*[-/]?\s*[qк]\s*([1-4])\b", text, re.I)
    }
    keys.update(
        f"{y}Q{q}"
        for q, y in re.findall(r"\b[qк]\s*([1-4])\s*[-/]?\s*((?:19|20)\d{2})\b", text, re.I)
    )
    ordinal = r"\b([1-4]|I{1,3}|IV)(?:-(?:й|го|м))?\s+(?:квартал\w*|кв\.?)\s+((?:19|20)\d{2})"
    for q, year in re.findall(ordinal, text, re.I):
        number = {"I": 1, "II": 2, "III": 3, "IV": 4}.get(q.upper(), q)
        keys.add(f"{year}Q{number}")
    return keys


def _end(key: str) -> date | None:
    if _YEAR_KEY.fullmatch(key):
        return date(int(key), 12, 31)
    if match := _QUARTER_KEY.fullmatch(key):
        year, month = int(match[1]), int(match[2]) * 3
        return date(year, month, calendar.monthrange(year, month)[1])
    if _ISO_KEY.fullmatch(key):
        return date.fromisoformat(key)
    return None


def _key(source: dict) -> str:
    return norm(source.get("period_id", source.get("period_key")))


def _consistent(key: str, timeline: dict) -> bool:
    """Missing dates allow literal lookup. Contradictory dates do not."""
    try:
        end = _end(key)
        if end is None:
            return True
        if timeline.get("end_date") and date.fromisoformat(timeline["end_date"]) != end:
            return False
        if timeline.get("start_date"):
            start = date.fromisoformat(timeline["start_date"])
            if start > end:
                return False
            if _YEAR_KEY.fullmatch(key):
                return start == date(end.year, 1, 1)
            if _QUARTER_KEY.fullmatch(key):
                return start in (date(end.year, 1, 1), date(end.year, end.month - 2, 1))
        return True
    except (TypeError, ValueError):
        return False


def verified_bases(source: dict) -> list[str]:
    """Only whole published intervals can establish a basis, including ISO keys."""
    key = _key(source)
    timeline = source.get("timeline") or source
    if not _consistent(key, timeline) or _end(key) is None:
        return []
    bases = []
    if not _YEAR_KEY.fullmatch(key):
        if by_period(timeline, "standalone_quarter"):
            bases.append("standalone_quarter")
        if by_period(timeline, "year_to_date"):
            bases.append("year_to_date")
    if not _QUARTER_KEY.fullmatch(key) and by_period(timeline, "full_year"):
        bases.append("full_year")
    return bases


def matches_date(requested: str, source: dict) -> bool:
    """An as-of date can be established by the end alone. No interval is inferred."""
    timeline = source.get("timeline") or source
    return matches_period(requested, source) or (
        _consistent(_key(source), timeline) and timeline.get("end_date") == requested
    )


def matches_period(requested: str, source: dict) -> bool:
    """Allow a calendar alias only with both dates and a matching interval."""
    wanted, key = norm(requested), _key(source)
    if not key or not wanted or not _consistent(key, source.get("timeline") or source):
        return False
    if wanted == key:
        return True
    try:
        if _end(key) is None or _end(wanted) != _end(key):
            return False
    except ValueError:
        return False
    bases = verified_bases(source)
    if _YEAR_KEY.fullmatch(wanted):
        return "full_year" in bases
    if _QUARTER_KEY.fullmatch(wanted):
        return "standalone_quarter" in bases or "year_to_date" in bases
    return bool(bases)
