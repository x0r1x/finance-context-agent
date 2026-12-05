"""Map a planner period onto one catalog period key."""

from __future__ import annotations

import re
from typing import Any

from finance_context_agent.select import _EXCEL_NAME, without_file_names

_REPAYMENT = ("repayment", "погашен")
YEAR = r"(?:19|20)\d{2}"
_CALENDAR_YEAR = re.compile(rf"(?<!\d){YEAR}(?!\d)")
# Год или квартал/месяц, написанные целым токеном; «2016Q3» не год 2016.
PERIOD_TOKEN = re.compile(rf"(?<![\w.]){YEAR}(?:-?[qQ][1-4]|-\d{{2}})?(?![\w])")
YEAR_RANGE = re.compile(rf"(?<![\w.])({YEAR})\s*[-–—]\s*({YEAR})(?![\w])")
YEAR_RANGE_WORDS = re.compile(rf"(?<!\w)с\s+({YEAR})\s+по\s+({YEAR})(?!\w)", re.IGNORECASE)
RANGE_YEARS_CAP = 50


def _blanked(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def period_spans(folded: str) -> list[tuple[str, int, int]]:
    """Годы, кварталы и диапазоны лет в тексте: ``(текст, начало, конец)`` в порядке текста.

    ``folded`` — вопрос, приведённый вызывающим к одному регистру; имена файлов Excel в нём
    не периоды (год в имени книги). Диапазон — одно значение, год внутри него отдельным не
    считается. Те же регулярные выражения, что у периодов метрики (``graph._periods_in_question``).
    """
    text = folded
    for match in _EXCEL_NAME.finditer(folded):
        text = _blanked(text, match.start(), match.end())
    found: list[tuple[str, int, int]] = []
    for pattern in (YEAR_RANGE, YEAR_RANGE_WORDS):
        for match in pattern.finditer(text):
            found.append((match.group(0), match.start(), match.end()))
            text = _blanked(text, match.start(), match.end())
    for match in PERIOD_TOKEN.finditer(text):
        found.append((match.group(0), match.start(), match.end()))
    return sorted(found, key=lambda item: item[1])


def _strip_periods(text: str) -> str:
    for pattern in (YEAR_RANGE, YEAR_RANGE_WORDS, PERIOD_TOKEN):
        text = pattern.sub(" ", text)
    return text


def question_with_periods(question: str, values: list[str]) -> str:
    """Вопрос, в котором периоды заменены на ``values``: период одной части вопроса.

    Все периоды вопроса (годы, кварталы, диапазоны) убираются, остаются слова; значения части
    дописываются в конец («… за 2026, 2030»). Разбор периодов дальше идёт тем же кодом, что у
    обычного вопроса.
    """
    # Имена файлов Excel («Plan 2026.xlsx») не трогаем: год в них не период.
    pieces: list[str] = []
    cursor = 0
    for match in _EXCEL_NAME.finditer(question):
        pieces.append(_strip_periods(question[cursor : match.start()]))
        pieces.append(match.group(0))
        cursor = match.end()
    pieces.append(_strip_periods(question[cursor:]))
    text = " ".join(" ".join(pieces).split())
    return f"{text} за {', '.join(values)}" if values else text


def periods_named_in_question(question: str, axes: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Period keys written in the question. Used when the planner leaves periods empty."""
    folded_question = without_file_names(question).casefold()
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for axis in axes:
        for period in axis.get("periods") or []:
            key = str(period.get("period_key") or "").strip()
            folded = key.casefold()
            if not folded or folded in seen:
                continue
            match = re.search(rf"(?<!\w){re.escape(folded)}(?!\w)", folded_question)
            if match is None:
                continue
            seen.add(folded)
            found.append((match.start(), key))
    found.sort(key=lambda item: item[0])
    return [{"period_key": key} for _start, key in found]


def periods_from_question(question: str, axes: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keys and phrases written in the question. A blank planner period is not an input."""
    question = without_file_names(question)
    named = periods_named_in_question(question, axes)
    if named:
        return named
    return calendar_years_in_question(question)


def calendar_years_in_question(question: str) -> list[dict[str, str]]:
    """Calendar years written in the question, a range gives every year in it.

    Phrases such as repayment are not years: they are anchors (``anchors.build_anchors``).
    """
    text = without_file_names(question)
    years: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(year: str) -> None:
        if year not in seen:
            seen.add(year)
            years.append({"year": year})

    ranged, _bad = year_ranges(text)
    spans = [(m.start(), m.end()) for pattern in (YEAR_RANGE, YEAR_RANGE_WORDS)
             for m in pattern.finditer(text)]
    for match in _CALENDAR_YEAR.finditer(text):
        if any(start <= match.start() < end for start, end in spans):
            continue
        add(match.group(0))
    for year in ranged:
        add(year)
    return years


def year_ranges(text: str) -> tuple[list[str], list[str]]:
    """Годы диапазонов вопроса («2026–2030», «с 2026 по 2030») и негодные диапазоны.

    Негодный — обратный или длиннее ``RANGE_YEARS_CAP``: его годы не берутся, а текст
    диапазона возвращается вторым значением, чтобы ответ назвал его, а не молча показал всё.
    Единственное место разбора диапазонов: его зовут ряд метрики и ряд строки.
    """
    years: list[str] = []
    bad: list[str] = []
    for pattern in (YEAR_RANGE, YEAR_RANGE_WORDS):
        for match in pattern.finditer(text):
            first, last = int(match.group(1)), int(match.group(2))
            if first <= last and last - first <= RANGE_YEARS_CAP:
                years.extend(str(year) for year in range(first, last + 1))
            else:
                bad.append(match.group(0))
    return list(dict.fromkeys(years)), bad


def resolve_periods(
    requested: list[Any],
    axes: list[dict[str, Any]],
    axis_ids: list[str],
) -> tuple[list[str], str | None]:
    """Return period keys. The error is ``none`` or ``many`` when the axis cannot decide."""
    if not requested:
        return [], None
    chosen: list[str] = []
    for item in requested:
        raw = _spec(item)
        if raw.get("anchor"):
            keys = _anchor_periods(str(raw["anchor"]), axes, axis_ids)
            if not keys:
                return [], "none"
            chosen.extend(keys)
            continue
        spec = _clean_spec(raw)
        if not spec:
            if _unknown_only(raw):
                return [], "none"
            continue
        pool = _pool(axes, axis_ids, spec)
        hits = [period for period in pool if _matches(spec, period)]
        unique = _unique(hits)
        if spec.get("flag") == "repayment_start" and len(unique) > 1:
            unique = unique[:1]
        if not unique:
            return [], "none"
        if len(unique) > 1:
            return [], "many"
        chosen.append(unique[0]["period_key"])
    if not chosen:
        return [], None
    return chosen, None


def _anchor_periods(anchor_id: str, axes: list[dict[str, Any]], axis_ids: list[str]) -> list[str]:
    """Периоды опорной точки по её id (``anchors.build_anchors``); нет такой точки — пусто."""
    from finance_context_agent.anchors import anchor_keys, build_anchors

    for anchor in build_anchors(axes, axis_ids, cap=10_000):
        if anchor.id == anchor_id:
            return anchor_keys(anchor, axes)
    return []


def _pool(
    axes: list[dict[str, Any]],
    axis_ids: list[str],
    spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not axis_ids:
        return []
    allowed = set(axis_ids)
    own = [axis for axis in axes if axis.get("id") in allowed]
    periods: list[dict[str, Any]] = []
    for axis in own:
        periods.extend(axis.get("periods") or [])
    if spec and _needs_sibling(spec) and not _annotated(periods):
        signature = _signature(own[:1])
        if signature:
            for axis in axes:
                if axis.get("id") in allowed:
                    continue
                sibling = list(axis.get("periods") or [])
                if _signature([axis]) == signature and _annotated(sibling):
                    periods.extend(sibling)
    return periods


def _signature(axes: list[dict[str, Any]]) -> tuple[str, ...]:
    if not axes:
        return ()
    return tuple(
        str(period.get("period_key"))
        for period in (axes[0].get("periods") or [])
        if period.get("period_key")
    )


def _annotated(periods: list[dict[str, Any]]) -> bool:
    return any(period.get("flags") for period in periods)


def _needs_sibling(spec: dict[str, Any]) -> bool:
    return "flag" in spec


def _clean_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Drop blanks and flags the axis code does not understand."""
    cleaned: dict[str, Any] = {}
    for key in ("period_key", "year", "flag"):
        if key not in spec:
            continue
        value = spec[key]
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if key == "flag":
            folded = str(value).casefold()
            if folded in ("repayment", "repayment_start"):
                cleaned[key] = folded
            continue
        cleaned[key] = value
    return cleaned


def _unknown_only(raw: dict[str, Any]) -> bool:
    """В запросе есть заполненное поле, которого код не знает («phase_year», неизвестный флаг):
    такой запрос периодом не считается и ответом «нет такого периода», а не пропуском."""
    return any(
        not (value is None or (isinstance(value, str) and not value.strip()))
        for value in raw.values()
    )


def _spec(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    text = str(item).strip()
    folded = text.casefold()
    if any(phrase in folded for phrase in _REPAYMENT):
        return {"flag": "repayment"}
    if folded.isdigit() and len(folded) == 4:
        return {"year": folded}
    return {"period_key": text}


def _matches(spec: dict[str, Any], period: dict[str, Any]) -> bool:
    if "period_key" in spec and period.get("period_key") != spec["period_key"]:
        return False
    if "year" in spec and not _year_hit(str(spec["year"]), period):
        return False
    if "flag" in spec and not _flag_hit(str(spec["flag"]), period):
        return False
    return any(key in spec for key in ("period_key", "year", "flag"))


def _flag_hit(flag: str, period: dict[str, Any]) -> bool:
    flags = period.get("flags") or {}
    if flag == "repayment_start":
        for name, value in flags.items():
            folded = str(name).casefold()
            if value and "repayment" in folded and "start" in folded:
                return True
        return False
    return bool(flags.get(flag))


def _year_hit(year: str, period: dict[str, Any]) -> bool:
    if str(period.get("period_key")) == year:
        return True
    start = period.get("start_date")
    return isinstance(start, str) and start.startswith(year)


def _unique(periods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for period in periods:
        key = str(period.get("period_key"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(period)
    return unique
