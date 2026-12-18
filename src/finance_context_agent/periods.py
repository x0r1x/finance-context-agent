"""Map a planner period onto one catalog period key."""

from __future__ import annotations

import calendar
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from finance_context_agent.aggregates import threshold_spans
from finance_context_agent.select import _EXCEL_NAME, without_file_names

_REPAYMENT = ("repayment", "погашен")
YEAR = r"(?:19|20)\d{2}"
_CALENDAR_YEAR = re.compile(rf"(?<!\d){YEAR}(?!\d)")
# Год или квартал/месяц, написанные целым токеном; «2016Q3» не год 2016.
PERIOD_TOKEN = re.compile(rf"(?<![\w.]){YEAR}(?:-?[qQ][1-4]|-\d{{2}}(?:-\d{{2}})?)?(?![\w])")
YEAR_RANGE = re.compile(rf"(?<![\w.])({YEAR})\s*[-–—]\s*({YEAR})(?![\w])")
YEAR_RANGE_WORDS = re.compile(rf"(?<!\w)с\s+({YEAR})\s+по\s+({YEAR})(?!\w)", re.IGNORECASE)
RANGE_YEARS_CAP = 50
# Explicit coordinated calendar quarters, not relative business-period anchors.
_QUARTERS = (
    r"перв(?:ом|ый|ого|ым)|i|1(?:-(?:й|м|ом|го|е))?",
    r"втор(?:ом|ой|ого|ым)|ii|2(?:-(?:й|м|ом|го|е))?",
    r"третий|треть(?:ем|его|им)|iii|3(?:-(?:й|м|ем|го|е))?",
    r"четв[её]рт(?:ом|ый|ого|ым)|iv|4(?:-(?:й|м|ом|го|е))?",
)
_QUARTER_ORDINAL = "(?:" + "|".join(_QUARTERS) + ")"
_QUARTER_SEP = r"(?:\s*,\s*|\s+(?:и|или)\s+|\s*,\s*(?:и|или)\s+)"
# Один квартал («третий квартал 2018 года») — тот же разбор, что у перечня: список из одного.
_QUARTER_LIST = re.compile(
    rf"(?<![\w–—-])(?P<list>{_QUARTER_ORDINAL}(?:{_QUARTER_SEP}{_QUARTER_ORDINAL}){{0,3}})"
    rf"\s+(?:квартал(?P<end>а|е|ах|ы|ов|ами|ам)?|кв\.?)\s+(?P<year>{YEAR})(?![\w–—-])",
    re.IGNORECASE,
)
_YEARLESS_QUARTER = re.compile(
    rf"(?<![\w.–—-])(?P<list>{_QUARTER_ORDINAL}(?:{_QUARTER_SEP}{_QUARTER_ORDINAL}){{0,3}})"
    r"\s+(?:квартал(?P<end>а|ов|е|ы|ах|ам|ами)?|кв\.?)(?![\w–—-])"
    r"|(?<![\w.])(?:q|кв\.?)\s*(?P<compact>[1-4])(?![\w/.–—-])",
    re.IGNORECASE,
)
_MONTHS = (
    r"январ(?:ь|я|ю|е|ём|ем)|янв\.?",
    r"феврал(?:ь|я|ю|е|ём|ем)|фев(?:р)?\.?",
    r"март(?:а|у|е|ом)?|мар\.?",
    r"апрел(?:ь|я|ю|е|ём|ем)|апр\.?",
    r"ма(?:й|я|ю|е|ем)",
    r"июн(?:ь|я|ю|е|ем)|июн\.?",
    r"июл(?:ь|я|ю|е|ем)|июл\.?",
    r"август(?:а|у|е|ом)?|авг\.?",
    r"сентябр(?:ь|я|ю|е|ём|ем)|сент?\.?",
    r"октябр(?:ь|я|ю|е|ём|ем)|окт\.?",
    r"ноябр(?:ь|я|ю|е|ём|ем)|ноя\.?",
    r"декабр(?:ь|я|ю|е|ём|ем)|дек\.?",
)
_MONTH_NAMES = tuple(re.compile(value, re.IGNORECASE) for value in _MONTHS)
_MONTH_TOKEN = "(?:" + "|".join(_MONTHS) + ")"
_MONTH_LIST = re.compile(
    rf"(?<![\w.–—-])(?P<day>(?:0?[1-9]|[12]\d|3[01])\s+)?"
    rf"(?P<list>{_MONTH_TOKEN}(?:{_QUARTER_SEP}{_MONTH_TOKEN}){{0,11}})"
    rf"(?![\w–—-])(?:\s+(?P<year>{YEAR})(?:-(?:го|му|м|ом|й))?(?![\w–—-]))?",
    re.IGNORECASE,
)
MONTH_NAMES = (
    "январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь",
    "октябрь", "ноябрь", "декабрь",
)
# Месяц и дата цифрами: «31.03.2023», «31.03.23», «03.2023», «2023.03», «2023M03».
_NUMERIC_MONTHS = tuple(
    re.compile(rf"(?<![\w.,/–—-]){form}(?![\w/–—-]|\.\d)", re.IGNORECASE)
    for form in (
        rf"(?P<day>0?[1-9]|[12]\d|3[01])(?P<sep>[./-])(?P<m>0?[1-9]|1[0-2])(?P=sep)(?P<y>{YEAR})",
        r"(?P<day>0[1-9]|[12]\d|3[01])(?P<sep>[./-])(?P<m>0[1-9]|1[0-2])(?P=sep)(?P<y>\d{2})",
        rf"(?P<m>0[1-9]|1[0-2])[./-](?P<y>{YEAR})",
        rf"(?P<y>{YEAR})[./](?P<m>0[1-9]|1[0-2])",
        rf"(?P<y>{YEAR})\s?[mм](?P<m>0?[1-9]|1[0-2])",
    )
)
_EXACT_MONTH = re.compile(rf"{YEAR}-(?:0[1-9]|1[0-2])(?:-\d{{2}})?")
_CONTEXT_YEAR = re.compile(rf"(?P<year>{YEAR})(?:Q[1-4]|H[12]|-(?:0[1-9]|1[0-2])(?:-\d{{2}})?)?",
                           re.IGNORECASE)
_QUARTER_NAMES = tuple(re.compile(value, re.IGNORECASE) for value in _QUARTERS)
# Полугодие календарного года — два квартала: первое — Q1 и Q2, второе — Q3 и Q4.
_HALF = re.compile(
    rf"(?<![\w–—-])(?P<half>перв(?:ое|ом|ого|ым)|втор(?:ое|ом|ого|ым)|[12](?:-(?:е|м|го))?)\s+"
    rf"полугоди(?:е|и|я|ю|ем)\s+(?P<year>{YEAR})(?![\w–—-])",
    re.IGNORECASE,
)
# Исключение: «без/кроме/не/за исключением» сразу перед названием доли года («без 3 квартала»,
# «кроме первого полугодия», «не первое полугодие»). «Без НДС за 3 квартал 2024» — не оно:
# слово после «без» не период, а предлог «за» открывает спрошенный период. Такая форма
# («без прибыли за первое полугодие») — исключение, только если период назван ещё где-то в
# вопросе (``_GAPPED``, проверка в ``exclusion_spans``).
_SUB_ANNUAL_NOUN = r"(?:полугоди\w*|квартал\w*)"
_ORD_WORD = r"(?:перв\w+|втор\w+|трет\w+|треть\w+|четв[её]рт\w+|\d(?:-\w+)?|i{1,3}|iv)"
_EXCLUDED = re.compile(
    rf"(?<!\w)без\s+(?:{_ORD_WORD}\s+)?"
    rf"{_SUB_ANNUAL_NOUN}(?:\s+{YEAR})?(?!\w)"
    rf"|(?<!\w)не\s+{_ORD_WORD}\s+{_SUB_ANNUAL_NOUN}(?:\s+{YEAR})?(?!\w)",
    re.IGNORECASE,
)
_GAPPED = re.compile(
    rf"(?<!\w)без\s+(?:[\w«»\"-]+\s+){{1,3}}?(?:за|в|на|по)\s+"
    rf"(?:{_ORD_WORD}\s+)?{_SUB_ANNUAL_NOUN}(?:\s+{YEAR})?(?!\w)",
    re.IGNORECASE,
)
# «На конец 2018 года», «в конце 2018»: последний период года на оси строки (ось решает какой).
_END_OF_YEAR = re.compile(
    rf"(?<!\w)(?:на\s+)?(?:конец|конце|конца)\s+(?P<year>{YEAR}(?:\s*(?:,|и|или)\s*{YEAR})*)"
    rf"(?:\s*(?:года|году|год|г\.?))?"
    rf"(?![\w–—-])",
    re.IGNORECASE,
)


# --- Единственное место, где описана запись периода ---
# Остальные правила (_QUARTER_LIST, _HALF, _END_OF_YEAR, _EXCLUDED, анкеры) читают нормализованный
# текст: «N квартал YYYY», «N полугодие YYYY», «на конец YYYY», «без …». Позиции периодов
# (``period_spans``, ``period_mentions``) считаются тем же разбором в смещениях ИСХОДНОГО текста:
# сырого разбора форм периода нигде больше нет. CLM получает слова человека, а не канон
# (``Canonical.restore``): заменённый текст нужен только правилам.
#
# Запись — грамматика, а не перечень: МАРКЕР доли года (``Q``, ``кв``, ``квартал*``; ``H``, ``П``,
# ``п/г``, ``полугод*``), НОМЕР (арабский, римский, порядковый с суффиксом или словом) и ГОД
# (четыре цифры, ``'YY``, ``YY`` вплотную к ``Q<n>``). Номер и год стоят с любой стороны от маркера,
# разделители — пробел, ``-``, ``/``, ``'``, ``.``, ``,``. Что в грамматику не попало, но стоит
# вплотную к году, ловит ``unrecognized_year_marker`` (страховка: не отдавать весь год молча).
_logger = logging.getLogger(__name__)
_YEAR_ENDING = r"(?:-(?:го|му|м|й|е|ом))?"
_YEAR_UNIT = r"(?:год(?:а|у|е|ом|ы|ов)?|гг?\.?)"
_YEAR_SUFFIX = re.compile(rf"(?<![\w.]){YEAR}{_YEAR_ENDING}(?![\w])", re.IGNORECASE)
_SEP = r"[\s\-/'’.,]*"
_SEPN = r"[\s\-/'’.]*"  # без запятой: «2026, 3 кв 2027» — два периода
_Y4 = rf"(?P<y4>{YEAR}){_YEAR_ENDING}(?!\d)"
# Год после номера: «2025», «'26»; ``YY`` без апострофа — только вплотную к «Q3» (отдельный шаблон).
_YEAR_AFTER = rf"(?:{_SEP}{_Y4}|\s*['’](?P<y2>\d{{2}})(?!\d))"
_WORD_ORDINAL = r"(?:перв|втор|трет|четв[её]рт)\w*"
_ORDINAL_END = r"(?:-?(?:й|го|м|е|ом|ый|ого|ым|ое|ая))?"
_NUM = {
    "quarter": rf"(?:(?:iv|iii|ii|i|[1-4]){_ORDINAL_END}|{_WORD_ORDINAL})",
    "half": rf"(?:[12]{_ORDINAL_END}|(?:перв|втор)\w*)",
}
_ABBR = {"quarter": r"(?:q|кв-л|кв\.?)", "half": r"(?:h|п/г|пг|п)"}
_NOUN = {
    "quarter": r"(?:q|кв-л|кв\.?|квартал(?:а|ов|е|ы|ах|ам|ами)?)",
    "half": r"(?:h|п/г|пг|п|полугоди\w*)",
}
_NOT_WORD = r"(?![\w/])"
_END_NUM = r"(?!\w)"
_DIRECT = {"quarter": "q", "half": "h"}


def _forms(kind: str) -> list[re.Pattern[str]]:
    num, abbr, noun = _NUM[kind], _ABBR[kind], _NOUN[kind]
    start = r"(?<![\w.])"
    patterns = [
        # «3кв. 2025», «1-й кв 2025», «второе п/г 2026», «1П 2024»: номер, маркер, год.
        rf"{start}(?P<n>{num}){_SEP}{abbr}{_NOT_WORD}{_YEAR_AFTER}",
        # «Q3 2025», «Q3-2026», «Q3/2026», «H1 2026», «кв.3 2025», «Q4'26».
        rf"{start}{abbr}{_SEP}(?P<n>{num}){_END_NUM}{_YEAR_AFTER}",
        # «1 квартал '25»: полное слово только с годом в апострофе (с четырьмя цифрами перечни
        # кварталов разбирает ``_QUARTER_LIST``).
        rf"{start}(?P<n>{num}){_SEP}{noun}{_NOT_WORD}\s*['’](?P<y2>\d{{2}})(?!\d)",
        # Год первым: «2026h1», «2026 H1», «2026-Q3», «2026 3 кв», «2026 второе полугодие».
        rf"{start}{_Y4}{_SEPN}{noun}{_SEPN}(?P<n>{num}){_END_NUM}",
        rf"{start}{_Y4}{_SEPN}(?P<n>{num}){_SEPN}{noun}{_NOT_WORD}",
    ]
    letter = _DIRECT[kind]
    # «3Q26», «Q3-26», «Q326»: YY только вплотную к «Q<n>».
    digit = r"[1-4]" if kind == "quarter" else r"[12]"
    patterns += [
        rf"{start}(?P<n>{digit}){letter}(?P<y2>\d{{2}})(?!\d)",
        rf"{start}{letter}(?P<n>{digit})[\-/'’.]?(?P<y2>\d{{2}})(?!\d)",
    ]
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_QUARTER_FORMS = _forms("quarter")
_HALF_FORMS = _forms("half")
_PERIOD_ID = re.compile(rf"{YEAR}q[1-4]", re.IGNORECASE)
_ROMAN_NUMBER = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_WORD_NUMBER = (("перв", 1), ("втор", 2), ("трет", 3), ("четв", 4))
# Конец года: «конец года 2027», «окончание 2027», «31.12.2026», «31 декабря 2026»,
# «2027 года на конец». Предлог «на» остаётся снаружи: канон «конец YYYY» читает ``_END_OF_YEAR``.
_YEAR_END_FORMS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"(?<!\w)(?:(?:на|в)\s+)?(?:конец|конце|конца|окончани\w+)\s+года\s+(?P<y>{YEAR})(?!\d)",
        rf"(?<!\w)(?:(?:на|в)\s+)?окончани\w+\s+(?P<y>{YEAR})(?!\d)",
        rf"(?<![\w.])(?:на\s+)?31\s*(?:[./]\s*12\s*[./]|\s+декабря\s+)\s*(?P<y>{YEAR})(?!\d)",
        rf"(?<![\w.])(?P<y>{YEAR})\s*(?:года|году|год|г\.?)?\s+на\s+конец(?!\w)",
        rf"(?<![\w.–—-])(?:на\s+)?(?P<y>{YEAR})-12-31(?![\w–—-])",
    )
]
_EXCLUSION_WORDS = re.compile(
    r"(?<!\w)(?:кроме|исключая|не\s+считая|за\s+исключением|за\s+вычетом|без\s+учёта|"
    r"без\s+учета)(?!\w)",
    re.IGNORECASE,
)



# Те же маркеры и номера, что в календарной грамматике, после оператора
# исключения. Предмет после «без» (например, «НДС») не является периодом.
_EXCLUDED_QUARTER = re.compile(
    rf"(?:{_EXCLUSION_WORDS.pattern}|(?<!\w)(?:без|не)(?!\w))\s+"
    rf"(?:(?:{YEAR})?Q[1-4](?!\w)"
    rf"|{_NUM['quarter']}\s*{_NOUN['quarter']}(?!\w)"
    rf"|{_NOUN['quarter']}\s*{_NUM['quarter']}(?!\w))"
    rf"(?:\s+{YEAR}{_YEAR_ENDING}(?!\w))?",
    re.IGNORECASE,
)

@dataclass(frozen=True)
class Mention:
    """Упоминание периода в исходном тексте: смещения, канонический ключ и замена для правил.

    Ключ: ``2025Q3``, ``2026H1``, ``2027-end`` (конец года), ``2029`` (год с суффиксом),
    ``excl`` (слово исключения: «кроме», «за вычетом»).
    """

    start: int
    end: int
    key: str
    kind: str
    canon: str


def _year_of(match: re.Match[str]) -> str:
    y4, y2 = match.groupdict().get("y4"), match.groupdict().get("y2")
    return y4 or f"20{y2}"


def _number_of(raw: str) -> int:
    word = raw.casefold()
    if word.rstrip("-").isdigit() or word[:1].isdigit():
        return int(word[0])
    for stem, number in _WORD_NUMBER:
        if word.startswith(stem):
            return number
    return _ROMAN_NUMBER[re.match(r"[ivx]+", word)[0]]  # type: ignore[index]


def _numeric_months(text: str) -> list[Mention]:
    """Месяцы и даты цифрами. Канон — месяц словами с годом: дальше работает общий разбор месяца."""
    found: list[Mention] = []
    for pattern in _NUMERIC_MONTHS:
        for m in pattern.finditer(text):
            if any(item.start < m.end() and m.start() < item.end for item in found):
                continue
            year, month = f"20{m['y']}"[-4:], int(m["m"])
            day = int(m.groupdict().get("day") or 0)
            key = f"{year}-{month:02}" + (f"-{day:02}" if day else "")
            if (month, day) == (12, 31):
                found.append(Mention(*m.span(), f"{year}-end", "year_end", f"конец {year}"))
            else:
                found.append(Mention(*m.span(), key, "month", _month_canon(key)))
    return found


def _month_canon(key: str) -> str:
    """«2023-03» и последний день месяца — «март 2023»; другой день остаётся ключом даты."""
    year, month, *day = (int(part) for part in key.split("-"))
    if day and day[0] != calendar.monthrange(year, month)[1]:
        return key
    return f"{MONTH_NAMES[month - 1]} {year}"


def _raw_mentions(text: str) -> list[Mention]:
    found: list[Mention] = []

    def add(match: re.Match[str], key: str, kind: str, canon: str) -> None:
        found.append(Mention(match.start(), match.end(), key, kind, canon))

    for m in _YEAR_SUFFIX.finditer(text):
        core = re.match(YEAR, m.group(0))
        if core and len(m.group(0)) > len(core.group(0)):
            add(m, core.group(0), "year", core.group(0))
    for pattern in _YEAR_END_FORMS:
        for m in pattern.finditer(text):
            add(m, f"{m['y']}-end", "year_end", f"на конец {m['y']}")
    # «на конец 2018 и 2019 года»: канон тот же, но отрезок нужен целиком (одно упоминание).
    for m in _END_OF_YEAR.finditer(text):
        first = re.search(YEAR, m["year"])[0]  # type: ignore[index]
        add(m, f"{first}-end", "year_end", m.group(0))
    for kind, forms in (("quarter", _QUARTER_FORMS), ("half", _HALF_FORMS)):
        for pattern in forms:
            for m in pattern.finditer(text):
                if _PERIOD_ID.fullmatch(m.group(0)):
                    continue  # «2023Q3» — ключ периода оси, его читает PERIOD_TOKEN
                number = _number_of(m["n"])
                year = _year_of(m)
                word = "квартал" if kind == "quarter" else "полугодие"
                letter = "Q" if kind == "quarter" else "H"
                add(m, f"{year}{letter}{number}", kind, f"{number} {word} {year}")
    for m in _EXCLUSION_WORDS.finditer(text):
        add(m, "excl", "exclusion", "без")
    found.extend(_numeric_months(text))
    for m in _MONTH_LIST.finditer(text):
        keys = [m["year"] + suffix for suffix in _month_suffixes(m)] if m["year"] else []
        if keys:
            names = [_month_canon(key) for key in keys]
            canon = " и ".join([*(name.split()[0] for name in names[:-1]), names[-1]])
            add(m, keys[0], "month", canon)
    return found


def period_mentions(text: str) -> list[Mention]:
    """Упоминания периода в тексте, без пересечений, в порядке текста (смещения исходника).

    Пересечение решает самое раннее и самое длинное: «Q3 2025-го» — один квартал, а не квартал
    и год с суффиксом.
    """
    kept: list[Mention] = []
    dropped = 0
    for item in sorted(_raw_mentions(text), key=lambda m: (m.start, m.start - m.end)):
        if not kept or item.start >= kept[-1].end:
            kept.append(item)
        else:
            dropped += 1
    if dropped:
        _logger.info("period mentions overlap dropped count=%d kept=%d", dropped, len(kept))
    return kept


# Страховка грамматики: рядом с годом стоит маркер доли года или конца года, а упоминание не
# разобрано. Отдать весь год молча нельзя: ответ назвал бы не тот период.
_MARKER = re.compile(
    r"(?<![a-zа-яё])(?:(?P<quarter>q|кв|квартал(?:а|ов|е|ы|ах|ам|ами)?)"
    r"|(?P<half>h|п/г|пг|полугоди\w*|[12]п)"
    r"|(?P<year_end>конец|конце|конца|окончани\w+|31\.12|декабр\w*))(?![a-zа-яё])",
    re.IGNORECASE,
)
_TOKEN = r"[\w'’/.\-]*"
_CALENDAR_YEAR_AT = re.compile(rf"(?<!\d){YEAR}(?!\d)")


def subannual_grain_named(text: str) -> bool:
    """Маркер квартала или полугодия в положительной части просит не годовое зерно."""
    return any(match.lastgroup in {"quarter", "half"} for match in _MARKER.finditer(text))


def unrecognized_year_marker(text: str) -> str:
    """Вид маркера (``quarter`` / ``half`` / ``year_end``) рядом с годом, который грамматика не
    разобрала; пусто — такого нет. ``text`` — вопрос, из которого уже убраны разобранные
    упоминания (затёрты пробелами): всё, что осталось у года, — незнакомая запись."""
    for year in _CALENDAR_YEAR_AT.finditer(text):
        left = len(re.search(rf"{_TOKEN}$", text[: year.start()])[0])  # type: ignore[index]
        right = len(re.match(_TOKEN, text[year.end():])[0])  # type: ignore[index]
        glued = text[year.start() - left : year.end() + right]
        before = text[: year.start() - left].rstrip(" \t([«\"")
        after = text[year.end() + right :].lstrip(" \t)]»\"")
        if re.fullmatch(rf"{YEAR}(?:-?q[1-4]|-\d{{2}})", glued.rstrip("."), re.IGNORECASE):
            continue  # ключ периода («2023Q3», «2023-03»): его разбирает PERIOD_TOKEN
        near = [glued, re.search(rf"{_TOKEN}$", before)[0], re.match(_TOKEN, after)[0]]  # type: ignore[index]
        if re.search(r"конц?[ае]|окончани", before[-24:], re.IGNORECASE):
            near.append("конец")
        before_tokens = before.split()
        after_tokens = after.split()
        # Токен по другую сторону маркера от года: у «3 квартала 2025» это «3».
        neighbours = {
            0: [],
            1: before_tokens[-2:-1],
            2: after_tokens[1:2],
        }
        for index, piece in enumerate(near):
            found = _MARKER.search(piece)
            if not found:
                continue
            kind = str(found.lastgroup)
            if kind != "year_end" and index and not _has_value(piece, neighbours[index]):
                continue  # маркер без значения — зерно или измерение ответа, не запись периода
            return kind
    return ""


_VALUE_TOKEN = re.compile(
    r"\d[\w-]*|(?:iv|iii|ii|i)(?:-\w+)?|(?:перв|втор|трет|четв[её]рт)\w*", re.IGNORECASE
)


def _has_value(piece: str, others: list[str]) -> bool:
    """Есть ли у маркера доли года значение: число, римская цифра или порядковое слово
    в самом токене («Q3», «3кв.») или в соседнем с маркером токене."""
    marker = _MARKER.search(piece)
    rest = piece[: marker.start()] + piece[marker.end() :] if marker else piece
    if re.search(r"\d", rest):
        return True
    tokens = [rest, *others]
    return any(_VALUE_TOKEN.fullmatch(token.strip("()«»\"',.")) for token in tokens)


@dataclass(frozen=True)
class Canonical:
    """Текст с формами периода в каноне и карта обратно к исходнику."""

    source: str
    text: str
    # (начало в каноне, конец в каноне, начало в исходнике, конец в исходнике, заменён ли отрезок)
    pieces: tuple[tuple[int, int, int, int, bool], ...]

    def origin(self, start: int, end: int) -> tuple[int, int]:
        """Отрезок канона -> отрезок исходника (заменённый отрезок берётся целиком)."""
        first = last = None
        for c_start, c_end, o_start, o_end, replaced in self.pieces:
            if c_end <= start or c_start >= end:
                continue
            lo = o_start if replaced else o_start + max(start - c_start, 0)
            hi = o_end if replaced else o_start + min(end, c_end) - c_start
            first = lo if first is None else min(first, lo)
            last = hi if last is None else max(last, hi)
        if first is None or last is None:
            _logger.warning("period origin missed start=%d end=%d", start, end)
            return (start, end)
        return (first, last)

    def restore(self, edited: str) -> str:
        """Слова человека вместо канона: ``edited`` — канонический текст после затираний.

        Нетронутый заменённый отрезок возвращается как написан («кроме», а не «без»); затёртый
        остаётся пробелами. Правила видят канон, CLM — исходные слова.
        """
        out: list[str] = []
        for c_start, c_end, o_start, o_end, replaced in self.pieces:
            piece = edited[c_start:c_end]
            if not replaced:
                out.append(piece)
            elif piece == self.text[c_start:c_end]:
                out.append(self.source[o_start:o_end])
            else:
                out.append(" " * (o_end - o_start))
        return "".join(out)


def canonicalize(text: str) -> Canonical:
    """Формы записи периода в канон: «N квартал YYYY», «N полугодие YYYY», «конец YYYY»,
    «YYYY» без падежного суффикса, «без» перед исключением.

    Долю года меняем, только если рядом назван год: «3 квартала», «H1» без года — не период
    календаря. Подписи и имена файлов к этому моменту уже затёрты вызывающим.
    """
    parts: list[str] = []
    pieces: list[tuple[int, int, int, int, bool]] = []
    cursor = out = 0

    def keep(end: int) -> None:
        nonlocal cursor, out
        if end > cursor:
            parts.append(text[cursor:end])
            pieces.append((out, out + end - cursor, cursor, end, False))
            out += end - cursor
            cursor = end

    for item in period_mentions(text):
        keep(item.start)
        parts.append(item.canon)
        pieces.append((out, out + len(item.canon), item.start, item.end, True))
        out += len(item.canon)
        cursor = item.end
    keep(len(text))
    return Canonical(text, "".join(parts), tuple(pieces))


def canonical_period_text(text: str) -> str:
    return canonicalize(text).text


_COUNT_PREPOSITION = re.compile(r"(?<!\w)(?:за|в\s+течение|на\s+протяжении)\s+$", re.IGNORECASE)


def _is_quarter_count(match: re.Match[str]) -> bool:
    """«за 2 квартала 2025» — количество («за два квартала»), а не второй квартал. Номер без
    предлога («выручка 3 квартала 2025») — родительный падеж, третий квартал. Количество с годом
    не угадываем: период остаётся неразобранным, ответ уточняет (``unrecognized_year_marker``)."""
    return bool(
        match["end"] in ("а", "ов")
        and re.fullmatch(r"\d+", match["list"])
        and _COUNT_PREPOSITION.search(match.string[: match.start()])
    )


def _list_ordinals(text: str, forms: tuple[re.Pattern[str], ...]) -> list[int]:
    return [
        number
        for item in re.split(_QUARTER_SEP, text, flags=re.IGNORECASE)
        for number, name in enumerate(forms, 1)
        if name.fullmatch(item)
    ]


def _quarter_keys(match: re.Match[str]) -> list[str]:
    return [f"{match['year']}Q{number}" for number in _list_ordinals(match["list"], _QUARTER_NAMES)]


def _month_suffixes(match: re.Match[str]) -> list[str]:
    months = _list_ordinals(match["list"], _MONTH_NAMES)
    if match["day"]:
        # A day is not an alias for the entire month.
        if len(months) != 1:
            return []
        day = int(match["day"])
        last_day = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[months[0] - 1]
        if day > last_day:
            return []
        return [f"-{months[0]:02}-{day:02}"]
    return [f"-{number:02}" for number in months]


def normalize_quarter_lists(text: str) -> tuple[str, list[str]]:
    """Replace explicit quarter lists sharing a calendar year with period keys."""
    keys: list[str] = []

    def replace(match: re.Match[str]) -> str:
        if _is_quarter_count(match):
            return match.group(0)
        quarters = _quarter_keys(match)
        keys.extend(quarters)
        return ", ".join(quarters)

    def replace_half(match: re.Match[str]) -> str:
        first = match["half"].casefold().startswith(("перв", "1"))
        quarters = [f"{match['year']}Q{number}" for number in ((1, 2) if first else (3, 4))]
        keys.extend(quarters)
        return ", ".join(quarters)

    text = _HALF.sub(replace_half, _QUARTER_LIST.sub(replace, text))
    return text, list(dict.fromkeys(keys))


def exclusion_spans(text: str) -> list[tuple[int, int]]:
    """Отрезки исключений: прямая форма всегда, форма «без X за период» — если период назван и
    вне её (иначе это спрошенный период, а «без X» — уточнение предмета)."""
    spans = [m.span() for pattern in (_EXCLUDED, _EXCLUDED_QUARTER)
             for m in pattern.finditer(text)]
    for match in _GAPPED.finditer(text):
        rest = text[: match.start()] + " " * (match.end() - match.start()) + text[match.end():]
        if _CALENDAR_YEAR.search(rest) or _QUARTER_LIST.search(rest):
            spans.append(match.span())
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged



# Привязка исключения делается к уже подтверждённому годовому окну.
# Именованное ограничение на показатель («без дофинансирования») не год.
_EXCLUDE_YEAR_PREFIX = rf"(?:{_EXCLUSION_WORDS.pattern}|(?<!\w)(?:без|не)(?!\w))\s+"
_EXCLUDE_YEAR_ENDING = r"(?:\s+(?:год\w*|г\.(?!\w)))?"
_EXCLUDE_ORDINAL = r"(?P<ordinal>[\w-]+(?:\s+и\s+[\w-]+)*)\s+(?:год\w*|лет)(?!\w)"
# Список берётся целиком («кроме 2032 и первого года»): часть списка, которую не разобрали,
# делает исключение неприменимым, а не теряется.
_ANNUAL_EXCLUSION = re.compile(
    rf"{_EXCLUDE_YEAR_PREFIX}(?:(?P<ordinal>[\w-]+(?:\s*(?:,|\s+и)\s+[\w-]+)*)\s+(?:год\w*|лет)(?!\w)"
    rf"|(?P<year>{YEAR}(?![\w/.-])(?:\s*(?:,|\s+и)\s+{YEAR}(?![\w/.-]))*){_EXCLUDE_YEAR_ENDING})",
    re.IGNORECASE,
)
_EXCLUDE_LIST_YEAR = rf"{YEAR}(?![\w/-]|\.\d)"
_EXCLUDE_YEAR_ITEM = (
    rf"(?:{YEAR_RANGE_WORDS.pattern}|{YEAR_RANGE.pattern}|{_EXCLUDE_LIST_YEAR})"
)
# Тот же оператор исключения; перечень полных лет не становится положительной частью запроса.
_ANNUAL_EXCLUSION_GROUPS = re.compile(
    rf"{_EXCLUDE_YEAR_PREFIX}(?:(?P<year>{_EXCLUDE_YEAR_ITEM}"
    rf"(?:{_QUARTER_SEP}{_EXCLUDE_YEAR_ITEM})*){_EXCLUDE_YEAR_ENDING}|{_EXCLUDE_ORDINAL})",
    re.IGNORECASE,
)
# Исключение периода, которое точные формы выше не взяли («без первых двух лет», «не включая Q3»):
# предлог между ними значит, что исключают не период («без субсидий за 2021»).
# Год после существительного («без НДС 2023») - год показателя, после прилагательного - исключённый.
_EXCLUSION_LEFT = re.compile(
    rf"(?:{_EXCLUSION_WORDS.pattern}|(?<!\w)(?:без|не\s+\w+[ая]я)(?!\w))\s+(?:"
    rf"(?:(?!(?:за|в|во|с|со|по|на|к|и|{YEAR})\s)[\w-]+\s+){{0,3}}"
    r"(?:год\w*|лет|квартал\w*|месяц\w*|полугоди\w*)"
    rf"|(?:[\w-]+(?:[ыои]й|[ое]го|[ыи]х)\s+)?(?:{YEAR}|[QH][1-4]))(?!\w)",
    re.IGNORECASE,
)
_EXCLUDE_YEAR_TAIL = re.compile(
    rf"\s*(?:по\s+{YEAR}|[-–—]\s*{YEAR}|{_QUARTER_SEP}(?:{YEAR}|{_QUARTER_ORDINAL}"
    rf"\s+(?:квартал\w*|полугоди\w*)))",
    re.IGNORECASE,
)


def annual_exclusion_scope(
    text: str, *, grouped_years: bool = False,
) -> tuple[str, tuple[str, ...], bool]:
    """Положительные даты, годовые исключения и неразрешимая или более мелкая часть."""
    masked = _period_input(text)
    for quote in re.finditer(r'"[^"]*"|«[^»]*»', masked):
        masked = _blanked(masked, *quote.span())
    conflict = bool(exclusion_spans(masked))
    positive = text
    selectors = []
    pattern = _ANNUAL_EXCLUSION_GROUPS if grouped_years else _ANNUAL_EXCLUSION
    for match in list(pattern.finditer(masked)):
        positive = _blanked(positive, *match.span())
        if match["year"]:
            if grouped_years:
                _, invalid = year_ranges(match["year"])
                conflict |= bool(
                    invalid
                    or re.search(r"(?<!\w)или(?!\w)", match["year"], re.IGNORECASE)
                    or _EXCLUDE_YEAR_TAIL.match(masked, match.end())
                )
                selectors.extend(item["year"] for item in calendar_years_in_question(match["year"]))
            else:
                selectors.extend(re.split(r"\s*,\s*|\s+и\s+", match["year"].casefold()))
                # «Кроме 2032 и первого» без слова «год»: хвост списка не разобран - не применяем.
                if re.match(
                    r"\s*(?:,|\s+и)\s+[\w-]+(?:ого|его|ый|ий|ой)(?!\w)", masked[match.end():],
                    re.IGNORECASE,
                ):
                    _logger.warning("annual exclusion tail unparsed")
                    conflict = True
        else:
            selectors.extend(re.split(r"\s*,\s*|\s+и\s+", match["ordinal"].casefold()))
        masked = _blanked(masked, *match.span())
    conflict |= bool(_EXCLUSION_LEFT.search(masked))
    return positive, tuple(selectors), conflict


def allowed_annual_keys(keys: list[str], selectors: tuple[str, ...]) -> list[str] | None:
    """Результат не расширяет исходное окно; неизвестное или пустое окно не публикуется."""
    dropped: set[str] = set()
    for selector in selectors:
        if re.fullmatch(YEAR, selector):
            if selector not in keys:
                return None
            dropped.add(selector)
            continue
        if selector.startswith("последн"):
            index = len(keys) - 1
        elif numeric := re.fullmatch(r"([1-9]\d?)" + _ORDINAL_END, selector):
            index = int(numeric[1]) - 1
        elif re.fullmatch(_NUM["quarter"], selector, re.IGNORECASE):
            index = _number_of(selector) - 1
        else:
            return None
        if not 0 <= index < len(keys):
            return None
        dropped.add(keys[index])
    return [key for key in keys if key not in dropped] or None

def blank_quarter_lists(text: str) -> str:
    """Текст без перечней кварталов и полугодий года (длина та же): их ключи уже взяты."""
    for pattern in (_QUARTER_LIST, _HALF):
        for match in pattern.finditer(text):
            if pattern is _QUARTER_LIST and _is_quarter_count(match):
                continue  # количество («за 2 квартала 2025») не разобрано: его ловит страховка
            text = _blanked(text, match.start(), match.end())
    return text


def part_of_year_named(text: str) -> bool:
    """Рядом с годом названы квартал, полугодие или месяц без года: спрошен не весь год.

    Итог за все двенадцать месяцев на такой вопрос - не ответ. Исключения («кроме Q3») ловит
    ``exclusion_spans``: ``period_question`` убирает их из текста раньше.
    «4 кварталов» и «за 4 квартала» - количество, день месяца - дата на конец периода.
    """
    quarters = any(
        not _is_quarter_count(match)
        and not (match["end"] == "ов" and re.fullmatch(r"\d+", match["list"]))
        for match in _YEARLESS_QUARTER.finditer(text)
    )
    return (
        quarters or any(not match["day"] for match in _MONTH_LIST.finditer(text))
        or bool(re.search(r"(?<!\w)(?:полугоди\w*|h[12](?!\w))", text, re.IGNORECASE))
    )


def excluded_phrases(text: str) -> list[str]:
    """Исключения из периода («без 3 квартала», «кроме первого полугодия»): их доли не спрошены."""
    return [text[start:end] for start, end in exclusion_spans(text)]


def blank_excluded(text: str) -> str:
    """Текст без исключений: отрицательное уточнение не второй период (длина текста та же)."""
    for start, end in exclusion_spans(text):
        text = _blanked(text, start, end)
    return text


def end_of_year_spans(text: str) -> list[tuple[int, int, str]]:
    """«На конец 2018 года», «на конец 2018 и 2019 года»: ``(начало, конец, год)``, по записи на
    каждый год оборота."""
    return [
        (m.start(), m.end(), year)
        for m in _END_OF_YEAR.finditer(text)
        for year in re.findall(YEAR, m["year"])
    ]


def blank_end_of_year(text: str) -> str:
    """Текст без оборотов «на конец N года»: период в них решает ось, а не год целиком."""
    for start, end, _year in end_of_year_spans(text):
        text = _blanked(text, start, end)  # повторное затирание того же отрезка безвредно
    return text


def year_keys(year: str, keys: list[str]) -> list[str]:
    """Периоды оси в календарном году: ``2018``, ``2018Q3``, ``2018-03``, ``2018-03-31``."""
    return [key for key in keys if re.match(rf"{year}(?!\d)", key)]


def _blanked(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


# Границы интервала, а не синонимы показателей: у Q3 и YTD одна дата конца.
_YEAR_TO_QUARTER = re.compile(
    rf"(?<!\w)с\s+начала\s+(?:(?P<year>{YEAR})(?:\s+года)?|года)\s+"
    rf"(?:по|к|до)\s+кон(?:ец|цу|ца)\s+(?P<quarter>{_NUM['quarter']})\s+"
    rf"(?:квартал(?:а)?|кв\.?)(?!\w)(?:\s+(?P<end_year>{YEAR})(?!\w))?",
    re.IGNORECASE,
)
_QUARTER_END = re.compile(r"(?<!\w)(?:(?:на\s+)?кон(?:ец|це)|к\s+концу)\s*$", re.IGNORECASE)


_QUARTER_SERIES = re.compile(
    rf"(?<![\w.])(?:по\s+кварталам|поквартально)\s+(?:за\s+)?(?P<year>{YEAR})"
    r"(?:\s+года|\s*г\.)?(?![\w./])",
    re.IGNORECASE,
)


def expand_quarter_series(text: str) -> str:
    """Распознанная разбивка одного года запрашивает четыре ключа, не итог FY."""
    masked = _period_input(text)
    for quoted in re.finditer(r'"[^"]*"|«[^»]*»|\'[^\']*\'', masked):
        masked = _blanked(masked, *quoted.span())
    markers = list(_QUARTER_SERIES.finditer(masked))
    if len(markers) != 1 or exclusion_spans(masked):
        return text
    match = markers[0]
    spans = period_spans(masked)
    if len(spans) != 1 or not match.start() <= spans[0][1] < match.end():
        return text
    if spans[0][0] != match["year"]:
        return text
    keys = ", ".join(f"{match['year']}Q{q}" for q in range(1, 5))
    return f"{text[:match.start()]}{keys}{text[match.end():]}"


def quarter_window(text: str) -> tuple[str, tuple[str, ...]] | None:
    """Одно календарное окно; несколько самостоятельных периодов не объединяем."""
    text = _period_input(text)
    if exclusion_spans(text):
        return None
    windows = list(_YEAR_TO_QUARTER.finditer(text))
    if windows:
        if len(windows) != 1:
            return None
        m = windows[0]
        first, last = m["year"], m["end_year"]
        if not (first or last) or (first and last and first != last) or period_spans(
            _blanked(text, *m.span())
        ):
            return None
        return "ytd", (f"{first or last}Q{_number_of(m['quarter'])}",)
    halves = list(_HALF.finditer(text))
    if halves:
        if len(halves) != 1 or period_spans(_blanked(text, *halves[0].span())):
            return None
        match = halves[0]
        quarters = (1, 2) if match["half"].casefold().startswith(("перв", "1")) else (3, 4)
        return "half", tuple(f"{match['year']}Q{q}" for q in quarters)
    mentions = period_spans(text)
    if len(mentions) != 1:
        return None
    token, start, end = mentions[0]
    formal = re.fullmatch(rf"({YEAR})([QH])([1-4])", token, re.IGNORECASE)
    if formal is None:
        local = [m for m in period_mentions(text[start:end]) if m.kind in {"quarter", "half"}]
        if len(local) != 1:
            return None
        formal = re.fullmatch(rf"({YEAR})([QH])([1-4])", local[0].key)
    if formal is None:
        return None
    year, kind, ordinal = formal.groups()
    if kind.upper() == "H" and ordinal in {"1", "2"}:
        quarters = (1, 2) if ordinal == "1" else (3, 4)
        return "half", tuple(f"{year}Q{q}" for q in quarters)
    if kind.upper() == "Q":
        return ("point" if _QUARTER_END.search(text[:start]) else "quarter",
                (f"{year}Q{ordinal}",))
    return None


# Интервал координат книги не принадлежит календарю. Оба конца резервируем
# вместе, ещё до канонизации YY и поиска самостоятельных четырёхзначных лет.
_COORDINATE_UNIT = (
    r"(?:строк(?:а|и|е|у|ах|ам|ами)?|столб(?:ец|ц(?:а|ы|ах|ов|ам|ами))"
    r"|колон(?:ка|ки|ок|ках|кам|ками)|лист(?:а|ы|ах|ов|ам|ами)?)"
)
_COORDINATE_OWNER = re.compile(rf"(?<!\w){_COORDINATE_UNIT}(?!\w)\s*(?:№\s*)?", re.IGNORECASE)
_COORDINATE_TAIL = re.compile(rf"\s+{_COORDINATE_UNIT}(?!\w)", re.IGNORECASE)
_YEAR_TAIL = re.compile(rf"\s*{_YEAR_UNIT}(?!\w)", re.IGNORECASE)


def _period_input(text: str) -> str:
    for match in _EXCEL_NAME.finditer(text):
        text = _blanked(text, match.start(), match.end())
    for start, end in threshold_spans(text):
        text = _blanked(text, start, end)
    owned = {m.end() for m in _COORDINATE_OWNER.finditer(text)}
    full_years = [m.span() for m in PERIOD_TOKEN.finditer(text) if re.fullmatch(YEAR, m[0])]
    for pattern in (*_SHORT_RANGES, _BARE_SHORT_DASH):
        for interval in pattern.finditer(text):
            start, end = interval.span()
            if _YEAR_TAIL.match(text, end):
                continue
            coordinate = start in owned or _COORDINATE_TAIL.match(text, end)
            ambiguous = (
                len(interval["first"]) == len(interval["last"]) == 2
                and any(right <= start or end <= left for left, right in full_years)
            )
            if coordinate or ambiguous:
                text = _blanked(text, start, end)
                _logger.info("calendar range skipped reason=%s",
                             "coordinate_owner" if coordinate else "full_year_elsewhere")
    return text



# YY допускается только внутри календарной записи, а не как свободное число.
_SHORT_BOUND = r"(?![\w/%]|\.\d)"
_SHORT_SUFFIX = r"(?:-?(?:го|му|м|й|е|ом|г)|\s+г\.?)"
_SHORT_YEAR = r"(?P<short>\d{2})"
_SHORT_MODIFIERS = tuple(
    re.compile(form, re.IGNORECASE)
    for form in (
        rf"(?<![\w.!])(?P<mark>['’]){_SHORT_YEAR}{_SHORT_BOUND}",
        rf"(?<!\w)(?:в|за|на|к|с|по)\s+{_SHORT_YEAR}(?P<ending>{_SHORT_SUFFIX}){_SHORT_BOUND}",
        rf"(?<!\w)(?:конец|конце|начала|начало|квартал(?:ам|ах|ов)|полугоди(?:ям|ях))"
        rf"\s+{_SHORT_YEAR}(?P<ending>{_SHORT_SUFFIX}){_SHORT_BOUND}",
        rf"(?<![\w.!]){_SHORT_YEAR}(?P<ending>\s+г\.)(?![\w/%]|\.\d)",
        rf"(?<![\w.!]){_NUM['quarter']}\s*-?\s*(?:кв\.?|квартал(?:е|а)?)\s*"
        rf"(?P<glued>{_SHORT_YEAR}){_SHORT_BOUND}",
        rf"(?<![\w.!]){_NUM['half']}\s*-?\s*(?:п/г|полугоди(?:е|и|я))\s*"
        rf"(?P<glued>{_SHORT_YEAR}){_SHORT_BOUND}",
        rf"(?<![\w.!]){_MONTH_TOKEN}\s+{_SHORT_YEAR}{_SHORT_BOUND}",
    )
)
_SHORT_RANGES = (
    re.compile(
        rf"(?<!\w)с\s+(?P<first>{YEAR}|\d{{2}})\s+по\s+(?P<last>{YEAR}|\d{{2}}){_SHORT_BOUND}",
        re.IGNORECASE,
    ),
    re.compile(rf"(?<![\w./])(?P<first>{YEAR})(?:\s*[–—]\s*|\s+-\s+)(?P<last>\d{{2}}){_SHORT_BOUND}"),
    re.compile(rf"(?<![\w./])(?P<first>\d{{2}})(?:\s*[–—]\s*|\s+-\s+)(?P<last>{YEAR}){_SHORT_BOUND}"),
)



_BARE_SHORT_DASH = re.compile(
    rf"(?<![\w./])(?P<first>\d{{2}})\s*[-–—]\s*(?P<last>\d{{2}}){_SHORT_BOUND}",
)


# После подтверждённой годовой формы суффикс можно координировать без повторного предлога.
# Непомеченное двузначное число здесь не год.
_SHORT_YEAR_TAIL = re.compile(
    rf"(?:\s*,\s*|\s+(?:и|или)\s+){_SHORT_YEAR}(?P<ending>{_SHORT_SUFFIX})"
    rf"{_SHORT_BOUND}(?!\s*%)", re.IGNORECASE,
)
_FULL_YEAR_LIST_HEAD = re.compile(
    rf"(?<!\w)(?:в|за|на|к|с|по)\s+{YEAR}{_YEAR_ENDING}(?![\w./%])", re.IGNORECASE,
)


_SHORT_YEAR_FOLLOWING_WORD = re.compile(r"\s+(?P<word>[^\W\d_]+)", re.IGNORECASE)
_SHORT_YEAR_CONNECTOR = re.compile(
    r"(?:г(?:од(?:а|у|ом|е|ы|ов|ам|ами|ах)?)?|и|или|либо|по|к|с)", re.IGNORECASE,
)


def _ordinal_year_boundary(
    text: str, end: int, ending: str, decisions: dict[tuple[int, str], bool],
) -> bool:
    """Общий маркер или определяемое слово после списка относится ко всему списку."""
    chain: list[tuple[int, str]] = []
    while (slot := (end, ending)) not in decisions:
        chain.append(slot)
        if ending.strip().casefold().rstrip(".") == "г":
            result = True
            break
        following_number = _SHORT_YEAR_TAIL.match(text, end)
        if following_number:
            end, ending = following_number.end("ending"), following_number["ending"]
            continue
        following_word = _SHORT_YEAR_FOLLOWING_WORD.match(text, end)
        result = not following_word or bool(_SHORT_YEAR_CONNECTOR.fullmatch(following_word["word"]))
        break
    else:
        result = decisions[slot]
    decisions.update(dict.fromkeys(chain, result))
    if not result:
        _logger.info("short calendar candidate rejected reason=ordinal_word")
    return result


def short_year_spans(text: str) -> list[tuple[int, int, str, str]]:
    """Начало, конец и цифры короткого года; последний элемент — разделитель."""
    masked = _period_input(text)
    found: dict[tuple[int, int], tuple[str, str]] = {}
    annual_ends = {match.end() for match in _FULL_YEAR_LIST_HEAD.finditer(masked)}
    ordinal_boundaries: dict[tuple[int, str], bool] = {}
    reserved: list[tuple[int, int]] = []
    for pattern in (*_SHORT_RANGES, _BARE_SHORT_DASH):
        for match in pattern.finditer(masked):
            if pattern is _BARE_SHORT_DASH and not _YEAR_TAIL.match(masked, match.end()):
                continue
            reserved.append(match.span())
            for group in ("first", "last"):
                if len(match[group]) == 2:
                    found[match.span(group)] = (match[group], "")
    for pattern in _SHORT_MODIFIERS:
        for match in pattern.finditer(masked):
            start, end = match.span("short")
            if any(a <= start < b for a, b in reserved):
                continue
            groups = match.groupdict()
            if groups.get("mark"):
                start = match.start("mark")
            if groups.get("ending"):
                end = match.end("ending")
                if not _ordinal_year_boundary(masked, end, groups["ending"], ordinal_boundaries):
                    continue
                annual_ends.add(end)
            sep = " " if groups.get("glued") and text[start - 1].isalpha() else ""
            found[(start, end)] = (match["short"], sep)
    for tail in sorted(annual_ends):
        while (match := _SHORT_YEAR_TAIL.match(masked, tail)) is not None:
            start, end = match.start("short"), match.end("ending")
            if not _ordinal_year_boundary(masked, end, match["ending"], ordinal_boundaries):
                break
            found[(start, end)] = (match["short"], "")
            tail = end
    return [(start, end, year, sep) for (start, end), (year, sep) in sorted(found.items())]


def bind_short_years(
    text: str, axes: list[dict[str, Any]], *, masked: str | None = None,
) -> str | None:
    """Без записи возвращает исходник; при неподтверждённом веке — None."""
    spans = short_year_spans(text if masked is None else masked)
    if not spans:
        return text
    centuries = {
        match["year"][:2]
        for axis in axes
        for period in (axis.get("periods") or ())
        if (match := _CONTEXT_YEAR.fullmatch(str(period.get("period_key") or "")))
    }
    if len(centuries) != 1:
        _logger.info("short calendar unresolved reason=century span_count=%d centuries=%d",
                     len(spans), len(centuries))
        return None
    century = next(iter(centuries))
    for start, end, year, sep in reversed(spans):
        text = f"{text[:start]}{sep}{century}{year}{text[end:]}"
    _logger.info("short calendar bound span_count=%d", len(spans))
    return text



# «Только» непосредственно относится к формальному перечню периодов, не к показателю.
_PERIOD_FOCUS = re.compile(r"(?<!\w)только\s+(?:(?:за|в)\s+)?", re.IGNORECASE)
_FOCUS_LINK = re.compile(
    rf"(?:\s*{_YEAR_UNIT})?[\s,;:(\[–—-]*(?:но\s+)?", re.IGNORECASE,
)
_FOCUS_LIST = re.compile(r"\s*(?:,\s*(?:и\s+)?|и\s+)", re.IGNORECASE)


def narrow_period_focus(text: str) -> str:
    """Отделить год-контекст от явно ограниченного перечня его кварталов."""
    masked = _period_input(text)
    for quote in re.finditer(r'"[^"]*"|«[^»]*»', masked):
        masked = _blanked(masked, *quote.span())
    markers = list(_PERIOD_FOCUS.finditer(masked))
    spans = period_spans(masked)
    if len(markers) != 1 or len(spans) < 2:
        return text
    focus = markers[0]
    (year, start, end), *limited = spans
    if not re.fullmatch(YEAR, year) or not _FOCUS_LINK.fullmatch(masked[end:focus.start()]):
        return text
    if focus.end() != limited[0][1]:
        return text
    previous = None
    for key, left, right in limited:
        formal = re.fullmatch(rf"{year}Q[1-4]", key, re.IGNORECASE)
        if formal is None and not any(
            mention.kind == "quarter" and mention.key.startswith(year)
            for mention in period_mentions(masked[left:right])
        ):
            return text
        if previous is not None and left != previous[0] and not _FOCUS_LIST.fullmatch(
            masked[previous[1]:left]
        ):
            return text
        previous = (left, right)
    prefix = re.search(r"(?<!\w)(?:за|в)\s+$", masked[:start], re.IGNORECASE)
    _logger.info("period focus resolved context=year grain=quarter count=%d", len(limited))
    return _blanked(text, prefix.start() if prefix else start, focus.start())

def period_spans(folded: str) -> list[tuple[str, int, int]]:
    """Годы, кварталы и диапазоны лет в тексте: ``(текст, начало, конец)`` в порядке текста.

    ``folded`` — вопрос, приведённый вызывающим к одному регистру; имена файлов Excel в нём
    не периоды (год в имени книги). Диапазон — одно значение, год внутри него отдельным не
    считается. Те же регулярные выражения, что у периодов метрики (``graph._periods_in_question``).
    """
    text = _period_input(folded)
    found: list[tuple[str, int, int]] = []
    for pattern in (YEAR_RANGE, YEAR_RANGE_WORDS):
        for match in pattern.finditer(text):
            found.append((match.group(0), match.start(), match.end()))
            text = _blanked(text, match.start(), match.end())
    # Общий перечень кварталов читается до отдельных упоминаний: соседний год
    # не может стать самостоятельным годовым периодом.
    for match in _QUARTER_LIST.finditer(text):
        keys = [match.group(0)] if _is_quarter_count(match) else _quarter_keys(match)
        found.extend((key, match.start(), match.end()) for key in keys)
        text = _blanked(text, match.start(), match.end())
    # Формы записи («Q3 2025», «3кв. 2026», «H1 2026», «на 31.12.2026») — один период с местом в
    # исходном тексте; год внутри него отдельным не считается.
    for mention in period_mentions(text):
        if mention.kind in ("quarter", "half", "year_end"):
            found.append((text[mention.start:mention.end], mention.start, mention.end))
            text = _blanked(text, mention.start, mention.end)
    for match in _MONTH_LIST.finditer(text):
        if match["year"]:
            found.extend(
                (match["year"] + suffix, *match.span()) for suffix in _month_suffixes(match)
            )
            text = _blanked(text, *match.span())
    for mention in _numeric_months(text):
        found.append((mention.key, mention.start, mention.end))
        text = _blanked(text, mention.start, mention.end)
    tokens = list(PERIOD_TOKEN.finditer(text))
    for match in tokens:
        token = match.group(0)
        if re.fullmatch(YEAR, token):
            # Проверяем маркер именно этого года, не соседних явных периодов.
            around = text
            for other in tokens:
                if other is not match:
                    around = _blanked(around, other.start(), other.end())
            if unrecognized_year_marker(around):
                continue
        found.append((token, match.start(), match.end()))
    return sorted(found, key=lambda item: item[1])



_YEAR_UNIT = r"(?:год(?:а|у|е|ом|ы|ов)?|гг?\.?)"
_COMPARISON_NOUN = r"(?:сравнени|сопоставлени)"
_COMPARISON_LINK = (
    rf"(?:по\s+{_COMPARISON_NOUN}ю|в\s+{_COMPARISON_NOUN}и)\s+со?"
    r"|по\s+отношению\s+к|относительно|против"
)
# Слово сравнения между периодами есть, а роли не разобраны: порядок дат их не заменяет.
_COMPARISON_MARK = re.compile(
    rf"(?<!\w)(?:{_COMPARISON_NOUN}\w*|отношени\w*|относительно|против|минус|чем|к|от)(?!\w)",
    re.IGNORECASE,
)


def period_pair_role(text: str, spans: list[tuple[str, int, int]]) -> str:
    """Роль первого члена: источник перехода, сравниваемый период, простой перечень (``listed``)
    или сравнение, стороны которого не разобраны (``unclear``)."""
    if len(spans) != 2 or spans[0][2] > spans[1][1]:
        return "listed"
    first, start, end = spans[0]
    unit = rf"{_YEAR_ENDING}(?:\s*{_YEAR_UNIT})?" if re.fullmatch(YEAR, first) else ""
    bridge = text[end:spans[1][1]]
    if not (link := re.fullmatch(
        rf"{unit}\s+(?P<direction>к|на|до|со?|от|(?P<reference>{_COMPARISON_LINK}))\s+",
        bridge, re.I,
    )):
        # «за 2022 и прибыль от продаж за 2023» - перечень двух предметов, а не сравнение.
        unread = _COMPARISON_MARK.search(bridge) and not re.search(r"(?<!\w)и(?!\w)", bridge, re.I)
        return "unclear" if unread else "listed"
    prefix = re.search(r"(?<!\w)(со?|от|к)\s*$", text[:start], re.I)
    side = prefix[1].casefold() if prefix else ""
    relation = link["direction"].casefold()
    if side in {"с", "со", "от"}:
        return "base" if relation in {"к", "на", "до"} else "listed"
    if side == "к":
        return "compared" if relation in {"с", "со", "от"} else "listed"
    return "compared" if relation == "к" or link["reference"] else "listed"


def compared_pair(
    text: str, spans: list[tuple[str, int, int]],
) -> tuple[str, list[tuple[str, int, int]]]:
    """Роль и два периода, между которыми в вопросе стоит сравнение, сколько бы их ни было рядом.

    Сравнения нет - ``listed`` и все периоды как есть. Сравнений несколько и они расходятся -
    ``unclear`` без пары: какое из них относится к строке, по порядку слов не видно.
    """
    found = {
        (role, pair[0][0], pair[1][0]): list(pair)
        for pair in pairwise(spans) if (role := period_pair_role(text, list(pair))) != "listed"
    }
    if not found:
        return "listed", spans
    if len(found) > 1:
        return "unclear", []
    (role, _, _), pair = next(iter(found.items()))
    return role, pair


def period_pair_order(role: str, keys: list[str]) -> list[str]:
    """Роли применимы только к двум различным привязанным ключам."""
    if len(keys) != 2 or keys[0] == keys[1]:
        return []
    if role == "base":
        return keys
    if role == "compared":
        return keys[::-1]
    if role == "unclear":
        return []
    shapes = [
        re.fullmatch(rf"({YEAR})(?:-?([QH])[1-4]|(-\d{{2}})(-\d{{2}})?)?", key, re.I)
        for key in keys
    ]
    first, second = shapes
    if first is None or second is None:
        return []
    # Разное зерно внутри одного года не задаёт строгого порядка.
    if first[1] == second[1] and (
        (first[2] or "").upper(), bool(first[3]), bool(first[4])
    ) != ((second[2] or "").upper(), bool(second[3]), bool(second[4])):
        return []
    stamps = [tuple(map(int, re.findall(r"\d+", key))) for key in keys]
    if stamps[0] == stamps[1]:
        return []
    return keys if stamps[0] < stamps[1] else keys[::-1]


def _subyear_candidates(
    text: str, confirmed_periods: Iterable[str],
) -> list[tuple[str, int, int]] | None:
    parsed = period_spans(text)
    explicit = [value for value, _, _ in parsed]
    remaining = _period_input(text)
    for _, start, end in parsed:
        remaining = _blanked(remaining, start, end)
    unknown: list[tuple[str, int, int]] = []
    for match in _MONTH_LIST.finditer(remaining):
        suffixes = _month_suffixes(match)
        if not suffixes or match["year"]:
            return []
        unknown.extend((suffix, *match.span()) for suffix in suffixes)
    for match in _YEARLESS_QUARTER.finditer(remaining):
        if _is_quarter_count(match) or re.match(
            r"\s+(?:после|до|от начала|с (?:начала|момента))(?!\w)",
            remaining[match.end():], re.IGNORECASE,
        ):
            return []
        numbers = ([int(match["compact"])] if match["compact"] else
                   _list_ordinals(match["list"], _QUARTER_NAMES))
        unknown.extend((f"Q{number}", *match.span()) for number in numbers)
    if not unknown:
        canonical = [
            (value, start, end) for value, start, end in parsed
            if len(value) > 4 and _CONTEXT_YEAR.fullmatch(value)
        ]
        return canonical if canonical and len(canonical) == len(explicit) else None
    if explicit:
        return []
    years = {
        match["year"]
        for value in confirmed_periods
        if (match := _CONTEXT_YEAR.fullmatch(value))
    }
    if len(years) != 1:
        return []
    year = years.pop()
    return sorted(((year + suffix, start, end) for suffix, start, end in unknown),
                  key=lambda item: item[1])


def resolve_subyear_periods(
    text: str, confirmed_periods: Iterable[str] = (),
) -> tuple[str, ...] | None:
    """Bind formal subannual mentions; None means absent and () means clarify.

    Only previously confirmed keys can supply a missing year. An explicit local
    year wins; separately scoped dated and undated mentions are not mixed.
    """
    parsed = _subyear_candidates(text, confirmed_periods)
    return tuple(dict.fromkeys(value for value, _, _ in parsed)) if parsed is not None else None


def rewrite_subyear_periods(text: str, confirmed_periods: Iterable[str] = ()) -> str:
    """Pin recognized subannual mentions in place, preserving everything else."""
    parsed = _subyear_candidates(text, confirmed_periods)
    if not parsed:
        return text
    by_span: dict[tuple[int, int], list[str]] = {}
    for value, start, end in parsed:
        by_span.setdefault((start, end), []).append(value)
    for (start, end), values in sorted(by_span.items(), reverse=True):
        text = text[:start] + ", ".join(dict.fromkeys(values)) + text[end:]
    return text


def question_with_periods(question: str, values: list[str]) -> str:
    """Вопрос, в котором периоды заменены на ``values``: период одной части вопроса.

    Все периоды вопроса (годы, кварталы, диапазоны) убираются, остаются слова; значения части
    дописываются в конец («… за 2026, 2030»). Разбор периодов дальше идёт тем же кодом, что у
    обычного вопроса.
    """
    # Имена файлов и числа порогов не трогаем: год в них не период.
    text = question
    for _value, start, end in period_spans(question):
        text = _blanked(text, start, end)
    text = " ".join(text.split())
    if not values:
        return text
    joined = ", ".join(values)
    # Предлог перед периодом остался в тексте («остаток за на 31.12.2026»): второй «за» не нужен.
    # «на конец 2027» несёт свой предлог: «за» перед ним не нужен.
    own = re.match(r"(?:на|в)\s", joined, re.IGNORECASE) or re.search(r"(?<!\w)за$", text)
    return f"{text} {joined}" if own else f"{text} за {joined}"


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
    months = [value for value, _, _ in period_spans(question) if _EXACT_MONTH.fullmatch(value)]
    if months:
        keys = [*named, *[{"period_key": value} for value in months]]
        return [{"period_key": key} for key in dict.fromkeys(item["period_key"] for item in keys)]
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
        if len(unique) > 1 and set(spec) == {"year"}:
            # Год на оси с долями года: все его периоды (не декабрь и не последний квартал).
            chosen.extend(str(period["period_key"]) for period in unique)
            continue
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
    # Год на квартальной или месячной оси — все её периоды этого года, а не один из них.
    if year_keys(year, [str(period.get("period_key"))]):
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
