"""Доказательство ответа кодом: части вопроса, числа, слова направления, внутренние имена.

Всё здесь работает по результатам инструментов этого хода и по тексту ответа. Смысл вопроса
код не разбирает: части и их вид называет модель, код проверяет цитату и наличие результата.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations, permutations
from typing import Any

from finance_context_agent.analyst.series import Series

# --- части вопроса -----------------------------------------------------------------------------

OFF_TOPIC = "not_about_book"
NEEDS = (
    "value", "dynamics", "calculation", "reconcile", "audit", "depends_on", "affects",
    "ranking", "conclusion", "explain", "not_in_book", OFF_TOPIC,
)  # fmt: skip


@dataclass
class Part:
    number: int
    quote: str
    need: str
    results: tuple[str, ...] = ()
    missing: str = ""
    closed: bool = False
    code: str = ""  # названная проверка: результат обязан содержать этот код


def fold(text: str) -> str:
    return " ".join(str(text).casefold().replace("ё", "е").split())


@dataclass
class Plan:
    parts: list[Part] = field(default_factory=list)

    def add(self, question: str, raw: Any) -> list[str]:
        """Пополнить план; вернуть, что отклонено и почему. Убрать часть нельзя."""
        whole, rejected = fold(question), []
        for item in raw if isinstance(raw, list) else []:
            quote = str(item.get("quote") or "").strip() if isinstance(item, dict) else ""
            need = item.get("need") if isinstance(item, dict) else None
            if need not in NEEDS:
                rejected.append(f"«{quote[:80]}»: need вне списка")
            elif not quote or fold(quote) not in whole:
                rejected.append(f"«{quote[:80]}»: такой цитаты в вопросе нет дословно")
            elif not any(fold(p.quote) == fold(quote) and p.need == need for p in self.parts):
                code = str(item.get("code") or "").strip().upper()
                self.parts.append(Part(len(self.parts) + 1, quote, need, code=code))
        return rejected

    def uncovered(self, question: str) -> str:
        """Слова вопроса вне всех цитат: часть это или нет, решает модель."""
        whole = fold(question)
        covered = [False] * len(whole)
        for part in self.parts:
            quote = fold(part.quote)
            start = whole.find(quote)
            while start >= 0 and quote:
                covered[start : start + len(quote)] = [True] * len(quote)
                start = whole.find(quote, start + 1)
        return " ".join(
            m.group() for m in re.finditer(r"\w+", whole) if not all(covered[m.start() : m.end()])
        )

    def off_topic_only(self) -> bool:
        return bool(self.parts) and all(p.need == OFF_TOPIC for p in self.parts)


def _fits(need: str, record: Any) -> bool:
    """Подходит ли результат инструмента под вид части."""
    tool, args, payload = record.tool, record.args, record.payload
    # Форма ответа у инструментов разная: у обзора ``rows`` - число строк, а не список.
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    stats = bool(tool == "read_rows" and rows) or (tool == "calc" and "stats" in payload)
    changes = tool == "rank_rows" and str(args.get("by", "")).startswith("change")
    if need == "value":
        return tool in ("read_rows", "calc", "rank_rows", "trace", "check", "audit") or bool(
            tool in ("find_rows", "book_overview") and (rows or payload.get("sheets"))
        )
    if need == "dynamics":
        return stats or changes
    if need == "calculation":
        return tool in ("calc", "read_rows") and (tool == "calc" or bool(rows)) or changes
    if need == "reconcile":
        # Две названные величины сверяют и расчётом: в выражении два разных ряда.
        used = payload.get("inputs") if tool == "calc" else None
        return tool in ("check", "audit") or len({u["ref"] for u in (used or {}).values()}) >= 2
    if need == "audit":
        return tool == "audit"
    if need == "depends_on":
        return tool == "trace" and args.get("direction") == "inputs"
    if need == "affects":
        return tool == "trace" and args.get("direction") == "used_by"
    if need == "ranking":
        return tool == "rank_rows"
    if need == "not_in_book":
        return tool in ("find_rows", "book_overview", "rank_rows", "read_rows")
    return need == "conclusion"


def fitting(need: str, records: Mapping[str, Any], code: str = "") -> list[str]:
    """Имена результатов, которыми часть такого вида доказывается."""
    return [
        name for name, record in records.items()
        if _fits(need, record) and _has_code(record, need, code)
    ]  # fmt: skip


def _has_code(record: Any, need: str, code: str) -> bool:
    if need != "reconcile" or not code or record.tool not in ("check", "audit"):
        return True
    payload = record.payload
    codes = [c.get("code") for c in payload.get("checks") or []]
    return code in [*codes, *(payload.get("passed") or []), *(payload.get("passed_partly") or {})]


def close(plan: Plan, records: Mapping[str, Any], old: set[str], claims: Any) -> list[Part]:
    """Отметить закрытые части; вернуть незакрытые.

    ``claims`` - то, что назвала модель; ``None`` - назвать было нечем (ответ без инструментов),
    тогда годится любой результат нужного вида. ``old`` - что закрывает ``t0`` старого пути.
    """
    named: dict[int, dict] = {}
    for item in claims if isinstance(claims, list) else []:
        if isinstance(item, dict) and isinstance(item.get("part"), int):
            named[item["part"]] = item
    for part in plan.parts:
        claim = named.get(part.number, {})
        given = claim.get("results")
        part.results = tuple(str(r) for r in given) if isinstance(given, list) else ()
        part.missing = str(claim.get("missing") or "").strip()[:300]
        ids = part.results if claims is not None else (*records, "t0")
        # Аудит - про всю книгу: чужого быть не может, имя результата модель могла перепутать.
        audited = part.need == "audit" and any(
            r.tool == "audit" and (r.payload.get("checks") or r.payload.get("passed"))
            for r in records.values()
        )
        part.closed = not claim.get("unanswered") and (
            audited or part.need in ("explain", OFF_TOPIC) or any(
                (name == "t0" and part.need in old)
                or (
                    name in records
                    and _fits(part.need, records[name])
                    and _has_code(records[name], part.need, part.code)
                )
                for name in ids
            )
        )
    return [part for part in plan.parts if not part.closed]


# --- внутренние слова --------------------------------------------------------------------------

_INTERNAL = re.compile(
    r"(?<![\w!])(?:[rt]\d{1,6}(?:\.\w+)*)(?!\w)"
    r"|(?<!\w)(?:find_rows|read_rows|rank_rows|book_overview|not_in_book|not_about_book)(?!\w)"
    r"|(?<![\w!])(?:[A-Z]{2,}(?:_[A-Z]{2,})+)(?![\w!])"
)


def without_names(text: str, names: Iterable[str]) -> str:
    """Убрать подписи и имена листов книги: цифры и латиница в них - не числа и не коды."""
    for name in sorted({n for n in names if n and re.search(r"[\d_]", n)}, key=len, reverse=True):
        text = text.replace(name, " ")
    return text


def internal_words(text: str, names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(_INTERNAL.findall(without_names(text, names))))


def drop_internal(text: str) -> str:
    return re.sub(r"\s*[\(\[]\s*[\(\[]?\s*\)|\s+(?=[.,;:])", "", _INTERNAL.sub("", text))


# --- числа -------------------------------------------------------------------------------------

_SPACES = " \u00a0\u202f"
_NUMBER = re.compile(
    rf"(?<![\w.,])[-−–]?(?P<int>\d{{1,3}}(?:[{_SPACES}]\d{{3}})+(?!\d)|\d+)(?:[.,](?P<frac>\d+))?"
    r"(?:\s*(?P<unit>%|п\.\s?п\.|процент\w*|тыс(?:яч\w*)?\b\.?|млн\b\.?|миллион\w*"
    r"|млрд\b\.?|миллиард\w*|трлн\b\.?|триллион\w*))?",
    re.IGNORECASE,
)
_CELLS = re.compile(
    r"(?:'[^'\n]+'|[\w.]+)!\$?[A-Z]{1,3}\$?\d+(?:\s?(?::|\.\.)\s?\$?[A-Z]{1,3}\$?\d+)?"
)
_ORDINAL = re.compile(r"(?m)^\s*\d{1,2}[.)](?=\s)")
_YEAR = re.compile(r"(?<![\d.,])(?:19|20)\d\d(?![\d]|[.,]\d)")
_FULL_YEAR = r"(?:19|20)\d\d"
# Периоды текста: дата, квартал в обе стороны записи, голый год.
_PERIOD = re.compile(
    rf"(?<![\w.,])(?:(?P<day>\d{{1,2}})\.(?P<month>\d{{1,2}})\.(?P<y1>{_FULL_YEAR})"
    rf"|(?P<y2>{_FULL_YEAR})-(?P<m2>\d\d)(?:-(?P<d2>\d\d))?"
    rf"|(?P<q3>[1-4]|IV|I{{1,3}})(?:-?[йм])?\s*(?:кв\.|кв\b|квартал\w*)\s*(?P<y3>{_FULL_YEAR})"
    rf"|(?P<y4>{_FULL_YEAR})\s?Q(?P<q4>[1-4])|Q(?P<q5>[1-4])\s?(?P<y5>{_FULL_YEAR})"
    rf"|(?P<y6>{_FULL_YEAR})(?![.,]?\d)"
    rf"(?!\s*(?:%|п\.|тыс|млн|миллион|млрд|миллиард|трлн))"
    # Квартал без года - того года, что назван перед ним.
    rf"|Q(?P<q6>[1-4])(?!\s?\d))(?!\w)"
)
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4}
_MONEY_WORD = r"(?:\s*(?:руб|долл|евро|RUB|USD|EUR|₽|\$)[\w.]*)?"
_YEAR_WORD = r"(?:\s*(?:год[уа]?|г\.))?"
# Связь периода и числа по соседству, по убыванию силы.
_PERIOD_THEN = re.compile(rf"{_YEAR_WORD}\s*(?:[-−–—:=]|\()\s*")
_THEN_PERIOD = re.compile(rf"{_MONEY_WORD}\s*(?:\(\s*|(?<!\w)(?:в|за|на)\s+)")
_PERIOD_SPACE = re.compile(rf"{_YEAR_WORD}\s*")
_RANGE = re.compile(r"\s*[-−–—]\s*")
# Слова после числа, при которых это количество, которое посчитал код.
_COUNTED = re.compile(
    r"\s*(?:-\S+\s*)?(?:лет\b|год|квартал|период|месяц|строк|провер|лист|стат|позиц|пункт|из\b)"
)
_PART_OF_YEAR = re.compile(r"\s*-?(?:й|м|го)?\s*(?:кв\b|квартал|полугод)")
_DAY = re.compile(
    r"\s*(?:январ|феврал|марта|апрел|мая\b|июн|июл|август|сентябр|октябр|ноябр|декабр)"
)


def _multiplier(unit: str) -> tuple[str, Decimal]:
    unit = unit.casefold()
    if unit.startswith(("%", "п", "процент")):
        return "percent", Decimal(1)
    for stem, power in (("тыс", 3), ("млн", 6), ("милли", 6), ("млрд", 9), ("трлн", 12)):
        if unit.startswith(stem):
            return "scale", Decimal(10) ** (9 if stem == "милли" and "ард" in unit else power)
    if unit.startswith("трил"):
        return "scale", Decimal(10) ** 12
    return "", Decimal(1)


@dataclass(frozen=True)
class Number:
    text: str
    value: Decimal
    places: int
    unit: str  # "" | percent | scale
    factor: Decimal
    negative: bool
    after: str
    start: int = 0
    end: int = 0


def numbers(text: str) -> list[Number]:
    found = []
    for m in _NUMBER.finditer(text):
        digits = re.sub(rf"[{_SPACES}]", "", m["int"])
        value = Decimal(f"{digits}.{m['frac']}" if m["frac"] else digits)
        unit, factor = _multiplier(m["unit"] or "")
        found.append(
            Number(
                m.group().strip(), value, len(m["frac"] or ""), unit, factor,
                m.group()[0] in "-−–", text[m.end() : m.end() + 20], m.start(), m.end(),
            )
        )  # fmt: skip
    return found


def _year(key: str) -> str:
    # Ключ ряда проверки бывает с приставкой: «Перенос/2018».
    found = re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", key or "")
    return found.group() if found else ""


def _equals(candidate: Decimal, number: Number) -> bool:
    """Округление значения до знаков, что написаны; половину принимаем в обе стороны."""
    return abs(abs(candidate) - number.value) <= Decimal(5).scaleb(-number.places - 1)


def matches(number: Number, item: Mapping[str, Any]) -> bool:
    """Доказывает ли значение из результата это число с учётом масштаба и процентов."""
    value, scale, kind = item["value"], item.get("scale"), item.get("kind")
    # Знак разности - договорённость («первое минус второе»): сверяем величину.
    if number.negative and value > 0 and not item.get("difference"):
        return False
    if number.unit == "percent":
        if item.get("percent") or kind == "percent":
            return _equals(value, number)
        if kind in ("money", "price"):
            return False
        return _equals(value * 100, number) or (kind != "rate" and _equals(value, number))
    if number.unit == "scale":
        return scale is not None and _equals(value * scale / number.factor, number)
    return _equals(value, number) or (scale is not None and scale > 1 and
                                      _equals(value * scale, number))  # fmt: skip


_SCALE_STEPS = (Decimal(1), Decimal(1000), Decimal(10) ** 6, Decimal(10) ** 9)
_OPERANDS = 10


def unlabelled(number: Number, item: Mapping[str, Any]) -> list[Decimal]:
    """Множители, с которыми значение строки без подписанной единицы даёт это число."""
    value = item["value"]
    if (
        number.unit != "scale"
        or item.get("scale") is not None
        or item.get("percent")
        or item.get("kind") in ("rate", "ratio")
        or (number.negative and value > 0)
    ):
        return []
    return [m for m in _SCALE_STEPS if _equals(value * m / number.factor, number)]


# --- периоды в тексте --------------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    year: str
    quarter: int | None = None
    date: str = ""


def _key_period(key: str) -> Period | None:
    """Период ключа ряда: «2020», «2020Q4», «2020-12-31», «Перенос/2018»."""
    if not (year := _year(key)):
        return None
    if day := re.search(r"(?:19|20)\d\d-(\d\d)-(\d\d)", key):
        return Period(year, (int(day[1]) + 2) // 3, day.group())
    quarter = re.search(r"Q([1-4])", key)
    return Period(year, int(quarter[1]) if quarter else None)


def _text_period(m: re.Match) -> Period:
    if m["y1"]:
        month = int(m["month"])
        return Period(m["y1"], (month + 2) // 3, f"{m['y1']}-{month:02}-{int(m['day']):02}")
    if m["y2"]:
        day = f"{m['y2']}-{m['m2']}-{m['d2']}" if m["d2"] else ""
        return Period(m["y2"], (int(m["m2"]) + 2) // 3, day)
    if m["y3"]:
        return Period(m["y3"], _ROMAN.get(m["q3"]) or int(m["q3"]))
    if m["y4"] or m["y5"]:
        return Period(m["y4"] or m["y5"], int(m["q4"] or m["q5"]))
    return Period(m["y6"])


def _same_period(said: Period, key: str) -> bool:
    have = _key_period(key)
    if have is None:
        return True
    if have.year != said.year:
        return False
    if said.date:
        if have.date:
            return have.date == said.date
        # Годовой остаток - это и «на 31 декабря».
        return have.quarter == said.quarter or (
            have.quarter is None and said.date.endswith("-12-31")
        )
    return said.quarter is None or have.quarter == said.quarter


def _mark_periods(text: str, years: set[str]) -> tuple[str, list[tuple[int, int, Period]]]:
    """Периоды заменить метками без цифр; вернуть, где какая стоит."""
    out, marks, last, size = [], [], 0, 0
    for m in _PERIOD.finditer(text):
        # Голое четырёхзначное число - год, только если такой год есть в книге или вопросе.
        if m["y6"] and m["y6"] not in years:
            continue
        if m["q6"] and not marks:
            continue
        period = Period(marks[-1][2].year, int(m["q6"])) if m["q6"] else _text_period(m)
        head = text[last : m.start()]
        mark = "{" + "p" * (len(marks) % 3 + 1) + "}"
        marks.append((size + len(head), size + len(head) + len(mark), period))
        out += [head, mark]
        size += len(head) + len(mark)
        last = m.end()
    return "".join(out) + text[last:], marks


def _bind(clean: str, marks: list, found: list[Number]) -> dict[int, Period]:
    """Какое число с каким периодом стоит рядом: один период - одному числу."""
    pairs = []
    for i, (start, end, period) in enumerate(marks):
        ranged = i and _RANGE.fullmatch(clean[marks[i - 1][1] : start])
        for j, n in enumerate(found):
            if end <= n.start:
                gap = clean[end : n.start]
                if _PERIOD_THEN.fullmatch(gap) and not ranged:
                    pairs.append((0, i, j, period))
                elif _PERIOD_SPACE.fullmatch(gap) and not ranged:
                    pairs.append((2, i, j, period))
            elif n.end <= start and _THEN_PERIOD.fullmatch(clean[n.end : start]):
                pairs.append((1, i, j, period))
    bound: dict[int, Period] = {}
    taken: set[int] = set()
    for _, i, j, period in sorted(pairs, key=lambda p: p[:3]):
        if i not in taken and j not in bound:
            taken.add(i)
            bound[j] = period
    return bound


# Окно периода: ``(с, по)``; у одного периода края совпадают, ``None`` - открытый край.
Window = tuple[Period | None, Period | None]
_SPAN = re.compile(
    r"(?:\s*(?:год\w*|г\.))?\s*(?:(?P<dash>[-−–—])|(?<!\w)(?:по|до)(?!\w))\s*"
)
_SINCE = re.compile(r"(?<!\w)(?:начиная с|после|с)\s+$", re.IGNORECASE)
_UNTIL = re.compile(r"(?<!\w)до\s+$", re.IGNORECASE)


def _windows(clean: str, marks: list) -> list[tuple[int, int, Window]]:
    """Периоды предложения с местом в тексте: «2019–2021», «с 2025», «до 2030» - отрезки."""
    found, at = [], 0
    while at < len(marks):
        start, end, period = marks[at]
        head = clean[:start]
        if at + 1 < len(marks):
            link = _SPAN.fullmatch(clean[end : marks[at + 1][0]])
            if link and (link["dash"] or _SINCE.search(head)):
                found.append((start, marks[at + 1][1], (period, marks[at + 1][2])))
                at += 2
                continue
        if _SINCE.search(head):
            found.append((start, end, (period, None)))
        elif _UNTIL.search(head):
            found.append((start, end, (None, period)))
        else:
            found.append((start, end, (period, period)))
        at += 1
    return found


def _within(window: Window, key: str) -> bool:
    low, high = window
    if low is not None and low == high:
        return _same_period(low, key)
    have = _key_period(key)
    if have is None:
        return True
    point = (int(have.year), have.quarter)
    # Год перед отрезком - остаток, с которого он начинается.
    if low and point[0] < int(low.year) - 1:
        return False
    if low and point[0] == int(low.year) and (point[1] or 4) < (low.quarter or 1):
        return False
    return not (high and (point[0], point[1] or 1) > (int(high.year), high.quarter or 4))


# Число, с которым сравнивают («с 88 до 131», «против 88», «чем 88»): его период не тот, что назван.
_REFERENCE = re.compile(r"(?<!\w)(?:с|со|от|против|чем)\s+$", re.IGNORECASE)


_ARROW = re.compile(r"\s*(?:→|➝|->)\s*$|^\s*[\w.%]{0,5}\s*(?:→|➝|->)")


def _assign(
    found: list, data: list[int], bound: dict[int, Period], windows: list
) -> dict[int, Window]:
    """Период числа: стоящий рядом, иначе единственный в предложении, иначе пары по порядку
    («в 2019 и 2021 - 500 и 900»). Периодов несколько и пары не складываются - периода у числа
    нет: годится любой названный. «Ближайший по тексту» резал верные числа."""
    given = {at: (period, period) for at, period in bound.items()}
    free = [at for at in data if at not in given]
    left = [w for w in windows if w[2] not in given.values()] or windows
    if not windows:
        return given
    if len(left) >= 2 and len(left) == len(free):
        given.update({at: w[2] for at, w in zip(free, left, strict=True)})
    elif len(windows) == 1:
        given.update({at: windows[0][2] for at in free})
    return given


# --- арифметика доказанных чисел ----------------------------------------------------------------


@dataclass(frozen=True)
class Operand:
    """Доказанное число: как написано и по полному значению, в основных единицах."""

    percent: bool
    written: Decimal
    full: Decimal
    negative: bool
    factor: Decimal
    item: Mapping[str, Any]
    at: int = 0  # место в предложении


def _operand(n: Number, item: Mapping[str, Any], multiplier: Decimal | None) -> Operand:
    value = abs(item["value"])
    scale = item.get("scale") or multiplier or Decimal(1)
    if n.unit == "percent":
        full = value * 100 if _equals(item["value"] * 100, n) else value
    elif n.unit == "scale":
        full = value * scale
    else:
        full = value if _equals(value, n) else value * scale
    return Operand(
        n.unit == "percent", n.value * n.factor, full, n.negative or item["value"] < 0,
        n.factor, item, n.start,
    )  # fmt: skip


def _digits(n: Number) -> int:
    return len(str(n.value).replace(".", "").lstrip("0"))


def _derived(n: Number, pool: list[Operand], own: int) -> tuple[Operand, ...]:
    """Из каких доказанных чисел это число получено: сумма, разность, доля или отношение."""
    percent = n.unit == "percent"
    same = [o for o in pool if o.percent == percent]
    money = [o for o in pool if not o.percent]
    if percent:
        # Долю считают из двух соседних чисел: перебор всех пар пропускает случайный процент.
        here = sorted(
            (o for o in pool[:own] if not o.percent), key=lambda o: abs(o.at - n.start)
        )
        money = [*here, *(o for o in pool[own:] if not o.percent)][:2]

    def fits(value: Decimal, used: tuple[Operand, ...], additive: bool) -> bool:
        factor = n.factor
        if additive and not n.unit:
            # «тыс.» написано у слагаемых, а у итога нет: итог в тех же единицах.
            shared = {o.factor for o in used}
            if len(shared) == 1 and _equals(value / shared.pop(), n):
                return True
        return _equals(value / factor if n.unit == "scale" else value, n)

    for side in ("written", "full"):
        for size in (2, 3, 4):
            for used in combinations(same, size):
                if n.negative and not all(o.negative for o in used):
                    continue
                if fits(sum(getattr(o, side) for o in used), used, True):
                    return used
        for used in combinations(same, 2):
            if fits(abs(getattr(used[0], side) - getattr(used[1], side)), used, True):
                return used
        if n.unit == "scale":
            continue
        for used in [*permutations(money, 2), *([] if percent else permutations(same, 2))]:
            top, bottom = (getattr(o, side) for o in used)
            if not bottom or (n.negative and used[0].negative == used[1].negative):
                continue
            if fits(top / bottom * (100 if percent else 1), used, False):
                return used
    return ()


@dataclass
class Facts:
    """Чем можно доказать число этого хода."""

    evidence: list[Mapping[str, Any]]
    question: str
    years: set[str]
    counts: set[int]
    names: set[str]
    series: list[Series] = field(default_factory=list)  # прочитанные ряды
    # Числа, с которыми в этом ходе вызывали инструменты: порог, множитель сценария.
    premises: set[Decimal] = field(default_factory=set)
    # Строки книги целиком за числами этого хода и прошлых: что стоит в другом периоде.
    rows: list[Series] = field(default_factory=list)
    finer: set[str] = field(default_factory=set)  # у строки есть и ряд с периодом длиннее

    def support(
        self, sentence: str, *, scale: Decimal | None = None, near: Iterable[str] = (),
        before: str = "", doubts: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], list[Mapping[str, Any]]]:
        """Ошибочные числа предложения и значения, которые доказали остальные.

        Исхода три. Доказано - значение того же периода или выводится из доказанных. Ошибка -
        числа нет нигде, или оно стоит у названной строки в другом периоде. Неясно - число в
        результатах есть, но период или строка разобраны неоднозначно: оно не ошибка и уходит в
        ``doubts`` для взгляда со стороны.

        ``scale`` - общий на ответ множитель для строк без единицы (``None`` - любой из
        допустимых), ``near`` - соседние предложения: их числа годятся в слагаемые,
        ``before`` - предыдущее предложение абзаца: его период, если в этом периода нет.
        """
        bad, used, pool, _, periods, asked, windows = self._direct(sentence, scale, before)
        if not bad and not asked:
            return [], used
        around = [o for text in near for o in self._direct(text, scale)[2]]
        left, premises = [], []
        for n in [*bad, *asked]:
            # Короткое число и целый процент совпадают случайно: слагаемые только свои.
            short = _digits(n) < 3 or (n.unit == "percent" and not n.places)
            operands = [*pool, *([] if short else around)][:_OPERANDS]
            if found := _derived(n, operands, len(pool)):
                used.extend(o.item for o in found)
            elif found := self._step(n, periods):
                used.extend(found)
            elif n in asked:
                premises.append(n)
            else:
                left.append(n)
        # Число из вопроса само себя не доказывает: рядом нужно доказанное число либо расчёт,
        # в котором оно участвовало.
        if not used:
            left += [n for n in premises if not self._took_part(n)]
        wrong = []
        for n in left:
            found = self._elsewhere(n, windows.get(n.start), sentence)
            if not found:
                wrong.append(n.text)
            elif doubts is not None:
                doubts.append({"number": n.text, "found": found})
        return wrong, used

    def _elsewhere(self, n: Number, window: Window | None, sentence: str) -> list[dict[str, Any]]:
        """Где это число есть, когда доказательством оно не стало. Пусто - ошибка."""
        matched = [i for i in self.evidence if matches(n, i)]
        labels = {s.ref: s.label for s in self.series}
        if matched and window is not None:
            named = _named_series(fold(sentence), [*self.series, *self.rows])
            refs = {i.get("ref") for i in self.evidence if str(i.get("ref", "")).startswith("r")}
            row = named.ref if named else refs.pop() if len(refs) == 1 else None
            if row and any(i.get("ref") == row for i in matched):
                there = [
                    i for i in self.evidence
                    if i.get("ref") == row and i.get("key") and _within(window, i["key"])
                ] or [
                    {"value": p.value, "scale": s.scale, "kind": s.kind, "percent": False}
                    for s in self.rows if s.ref == row
                    for p in s.points if p.value is not None and _within(window, p.key)
                ]  # fmt: skip
                # У этой строки за названный период другое значение - число не оттуда.
                if there and not any(matches(n, i) for i in there):
                    return []
        if not matched:
            # Число из подписи строки («налог (25%)») и разность двух коэффициентов периода.
            for series in self.series:
                for own in numbers(series.label):
                    if (own.value, own.unit) == (n.value, n.unit):
                        return [{"row": series.label, "label": True}]
            ratios = [i for i in self.evidence if i.get("kind") == "ratio" and i.get("key")]
            if n.places >= 2 and not n.unit:
                for a, b in combinations(ratios, 2):
                    if a["key"] == b["key"] and _equals(abs(a["value"] - b["value"]), n):
                        matched = [a, b]
                        break
        return [
            {"row": labels.get(i.get("ref"), ""), "period": i.get("key", ""),
             "cell": i.get("cell", ""), "value": str(i["value"])}
            for i in matched[:3]
        ]  # fmt: skip

    def contradicts(self, claim: str, label: str, period: str) -> bool:
        """Есть ли у названной строки за названный период значение, которого фраза не называет."""
        clean, marks = self._clean(claim)
        windows = [w for _, _, w in _windows(clean, marks)]
        if not label or (windows and not any(_within(w, period) for w in windows)):
            return False
        said = numbers(clean)
        for series in (*self.series, *self.rows):
            if fold(series.label) != fold(label):
                continue
            for point in series.points:
                if point.key == period and point.value is not None:
                    item = {"value": point.value, "scale": series.scale, "kind": series.kind}
                    return not any(matches(n, item) for n in said)
        return False

    def _took_part(self, n: Number) -> bool:
        forms = {n.value, n.value * n.factor}
        if n.unit == "percent":
            share = n.value / 100
            forms |= {share, 1 + share, 1 - share}
        return bool(forms & self.premises)

    def _step(self, n: Number, periods: dict) -> list[Mapping[str, Any]]:
        """Изменение прочитанного ряда за один период: «прирост 24 789,3».

        Только длинные числа: короткое совпало бы с каким-нибудь шагом случайно.
        """
        if n.unit == "percent" or _digits(n) < 4:
            return []
        said = periods.get(n.start)
        for series in self.series:
            if series.partial:
                continue
            points = [p for p in series.points if p.value is not None]
            for before, after in zip(points, points[1:], strict=False):
                if said and not _within(said, after.key):
                    continue
                change = abs(after.value - before.value)
                if n.unit == "scale":
                    if series.scale is None:
                        continue
                    change = change * series.scale / n.factor
                if _equals(change, n):
                    return [
                        {"value": p.value, "cell": p.cell, "key": p.key, "ref": series.ref,
                         "result": "", "scale": series.scale}
                        for p in (before, after)
                    ]  # fmt: skip
        return []

    def scale(self, text: str) -> Decimal | None:
        """Множитель строк без единицы, которым объясняется больше всего чисел ответа."""
        votes: dict[Decimal, int] = {}
        for steps in self._loose(text):
            for step in steps[1]:
                votes[step] = votes.get(step, 0) + 1
        return max(votes, key=votes.__getitem__) if votes else None

    def mixed_scale(self, text: str) -> list[str]:
        """Числа, которым нужен другой множитель, чем остальным."""
        chosen = self.scale(text)
        return [n.text for n, steps in self._loose(text) if chosen not in steps]

    def _loose(self, text: str) -> list[tuple[Number, set[Decimal]]]:
        return [x for line in sentences(text) for s in line for x in self._direct(s, None)[3]]

    def _clean(self, sentence: str) -> tuple[str, list]:
        """Предложение без адресов и имён; периоды заменены метками."""
        clean = _ORDINAL.sub(" ", sentence)
        clean = _CELLS.sub(" ", without_names(clean, self.names))
        years = self.years | {_year(i.get("key", "")) for i in self.evidence} - {""}
        years |= set(_YEAR.findall(self.question))
        clean, marks = _mark_periods(clean, years)
        return re.sub(r"\b[QH][1-4]\b", "  ", clean), marks

    def _direct(self, sentence: str, scale: Decimal | None, before: str = "") -> tuple:
        """``(без прямого доказательства, значения, операнды, числа без единицы, периоды,
        числа из вопроса без значения книги)``."""
        clean, marks = self._clean(sentence)
        found = numbers(clean)
        bound = _bind(clean, marks, found)
        asked = numbers(self.question)
        windows = _windows(clean, marks)
        inherited = None
        if not windows and before and not _MAX.search(fold(sentence) + " ") and not _MIN.search(
            fold(sentence)
        ):
            earlier = {w for _, _, w in _windows(*self._clean(before))}
            inherited = earlier.pop() if len(earlier) == 1 else None
        data = []
        for at, n in enumerate(found):
            plain = not n.unit and not n.places
            if (not n.unit and n.value in (0, 1)) or (n.unit == "percent" and n.value == 100):
                continue
            if plain and (
                (int(n.value) in self.counts and _COUNTED.match(n.after))
                or (n.value <= 4 and _PART_OF_YEAR.match(n.after))
                or (n.value <= 31 and _DAY.match(n.after))
            ):
                continue
            data.append(at)
        compared = [
            at for at in data
            if at not in bound and (
                _REFERENCE.search(clean[: found[at].start])
                # Концы цепочки «285 → 573» - разные периоды, названный в другом месте не их.
                or _ARROW.search(clean[: found[at].start]) or _ARROW.match(found[at].after)
            )
        ]
        given = _assign(found, [at for at in data if at not in compared], bound, windows)
        # Период в скобках не относится к числам вне них («15 346 - минимум (к 2026 - 46 264)»).
        inside = [m.span() for m in re.finditer(r"\([^()]*\)", clean)]
        for at in [at for at in given if at not in bound]:
            start = next((s for s, _, w in windows if w == given[at]), None)
            if any(a < start < b and not a < found[at].start < b for a, b in inside):
                del given[at]
        named = [w for _, _, w in windows]
        said = {p.year for _, _, p in marks}
        bad, used, pool, loose, premise = [], [], [], [], []
        for at in data:
            n = found[at]
            window = given.get(at)

            def period_fits(item: Mapping[str, Any], at: int = at, window: Any = window) -> bool:
                key = item.get("key", "")
                # «2026» - год, а не квартал, когда у этой строки есть и годовой ряд.
                finer = item.get("ref") in self.finer and getattr(_key_period(key), "quarter", None)

                def inside(w: Window) -> bool:
                    bare = all(p is None or p.quarter is None for p in w)
                    return not (finer and bare) and _within(w, key)

                # Изменение и разность относятся к двум периодам: годится любой названный.
                changed = item.get("difference") or item.get("percent")
                if at in compared:
                    return True
                if at in bound:
                    return inside(window)
                if window:
                    return any(inside(w) for w in (named if changed else [window]))
                if named:
                    return any(inside(w) for w in named)
                return changed or not inherited or inside(inherited)

            fits = [i for i in self.evidence if period_fits(i)]
            multiplier = None
            proven = [i for i in fits if matches(n, i)]
            if not proven:
                steps = {m for i in fits for m in unlabelled(n, i)}
                if steps:
                    loose.append((n, steps))
                multiplier = scale if scale in steps else None
                if scale is None and steps:
                    multiplier = min(steps)
                proven = [i for i in fits if multiplier in unlabelled(n, i)]
            if proven:
                best = _best(proven, {p.year for p in window or () if p} or said)
                used.append(best)
                pool.append(_operand(n, best, multiplier))
            elif any(
                a.value == n.value and (a.unit, a.factor) == (n.unit, n.factor)
                or a.value == n.value and not a.unit and n.unit in ("", "percent")
                for a in asked
            ):
                premise.append(n)
            else:
                bad.append(n)
        periods = {found[at].start: window for at, window in given.items()}
        # Для ошибки период из предыдущего предложения такой же названный, как свой.
        stated = dict(periods)
        if inherited and not named:
            stated |= {found[at].start: inherited for at in data if at not in given}
        return bad, used, pool, loose, periods, premise, stated


def _best(items: list[Mapping[str, Any]], said: set[str]) -> Mapping[str, Any]:
    """Из значений, доказавших число, берём то, у которого есть адрес и названный год."""
    return max(items, key=lambda i: (_year(i.get("key", "")) in said, bool(i.get("cell"))))


# --- предложения и направления -----------------------------------------------------------------


def sentences(text: str) -> list[list[str]]:
    """Строки текста, в каждой - предложения. Так после удаления сохраняются абзацы."""
    return [
        re.split(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ«\-•])", line) for line in str(text).strip().split("\n")
    ]


_UP = re.compile(r"\b(?:вырос|выраст|растет|растут|росл|увелич|повыс|рост)\w*")
_DOWN = re.compile(r"\b(?:упал|падал|пада[ею]т|паден|сниз|сниж|сократ|сокращ|уменьш)\w*")
_MAX = re.compile(r"\b(?:максим|наибольш|пик)\w*")
_MIN = re.compile(r"\b(?:миним|наименьш)\w*")
_MORE = re.compile(r"\b(больше|выше|меньше|ниже),? чем (?:в )?((?:19|20)\d\d)")


def _stems(label: str) -> list[str]:
    return [w[: max(4, len(w) - 2)] for w in re.findall(r"\w+", fold(label)) if len(w) > 2]


def _named_series(sentence: str, series: Iterable[Series]) -> Series | None:
    """Ряд, о котором предложение: один, по самой длинной подписи. Неоднозначно - ``None``."""
    words = re.findall(r"\w+", sentence)
    hits = []
    for item in series:
        stems = _stems(item.label)
        if stems and all(any(w.startswith(s) for w in words) for s in stems):
            hits.append((len(stems), item))
    if not hits:
        return None
    top = max(size for size, _ in hits)
    best = [item for size, item in hits if size == top]
    values = {tuple((p.key, p.value) for p in item.points) for item in best}
    return best[0] if len(values) == 1 else None


def wrong_direction(sentence: str, series: Iterable[Series]) -> bool:
    """«Вырос», «упал», «максимум в 2021» против значений ряда, когда ряд и период названы."""
    text = fold(sentence)
    item = _named_series(text, series)
    if item is None or re.search(r"\bне (?:вырос|растет|упал|сниз|увелич|уменьш|сократ)", text):
        return False
    values = {p.key: p.value for p in item.points if p.value is not None}
    said = list(dict.fromkeys(y for y in _YEAR.findall(text) if y in values))
    if (more := _MORE.search(text)) and more[2] in values:
        others = [y for y in said if y != more[2]]
        if len(others) != 1:
            return False
        greater = values[others[0]] > values[more[2]]
        return greater != (more[1] in ("больше", "выше"))
    top, bottom = bool(_MAX.search(text)), bool(_MIN.search(text))
    if top != bottom:
        if len(said) != 1:
            return False
        best = max(values.values()) if top else min(values.values())
        other = max(map(abs, values.values())) if top else min(map(abs, values.values()))
        negative = all(v <= 0 for v in values.values())
        return values[said[0]] != best and not (negative and abs(values[said[0]]) == other)
    up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
    if up == down or not said:
        return False
    keys = list(values)
    if len(said) == 1:
        at = keys.index(said[0])
        if not at:
            return False
        first, last = values[keys[at - 1]], values[said[0]]
    else:
        ordered = sorted(said, key=keys.index)
        first, last = values[ordered[0]], values[ordered[-1]]
    # Расходы со знаком минус: «выросли» - по величине.
    if all(v <= 0 for v in values.values()):
        first, last = abs(first), abs(last)
    return (up and last <= first) or (down and last >= first)
