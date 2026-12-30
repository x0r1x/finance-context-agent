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
    "agenda", "value", "dynamics", "calculation", "reconcile", "audit", "depends_on", "affects",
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
    # Перечень листов о содержимом ничего не говорит: вывод стоит на прочитанных данных.
    return need in ("conclusion", "agenda") and tool != "book_overview"


def fitting(need: str, records: Mapping[str, Any], code: str = "") -> list[str]:
    """Имена результатов, которыми часть такого вида доказывается."""
    return [
        name for name, record in records.items()
        if _fits(need, record) and _has_code(record, need, code)
    ]  # fmt: skip


# Проверки, названные в итоге аудита одним кодом, без записи в checks.
_SHORT = ("passed", "passed_partly", "calculated_not_compared")


def _has_code(record: Any, need: str, code: str) -> bool:
    if need != "reconcile" or not code or record.tool not in ("check", "audit"):
        return True
    payload = record.payload
    codes = [c.get("code") for c in payload.get("checks") or []]
    # Строка «код: статус» доказывает проверку, только если проверка состоялась.
    brief = (payload.get("other_checks") or {}).items()
    codes += [c for c, said in brief if not said.startswith("НЕ ПРОВЕРЕНО")]
    return code in [*codes, *(c for key in _SHORT for c in payload.get(key) or ())]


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
            r.tool == "audit"
            and any(r.payload.get(key) for key in ("checks", "other_checks", *_SHORT))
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
# shortcut: число степенью десяти код не сверяет (в ответах так пишут счётный ноль, 10⁻⁸);
# понадобится сверять - читать мантиссу и степень как одно значение.
POWER = re.compile(
    rf"(?<![\w.,])[-−–]?(?:(?:(?:\d{{1,3}}(?:[{_SPACES}]\d{{3}})+|\d+)(?:[.,]\d+)?\s*[·×xх*]\s*)?"
    r"10(?:\^\s*[-−–+]?\d+|[⁺⁻]?[⁰¹²³⁴-⁹]+)|\d+(?:[.,]\d+)?[eE][-−–+]?\d+)"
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
    for m in _NUMBER.finditer(POWER.sub(lambda m: " " * len(m[0]), text)):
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


# --- числа словами ------------------------------------------------------------------------------

_SMALL = {
    "одного": 1, "один": 1, "одну": 1, "двух": 2, "два": 2, "две": 2, "трех": 3, "три": 3,
    "четырех": 4, "четыре": 4, "пяти": 5, "пять": 5, "шести": 6, "шесть": 6, "семи": 7,
    "семь": 7, "восьми": 8, "восемь": 8, "девяти": 9, "девять": 9, "десяти": 10, "десять": 10,
}  # fmt: skip
_SMALL_RE = "|".join(_SMALL)
_TIMES = {"вдвое": "2", "втрое": "3", "вчетверо": "4", "впятеро": "5", "вдесятеро": "10"}
_SHARES = {"половин": Decimal("0.5"), "треть": Decimal(1) / 3, "четверт": Decimal("0.25")}
_WORD = re.compile(
    rf"(?<!\w)(?:(?P<times>{'|'.join(_TIMES)})"
    rf"|в (?P<many>полтора|{_SMALL_RE}) раза?"
    rf"|(?P<change>на) (?P<part>треть|четверть|половину)"
    rf"|(?P<two>две трети|три четверти)"
    rf"|(?P<share>половин[аыуе]?|треть|четверть)"
    rf"|(?P<count>{_SMALL_RE}) (?P<unit>процент\w*|п\. ?п\.|год\w*|лет|квартал\w*"
    rf"|тысяч\w*|миллион\w*|миллиард\w*|триллион\w*|тыс\b|млн\b|млрд\b|трлн\b))(?!\w)",
    re.IGNORECASE,
)
# «Вторая половина года», «первая четверть» - часть календаря, а не доля.
_NOT_SHARE = re.compile(r"(?:(?:перв|втор|трет|четверт|кажд|прошл|следующ)\w*|эт(?:ой|у|ом|а))\s+$")
_ABOUT = re.compile(r"(?<!\w)(?:около|почти|примерно|порядка|приблизительно|где-то|чуть)\s")
_LESS = re.compile(r"(?<!\w)(?:меньше|менее|не более|ниже|до)\s+(?:чем\s+)?$")
_MORE_THAN = re.compile(r"(?<!\w)(?:больше|более|свыше|не менее|выше)\s+(?:чем\s+)?$")


@dataclass(frozen=True)
class Word:
    """Число словами: «вдвое», «одного процента», «две трети»."""

    text: str
    value: Decimal
    kind: str  # times | change | share | percent | period | scale
    near: str = ""  # about | less | more


def word_numbers(sentence: str) -> list[Word]:
    found = []
    plain = sentence.replace("ё", "е").replace("Ё", "Е")
    for m in _WORD.finditer(plain):
        head = plain[: m.start()].casefold()
        said = m.group().casefold()
        if m["times"]:
            value, kind = Decimal(_TIMES[said]), "times"
        elif m["many"]:
            many = m["many"].casefold()
            value = Decimal("1.5") if many == "полтора" else Decimal(_SMALL[many])
            kind = "times"
        elif m["change"] or m["share"]:
            word = (m["part"] or m["share"]).casefold()
            if m["share"] and _NOT_SHARE.search(head):
                continue
            value = next(v for stem, v in _SHARES.items() if word.startswith(stem))
            kind = "change" if m["change"] else "share"
        elif m["two"]:
            value = Decimal(2) / 3 if said.startswith("две") else Decimal("0.75")
            kind = "share"
        else:
            value, unit = Decimal(_SMALL[m["count"].casefold()]), m["unit"].casefold()
            kind = "percent" if unit.startswith(("процент", "п.")) else "scale"
            if unit.startswith(("год", "лет", "квартал")):
                if value == 1:  # «в один год» - «в том же году», а не число данных
                    continue
                kind = "period"
            elif kind == "scale":
                value *= _multiplier(unit)[1]
        tail = head[-25:]
        near = "less" if _LESS.search(tail) else "more" if _MORE_THAN.search(tail) else ""
        near = near or ("about" if _ABOUT.search(tail) else "")
        found.append(Word(plain[m.start() : m.end()], value, kind, near))
    return found


def _fits_word(word: Word, have: Decimal) -> bool:
    """Подходит ли значение из данных (в тех же единицах) под число словами."""
    want = word.value
    if word.near == "less":
        return want / 2 <= have < want
    if word.near == "more":
        return want < have <= want * Decimal("1.5")
    if word.near == "about":
        return abs(have - want) <= want * Decimal("0.15")
    if word.kind == "percent":
        return abs(have - want) <= Decimal("0.5")
    if word.kind == "scale":
        return abs(have - want) <= want * Decimal("0.05")
    return abs(have - want) <= want * Decimal("0.05")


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
    # Число, которого у названной строки за названный период нет: что там стоит в книге.
    differs: dict[str, tuple[Series, Any]] = field(default_factory=dict)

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
        self.differs = {}  # пометка берёт только то, что найдено в этом предложении
        bad, used, pool, _, periods, asked, windows = self._direct(sentence, scale, before, doubts)
        if doubts is not None:
            doubts.extend(
                {"number": w.text, "found": [], "words": True}
                for w in word_numbers(without_names(sentence, self.names))
                if not self._proves(w, sentence)
            )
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

    def _proves(self, word: Word, sentence: str) -> bool:
        """Есть ли в результатах хода значение или пара значений под число словами."""
        if word.kind == "period":
            said = [int(y) for y in _YEAR.findall(sentence)]
            said += [int(y) for i in self.evidence if (y := _year(str(i.get("key", ""))))]
            years = {min(said), max(said)} if said else set()
            spans = {max(years) - min(years) + d for d in (0, 1)} if years else set()
            spans |= {abs(a - b) + d for a, b in combinations(set(said), 2) for d in (0, 1)
                      if str(a) in sentence and str(b) in sentence}  # fmt: skip
            return int(word.value) in self.counts | spans
        items = self.evidence[:60]
        if word.kind == "scale":
            return any(
                _fits_word(word, abs(i["value"]) * (i.get("scale") or 1)) for i in items
            )
        shares = [
            abs(i["value"]) / (100 if i.get("percent") or i.get("kind") == "percent" else 1)
            for i in items
            if i.get("percent") or i.get("kind") in ("percent", "rate", "ratio")
        ]
        ratios = [
            abs(a["value"] / b["value"])
            for a, b in permutations(items, 2)
            if b["value"] and a.get("kind") == b.get("kind") in ("money", "price", None)
        ]
        if word.kind == "percent":
            have = [x * 100 for x in (*shares, *ratios, *(abs(r - 1) for r in ratios))]
        elif word.kind == "times":
            have = [*ratios, *shares]
        elif word.kind == "change":
            have = [*shares, *(abs(r - 1) for r in ratios)]
        else:
            have = [*shares, *ratios]
        return any(_fits_word(word, x) for x in have)

    def _elsewhere(self, n: Number, window: Window | None, sentence: str) -> list[dict[str, Any]]:
        """Где это число есть, когда доказательством оно не стало. Пусто - ошибка."""
        matched = [i for i in self.evidence if matches(n, i)]
        labels = {s.ref: s.label for s in self.series}
        if matched and window is not None:
            named = _named_series(fold(sentence), [*self.series, *self.rows])
            refs = {i.get("ref") for i in self.evidence if str(i.get("ref", "")).startswith("r")}
            # Без подписи - единственная прочитанная строка, и только если у фразы нет своего
            # подлежащего («2025 - 88 129»): «Вложения в 2027…» может быть совсем не про неё.
            bare = all(
                w in _AROUND or w.startswith((*_AROUND_STEMS, *_UNIT_WORDS))
                for w in re.findall(r"[^\W\d_]+", fold(sentence))
            )
            row = named.ref if named else refs.pop() if bare and len(refs) == 1 else None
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
                    keys = {i.get("key") for i in there if i.get("key")}
                    found = [
                        (s, p) for s in [*self.series, *self.rows] if s.ref == row
                        for p in s.points if p.value is not None and {p.key} == keys
                    ]
                    if found and named:  # называем строку, только когда её назвала фраза
                        self.differs[n.text] = found[0]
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

    def _not_of(
        self, n: Number, window: Window, proven: list[Mapping[str, Any]], sentence: str
    ) -> list[dict[str, Any]]:
        """Число доказала другая строка, а у названной фразой за этот период другое значение:
        не ошибка, но решает взгляд со стороны."""
        named = _named_series(fold(sentence), [*self.series, *self.rows])
        refs = [str(i.get("ref", "")) for i in proven]
        # Расчёты без строки книги сверять не с чем.
        if named is None or named.ref in refs or not all(r.startswith("r") for r in refs):
            return []
        there = [
            {"value": p.value, "scale": s.scale, "kind": s.kind, "percent": False}
            for s in (*self.series, *self.rows) if s.ref == named.ref
            for p in s.points if p.value is not None and _within(window, p.key)
        ]  # fmt: skip
        if not there or any(matches(n, i) for i in there):
            return []
        labels = {s.ref: s.label for s in self.series}
        return [
            {"row": labels.get(i.get("ref"), ""), "period": i.get("key", ""),
             "cell": i.get("cell", ""), "value": str(i["value"])}
            for i in proven[:3]
        ]  # fmt: skip

    def contradicts(self, claim: str, label: str, period: str) -> bool:
        """Есть ли у названной строки за названный период значение, которого фраза не называет."""
        clean, marks = self._clean(claim)
        windows = [w for _, _, w in _windows(clean, marks)]
        if not label or (windows and not any(_within(w, period) for w in windows)):
            return False
        said = numbers(clean)
        # Одноимённые строки (другой лист, сценарий) должны опровергать все.
        against = [
            not any(matches(n, {"value": p.value, "scale": s.scale, "kind": s.kind}) for n in said)
            for s in (*self.series, *self.rows) if fold(s.label) == fold(label)
            for p in s.points if p.key == period and p.value is not None
        ]  # fmt: skip
        return bool(against) and all(against)

    def point(self, label: str, period: str) -> tuple[Series, Any] | None:
        """Значение строки с такой подписью за этот период."""
        for series in (*self.series, *self.rows):
            if fold(series.label) == fold(label):
                for point in series.points:
                    if point.key == period and point.value is not None:
                        return series, point
        return None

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

    def _direct(
        self, sentence: str, scale: Decimal | None, before: str = "",
        doubts: list[dict[str, Any]] | None = None,
    ) -> tuple:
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
        words = re.findall(r"\w+", fold(sentence))
        # Вводные, названные предложением: их значение не принадлежит никакому периоду.
        spoken = {
            s.ref for s in self.series
            if (stems := _stems(s.label))
            and all(any(w.startswith(stem) for w in words) for stem in stems)
        }  # fmt: skip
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
                # Без названной строки константа не доказывает число за названный период.
                if item.get("constant"):
                    return item.get("ref") in spoken or not (window or named or inherited)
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
                # Константа под чужой подписью и без периода - возможно, не о том.
                if doubts is not None and all(
                    i.get("constant") and i.get("ref") not in spoken for i in proven
                ):
                    doubts.append({"number": n.text, "found": [
                        {"row": "", "period": "", "cell": best.get("cell", ""),
                         "value": str(best["value"])}
                    ]})  # fmt: skip
                if doubts is not None and window and (other := self._not_of(n, window, proven,
                                                                          sentence)):
                    doubts.append({"number": n.text, "found": other})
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
# Изменение за отрезок, заметное на глаз: выше - уже не «почти не растёт», ниже - не «резко».
_NOTICEABLE = Decimal("0.05")
_NO_GROWTH = re.compile(r"\bне (?:растет|растут|вырос\w*|увеличи\w+)")
_NO_FALL = re.compile(r"\bне (?:пада\w+|упал\w*|снижа\w+|снизил\w*|сокраща\w+|уменьша\w+)")
_UNCHANGED = re.compile(
    r"\bне (?:меня\w+|изменя\w+|изменил\w*)|\bбез изменений|\bна (?:одном|том же) уровне"
    r"|\bстабил(?:ен|ьн)\w*"
)
_STILL = re.compile(f"{_NO_GROWTH.pattern}|{_NO_FALL.pattern}|{_UNCHANGED.pattern}")
# «Стабильно выше», «не растёт так быстро, как» - не про то, что ряд стоит на месте.
_NOT_FLAT = re.compile(
    r"быстрее|медленнее|так (?:же |быстро|сильно)|, как\b|\bвыше\b|\bниже\b|больше|меньше"
    r"|положит|отрицат|прибыл|убыт"
)


def _flat_claim(text: str) -> tuple[bool, bool] | None:
    """``(отрицает рост, отрицает падение)`` у фразы про «почти не меняется»."""
    for clause in re.split(r"[,;:()]|\s[-—–]\s", text):
        growth, fall = bool(_NO_GROWTH.search(clause)), bool(_NO_FALL.search(clause))
        same = bool(_UNCHANGED.search(clause)) and not (
            _UP.search(clause) or _DOWN.search(clause)
        )
        if (growth or fall or same) and not _NOT_FLAT.search(text):
            return growth or same, fall or same
    return None


def _segment(text: str, values: Mapping[str, Decimal]) -> tuple[Decimal, Decimal] | None:
    """Начало и конец названного отрезка: «с 2027», «2027-2029», «в 2027» (к прошлому году)."""
    keys = list(values)
    said = sorted({y for y in _YEAR.findall(text) if y in values}, key=keys.index)
    if re.search(r"(?<!\w)с (?:19|20)\d\d", text) and len(said) == 1:
        first, last = said[0], keys[-1]
    elif len(said) >= 2:
        first, last = said[0], said[-1]
    elif said and keys.index(said[0]):
        first, last = keys[keys.index(said[0]) - 1], said[0]
    else:
        return None
    return (values[first], values[last]) if first != last else None


def _stems(label: str) -> list[str]:
    return [w[: max(4, len(w) - 2)] for w in re.findall(r"\w+", fold(label)) if len(w) > 2]


# Подпись из одних единиц - заголовок графы, а не имя показателя.
_UNIT_LABEL = re.compile(
    r"(?:(?:тыс|млн|млрд|руб|долл|евро|шт|чел|ед|usd|eur|rub|thousand|million)\w*|[\W_\d])+"
)


def _named_series(sentence: str, series: Iterable[Series]) -> Series | None:
    """Ряд, о котором предложение: один, по самой длинной подписи. Неоднозначно - ``None``."""
    words = re.findall(r"\w+", sentence)
    hits = []
    for item in series:
        stems = _stems(item.label)
        if not stems or _UNIT_LABEL.fullmatch(fold(item.label)):
            continue
        if all(any(w.startswith(s) for w in words) for s in stems):
            hits.append((len(stems), item))
    if not hits:
        return None
    top = max(size for size, _ in hits)
    best = [item for size, item in hits if size == top]
    values = {tuple((p.key, p.value) for p in item.points) for item in best}
    return best[0] if len(values) == 1 else None


# shortcut: «показатель», «значение» отсылают к числам самого предложения; без такого слова
# числа могут быть про другое, и фразу сверяем только с рядом, названным подписью.
_ANAPHOR = re.compile(r"\b(?:показател|величин|значени)\w*")


def _stated(sentence: str) -> dict[str, Decimal]:
    """«2027 — 34 543, 2030 — 43 707»: значения по годам, написанные в самом предложении."""
    clean, marks = _mark_periods(sentence, set(_YEAR.findall(sentence)))
    found = numbers(clean)
    bound = [
        (period.year, found[at])
        for at, period in _bind(clean, marks, found).items()
        if period.quarter is None and found[at].unit != "percent"
    ]
    # Единицу пишут один раз на перечисление: разные единицы - числа не одной величины.
    if len({n.factor for _, n in bound if n.unit}) > 1:
        return {}
    return dict(sorted((year, n.value) for year, n in bound))


def _order(period: Period) -> tuple[int, int]:
    return int(period.year), period.quarter or 0


def _inside(period: Period, low: Period | None, high: Period | None) -> bool:
    if low and _order(period) < (int(low.year), low.quarter or 0):
        return False
    return not (high and _order(period) > (int(high.year), high.quarter or 4))


# Утверждения о ряде, выписанные взглядом со стороны: вид - из закрытого меню, решает код.
STATEMENT_KINDS = ("zero", "only", "min", "max")
# Не о значениях ряда: по нему ставится оговорка о непрочитанном.
BOOK_KINDS = ("absent",)
# shortcut: уточнение крайнего значения («положительный», «на этапе…») узнаётся как любое слово
# сверх подписи и этих; с ним фраза только переделывается, не вырезается.
_EXTREME_WORDS = (
    "миним", "максим", "низк", "высок", "наибол", "наимен", "сам", "пик", "уров", "состав",
    "равен", "равн", "достиг", "был", "приход", "это",
)


def _base_label(label: str) -> str:
    """Подпись без уточнения в скобках: «DSCR» и «DSCR (без ...)» - варианты одной строки."""
    return re.sub(r"\s*\([^()]*\)", "", fold(label)).strip(" «»\"") or fold(label)


_OPEN_SIDE = re.compile(r"\b(?:после|до)\s+(?:\S+\s+){0,2}?(?:19|20)\d\d")


def check_statement(
    item: Mapping[str, Any], rows: Iterable[Series], unread: Iterable[str] = ()
) -> tuple[Series, Any, bool] | str:
    """``(ряд, точка, доказано)``, когда значения книги опровергают утверждение; иначе причина.

    ``item`` - ``{claim, row, kind, from, to, value}``. Считаем по всем точкам ряда. Взгляд мог
    взять не ту строку, поэтому доказано (можно вырезать) - только если опровергают все строки
    с этой подписью и её варианты; иначе это повод для переделки.
    """
    kind, rows = str(item.get("kind") or ""), list(rows)
    if kind not in (*STATEMENT_KINDS, "absent"):
        return "no_kind"
    wanted = fold(str(item.get("row") or "")).strip(" «»\"")
    if not wanted or not any(fold(s.label) == wanted for s in rows):
        return "no_row"
    bounds: list[Period | None] = []
    for name in ("from", "to"):
        key = str(item.get(name) or "").strip()
        period = _key_period(key) if key else None
        if key and period is None:
            return "bad_period"
        bounds.append(period)
    # Строку, которую фраза не называет, взгляд мог подставить не ту.
    words = re.findall(r"\w+", fold(str(item.get("claim") or "")))
    # Скобки берём тоже: там сокращение, которым строку и называют («(DSCR)»).
    generic = (*_AROUND_STEMS, "всег", "итог")
    stems = [s for s in _stems(wanted) if not s.startswith(generic)]
    if not any(w.startswith(s) for s in stems for w in words):
        return "row_not_named"
    # Вырезать можно, только когда строка названа полностью или своим сокращением.
    full = any(
        (st := [s for s in _stems(name) if not s.startswith(generic)])
        and all(any(w.startswith(s) for w in words) for s in st)
        for name in (_base_label(wanted), *re.findall(r"\(([^()]*)\)", wanted))
    )
    low, high = bounds
    claim, unsure = str(item.get("claim") or ""), False
    if not (low or high):
        # Взгляд не дал границ - берём из самой фразы. У крайнего значения один год - это
        # где оно достигнуто, а не отрезок.
        clean, marks = _mark_periods(claim, set(_YEAR.findall(claim)))
        windows = [w for _, _, w in _windows(clean, marks)]
        if kind in ("zero", "only"):
            if len(windows) == 1:
                low, high = windows[0]
            unsure = len(windows) > 1
        elif len(windows) == 1 and windows[0][0] != windows[0][1]:
            low, high = windows[0]
    # «После 2027» и «до 2027» - включён ли сам год, неизвестно.
    if kind in ("zero", "only") and _OPEN_SIDE.search(fold(claim)):
        unsure = True
    group = [s for s in rows if _base_label(s.label) == _base_label(wanted)]
    # Квартал в границах или в самой фразе: у годового ряда квартала нет, судить не о чем.
    named_periods = [mark[2] for mark in _mark_periods(claim, set())[1]]
    if any(p and p.quarter for p in [*bounds, *named_periods]):
        group = [s for s in group if s.grain != "year"]
    named = [s for s in group if fold(s.label) == wanted]
    if not named:
        return "other_grain"
    # Строка без периодов (вводная, «Итого» сбоку): отрезки и крайние значения не про неё.
    if not any(p.value is not None and _key_period(p.key) for s in named for p in s.points):
        # Без периодов судим только «пусто», «нет» и «ноль»: значение в книге есть, если оно
        # ненулевое или у ячейки формула, а число не прочитано.
        singles = [(s, p) for s in named for p in s.singles if p.role == "unread" or p.value]
        if kind not in ("zero", "absent") or not singles:
            return "no_periods"
        series, point = singles[0]
        # Период, сказанный о строке без периодов, проверить нечем.
        sure = (
            full and kind == "zero" and not (any(bounds) or _YEAR.search(claim))
            and all(p.value for s in named for p in s.singles if p.role != "note")
        )  # fmt: skip
        return series, point, sure
    if kind == "absent":  # показатель с периодами под «нет» обычно с уточнением: не судим
        return "holds"
    hidden = set(unread)
    found = [None if s.ref in hidden else _refuted(s, kind, low, high, item) for s in group]
    for series, point in zip(group, found, strict=True):
        if point is not None and fold(series.label) == wanted:
            if kind in ("min", "max"):
                stems = (*_stems(series.label), *_AROUND_STEMS, *_UNIT_WORDS, *_EXTREME_WORDS)
                unsure = any(
                    w not in _AROUND and not w.startswith(stems)
                    for w in re.findall(r"[^\W\d_]+", fold(claim))
                )
            sure = full and not unsure and all(p is not None for p in found)
            return series, point, sure
    return "unread" if hidden & {s.ref for s in named} else "holds"


def _refuted(
    series: Series, kind: str, low: Period | None, high: Period | None, item: Mapping[str, Any]
) -> Any:
    """Точка ряда, из-за которой утверждение ложно; ``None`` - этот ряд его не опровергает."""
    points = [
        (period, p) for p in series.points
        if p.value is not None and (period := _key_period(p.key)) is not None
    ]  # fmt: skip
    inside = [p for period, p in points if _inside(period, low, high)]
    stated = str(item.get("value") or "")

    def about(point: Any, number: Number) -> bool:
        return matches(number, {"value": point.value, "scale": series.scale, "kind": series.kind})

    small = Decimal("1e-9") if series.kind in ("rate", "ratio") else Decimal("0.5")
    # «0,0 млрд» - ноль с этой точностью: значение, которое так округляется, не опровергает.
    zeros = [n for n in numbers(f"{stated} ; {item.get('claim') or ''}") if n.value == 0]

    def present(point: Any) -> bool:
        return abs(point.value) >= small and not any(about(point, n) for n in zeros)

    if kind == "zero":
        return next((p for p in inside if present(p)), None)
    if kind == "only":
        if not (low or high):
            return None
        return next(
            (p for period, p in points if not _inside(period, low, high) and present(p)), None
        )
    said = numbers(stated)
    # Число, которого в ряду нет вовсе, - не про эту строку: его судит сверка чисел.
    if len(said) != 1 or not inside or not any(about(p, said[0]) for _, p in points):
        return None
    pick = min if kind == "min" else max
    # Нулевые периоды до начала операций в крайние значения часто не берут: годится и так.
    allowed = [pick(inside, key=lambda p: p.value)]
    if nonzero := [p for p in inside if abs(p.value) >= small]:
        best = pick(nonzero, key=lambda p: p.value)
        allowed.append(best)
        if all(p.value < 0 for p in nonzero):  # расходы со знаком минус: по величине
            allowed.append(pick(nonzero, key=lambda p: abs(p.value)))
    else:
        best = allowed[0]
    return None if any(about(p, said[0]) for p in allowed) else best


_CLAUSES = re.compile(r"[;:()]|,(?!\d)|\s[-—–]\s| а | но ")
# shortcut: подлежащее узнаётся по тому, что кроме подписи в части фразы только служебные слова;
# любое другое слово - возможно, речь не о строке.
_AROUND = frozenset(
    "и а но с со по до за в во на к от почти практически все весь этот далее затем уже при этом г"
    .split()
)
_AROUND_STEMS = (
    "год", "период", "квартал", "кв", "показател", "значени", "величин", "расчет", "сош",
)
_UNIT_WORDS = ("тыс", "млн", "млрд", "трлн", "руб", "долл", "евро", "q")


def _about(text: str, label: str) -> bool:
    """«Не меняется» сказано про этот ряд: в той же части фразы только подпись, период и
    служебные слова."""
    stems = _stems(label)
    for clause in _CLAUSES.split(text):
        if not _STILL.search(clause):
            continue
        words = re.findall(r"\w+", _STILL.sub(" ", clause))
        if all(any(w.startswith(s) for w in words) for s in stems) and all(
            w.isdigit() or w in _AROUND or w.startswith((*_AROUND_STEMS, *stems)) for w in words
        ):
            return True
    return False


def wrong_direction(sentence: str, series: Iterable[Series]) -> bool:
    """«Почти не растёт», «не меняется» против значений ряда или чисел самой фразы. Остальные
    направления и крайние значения судят statements взгляда со стороны."""
    text = fold(sentence)
    flat = _flat_claim(text)
    if not flat:
        return False
    item = _named_series(text, series)
    if item is None and not _ANAPHOR.search(text):
        return False
    if item is not None and not _about(text, item.label):
        return False
    values = (
        _stated(sentence) if item is None
        else {p.key: p.value for p in item.points if p.value is not None}
    )  # fmt: skip
    clause = next(
        (c for c in re.split(r"[;:]|\s[-—–]\s|, (?:а|но|и) ", text) if _STILL.search(c)), text
    )
    ends = _segment(clause, values) or _segment(text, values)
    if ends is None or not ends[0]:
        return False
    change = (abs(ends[1]) - abs(ends[0])) / abs(ends[0])
    return (flat[0] and change > _NOTICEABLE) or (flat[1] and change < -_NOTICEABLE)
