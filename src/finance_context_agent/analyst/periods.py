"""Период от модели (закрытая структура) -> ключи ряда. Без слов вопроса, часов и сети.

Внутри всё сводится к отрезку месяцев точки (год*12 + месяц-1). У model_quarter календаря
нет: номер квартала заменяет месяцы, годы и «сейчас» на нём недоступны. Если ключи не
являются периодами, отрезком служит номер точки.
"""

from __future__ import annotations

import logging
import operator
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from difflib import get_close_matches
from typing import Any

from finance_context_agent.analyst.series import Series, ToolError

logger = logging.getLogger(__name__)

OPS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt,
    ">=": operator.ge, "=": operator.eq, "!=": operator.ne,
}
_UNIT_MONTHS = {"year": 12, "half": 6, "quarter": 3, "month": 1}
_GRAIN_STEP = {"year": 12, "quarter": 3, "month": 1, "model_quarter": 3}
_PART_FIELDS = frozenset({
    "from", "to", "shift", "count", "direction", "unit", "exclusive",
    "filled_only", "where", "part_of_year",
})
_AT = ("first_nonzero", "last_nonzero", "min", "max", "first_where", "last_where")
_PLURAL = {
    "year": ("год", "года", "лет"),
    "half": ("полугодие", "полугодия", "полугодий"),
    "quarter": ("квартал", "квартала", "кварталов"),
    "month": ("месяц", "месяца", "месяцев"),
    "value": ("значение", "значения", "значений"),
    "point": ("точка", "точки", "точек"),
}
_ACCUSATIVE = {"point": "точку"}
_LAST = {
    "year": ("последний", "первый"), "half": ("последнее", "первое"),
    "quarter": ("последний", "первый"), "month": ("последний", "первый"),
    "value": ("последнее", "первое"), "point": ("последняя", "первая"),
}
# точка отсчёта: родительный падеж -> именительный
_NOMINATIVE = {
    "начала ряда": "начало ряда", "конца ряда": "конец ряда",
    "текущего периода": "текущий период", "периода прошлого ответа": "период прошлого ответа",
}
_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


@dataclass(frozen=True)
class Selection:
    keys: tuple[str, ...]
    read: str  # фраза для ответа: что именно взято
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Calendar:
    spans: tuple[tuple[int, int], ...]  # по точкам ряда
    step: int  # месяцев между соседними точками
    kind: str  # calendar | dates | model | index


def _key_span(key: str) -> tuple[str, int, int] | None:
    """(вид ключа, первый месяц, последний месяц) или None."""
    if m := re.fullmatch(r"(\d{4})", key):
        first = int(m[1]) * 12
        return "year", first, first + 11
    if m := re.fullmatch(r"(\d{4})([QH])([1-4])", key):
        size = 3 if m[2] == "Q" else 6
        if m[2] == "H" and int(m[3]) > 2:
            return None
        first = int(m[1]) * 12 + (int(m[3]) - 1) * size
        return ("quarter" if size == 3 else "half"), first, first + size - 1
    if m := re.fullmatch(r"(\d{4})-(\d{2})", key):
        if 1 <= int(m[2]) <= 12:
            first = int(m[1]) * 12 + int(m[2]) - 1
            return "month", first, first
    if m := _DATE.fullmatch(key):
        if 1 <= int(m[2]) <= 12:
            first = int(m[1]) * 12 + int(m[2]) - 1
            return "date", first, first
    if m := re.fullmatch(r"Q(\d{1,3})", key):
        first = (int(m[1]) - 1) * 3
        return "model_quarter", first, first + 2
    return None


def _period_end_months(
    keys: list[str], spans: tuple[tuple[int, int], ...]
) -> tuple[tuple[int, int], ...]:
    """Ось концов периодов, где часть дат уехала на 1-3 число следующего месяца.

    Если на оси есть концы месяцев, такие даты относим к предыдущему месяцу. Ось из одних
    первых чисел не трогаем: это начала периодов.
    """
    days = [int(key[-2:]) for key in keys]
    if not any(day >= 28 for day in days):
        return spans
    return tuple(
        (lo - 1, hi - 1) if day <= 3 else (lo, hi)
        for day, (lo, hi) in zip(days, spans, strict=True)
    )


def grain_of(series: Series) -> str:
    """Шкала ряда; grain пустой - по ключам (year, quarter, month, dates, model, index)."""
    if series.grain:
        return series.grain
    cal = calendar(series)
    if cal.kind != "calendar":
        return cal.kind
    return {12: "year", 6: "half", 3: "quarter", 1: "month"}[cal.step]


def calendar(series: Series) -> Calendar:
    """Календарь ряда. Grain пустой - вид берём из ключей."""
    parsed = [_key_span(point.key) for point in series.points]
    kinds = {item[0] if item else None for item in parsed}
    if len(kinds) != 1 or None in kinds:
        return Calendar(tuple((i, i) for i in range(len(parsed))), 1, "index")
    kind = kinds.pop()
    spans = tuple((item[1], item[2]) for item in parsed)
    if kind == "model_quarter":
        return Calendar(spans, 3, "model")
    if kind == "date":
        spans = _period_end_months([point.key for point in series.points], spans)
        months = sorted({lo for lo, _ in spans})
        gaps = [b - a for a, b in zip(months, months[1:], strict=False)]
        return Calendar(spans, min(gaps, default=1), "dates")
    return Calendar(spans, _GRAIN_STEP.get(kind, spans[0][1] - spans[0][0] + 1), "calendar")


def _bad(message: str) -> ToolError:
    return ToolError("bad_period", message)


def _plural(n: int, unit: str) -> str:
    one, few, many = _PLURAL[unit]
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} {few}"
    return f"{n} {many}"


def _amount(n: int, unit: str) -> str:
    """«год», «3 года», «точку»: сколько назад или вперёд."""
    text = _plural(n, unit)
    if n % 10 == 1 and n % 100 != 11:
        text = f"{n} {_ACCUSATIVE.get(unit, _PLURAL[unit][0])}"
    return text.removeprefix("1 ") if n == 1 else text


def _moved(shift: int | None, unit: str, name: str) -> str:
    """«год назад от текущего периода»; без сдвига - пусто."""
    if not shift:
        return ""
    return f"{_amount(abs(shift), unit)} {'назад' if shift < 0 else 'вперёд'} от {name}"


def _int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise _bad(f"{name} должно быть целым числом.")
    return value


def _number(value: Any) -> Decimal:
    if not isinstance(value, bool) and isinstance(value, int | float | str | Decimal):
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            number = None
        if number is not None and number.is_finite():
            return number
    raise _bad("value в условии должно быть числом.")


def _condition(raw: Any, extra: frozenset[str] = frozenset()) -> tuple[str, Decimal]:
    if not isinstance(raw, dict) or set(raw) - {"op", "value"} - extra:
        raise _bad("Условие имеет вид {op, value}, других полей нет.")
    if not isinstance(raw.get("op"), str) or raw["op"] not in OPS:
        raise _bad("op: один из <, <=, >, >=, =, !=.")
    return raw["op"], _number(raw.get("value"))


def shown(keys: Sequence[str], indexes: Sequence[int]) -> str:
    """Ключи выбранных точек: соседние по оси сворачиваются в «a-b»."""
    runs: list[list[str]] = []
    previous = None
    for index in indexes:
        if previous is not None and index == previous + 1:
            runs[-1].append(keys[index])
        else:
            runs.append([keys[index]])
        previous = index
    parts = [
        run[0] if len(run) == 1
        else f"{run[0]} по {run[-1]}" if "-" in run[0] else f"{run[0]}-{run[-1]}"
        for run in runs
    ]
    if len(parts) > 8:
        parts = [*parts[:8], f"и ещё {len(parts) - 8}"]
    return ", ".join(parts)


class _Resolver:
    def __init__(self, series: Series, today: date, anchor: str | Sequence[str] | None) -> None:
        self.series = series
        self.today = today
        self.anchor = anchor
        self.cal = calendar(series)
        self.keys = [point.key for point in series.points]
        self.values = [point.value for point in series.points]
        self.all = range(len(self.keys))
        self.notes: list[str] = []
        self.whole_answer = False  # часть одна и без исключений: она и есть весь отбор

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def bounds(self) -> str:
        return f"В ряду периоды {self.keys[0]} - {self.keys[-1]}."

    def empty(self, why: str) -> ToolError:
        return ToolError("empty_period", f"{why} {self.bounds()}")

    def unknown(self, ref: str) -> ToolError:
        wanted = _key_span(ref)
        if wanted and self.cal.kind in ("calendar", "dates"):
            order = sorted(self.all, key=lambda i: (abs(self.cal.spans[i][0] - wanted[1]), -i))
            near = [self.keys[i] for i in order[:5]]
        else:
            near = get_close_matches(ref, self.keys, 5, 0) or self.keys[-5:]
        return ToolError(
            "unknown_period",
            f"Периода {ref[:40]!r} в ряду нет. Ближайшие: {', '.join(near)}. {self.bounds()}",
        )

    # --- точки отсчёта ---

    def index_span(self, i: int) -> tuple[int, int]:
        return self.cal.spans[i]

    def filled_or_all(self) -> list[int]:
        return [i for i in self.all if self.values[i] is not None] or list(self.all)

    def now(self) -> int:
        if self.cal.kind in ("model", "index"):
            raise ToolError(
                "no_calendar",
                "У этой оси нет календаря, «сейчас» определить нельзя. Назовите ключи периодов.",
            )
        t = self.today.year * 12 + self.today.month - 1
        if self.cal.kind == "dates":
            past = [i for i in self.all if self.keys[i] <= self.today.isoformat()]
            if past:
                return past[-1]
        else:
            for i in self.all:
                if self.cal.spans[i][0] <= t <= self.cal.spans[i][1]:
                    return i
        if t > self.cal.spans[-1][1]:
            index, why = self.filled_or_all()[-1], "кончается раньше сегодняшнего дня"
        elif self.cal.spans[0][0] >= t:
            index, why = self.filled_or_all()[0], "начинается позже сегодняшнего дня"
        else:
            index = max(i for i in self.all if self.cal.spans[i][0] <= t)
            why = "не содержит сегодняшней даты"
        logger.info("analyst period now clamped index=%d of=%d", index, len(self.keys))
        self.note(f"ряд {why}, вместо текущего периода взят {self.keys[index]}")
        return index

    def future_note(self) -> None:
        if self.cal.kind == "calendar":
            later = self.cal.spans[-1][0] > self.today.year * 12 + self.today.month - 1
        else:
            later = self.cal.kind == "dates" and self.keys[-1] > self.today.isoformat()
        if later:
            self.note(f"ряд идёт до {self.keys[-1]}, это позже сегодняшнего дня")

    def ref(self, raw: Any, after: int = 0) -> tuple[tuple[int, int], str]:
        """Точка отсчёта -> (отрезок месяцев, как назвать)."""
        if isinstance(raw, dict):
            index = self.at(raw, after)
            return self.index_span(index), self.keys[index]
        if type(raw) is int:
            raw = str(raw)
        if not isinstance(raw, str):
            raise _bad("Период: ключ строкой, год, start, end, now, anchor или {at: ...}.")
        if raw == "start":
            return self.index_span(0), "начала ряда"
        if raw == "end":
            self.future_note()
            return self.index_span(len(self.keys) - 1), "конца ряда"
        if raw == "now":
            index = self.now()
            return self.index_span(index), "текущего периода"
        if raw == "anchor":
            return self.anchored(), "периода прошлого ответа"
        if raw in self.keys:
            return self.index_span(self.keys.index(raw)), raw
        parsed = _key_span(raw)
        if parsed is None or parsed[0] == "model_quarter":
            raise self.unknown(raw)
        if self.cal.kind in ("model", "index"):
            raise ToolError("no_calendar", f"У этой оси нет календаря. {self.bounds()}")
        return (parsed[1], parsed[2]), raw

    def anchored(self) -> tuple[int, int]:
        keys = [self.anchor] if isinstance(self.anchor, str) else list(self.anchor or ())
        if not keys:
            raise ToolError("no_anchor", "Прошлого ответа с периодом нет. Назовите период явно.")
        spans = [self.ref(key)[0] for key in keys if key != "anchor"]
        if not spans:
            raise ToolError("no_anchor", "Прошлого ответа с периодом нет. Назовите период явно.")
        return min(lo for lo, _ in spans), max(hi for _, hi in spans)

    def at(self, raw: dict[str, Any], after: int) -> int:
        kind = raw.get("at")
        if kind not in _AT:
            raise _bad(f"at: один из {', '.join(_AT)}.")
        if kind.endswith("where"):
            op, value = _condition(raw, frozenset({"at"}))
        elif set(raw) != {"at"}:
            raise _bad(f"У at={kind} нет других полей.")
        filled = [i for i in self.all if self.values[i] is not None]
        if kind in ("min", "max"):
            if not filled:
                raise self.empty("В ряду нет значений.")
            best = (min if kind == "min" else max)(self.values[i] for i in filled)
            found = [i for i in filled if self.values[i] == best]
            if len(found) > 1:
                self.note(
                    f"значение {kind} повторяется в {shown(self.keys, found)}, взят первый период"
                )
            return found[0]
        if kind.endswith("nonzero"):
            test = [i for i in filled if self.values[i] != 0 and i >= after]
        else:
            test = [i for i in filled if i >= after and OPS[op](self.values[i], value)]
        if not test:
            raise self.empty(f"Условие {kind} не выполняется ни в одном периоде после начала.")
        return test[0] if kind.startswith("first") else test[-1]

    # --- одна часть ---

    def filters(self, part: dict[str, Any]) -> tuple[Any, list[str]]:
        tests, words = [], []
        if "part_of_year" in part:
            months, word = self.part_of_year(part["part_of_year"])
            tests.append(lambda i: self.cal.spans[i][0] % 12 + 1 in months)
            words.append(f"только {word}")
        if "where" in part:
            op, value = _condition(part["where"])
            tests.append(lambda i: self.values[i] is not None and OPS[op](self.values[i], value))
            words.append(f"где значение {op} {value}")
        if part.get("filled_only", False) is not False:
            if part["filled_only"] is not True:
                raise _bad("filled_only: true или false.")
            tests.append(lambda i: self.values[i] is not None)
            words.append("только непустые")
        return (lambda i: all(test(i) for test in tests)), words

    def part_of_year(self, raw: Any) -> tuple[range, str]:
        if type(raw) is int and 1 <= raw <= 12:
            months, size, word = range(raw, raw + 1), 1, f"месяц {raw}"
        elif isinstance(raw, str) and re.fullmatch(r"Q[1-4]|H[12]", raw):
            size = 3 if raw[0] == "Q" else 6
            start = (int(raw[1]) - 1) * size + 1
            months, word = range(start, start + size), raw
        else:
            raise _bad("part_of_year: Q1..Q4, H1, H2 или номер месяца 1..12.")
        if self.cal.kind in ("model", "index"):
            raise ToolError("no_calendar", "У этой оси нет календаря, части года не выделить.")
        if size < self.cal.step:
            raise ToolError(
                "finer_than_axis",
                f"Ряд крупнее, чем {word}: шаг {self.cal.step} мес. Берите годы или весь ряд.",
            )
        return months, word

    def unit_months(self, unit: str) -> int:
        months = _UNIT_MONTHS[unit]
        if self.cal.kind == "index" or (self.cal.kind == "model" and months > 3):
            raise ToolError(
                "no_calendar",
                "У этой оси нет календарных лет. Берите unit=value или quarter либо ключи.",
            )
        if months < self.cal.step:
            raise ToolError(
                "finer_than_axis",
                f"Единица {unit} мельче шага ряда ({self.cal.step} мес.). Возьмите unit крупнее.",
            )
        return months

    def own_unit(self) -> str:
        """Unit не назван: шаг самого ряда, а без шкалы - точка оси."""
        unit = {"year": "year", "quarter": "quarter", "month": "month",
                "model_quarter": "quarter"}.get(self.series.grain or "", "point")
        return "point" if self.cal.kind == "index" else unit

    def shift(self, span: tuple[int, int], n: int, unit: str) -> tuple[int, int]:
        if unit in ("value", "point"):
            filled = [i for i in self.all if unit == "point" or self.values[i] is not None]
            here = [p for p, i in enumerate(filled) if self.cal.spans[i][0] <= span[1]]
            position = (here[-1] if here else -1) + n
            if not 0 <= position < len(filled):
                raise self.empty("Сдвиг выводит за пределы ряда.")
            return self.index_span(filled[position])
        months = self.unit_months(unit) * n
        return span[0] + months, span[1] + months

    def part(self, part: Any) -> tuple[list[int], str]:
        if not isinstance(part, dict):
            raise _bad("Часть периода - объект с полями from, to, count, unit и т. п.")
        if extra := set(part) - _PART_FIELDS:
            raise _bad(
                f"Лишние поля: {', '.join(sorted(map(str, extra)))[:80]}. "
                f"Есть только {', '.join(sorted(_PART_FIELDS))}."
            )
        part = {key: value for key, value in part.items() if value is not None}
        if not part:
            raise _bad("Пустая часть периода.")
        unit = part.get("unit")
        if unit is not None and unit not in (*_UNIT_MONTHS, "value"):
            raise _bad("unit: year, half, quarter, month или value.")
        if part.get("direction") not in (None, "back", "forward"):
            raise _bad("direction: back или forward.")
        exclusive = part.get("exclusive", False)
        if exclusive not in (True, False):
            raise _bad("exclusive: true или false.")
        count = _int(part["count"], "count") if "count" in part else None
        shift = _int(part["shift"], "shift") if "shift" in part else None
        if count is not None and count < 1:
            raise _bad("count должно быть 1 или больше.")
        if count is not None and "to" in part:
            raise _bad("Задайте либо to, либо count, не оба.")
        if unit is not None and count is None and shift is None:
            raise _bad("unit используется только с count или shift.")
        if count is None and ("direction" in part or exclusive):
            raise _bad("direction и exclusive используются только с count.")
        if shift is not None and "from" not in part:
            raise _bad("shift сдвигает from, а from не задан.")
        if unit is None and (count is not None or shift is not None):
            unit = self.own_unit()
        keep, words = self.filters(part)
        if count is None:
            return self.ranged(part, shift, unit, keep, words)
        return self.counted(part, count, shift, unit, exclusive, keep, words)

    def ranged(self, part, shift, unit, keep, words) -> tuple[list[int], str]:
        if "from" not in part and "to" not in part:
            return [i for i in self.all if keep(i)], "; ".join(words)
        low, first = self.ref(part.get("from", "start"))
        moved = ""
        if shift is not None:
            low = self.shift(low, shift, unit)
            moved = _moved(shift, unit, first)
        after = next((i for i in self.all if self.cal.spans[i][1] >= low[0]), len(self.keys))
        high, last = self.ref(part.get("to", "end"), after)
        if low[0] > high[1]:
            raise self.empty(f"Начало ({first}) позже конца ({last}).")
        if low[0] < self.cal.spans[0][0] or high[1] > self.cal.spans[-1][1]:
            self.note(f"запрошенный отрезок шире ряда {self.keys[0]} - {self.keys[-1]}")
        chosen = [
            i for i in self.all
            if self.cal.spans[i][1] >= low[0] and self.cal.spans[i][0] <= high[1] and keep(i)
        ]
        if moved:
            first = self.keys[after]
        if first == "начала ряда" and last == "конца ряда":
            phrase = "весь ряд"
        elif first == last and not moved:
            phrase = _NOMINATIVE.get(first, first)
        else:
            # «до» с названием точки, «по» с ключом периода
            phrase = f"с {first} {'до' if last in _NOMINATIVE else 'по'} {last}"
        if moved:
            phrase += f"; начало - {moved}"
        return chosen, "; ".join([phrase, *words])

    def counted(self, part, count, shift, unit, exclusive, keep, words) -> tuple[list[int], str]:
        direction = part.get("direction")
        start = part.get("from")
        if start is None:
            if direction is None:
                raise _bad("К count нужен from или direction.")
            start = "end" if direction == "back" else "start"
        if direction is None:
            if start == "start":
                direction = "forward"
            elif start == "end" or count == 1:
                direction = "back"
            else:
                raise _bad("К count нужен direction: back или forward.")
        span, name = self.ref(start)
        moved = ""
        if shift is not None:
            span = self.shift(span, shift, unit)
            moved = _moved(shift, unit, name)
        back = direction == "back"
        if unit in ("value", "point"):
            if exclusive:
                pool = [i for i in self.all if (
                    self.cal.spans[i][1] < span[0] if back else self.cal.spans[i][0] > span[1])]
            else:
                pool = [i for i in self.all if (
                    self.cal.spans[i][0] <= span[1] if back else self.cal.spans[i][1] >= span[0])]
            if unit == "value":
                pool = [i for i in pool if self.values[i] is not None and keep(i)]
            window = pool[-count:] if back else pool[:count]
            got = len(window)
            chosen = [i for i in window if keep(i)]
        else:
            months = self.unit_months(unit)
            if back:
                edge = span[0] // months - 1 if exclusive else span[1] // months
                first, last = edge - count + 1, edge
            else:
                edge = span[1] // months + 1 if exclusive else span[0] // months
                first, last = edge, edge + count - 1
            window = [i for i in self.all if first <= self.cal.spans[i][0] // months <= last]
            blocks: dict[int, list[int]] = {}
            for i in window:
                blocks.setdefault(self.cal.spans[i][0] // months, []).append(i)
            got = len(blocks)
            self.partial(blocks, months, unit)
            chosen = [i for i in window if keep(i)]
        if got and got < count:
            self.note(f"просили {_amount(count, unit)}, в ряду есть {got}")
        edge_of_axis = (start == "end" and back) or (start == "start" and not back)
        if edge_of_axis and not exclusive and not moved:
            if start == "end":
                self.other_reading(part, count, unit, keep, chosen)
            if count == 1:
                phrase = f"{_LAST[unit][0 if back else 1]} {_PLURAL[unit][0]} ряда"
            else:
                phrase = f"{'последние' if back else 'первые'} {_plural(count, unit)} ряда"
        elif count == 1 and not exclusive:
            phrase = moved or _NOMINATIVE.get(name, name)
            if not moved and unit in _UNIT_MONTHS and _UNIT_MONTHS[unit] > self.cal.step:
                phrase = f"{_PLURAL[unit][0]}, в который входит {phrase}"
        else:
            way = "назад" if back else "вперёд"
            origin = self.keys[self.nearest(span, back)] if moved else name
            phrase = f"{_amount(count, unit)} {way} от {origin}"
            if exclusive:
                phrase += " (не включая)"
            if moved:
                phrase += f"; точка отсчёта - {moved}"
        return chosen, "; ".join([phrase, *words])

    def other_reading(self, part, count, unit, keep, chosen: list[int]) -> None:
        """«Последние N» у ряда с прогнозом: рядом с концом ряда назвать счёт от сегодня."""
        if not self.whole_answer:
            logger.info("analyst period reading=skipped reason=part_of_selection")
            return
        if self.cal.kind == "calendar":
            begun = self.cal.spans[0][0] <= self.today.year * 12 + self.today.month - 1
        else:
            begun = self.cal.kind == "dates" and self.keys[0] <= self.today.isoformat()
        if not begun:
            return
        twin = _Resolver(self.series, self.today, None)
        part = {**part, "from": "now", "direction": "back"}
        other, _ = twin.counted(part, count, None, unit, False, keep, [])
        if other and other != chosen:
            logger.info("analyst period reading=two unit=%s count=%d", unit, count)
            self.note(
                f"ответ строй на этих периодах, {shown(self.keys, chosen)}: «последние» значит "
                f"от конца ряда. Одной фразой добавь, что если человек имел в виду счёт от "
                f"сегодняшнего дня, это {shown(self.keys, other)}"
            )

    def nearest(self, span: tuple[int, int], back: bool) -> int:
        """Крайняя точка ряда внутри отрезка отсчёта, чтобы назвать её ключом."""
        inside = [i for i in self.all if (
            self.cal.spans[i][0] <= span[1] if back else self.cal.spans[i][1] >= span[0])]
        if not inside:
            return 0 if back else len(self.keys) - 1
        return inside[-1] if back else inside[0]

    def partial(self, blocks: dict[int, list[int]], months: int, unit: str) -> None:
        """Крупная единица на мелком ряде: называем неполные годы, кварталы."""
        size = months // self.cal.step
        if self.cal.kind == "dates" or size < 2:
            return
        for block, found in blocks.items():
            if len(found) < size:
                year, part = divmod(block * months, 12)
                label = {12: f"{year} год", 6: f"{year}H{part // 6 + 1}",
                         3: f"{year}Q{part // 3 + 1}"}[months]
                if self.cal.kind == "model":
                    label = f"квартал модели {self.keys[found[0]]}"
                self.note(f"{label} неполный: в ряду {len(found)} из {size}")

    # --- весь период ---

    def resolve(self, period: Any) -> tuple[list[int], str]:
        if period is None:
            return list(self.all), "весь ряд"
        if isinstance(period, list):
            period = {"parts": period}
        if not isinstance(period, dict) or not period:
            raise _bad("period: null, объект или список частей.")
        body = dict(period)
        exclude = body.pop("exclude", None)
        if "keys" in body:
            if set(body) != {"keys"} or not isinstance(body["keys"], list) or not body["keys"]:
                raise _bad("keys - непустой список ключей, без from, count и parts.")
            chosen = set()
            for key in body["keys"]:
                key = str(key) if type(key) is int else key
                if not isinstance(key, str):
                    raise _bad("keys - список строк.")
                if key not in self.keys:
                    raise self.unknown(key)
                chosen.add(self.keys.index(key))
            words = ["перечисленные периоды"]
        elif "parts" in body or body:
            if "parts" in body and set(body) != {"parts"}:
                raise _bad("Рядом с parts бывает только exclude.")
            parts = body.get("parts", [body])
            if not isinstance(parts, list) or not 0 < len(parts) <= 20:
                raise _bad("parts - список от 1 до 20 частей.")
            chosen, words = set(), []
            self.whole_answer = len(parts) == 1 and exclude is None
            for part in parts:
                found, phrase = self.part(part)
                if not found:
                    raise self.empty("Под условия части не подошёл ни один период.")
                chosen.update(found)
                words.append(phrase)
        else:
            chosen, words = set(self.all), ["весь ряд"]
        if exclude is not None:
            words.append(self.exclude(exclude, chosen))
        if not chosen:
            raise self.empty("После исключений не осталось периодов.")
        return sorted(chosen), "; ".join(filter(None, words)) or "весь ряд"

    def exclude(self, exclude: Any, chosen: set[int]) -> str:
        if not isinstance(exclude, list) or len(exclude) > 100:
            raise _bad("exclude - список ключей или частей.")
        names, parts = [], []
        for item in exclude:
            if isinstance(item, dict) and "at" not in item:
                found, name = self.part(item)
                parts.append(f"без части: {name}")
            else:
                (low, high), name = self.ref(item)
                names.append(name)
                found = [
                    i for i in self.all
                    if self.cal.spans[i][1] >= low and self.cal.spans[i][0] <= high
                ]
            if not found:
                self.note(f"в ряду нет {name}, исключать нечего")
            chosen.difference_update(found)
        if names:
            parts.insert(0, f"кроме {', '.join(names)}")
        return "; ".join(parts)


def resolve(
    period: Any,
    series: Series,
    today: date,
    anchor: str | Sequence[str] | None = None,
) -> Selection:
    """Выбрать периоды ряда по структуре от модели. anchor - периоды прошлого ответа."""
    try:
        if not series.points:
            raise ToolError("empty_period", "В ряду нет ни одного периода.")
        resolver = _Resolver(series, today, anchor)
        indexes, words = resolver.resolve(period)
    except ToolError as error:
        logger.info("analyst period refused code=%s points=%d", error.code, len(series.points))
        raise
    keys = resolver.keys
    return Selection(
        tuple(keys[i] for i in indexes),
        f"{shown(keys, indexes)}, {words}",
        tuple(resolver.notes),
    )
