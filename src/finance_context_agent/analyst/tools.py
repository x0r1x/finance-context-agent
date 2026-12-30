"""Инструменты аналитика для LLM: поиск, чтение, сортировка, расчёт, трасса, обзор.

Модель передаёт закрытую структуру и вопрос человека сюда не попадает; считает всегда код.
``Toolbox`` живёт один ход одного человека: помнит результаты ``t1``, ``t2`` и их ряды.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal
from itertools import pairwise
from typing import Any

from finance_context_agent.analyst import defects, variants
from finance_context_agent.analyst import formula as formulas
from finance_context_agent.analyst.book import (
    Book,
    col_name,
    constant,
    load_book,
    parse_rect,
    read_cells,
    resolved,
    split_cell,
)
from finance_context_agent.analyst.calc import calculate
from finance_context_agent.analyst.periods import calendar, resolve
from finance_context_agent.analyst.series import Point, Series, ToolError
from finance_context_agent.analyst.stats import describe, tidy
from finance_context_agent.finance.audit import check as finance_check
from finance_context_agent.finance.common import _classify_word
from finance_context_agent.finance.controls import PARTIAL as finance_partial

logger = logging.getLogger(__name__)

RESULT_LIMIT = 6000
TRACE_NODES = 40
_RANGE_CELLS = 5000
# Ячейки вне строк книги: сколько дочитать по адресу за один вызов, сразу и за какое время.
_OUTSIDE_LIMIT, _OUTSIDE_PARALLEL, _OUTSIDE_SECONDS = 20, 2, 20.0
_OUTSIDE_NOTE = "вне строк книги, прочитана по адресу"
# Число в пояснении проверки: не часть кода проверки (I09) и не часть адреса.
_TEXT_NUMBER = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?")
_ORDINARY = ("cached", "zero", "not_applicable")
# Отказы периода, из-за которых в сортировке пропускается ряд, а не весь вызов.
_ROW_PERIOD_CODES = frozenset(
    {"unknown_period", "empty_period", "finer_than_axis", "no_calendar", "no_anchor"}
)
_UNREAD_SHEETS = (
    "строк этих листов в контексте нет: они не прочитаны, что на них - неизвестно. Не говори про "
    "них «нет» или «соответствует»; пояснения вне таблиц тоже могли не прочитаться."
)
_SINGLES_SHOWN = (20, 8, 4, 2)  # значений вне периодов на строку по уровням тесноты
_STATUS_WORDS = {
    "empty": "пусто",
    "unread": "не прочитано",
    "formula_blank": "формула без значения",
    "error": "ошибка в ячейке",
    "text": "не число",
}


# --- схемы ------------------------------------------------------------------------------------


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_TEXT = {"type": "string"}
_PERIOD = {
    "type": ["object", "array"],
    "description": (
        'Отбор периодов; без него весь ряд. {"keys":["2019","2021Q3"]} - явный список. Иначе '
        'часть или {"parts":[часть,...],"exclude":[часть или ключ,...]}. Часть: from, to '
        '("start"|"end"|"now"|"anchor"|ключ|год|{"at":"first_nonzero|last_nonzero|min|max|'
        'first_where|last_where","op":"<","value":0}), count, direction (back|forward), '
        "unit (year|half|quarter|month|value), shift, exclusive, filled_only, "
        'where {op,value}, part_of_year (Q1..Q4, H1, H2, 1..12). "Последние 5 лет": '
        '{"from":"end","count":5,"direction":"back","unit":"year"}.'
    ),
}
_ROWS = {"type": "array", "items": _TEXT, "minItems": 1}
_WHERE = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "=", "!="]},
        "value": {"type": "number"},
    },
    "required": ["op", "value"],
    "additionalProperties": False,
}

ANALYST_TOOLS: list[dict[str, Any]] = [
    _schema(
        "find_rows",
        "Найти строки книги по подписям. Дай сразу 3-6 формулировок одного показателя: "
        "по-русски, по-английски, сокращением. Возвращает ref, лист, единицу, охват, первое "
        "и последнее значение; values_without_period - значения вне периодов (вводные, итоги).",
        {
            "queries": {**_ROWS, "maxItems": 8},
            "sheet": _TEXT,
            "limit": {"type": "integer", "minimum": 1, "maximum": 30},
        },
        ["queries"],
    ),
    _schema(
        "read_rows",
        "Прочитать ряды по ref: значения по периодам с адресами, динамика, формула и из чего "
        "она состоит.",
        {"rows": {**_ROWS, "maxItems": 10}, "period": _PERIOD},
        ["rows"],
    ),
    _schema(
        "rank_rows",
        "Отобрать и отсортировать строки листа, раздела или списка по значению или изменению. "
        "Разные единицы идут отдельными группами, строки-итоги отдельно.",
        {
            "sheet": _TEXT,
            "section": _TEXT,
            "rows": {**_ROWS, "maxItems": 100},
            "by": {
                "type": "string",
                "enum": ["value", "change", "change_pct", "abs", "min", "max"],
            },
            "period": _PERIOD,
            "order": {"type": "string", "enum": ["desc", "asc"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 25},
            "where": _WHERE,
            "include_totals": {"type": "boolean"},
        },
        ["by"],
    ),
    _schema(
        "calc",
        "Посчитать одно выражение по рядам: + - * /, ** (степень с числом), "
        "prev, lag, abs, min, max, round, cum, sum, avg, "
        'first, last, at(x,"2021") или x@2021, year, year_end, when(cond,a,b). '
        'fix(x,"2026Q3",-1.5) - ряд с исправленным значением одного периода (вложенный - для '
        "нескольких). Число, прибавленное к денежному ряду, берётся в каждом периоде: разовую "
        "поправку задавай fix, правда ежепериодное число - each(3). rows: имя -> ref строки "
        "(r417) или прежнего результата (t2.result); сам ref можно писать прямо в выражении. "
        "Значение вне периодов - число: ref строки, где оно одно, или адрес (Лист!C27).",
        {
            "expression": _TEXT,
            "rows": {"type": "object", "additionalProperties": _TEXT},
            "period": _PERIOD,
            "title": _TEXT,
        },
        ["expression"],
    ),
    _schema(
        "trace",
        "Связи строки или ячейки по формулам: знаки, значения, адреса, константы. direction "
        "inputs - от чего показатель зависит, из чего состоит, что на него влияет, откуда "
        "взялся. direction used_by - на что показатель влияет сам, куда идёт дальше.",
        {
            "row": _TEXT,
            "cell": _TEXT,
            "direction": {"type": "string", "enum": ["inputs", "used_by"]},
            "period": _PERIOD,
            "depth": {"type": "integer", "minimum": 1, "maximum": 4},
        },
        ["direction"],
    ),
    _schema(
        "book_overview",
        "Обзор книги: листы, шкалы периодов, разделы, число строк, пустые значения, "
        "строки-проверки.",
        {"sheet": _TEXT},
        [],
    ),
]

# Названия проверок пакета finance. Держим здесь: модель выбирает код до того, как пакет вызван.
CHECKS = {
    "I01": "баланс: активы = обязательства + капитал",
    "I02": "нераспределённая прибыль: начало + чистая прибыль - дивиденды = конец",
    "I03": "деньги: начало + поток = конец, перенос остатка",
    "I04": "выручка = сумма составляющих",
    "I05": "валовая прибыль = выручка - себестоимость",
    "I06": "EBIT = EBITDA - амортизация",
    "I07": "амортизация одна и та же во всех отчётах",
    "I08": "оборотный капитал против строки его изменения",
    "I09": "долг: начало + выдача - погашение = конец",
    "I10": "проценты против ставки и долга",
    "I11": "налог против прибыли",
    "I12": "дивиденды уменьшают капитал",
    "I13": "сценарии",
    "I14": "CAPEX и график инвестиций",
    "I15": "DSCR = CFADS / платежи по долгу",
    "I16": "год и его кварталы или месяцы",
    "I17": "долг в конце горизонта равен нулю",
    "I18": "числа внутри ряда формул",
    "F01": "динамика и падения выручки",
    "F02": "EBITDA и маржинальность",
    "F03": "убытки и отрицательная EBITDA",
    "F04": "операционный и свободный поток",
    "F05": "оборотный капитал к выручке",
    "F06": "долговая нагрузка (долг / EBITDA)",
    "F07": "покрытие процентов и долга (DSCR, ICR, LLCR)",
    "F08": "ликвидность и минимум денег",
    "F09": "крупнейшее погашение",
    "F10": "проценты и ставка во времени",
    "F11": "прогноз против собственной истории",
    "F12": "как вместе движутся выручка, EBITDA, долг, потоки",
    "F13": "дивиденды и вложения против потока",
    "F14": "запас устойчивости",
}
_PERIOD_KEY = {"type": "string"}
_TERM = {
    "type": "object",
    "properties": {
        "row": _TEXT,
        "sign": {"type": "string", "enum": ["+", "-"]},
        "previous": {"type": "boolean"},
    },
    "required": ["row", "sign"],
    "additionalProperties": False,
}
ANALYST_TOOLS += [
    _schema(
        "check",
        "Финансовые проверки книги, одна или несколько сразу: codes. Либо своё равенство: "
        "total = сумма terms со знаками (previous - значение прошлого периода). Ряды левой и "
        "правой части, расхождения и коэффициенты берутся в calc по именам из ответа. rows "
        "заменяет строку роли (DEBT_EOP и т. п.) на ref. period - год или ключ периода. Коды: "
        + "; ".join(f"{code} {name}" for code, name in CHECKS.items())
        + ".",
        {
            "codes": {
                "type": "array",
                "items": {"type": "string", "enum": list(CHECKS)},
                "minItems": 1,
                "maxItems": 32,
            },
            "terms": {"type": "array", "items": _TERM, "minItems": 1, "maxItems": 20},
            "total": _TEXT,
            "rows": {"type": "object", "additionalProperties": _TEXT},
            "period": _PERIOD_KEY,
        },
        [],
    ),
    _schema(
        "audit",
        "Все применимые финансовые проверки книги и сигналы разом.",
        {"period": _PERIOD_KEY},
        [],
    ),
]
_PARAMETERS = {t["function"]["name"]: t["function"]["parameters"] for t in ANALYST_TOOLS}
_TYPES = {
    "string": str,
    "object": dict,
    "array": list,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}


def _check(value: Any, schema: dict[str, Any], where: str) -> None:
    """Проверка аргументов по схеме инструмента. Лишнее и чужой тип - ошибка, а не пропуск."""
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds or []
    fits = any(
        isinstance(value, _TYPES[k]) and (k == "boolean" or not isinstance(value, bool))
        for k in kinds
    )
    if kinds and not fits:
        raise ToolError("bad_args", f"{where}: нужен тип {' или '.join(kinds)}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("bad_args", f"{where}: допустимо {', '.join(schema['enum'])}.")
    if isinstance(value, str) and (not value.strip() or len(value) > 500):
        raise ToolError("bad_args", f"{where}: нужна непустая строка до 500 знаков.")
    if "minimum" in schema and not schema["minimum"] <= value <= schema["maximum"]:
        raise ToolError("bad_args", f"{where}: от {schema['minimum']} до {schema['maximum']}.")
    if isinstance(value, list) and "items" in schema:
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 1000):
            raise ToolError(
                "bad_args",
                f"{where}: от {schema.get('minItems', 0)} до {schema.get('maxItems')} элементов.",
            )
        for item in value:
            _check(item, schema["items"], f"{where}[]")
    if isinstance(value, dict) and "additionalProperties" in schema:
        known = schema.get("properties", {})
        extra = schema["additionalProperties"]
        if missing := [name for name in schema.get("required", []) if name not in value]:
            raise ToolError("bad_args", f"{where}: не хватает поля {', '.join(missing)}.")
        for name, item in value.items():
            if name in known:
                _check(item, known[name], name)
            elif extra is False:
                raise ToolError(
                    "bad_args",
                    f"{where}: неизвестное поле «{name}». Допустимы: {', '.join(known) or 'нет'}.",
                )
            else:
                _check(item, extra, f"{where}.{name}")


# --- числа, которые видела модель -------------------------------------------------------------


class Num(float):
    """Значение в результате: для JSON это число, для проверки ответа - ещё и адрес."""

    exact: Decimal
    cell: str
    key: str
    ref: str

    def __new__(cls, value: Decimal, *, cell: str = "", key: str = "", ref: str = "") -> Num:
        number = super().__new__(cls, value)
        number.exact, number.cell, number.key, number.ref = value, cell, key, ref
        return number


def _num(value: Any, *, cell: str = "", key: str = "", ref: str = "") -> Any:
    if value is None:
        return None
    return Num(value, cell=cell, key=key, ref=ref)


def _plain(value: Any) -> Any:
    """Ответ ``describe`` и расчёта - в JSON: Decimal становится ``Num``."""
    if isinstance(value, Decimal):
        return Num(value)
    if isinstance(value, dict):
        cell = value.get("cell") or (value.get("cells") or [""])[0]
        key = value.get("key") or (value.get("keys") or [""])[0]
        return {
            k: Num(v, cell=cell, key=key) if isinstance(v, Decimal) else _plain(v)
            for k, v in value.items()
            # У вычисленного ряда адресов нет: пустые поля не показываем.
            if not (k in {"cell", "cells"} and not any(v))
        }
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def _seen(node: Any, ref: str, found: list[dict[str, Any]], field_name: str = "") -> None:
    if isinstance(node, Num):
        found.append(
            {
                "value": node.exact,
                "cell": node.cell,
                "key": node.key,
                "ref": node.ref or ref,
                "computed": not node.cell,
                "field": field_name,
            }
        )
    elif isinstance(node, bool):
        return
    elif isinstance(node, int | float):
        found.append(
            {
                "value": Decimal(str(node)),
                "cell": "",
                "key": "",
                "ref": ref,
                "computed": True,
                "field": field_name,
            }
        )
    elif isinstance(node, dict):
        for name, item in node.items():
            if name != "level":  # глубина трассы - не число книги
                _seen(item, str(node.get("ref") or ref), found, name)
    elif isinstance(node, list):
        for item in node:
            _seen(item, ref, found, field_name)


# --- размер результата ------------------------------------------------------------------------


def _size(payload: Any) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def _lists(node: Any) -> Iterable[list]:
    if isinstance(node, dict):
        for item in node.values():
            yield from _lists(item)
    elif isinstance(node, list):
        yield node
        for item in node:
            yield from _lists(item)


def _copy(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _copy(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_copy(v) for v in node]
    return node


def _clip(node: Any, length: int) -> Any:
    if isinstance(node, str):
        return node if len(node) <= length else node[: length - 1] + "…"
    if isinstance(node, dict):
        return {k: _clip(v, length) for k, v in node.items()}
    if isinstance(node, list):
        return [_clip(v, length) for v in node]
    return node


def _fit(build: Callable[[int], dict[str, Any]], hint: str) -> tuple[dict[str, Any], bool]:
    """``build(уровень)`` отдаёт всё короче; что не влезло и на последнем - режем по спискам."""
    for level in range(4):
        payload = build(level)
        if _size(payload) <= RESULT_LIMIT - 300:
            if level:
                payload["truncated"] = True
                payload["hint"] = hint
            return payload, bool(level)
    payload = _copy(payload)
    payload["truncated"] = True
    payload["hint"] = hint
    # Ни один код проверки не выпадает: записи отчёта с конца (нарушенные стоят первыми и уходят
    # последними) сворачиваются в «код: статус», списки кодов ниже не режутся.
    checks = payload.get("checks")
    folded = 0
    while checks and "status" in checks[-1] and _size(payload) > RESULT_LIMIT - 300:
        entry = checks.pop()
        payload.setdefault("other_checks", {})[entry["code"]] = entry["status"].split(" - ")[0]
        folded += 1
    if folded:
        logger.info("analyst report checks=folded count=%d reason=too_large", folded)
    while _size(payload) > RESULT_LIMIT:
        longest = max(
            (
                x
                for x in _lists(payload)
                if len(x) > 2 and all(x is not payload.get(k) for k in ("passed", "small_gaps"))
            ),
            key=_size,
            default=None,
        )
        if longest is None:
            break
        del longest[max(2, len(longest) * 2 // 3) :]
    length = 400
    while _size(payload) > RESULT_LIMIT and length >= 25:
        payload = _clip(payload, length)
        length //= 2
    if _size(payload) > RESULT_LIMIT:
        raise ToolError("too_large", f"Результат не помещается. {hint}")
    return payload, True


# --- текст проверки ----------------------------------------------------------------------------

# Где в тексте проверки начинается «чего не смотрели»: эти куски finance дописывает в конец.
# shortcut: пока у проверки нет полей gaps/edges, пропуски берём из хвоста её текста.
_SKIPPED = re.compile(
    r"Не проверено:|Без сверки|Часть ячеек не|Не сверены периоды|Строка «[^»]{0,80}» \([^)]*\) не "
)
_LISTED = re.compile(r"(?:19|20)\d\d(?: Q\d)?: ")


_NO_THRESHOLD = "порог не задан"
_THRESHOLD_HINT = "порог проверка не нашла, поищи его среди вводных"


def _is_indicator(series: Series) -> bool:
    """Коэффициент или ставка, без единицы - ряд с дробными числами. Номера периодов,
    целые счётчики и флаги 0/1 порогом не проверяют."""
    values = [p.value for p in series.points if p.value is not None]
    numbering = len(values) > 1 and all(b - a == 1 for a, b in pairwise(values))
    if numbering or set(values) <= {0, 1}:
        return False
    fractional = any(v != v.to_integral_value() for v in values)
    return series.kind in ("ratio", "rate") or (series.kind is None and fractional)


def _thresholds(book: Book, involved: set[str]) -> list[str]:
    """С каким числом вне периодов формулы книги сравнивают показатели: это и есть пороги.
    Первыми - по строкам проверки (``involved`` - их row_key)."""
    found: dict[tuple[str, str], str] = {}
    for cell, text in book._formulas.items():
        sheet, _ = split_cell(cell)
        for left, sign, right in formulas.comparisons(text):
            sides = []
            for ref in (left, right):
                rect = parse_rect(ref, sheet)
                if rect and (rect[1], rect[2]) == (rect[3], rect[4]):
                    sides.append(f"{rect[0]}!{col_name(rect[1])}{rect[2]}")
            if len(sides) != 2:
                continue
            first, second = sides
            if book.single(first) is not None:  # порог пишем справа
                first, second, sign = second, first, sign.translate(str.maketrans("<>", "><"))
            single, ref = book.single(second), book.row_of(first)
            if single is None or single.value is None or ref is None or book.single(first):
                continue
            if not _is_indicator(book.row(ref)):
                continue
            own = book.row(book.row_of(second)).label
            found.setdefault(
                (ref, second),
                f"«{book.row(ref).label[:60]}» {sign} {second} = {single.text[:20]} («{own[:60]}»)",
            )
    ordered = sorted(found, key=lambda key: book.meta[key[0]].row_key not in involved)
    return [found[key] for key in ordered[:4]]


def _split_detail(check: dict[str, Any]) -> tuple[str, list[str]]:
    detail = str(check.get("detail") or "")
    marks = [m.start() for m in _SKIPPED.finditer(detail)]
    body = detail[: marks[0]].strip() if marks else detail
    skipped: list[str] = []
    if "gaps" in check or "edges" in check:
        gaps = check.get("gaps") or []
        skipped += [gaps] if isinstance(gaps, str) else [str(x) for x in gaps]
        if edges := check.get("edges"):
            # Метки периодов - одним пунктом: по одной их счёт вытеснял бы причины.
            named = edges if isinstance(edges, str) else ", ".join(str(x) for x in edges)
            skipped.append(f"не сверены периоды: {named}")
    else:
        ends = [*marks[1:], len(detail)] if marks else []
        for a, b in zip(marks, ends, strict=True):
            chunk = detail[a:b].strip()
            # Несколько пропусков после одного «Не проверено:» - каждый отдельным пунктом.
            many = chunk.startswith("Не проверено:")
            skipped += chunk.split("; ") if many else [chunk]
    return body, skipped


def _body(body: str, status: str, limit: int) -> str:
    """Режется норма: сплошной перечень периодов без расхождений уходит в конец, короткие
    выводы остаются целыми, длинные куски теряют середину."""
    parts = [p.strip() for p in body.split("||") if p.strip()]
    if status not in _PASSED:
        parts.sort(
            key=lambda p: len(_LISTED.findall(p)) >= 4 and not re.search("против|дельта", p)
        )
    spare, left = limit, len(parts)
    room = {}
    for i in sorted(range(len(parts)), key=lambda i: len(parts[i])):
        room[i] = min(len(parts[i]), spare // left)
        spare, left = spare - room[i], left - 1
    for i, part in enumerate(parts):
        if len(part) > room[i]:
            head = max(1, room[i] * 2 // 3)
            parts[i] = f"{part[:head]}…{part[len(part) - max(0, room[i] - head) :]}"
    return " || ".join(parts)


def _counted(items: list[str], keep: int, length: int) -> list[str]:
    shown = [_clip(item, length) for item in items[:keep]]
    return shown + ([f"ещё {len(items) - keep}"] if len(items) > keep else [])


# --- слова и подписи --------------------------------------------------------------------------


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", _fold(text))


def _matches(word: str, vocabulary: list[str]) -> dict[str, float]:
    """Слова книги, похожие на слово запроса: то же, другое окончание, опечатка."""
    found: dict[str, float] = {}
    for other in vocabulary:
        if other == word:
            found[other] = 1.0
            continue
        if word.isdigit() or len(word) < 4 or len(other) < 3:
            continue
        common = 0
        for a, b in zip(word, other, strict=False):
            if a != b:
                break
            common += 1
        if common >= max(3, min(len(word), len(other)) - 2) and abs(len(word) - len(other)) <= 4:
            found[other] = 0.9
    if len(word) >= 4 and not word.isdigit():
        for other in difflib.get_close_matches(word, vocabulary, n=8, cutoff=0.8):
            found.setdefault(other, 0.7)
    return found


@dataclass
class _Words:
    label: list[frozenset[str]]
    path: list[frozenset[str]]
    sheet: list[frozenset[str]]
    vocabulary: list[str]


def _index(book: Book) -> _Words:
    if book.words is None:
        label = [frozenset(_words(s.label)) for s in book.rows]
        path = [frozenset(_words(" ".join(s.path))) for s in book.rows]
        sheet = [frozenset(_words(s.sheet)) for s in book.rows]
        vocabulary = sorted(set().union(*label, *path, *sheet))
        book.words = _Words(label, path, sheet, vocabulary)
    return book.words


def _filled(series: Series) -> list[Point]:
    return [p for p in series.points if p.value is not None]


# Ref прямо в выражении: строка книги или ряд прежнего результата. Строки в кавычках - мимо.
_REF_IN_TEXT = re.compile(r"(\\?[\"'][^\"']*\\?[\"'])|(?<![\w.])(r\d+|t\d+(?:\.\w+)+)(?![\w.])")


def _named_refs(expression: str, rows: dict[str, str]) -> tuple[str, dict[str, str]]:
    """``r46 - t9.I03.gap`` без ``rows``: имя берём из самого ref, занятое имя не трогаем."""

    def name(m: re.Match) -> str:
        ref = m[2]
        if ref is None or ref in rows:
            return m[0]
        alias = ref.replace(".", "_")
        while rows.get(alias, ref) != ref:
            alias += "_"
        rows[alias] = ref
        return alias

    return _REF_IN_TEXT.sub(name, expression), rows


# Вся формула - одна сумма: только тогда верный итог получается заменой слагаемого.
_ONE_SUM = re.compile(r"(?i)\s*=?\s*SUM\([^()]*\)\s*")
# Шапку и пометки парсер отдаёт не все: чего не прочитали, того не называем отсутствующим.
_NOT_MARKED = "пометка не прочитана, в книге она может быть"
_NO_SCALE = "масштаб не указан в прочитанных данных"
_SEGMENTS = 6


def _segments(pairs: list[tuple[str, str]]) -> list[list[str]]:
    """``(период, признак)`` подряд - в отрезки ``[с, по, признак]``."""
    out: list[list[str]] = []
    for key, kind in pairs:
        if out and out[-1][2] == kind:
            out[-1][1] = key
        else:
            out.append([key, key, kind])
    # shortcut: пёстрый ряд показываем краями.
    if len(out) <= _SEGMENTS:
        return out
    half = _SEGMENTS // 2
    return [*out[:half], [out[half][0], out[-half - 1][1], "и ещё смены"], *out[-half:]]


def _basis(series: Series) -> dict[str, Any]:
    """Откуда числа ряда и что книга сама говорит про факт и прогноз.

    Календарь фактом период не делает: пометка - только из подписи периода, раздела или листа.
    """
    filled = [p for p in series.points if p.value is not None]
    how = _segments([(p.key, "формула" if p.formula else "введено числом") for p in filled])
    words = {"ACTUAL": "факт", "FORECAST": "прогноз"}
    marked = [(p.key, words[c]) for p in filled if (c := _classify_word(p.text))]
    mark: Any = _segments(marked) if marked else _NOT_MARKED
    if not marked:
        for where, text in (*(("разделу", p) for p in series.path), ("листу", series.sheet)):
            if found := _classify_word(text):
                mark = f"{words[found]} (по {where})"
                break
    return {"segments": how, "mark": mark}


def _ended(series: Series, today: date) -> str:
    """Ряд кончился раньше сегодняшнего дня: его последнее значение - не «сейчас»."""
    cal = calendar(series)
    filled = [i for i, p in enumerate(series.points) if p.value is not None]
    if cal.kind not in ("calendar", "dates") or not filled:
        return ""
    if cal.spans[filled[-1]][1] >= today.year * 12 + today.month - 1:
        return ""
    end = series.points[filled[-1]].key
    return f"числа в ряду есть только до {end}: это не сегодняшнее значение"


def _is_difference(item: dict[str, Any], record: Record | None) -> bool:
    """Разность («первое минус второе»): её знак - договорённость, в тексте пишут и величину."""
    if item["ref"].endswith(".gap"):
        return True
    if record is None or not item["computed"]:
        return False
    if record.tool in ("check", "audit"):
        return not item["field"]  # числа из пояснения проверки
    if record.tool != "calc":
        return False
    # Вычитание двух величин: минус после имени, числа или скобки (строки в кавычках - мимо).
    bare = re.sub(r"\\?[\"'][^\"']*\\?[\"']", "x", str(record.payload.get("expression", "")))
    return bool(re.search(r"[\w)]\s*-", bare))


def _unit(series: Series) -> str:
    scale = {Decimal(1000): "тыс.", Decimal(1_000_000): "млн", Decimal(1_000_000_000): "млрд"}
    currency = series.currency or ""
    if series.kind == "rate":
        return "доля (0.12 = 12%)"
    if series.kind == "ratio":
        return "коэффициент"
    if series.kind == "percent":
        return "проценты или п.п."
    if series.kind == "price":
        unit = "/".join(x for x in (currency or "цена", series.unit_per) if x)
        return f"{scale.get(series.scale, '')} {unit}".strip()
    if series.kind == "money":
        if series.scale is None:
            return f"{currency or 'деньги'}, {_NO_SCALE}"
        return f"{scale.get(series.scale, '')} {currency or 'деньги'}".strip()
    if series.unit_text:
        return series.unit_text
    if series.scale in scale:
        return f"{scale[series.scale]} (единица не прочитана)"
    return "не прочитана"


def _section(series: Series) -> str:
    # Раздел бывает целым абзацем пояснения.
    return _clip(" / ".join(series.path[-2:]), 80)


def _numbers(series: Series) -> list[Decimal]:
    """Все числа строки: по периодам и вне их."""
    return [x.value for x in (*series.points, *series.singles) if x.value is not None]


def _has_value(series: Series) -> bool:
    """Есть непустое значение вне периодов (не примечание), пусть и непрочитанное."""
    return any(s.role == "unread" or (s.role == "value" and s.text) for s in series.singles)


def _blank_note(series: Series) -> str:
    """Пустая строка с единицей и без формул - не доказательство, что числа в книге нет."""
    filled = any(p.value is not None or p.formula for p in series.points)
    if not series.unit_text or series.singles or filled:
        return ""
    return "значений по периодам нет; число вне периодов парсер мог не отдать"


def _single(point: Point, ref: str) -> list[Any]:
    """Как точка ряда: колонка, значение, адрес; не число - что стоит вместо него."""
    row = [point.key[:60], _num(point.value, cell=point.cell, ref=ref)]
    row.append(point.cell.rpartition("!")[2])
    if point.role == "unread":
        formula = (point.formula or "")[:80]
        return [*row, f"значение есть (формула {formula}), число не прочитано"]
    if point.value is None:
        blank = "формула без значения" if point.formula else _STATUS_WORDS["empty"]
        row.append(point.text[:160] or blank)
    if point.role != "value":
        row.append("примечание")
    return row


def _singles(series: Series, keep: int) -> dict[str, Any]:
    if not series.singles:
        return {}
    # Числа вперёд: при обрезке примечания выпадают раньше значений.
    ordered = sorted(series.singles, key=lambda s: (s.role != "value", s.value is None))
    shown = [_single(s, series.ref) for s in ordered[:keep]]
    out: dict[str, Any] = {"values_without_period": shown}
    if len(ordered) > keep:
        out["values_without_period_not_shown"] = len(ordered) - keep
    return out


def _unread(book: Book) -> dict[str, Any]:
    if not book.unread_sheets:
        return {}
    return {"unread_sheets": book.unread_sheets[:20], "unread_note": _UNREAD_SHEETS}


def _formula_issues(book: Book) -> list[defects.Issue]:
    try:
        return defects.issues(book, defects.from_formulas(book))
    except Exception as exc:  # добавка к отчёту: проверки finance не теряем
        logger.warning("analyst defects formulas=failed reason=%s", type(exc).__name__)
        return []


def _value_at(point: Point, ref: str) -> list[Any]:
    return [point.key, _num(point.value, cell=point.cell, key=point.key, ref=ref)]


_UNREAD_ROW = "значения строки не прочитаны полностью (не совпала ось периодов): это не пусто"


_VARIANTS = 4


def _variants(book: Book, series: Series, points: list[Point]) -> list[dict[str, Any]]:
    """Другие строки того же показателя с другими числами: они могут менять вывод."""
    if not series.ref.startswith("r"):
        return []
    keys = [p.key for p in points]
    found = []
    for other in variants.family(book, series):
        shown = [p for p in _filled(other) if p.key in keys] or _filled(other)
        lowest = min(shown, key=lambda p: p.value)
        found.append(
            {
                "ref": other.ref,
                "label": other.label,
                "sheet": other.sheet,
                "formulas": any(p.formula for p in shown),
                "min": _value_at(lowest, other.ref),
                **({"values": [_value_at(p, other.ref) for p in shown]}
                   if len(shown) <= 12 else {}),
            }
        )
        if len(found) == _VARIANTS:
            break
    return found


def _keys(series: Series) -> set[str]:
    return {point.key for point in series.points}


def _apart_note(book: Book, series: Series) -> str:
    others = ", ".join(
        f"{book.row(ref).grain or 'другая длина'} ({ref})" for ref in book.siblings[series.ref]
    )
    return (
        f"это ряд {series.grain or 'своей длины'}; в той же строке отдельно идут: {others}. Разные "
        "длины не смешивай; если длина в вопросе не названа, бери мелкую и скажи это."
    )


def _coverage(series: Series) -> str:
    filled = _filled(series)
    span = f"{series.points[0].key}..{series.points[-1].key}" if series.points else "нет периодов"
    return f"{span}, точек {len(series.points)}, с числом {len(filled)}"


def _signature(series: Series, keys: Iterable[str] | None = None) -> tuple:
    wanted = None if keys is None else set(keys)
    # Без периодов ряды различают только сами значения.
    alone = () if series.points else tuple((s.key, s.value, s.text) for s in series.singles)
    return (
        alone,
        series.grain,
        series.kind,
        series.currency,
        series.scale,
        tuple(
            (p.key, p.value)
            for p in series.points
            if p.value is not None and (wanted is None or p.key in wanted)
        ),
    )


def _collapse(found: list[tuple[Series, Any]]) -> list[tuple[Series, Any, list[Series]]]:
    """Одинаковые ряды - одна запись. Разные подписи сливаем, только если числа не случайны."""
    groups: dict[tuple, int] = {}
    merged: list[tuple[Series, Any, list[Series]]] = []
    for series, extra in found:
        signature = _signature(series)
        distinct = {value for _key, value in signature[-1] if value}
        key = signature if len(distinct) >= 3 else (_fold(series.label), signature)
        if key in groups:
            merged[groups[key]][2].append(series)
        else:
            groups[key] = len(merged)
            merged.append((series, extra, []))
    return merged


def _same_on(series: Series, others: list[Series]) -> list[str]:
    listed = [
        f"{o.ref} {o.sheet}" + (f" «{o.label}»" if _fold(o.label) != _fold(series.label) else "")
        for o in others[:6]
    ]
    if len(others) > 6:
        listed.append(f"и ещё {len(others) - 6}")
    return listed


def _sheet_rows(book: Book, sheet: str | None) -> list[Series]:
    if sheet is None:
        return book.rows
    wanted = _fold(sheet.strip("'"))
    names = [s for s in book.sheets if _fold(s) == wanted] or [
        s for s in book.sheets if wanted in _fold(s)
    ]
    if not names:
        unread = [s for s in book.unread_sheets if wanted in _fold(s)]
        if unread:
            logger.info("analyst sheet refused reason=no_rows")
            raise ToolError(
                "unread_sheet",
                f"Лист «{unread[0]}» не прочитан: ни одной его строки в контексте нет, что на нём "
                "- неизвестно.",
            )
        raise ToolError(
            "unknown_sheet", f"Такого листа нет. Листы книги: {', '.join(book.sheets)}."
        )
    return [s for s in book.rows if s.sheet in names]


# --- инструменты ------------------------------------------------------------------------------


@dataclass
class _Output:
    build: Callable[[int], dict[str, Any]]
    hint: str
    series: dict[str, Series] = field(default_factory=dict)
    # Ячейки, на которых стоит результат: источник чисел, у которых своего адреса нет.
    cells: list[str] = field(default_factory=list)
    # Числа из текста, который написал код проверок.
    texts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Record:
    """Что вызвали и что получили: по этому доказываются части вопроса."""

    tool: str
    args: dict[str, Any]
    payload: dict[str, Any]
    cells: tuple[str, ...]


class Toolbox:
    def __init__(
        self, parser: Any, job_id: str, today: date, anchor: Any = None, llm: Any = None
    ) -> None:
        self._parser, self.job, self._today, self._anchor = parser, job_id, today, anchor
        self._llm = llm
        self._born = time.monotonic()  # сбой дефектов прошлого хода пересчитываем один раз
        self.records: dict[str, Record] = {}
        # Дочитанные по адресу: (значение, формула, текст); None - парсер не отдал.
        self._outside: dict[str, tuple[Decimal | None, str | None, str] | None] = {}
        self._wanted: dict[str, None] = {}
        self._book: Book | None = None
        self._done: dict[str, dict[str, Any]] = {}
        self._series: dict[str, Series] = {}
        self._evidence: list[dict[str, Any]] = []
        self._count = 0
        # Нарушенные проверки этого хода полями, а не текстом; пройденные коды - чтобы снять.
        self.errors_found: list[dict[str, Any]] = []
        self.passed_codes: set[str] = set()
        # Расхождения в пределах допуска из проверок этого хода: называет их код, а не модель.
        # {код: (название, {фраза: найдено ли тем же запуском нарушение})}
        self.small: dict[str, tuple[str, dict[str, bool]]] = {}
        # Известные ошибки ячеек этой книги, дождавшиеся расчёта.
        self.issues: list[defects.Issue] = []

    def evidence(self) -> list[dict[str, Any]]:
        """Все числа из выданных результатов: значение, адрес (пусто у вычисленного), ref,
        масштаб и вид ряда (``None`` - неизвестны), результат."""
        found = []
        for item in self._evidence:
            series = self.series_of(item["ref"])
            kind = series.kind if series else None
            scale = series.scale if series else None
            record = self.records.get(item["result"])
            percent = item["field"].endswith("_pct") or bool(
                item["field"] == "value" and record and record.args.get("by") == "change_pct"
            )
            found.append(
                {
                    **item, "kind": kind, "scale": scale, "percent": percent,
                    "difference": _is_difference(item, record),
                    # Значение строки без периодов: в расчёте и в тексте у него периода нет.
                    "constant": bool(series and series.singles and not series.points),
                }
            )  # fmt: skip
        return found

    def composition(self, ref: str) -> dict[str, Any]:
        """Из чего считается строка словами и с какого периода формула другая."""
        series = self.series_of(ref)
        if series is None or self._book is None or not series.ref.startswith("r"):
            return {}
        if not series.points and series.singles:
            made = [
                f"{s.key}: {self._made_of(self._book, series, s)}"
                for s in series.singles[:4] if s.formula
            ]  # fmt: skip
            return {"made_of": "; ".join(made) or "формулы нет: числа введены вручную"}
        changes, previous, last = [], None, None
        for point in series.points:
            if point.formula is None and point.value is None:
                continue
            current = formulas.shape(point.formula, point.cell) if point.formula else ""
            if previous is not None and current != previous and len(changes) < _SEGMENTS:
                words = (
                    self._made_of(self._book, series, point)
                    if point.formula
                    else "число без формулы"
                )
                changes.append([point.key, words])
            elif previous is not None and current != previous and len(changes) == _SEGMENTS:
                changes.append([point.key, "и ещё смены"])
            previous = current
            last = point if point.formula else last
        if last is None:
            return {"made_of": "формулы нет: числа введены вручную"}
        made = {"made_of": f"{last.key}: {self._made_of(self._book, series, last)}"}
        return {**made, "formula_changes": changes} if changes else made

    def series_of(self, ref: str) -> Series | None:
        for name in (ref, f"{ref}.result"):
            if name in self._series:
                return self._series[name]
        if self._book is None:
            return None
        try:
            return self._book.row(ref)
        except ToolError:
            return None

    async def load(self) -> Book:
        if self._book is None:
            self._book = await load_book(self._parser, self.job)
        return self._book

    async def recall(self, memory: dict[str, Any]) -> list[dict[str, str]]:
        """Строки прошлого ответа, если это та же книга и подписи под ref не изменились."""
        rows = memory.get("rows") or []
        if not rows:
            return []
        if memory.get("job_id") != self.job:
            logger.info("analyst memory skipped reason=other_book rows=%d", len(rows))
            return []
        book = await self.load()
        kept = []
        for item in rows:
            try:
                series = book.row(item.get("ref"))
            except ToolError:
                continue
            if series.label == item.get("label") and series.sheet == item.get("sheet"):
                mark = {"chosen": True} if item.get("chosen") else {}
                kept.append(
                    {"ref": series.ref, "label": series.label, "sheet": series.sheet, **mark}
                )
        if len(kept) < len(rows):
            logger.info("analyst memory skipped reason=row_changed rows=%d", len(rows) - len(kept))
        return kept

    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        tool = name if name in _PARAMETERS else "unknown"
        try:
            if tool == "unknown":
                raise ToolError("unknown_tool", f"Инструменты: {', '.join(_PARAMETERS)}.")
            _check(args, _PARAMETERS[tool], tool)
            repeat = tool + json.dumps(args, ensure_ascii=False, sort_keys=True)
            if repeat in self._done:
                logger.info("analyst repeat tool=%s", tool)
                return {**self._done[repeat], "repeated": True}
            book = await self.load()
            if tool in ("check", "audit"):
                output: _Output = await self._checks(book, tool, args)
                payload, cut = _fit(output.build, output.hint)
            else:
                # Ожидание - до сборки: параллельный вызов не должен стереть список ячеек.
                marked = await self._marked(book, tool)
                self._wanted = {}
                output = getattr(self, f"_{tool}")(book, args)
                payload, cut = _fit(marked(output.build), output.hint)
                if tool in ("trace", "read_rows") and self._wanted:
                    # Второй проход с дочитанными ячейками: тот же вызов, те же аргументы.
                    await self._read_cells(list(self._wanted))
                    output = getattr(self, f"_{tool}")(book, args)
                    payload, cut = _fit(marked(output.build), output.hint)
        except ToolError as exc:
            logger.info(
                "analyst tool=%s outcome=error ms=%d reason=%s", tool, _ms(started), exc.code
            )
            return {
                "error": exc.code,
                "message": str(exc)[:1500],
                "hint": "Исправьте аргументы или выберите другой инструмент.",
            }
        except Exception as exc:  # отмена - BaseException и проходит дальше
            frame = exc.__traceback__
            while frame and frame.tb_next:
                frame = frame.tb_next
            # Без текста исключения и стека: в них бывают подписи и числа книги.
            logger.warning(
                "analyst tool=%s outcome=failed ms=%d reason=%s at=%s:%d",
                tool,
                _ms(started),
                type(exc).__name__,
                frame.tb_frame.f_code.co_name if frame else "-",
                frame.tb_lineno if frame else 0,
            )
            return {
                "error": "internal",
                "message": "Инструмент не отработал из-за ошибки в коде.",
                "hint": "Попробуйте другой инструмент или другие аргументы.",
            }
        self._count += 1
        result_id = f"t{self._count}"
        payload = {"id": result_id, **payload}
        for suffix, series in output.series.items():
            name = f"{result_id}.{suffix}"
            # Строка книги остаётся собой (статусы, итоги); новый ряд получает имя результата.
            self._series[name] = series if series.ref.startswith("r") else replace(series, ref=name)
        found: list[dict[str, Any]] = []
        _seen(payload, result_id, found)
        issue_texts = [item["text"] for item in payload.get("known_issues") or []]
        for text in [*output.texts, *issue_texts]:
            for number in _TEXT_NUMBER.findall(text):
                value = Decimal(number.replace(" ", "").replace("\u00a0", "").replace(",", "."))
                _seen(float(value), result_id, found)
        self._evidence.extend({**item, "result": result_id} for item in found)
        cells = output.cells or [item["cell"] for item in found if item["cell"]]
        self.records[result_id] = Record(tool, args, payload, tuple(dict.fromkeys(cells)))
        self._done[repeat] = payload
        # Дефекты считаются после первого ответа инструмента: первый вопрос их не ждёт.
        defects.start(self._parser, self.job, self._today, book, since=self._born)
        if cut:
            logger.info("analyst truncated tool=%s reason=result_limit", tool)
        logger.info("analyst tool=%s outcome=ok ms=%d reason=-", tool, _ms(started))
        return payload

    async def refresh_issues(self) -> None:
        if self._book is not None:
            self.issues = await defects.known(self._book) or self.issues

    async def _marked(self, book: Book, tool: str) -> Callable:
        """Обёртка сборки результата пометками; отчёт проверок сам называет нарушения."""
        if tool not in ("check", "audit"):
            self.issues = await defects.known(book) or self.issues
        found = self.issues if tool not in ("check", "audit") else []

        def wrap(build: Callable) -> Callable:
            if not found:
                return build
            return lambda level: defects.mark(build(level), book, found)

        return wrap

    async def _read_cells(self, cells: list[str]) -> None:
        """Значения ячеек вне строк книги - по адресу у парсера. Не вышло - остаётся как было."""
        todo = [cell for cell in cells if cell not in self._outside]
        self._outside.update(
            await read_cells(
                self._parser, self.job, todo,
                _OUTSIDE_LIMIT, _OUTSIDE_PARALLEL, _OUTSIDE_SECONDS,
            )  # fmt: skip
        )
        for cell in todo:
            self._outside.setdefault(cell, None)

    def _resolved(self, series: Series) -> Series:
        """Непрочитанные значения строки - из дочитанного; чего нет, то в очередь на чтение."""
        if not any(s.role == "unread" for s in series.singles):
            return series
        for point in series.singles:
            if point.role == "unread" and point.cell not in self._outside:
                self._wanted[point.cell] = None
        singles = tuple(resolved(s, self._outside.get(s.cell)) for s in series.singles)
        return replace(series, singles=singles)

    def _outside_cell(self, cell: str) -> dict[str, Any]:
        """Узел ячейки, которой нет в строках книги."""
        got = self._outside.get(cell)
        if got is None:
            self._wanted[cell] = None
            return {"value": None, "note": "вне строк книги, значение не прочитано"}
        value, formula, text = got
        node: dict[str, Any] = {"value": _num(value, cell=cell), "note": _OUTSIDE_NOTE}
        if value is None:
            node["text"] = text
        if formula:
            node["formula"] = formula[:120]
        return node

    def _row(self, book: Book, ref: str) -> Series:
        """Ряд по ref: строка книги ``r417`` или ряд прежнего результата ``t2.result``."""
        if ref in self._series:
            return self._series[ref]
        if ref.startswith("t"):
            known = ", ".join(self._series) or "пока нет"
            raise ToolError("unknown_ref", f"Такого ряда нет. Ряды этого хода: {known}.")
        return book.row(ref)

    def _select(self, series: Series, period: Any) -> tuple[list[str] | None, str, list[str]]:
        if period is None:
            return None, "весь ряд", []
        chosen = resolve(period, series, self._today, self._anchor)
        return list(chosen.keys), chosen.read, list(chosen.notes)

    # find_rows

    def _find_rows(self, book: Book, args: dict[str, Any]) -> _Output:
        rows = _sheet_rows(book, args.get("sheet"))
        allowed = {s.ref for s in rows if _filled(s) or _has_value(s)}
        index = _index(book)
        cache: dict[str, dict[str, float]] = {}
        rankings = []
        for query in args["queries"]:
            words = _words(query)
            for word in words:
                if word not in cache:
                    cache[word] = _matches(word, index.vocabulary)
            total = sum(1.0 if len(w) > 2 else 0.3 for w in words) or 1.0
            scored = []
            for i, series in enumerate(book.rows):
                if series.ref not in allowed:
                    continue
                score, own, hit = 0.0, set(), False
                for word in words:
                    found = cache[word]
                    best = 0.0
                    for place, weight in (
                        (index.label[i], 1.0),
                        (index.path[i], 0.6),
                        (index.sheet[i], 0.3),
                    ):
                        for other in place & found.keys():
                            best = max(best, weight * found[other])
                            if weight == 1.0:
                                own.add(other)
                            if weight > 0.5 and len(word) > 2:
                                hit = True
                    score += best * (1.0 if len(word) > 2 else 0.3)
                if not hit or score / total < 0.34:
                    continue
                score = score / total + 0.3 * len(own) / max(len(index.label[i]), 1)
                score += _fold(series.label) == _fold(query)
                meta = book.meta[series.ref]
                zeros = not any(_numbers(series))
                scored.append((-score, meta.hidden, zeros, i, series))
            rankings.append([item[-1] for item in sorted(scored, key=lambda x: x[:4])])
        # По очереди из каждой формулировки: одна не вытесняет остальные.
        ordered: dict[str, Series] = {}
        for place in range(max((len(r) for r in rankings), default=0)):
            for ranking in rankings:
                if place < len(ranking):
                    ordered.setdefault(ranking[place].ref, ranking[place])
        merged = _collapse([(series, None) for series in ordered.values()])
        if not merged:
            logger.info("analyst find result=empty queries=%d", len(args["queries"]))
            sections: dict[str, dict[str, None]] = {}
            for series in rows:
                found = sections.setdefault(series.sheet, {})
                if series.path:
                    found[series.path[0]] = None

            def nothing(level: int) -> dict[str, Any]:
                keep = (12, 6, 3, 0)[level]
                return {
                    "rows": [],
                    "note": "Строк с такими словами нет. Попробуйте другое имя того же "
                    "показателя: по-русски или по-английски, сокращение, составные части.",
                    "sections": {
                        sheet: [_clip(name, 80) for name in list(found)[:keep]]
                        for sheet, found in sections.items()
                    },
                    **_unread(book),
                }

            return _Output(nothing, "Назовите лист или другие слова.")
        values: dict[str, set[tuple]] = {}
        for series, _extra, _others in merged:
            values.setdefault(_fold(series.label), set()).add(_signature(series))
        limit = args.get("limit", 12)

        def build(level: int) -> dict[str, Any]:
            items = []
            for series, _extra, others in merged[: max(3, limit >> level)]:
                filled = _filled(series)
                meta = book.meta[series.ref]
                item = {
                    "ref": series.ref,
                    "label": series.label,
                    "sheet": series.sheet,
                    "section": _section(series),
                    "unit": _unit(series),
                    **({"coverage": _coverage(series)} if series.points else {}),
                    **({"note": _UNREAD_ROW} if book.meta[series.ref].unread else {}),
                }
                if blank := _blank_note(series):
                    item["note"] = blank
                if filled:
                    item["first"] = _value_at(filled[0], series.ref)
                    item["last"] = _value_at(filled[-1], series.ref)
                if _has_value(series):
                    item.update(_singles(series, 2 if series.points else max(1, 4 - level)))
                if others:
                    item["same_values_in"] = _same_on(series, others)
                if len(values[_fold(series.label)]) > 1:
                    item["same_label_other_values"] = True
                if meta.hidden:
                    item["hidden"] = True
                if meta.check_row:
                    item["check_row"] = True
                items.append(item)
            return {"rows": items, "matched": len(merged)}

        return _Output(build, "Показаны не все: добавьте sheet или уточните слова.")

    # read_rows

    def _made_of(self, book: Book, series: Series, point: Point) -> str:
        """Состав формулы словами: подписи входов со знаками."""
        sheet, _ = split_cell(point.cell)
        terms, constants = formulas.parse(point.formula or "")
        parts: dict[str, None] = {}
        for term in terms:
            rect = parse_rect(term.ref, sheet)
            if rect is None:
                continue
            name, c1, r1, c2, r2 = rect
            labels: dict[str, None] = {}
            for line in range(r1, min(r2, r1 + 199) + 1):
                for col in range(c1, min(c2, c1 + 3) + 1):
                    cell = f"{name}!{col_name(col)}{line}"
                    if (ref := book.row_of(cell)) is None:
                        continue
                    other = book.row(ref)
                    label = other.label or cell
                    if other.sheet != series.sheet:
                        label += f" [{other.sheet}]"
                    if other.ref == series.ref:
                        label += " (эта же строка, другой период)"
                    labels[label] = None
            text = ", ".join(list(labels)[:8]) if labels else term.ref
            if len(labels) > 8:
                text += f" и ещё {len(labels) - 8}"
            mark = f"{term.sign} {term.role}".strip()
            parts[f"{mark} {text}" + (f" (внутри {term.func})" if term.func else "")] = None
        if constants:
            parts["числа в формуле: " + ", ".join(constants[:8])] = None
        return "; ".join(parts)

    def _formula_info(self, book: Book, series: Series, points: list[Point]) -> dict[str, Any]:
        calculated = [p for p in points if p.formula]
        if not calculated:
            return {"formula": None} if series.ref.startswith("r") else {}
        changes, previous = [], None
        for point in points:
            if point.formula is None and point.value is None:
                continue
            current = formulas.shape(point.formula, point.cell) if point.formula else ""
            if previous is not None and current != previous:
                changes.append([point.key, point.formula or "число без формулы"])
            previous = current
        last = calculated[-1]
        info: dict[str, Any] = {
            "formula": {"at": calculated[0].key, "text": calculated[0].formula},
            "made_of": {"at": last.key, "text": self._made_of(book, series, last)},
        }
        if outside := self._outside_inputs(book, last):
            info["inputs_outside_rows"] = outside
        if changes:
            info["formula_changes"] = changes
        return info

    def _outside_inputs(self, book: Book, point: Point) -> list[dict[str, Any]]:
        """Одиночные ссылки формулы на ячейки вне строк книги, с значениями."""
        sheet, _ = split_cell(point.cell)
        found: dict[str, dict[str, Any]] = {}
        for term in formulas.parse(point.formula or "")[0]:
            rect = parse_rect(term.ref, sheet)
            if rect is None or (rect[1], rect[2]) != (rect[3], rect[4]):
                continue
            cell = f"{rect[0]}!{col_name(rect[1])}{rect[2]}"
            # Значение вне периодов - тоже вход формулы: его называем с числом.
            period_cell = book.row_of(cell) is not None and book.single(cell) is None
            if period_cell or len(found) >= 8:
                continue
            found[cell] = (
                {"cell": cell, "value": _num(book.value(cell), cell=cell)}
                if book.knows(cell)
                else {"cell": cell, **self._outside_cell(cell)}
            )
        return list(found.values())

    def _points(
        self, book: Book, series: Series, points: list[Point], budget: int
    ) -> dict[str, Any]:
        meta = book.meta.get(series.ref)
        status = {}
        if meta:
            status = dict(zip((p.key for p in series.points), meta.statuses, strict=False))
        shown = [p for p in points if status.get(p.key) != "not_applicable"]
        counts: dict[str, int] = {}
        for point in shown:
            if (kind := status.get(point.key)) and kind not in _ORDINARY:
                counts[_STATUS_WORDS[kind]] = counts.get(_STATUS_WORDS[kind], 0) + 1
        result: dict[str, Any] = {}
        if counts:
            result["without_value"] = counts
        if len(shown) > budget:
            filled = [p for p in shown if p.value is not None]
            keep = {p.key for p in shown[: budget // 2] + shown[-(budget - budget // 2) :]}
            if filled:
                keep |= {
                    filled[0].key,
                    filled[-1].key,
                    min(filled, key=lambda p: p.value).key,
                    max(filled, key=lambda p: p.value).key,
                }
            listed = " ".join(p.key for p in shown)
            result["all_keys"] = f"{shown[0].key}..{shown[-1].key}: {listed}"
            result["values_truncated"] = f"{len(keep)} из {len(shown)}: края, минимум, максимум"
            shown = [p for p in shown if p.key in keep]
        rows = []
        for point in shown:
            item = [point.key, _num(point.value, cell=point.cell, key=point.key, ref=series.ref)]
            if point.cell:
                item.append(point.cell.rpartition("!")[2])
            kind = status.get(point.key)
            if point.value is None and kind in _STATUS_WORDS:
                item.append(_STATUS_WORDS[kind])
            rows.append(item)
        result["points"] = rows
        return result

    def _read_rows(self, book: Book, args: dict[str, Any]) -> _Output:
        prepared = []
        done: set[str] = set()
        for asked in dict.fromkeys(args["rows"]):
            family = [asked, *book.siblings.get(asked, ())]
            refused: list[ToolError] = []
            found = len(prepared)
            for ref in family:
                if ref in done:
                    continue
                done.add(ref)
                series = self._row(book, ref)
                period = args.get("period")
                if not series.points and series.singles:
                    notes = ["у строки нет периодов: period к ней не применяется"] if period else []
                    prepared.append((series, [], {}, "", notes))
                    continue
                # Названы периоды разной длины: каждому ряду - свои из них.
                if len(family) > 1 and isinstance(period, dict) and set(period) == {"keys"}:
                    named = {str(k) for f in family for k in _keys(book.row(f))}
                    wanted_keys = [str(k) for k in period["keys"] or []]
                    if wanted_keys and set(wanted_keys) <= named:
                        own = [k for k in wanted_keys if k in _keys(series)]
                        if not own:
                            continue
                        period = {"keys": own}
                try:
                    keys, read, notes = self._select(series, period)
                except ToolError as exc:  # период не из этого ряда - он может быть в соседнем
                    if len(family) == 1:
                        raise
                    logger.info("analyst read series=skipped reason=%s", exc.code)
                    refused.append(exc)
                    continue
                wanted = None if keys is None else set(keys)
                points = [p for p in series.points if wanted is None or p.key in wanted]
                stats = describe(series, keys)
                if len(family) > 1:
                    notes = [*notes, _apart_note(book, series)]
                prepared.append((series, points, stats, read, notes))
            if refused and len(prepared) == found:
                raise refused[0]
        hint = "Читайте меньше строк за раз или задайте period."

        def build(level: int) -> dict[str, Any]:
            budget = (400, 40, 20, 8)[level] // (1 if level == 0 else max(1, len(prepared) // 2))
            items = []
            for series, points, stats, read, notes in prepared:
                if not series.points and series.singles:
                    item = {
                        "ref": series.ref,
                        "label": series.label,
                        "sheet": series.sheet,
                        "section": _section(series),
                        "unit": _unit(series),
                        **({"period_notes": notes} if notes else {}),
                        **_singles(self._resolved(series), _SINGLES_SHOWN[level]),
                        **(self.composition(series.ref) if any(
                            s.formula for s in series.singles) else {}),
                    }  # fmt: skip
                    items.append(_clip(item, 80) if level >= 2 else item)
                    continue
                summary = dict(stats)
                # Шаги по периодам повторяют сами значения: только у короткого ряда.
                if len(points) > 12 or level:
                    summary.pop("steps", None)
                item = {
                    "ref": series.ref,
                    "label": series.label,
                    "sheet": series.sheet,
                    "section": _section(series),
                    "unit": _unit(series),
                    "period_read": read,
                    **({"period_notes": notes} if notes else {}),
                    **self._points(book, series, points, max(budget, 6)),
                    "stats": _plain(summary),
                    **self._formula_info(book, series, points),
                    "basis": _basis(series),
                    **_singles(self._resolved(series), _SINGLES_SHOWN[level]),
                }
                if blank := _blank_note(series):
                    item["period_notes"] = [*item.get("period_notes", []), blank]
                if others := _variants(book, series, points):
                    # Тесно - без значений по периодам, но сами варианты остаются.
                    # Тесно - остаются только отличающиеся уточнением, и коротко.
                    if level >= 2:
                        own = variants.parts(series.label)[1]
                        others = [
                            {k: o[k] for k in ("ref", "label", "min")} for o in others
                            if variants.parts(o["label"])[1] != own
                        ][:2]
                    if others:
                        item["variants"] = others
                meta = book.meta.get(series.ref)
                if meta and meta.unread:
                    item["period_notes"] = [*item.get("period_notes", []), _UNREAD_ROW]
                if stale := _ended(series, self._today):
                    item["period_notes"] = [*item.get("period_notes", []), stale]
                if level == 2:
                    # Список всех периодов не режем: по нему модель называет нужные.
                    item = {k: v if k == "all_keys" else _clip(v, 150) for k, v in item.items()}
                if level == 3:
                    item = _short_read(item, points, with_keys=len(prepared) <= 6)
                items.append(item)
            left: list[str] = []
            while level == 3 and len(items) > 1 and _size(items) > RESULT_LIMIT - 600:
                left.insert(0, items.pop()["ref"])
            return {"rows": items, **({"rows_not_shown": left} if left else {})}

        saved = {s.ref.rpartition(".")[2]: s for s, *_ in prepared}
        return _Output(build, hint, saved)

    # check, audit

    async def _checks(self, book: Book, tool: str, args: dict[str, Any]) -> _Output:
        if tool == "check" and ("codes" in args) == ("terms" in args):
            raise ToolError("bad_args", "Нужно ровно одно: codes или terms вместе с total.")
        if "terms" in args:
            return self._report(book, self._equality(book, args))
        rows = {}
        for role, ref in (args.get("rows") or {}).items():
            series = self._row(book, ref)
            if series.ref not in book.meta:
                raise ToolError("bad_args", "rows: нужен ref строки книги (r417).")
            rows[role] = book.meta[series.ref].row_key
        report = await finance_check(
            parser=self._parser,
            llm=self._llm,
            job_id=self.job,
            codes=args.get("codes"),
            rows=rows or None,
            period=args.get("period"),
            analysis_date=self._today,
        )
        output = self._report(book, report["checks"])
        if tool == "audit":
            self._cell_defects(output, book, await asyncio.to_thread(_formula_issues, book))
        return output

    def _cell_defects(self, output: _Output, book: Book, found: list[defects.Issue]) -> None:
        """Дефекты по формулам проверки finance не называют: добавляем их в отчёт audit."""
        if not found:
            return
        inner = output.build

        def build(level: int) -> dict[str, Any]:
            payload = inner(level)
            keep = (8, 5, 4, 3)[level]
            payload["cell_defects"] = [
                {"row": issue.ref, "text": issue.text[: (400, 300, 240, 200)[level]]}
                for issue in found[:keep]
            ]
            if len(found) > keep:
                payload["cell_defects_not_shown"] = len(found) - keep
            return payload

        output.build = build
        output.texts.extend(issue.text for issue in found[:8])

    def _equality(self, book: Book, args: dict[str, Any]) -> list[dict[str, Any]]:
        """Равенство, которое назвал человек: тот же вид результата, что у проверок пакета."""
        if "total" not in args:
            raise ToolError("bad_args", "terms задаются вместе с total - ref итоговой строки.")
        rows = {"t": self._row(book, args["total"])}
        parts = []
        for i, term in enumerate(args["terms"]):
            rows[f"a{i}"] = self._row(book, term["row"])
            name = f"prev(a{i})" if term.get("previous") else f"a{i}"
            parts.append(f"{term['sign']} {name}")
        right = " ".join(parts).removeprefix("+ ")
        period = {"keys": [args["period"]]} if "period" in args else None

        def count(expression: str):
            used = {k: v for k, v in rows.items() if re.search(rf"\b{k}\b", expression)}
            return calculate(expression, used, period, today=self._today, anchor=self._anchor)

        gap = count(f"t - ({right})")
        sides = {"gap": gap, "left": count("t"), "right": count(right)}
        series: dict[str, dict] = {}
        for side, result in sides.items():
            series[side] = {
                p.key: {
                    "value": p.value,
                    "cells": [c for used in result.inputs.values() for c in used["cells"]
                              if c.rpartition("!")[2].rstrip("0123456789")],
                    "scale": result.series.scale,
                    "unit": result.series.kind or "",
                }
                for p in result.series.points
                if p.value is not None
            }
            # Адреса точки - только её столбца: в расчёте они лежат по рядам вперемешку.
            for key, point in series[side].items():
                own = {p.cell for s in rows.values() for p in s.points if p.key == key and p.cell}
                point["cells"] = [c for c in point["cells"] if c in own]
        left = {k: v["value"] for k, v in series["left"].items()}
        bad = [
            key
            for key, point in series["gap"].items()
            if abs(point["value"]) > Decimal("1e-6") * max(Decimal(1), abs(left.get(key, 0)))
        ]
        # Период, где число есть хоть у одной строки, а разности нет, не сверен. Первый период
        # слагаемого «за прошлый период» сверить нечем по построению.
        first = {
            rows[f"a{i}"].points[0].key
            for i, term in enumerate(args["terms"])
            if term.get("previous") and rows[f"a{i}"].points
        }
        have = {p.key for s in rows.values() for p in s.points if p.value is not None}
        if period:
            have &= set(period["keys"])
        unchecked = sorted(have - set(series["gap"]) - first)
        status = (
            _NO_DATA if not series["gap"] else _BROKEN if bad
            else finance_partial if unchecked else "ПРОВЕРЕНО"
        )  # fmt: skip
        detail = (
            "Нет общих периодов с числами."
            if not series["gap"]
            else f"Расхождения в {', '.join(bad)}." if bad
            else f"В {len(series['gap'])} общих периодах равенство выполняется."
        )
        if unchecked and series["gap"]:
            logger.warning("analyst equality unchecked=%d", len(unchecked))
            detail += (
                f" Не сверены периоды ({len(unchecked)}): {', '.join(unchecked[:20])} - "
                "там число есть не у всех строк."
            )
        detail = " ".join([detail, *gap.notes])
        return [
            {
                "code": "EQ",
                "title": "Равенство из вопроса",
                "status": status,
                "detail": detail,
                "reason": None,
                "rows": {
                    role: {"row_key": book.meta[s.ref].row_key} if s.ref in book.meta else {}
                    for role, s in rows.items()
                },
                "cells": [],
                "series": series,
            }
        ]

    def _check_series(self, book: Book, code: str, side: str, points: dict) -> Series:
        """Часть результата проверки как обычный ряд: периоды и шкала - как у строк книги."""
        found, grain, sheets = [], None, {}
        for period, item in points.items():
            if item.get("value") is None:
                continue
            key, cell = str(period).replace(" ", ""), ""
            for address in item.get("cells") or []:
                sheet, name = split_cell(address)
                address = f"{sheet}!{name}"
                if (ref := book.row_of(address)) is None:
                    continue
                source = book.row(ref)
                point = next((p for p in source.points if p.cell == address), None)
                if point and point.key == key:
                    cell, grain = address, source.grain
                    sheets[source.sheet] = None
                    break
            found.append(Point(key, str(period), Decimal(str(item["value"])), cell, None))
        first = next(iter(points.values()), {})
        unit = str(first.get("unit") or "")
        kind = "ratio" if side == "ratio" else "rate" if "%" in unit or unit == "rate" else "money"
        scale = first.get("scale")
        return Series(
            f"{code}.{side}",
            f"{code} {side}",
            next(iter(sheets)) if len(sheets) == 1 else "",
            (),
            grain,
            kind,
            None,
            Decimal(str(scale)) if scale else None,
            None,
            tuple(found),
        )

    def _note_errors(
        self, book: Book, checks: list[dict[str, Any]], by_key: dict[str, str]
    ) -> None:
        for check in checks:
            if check.get("small"):
                # Повторный вызов (другой период, строки) прежние фразы не затирает.
                said = self.small.setdefault(check["code"], (check["title"], {}))[1]
                broken = check["status"] == _BROKEN
                said.update({x: broken or said.get(x, False) for x in check["small"]})
            if check["status"] in _PASSED:
                self.passed_codes.add(check["code"])
            if check["status"] != _BROKEN:
                continue
            refs = dict.fromkeys(
                ref for row in (check.get("rows") or {}).values()
                if (ref := by_key.get(row.get("row_key")))
            )  # fmt: skip
            gap = (check.get("series") or {}).get("gap") or {}
            periods = [
                [str(key), f"{Decimal(str(item['value'])).normalize():f}"]
                for key, item in gap.items()
                if item.get("value") is not None and abs(Decimal(str(item["value"]))) > 1e-6
                and not item.get("within")
            ]
            if not refs:
                logger.warning("analyst error not_kept code=%s reason=no_rows", check["code"])
                continue
            self.errors_found.append(
                {
                    "code": check["code"],
                    "title": str(check.get("title") or "")[:120],
                    "rows": [
                        {"ref": ref, "label": book.row(ref).label, "sheet": book.row(ref).sheet}
                        for ref in refs
                    ],
                    "periods": periods[:12],
                }
            )

    def _report(self, book: Book, checks: list[dict[str, Any]]) -> _Output:
        by_key = {meta.row_key: ref for ref, meta in book.meta.items() if meta.row_key}
        checks = defects.judged(book, checks)
        self._note_errors(book, checks, by_key)
        # «Порог не задан» у пакета finance значит лишь, что порог не передали проверке.
        checks = [
            {**c, "detail": str(c.get("detail") or "").replace(_NO_THRESHOLD, _THRESHOLD_HINT)}
            for c in checks
        ]
        missing = [c for c in checks if _THRESHOLD_HINT in c["detail"]]
        involved = {
            str(row.get("row_key")) for c in missing for row in (c.get("rows") or {}).values()
        } | {
            book.meta[ref].row_key
            for c in missing
            for cell in c.get("cells") or []
            if (ref := book.row_of(cell))
        }
        compared = _thresholds(book, involved) if missing else []
        if missing:
            logger.info("analyst check threshold=absent_in_check in_formulas=%d", len(compared))
        order = {_BROKEN: 0, "ЕСТЬ СИГНАЛ": 1, defects.OTHERWISE: 2}
        checks = sorted(
            checks,
            key=lambda c: order.get(c["status"], 4 if c["status"] in _PASSED else 3),
        )
        series: dict[str, Series] = {}
        for check in checks:
            for side in _SIDES:
                if points := (check.get("series") or {}).get(side):
                    series[f"{check['code']}.{side}"] = self._check_series(
                        book, check["code"], side, points
                    )
        cells = list(dict.fromkeys(cell for check in checks for cell in check.get("cells") or []))
        cells = cells or [p.cell for s in series.values() for p in s.points if p.cell]

        def build(level: int) -> dict[str, Any]:
            result = f"t{self._count + 1}"  # номер даёт run() сразу после сборки, без await
            listed, passed, partly, brief, calculated = [], [], {}, {}, {}
            small = []
            for check in checks:
                code = check["code"]
                if said := check.get("small_gap"):
                    # Модели - только код: цифры к ответу допишет программа.
                    small.append(code)
                    check = {**check, "detail": check["detail"].replace(f" {said}", "")}
                # «Объяснено» самой проверкой - не то же, что сошлось: называем отдельно.
                explained = check.get("explained")
                if len(checks) > 5 and check["status"] in _PASSED and not explained:
                    skipped = _split_detail(check)[1]
                    said = _counted(skipped, 1, 80)
                    if check["status"] != "ПРОВЕРЕНО":
                        # Иначе модель называет «сошлось» то, что ни с чем не сверялось.
                        calculated[code] = " ".join([_NOT_COMPARED, *said])
                    elif skipped:
                        partly[code] = " ".join(said)
                    else:
                        passed.append(code)
                    continue
                body, skipped = _split_detail(check)
                # Тесно - проверки без нарушения и сигнала идут строкой: ни один код и ни один
                # пропуск не должен выпасть молча при обрезке списка.
                if level == 3 and check["status"] not in order:
                    said = [check["status"].split(" - ")[0]]
                    said += [check["reason"]] if check.get("reason") else []
                    said += ["объяснено самой проверкой"] if explained else []
                    said += [_clip(body, 90)] if check["status"] == "НЕ ПРИМЕНИМО" else []
                    brief[code] = " ".join([*said, *_counted(skipped, 1, 40)])
                    continue
                # Периоды и размах несёт mismatch: на его длину detail короче.
                room = (900, 400, 240, 160)[level]
                if said := check.get("mismatch"):
                    room = max(room - len(said) - 15, 100)
                entry: dict[str, Any] = {
                    "code": code,
                    "title": check["title"],
                    "status": check["status"],
                    "detail": _body(body, check["status"], room),
                }
                if check.get("mismatch"):  # не сокращается вместе с detail
                    entry["mismatch"] = check["mismatch"]
                if check["status"] == defects.OTHERWISE:
                    entry["detail"] = body
                if skipped:
                    entry["skipped"] = _counted(
                        skipped, (6, 3, 2, 1)[level], (240, 120, 80, 60)[level]
                    )
                if check.get("reason"):
                    entry["reason"] = check["reason"]
                if explained:
                    entry["explained"] = True
                if level < 2:
                    taken = {}
                    for role, row in (check.get("rows") or {}).items():
                        ref = by_key.get(row.get("row_key"))
                        if ref is None:
                            continue
                        source = book.row(ref)
                        taken[role] = f"{ref} «{_clip(source.label, 60)}», {source.sheet}"
                        if row.get("confirmed") is False:
                            taken[role] += ", выбор не подтверждён"
                    entry["rows"] = taken
                keep = (8, 4, 2, 0)[level]
                for side in _SIDES:
                    name = f"{code}.{side}"
                    if name not in series or (level and side in ("left", "right")):
                        continue
                    points = series[name].points
                    if side == "gap":
                        points = [p for p in points if p.value] or points
                    full = f"{result}.{name}"
                    entry[side] = {"name": full, "count": len(series[name].points)}
                    if keep:
                        entry[side]["points"] = [
                            [p.key, _num(p.value, cell=p.cell, key=p.key, ref=full)]
                            for p in points[-keep:]
                        ]
                listed.append(entry)
            unread = list(dict.fromkeys(c for check in checks for c in check.get("unknown") or []))
            return {
                "checks": listed,
                **({"small_gaps": small} if small else {}),
                **({"passed": passed} if passed else {}),
                **({"passed_partly": partly} if partly else {}),
                **({"calculated_not_compared": calculated} if calculated else {}),
                **({"other_checks": brief} if brief else {}),
                **(
                    {"unread_cells": {"count": len(unread), "cells": unread[: (8, 6, 3, 3)[level]]}}
                    if unread
                    else {}
                ),
                **({"thresholds_in_formulas": compared} if compared else {}),
            }

        return _Output(
            build,
            "Проверьте меньше кодов за раз.",
            series,
            cells=cells,
            texts=[
                *(str(check.get(f) or "") for check in checks for f in ("detail", "mismatch")),
                *compared,
            ],
        )

    # rank_rows

    def _rank_rows(self, book: Book, args: dict[str, Any]) -> _Output:
        if args.get("rows"):
            chosen = [self._row(book, ref) for ref in dict.fromkeys(args["rows"])]
        else:
            # Ряды другой длины той же строки в общий отбор не идут: это не ещё одна статья.
            chosen = [s for s in _sheet_rows(book, args.get("sheet")) if s.ref not in book.apart]
        if section := args.get("section"):
            wanted = _fold(section)
            chosen = [s for s in chosen if any(wanted in _fold(p) for p in s.path)]
            if not chosen:
                raise ToolError(
                    "unknown_section",
                    "Раздела с таким названием нет. Разделы видны в book_overview.",
                )
        by, where = args["by"], args.get("where")
        period = args.get("period")
        refused: list[ToolError] = []
        measured: list[tuple[Series, dict[str, Any]]] = []
        skipped: dict[str, int] = {}
        for series in chosen:
            keys = None
            if not series.points and series.singles:
                reason = "нет периодов: значение читает read_rows"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            if period is not None:
                try:
                    keys = set(resolve(period, series, self._today, self._anchor).keys)
                except ToolError as exc:
                    # Период не ложится на этот ряд - пропускаем ряд; кривая структура - отказ.
                    if exc.code not in _ROW_PERIOD_CODES:
                        raise
                    refused.append(exc)
                    skipped["нет нужных периодов"] = skipped.get("нет нужных периодов", 0) + 1
                    continue
            points = [p for p in _filled(series) if keys is None or p.key in keys]
            found = _metric(by, points, series.ref)
            if isinstance(found, str):
                skipped[found] = skipped.get(found, 0) + 1
                continue
            if where and not _holds(found["value"].exact, where["op"], where["value"]):
                continue
            found["keys"] = [p.key for p in points]
            measured.append((series, found))
        if refused and len(refused) == len(chosen):
            raise refused[0]
        if skipped:
            count = sum(skipped.values())
            logger.info("analyst rank skipped rows=%d reasons=%d", count, len(skipped))
        totals = _totals(book, measured)
        groups: dict[tuple, list[tuple[Series, dict[str, Any]]]] = {}
        for series, found in measured:
            groups.setdefault(_group(series, by), []).append((series, found))
        descending = args.get("order", "desc") == "desc"
        limit = args.get("limit", 5)
        include = args.get("include_totals", False)
        ordered = []
        for group, members in sorted(groups.items(), key=lambda g: -len(g[1])):
            members.sort(key=lambda m: _order(m, by), reverse=descending)
            plain = _collapse([(s, f) for s, f in members if include or s.ref not in totals])
            total = _collapse([(s, f) for s, f in members if s.ref in totals and not include])
            ordered.append((group, plain, total))

        def item(series: Series, found: dict, others: list[Series]) -> dict[str, Any]:
            entry = {
                "ref": series.ref,
                "label": series.label,
                "sheet": series.sheet,
                "unit": _unit(series),
                **{k: v for k, v in found.items() if k != "keys"},
            }
            if others:
                entry["same_values_in"] = _same_on(series, others)
            if series.ref in totals:
                entry["total_of"] = totals[series.ref][:6]
            return entry

        def build(level: int) -> dict[str, Any]:
            shown = max(2, limit >> level)
            result: dict[str, Any] = {"by": by, "order": args.get("order", "desc"), "groups": []}
            for group, plain, total in ordered[: max(1, 6 >> level)]:
                entry: dict[str, Any] = {
                    "group": _group_name(group),
                    "rows_in_group": len(plain),
                    "top": [item(*m) for m in plain[:shown]],
                }
                if total:
                    entry["totals_apart"] = [item(*m) for m in total[: max(1, 3 >> level)]]
                result["groups"].append(entry)
            if len(ordered) > len(result["groups"]):
                result["groups_not_shown"] = len(ordered) - len(result["groups"])
            if skipped:
                result["skipped"] = dict(skipped)
            if not ordered:
                result["note"] = "Под условия не подошла ни одна строка."
            return result

        return _Output(build, "Сузьте sheet, section или rows, уменьшите limit.")

    # calc

    def _calc(self, book: Book, args: dict[str, Any]) -> _Output:
        expression, rows = _named_refs(args["expression"], dict(args.get("rows") or {}))
        if not rows:
            raise ToolError(
                "bad_args",
                "rows: назовите хотя бы один ряд, числа берут из строк. Тот же расчёт рядами: "
                + self._with_rows(book, expression),
            )
        inputs = {name: self._operand(book, ref) for name, ref in rows.items()}
        result = calculate(
            expression, inputs, args.get("period"), today=self._today, anchor=self._anchor
        )
        series = replace(result.series, label=args.get("title") or result.series.label)
        points = list(series.points)
        hints = self._fix_hints(book, rows, inputs, result.inputs, expression)

        def build(level: int) -> dict[str, Any]:
            shown = self._points(book, series, points, (400, 40, 20, 8)[level])
            stats = dict(result.stats)
            if len(points) > 12 or level:
                stats.pop("steps", None)
            return {
                "title": series.label,
                "expression": args["expression"],
                "period_read": result.read,
                "unit": _unit(series),
                **({"notes": list(result.notes)} if result.notes else {}),
                **({"fix_hint": hints[: max(1, 4 >> level)]} if hints else {}),
                **shown,
                **({"stats": _plain(stats)} if len(points) > 1 else {}),
                "inputs": {
                    name: {"ref": used["ref"], "cells": _span(used["cells"])}
                    for name, used in result.inputs.items()
                },
            }

        return _Output(build, "Задайте period, чтобы сузить результат.", {"result": series})

    def _operand(self, book: Book, ref: str) -> Series:
        """Ряд расчёта; значение вне периодов (по ref строки или по адресу) - число."""
        if "!" in ref:
            sheet, address = split_cell(ref)
            cell = f"{sheet}!{address.upper()}"
            single = book.single(cell)
            if single is None:
                raise ToolError(
                    "unknown_ref",
                    "Значения вне периодов по такому адресу нет: адреса показывают find_rows "
                    "и read_rows.",
                )
            series = book.row(book.row_of(cell))
            found = [resolved(single, self._outside.get(cell))]
        else:
            series = self._row(book, ref)
            if series.points or not series.singles:
                return series
            series = self._resolved(series)
            numbers = [s for s in series.singles if s.value is not None]
            found = [s for s in numbers if s.role == "value"] or numbers or list(series.singles)
        if len(found) > 1:
            listed = ", ".join(f"{s.cell} ({s.key[:30]})" for s in found[:8])
            raise ToolError(
                "several_values",
                f"У строки {series.ref} несколько значений: назови адрес. {listed}.",
            )
        if found[0].role == "unread":
            raise ToolError(
                "not_read",
                f"В ячейке {found[0].cell} значение есть, но не прочитано: read_rows по строке "
                "попробует дочитать.",
            )
        if found[0].value is None:
            raise ToolError("not_a_number", f"В ячейке {found[0].cell} не число, считать нечего.")
        logger.info("analyst calc constant=used")
        return constant(series, found[0])

    def _with_rows(self, book: Book, expression: str) -> str:
        """Выражение из одних чисел - рядами: число, стоящее ровно в одной ячейке, заменяем."""

        def cell(m: re.Match) -> str:
            digits = len(m[0].partition(".")[2])
            step = Decimal(1).scaleb(-digits)
            found = [
                (series.ref, None if point.role else point.key)
                for series in book.rows
                for point in (series.points or series.singles)
                if point.value is not None and abs(point.value) < 10**18
                and point.value.quantize(step) == Decimal(m[0])
            ]  # fmt: skip
            if len(found) != 1:
                return m[0]
            ref, key = found[0]
            return ref if key is None else f'at({ref}, "{key}")'

        said = re.sub(r"(?<![\w.])\d{1,18}(?:\.\d{1,12})?(?![\w.])", cell, expression[:200])
        if said != expression[:200]:
            return said
        logger.info("analyst calc hint=rows_example reason=numbers_not_found")
        return 'at(rN, "2027") - at(rN, "2025") или sum(rN) / at(rM, "2027"); rN, rM - строки.'

    def _fix_hints(
        self, book: Book, rows: dict[str, str], inputs: dict[str, Series], used: dict,
        expression: str,
    ) -> list[str]:  # fmt: skip
        """Готовые fix(...) для взятых в расчёт ячеек с доказанной ошибкой и известным
        верным значением; у годового итога - исправленный итог или как его собрать."""
        hints: list[str] = []
        for name, source in inputs.items():
            cells = set(used.get(name, {}).get("cells") or ())
            ref = rows[name]
            for issue in self.issues:
                for bad, (stands, right) in zip(issue.cells, issue.pairs, strict=False):
                    if right is None:
                        continue
                    for point in source.points:
                        if point.cell not in cells or point.cell not in issue.affected:
                            continue
                        if "fix(" in expression and f'"{point.key}"' in expression:
                            continue
                        was, now = tidy(stands), tidy(right)
                        if point.cell == bad:
                            hints.append(
                                f"{ref} за {point.key}: в ячейке ошибка (стоит {was}, верно "
                                f'{now}): fix({ref}, "{point.key}", {now:f})'
                            )
                        elif (
                            point.cell in book.used_by(bad)
                            and point.value is not None
                            and _ONE_SUM.fullmatch(str(point.formula or ""))
                        ):
                            total = tidy(point.value - stands + right)
                            hints.append(
                                f"{ref} за {point.key}: итог включает ошибочную ячейку, верно "
                                f'{total}: fix({ref}, "{point.key}", {total:f})'
                            )
                        elif point.cell in book.used_by(bad):
                            hints.append(
                                f"{ref} за {point.key}: считается из ошибочной ячейки, верного "
                                "значения код не посчитал: соберите его из исправленных слагаемых."
                            )
        if hints:
            logger.info("analyst calc hint=fix count=%d", len(hints))
        return list(dict.fromkeys(hints))

    # trace

    def _node(self, book: Book, cell: str, key: str = "") -> dict[str, Any]:
        ref = book.row_of(cell)
        node: dict[str, Any] = {"cell": cell}
        if ref is not None:
            series = book.row(ref)
            node.update(ref=ref, label=series.label, unit=_unit(series))
            if point := next((p for p in series.points if p.cell == cell), None):
                node["period"] = key = point.key
            elif single := book.single(cell):
                node["column"] = single.key[:60]
                if single.value is None and single.text:
                    node["text"] = single.text[:80]
        if book.knows(cell):
            node["value"] = _num(book.value(cell), cell=cell, key=key, ref=ref or "")
        else:
            node.update(self._outside_cell(cell))
        return node

    def _inputs(self, book: Book, cell: str) -> tuple[list[tuple[str, dict]], list[str], int]:
        """Ячейки, из которых считается ``cell``, с знаком и ролью; диапазоны развёрнуты."""
        text = book.formula(cell)
        if text is None:
            return [], [], 0, 0
        sheet, _ = split_cell(cell)
        terms, constants = formulas.parse(text)
        refs = [(t.ref, t) for t in terms]
        parsed = {parse_rect(r, sheet) for r, _ in refs}
        # Имена диапазонов разбор формулы не видит: берём из ссылок графа, знак неизвестен.
        refs += [(r, None) for r in book.refs(cell) if parse_rect(r, sheet) not in parsed]
        found: list[tuple[str, dict]] = []
        skipped = unread = 0
        for ref, term in refs:
            rect = parse_rect(ref, sheet)
            if rect is None:
                continue
            name, c1, r1, c2, r2 = rect
            single = c1 == c2 and r1 == r2
            if (c2 - c1 + 1) * (r2 - r1 + 1) > _RANGE_CELLS:
                logger.info("analyst trace skipped reason=range_limit")
                found.append(("", {"range": ref, "note": "диапазон слишком большой"}))
                continue
            mark = {}
            if term is not None:
                mark["sign"] = term.sign
                if term.role:
                    mark["role"] = term.role
                if term.func:
                    mark["inside"] = term.func
            for line in range(r1, r2 + 1):
                for col in range(c1, c2 + 1):
                    target = f"{name}!{col_name(col)}{line}"
                    empty = book.value(target) is None and book.formula(target) is None
                    if not single and empty:
                        # Ячейка вне строк книги не прочитана: пустой её называть нельзя.
                        if book.knows(target):
                            skipped += 1
                        else:
                            unread += 1
                        continue
                    found.append((target, mark))
        return found, constants, skipped, unread

    def _trace(self, book: Book, args: dict[str, Any]) -> _Output:
        if ("row" in args) == ("cell" in args):
            raise ToolError("bad_args", "Нужно ровно одно: row (ref строки) или cell (Лист!F12).")
        direction, depth = args["direction"], args.get("depth", 1)
        extra: dict[str, Any] = {}
        if "row" in args and not (found := self._row(book, args["row"])).points and found.singles:
            numbers = [s for s in found.singles if s.value is not None] or list(found.singles)
            formulas_first = [s for s in numbers if s.formula] if direction == "inputs" else []
            start = (formulas_first or numbers)[0].cell
            extra["period_read"] = f"у строки нет периодов; разобрана ячейка {start}"
            logger.info("analyst trace start=single_value")
        elif "row" in args:
            series = self._row(book, args["row"])
            keys, read, notes = self._select(series, args.get("period"))
            wanted = None if keys is None else set(keys)
            points = [p for p in series.points if p.cell and (wanted is None or p.key in wanted)]
            with_formula = [p for p in points if p.formula] if direction == "inputs" else []
            usable = with_formula or [p for p in points if p.value is not None] or points
            if not usable:
                raise ToolError(
                    "no_cells", "У этого ряда нет ячеек книги: трассируйте его входы по ref."
                )
            start = usable[-1].cell
            extra["period_read"] = f"{read}; разобран период {usable[-1].key}"
            if notes:
                extra["period_notes"] = notes
        else:
            if "period" in args:
                raise ToolError("bad_args", "period действует только вместе с row.")
            sheet, address = split_cell(args["cell"])
            start = f"{sheet}!{address.upper()}"
            known = book.knows(start) or book.formula(start) or book.used_by(start)
            if not sheet or not known:
                raise ToolError("unknown_cell", "Такой ячейки нет. Формат: Лист!F12.")
        head = self._node(book, start)
        head["formula"] = book.formula(start) or head.get("formula")
        nodes: list[dict[str, Any]] = []
        seen = {start}
        queue = [(start, 1)]
        dropped = blank = unread = 0
        while queue:
            cell, level = queue.pop(0)
            if direction == "inputs":
                children, constants, skipped, missing = self._inputs(book, cell)
                blank += skipped
                unread += missing
            else:
                children, constants = [], []
                for user in book.used_by(cell):
                    mine = next(
                        (m for t, m in self._inputs(book, user)[0] if t == cell), {}
                    )
                    children.append((user, mine))
            if constants:
                owner = head if cell == start else next(n for n in nodes if n["cell"] == cell)
                owner["constants"] = [
                    Num(Decimal(c), cell=cell, key="constant", ref=book.row_of(cell) or "")
                    for c in constants[:8]
                ]
            for target, mark in children:
                if len(nodes) >= TRACE_NODES:
                    dropped += 1
                    continue
                if not target:
                    nodes.append({"level": level, "of": cell, **mark})
                    continue
                if target in seen:
                    if target == start:
                        nodes.append({"level": level, "of": cell, "cell": target, "cycle": True})
                    continue
                seen.add(target)
                node = {"level": level, **self._node(book, target), **mark}
                if level > 1:
                    node["of"] = cell
                if text := book.formula(target):
                    node["formula"] = text[:120]
                nodes.append(node)
                if level < depth:
                    queue.append((target, level + 1))
        if book.dynamic and direction == "used_by":
            extra["incomplete"] = "в книге есть OFFSET/INDIRECT: часть зависимостей не видна"
        if blank:
            extra["blank_cells_in_ranges"] = blank
        if unread:
            logger.info("analyst trace unread cells=%d", unread)
            extra["unread_cells_in_ranges"] = (
                f"{unread} ячеек диапазона вне строк книги не прочитаны: это не пустые значения"
            )
        if dropped:
            extra["truncated"] = True
            extra["nodes_not_shown"] = f"показаны {TRACE_NODES} узлов, ещё не менее {dropped}"
            logger.info("analyst truncated tool=trace reason=node_limit")
        if not nodes:
            extra["note"] = (
                "Значение введено числом, формулы нет."
                if direction == "inputs" and head["formula"] is None
                else "Ссылок на ячейки не найдено."
            )

        def build(level: int) -> dict[str, Any]:
            shown = nodes
            if level:
                drop = {"formula", "unit"} if level == 1 else {"formula", "unit", "inside", "of"}
                shown = [{k: v for k, v in n.items() if k not in drop} for n in nodes]
            if level == 3:
                shown = shown[:15]
            return {"direction": direction, **extra, "start": head, "nodes": shown}

        return _Output(build, "Уменьшите depth или разберите отдельный вход по его ref.")

    # book_overview

    def _book_overview(self, book: Book, args: dict[str, Any]) -> _Output:
        rows = _sheet_rows(book, args.get("sheet"))
        sheets: dict[str, list[Series]] = {}
        for series in rows:
            sheets.setdefault(series.sheet, []).append(series)
        counts: dict[str, int] = {}
        applicable = 0
        for series in rows:
            for kind in book.meta[series.ref].statuses:
                if kind == "not_applicable":
                    continue
                applicable += 1
                if kind not in _ORDINARY:
                    counts[_STATUS_WORDS[kind]] = counts.get(_STATUS_WORDS[kind], 0) + 1
        checks = [s for s in rows if book.meta[s.ref].check_row]

        def build(level: int) -> dict[str, Any]:
            listed = []
            for name, members in sheets.items():
                axes: dict[str, None] = {}
                for series in members:
                    if series.grain and series.points:
                        axes[
                            f"{series.grain}: {series.points[0].key}..{series.points[-1].key} "
                            f"({len(series.points)})"
                        ] = None
                entry: dict[str, Any] = {
                    "sheet": name,
                    "rows": len(members),
                    "rows_with_numbers": sum(bool(_numbers(s)) for s in members),
                    "periods": list(axes)[: max(1, 4 - level)],
                }
                if alone := sum(bool(s.singles) and not s.points for s in members):
                    entry["rows_without_periods"] = alone
                if not args.get("sheet") and level >= 2:
                    entry = {"sheet": name, "rows": len(members)}
                else:
                    sections = list(dict.fromkeys(s.path[0] for s in members if s.path))
                    keep = (60 if args.get("sheet") else 6) >> level
                    if sections:
                        entry["sections"] = sections[:keep]
                    if len(sections) > keep:
                        entry["sections_not_shown"] = len(sections) - keep
                listed.append(entry)
            missing = sum(counts.values())
            return {
                "sheets": listed,
                "rows": len(rows),
                "points": applicable,
                "without_value": dict(counts),
                "without_value_pct": round(100 * missing / applicable, 1) if applicable else 0,
                "check_rows": [
                    {"ref": s.ref, "label": s.label, "sheet": s.sheet}
                    for s in checks[: max(3, 20 >> level)]
                ],
                **({} if args.get("sheet") else _unread(book)),
            }

        return _Output(build, "Задайте sheet, чтобы увидеть разделы одного листа.")


# --- сортировка -------------------------------------------------------------------------------


def _span(cells: list[str]) -> str:
    if len(cells) < 2:
        return "".join(cells)
    return f"{cells[0]}..{cells[-1].rpartition('!')[2]} ({len(cells)})"


def _short_read(
    item: dict[str, Any], points: list[Point], *, with_keys: bool
) -> dict[str, Any]:
    """Много рядов сразу: только то, без чего ряд не прочитать."""
    keep = (
        "ref", "label", "sheet", "unit", "period_read", "values_truncated", "points", "basis",
        "period_notes", "variants", "values_without_period",
    )
    if not with_keys:  # рядов много: пометки о происхождении чисел не влезают
        keep = tuple(k for k in keep if k not in ("basis", "period_notes"))
    short = _clip({k: item[k] for k in keep if k in item}, 60)
    if "values_truncated" in short and with_keys:
        short["all_keys"] = item["all_keys"]
    elif "values_truncated" in short:
        short["keys"] = f"{points[0].key}..{points[-1].key} ({len(points)})"
    stats = item["stats"]
    wanted = ("change", "change_pct", "reason", "neighbors", "sign_changes", "whole_row")
    short["stats"] = {k: stats[k] for k in wanted if k in stats and stats[k] != []}
    return short


# --- проверки ---------------------------------------------------------------------------------

_PASSED = ("ПРОВЕРЕНО", "РАССЧИТАНО")
_NOT_COMPARED = "только посчитано, не сверялось"
_BROKEN = "НАРУШЕНО"
_NO_DATA = "НЕ ПРОВЕРЕНО - НЕДОСТАТОЧНО ДАННЫХ"
_SIDES = ("gap", "ratio", "left", "right")


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _metric(by: str, points: list[Point], ref: str) -> dict[str, Any] | str:
    """Мера строки для сортировки или причина, по которой её нельзя посчитать."""
    if not points:
        return "нет чисел в периоде"

    def at(point: Point, value: Decimal) -> Num:
        return Num(value, cell=point.cell, key=point.key, ref=ref)

    if by in {"value", "abs"}:
        last = points[-1]
        return {"value": at(last, abs(last.value) if by == "abs" else last.value), "at": last.key}
    if by in {"min", "max"}:
        best = (min if by == "min" else max)(points, key=lambda p: p.value)
        return {"value": at(best, best.value), "at": best.key}
    if len(points) < 2:
        return "для изменения нужны два периода"
    first, last = points[0], points[-1]
    change = last.value - first.value
    if by == "change_pct":
        if first.value <= 0:
            return "процент от нуля или отрицательной базы не считается"
        change = change / first.value * 100
    return {
        "value": Num(change, ref=ref),
        "from": _value_at(first, ref),
        "to": _value_at(last, ref),
    }


def _holds(value: Decimal, op: str, bound: float) -> bool:
    other = Decimal(str(bound))
    return {
        "<": value < other,
        "<=": value <= other,
        ">": value > other,
        ">=": value >= other,
        "=": value == other,
        "!=": value != other,
    }[op]


def _group(series: Series, by: str) -> tuple:
    """Что можно сравнивать между собой: вид, валюта, известен ли масштаб, шкала периодов."""
    if by == "change_pct":
        return (None, None, None, False, series.grain)
    money = series.kind in {"money", "price", None}
    return (
        series.kind,
        series.currency if money else None,
        series.unit_per if series.kind == "price" else None,
        money and series.scale is not None,
        series.grain,
    )


def _group_name(group: tuple) -> str:
    kind, currency, per, scaled, grain = group
    names = {"money": "деньги", "rate": "ставки", "price": "цены", "ratio": "коэффициенты"}
    parts = [names.get(kind, "без единицы" if currency is None else "")]
    parts += [currency, f"за {per}" if per else None]
    if kind == "money" and not scaled:
        parts.append(_NO_SCALE)
    parts.append({"year": "годы", "quarter": "кварталы", "month": "месяцы"}.get(grain, grain))
    return ", ".join(p for p in parts if p) or "все строки, в процентах"


def _order(member: tuple[Series, dict[str, Any]], by: str) -> Decimal:
    """Ключ сортировки в базовых единицах: тыс. и млн одной валюты сравнимы."""
    series, found = member
    scale = series.scale if by != "change_pct" and series.scale is not None else Decimal(1)
    return found["value"].exact * scale


# Функции, внутри которых прошлый остаток остаётся слагаемым.
_ADDEND_IN = ("", "IF", "IFERROR", "ISERROR", "ABS")


def _copies(book: Book, cell: str, ref: str) -> bool:
    """Ячейка - просто ссылка на строку ``ref``: так «на начало» повторяет прошлый конец."""
    text = book.formula(cell)
    if text is None:
        return False
    terms, constants = formulas.parse(text)
    if len(terms) != 1 or constants or terms[0].sign != "+" or terms[0].func:
        return False
    rect = parse_rect(terms[0].ref, split_cell(cell)[0])
    if rect is None or (rect[1], rect[2]) != (rect[3], rect[4]):
        return False
    return book.row_of(f"{rect[0]}!{col_name(rect[1])}{rect[2]}") == ref


def _totals(book: Book, measured: list[tuple[Series, dict[str, Any]]]) -> dict[str, list[str]]:
    """Итоги: формула ссылается на две и более других отобранных строк той же меры."""
    group = {s.ref: _group(s, "value") for s, _ in measured}
    found: dict[str, list[str]] = {}
    for series, metric in measured:
        wanted = set(metric["keys"])
        point = next((p for p in reversed(series.points) if p.formula and p.key in wanted), None)
        if point is None:
            continue
        sheet, _ = split_cell(point.cell)
        parts: dict[str, None] = {}
        carried = False
        # Статьи под SUM - сумма, даже если в другой ветке формула берёт свой прошлый период.
        summed = "SUM(" in point.formula.upper()
        for term in formulas.parse(point.formula)[0]:
            rect = parse_rect(term.ref, sheet)
            if rect is None:
                continue
            name, c1, r1, c2, r2 = rect
            if (c2 - c1 + 1) * (r2 - r1 + 1) > _RANGE_CELLS:
                continue
            for line in range(r1, r2 + 1):
                for col in range(c1, c2 + 1):
                    cell = f"{name}!{col_name(col)}{line}"
                    ref = book.row_of(cell)
                    # Ссылка на себя в другом периоде (прямо или через строку «на начало») -
                    # это перенос остатка, а не сумма статей.
                    previous = (ref == series.ref and cell != point.cell) or (
                        ref and ref != series.ref and _copies(book, cell, series.ref)
                    )
                    # «прошлое * (1 + темп)» - не слагаемое, хотя стоит первым.
                    addend = not term.role and term.func in _ADDEND_IN and not re.search(
                        rf"{re.escape(term.ref)}\s*[*/]", point.formula
                    )
                    if previous and not summed and addend:
                        carried = True
                    if ref and ref != series.ref and group.get(ref) == group[series.ref]:
                        parts[ref] = None
        if len(parts) >= 2 and not carried:
            found[series.ref] = list(parts)
    return found
