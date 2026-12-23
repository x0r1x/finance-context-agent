"""Выражение по рядам. Модель задаёт только формулу и имена, числа берёт и считает код.

Дерево разбора проверяется по белому списку до вычисления (образец - calculate.py, он
работает с ячейками, а не с рядами). Итоги по периодам (sum, avg, cum и т. п.) считаются
по общим периодам всех своих операндов, поэтому выражение проходится дважды: первый раз
собираем периоды операндов, второй раз считаем по их пересечению.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Context, Decimal, DivisionByZero, InvalidOperation, Overflow, localcontext
from typing import Any

from finance_context_agent.analyst.periods import OPS, calendar, grain_of, resolve, shown
from finance_context_agent.analyst.series import Point, Series, ToolError
from finance_context_agent.analyst.stats import describe, tidy

logger = logging.getLogger(__name__)

MAX_LENGTH = 500
MAX_DEPTH = 50
SCALAR = "*"  # ключ единственной точки у итога без оси

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARE = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "=", ast.NotEq: "!=",
}
_AGGREGATES = ("sum", "avg", "first", "last")
MAX_POWER = 50
_ARITY = {
    "prev": (1, 1), "lag": (1, 2), "abs": (1, 1), "min": (1, 8), "max": (1, 8),
    "round": (1, 2), "cum": (1, 1), "sum": (1, 1), "avg": (1, 1), "first": (1, 1),
    "last": (1, 1), "at": (2, 2), "year": (1, 1), "year_end": (1, 1), "when": (3, 3),
    "fix": (3, 3), "each": (1, 1),
}
_ALLOWED = (
    "Разрешено: + - * /, степень ** или ^ с числом до 50 по модулю, "
    "скобки, унарный минус, числа, имена рядов, сравнения < <= > >= == !=, "
    "функции prev(x), lag(x, n), abs(x), min, max, round(x, n), cum(x), sum(x), avg(x), "
    'first(x), last(x), at(x, "2021") (коротко r40@2021), year(x), year_end(x), '
    'when(cond, a, b), fix(x, "2026Q3", -1.5) - ряд с заменённым значением одного периода, '
    'each(n) - число, которое правда берётся в каждом периоде.'
)
_ADDITIVE_NOTE = "сумма по периодам осмысленна только для потоков, не для остатков на дату"

Cell = tuple[Decimal | None, frozenset]  # значение и откуда: (имя, ключ); ("", ключ) - деление на 0


@dataclass(frozen=True)
class _Value:
    data: dict[str, Cell]
    grain: str | None = None  # None - скаляр
    texts: dict[str, str] | None = None
    kind: str | None = None
    currency: str | None = None
    scale: Decimal | None = None
    unit_per: str | None = None
    literal: bool = False
    boolean: bool = False
    selected: bool = False  # период уже применён (cum)
    each: bool = False  # число, которое модель явно назвала ежепериодным
    # Число из выражения, прибавленное к каждому периоду денежного ряда; None - такого нет.
    spread: Decimal | None = None
    constant: bool = False  # значение вне периодов из книги

    @property
    def scalar(self) -> bool:
        return self.grain is None


@dataclass(frozen=True)
class CalcResult:
    series: Series  # ref пустой, его даёт вызывающий; у точек cell=""
    stats: dict[str, Any]
    inputs: dict[str, dict[str, Any]]  # имя -> {"ref", "cells"}
    notes: tuple[str, ...]
    read: str


_THOUSANDS = (Decimal(10) ** 3, Decimal(10) ** 6, Decimal(10) ** 9)


def _bad(message: str) -> ToolError:
    return ToolError("bad_expression", f"{message} {_ALLOWED}")


def _constant(node: ast.AST, depth: int = 0) -> Decimal | None:
    """Значение выражения из одних чисел (показатель степени); иначе ``None``."""
    if depth > 8:
        return None
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value = _constant(node.operand, depth + 1)
        return None if value is None else -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _constant(node.left, depth + 1), _constant(node.right, depth + 1)
        if left is None or right is None or not (left.is_finite() and right.is_finite()):
            return None
        if isinstance(node.op, ast.Div):
            return left / right if right else None
        ops = {ast.Add: left.__add__, ast.Sub: left.__sub__, ast.Mult: left.__mul__}
        return ops[type(node.op)](right)
    return None


def _check(node: ast.AST, names: set[str], known: Sequence[str], depth: int = 0) -> None:
    """Белый список узлов. Имена функций и рядов - отдельные пространства."""
    if depth > MAX_DEPTH:
        raise _bad("Слишком глубокая вложенность.")

    def down(child: ast.AST) -> None:
        _check(child, names, known, depth + 1)

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        down(node.left)
        power = _constant(node.right)
        if power is None or not power.is_finite() or abs(power) > MAX_POWER:
            raise _bad(f"Показатель степени - число от -{MAX_POWER} до {MAX_POWER}.")
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        down(node.left)
        down(node.right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        down(node.operand)
    elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        down(node.left)
        down(node.comparators[0])
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if not Decimal(str(node.value)).is_finite():
            raise _bad("Число слишком большое.")
    elif isinstance(node, ast.Name):
        if node.id not in known:
            raise _bad(f"Неизвестное имя {node.id[:40]!r}; есть: {', '.join(known)}.")
        names.add(node.id)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        _explain(node)
        low, high = _ARITY.get(name, (None, None))
        if low is None or not low <= len(node.args) <= high:
            raise _bad(f"Функция {name[:40]!r} неизвестна или у неё другое число аргументов.")
        args = node.args
        if name == "each" and _constant(args[0]) is None:
            raise _bad("each берёт число.")
        if name == "fix":
            if not (isinstance(args[1], ast.Constant) and type(args[1].value) is str
                    and _constant(args[2]) is not None):  # fmt: skip
                raise _bad('fix(ряд, "период", верное значение числом), например '
                           'fix(x, "2026Q3", -1.5).')  # fmt: skip
            args = args[:1]
        if name in ("lag", "round") and len(args) == 2:
            top = 1000 if name == "lag" else 10
            extra = args[1]
            if not (isinstance(extra, ast.Constant) and type(extra.value) is int
                    and 0 <= extra.value <= top):
                raise _bad(f"Второй аргумент {name} - целое число от 0 до {top}.")
            args = args[:1]
        if name == "at":
            if not (isinstance(args[1], ast.Constant) and type(args[1].value) is str):
                raise _bad('Второй аргумент at - ключ периода строкой, например at(x, "2021").')
            args = args[:1]
        for child in args:
            down(child)
    elif isinstance(node, ast.Tuple) and node.elts:
        said = ", следующим вызовом ".join(ast.unparse(e) for e in node.elts[:3])
        raise _bad(f"Одно выражение на вызов: сначала {said}.")
    else:
        raise _bad("Такая конструкция не разрешена.")


def _explain(node: ast.Call) -> None:
    """Частые промахи с итогом: отказ с готовым исправленным выражением."""
    name, args = node.func.id, node.args  # type: ignore[attr-defined]
    if name not in ("sum", "avg") or len(args) < 2:
        return
    keys = [a.value for a in args[1:] if isinstance(a, ast.Constant) and type(a.value) is str]
    if len(keys) == len(args) - 1:
        period = json.dumps({"from": keys[0], "to": keys[-1]})
        raise _bad(
            f"Периоды задают полем period, а не в скобках: выражение {name}"
            f"({ast.unparse(args[0])}), period={period}."
        )
    if all(isinstance(a, ast.Call) for a in args):
        plus = " + ".join(ast.unparse(a) for a in args).replace("'", '"')
        raise _bad(f"{name}() берёт один ряд; отдельные значения складывают плюсом: {plus}.")


class _Evaluator:
    def __init__(
        self,
        series: dict[str, Series],
        domain: dict[str, set[str]] | None,
        period: Any,
        today: date,
        anchor: str | Sequence[str] | None,
    ) -> None:
        self.series = series
        self.domain = domain  # None - первый проход
        self.period = period
        self.today = today
        self.anchor = anchor
        self.seen: dict[str, list[set[str]]] = {}
        self.picked: list[tuple[str, str]] = []  # (read, выбранные ключи) итогов
        self.notes: list[str] = []
        self.seen_totals = False  # был ли хоть один итог, к которому применён период

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def eval(self, node: ast.AST) -> _Value:
        if isinstance(node, ast.Constant):
            return _Value({SCALAR: (Decimal(str(node.value)), frozenset())}, literal=True)
        if isinstance(node, ast.Name):
            return self.load(node.id)
        if isinstance(node, ast.UnaryOp):
            value = self.number(self.eval(node.operand))
            if isinstance(node.op, ast.UAdd):
                return value
            return self.map(value, lambda v: -v)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self.power(self.number(self.eval(node.left)), _constant(node.right))
        if isinstance(node, ast.BinOp):
            left, right = self.eval(node.left), self.eval(node.right)
            out = self.binary(_BINARY[type(node.op)], left, right)
            if isinstance(node.op, ast.Add | ast.Sub):
                for row, number in ((left, right), (right, left)):
                    if _typed(number) and not row.scalar and row.kind == "money" \
                            and len(row.data) > 1:  # fmt: skip
                        out = replace(out, spread=number.data[SCALAR][0])
                    if number.constant and row.kind == "money" and len(row.data) > 1:
                        self.note(
                            "значение без периода прибавлено в каждом периоде: если оно разовое, "
                            "задай его fix в нужном периоде"
                        )
            return out
        if isinstance(node, ast.Compare):
            return self.compare(
                _COMPARE[type(node.ops[0])], self.eval(node.left), self.eval(node.comparators[0])
            )
        return self.call(node.func.id, node.args)  # type: ignore[attr-defined]

    def load(self, name: str) -> _Value:
        series = self.series[name]
        data = {p.key: (p.value, frozenset({(name, p.key)})) for p in series.points}
        units = dict(
            kind=series.kind, currency=series.currency, scale=series.scale,
            unit_per=series.unit_per,
        )
        if len(series.points) == 1 and series.points[0].key == SCALAR:
            return _Value(data, constant=all(p.cell for p in series.points), **units)
        texts = {p.key: p.text for p in series.points}
        return _Value(data, grain=grain_of(series), texts=texts, **units)

    @staticmethod
    def number(value: _Value) -> _Value:
        if value.boolean:
            raise _bad("Результат сравнения можно использовать только в when или как итог.")
        return value

    @staticmethod
    def map(value: _Value, fn) -> _Value:
        data = {k: (None if v is None else fn(v), src) for k, (v, src) in value.data.items()}
        return replace(value, data=data, literal=False)

    # --- выравнивание и единицы ---

    def align(self, values: list[_Value]) -> tuple[_Value, list[str]]:
        """Общая ось операндов: (операнд-образец, ключи)."""
        vectors = [v for v in values if not v.scalar]
        if not vectors:
            return values[0], [SCALAR]
        base = vectors[0]
        keys = list(base.data)
        for other in vectors[1:]:
            if other.grain != base.grain:
                raise ToolError(
                    "grain_mismatch",
                    f"Ряды разной шкалы ({base.grain} и {other.grain}) не складываются. "
                    "Приведите мелкий к годам: year(x) для потоков, year_end(x) для остатков.",
                )
            common = [k for k in keys if k in other.data]
            if not common:
                raise ToolError(
                    "no_common_periods",
                    f"Нет общих периодов: {keys[0]} - {keys[-1]} и "
                    f"{next(iter(other.data))} - {list(other.data)[-1]}.",
                )
            if len(common) < max(len(keys), len(other.data)):
                self.note(f"взяты только общие периоды рядов: {common[0]} - {common[-1]}")
            keys = common
        return base, keys

    def zip(self, values: list[_Value], fn, **result: Any) -> _Value:
        base, keys = self.align(values)
        data = {}
        for key in keys:
            cells = [v.data[SCALAR if v.scalar else key] for v in values]
            sources = frozenset().union(*(src for _, src in cells))
            inputs = [v for v, _ in cells]
            out = None if any(v is None for v in inputs) else fn(*inputs)
            if out is _DIV_ZERO:
                out, sources = None, sources | {("", key)}
            data[key] = (out, sources)
        spread = result.pop("spread", _spread(values))
        return _Value(
            data, grain=base.grain, texts=base.texts,
            selected=any(v.selected for v in values), spread=spread, **result,
        )

    def same_units(self, values: list[_Value]) -> tuple[list[Decimal], dict[str, Any]]:
        """Сложение, сравнение, min/max, ветки when: множители к масштабу первого ряда."""
        rows = [v for v in values if not v.literal]
        if not rows:
            return [Decimal(1)] * len(values), {"literal": True}
        currencies = {v.currency for v in rows if v.currency}
        if len(currencies) > 1:
            raise ToolError(
                "currency_mismatch",
                f"Разные валюты: {', '.join(sorted(currencies))}. Без курса их не складывают.",
            )
        kinds = {v.kind for v in rows}
        if len(kinds) > 1:
            self.note("складываются или сравниваются величины разного вида")
        if len({v.unit_per for v in rows}) > 1:
            self.note("у рядов разные единицы измерения (за что цена)")
        first = next((v for v in rows if v.kind in ("money", "price")), rows[0])
        scale = next((v.scale for v in [first, *rows] if v.scale is not None), None)
        factors = []
        for value in values:
            factor = Decimal(1)
            if value.literal:
                if first.kind in ("money", "price") and any(v for v, _ in value.data.values()):
                    self.note("число в выражении взято в единицах первого ряда")
            elif value.scale is not None and scale is not None:
                factor = value.scale / scale
            elif scale is not None and value.kind not in ("rate", "ratio"):
                self.note("масштаб одного из рядов неизвестен, значения взяты как есть")
            factors.append(factor)
        units = dict(
            kind=first.kind or next((v.kind for v in rows if v.kind), None),
            currency=next(iter(currencies), None), scale=scale, unit_per=first.unit_per,
        )
        return factors, units

    def power(self, base: _Value, exponent: Decimal) -> _Value:
        if base.literal:
            units = self.unit_of(base)
        elif base.kind in ("rate", "ratio", None):
            units = {"kind": "ratio" if base.kind else None}
        else:
            self.note("степень от величины с единицей: у результата единицы нет")
            units = {}

        def raise_to(value: Decimal) -> Any:
            if value == 0 and exponent <= 0:
                return _DIV_ZERO
            if value < 0 and exponent != exponent.to_integral_value():
                self.note("дробная степень отрицательного числа не считается")
                return None
            return value**exponent

        return self.zip([base], raise_to, **units)

    def binary(self, op: str, left: _Value, right: _Value) -> _Value:
        left, right = self.number(left), self.number(right)
        if op in "+-":
            (a, b), units = self.same_units([left, right])
            if op == "+":
                return self.zip([left, right], lambda x, y: x * a + y * b, **units)
            return self.zip([left, right], lambda x, y: x * a - y * b, **units)
        if op == "*":
            return self.zip([left, right], lambda x, y: x * y, **self.product(left, right))
        units, factor = self.quotient(left, right)
        # «/ 1000000» у денег - перевод в другие единицы: число 68,7 значит 68,7 млн.
        if right.literal and units.get("scale") and right.data[SCALAR][0] in _THOUSANDS:
            units = {**units, "scale": units["scale"] * right.data[SCALAR][0], "literal": False}
        return self.zip(
            [left, right], lambda x, y: _DIV_ZERO if y == 0 else x / (y * factor), **units
        )

    @staticmethod
    def unit_of(value: _Value) -> dict[str, Any]:
        return dict(
            kind=value.kind, currency=value.currency, scale=value.scale,
            unit_per=value.unit_per, literal=value.literal,
        )

    def unknown_unit(self) -> dict[str, Any]:
        self.note("единицу результата вывести нельзя (например, цена * количество)")
        return {}

    @staticmethod
    def is_hundred(value: _Value) -> bool:
        return value.scalar and value.data[SCALAR][0] == 100

    def product(self, left: _Value, right: _Value) -> dict[str, Any]:
        for share, hundred in ((left, right), (right, left)):
            # Доля, умноженная на 100, - это проценты (или пункты), а не доля.
            if share.kind in ("rate", "ratio") and hundred.literal and self.is_hundred(hundred):
                return {"kind": "percent"}
        if left.literal:
            return self.unit_of(right)
        if right.literal:
            return self.unit_of(left)
        shares = ("rate", "ratio")
        for row, factor in ((left, right), (right, left)):
            if row.kind in ("money", "price") and factor.kind in shares:
                return self.unit_of(row)
        if left.kind in shares and right.kind in shares:
            return {"kind": left.kind if left.kind == right.kind else "ratio"}
        return self.unknown_unit()

    def quotient(self, left: _Value, right: _Value) -> tuple[dict[str, Any], Decimal]:
        one = Decimal(1)
        if right.literal:
            return self.unit_of(left), one
        if left.literal:
            return {}, one
        shares = ("rate", "ratio")
        if left.kind in ("money", "price") and right.kind in shares:
            return self.unit_of(left), one
        if left.kind in shares and right.kind in shares:
            return {"kind": "ratio"}, one
        if left.kind == right.kind and left.kind in ("money", "price"):
            if left.currency != right.currency and left.currency and right.currency:
                self.note("делятся разные валюты: это не коэффициент, единица не выводится")
                return {}, one
            if left.unit_per != right.unit_per:
                self.note("у рядов разные единицы измерения (за что цена)")
            if left.scale is not None and right.scale is not None:
                return {"kind": "ratio"}, right.scale / left.scale
            if left.scale != right.scale:
                self.note("масштаб одного из рядов неизвестен, значения взяты как есть")
            return {"kind": "ratio"}, one
        return self.unknown_unit(), one

    def compare(self, op: str, left: _Value, right: _Value) -> _Value:
        left, right = self.number(left), self.number(right)
        (a, b), _units = self.same_units([left, right])
        test = OPS[op]
        return self.zip(
            [left, right], lambda x, y: Decimal(int(test(x * a, y * b))), boolean=True,
            spread=None,  # порог сравнения: число в каждом периоде тут и задумано
        )

    # --- функции ---

    def per_period(self, value: _Value, periods: int) -> None:
        """Отказ: напечатанное число накопилось бы по периодам, а имелось в виду один раз."""
        if value.spread is None or periods < 2 or self.domain is None:
            return
        number = f"{value.spread.normalize():f}"
        raise ToolError(
            "number_per_period",
            f"Число {number} применится в каждом из {periods} периодов. Разовая поправка - "
            'fix(ряд, "период", верное значение); если число правда берётся каждый период - '
            f"each({number}).",
        )

    def fix(self, value: _Value, node: ast.expr, key: str, new: Decimal) -> _Value:
        if value.scalar:
            raise _bad("fix() меняет период ряда, а не число: fix применяют до sum и at.")
        if key not in value.data:
            keys = list(value.data)
            raise ToolError(
                "unknown_period",
                f"Периода {key[:40]!r} в ряду нет: {keys[0]} - {keys[-1]}. fix ставят на ряд той "
                'же шкалы; год из кварталов: year(fix(x, "2026Q3", значение)).',
            )
        old, sources = value.data[key]
        was = "пусто" if old is None else f"{tidy(old)}"
        self.note(f"fix: {ast.unparse(node)[:60]} за {key}: было {was}, стало {new}")
        if self.domain is not None:
            logger.info("analyst calc fix=applied")
        return replace(value, data={**value.data, key: (new, sources)}, literal=False)

    def call(self, name: str, args: list[ast.expr]) -> _Value:
        if name == "each":
            number = (_constant(args[0]), frozenset())
            return _Value({SCALAR: number}, literal=True, each=True)
        if name == "fix":
            return self.fix(
                self.number(self.eval(args[0])), args[0], args[1].value, _constant(args[2])
            )
        if name == "when":
            return self.when(*(self.eval(a) for a in args))
        if name in ("min", "max") and len(args) > 1:
            values = [self.number(self.eval(a)) for a in args]
            factors, units = self.same_units(values)
            pick = min if name == "min" else max
            return self.zip(
                values,
                lambda *xs: pick(x * f for x, f in zip(xs, factors, strict=True)),
                **units,
            )
        value = self.number(self.eval(args[0]))
        if name == "abs":
            return self.map(value, abs)
        if name == "round":
            places = Decimal(1).scaleb(-(args[1].value if len(args) > 1 else 0))
            return self.map(value, lambda v: v.quantize(places))
        if value.scalar:
            raise _bad(f"{name}() применяется к ряду по периодам, а не к числу.")
        if name in ("prev", "lag"):
            return self.lag(value, args[1].value if len(args) > 1 else 1)
        if name == "at":
            return self.at(value, args[1].value)
        if name in ("year", "year_end"):
            return self.year(value, total=name == "year")
        if name in ("sum", "cum") and value.kind in ("rate", "ratio", "price"):
            raise _bad(f"Ставки, коэффициенты и цены не суммируют: {name}() не применим.")
        keys = self.select(value)
        if name == "cum":
            return self.cum(value, keys)
        return self.total(name, value, keys)

    def when(self, cond: _Value, yes: _Value, no: _Value) -> _Value:
        if not cond.boolean:
            raise _bad("Первый аргумент when - сравнение.")
        yes, no = self.number(yes), self.number(no)
        (a, b), units = self.same_units([yes, no])
        base, keys = self.align([cond, yes, no])
        data = {}
        spread = _spread([yes, no])
        for key in keys:
            (flag, src), y, n = (v.data[SCALAR if v.scalar else key] for v in (cond, yes, no))
            value, used = (y if flag else n) if flag is not None else (None, frozenset())
            factor = a if flag else b
            data[key] = (None if value is None else value * factor, src | used)
        return _Value(
            data, grain=base.grain, texts=base.texts,
            selected=cond.selected or yes.selected or no.selected, spread=spread, **units,
        )

    def as_series(self, value: _Value, keys: Sequence[str]) -> Series:
        points = tuple(
            Point(k, (value.texts or {}).get(k, k), value.data[k][0], "") for k in keys
        )
        grain = None if value.grain in ("dates", "index", "model") else value.grain
        return Series(
            "", "", "", (), grain, value.kind, value.currency, value.scale, value.unit_per, points
        )

    def select(self, value: _Value) -> list[str]:
        """Периоды итога: общие для всех итогов этой шкалы и заданные моделью."""
        keys = list(value.data)
        if self.domain is None:
            self.seen.setdefault(value.grain, []).append(set(keys))
            return keys
        shared = self.domain.get(value.grain)
        common = [k for k in keys if shared is None or k in shared]
        if len(common) < len(keys):
            self.note(
                f"итоги взяты по общим периодам рядов: {common[0]} - {common[-1]}"
            )
        self.seen_totals = True
        selection = resolve(
            self.period, self.as_series(value, common), self.today, self.anchor
        )
        for text in selection.notes:
            self.note(text)
        picked = list(selection.keys)
        all_keys = list(value.data)
        self.picked.append((selection.read, shown(all_keys, [all_keys.index(k) for k in picked])))
        return picked

    def total(self, name: str, value: _Value, keys: list[str]) -> _Value:
        if name in ("sum", "avg"):
            self.per_period(value, len(keys))
        cells = [value.data[k] for k in keys]
        sources = frozenset().union(*(src for _, src in cells))
        filled = [v for v, _ in cells if v is not None]
        out = None
        if filled:
            out = {
                "sum": lambda: sum(filled, Decimal(0)),
                "avg": lambda: sum(filled, Decimal(0)) / len(filled),
                "first": lambda: filled[0],
                "last": lambda: filled[-1],
                "min": lambda: min(filled),
                "max": lambda: max(filled),
            }[name]()
        if name == "sum":
            self.note(_ADDITIVE_NOTE)
        return _Value(
            {SCALAR: (out, sources)}, kind=value.kind, currency=value.currency,
            scale=value.scale, unit_per=value.unit_per,
        )

    def cum(self, value: _Value, keys: list[str]) -> _Value:
        self.per_period(value, len(keys))
        self.note(_ADDITIVE_NOTE)
        running, seen, data = Decimal(0), frozenset(), {}
        for key in keys:
            current, src = value.data[key]
            seen |= src
            if current is None:
                data[key] = (None, seen)
                self.note("в накопленном итоге есть пустые периоды, они не прибавлены")
                continue
            running += current
            data[key] = (running, seen)
        return replace(value, data=data, selected=True, literal=False)

    def lag(self, value: _Value, n: int) -> _Value:
        keys = list(value.data)
        cal = calendar(self.as_series(value, keys))
        months = [lo for lo, _ in cal.spans]
        step = cal.step
        if len(set(months)) < len(months):  # две точки в одном месяце: шагаем по точкам
            logger.info("analyst calc lag by position points=%d", len(keys))
            months, step = list(range(len(keys))), 1
        at = dict(zip(months, keys, strict=True))
        data = {}
        for month, key in zip(months, keys, strict=True):
            source = at.get(month - n * step)
            data[key] = value.data[source] if source is not None else (None, frozenset())
        return replace(value, data=data, literal=False)

    def at(self, value: _Value, key: str) -> _Value:
        if key not in value.data:
            keys = list(value.data)
            raise ToolError(
                "unknown_period",
                f"Периода {key[:40]!r} в ряду нет: {keys[0]} - {keys[-1]}. "
                "Для года на квартальном или месячном ряде возьмите at(year(x), ...).",
            )
        self.picked.append((key, key))
        return _Value(
            {SCALAR: value.data[key]}, kind=value.kind, currency=value.currency,
            scale=value.scale, unit_per=value.unit_per,
        )

    def year(self, value: _Value, total: bool) -> _Value:
        if value.grain == "year":
            return value
        keys = list(value.data)
        cal = calendar(self.as_series(value, keys))
        if cal.kind not in ("calendar", "dates"):
            raise ToolError("no_calendar", "У ряда нет календарных лет, year() не применим.")
        if total:
            if value.kind in ("rate", "ratio", "price"):
                raise _bad("Ставки, коэффициенты и цены по году не суммируют: берите year_end(x).")
            self.note(_ADDITIVE_NOTE)
        groups: dict[int, list[int]] = {}
        for i, (lo, _) in enumerate(cal.spans):
            groups.setdefault(lo // 12, []).append(i)
        data, partial = {}, []
        if total:  # кварталы складываются: число вошло бы в год несколько раз
            self.per_period(value, max(map(len, groups.values()), default=0))
        for year, found in groups.items():
            label = str(year)
            sources = frozenset().union(*(value.data[keys[i]][1] for i in found))
            if total:
                if len(found) < 12 // cal.step:
                    partial.append(label)
                    continue
                numbers = [value.data[keys[i]][0] for i in found]
                if any(v is None for v in numbers):
                    self.note(f"{label}: внутри года есть пустые периоды, сумма не посчитана")
                    data[label] = (None, sources)
                else:
                    data[label] = (sum(numbers, Decimal(0)), sources)
            else:
                last = found[-1]
                if cal.spans[last][1] % 12 != 11:
                    self.note(f"{label} неполный: значение на {keys[last]}, это не конец года")
                data[label] = value.data[keys[last]]
        if partial:
            logger.info("analyst calc partial years skipped count=%d", len(partial))
            self.note(f"неполные годы не посчитаны: {', '.join(partial)}")
        if not data:
            raise ToolError(
                "empty_period", f"В ряду нет ни одного полного года: {keys[0]} - {keys[-1]}."
            )
        return replace(value, data=data, grain="year", texts={k: k for k in data}, literal=False)


_DIV_ZERO = object()
# r40@2027 - то же, что at(r40, "2027").
_AT = re.compile(r"\b([A-Za-z_]\w*(?:\.\w+)*)@(\d{4}(?:-?Q[1-4]|-\d\d(?:-\d\d)?)?)")


def _typed(value: _Value) -> bool:
    """Ненулевое число из самого выражения: за ним нет ни одной ячейки и нет ``each``."""
    if not value.scalar or value.each or value.boolean:
        return False
    number, sources = value.data[SCALAR]
    return not sources and bool(number)


def _spread(values: list[_Value]) -> Decimal | None:
    return next((v.spread for v in values if v.spread is not None), None)


def calculate(
    expression: str,
    series_by_name: dict[str, Series],
    period: Any = None,
    *,
    today: date,
    anchor: str | Sequence[str] | None = None,
) -> CalcResult:
    """Посчитать выражение по рядам. period отбирает периоды результата и итогов."""
    try:
        return _calculate(expression, series_by_name, period, today, anchor)
    except ToolError as error:
        logger.info("analyst calc refused code=%s", error.code)
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as error:
        logger.warning("analyst calc failed reason=%s", type(error).__name__)
        raise ToolError(
            "overflow", "Числа вышли за пределы точности. Упростите выражение."
        ) from error


def _calculate(expression, series_by_name, period, today, anchor) -> CalcResult:
    if not isinstance(expression, str) or not 0 < len(expression.strip()) <= MAX_LENGTH:
        raise _bad(f"Выражение - строка от 1 до {MAX_LENGTH} символов.")
    # Кавычки с обратной чертой - след двойного экранирования в аргументах.
    expression = expression.replace('\\"', '"').replace("\\'", "'")
    expression = _AT.sub(r'at(\1, "\2")', expression)
    if ";" in re.sub(r"\"[^\"]*\"|'[^']*'", "", expression):
        raise _bad("Одно выражение на вызов: уберите «;» и вызовите calc несколько раз.")
    try:
        # Степень в Excel пишут «^»: то же, что «**» (иначе это был бы другой приоритет).
        tree = ast.parse(expression.strip().replace("^", "**"), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise _bad("Выражение не разбирается.") from error
    names: set[str] = set()
    _check(tree, names, sorted(series_by_name))
    if not names:
        raise _bad("В выражении нет ни одного ряда.")
    for name in names:
        if not series_by_name[name].points:
            raise ToolError("empty_period", f"В ряду {name} нет периодов.")

    stats_keys, partial = None, any(series_by_name[n].partial for n in names)
    with localcontext(Context(
        prec=34, Emax=999, Emin=-999, traps=[Overflow, InvalidOperation, DivisionByZero]
    )):
        first = _Evaluator(series_by_name, None, None, today, anchor)
        first.eval(tree)
        domain: dict[str, set[str]] = {}
        for grain, sets in first.seen.items():
            common = set.intersection(*sets)
            if not common:
                raise ToolError(
                    "no_common_periods",
                    "У рядов в итогах нет общих периодов: "
                    + "; ".join(f"{min(s)} - {max(s)}" for s in sets) + ".",
                )
            domain[grain] = common
        engine = _Evaluator(series_by_name, domain, period, today, anchor)
        value = engine.eval(tree)
        keys = list(value.data)
        every = list(keys)
        if value.scalar:
            ranges = list(dict.fromkeys(text for _, text in engine.picked))
            text = f"итог за {'; '.join(ranges)}" if ranges else "итог"
            read = "; ".join(dict.fromkeys(read for read, _ in engine.picked)) or text
            points = (Point(SCALAR, text, value.data[SCALAR][0], ""),)
            if period is not None and not engine.seen_totals:
                engine.note("период не применён: в выражении нет ни итогов, ни ряда по периодам")
        else:
            if value.selected:
                read = "; ".join(dict.fromkeys(read for read, _ in engine.picked))
            else:
                selection = resolve(period, engine.as_series(value, keys), today, anchor)
                keys, read = list(selection.keys), selection.read
                for text in selection.notes:
                    engine.note(text)
            engine.per_period(value, len(keys))
            points = engine.as_series(value, keys).points
            # Выбор с дырами: выводы о соседях считаются по всему результату, а сам ряд
            # помечается неполным для следующих расчётов.
            at = sorted(every.index(k) for k in keys)
            if at and at != list(range(at[0], at[-1] + 1)):
                partial, stats_keys = True, keys
        points = tuple(
            replace(p, value=None if p.value is None else tidy(p.value)) for p in points
        )

    used = frozenset().union(
        *(value.data[SCALAR if value.scalar else k][1] for k in keys)
    )
    inputs = {}
    for name in sorted(names):
        source = series_by_name[name]
        mine = [p for p in source.points if (name, p.key) in used]
        inputs[name] = {"ref": source.ref, "cells": [p.cell for p in mine if p.cell]}
        if blank := [p.key for p in mine if p.value is None]:
            engine.note(f"пусто в ряду {name}: {', '.join(blank[:12])}")
    zero = sorted({key for name, key in used if not name})
    if zero:
        engine.note(f"деление на ноль, значения нет: {', '.join(zero[:12])}")

    sheets = {series_by_name[name].sheet for name in names}
    result = Series(
        "", expression.strip(), sheets.pop() if len(sheets) == 1 else "", (),
        engine.as_series(value, keys if not value.scalar else []).grain,
        value.kind, value.currency, value.scale, value.unit_per, points, partial,
    )
    if stats_keys is None:
        stats = describe(result)
    else:
        every_points = tuple(
            replace(p, value=None if p.value is None else tidy(p.value))
            for p in engine.as_series(value, every).points
        )
        inherited = any(series_by_name[n].partial for n in names)
        stats = describe(replace(result, points=every_points, partial=inherited), stats_keys)
    return CalcResult(result, stats, inputs, tuple(engine.notes), read)
