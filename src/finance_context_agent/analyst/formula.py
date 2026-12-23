"""Разбор формулы Excel на слагаемые: ссылка, знак, роль, функция. И форма формулы.

Формулы не вычисляем: знак и роль нужны, чтобы сказать словами, из чего считается строка.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finance_context_agent.analyst.book import col_number

_SHEET = r"(?:(?:'(?:[^']|'')+'|[^\s'!\"+\-*/^&=<>(),;:{}%\[\]]+)!)?"
_TOKEN = re.compile(
    r"(?P<text>\"(?:[^\"]|\"\")*\")"
    # Ссылка в другую книгу и значение ошибки - операнды, но не слагаемые этой книги.
    r"|(?P<external>(?:'(?:[^']|'')*\[(?:[^']|'')*'|\[[^\]]*\][^\s!'+\-*/(),]*)!\$?[A-Z]+\$?\d*"
    r"(?::\$?[A-Z]+\$?\d*)?)"
    r"|(?P<error>#(?:REF!|DIV/0!|N/A|NAME\?|VALUE!|NUM!|NULL!))"
    rf"|(?P<ref>{_SHEET}(?:\$?[A-Z]{{1,3}}\$?\d+(?::\$?[A-Z]{{1,3}}\$?\d+)?"
    r"|\$?[A-Z]{1,3}:\$?[A-Z]{1,3})(?![\w(!]))"
    r"|(?P<func>[^\W\d][\w.]*)\("
    r"|(?P<name>[^\W\d][\w.]*)"
    r"|(?P<num>\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)"
    r"|(?P<op><>|<=|>=|[-+*/^&=<>(),;%])"
)
_CELL = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")
# Функции, внутри которых знак слагаемого сохраняется.
_TRANSPARENT = frozenset({"SUM", "SUBTOTAL"})


@dataclass(frozen=True)
class Term:
    ref: str  # ссылка как в формуле, с листом, если он назван
    sign: str  # "+" | "-"
    role: str  # "" слагаемое | "×" множитель | "÷" делитель
    func: str  # ближайшая функция, кроме суммирующих: IF, MIN, ...


def parse(formula: str) -> tuple[list[Term], list[str]]:
    """Ссылки формулы со знаками и числа-константы."""
    terms: list[Term] = []
    constants: list[str] = []
    # Кадр скобки: знак снаружи, роль, функция, знак и роль текущего слагаемого.
    stack = [[1, "", "", 1, ""]]
    operand_before = False
    for match in _TOKEN.finditer(formula.lstrip("=")):
        kind = match.lastgroup
        value = match[kind]
        outer, outer_role, func, sign, role = stack[-1]
        if kind == "ref":
            terms.append(
                Term(value, "+" if outer * sign > 0 else "-", role or outer_role, func)
            )
        elif kind == "num":
            constants.append(value)
        elif kind == "func" or value == "(":
            name = value.upper() if kind == "func" else ""
            inner = func if not name or name in _TRANSPARENT else name
            stack.append([outer * sign, role or outer_role, inner, 1, ""])
            operand_before = False
            continue
        elif value == ")":
            if len(stack) > 1:
                stack.pop()
        elif value in "+-":
            if operand_before:
                stack[-1][3:] = [-1 if value == "-" else 1, ""]
            elif value == "-":
                stack[-1][3] = -sign
        elif value == "*":
            stack[-1][4] = "×"
        elif value == "/":
            stack[-1][4] = "÷"
        elif value in {",", ";", "=", "<>", "<", ">", "<=", ">=", "&"}:
            stack[-1][3:] = [1, ""]
        operands = {"ref", "num", "name", "text", "external", "error"}
        operand_before = kind in operands or value in {")", "%"}
    return terms, constants


def shape(formula: str, cell: str) -> str:
    """Формула в относительных ссылках: одинаковая у протянутой по периодам."""
    home = _CELL.fullmatch(cell.rpartition("!")[2])
    if not home:
        return formula
    col, row = col_number(home[2]), int(home[4])

    def relative(found: re.Match[str]) -> str:
        c = found[2] if found[1] else f"[{col_number(found[2]) - col}]"
        r = found[4] if found[3] else f"[{int(found[4]) - row}]"
        return f"R{r}C{c}"

    parts = []
    for match in _TOKEN.finditer(formula.lstrip("=")):
        kind = match.lastgroup
        value = match[kind]
        if kind == "ref":
            head, mark, tail = value.rpartition("!")
            value = head + mark + _CELL.sub(relative, tail)
        elif kind == "func":
            value += "("
        parts.append(value)
    return "".join(parts)


