"""Сбор видов gap из ``src``: литералы в строках и f-строках до «:» (для теста реестра).

Берутся литералы вида ``kind`` и ``kind:...`` там, где код кладёт причину: аргумент ``gaps=``,
присваивание и ``append`` в переменную с «gap» в имени, а также любая строка с «_» или «:»
в функции, которая вообще работает с gap. Ключи словарей, ``.get("x")`` и имена аргументов
в расчёт не входят: это поля состояния, а не причины.
"""

from __future__ import annotations

import ast
import pathlib
import re

KIND = re.compile(r"^[a-z][a-z0-9_]*[a-z0-9]$")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _strings(node: ast.AST):
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            yield sub.value
        elif (
            isinstance(sub, ast.JoinedStr)
            and sub.values
            and isinstance(sub.values[0], ast.Constant)
        ):
            yield sub.values[0].value


def _noise(trees: list[ast.AST]) -> set[str]:
    noise: set[str] = set()
    for tree in trees:
        for n in ast.walk(tree):
            if isinstance(n, ast.Dict):
                keys = [k for k in n.keys if isinstance(k, ast.Constant)]
                noise.update(k.value for k in keys if isinstance(k.value, str))
            elif isinstance(n, ast.Call):
                getter = isinstance(n.func, ast.Attribute) and n.func.attr in (
                    "get", "pop", "setdefault"
                )
                if getter and n.args and isinstance(n.args[0], ast.Constant):
                    noise.add(n.args[0].value)
                noise.update(kw.arg for kw in n.keywords if kw.arg)
            elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
                noise.add(n.slice.value)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                noise.add(n.target.id)
    return noise


def _gap_roots(tree: ast.AST) -> list[ast.AST]:
    def seg(n: ast.AST) -> str:
        return ast.unparse(n).lower()

    roots: list[ast.AST] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.keyword) and n.arg and "gap" in n.arg.lower():
            roots.append(n.value)
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("append", "extend", "add", "insert")
            and "gap" in seg(n.func.value)
        ):
            roots.extend(n.args)
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any("gap" in seg(t) for t in targets):
                roots.append(n.value)
        elif isinstance(n, ast.Call):
            name = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
            if name in ("_fail", "first_with_note", "_then_note"):
                roots.extend(n.args)
    return roots


def _lines(lines: list[str], fn: ast.AST) -> str:
    return " ".join(lines[fn.lineno - 1 : fn.end_lineno]).lower()


def gaps_of(root: str) -> dict[str, set[str]]:
    """Вид gap -> файлы, где он встретился."""
    paths = sorted(pathlib.Path(root).glob("*.py"))
    sources = {p.name: p.read_text(encoding="utf-8") for p in paths}
    trees = {name: ast.parse(text) for name, text in sources.items()}
    noise = _noise(list(trees.values()))
    found: dict[str, set[str]] = {}

    def keep(text: str, name: str, loose: bool) -> None:
        head = text.split(":", 1)[0]
        if not KIND.match(head):
            return
        if loose and not (("_" in head or ":" in text) and head not in noise):
            return
        found.setdefault(head, set()).add(name)

    for name, tree in trees.items():
        rows = sources[name].splitlines()
        for node in _gap_roots(tree):
            for text in _strings(node):
                keep(text, name, loose=False)
        for fn in ast.walk(tree):
            if isinstance(fn, _FUNCTIONS) and "gap" in _lines(rows, fn):
                for text in _strings(fn):
                    keep(text, name, loose=True)
    return found
