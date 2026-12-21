"""Кандидаты коэффициента: имя строки или её подтверждающий раздел."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any

from finance_context_agent.citations import formula_body, formula_text_of
from finance_context_agent.row_windows import _a1, _reference
from finance_context_agent.select import _value_row
from finance_context_agent.text_numbers import fold_decimal

_WORD = re.compile(r"[^\W\d_]+")
_LATIN = re.compile(r"[A-Z]{3,8}")
_TRANSLITERATE = str.maketrans("абвгдезиклмнопрстуфх", "abvgdeziklmnoprstufh")
_REF = r"(?:R(?:\[-?\d+\]|\d+)?C(?:\[-?\d+\]|\d+)?|\$?[A-Z]{1,3}\$?[1-9]\d{0,6})"
_RATIO = rf"(?P<n>{_REF})/(?P<minus>-?)\((?P<a>{_REF})\+(?P<b>{_REF})\)"
_PLAIN = _RATIO.replace("?P<", "?P<plain_")
_FORMULA = re.compile(rf'(?:IFERROR\({_RATIO}[,;]"[^"]{{0,24}}"\)|{_PLAIN})', re.I)
MAX_VARIANTS = 16
MAX_YEARS = 32


@dataclass(frozen=True)
class Variant:
    row: dict[str, Any]
    section: str
    named: bool

    @property
    def title(self) -> str:
        fields = (self.section, str(self.row["label"]), str(self.row["sheet"]))
        return " | ".join(x for x in fields if x)


def _fold_code(word: str) -> str:
    return word.casefold().translate(_TRANSLITERATE).replace("c", "k")


def signed_conditions(text: str) -> set[tuple[str, Decimal]]:
    # Значение и знак — формальное ограничение. К какому входу оно
    # относится, решает меню, а не порядковый номер числа в строке.
    return {
        ("-" if sign == "−" else sign, Decimal(value.replace(",", ".")))
        for sign, value in re.findall(
            r"(?<!\d)([+−-])\s*(\d{1,15}(?:[.,]\d{1,10})?)\s*%", text
        )
    }


def request_tokens(text: str) -> set[str]:
    return {_fold_code(match[0]) for match in _WORD.finditer(text)}


def _family(label: str) -> str:
    first = _WORD.match(label)
    return first[0].casefold() if first and _LATIN.fullmatch(first[0]) else ""


def dimensional_row(row: dict[str, Any]) -> bool:
    """Деньги и количества из каталога FCB не являются коэффициентами."""
    hints = row.get("hints")
    return isinstance(hints, dict) and (
        bool(hints.get("currency")) or hints.get("unit") in ("money", "count")
    )


def families(rows: list[dict[str, Any]], tokens: set[str]) -> dict[str, list[Variant]]:
    """Отбираем формально по имени и полному пути в каталоге, не по похожим процентам."""
    result: dict[str, list[Variant]] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key, sheet, label = (str(row.get(k) or "") for k in ("row_key", "sheet", "label"))
        if not (
            key and sheet and label and row.get("axis_ids")
            and row.get("hidden") is not True and _value_row(row)
            and not dimensional_row(row)
        ):
            continue
        path = [str(x) for x in row.get("label_path") or () if x and str(x) != label]
        name = _family(label)
        linked = [x for x in path if _fold_code(_family(x)) in tokens]
        family = name if _fold_code(name) in tokens else _family(linked[-1]) if linked else ""
        if family and (family, key) not in seen:
            seen.add((family, key))
            result.setdefault(family, []).append(
                Variant(row, " / ".join(path), family == name)
            )
    # Строка с этим именем измерена в деньгах или штуках: показатель - не коэффициент, даже если
    # у других строк того же имени единица не указана.
    measured = {
        _fold_code(" ".join(str(row.get("label") or "").split()))
        for row in rows if _value_row(row) and dimensional_row(row)
    }
    # Один акроним сам по себе не доказывает наличие семейства вариантов.
    return {
        family: members for family, members in result.items()
        if _fold_code(family) not in measured
        and (sum(item.named for item in members) > 1 or any(not item.named for item in members))
    }


def annual_keys(spans: list[str], minimum: bool) -> list[str]:
    if len(spans) != 1:
        return []
    token = spans[0]
    if re.fullmatch(r"(?:19|20)\d{2}", token) and not minimum:
        return [token]
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", token)
    if not minimum or len(years) != 2:
        return []
    low, high = map(int, years)
    return [str(year) for year in range(low, high + 1)] if 0 < high - low < MAX_YEARS else []


def row_value(item: dict[str, Any]) -> Decimal | None:
    raw = fold_decimal(item.get("value"))
    if item.get("value_status") not in {"cached", "zero_explicit"} or raw is None:
        return None
    if not re.fullmatch(r"-?\d{1,32}(?:\.\d{1,32})?", raw):
        return None
    return Decimal(raw)


def checked_series(
    variant: Variant, keys: list[str], observations: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Координата, период, ось и единица относятся к одной выбранной строке."""
    points: dict[str, dict[str, Any]] = {}
    for item in observations:
        source = item.get("source") or {}
        period = str(item.get("period_id") or "")
        axis = (item.get("timeline") or {}).get("axis_id")
        unit = item.get("unit") or {}
        if (
            period not in keys or period in points or item.get("row_key") != variant.row["row_key"]
            or source.get("sheet") != variant.row["sheet"]
            or not _a1(str(source.get("cell") or ""))
            or axis not in (variant.row.get("axis_ids") or ())
            or row_value(item) is None or unit.get("currency")
            or unit.get("kind") not in (None, "ratio", "rate", "percent")
            or item.get("scale_factor") not in (None, 1)
        ):
            return {}
        points[period] = item
    if set(points) != set(keys) or len({p["timeline"]["axis_id"] for p in points.values()}) != 1:
        return {}
    return points


def has_alias_collision(families_by_code: dict[str, list[Variant]]) -> bool:
    return len(families_by_code) > 1 and len({_fold_code(k) for k in families_by_code}) == 1


def literal_codes(text: str) -> set[str]:
    return {
        word.casefold() for word in _WORD.findall(text)
        if _LATIN.fullmatch(word.upper())
        and (word.isupper() or not set(word.casefold()) & set("aeiouy"))
    }


def stored_kinds(points: dict[str, dict[str, Any]]) -> set[str]:
    kinds = {str((point.get("unit") or {}).get("kind") or "unknown") for point in points.values()}
    if any(str(point.get("value") or "").rstrip().endswith("%") for point in points.values()):
        kinds.add("percent")
    return kinds


def ratio_refs(item: dict[str, Any]) -> tuple[bool, tuple[tuple[int, int], ...]] | None:
    """Узкая грамматика формулы книги: не исполняет произвольный Excel."""
    formula = formula_body(formula_text_of(item))
    origin = _a1(str((item.get("source") or {}).get("cell") or ""))
    if origin is None or len(formula) > 256:
        return None
    match = _FORMULA.fullmatch(re.sub(r"\s+", "", formula))
    if not match:
        return None
    groups = match.groupdict()
    prefix = "" if groups["n"] else "plain_"
    coords = [_reference(groups[prefix + field], origin) for field in ("n", "a", "b")]
    if any(c is None for c in coords) or origin in coords or len(set(coords)) != 3:
        return None
    return bool(groups[prefix + "minus"]), tuple(c for c in coords if c is not None)


def prove_ratio(
    output: dict[str, Any], inputs: list[dict[str, Any]], invert: bool,
) -> str:
    """Числитель и выплаты из ссылок формулы, без abs() и смены знака по значению."""
    units = {(p.get("unit") or {}).get("currency") for p in inputs}
    if len(inputs) != 3 or len(units) != 1 or not next(iter(units), None):
        return "input"
    if any((p.get("unit") or {}).get("kind") != "money" for p in inputs):
        return "input"
    scales = [p.get("scale_factor") for p in inputs]
    values = [row_value(p) for p in inputs]
    if any(v is None for v in values) or any(
        type(s) is not int or not 1 <= s <= 10**12 for s in scales
    ):
        return "input"
    with localcontext() as ctx:
        ctx.prec = 100
        num, a, b = [v * s for v, s in zip(values, scales, strict=True) if v is not None]
        if invert:
            a, b = -a, -b
        den = a + b
        if den == 0:
            return "zero"
        if min(a, b) < 0:
            return "sign"
        known = row_value(output)
        if known is None or abs(num / den - known) > max(abs(known), Decimal(1)) * Decimal("1e-12"):
            return "mismatch"
    return "proved"

def cell_coordinates(text: str) -> tuple[int, int] | None:
    return _a1(text)


def maybe_acronym(text: str, *, translated_only: bool = False) -> bool:
    # Не запрашиваем каталог на каждом вопросе: только компактный код
    # (прописные латинские буквы либо запись без гласных).
    for match in _WORD.finditer(text):
        word = match[0]
        if not translated_only and _LATIN.fullmatch(word):
            return True
        if translated_only and word.isascii():
            continue
        token = _fold_code(word)
        if re.fullmatch(r"[a-z]{3,8}", token) and not set(token) & set("aeiouy"):
            return True
    return False


CLARIFY_VARIANTS = 4
PreparedInputs = tuple[dict[str, dict[str, Any]], str, list[dict[str, Any]]]


def label_codes(text: str) -> set[str]:
    """Распознаём компактное латинское обозначение в любом месте подписи."""
    return {_fold_code(word) for word in _WORD.findall(text) if _LATIN.fullmatch(word)}


def input_description(items: list[dict[str, Any]]) -> str:
    """Роли приходят из проверенных ссылок: сначала числитель, потом входы знаменателя."""
    roles = list(dict.fromkeys(
        tuple(str(item.get("label") or "")[:120] for item in items[i:i+3])
        for i in range(0, len(items), 3)
    ))
    return "; ".join(
        f"числитель: {top}; знаменатель: {left} и {right}"
        for top, left, right in roles if top and left and right
    )[:400]


PROVED_ROLES = ("числитель", "знаменатель")


@dataclass(frozen=True)
class RoleMenu:
    role: str
    labels: dict[str, str]
    rows: dict[str, set[str]]


def input_roles(
    variants: list[Variant], prepared: dict[str, PreparedInputs],
) -> dict[str, RoleMenu]:
    """Делит проверенные варианты только по входам, которые реально различаются."""
    groups: list[dict[tuple[str, ...], tuple[tuple[str, ...], set[str]]]] = [
        {} for _ in PROVED_ROLES
    ]
    for v in variants:
        key = str(v.row["row_key"])
        evidence = prepared.get(key)
        if evidence is None:
            return {}
        points, proof, items = evidence
        if proof != "proved" or not points or len(items) != len(points) * 3:
            return {}
        labels = [" ".join(str(item.get("label") or "").split()) for item in items]
        if not all(labels):
            return {}
        # Сумма в знаменателе коммутативна; порядок ссылок не различает варианты.
        denoms = {
            " + ".join(sorted(labels[i+1:i+3], key=str.casefold)) for i in range(0, len(labels), 3)
        }
        for groups_by_role, titles in zip(groups, (set(labels[::3]), denoms), strict=True):
            signature = tuple(sorted({title.casefold() for title in titles}))
            display = tuple(sorted(titles))
            groups_by_role.setdefault(signature, (display, set()))[1].add(key)
    menus = {}
    for i, choices in enumerate(groups):
        if len(choices) < 2:
            continue
        options = {f"input_{n}": choices[labels] for n, labels in enumerate(sorted(choices))}
        shown = {k: "; ".join(labels)[:400] for k, (labels, _) in options.items()}
        if len({v.casefold() for v in shown.values()}) != len(shown):
            continue
        menus[f"series_role_{i}"] = RoleMenu(
            PROVED_ROLES[i], shown, {k: rows for k, (_, rows) in options.items()},
        )
    return menus


def variant_caption(variant: Variant, descriptions: dict[str, str]) -> str:
    label = str(variant.row["label"])
    proof = descriptions.get(str(variant.row["row_key"]))
    return f"{label} ({proof})" if proof else variant.title
