"""Decimal fold and the published scale abbreviation."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?%?(?!\w)")
SCALE_WORDS = {
    "k": ("k", "тыс", "thousand"),
    "m": ("m", "млн", "million"),
    "bn": ("bn", "млрд", "billion"),
}


def scale_display(scale: str) -> str:
    words = SCALE_WORDS.get(str(scale or "").casefold())
    if not words or len(words) < 2 or not words[1]:
        return ""
    return f"{words[1]}."


def observation_unit_text(item: dict[str, Any], *, require_currency: bool = False) -> str:
    """Название шкалы и валюты из наблюдения; не угадываем валюту по подписи."""
    unit = item.get("unit")
    if not isinstance(unit, dict):
        return ""
    currency = str(unit.get("currency") or "").strip()
    if require_currency and not currency:
        return ""
    money = "руб." if currency.casefold() in {"rub", "rur"} else currency.upper()
    return f"{scale_display(str(unit.get('scale') or ''))} {money}".strip()


_SCALE_DIVISOR = {"тыс": 1_000, "млн": 1_000_000, "млрд": 1_000_000_000}


def scale_divisor(unit: str) -> int:
    """Во сколько раз нормализованное значение крупнее значения в ячейке: по подписи единицы
    («тыс.», «млн. руб.»); подписи нет или она незнакома — 1."""
    first = (unit.split() or [""])[0].casefold().rstrip(".")
    return _SCALE_DIVISOR.get(first, 1)


def display_cached(value: Any, *, percent: bool) -> str | None:
    """Glyphs for a stored cache string. Book overview only; row answers stay raw."""
    folded = fold_decimal(value)
    if folded is None:
        return None
    raw = Decimal(folded)
    if abs(raw) < Decimal("1e-6"):
        raw = Decimal(0)
    suffix = ""
    if percent and abs(raw) <= 1:
        raw *= 100
        suffix = "%"
    quant = raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    text = format(quant, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    sign = ""
    if text.startswith("-"):
        sign = "-"
        text = text[1:]
    whole, dot, frac = text.partition(".")
    grouped = _thousands(whole)
    body = sign + grouped + (dot + frac if frac else "")
    return body + suffix


def _thousands(whole: str) -> str:
    chunks: list[str] = []
    rest = whole
    while rest:
        chunks.append(rest[-3:])
        rest = rest[:-3]
    return " ".join(reversed(chunks))


def scale_factor_is_unit(factor: Any) -> bool:
    return factor in (None, 1) or fold_decimal(factor) == "1"


def without_binary_tail(value: Any) -> Any:
    """Excel хранит и показывает 15 значащих цифр: 0.19500000000000001 в файле - это 0.195."""
    text = str(value).strip()
    if not re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", text):
        return value
    number = Decimal(text)
    if len(number.as_tuple().digits) <= 15:
        return value
    short = f"{number:.15g}"
    return value if "e" in short else short.rstrip("0").rstrip(".") if "." in short else short


def fold_decimal(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if text.endswith("%"):
        text = text[:-1]
    if not text:
        return None
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        decimal = Decimal(text)
    except InvalidOperation:
        return None
    return format(decimal.normalize(), "f")
