"""Шкала и размерность наблюдений до расчёта или сравнения с порогом."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any

from finance_context_agent.aggregates import detect_conditions
from finance_context_agent.periods import period_spans
from finance_context_agent.sheets import named_sheet_spans
from finance_context_agent.text_numbers import SCALE_WORDS, fold_decimal, observation_unit_text

logger = logging.getLogger(__name__)

# Коды шкал из наблюдений парсера. Пересчёт на степень десяти не округляет исходную ячейку.
_POWERS = {"unit": 0, "k": 3, "m": 6, "bn": 9}
_SCALES = {
    alias: code for code, aliases in SCALE_WORDS.items() for alias in aliases
} | {
    "тысяч": "k", "тысячах": "k", "тысячи": "k",
    "миллион": "m", "миллиона": "m", "миллионов": "m", "миллионах": "m",
    "миллиард": "bn", "миллиарда": "bn", "миллиардов": "bn", "миллиардах": "bn",
}
_SCALE = re.compile(r"(?:" + "|".join(sorted(_SCALES, key=len, reverse=True)) + r")(?!\w)\.?", re.I)
_MONEY = re.compile(
    r"(?:(?P<rub>₽|рубл(?:ь|я|ей|ях)|руб|RUR|RUB)|"
    r"(?P<usd>USD|\$|доллар(?:а|ов|ах)?)|(?P<eur>EUR|€|евро)|"
    r"(?P<gbp>GBP|£|фунт(?:а|ов|ах)?)|(?P<iso>[A-Z]{3}))(?!\w)\.?", re.I,
)
# Закрытый список распознаваемых кодов, включая рыночные обозначения CNH и BTC.
# Сам по себе верхний регистр не доказывает валюту (например, ICR).
_ISO = frozenset(
    "CHF JPY CNY CNH CAD AUD NZD SEK NOK DKK PLN CZK HUF RON BGN UAH KZT BYN AZN AMD "
    "INR IDR MYR THB VND PHP SGD HKD TWD KRW AED SAR QAR ILS EGP ZAR BRL MXN ARS CLP "
    "ISK RSD UZS XAU XAG BTC".split()
)
_RATE = re.compile(r"п\.\s*п\.?|%|[xх×](?!\w)|раз(?:а|ах|ов)?(?!\w)", re.I)
_UPPER_CODE = re.compile(r"(?<!\w)[A-Z]{3}(?!\w)")
_DISPLAY = re.compile(r"(?<!\w)(?:в|in)\s+(?=[^\d\s])", re.I)
# Следующий аргумент может начинаться с календарной даты, но не с произвольного
# существительного после предлога: «за 2024» и «за баррель» — разные конструкции.
_CALENDAR_ARGUMENT = re.compile(r"(?:(?:в|за|на|с|по|in|from|for)\s+)?", re.I)
_COORDINATE = re.compile(r"(?:и|или|а|но|and|or|but)\s+", re.I)
_MEASURE_LINK = re.compile(r"[/÷]|(?:per|за|на|for)(?!\w)", re.I)
_SOFT_SEPARATOR = re.compile(r"[,:—–]\s*")
_NUMBER = re.compile(r"[-+]?(?:[0-9., \u00a0\u202f]+)(?:e(?P<exp>[-+]?\d{1,3}))?%?", re.I)
_MISSING = {"empty", "not_applicable"}
_NUMERIC = {None, "", "cached", "zero_explicit"}


@dataclass(frozen=True)
class RowQuantities:
    series: list[tuple[str, str | None]]
    unit: str = ""
    threshold: str | None = None
    gap: str | None = None


@dataclass(frozen=True)
class _Caption:
    scale: str = ""
    currency: str = ""
    rate: str = ""
    invalid: bool = False


@dataclass(frozen=True)
class _Point:
    amount: Decimal
    scale: str
    scale_known: bool
    dimension: tuple[str, str]
    percent: bool
    source: tuple[str, ...]


def _money_code(text: str) -> str:
    code = text.strip().upper()
    return "RUB" if code == "RUR" else code


def _starts_other_argument(rest: str, sheets: frozenset[str]) -> bool:
    offset = _CALENDAR_ARGUMENT.match(rest).end()
    suffix = rest[offset:]
    return any(start == 0 for _, start, _ in period_spans(suffix)) or any(
        start == 0 and _closed_caption_tail(suffix[end:], frozenset())
        for start, end in named_sheet_spans(suffix, sheets)
    )


def _currency(match: re.Match[str]) -> str:
    if token := match.group("iso"):
        code = _money_code(token)
        if code not in _ISO:
            logger.debug("row currency skipped reason=unknown_code")
            return ""
        return code
    return (match.lastgroup or "").upper()


def _has_denominator(match: re.Match[str], sheets: frozenset[str]) -> bool:
    # У XYZ/кг есть знаменатель даже без известной валюты, а у «ICR за 2021» его нет.
    tail = match.string[match.end():].lstrip()
    if separator := _SOFT_SEPARATOR.match(tail):
        tail = tail[separator.end():]
    return bool(_MEASURE_LINK.match(tail) and not _starts_other_argument(tail, sheets))


def _starts_measure(rest: str, sheets: frozenset[str]) -> bool:
    match = _MONEY.match(rest)
    return bool(
        _SCALE.match(rest) or _RATE.match(rest)
        or (match and (_currency(match) or _has_denominator(match, sheets)))
    )


def _closed_caption_tail(text: str, sheets: frozenset[str]) -> bool:
    rest = text.lstrip()
    if not rest or rest[0] in ".;!?)]}»”":
        return True
    separator = _SOFT_SEPARATOR.match(rest)
    if separator:
        rest = rest[separator.end():]
    if not rest or _starts_other_argument(rest, sheets):
        return True
    # Союз разделяет части вопроса, но не два члена одной записи единицы.
    # Вторая явная метка с собственным предлогом попадёт в общий список ограничений вывода.
    if join := _COORDINATE.match(rest):
        following = rest[join.end():]
        if _starts_other_argument(following, sheets):
            return True
        if marker := _DISPLAY.match(following):
            return _starts_measure(following[marker.end():], sheets)
        return (
            len(following.split(maxsplit=1)) == 2
            and not _starts_measure(following, sheets)
            and not _MEASURE_LINK.match(following)
            and not _CALENDAR_ARGUMENT.match(following).end()
        )
    # Запятая/тире сами по себе не закрывают продолжение размерности или ещё одну единицу.
    return bool(separator and not (_MEASURE_LINK.match(rest) or _starts_measure(rest, sheets)))


def _caption(text: str, *, sheets: frozenset[str]) -> _Caption:
    """Читаем формальную метку в начале отрезка, не смысл указания единицы."""
    rest = text.lstrip()
    scale = ""
    if word := _SCALE.match(rest):
        scale = _SCALES[word.group().rstrip(".").casefold()]
        rest = rest[word.end():].lstrip()
    rate = ""
    currency = ""
    if match := _RATE.match(rest):
        token = match.group().casefold()
        rate = "percent" if token == "%" else "points" if token.startswith("п") else "multiple"
    elif match := _MONEY.match(rest):
        currency = _currency(match)
        if not currency:
            if _has_denominator(match, sheets):
                logger.info("row caption rejected reason=unknown_compound_unit")
                return _Caption(invalid=True)
            match = None
    # Валюта за физическую единицу и п.п. не сводятся к валюте и процентам.
    following = rest[match.end():] if match else rest
    invalid = (
        bool(scale or match) and not _closed_caption_tail(following, sheets)
    ) or bool(scale and rate) or rate == "points"
    return _Caption(scale, currency, rate, invalid)


def _decimal(value: Any) -> Decimal | None:
    raw = str(value).strip().replace("−", "-")
    if len(raw) > 160 or not (match := _NUMBER.fullmatch(raw)):
        return None
    if abs(int(match["exp"] or 0)) > 324:
        return None
    with localcontext() as ctx:
        # fold_decimal нормализует Decimal; умолчание в 28 цифр округлило бы до сравнения.
        ctx.prec = max(ctx.prec, len(raw))
        cleaned = fold_decimal(raw.replace("\u202f", ""))
    return None if cleaned is None else Decimal(cleaned)


def _shift(number: Decimal, power: int) -> Decimal:
    sign, digits, exponent = number.as_tuple()
    return Decimal((sign, digits, int(exponent) + power))


def _text(number: Decimal) -> str:
    if not number:
        return "0"
    whole, dot, decimals = format(number, "f").partition(".")
    decimals = decimals.rstrip("0")
    return whole + (dot + decimals if decimals else "")


def _point(item: dict[str, Any]) -> _Point | None:
    raw = str(item.get("value")).strip()
    value = _decimal(raw)
    status = item.get("value_status")
    if value is None or status not in _NUMERIC or (status == "zero_explicit" and value != 0):
        return None
    unit = item.get("unit") or {}
    if not isinstance(unit, dict):
        return None
    scale = str(unit.get("scale") or "").casefold()
    factor = item.get("scale_factor")
    scale_known = bool(scale) or factor is not None
    if not scale:
        scale = (
            "unit" if factor is None else
            next((code for code, power in _POWERS.items() if 10**power == factor), "")
        )
    if scale not in _POWERS or (factor is not None and factor != 10**_POWERS[scale]):
        return None
    kind = str(unit.get("kind") or "").casefold()
    currency = _money_code(str(unit.get("currency") or ""))
    percent = raw.endswith("%")
    if percent and (scale != "unit" or kind not in {"", "rate"}):
        return None
    # Валюта ставки может именовать договор, а валюта цены — только числитель.
    # Ни одна из них не превращает ставку или цену в денежную величину.
    kind = kind or ("rate" if percent else "money" if currency else "")
    if kind == "rate" and scale != "unit":
        return None
    dimension = kind, currency
    evidence = item.get("source") or {}
    timeline = item.get("timeline") or {}
    source = (
        str(item.get("row_key") or ""), str(evidence.get("sheet") or ""),
        str(evidence.get("cell") or ""), str(timeline.get("axis_id") or ""),
    )
    amount = _shift(value, -2 if percent else _POWERS[scale])
    scale_known = scale_known or kind in {"rate", "ratio"}
    return _Point(amount, scale, scale_known, dimension, percent, source)


def _reject(reason: str, *, condition: bool = False) -> RowQuantities:
    logger.warning("row quantities unconfirmed reason=%s", reason)
    gap = "condition_threshold_unit" if condition else "aggregate_not_computed:unit"
    return RowQuantities([], gap=gap)


def _threshold_caption(
    question: str, threshold: Decimal, sheets: frozenset[str],
) -> _Caption | None:
    captions = {
        _caption(question[cond.number_span[1]:], sheets=sheets)
        for cond in detect_conditions(question)
        if cond.number_span and _decimal(cond.threshold) == threshold
    }
    return next(iter(captions), _Caption()) if len(captions) <= 1 else None


def _satisfies(caption: _Caption, dimension: tuple[str, str]) -> bool:
    kind, currency = dimension
    if caption.invalid or (
        caption.currency and (kind != "money" or caption.currency != currency)
    ):
        return False
    if caption.rate == "percent":
        return kind == "rate"
    if caption.rate == "multiple":
        return kind == "ratio" and not currency
    return True


def _restore_code_case(operators: str, raw_question: str) -> str:
    """Регистр формальной метки без возвращения замаскированных подписей.

    operator_text строится по book_key и заменяет подписи пробелами без сдвига координат.
    Восстанавливаем только ASCII-коды на тех же видимых позициях.
    """
    raw = " ".join(raw_question.replace("_", " ").split())
    if len(raw.casefold()) != len(operators):
        return operators
    chars = list(operators)
    start, offset = 0, 0
    for hit in _UPPER_CODE.finditer(raw):
        offset += len(raw[start:hit.start()].casefold())
        code = hit.group()
        end = offset + len(code)
        if operators[offset:end].casefold() == code.casefold():
            chars[offset:end] = code
        start, offset = hit.end(), end
    return "".join(chars)


def prepare_row_quantities(
    items: list[dict[str, Any]], keys: list[str], question: str, *, threshold: str | None,
    raw_question: str | None = None,
) -> RowQuantities:
    """Один набор входов, одно сравнение и одна шкала результата.

    Cached value и scale_factor образуют исходное количество. normalized_value парсера может
    быть округлён или обнулён на малом остатке и не является числом в исходной шкале. Не
    используем его для сравнения и не подписываем запрошенную валюту без валюты источника.
    Пустой и отсутствующий период остаются пустыми; при конфликте входов нет расчёта.
    """
    if raw_question is not None:
        question = _restore_code_case(question, raw_question)
    want = set(keys)
    points: dict[str, _Point | None] = {}
    for item in items:
        period = str(item.get("period_id") or "")
        if not period or (want and period not in want):
            continue
        blank = item.get("value_status") in _MISSING or item.get("value") in (None, "")
        point = None if blank else _point(item)
        if not blank and point is None:
            return _reject("observation")
        if period in points and points[period] != point:
            return _reject("duplicate_period")
        points[period] = point

    ordered = list(dict.fromkeys(keys or points))
    present = [point for point in points.values() if point is not None]
    if not present:
        logger.info("row quantities ready periods=%d numeric=0", len(ordered))
        return RowQuantities([(key, None) for key in ordered], threshold=threshold)
    dimensions = {point.dimension for point in present}
    if len(dimensions) != 1:
        return _reject("mixed_dimension")
    if len({(p.source[0], p.source[1], p.source[3]) for p in present}) != 1:
        return _reject("mixed_source")
    coordinates = [point.source[2] for point in present if point.source[2]]
    if len(coordinates) != len(set(coordinates)):
        return _reject("reused_source_cell")
    dimension = present[0].dimension
    scales = {point.scale for point in present}
    known_scales = {point.scale_known for point in present}
    if len(known_scales) != 1:
        return _reject("scale_only_partly_known")
    scale_known = present[0].scale_known
    source_scale = present[0].scale if len(scales) == 1 else "unit"
    source_percent = all(p.percent for p in present)
    sheets = frozenset(point.source[1] for point in present if point.source[1])
    captions = {
        caption
        for match in _DISPLAY.finditer(question)
        if (caption := _caption(question[match.end():], sheets=sheets)) != _Caption()
    }
    if len(captions) > 1:
        return _reject("ambiguous_output_unit")
    output = next(iter(captions), _Caption())
    if not _satisfies(output, dimension) or (
        (output.scale or output.currency) and not scale_known
    ):
        return _reject("output_unit")
    if output.scale:
        out_scale = output.scale
    elif output.currency or output.rate:
        out_scale = "unit"
    else:
        out_scale = source_scale
    out_percent = output.rate == "percent" or (source_percent and not output.rate)
    shown_threshold = None
    if threshold is not None:
        limit = _decimal(threshold)
        if limit is None:
            return _reject("invalid_threshold", condition=True)
        caption = _threshold_caption(question, limit, sheets)
        if caption is None or not _satisfies(caption, dimension):
            return _reject("threshold_unit", condition=True)
        if (caption.scale or caption.currency) and not scale_known:
            return _reject("threshold_scale", condition=True)
        if caption.rate:
            power = -2 if caption.rate == "percent" else 0
        elif caption.currency and not caption.scale:
            power = 0
        elif not caption.scale and len(scales) > 1:
            return _reject("threshold_scale", condition=True)
        else:
            power = _POWERS[caption.scale or source_scale]
            rate_notation = {p.percent for p in present}
            if not caption.scale and len(rate_notation) > 1:
                return _reject("threshold_rate_scale", condition=True)
            if source_percent and not caption.scale:
                power = -2
        out_percent = out_percent or (caption.rate == "percent" and output == _Caption())
        out_power = 2 if out_percent else -_POWERS[out_scale]
        shown_threshold = _text(_shift(limit, power + out_power))
    out_power = 2 if out_percent else -_POWERS[out_scale]
    if out_percent:
        unit = "%"
    elif output.rate == "multiple":
        unit = "раз"
    else:
        currency = dimension[1] if dimension[0] == "money" and scale_known else ""
        unit = observation_unit_text({"unit": {"scale": out_scale, "currency": currency}})
    scaled = {key: _shift(p.amount, out_power) for key, p in points.items() if p is not None}
    # Предел старого форматтера: до 28 знаков включая два дробных и разряд суммы до 200 входов.
    if any(number.adjusted() > 22 for number in scaled.values()):
        return _reject("presentation_limit")
    series = [(key, _text(scaled[key]) if key in scaled else None) for key in ordered]
    logger.info("row quantities ready periods=%d numeric=%d", len(series), len(present))
    return RowQuantities(series, unit, shown_threshold)
