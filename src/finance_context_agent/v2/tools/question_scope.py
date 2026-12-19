"""Conservative scope checks supplement structured arguments; they do not route chat."""

from __future__ import annotations

import re

from .data_contract import Gap, by_period, dec, norm, scene, show

_QUARTER = re.compile(
    r"(?<!\w)(?:(20\d\d|19\d\d)\s*[-/]?\s*[qк]([1-4])|[qк]([1-4])\s*[-/]?\s*(20\d\d|19\d\d))(?!\w)",
    re.I,
)


def _quarters(text):
    return {(m[1] or m[4], m[2] or m[3]) for m in _QUARTER.finditer(text)}


def guard_observation(question: str, citation: dict) -> bool:
    """Never replace an explicit single quarter, basis or scenario with its neighbor.

    When a request asks for multiple or ancestral periods they are legitimate intermediate inputs.
    Their final requested set must be validated by the dialogue-level verifier, not here.
    """
    text = norm(question)
    quarters = _quarters(text)
    if len(quarters) == 1 and not re.search(
        r"предыдущ|прошл|сравн|измен|относительно|разниц|раздел|previous|compar|change|versus",
        text,
    ):
        if _quarters(citation["period_id"]) != quarters:
            return False
    scope_text = re.sub(r"\bфактическ\w*\s+(?:строк\w*|ячейк\w*|подпис\w*)\b", "", text)
    required, forbidden = set(), set()
    for name, words in (
        ("actual", r"факт(?:ическ\w*)?|actual"),
        ("forecast", r"прогноз\w*|forecast"),
        ("plan", r"планов\w*|план|plan"),
        ("budget", r"бюджет\w*|budget"),
    ):
        for m in re.finditer(r"\b(?:" + words + r")\b", scope_text):
            pre = scope_text[: m.start()]
            (
                forbidden
                if re.search(r"(?:\bбез|\bне|\bисключ\w*|кроме|not|except)\s+$", pre)
                else required
            ).add(name)
    actual = scene(citation)
    if required and actual not in required or forbidden and (not actual or actual in forbidden):
        return False
    if re.search(r"\b(?:нарастающим итогом|year.to.date|ytd)\b", text):
        if not by_period(citation["timeline"], "year_to_date"):
            return False
    if re.search(r"\b(?:отдельно за квартал|только за квартал|standalone quarter)\b", text):
        if not by_period(citation["timeline"], "standalone_quarter"):
            return False
    return True


_NUMBER = re.compile(
    r"(?P<n>[+-]?(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?)\s*"
    r"(?P<scale>тыс(?:яч[аи]?)?\.?|млн\.?|миллион(?:а|ов)?|млрд\.?|thousand|million|billion)?\s*"
    r"(?P<unit>RUB|₽|руб(?:лей|ля)?\.?|USD|доллар(?:а|ов)?|EUR|евро|%|×|x)?",
    re.I,
)


def threshold_from_text(quote, question, dimension):
    literal = norm(quote)
    # The model must supply an entire numeric token including unit and scale. A
    # comma or full stop after the complete token is prose; a decimal comma is not.
    text = norm(question)
    tokens = []
    for token in _NUMBER.finditer(text):
        start, end = token.span()
        if start and (text[start - 1].isalnum() or text[start - 1] in "_.,+-"):
            continue
        if end < len(text) and (
            text[end].isalnum()
            and not token[0][-1].isspace()
            or text[end] in ".,"
            and text[end + 1 : end + 2].isdigit()
        ):
            continue
        tokens.append(token)
    matched = [m for m in tokens if m[0].strip().rstrip(".") == literal.rstrip(".")]
    if not literal or len(matched) != 1:
        raise Gap("Порог отсутствует либо указан неоднозначно")
    m = _NUMBER.fullmatch(literal)
    if not m:
        raise Gap("Неоднозначная запись порога")
    unit = m["unit"] or ""
    if "руб" in unit or unit in {"rub", "₽"}:
        dim = ("money", "RUB")
    elif "доллар" in unit or unit == "usd":
        dim = ("money", "USD")
    elif unit in {"eur", "евро"}:
        dim = ("money", "EUR")
    elif unit == "%":
        dim = ("percent", "%")
    elif not unit and m["scale"] and dimension[0] == "money":
        # Ellipsis only across a directly joined pair ('2 млрд и 3 млрд рублей').
        # Never borrow currencies from a separate clause, row or unrelated question.
        current = matched[0]
        neighbour = [
            other
            for other in tokens
            if other is not current
            and other["unit"]
            and other["scale"]
            and other["scale"].rstrip(".") == m["scale"].rstrip(".")
            and re.fullmatch(
                r"\s*(?:и|или|до|–|—)\s*",
                text[min(current.end(), other.end()) : max(current.start(), other.start())],
            )
        ]
        inferred = {
            c
            for c, pattern in _CURR
            for other in neighbour
            if re.fullmatch(pattern, other["unit"].rstrip("."))
        }
        if inferred != {dimension[1]}:
            raise Gap("Не подтверждена валюта порога")
        dim = dimension
    elif unit in {"×", "x", ""} and dimension[0] in {
        "ratio",
        "multiple",
        "count",
        "units",
        "quantity",
    }:
        dim = dimension
    else:
        raise Gap("Не подтверждена единица порога")
    if dim != dimension:
        raise Gap("Порог и ряд заданы в разных единицах")
    scale = m["scale"] or ""
    factor = (
        10**9
        if scale.startswith(("млрд", "billion"))
        else 10**6
        if scale.startswith(("млн", "миллион", "million"))
        else 1000
        if scale
        else 1
    )
    if dim[0] != "money" and scale:
        raise Gap("Неподдержанный масштаб порога")
    return dec(m["n"]) * factor


_CURR = (
    ("RUB", r"руб(?:лях|ля|лей|ли)?|₽|rub"),
    ("USD", r"usd|доллар(?:ах|а|ов|ы)?"),
    ("EUR", r"eur|евро"),
)
_FACTOR = {"unit": 1, "k": 1000, "m": 1000000, "bn": 1000000000}


_SCALE = r"тыс\.?|тысячах|млн\.?|миллионах|млрд\.?|миллиардах|thousand|million|billion"
_OUTPUT = re.compile(
    r"(?<!\w)(?:в|in)\s+(?:(" + _SCALE + r")\s+)?(" + "|".join(x for _, x in _CURR) + r")(?!\w)",
    re.I,
)
_ONLY_SCALE = re.compile(
    r"(?:числ\w*|значени\w*|результат\w*|сумм\w*|ответ\w*|выведи|покажи|вырази)"
    r"\s+в\s+(" + _SCALE + r")(?!\w)",
    re.I,
)


def money_request(question):
    text = norm(question)
    targets = {
        (code, norm(m[1]))
        for m in _OUTPUT.finditer(text)
        for code, form in _CURR
        if re.fullmatch(form, m[2])
    }
    if len(targets) > 1:
        return False
    if targets:
        return targets.pop()
    named = {norm(m[1]) for m in _ONLY_SCALE.finditer(text)}
    if len(named) > 1:
        return False
    return (None, named.pop()) if named else None


def format_money(question, amount, dimension):
    target = money_request(question)
    if target is None:
        return None
    if target is False:
        return False
    currency, scale = target
    code = dimension[1]
    if currency and code != currency:
        return False
    if scale.startswith(("млн", "миллион", "million")):
        factor, label = 1000000, "млн "
    elif scale.startswith(("млрд", "миллиард", "billion")):
        factor, label = 1000000000, "млрд "
    elif scale:
        factor, label = 1000, "тыс. "
    else:
        factor, label = 1, ""
    display = amount / factor
    t = norm(question)
    precision = re.search(r"(?:до|с)\s+([0-9]|одного|двух|трех|четырех|пяти|шести)\s+знак", t)
    digits = {"одного": 1, "двух": 2, "трех": 3, "четырех": 4, "пяти": 5, "шести": 6}
    out = (
        format(display, "." + str(digits.get(precision[1], precision[1])) + "f")
        if precision
        else show(display)
    )
    if precision:
        out = out.replace(".", ",")
    if display > 0 and re.search(r"\b(?:со знаком|со знаком плюс)\b", t):
        out = "+" + out
    return f"{out} {label}{code}"


def requested_money_display(question, citation):
    if money_request(question) is None:
        return None
    unit = citation["unit"] or {}
    code = str(unit.get("currency") or "").upper()
    s = citation.get("scale_factor")
    if (
        not code
        or norm(unit.get("kind")) not in {"money", "currency", "денежный", ""}
        or s is None
        or _FACTOR.get(unit.get("scale")) != s
    ):
        return False
    return format_money(question, dec(citation["value"]) * s, ("money", code))


def validate_comparator(question, quote, op):
    # Check the words immediately before THE supplied threshold, not other parts of a compound turn.
    text = norm(question)
    i = text.find(norm(quote))
    if i < 0 or text.find(norm(quote), i + len(norm(quote))) >= 0:
        raise Gap("Уточните, к какому порогу относится условие")
    window = text[max(0, i - 50) : i].rstrip()
    for pat, expected in (
        (r"(?:не ниже|не менее|at least|>=|≥)", "ge"),
        (r"(?:не выше|не более|at most|<=|≤)", "le"),
        (r"(?:выше|больше|greater than|above|>)", "gt"),
        (r"(?:ниже|меньше|less than|below|<)", "lt"),
        (r"(?:равен|равно|equals|=)", "eq"),
    ):
        if re.search(pat + r"\s*$", window):
            if op != expected:
                raise Gap("Сравнение противоречит явному порогу в вопросе")
            return
