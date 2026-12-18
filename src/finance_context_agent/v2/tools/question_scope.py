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
    markers = []
    if re.search(r"\b(?:фактическ\w*|факт|actual)\b", text):
        markers.append("actual")
    if re.search(r"\b(?:прогноз\w*|forecast)\b", text):
        markers.append("forecast")
    if re.search(r"\b(?:планов\w*|план|plan)\b", text):
        markers.append("plan")
    if len(set(markers)) == 1:
        if re.search(r"(?:без|не|исключ\w*)\s+(?:факт|прогноз|план|actual|forecast|plan)", text):
            if not citation["scenario"] or scene(citation) in markers:
                return False
        elif citation["scenario"] not in markers:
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
    if not literal or not re.search(
        r"(?<![\w.,])" + re.escape(literal) + r"(?![\w.,])", norm(question)
    ):
        raise Gap("Порог отсутствует в исходном вопросе")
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


def requested_money_display(question, citation):
    """Only explicit output units (not currencies merely named somewhere in the question)."""
    t = norm(question)
    for code, spelling in _CURR:
        money = re.search(
            r"(?<!\w)(?:в|in)\s+(?:(тыс\.?|тысячах|млн\.?|миллионах|млрд\.?|миллиардах|thousand|million|billion)\s+)?(?:"
            + spelling
            + r")(?!\w)",
            t,
            re.I,
        )
        if not money:
            continue
        unit = citation["unit"]
        if str(unit.get("currency") or "").upper() != code:
            return False
        desired = norm(money[1])
        if not desired:
            factor, label = 1, ""
        elif desired.startswith(("млн", "миллион", "million")):
            factor, label = 1000000, "млн "
        elif desired.startswith(("млрд", "миллиард", "billion")):
            factor, label = 1000000000, "млрд "
        else:
            factor, label = 1000, "тыс. "
        s = citation.get("scale_factor")
        if s is None or _FACTOR.get(unit.get("scale")) != s:
            return False
        amount = dec(citation["value"]) * s / factor
        return f"{show(amount)} {label}{code}"
    return None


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
