"""Conservative scope checks supplement structured arguments; they do not route chat."""

from __future__ import annotations

import re

from .data_contract import Gap, by_period, dec, norm, scene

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
