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


def _numeric_tokens(text):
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
    return tokens


def threshold_from_text(quote, question, dimension):
    literal = norm(quote)
    # The model must supply an entire numeric token including unit and scale. A
    # comma or full stop after the complete token is prose; a decimal comma is not.
    text = norm(question)
    tokens = _numeric_tokens(text)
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


# Match the complete comparative expression nearest the value, not a suffix such as
# "больше" in "не больше". The value comes from the user, not from the tool caller.
_OP = {
    "le": (
        r"<=|≤|не\s+(?:был[иова]?\s+)?(?:выше|более|больше|превыша(?:л[аио]?|ет|ют|ть))|"
        r"(?:меньше|ниже)\s+(?:или\s+равн\w*|либо\s+равн\w*)|"
        r"at\s+most|(?:no|not)\s+(?:more\s+than|greater\s+than|above)|less\s+than\s+or\s+equal\s+to"
    ),
    "ge": (
        r">=|≥|не\s+(?:был[иова]?\s+)?(?:ниже|менее|меньше)|"
        r"(?:больше|выше)\s+(?:или\s+равн\w*|либо\s+равн\w*)|"
        r"at\s+least|(?:no|not)\s+(?:less\s+than|below)|greater\s+than\s+or\s+equal\s+to"
    ),
    "lt": r"<|ниже|меньше|менее|less\s+than|below",
    "gt": r">|выше|больше|более|превыша(?:л[аио]?|ет|ют|ть)|greater\s+than|more\s+than|above",
    "eq": r"==|=|равн(?:о|а|ы|ял\w*)|равен|equals|equal\s+to",
}
_OP_AT_END = {key: re.compile(r"(?<![\w<>=!])(?:" + form + r")\s*$") for key, form in _OP.items()}


def _operator(prefix):
    # Prefer the longest complete phrase; a second unmatched negation/operator is
    # not silently erased. Unsupported Russian/English constructions remain unknown.
    matches = [
        (m.start(), op) for op, pattern in _OP_AT_END.items() if (m := pattern.search(prefix))
    ]
    if not matches:
        return None
    begin, op = min(matches)
    before = prefix[:begin].rstrip()
    if re.search(r"(?:(?:\bне|\bnot)(?:\s+\w+){0,3}|[!<>=≤≥])$", before):
        return None
    if (join := re.search(r"\s+(?:и|или|либо|and|or)$", before)) and any(
        p.search(before[: join.start()]) for p in _OP_AT_END.values()
    ):
        return None
    return op


def validate_comparator(question, quote, op, label=None):
    text, literal = norm(question), norm(quote)
    tokens = _numeric_tokens(text)
    target = [t for t in tokens if t[0].strip().rstrip(".") == literal.rstrip(".")]
    if len(target) != 1:
        raise Gap("Уточните, к какому порогу относится условие")
    token = target[0]
    if _operator(text[: token.start()]) != op:
        raise Gap("Направление сравнения не подтверждено вопросом")
    # Distinct thresholds for distinct subjects must not be swapped. Delimiters
    # inside decimal numbers are not clause boundaries. A second clause without
    # a provable subject is deliberately unsupported rather than silently borrowed.
    explicit = [t for t in tokens if _operator(text[: t.start()]) is not None]
    if len(explicit) > 1:
        if not label:
            raise Gap("Нет подтверждённой строки для составного условия")
        start = max(
            (
                m.end()
                for m in re.finditer(
                    r";|,(?!\d)|\b(?:а|но|тогда как|whereas|but)\s+", text[: token.start()]
                )
            ),
            default=0,
        )
        # Never borrow an earlier bound's named row, even without punctuation
        # ("«X» ниже A и «Y» больше B").
        start = max(
            start,
            max(
                (earlier.end() for earlier in explicit if earlier.end() <= token.start()), default=0
            ),
        )
        scope = text[start : token.start()]
        lhs = norm(label)
        phrase = min(m.start() for pattern in _OP_AT_END.values() if (m := pattern.search(scope)))
        subject = scope[:phrase].strip(" :")
        named = (
            "«" + lhs + "»" in subject
            or '"' + lhs + '"' in subject
            or re.fullmatch(re.escape(lhs) + r"(?:\s+был[аио]?)?", subject)
        )
        if not named:
            raise Gap("Не доказано, к какой строке относится этот порог")


def validate_ref_comparator(question, op, limit_cell, subject):
    """A cell ref must not let the caller override a user's operator or literal."""
    text = norm(question)
    # If the question names a numerical bound, a cell cannot silently replace
    # it, even when today's values happen to match. Use threshold_quote instead.
    if any(_operator(text[: t.start()]) for t in _numeric_tokens(text)):
        raise Gap("Для явно указанного числового порога нужна его точная цитата")
    # Restrict cell bounds to a single unambiguous, explicitly named right side.
    # Do not infer a row from an unrelated number, a pronoun or an unscoped label.
    alternatives = [
        norm(limit_cell.get("label")),
        norm(f"{limit_cell.get('sheet')}!{limit_cell.get('cell')}"),
    ]
    occurrences = [
        (m, label)
        for label in alternatives
        if label
        for m in re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text)
    ]
    linked = [
        (m, label)
        for m, label in occurrences
        if _operator(text[: m.start()].rstrip('«" ')) is not None
    ]
    if len(linked) != 1:
        raise Gap("Не подтверждена явная ссылка на ячейку или строку порога")
    match, _ = linked[0]
    if _operator(text[: match.start()].rstrip('«" ')) != op:
        raise Gap("Направление сравнения не подтверждено вопросом")
    if not norm(subject) or norm(subject) not in text[: match.start()]:
        raise Gap("Не подтверждена строка, для которой выполняется сравнение")
