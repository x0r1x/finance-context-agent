"""Conservative scope checks supplement structured arguments; they do not route chat."""

from __future__ import annotations

import re

from .data_contract import Gap, dec, norm, phase_and_scenario, show
from .period_scope import (
    date_constraints,
    matches_date,
    matches_period,
    quarter_keys,
    requested_basis,
    source_interval,
    split_restrictions,
    verified_bases,
)
from .row_search import observed_perimeter, requested_perimeters

# Literal workbook references are separate from scenario predicates.


_MARKER = (
    r"\b(?:(?:(?:на|с|из) )?(?:лист[еа]?|вкладк[еи])|"
    r"(?:(?:on|from) (?:the )?)?(?:sheet|worksheet|tab))\s+"
    r"(?!(?:на|с|из) лист[еа]?\b|(?:on|from) (?:the )?)"
)
_TITLE = r"""[«"“„']([^»"“”']+)[»"“”']"""
_NAME = rf"(?:{_TITLE}|([\w.-]+))"
_SHEET = re.compile(rf"{_MARKER}{_NAME}|\b(?:on|from) (?:the )?{_NAME}\s+(?:sheet|worksheet|tab)\b")
_PLURAL = (
    r"\b(?:(?:(?:на|с|из) )?(?:листах|листов|вкладках|вкладок)|"
    r"(?:(?:on|from) (?:the )?)?(?:sheets|worksheets|tabs))\s+"
)
_PAIR = re.compile(rf"{_PLURAL}{_TITLE}\s+(?:и|and)\s+{_TITLE}")
_NEGATED_SHEET = re.compile(r"\b(?:не|not|don't|вместо|instead of)\b")
_SCENES = {
    "actual": r"факт(?:ическ\w*)?|actual",
    "forecast": r"прогноз\w*|forecast",
    "plan": r"планов\w*|план|plan",
    "budget": r"бюджет\w*|budget",
    "stress": r"стресс(?:ов\w*)?|stress",
    "base": r"базов\w* сценар\w*|в базе|base scenario",
}

_EXCLUDE = (
    r"(?<!не )(?<!not )\b(?:без|кроме|за исключением|исключи(?:те|в)?|убери\w*|пропуст\w*|"
    r"except|exclud(?:e|ing)|omit(?:ting)?|skip(?:ping)?|without)\s+(?:the )?"
)
_POSITION = re.compile(
    _EXCLUDE + r"(?P<edge>перв\w*|последн\w*|first|last)\s+"
    r"(?:(?P<count>\d{1,2}|дв[ауе]х?|тр[ие]х?|четыр[её]х?|пят[ьи]|one|two|three|four|five)\s+)?"
    r"(?P<unit>(?:(?:прогноз\w*|фактическ\w*|forecast|actual)\s+)?"
    r"(?:лет|год\w*|квартал\w*|years?|quarters?)(?:\s+(?:прогноза|плана))?|прогноз(?:а|ов)?)\b"
)
_PERIOD = r"\b\d{4}(?:[qк][1-4]|-\d\d-\d\d)?\b"
_EXPLICIT = re.compile(_EXCLUDE + rf"({_PERIOD}(?:(?:\s*,\s*|\s+(?:и|and)\s+){_PERIOD})*)")
_ORDINAL = r"(?:перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*|first|second|third|fourth|fifth)"
_LIST = re.compile(_EXCLUDE + rf"({_ORDINAL}(?:\s+(?:и|and)\s+{_ORDINAL})*)\s+(?:год\w*|years?)\b")


_MODIFIER = re.compile(
    r"\b(?:(?P<exclude>без|исключая|кроме|without|excluding|except)|с|со|включая|with|including)\s+"
)


def qualifier_conflict(text, label):
    """A named component and its sign must agree. Calendar clauses constrain dates."""
    label, text = norm(label), norm(text)
    if label and re.search(r"""\b(?:не|not)\s+[«“"']?""" + re.escape(label) + r"(?!\w)", text):
        return True
    marker = _MODIFIER.search(label)
    base = (label[: marker.start()] if marker else label).strip(" (-,")
    if not base or base not in text:
        return False
    for hit in re.finditer(r"(?<!\w)" + re.escape(base) + r"(?!\w)", text):
        suffix = text[hit.end() :].lstrip(' "(«»,-')
        clause = re.sub(r"^(?:не|not)\s+", "", suffix)
        requested = _MODIFIER.match(clause)
        if not requested or any(p.match(clause) for p in (_EXPLICIT, _POSITION, _LIST)):
            continue
        component = clause[requested.end() :]
        if re.match(
            rf"(?:{_PERIOD}|\d{{1,2}}\.\d{{1,2}}\.\d{{4}}\b|[qк][1-4]\b|"
            r"начала\s+(?:года|квартала|месяца)\b)",
            component,
        ):
            continue
        # An instruction about how to count inputs need not name a line item.
        if not marker and re.fullmatch(r"(?:\w+ )?(?:учета|counting)\W*", component):
            continue
        if not marker or clause != suffix or marker.lastgroup != requested.lastgroup:
            return True
        published = label[marker.end() :].rstrip(") ")
        if not re.match(re.escape(published) + r"(?![\w-])", component):
            return True
    return False


def waived_keys(fragment):
    text = without_titles(fragment)
    _, limits = split_restrictions(text)
    return {p for keys in limits.values() for p in keys} | {
        p.upper() for clause in _EXPLICIT.findall(text) for p in re.findall(_PERIOD, clause)
    }


def check_exclusions(question, citations, exclusions):
    """An operation cannot authorize its own narrowing of a user's calendar."""
    text = scoped_text(question, citations[0]) or ""
    explicit = waived_keys(text)
    if explicit and exclusions == {
        norm(c["period_id"]) for c in citations if any(matches_period(p, c) for p in explicit)
    }:
        return
    ordered = sorted(citations, key=lambda c: c["timeline"].get("end_date") or c["period_id"])
    if match := _POSITION.search(text):
        unit = match["unit"]
        if re.search(r"прогноз|forecast|плана", unit):
            ordered = [c for c in ordered if c.get("phase") == "forecast"]
        elif re.search(r"фактическ|actual", unit):
            ordered = [c for c in ordered if c.get("phase") == "actual"]
        if match["edge"].startswith(("последн", "last")):
            ordered.reverse()
        count = match["count"] or "1"
        size = (
            int(count)
            if count.isdigit()
            else next(
                i
                for i, p in enumerate(("one", "дв|two", "тр|three", "четыр|four", "пят|five"), 1)
                if re.match(p, count)
            )
        )
        basis = "standalone_quarter" if re.search(r"quarter|квартал", unit) else "full_year"
        if (
            len(ordered) >= size
            and all(basis in verified_bases(c) for c in ordered)
            and exclusions == {norm(c["period_id"]) for c in ordered[:size]}
        ):
            return
    elif match := _LIST.search(text):
        positions = {
            i
            for i, pattern in enumerate(
                ("перв|first", "втор|second", "трет|third", "четверт|fourth", "пят|fifth")
            )
            if re.search(pattern, match[1])
        }
        if (
            max(positions) < len(ordered)
            and all("full_year" in verified_bases(c) for c in ordered)
            and exclusions == {norm(ordered[i]["period_id"]) for i in positions}
        ):
            return
    raise Gap("Исключение периодов не подтверждено условиями вопроса")


def _unconfirmed_sheet(text, match):
    """A name under negation or next to another choice cannot bind a single source."""
    before = re.split(r"[.!?;,]", text[: match.start()])[-1]
    tail = text[match.end() :].lstrip(" ,:–—-")
    after = re.split(r"[.!?;,]", tail)[0]
    return (
        _NEGATED_SHEET.search(before)
        or _NEGATED_SHEET.search(after)
        or re.search(r"\b(?:кроме|без|without)\s+(?:данн\w*\s+|data\s+)?$", before)
        # A sheet may be the object of an exclusion even with intervening
        # nouns. A dated exclusion is a separate period constraint.
        or re.search(r"\b(?:исключ\w*|exclud\w*|except|omit|skip)\b[^\d]*$", before)
        or re.match(r"(?:исключ\w*|пропуст\w*|exclude|skip)\b", tail)
        or re.match(r"""(?:или|либо|or)\b|(?:(?:и|and|а также)\s+)?[«"“„']""", tail)
    )


def sheet_pair(question: str) -> tuple[str, ...]:
    """Two explicitly coordinated titles, never a choice between alternatives."""
    text = norm(question)
    matches = list(_PAIR.finditer(text))
    if len(matches) != 1:
        return ()
    match = matches[0]
    if match[1] == match[2] or _unconfirmed_sheet(text, match):
        return ()
    return match[1], match[2]


def names_sheet(question, sheet):
    text = norm(question)
    if re.search(_PLURAL, text):
        return norm(sheet) in sheet_pair(text)
    if any(_unconfirmed_sheet(text, m) for m in _SHEET.finditer(text)):
        return False
    return bool(
        re.search(rf"{_MARKER}{re.escape(norm(sheet))}(?![\w-])", text)
        or any(
            norm(next(g for g in hit.groups() if g)).rstrip(".,") == norm(sheet)
            for hit in _SHEET.finditer(text)
        )
    )


_SHEET_WORD = re.compile(r"\b(?:лист(?:а|е|у|ы|ах|ов)?|вкладк[а-я]*|(?:work)?sheets?|tabs?)\b")
_SAME_SHEET = re.compile(
    r"\b(?:(?:э?т(?:ом|ой|ого)) же (?:лист[еа]|вкладке|вкладки)|"
    r"(?:this |the )?same (?:sheet|worksheet|tab))\b"
)


def implicit_sheet(question, sheets):
    """A relative sheet request cannot silently reuse the previous source."""
    text = norm(question)
    if not _SHEET_WORD.search(text):
        return True
    if any(names_sheet(question, s) for s in sheets if isinstance(s, str) and s):
        return False
    if not _NEGATED_SHEET.search(text) and not _SHEET_WORD.search(
        _SAME_SHEET.sub(" ", text, count=1)
    ):
        return True
    raise Gap("Уточните название листа для продолжения", "ambiguous")


def without_titles(question: str) -> str:
    """Remove sheet references before looking for amounts, dates or restrictions."""
    return _SHEET.sub(" ", _PAIR.sub(" ", norm(question)))


def scoped_text(question: str, row: dict, catalog=(), sheets=()) -> str | None:
    """Check explicit sheet names and keep them out of dimension recognition."""
    text = norm(question)
    sheet = norm(row.get("sheet"))
    if sheet:
        if re.search(_PLURAL, text):
            if sheet not in sheet_pair(text):
                return None
            text = _PAIR.sub(" ", text)
        if any(_unconfirmed_sheet(text, m) for m in _SHEET.finditer(text)):
            return None
        titles = {norm(r.get("sheet")) for r in catalog or []}
        titles.update(norm(name) for name in sheets if isinstance(name, str))
        for marker in re.finditer(_MARKER, text):
            tail = text[marker.end() :]
            matches = [
                name
                for name in titles
                if name and tail.startswith(name) and re.match(r"(?!\w)", tail[len(name) :])
            ]
            if matches and max(matches, key=len) != sheet:
                return None
        # Unquoted multiword names must match the complete published name.
        escaped = re.escape(sheet)
        text = re.sub(rf"{_MARKER}{escaped}(?![\w-])", " ", text)
        for hit in _SHEET.finditer(text):
            if norm(next(g for g in hit.groups() if g)).rstrip(".,") != sheet:
                return None
        text = without_titles(text)
        text = re.sub(rf"""(?:[«"“']{escaped}[»"”']|(?<!\w){escaped}(?=!))""", " ", text)
    label = norm(row.get("label"))
    if label:
        text = re.sub(r'[«"“„]' + re.escape(label) + r'[»"”“]', " ", text)
    return re.sub(r"\bфактическ\w*\s+(?:строк\w*|ячейк\w*|подпис\w*)\b", "", text)


def guard_observation(question: str, citation: dict, *, requirement=None) -> bool:
    """A fragment can constrain an observed dimension, never establish it."""
    text = scoped_text(question, citation)
    if text is None:
        return False
    if requirement is not None:
        explicit = requirement["explicit"]
        quarters = explicit["quarters"]
        spans = [tuple(pair) for pair in explicit["spans"]]
        dates = explicit["dates"]
        years = explicit["years"]
    else:
        calendar_text, _ = split_restrictions(_EXPLICIT.sub(" ", text))
        quarters = quarter_keys(calendar_text)
        spans, dates = date_constraints(calendar_text)
        years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", calendar_text))
    if spans and not dates and source_interval(citation) not in spans:
        return False
    if (
        years if requirement else re.search(r"\b(?:19|20)\d{2}\b", calendar_text)
    ) and not re.search(r"(?:19|20)\d{2}", str(citation.get("period_id") or "")):
        return False
    if not re.search(
        r"предыдущ|прошл|сравн|измен|относительно|разниц|раздел|previous|compar|change|versus",
        text,
    ):
        if len(years) == 1 and next(iter(years)) not in str(citation.get("period_id")):
            return False
        if len(quarters) == 1 and not matches_period(next(iter(quarters)), citation):
            return False
        if len(dates) == 1 and not matches_date(next(iter(dates)), citation):
            return False
    if not matches_source_dimensions(text, citation):
        return False
    basis = requirement["basis"] if requirement is not None else requested_basis(text)
    return not basis or basis in verified_bases(citation)


def matches_source_dimensions(text, citation):
    """Report, phase and perimeter have to follow a source across task revisions."""
    phase, scenario = phase_and_scenario(citation)
    if "conflicting" in (phase, scenario):
        return False
    # A qualifier inside an ordinal exclusion describes the excluded subset.
    # It does not narrow the parent series being read.
    text = _POSITION.sub(" ", text)
    for actual, choices in (
        (phase, {"actual", "forecast"}),
        (scenario, _SCENES.keys() - {"actual", "forecast"}),
    ):
        required, forbidden = set(), set()
        for name in choices:
            for m in re.finditer(r"\b(?:" + _SCENES[name] + r")\b", text):
                pre = text[: m.start()]
                negative = re.search(r"(?:\bбез|\bне|\bисключ\w*|кроме|not|except)\s+$", pre)
                (forbidden if negative else required).add(name)
        if required and actual not in required or forbidden and (not actual or actual in forbidden):
            return False
    # No heading, sheet name or label is evidence of report or legal perimeter.
    if re.search(r"\b(?:мсфо|рсбу|ifrs|расшифровк\w* отчетности)\b", text):
        report = norm(citation.get("report"))
        if not report or report not in text:
            return False
    wanted = requested_perimeters(text)
    if wanted and wanted != {observed_perimeter(citation.get("perimeter"))}:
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
    text = without_titles(question)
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


_DISPLAY_CURRENCIES = (
    *_CURR,
    ("RUB", r"ro?ubles?"),
    ("USD", r"(?:us )?dollars?"),
    ("EUR", r"euros?|€"),
)
_DISPLAY_SCALE = _SCALE + r"|тысяч|миллионов|миллиардов|thousands|millions|billions"
_DISPLAY_UNIT = "|".join(form for _, form in _DISPLAY_CURRENCIES)
_MONEY_OUTPUT = re.compile(
    rf"\b(?:в|in|на сколько|how many)\s+"
    rf"(?:({_DISPLAY_SCALE})(?!\w)(?:\s+(?:of\s+)?({_DISPLAY_UNIT})(?!\w))?"
    rf"|({_DISPLAY_UNIT})(?!\w))"
)


def _display_target(text):
    """A scale may stand alone, but never drop an unknown trailing currency."""
    targets = set()
    if re.search(
        r"\b(?:в|in)\s+(?:[$£¥]|(?!(?:the|all|one|two|may|rub|usd|eur)\b)[a-z]{3}\b"
        r"|(?:юан\w*|фунт\w*|франк\w*|иен\w*|yuan|pounds?|francs?|yen)\b)",
        text,
    ):
        return False
    for m in _MONEY_OUTPUT.finditer(text):
        scale, unit = norm(m[1]), m[2] or m[3]
        tail = text[m.end() :]
        if not unit and re.match(
            r"\s+(?!(?:за|по|на|с|со|и|до|for|over|on|to|with|and)\b)[\w$€₽£¥]", tail
        ):
            return False
        if re.match(rf"\s*/|\s+(?:или|or|либо|{_DISPLAY_SCALE})\b", tail):
            return False
        code = next(
            (c for c, pattern in _DISPLAY_CURRENCIES if unit and re.fullmatch(pattern, unit)), None
        )
        targets.add((code, scale))
    if len(targets) > 1:
        return False
    return targets.pop() if targets else None


def money_request(question, *, scoped=False):
    text = without_titles(question)
    if scoped:
        return _display_target(text)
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


_PRECISION_WORDS = {
    word: count
    for count, words in enumerate(
        (
            ("нуля", "нулем"),
            ("одного", "одним"),
            ("двух", "двумя"),
            ("трех", "тремя"),
            ("четырех", "четырьмя"),
            ("пяти", "пятью"),
            ("шести", "шестью"),
            ("семи", "семью"),
            ("восьми", "восемью", "восьмью"),
            ("девяти", "девятью"),
        )
    )
    for word in words
}
_DIGITS = r"([0-9]|" + "|".join(_PRECISION_WORDS) + r")"
_PLACES = r"\s+(?:десятичн\w*\s+)?знак(?:а|ов|ами|ом)?\b"
_PRECISION = re.compile(
    r"\b(?:(?:до|со?)\s+" + _DIGITS + _PLACES + r"|" + _DIGITS + _PLACES + r"\s+после запятой\b)"
)
_EN_PLACES = {
    w: n for n, w in enumerate("zero one two three four five six seven eight nine".split())
}
_EN_PRECISION = re.compile(
    r"\b(?:to|with)\s+([0-9]|" + "|".join(_EN_PLACES) + r")\s+decimal(?:s| places?)\b"
)


def display_precision(text, *, scoped=True):
    """Use exactly the same spans to bind decimal places and to exclude them from durations."""
    counts = set()
    remaining = text
    patterns = [(_PRECISION, _PRECISION_WORDS)]
    if scoped:
        patterns.append((_EN_PRECISION, _EN_PLACES))
    for pattern, words in patterns:
        for match in pattern.finditer(text):
            word = next(w for w in match.groups() if w)
            counts.add(int(word) if word.isdigit() else words[word])
            if scoped and (
                len(counts) > 1
                or re.search(
                    r"\b(?:не|not|don['’]t|never)(?:\s+\w+){0,3}\s+$", text[: match.start()]
                )
            ):
                raise Gap("Уточните точность отображения результата", "ambiguous")
        remaining = pattern.sub(" ", remaining)
    return (counts.pop() if len(counts) == 1 else None), remaining


def format_money(question, amount, dimension, *, source_factor=None, requirement=None):
    t = without_titles(question)
    if requirement is not None and "money" in requirement:
        target, places = requirement["money"], requirement["precision"]
    else:
        target = money_request(question, scoped=source_factor is not None)
        places, _ = display_precision(t, scoped=source_factor is not None)
    if target is None:
        if source_factor is None:
            return None
        # Precision alone preserves the source scale. Inputs stay in base units.
        scale = {1000: "тыс.", 1000000: "млн", 1000000000: "млрд"}.get(source_factor, "")
        target = (None, scale)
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
    out = show(display) if places is None else format(display, f".{places}f").replace(".", ",")
    if display > 0 and re.search(r"\b(?:со знаком|со знаком плюс)\b", t):
        out = "+" + out
    return f"{out} {label}{code}"


def requested_money_display(question, citation, *, scoped=False, requirement=None):
    if requirement is not None and "money" in requirement:
        if requirement["money"] is None and requirement["precision"] is None:
            return None
    elif money_request(question, scoped=scoped) is None and (
        not scoped or display_precision(without_titles(question))[0] is None
    ):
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
    return format_money(
        question,
        dec(citation["value"]) * s,
        ("money", code),
        source_factor=s if scoped else None,
        requirement=requirement,
    )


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


def _operator_span(prefix):
    # A mathematical sign may directly follow a field name, whereas a word
    # comparator needs a word boundary. Do not recognize '=' inside '!='.
    symbols = {
        "<=": "le",
        "≤": "le",
        ">=": "ge",
        "≥": "ge",
        "<": "lt",
        ">": "gt",
        "=": "eq",
        "==": "eq",
    }
    matches = [
        (m.start(), op) for op, pattern in _OP_AT_END.items() if (m := pattern.search(prefix))
    ]
    sign = re.search(r"(?<![!<>≤≥=])(?:<=|>=|==|[<>=≤≥])\s*$", prefix)
    if sign:
        matches.append((sign.start(), symbols[sign[0].strip()]))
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
    return begin, op


def _operator(prefix):
    span = _operator_span(prefix)
    return span[1] if span else None


def validate_comparator(question, quote, op, label=None):
    text, literal = without_titles(question), norm(quote)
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
        span = _operator_span(scope)
        if span is None:
            raise Gap("Не удалось локализовать условие")
        phrase, _ = span
        subject = scope[:phrase].strip(" :")
        named = (
            "«" + lhs + "»" in subject
            or '"' + lhs + '"' in subject
            or re.fullmatch(re.escape(lhs) + r"(?:\s+был[аио]?)?", subject)
        )
        if not named:
            raise Gap("Не доказано, к какой строке относится этот порог")


def _quoted(value):
    # Excel label or sheet, not a search query or an arbitrary substring.
    return (
        "(?:" + "|".join(re.escape(x) for x in (value, "«" + value + "»", '"' + value + '"')) + ")"
    )


def _address(sheet, cell):
    # Native A1 notation, also allowing Excel's single-quoted sheet form.
    quoted_sheet = "'" + sheet.replace("'", "''") + "'"
    return "(?:" + "|".join(re.escape(s + "!" + cell) for s in (sheet, quoted_sheet)) + ")"


def _when(period):
    return r"(?:за|в)\s+" + re.escape(period) + r"(?:\s+год[ау]?)?"


def _where(sheet):
    return r"на\s+листе\s+" + _quoted(sheet)


def _bound_subject(text, op, operands):
    """Return True for a proven left operand, False for an ambiguous named one.

    None means this clause does not describe these operands at all. A specific
    RHS sheet/period cannot disambiguate the separate LHS series.
    """
    span = _operator_span(text.rstrip())
    if not span or span[1] != op or any("lineage" in x for x in operands):
        return None
    left = text[: span[0]].strip(" :")
    left = re.sub(
        r"^(?:где|когда|в\s+каки(?:е|х)\s+(?:год[ыа]|годах|квартал(?:ы|ах)|"
        r"период(?:ы|ах)|месяц(?:ы|ах)))\s+",
        "",
        left,
    )
    citation = operands[0]["citation"]
    sheet, cell, label, period = (
        norm(citation.get(k)) for k in ("sheet", "cell", "label", "period_id")
    )
    if (
        not sheet
        or not cell
        or not label
        or any(
            (norm(x["citation"].get("sheet")), norm(x["citation"].get("label"))) != (sheet, label)
            for x in operands
        )
    ):
        return None
    copula = r"(?:\s+был[аио]?)?"
    if len(operands) == 1:
        coord = _address(sheet, cell)
        if period:
            coord += r"(?:\s+" + _when(period) + ")?"
        if re.fullmatch(coord + copula, left):
            return True

    # Use only uniqueness established by the complete public catalogue and
    # unqualified observations. Choice arguments supplied by a model do not
    # establish a section, time basis or scenario in the user's request.
    named = r"(?:строк[аиуы]\s+)?" + _quoted(label)
    where = _where(sheet)
    book_scope = [named]
    sheet_scope = [named + r"\s+" + where]
    if len(operands) == 1 and period:
        when = _when(period)
        book_scope.append(named + r"\s+" + when)
        sheet_scope.extend(
            [named + r"\s+" + where + r"\s+" + when, named + r"\s+" + when + r"\s+" + where]
        )
    for key, forms in (("sheet", sheet_scope), ("book", book_scope)):
        if any(re.fullmatch(form + copula, left) for form in forms):
            return all(
                x.get("period_unique") and (x.get("row_scope") or {}).get(key) for x in operands
            )
    return None


def validate_ref_comparator(question, op, operand, operands):
    """Bind both operands independently to the same user comparison clause."""
    c = operand["citation"]
    sheet, cell, label, period = (norm(c.get(k)) for k in ("sheet", "cell", "label", "period_id"))
    if not sheet or not cell:
        raise Gap("Порог без подтверждённого адреса")
    coord = _address(sheet, cell)
    when = _when(period)
    where = _where(sheet)
    # Place qualifiers only on the RHS. A date, label or sheet in the other part
    # of a compound request cannot authorize a same-valued but different limit.
    rights = [coord + (r"(?:\s+" + when + ")?" if period else "")]
    unique = operand.get("row_scope") or {}
    if label and period and operand.get("period_unique") and unique.get("sheet"):
        named = r"(?:строк[аиуы]\s+)?" + _quoted(label)
        rights.extend(
            [named + r"\s+" + where + r"\s+" + when, named + r"\s+" + when + r"\s+" + where]
        )
        if unique.get("book"):
            rights.append(named + r"\s+" + when)
    rhs = re.compile(r"(?<![\w'])" + "(?:" + "|".join(rights) + r")\s*[.!]?$")
    pieces = re.split(r"[;?]+|,\s*(?:а|но)\s+|(?<=\.)\s+(?=(?:где|когда|в\s+каки))", norm(question))
    matched = []
    for piece in pieces:
        # If user supplied a numeric bound to this condition, it can't be
        # replaced by a cell merely because their amounts happen to agree.
        if any(_operator(piece[: t.start()]) for t in _numeric_tokens(piece)):
            continue
        m = rhs.search(piece.strip())
        if m is None:
            continue
        prefix = piece.strip()[: m.start()].rstrip()
        status = _bound_subject(prefix, op, operands)
        if status is not None:
            matched.append(status)
    if matched == [False]:
        raise Gap("Уточните лист или ячейку сравниваемого показателя", "ambiguous")
    if matched != [True]:
        raise Gap("Не подтверждены строка, период, лист или знак сравнения для ячейки порога")
