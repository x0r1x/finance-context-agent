"""Constraints independently evidenced by the analyst's fragment in scope mode."""

import re

from .data_contract import Gap, norm
from .period_scope import matches_period
from .question_scope import _PERIOD, without_titles

_ALL = re.compile(
    r"\b(?:вс(?:е|ех|ем|еми)\s+(?:имеющ\w* |доступн\w* |представленн\w* )?"
    r"(?:год\w*|лет|период\w*)|(?:весь|всю|всем|всего|всей|целый)\s+"
    r"(?:период\w*|горизонт\w*|модел\w*|ряд\w*)|"
    r"(?:all|every)\s+(?:(?:available|model|the|reported)\s+)*(?:years?|periods?)|"
    r"(?:full|whole|entire)\s+(?:period|horizon|series|timeline|model))\b"
)


def all_years(question):
    return bool(_ALL.search(without_titles(question)))


def requests_series(question):
    return bool(
        re.search(
            r"\b(?:ряд|таблиц\w*|по годам|series|table|year by year)\b", without_titles(question)
        )
    )


# A known concept can veto a different measure even when no matching row was
# published. It cannot establish which of several sources is the right one.
_CONCEPTS = (
    r"выручк(?:а|и|у|е|ой|ою)|revenues?|sales|продаж[аи]?",
    r"ebitda|ебитда",
    r"прибыл(?:ь|и|ью)|profits?",
    r"долг(?:а|у|ом|е)?|debt",
    r"расход(?:ы|ов|ам|ами|ах)|expenses?",
    r"капвложени[яй]|капзатрат[ыа]?|capex",
)
_CONCEPT = re.compile(
    r"\b(?:" + "|".join(f"(?P<c{i}>{pat})" for i, pat in enumerate(_CONCEPTS)) + r")\b"
)


def _concepts(text):
    return {m.lastgroup for m in _CONCEPT.finditer(text)}


def named_subject(question, label):
    """Match a full label. A component of a derived measure is not its name."""

    def canonical(text):
        text = _CONCEPT.sub(lambda m: "_" + m.lastgroup, text)
        return re.sub(r"(?<=[а-я]{3})(?:ая|ой|ую|ого|ый|ому|ым|ые|ых|им)\b", "", text)

    text = canonical(without_titles(question))
    title = norm(label)
    return bool(title and re.search(r"(?<!\w)" + re.escape(canonical(title)) + r"(?!\w)", text))


def check_measure(question, label):
    requested = _concepts(without_titles(question))
    observed = _concepts(norm(label))
    if len(requested) == 1 and observed and requested.isdisjoint(observed):
        raise Gap("Запрошен другой показатель. Уточните строку для нового расчёта", "missing")


_OP = {
    "min": re.compile(
        r"\b(?:миним(?:ум\w*|альн\w*)|наименьш\w*|сам\w* низк\w*|min(?:imum)?|lowest|smallest)\b"
    ),
    "max": re.compile(
        r"\b(?:максим(?:ум\w*|альн\w*)|наибольш\w*|сам\w* высок\w*|max(?:imum)?|highest|largest)\b"
    ),
    "pct_change": re.compile(
        r"\b(?:в процентах|на сколько процент\w*|процентн\w+ (?:измен\w*|рост\w*|прирост\w*)|"
        r"относительн\w+ измен\w*|percent(?:age)? (?:change|increase|growth|decrease|difference)|"
        r"by (?:what|how many) percent|in percent(?:age)?|growth rate)\b"
        r"|%\s*(?:change|growth)|(?:измен\w*|прирост\w*)\b[^.!?;]*%"
    ),
    "sub": re.compile(
        r"\b(?:выч(?:ти\w*|есть|итани\w*)|отними\w*|разност\w*|минус|в деньгах|"
        r"абсолютн\w+ измен\w*|subtract\w*|deduct\w*|minus|absolute change)\b|−"
    ),
}
_DIFFERENCE = re.compile(r"\b(?:разниц\w*|difference)\b")
_FROM = re.compile(r"\b(?:из|from)\b")
_SUBTRACT = re.compile(r"\b(?:вычти\w*|вычесть|отними\w*|subtract\w*|deduct\w*)\b")
_MINUS = re.compile(r"\b(?:минус|minus|вычти\w*|вычесть|отними\w*)\b|−|\s-\s")
_TO = re.compile(r"\b(?:по|к|до|to|through)\b")
_BASE = re.compile(
    r"\b(?:к|относительно|по сравнению с|против|relative to|compared (?:to|with)|vs|versus)\b"
)


def operations(question):
    """Only explicit operations are binding. 'Change' alone leaves its unit open."""
    text = without_titles(question)
    found, negative = set(), set()
    for op, pattern in _OP.items():
        for m in pattern.finditer(text):
            negated = re.search(r"\b(?:не|not|вместо|rather than)\s+$", text[: m.start()])
            (negative if negated else found).add(op)
    if _DIFFERENCE.search(text) and "pct_change" not in found:
        found.add("sub")
    if negative and (not found or negative & found):
        raise Gap("Уточните требуемую операцию", "ambiguous")
    return found


def ordered_roles(question, op, citations):
    """Bind lexical order to source roles, separately from the time sort of a read."""
    text = without_titles(question)
    periods = list(re.finditer(_PERIOD, text))
    if not periods:
        if op in operations(question):
            raise Gap("Уточните периоды и порядок входов", "ambiguous")
        return []
    if len(periods) != 2:
        raise Gap("Уточните два периода для сравнения", "ambiguous")
    first, second = periods
    before = text[: first.start()]
    between = text[first.end() : second.start()]
    # In 'subtract X from Y' and 'вычти из Y X' the source of subtraction
    # follows the preposition, irrespective of the labels next to each period.
    if op == "sub" and _SUBTRACT.search(text) and _FROM.search(text):
        if bool(_FROM.search(before)) == bool(_FROM.search(between)):
            raise Gap("Уточните, из какого периода вычитать", "ambiguous")
        first_is_base = bool(_FROM.search(between))
    elif op == "sub" and (
        _MINUS.search(between)
        or re.search(r"\bразност\w*\b", before)
        and re.search(r"\bи\b", between)
    ):
        first_is_base = False
    elif re.search(r"→|->", between) or (
        _TO.search(between) and re.search(r"\b(?:с|от|from)\s+$", before)
    ):
        first_is_base = True
    elif _BASE.search(between):
        first_is_base = False
    else:
        raise Gap("Уточните порядок входов и базу сравнения", "ambiguous")
    expected = [first[0], second[0]]
    if first_is_base:
        expected.reverse()
    if not all(matches_period(k, c) for k, c in zip(expected, citations, strict=True)):
        raise Gap("Порядок входов не соответствует указанным периодам")
    return expected
