"""Constraints independently evidenced by the analyst's fragment in scope mode."""

import re

from .data_contract import Gap, norm
from .question_scope import without_titles

_ALL = re.compile(
    r"\b(?:вс(?:е|ех|ем|еми)\s+(?:имеющ\w* |доступн\w* |представленн\w* )?"
    r"(?:год\w*|лет|период\w*)|(?:весь|всю|всем|всего|всей|целый)\s+"
    r"(?:период\w*|горизонт\w*|модел\w*|ряд\w*)|"
    r"(?:all|every)\s+(?:(?:available|model|the|reported)\s+)*(?:years?|periods?)|"
    r"(?:full|whole|entire)\s+(?:period|horizon|series|timeline|model))\b"
)


def all_years(question):
    return bool(_ALL.search(without_titles(question)))


# A known concept can veto a different measure even when no matching row was
# published. It cannot establish which of several sources is the right one.
_CONCEPTS = (
    r"выручк(?:а|и|у|е|ой|ою)|revenues?",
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
    """Recognize a complete label or an explicit name of its financial subject."""
    text = without_titles(question)
    title = norm(label)
    return bool(
        title
        and re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", text)
        or _concepts(text) & _concepts(title)
    )


def check_measure(question, label):
    requested = _concepts(without_titles(question))
    if len(requested) == 1 and not named_subject(question, label):
        raise Gap("Запрошен другой показатель. Уточните строку для нового расчёта", "missing")
