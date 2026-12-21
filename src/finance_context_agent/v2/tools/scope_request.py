"""Constraints independently evidenced by the analyst's fragment in scope mode."""

import re
from itertools import pairwise
from typing import NamedTuple

from .data_contract import Gap, norm
from .period_scope import matches_period, split_restrictions
from .question_scope import (
    _MODIFIER,
    _MONEY_OUTPUT,
    _PERIOD,
    _operator_span,
    money_request,
    without_titles,
)

_PHASE = r"прогноз\w*|факт(?:ическ\w*|а)?|forecast|actual"
_FULL_HORIZON = r"(?:(?:весь|полный) горизонт|горизонт (?:целиком|полностью))"
_ALL = re.compile(
    rf"\b(?:{_FULL_HORIZON}|вс(?:е|ех|ем|еми)\s+(?:имеющ\w* |доступн\w* |представленн\w* )?"
    rf"(?:(?:{_PHASE})\s+)?(?:год\w*|лет|период\w*)(?:\s+(?:прогноза|факта))?|"
    r"(?:весь|всю|всем|всего|всей|целый)\s+"
    r"(?:период\w*|горизонт\w*|модел\w*|(?:годов\w* )?ряд\w*)|"
    rf"кажд\w*\s+(?:(?:{_PHASE})\s+)?(?:год\w*|период\w*)|"
    r"(?:all|every|each)\s+(?:(?:available|model|the|reported|actual|forecast)\s+)*(?:years?|periods?)|"
    r"(?:full|whole|entire)\s+(?:period|horizon|(?:(?:annual|yearly) )?series|timeline|model))\b"
)


_ANNUAL_SERIES = re.compile(r"\b(?:годов(?:ой|ого|ом) ряд[ае]?|(?:annual|yearly) series)\b")
_WINDOW = r"выборк\w*|отбор\w*|фильтр\w*|окн\w*|набор\w*"
_WINDOW_EN = r"selection|filter|window|range|set"
SAME_WINDOW = re.compile(
    rf"\b(?:текущ\w* (?:{_WINDOW})|(?:current|this) (?:{_WINDOW_EN})|"
    rf"(?:эт\w*(?: же)?|прежн\w*|выбранн\w*|оставш\w*|(?:т[еоау]|тех|том|тем|тот|той) же) "
    rf"(?:год\w*|лет|период\w*|{_WINDOW})|"
    rf"(?:same|those|these|remaining|selected) (?:\w+ )?"
    rf"(?:years?|periods?|{_WINDOW_EN}|months?|quarters?))\b"
)
# A source qualifier can travel without the previous calendar. Bare
# continuations ("то же, но с ...") still refer to the original selection.
_SAME_RU = r"(?:т[еоау]|тех|том|тот|той|тому|теми?|того|эт\w*) же"
_SOURCE_LINK = re.compile(
    rf"\b(?:{_SAME_RU}|same)\s+(?:отчет\w*|источник\w*|лист\w*|валют\w*|сценари\w*|"
    r"периметр\w*|масштаб\w*|единиц\w*|report|source|sheet|currency|scenario|perimeter|scale|units?)\b"
)
# A hyphenated word in a workbook label is a single token, even without quotes.
SAME_REFERENCE = re.compile(
    rf"{SAME_WINDOW.pattern}|(?<![\w\u2010\u2011-])(?:{_SAME_RU}|оставш\w*|same)(?![\w\u2010\u2011-])"
)


def linked_dimension(text):
    if _SOURCE_LINK.search(text) and not SAME_WINDOW.search(text):
        return "source"
    return "calendar" if SAME_REFERENCE.search(text) else None


RESTORE_POINT = re.compile(
    r"\b(?:верни(?:те)?|(?:восстанови(?:те)?|restore)(?=\s+\d{4})|"
    r"(?:добавь|включи)(?:те)? обратно|bring)\b"
)
RESTORE_WINDOW = re.compile(
    r"\b(?:отмен\w*|сним\w*|убер\w*)\s+(?:(?:последн|текущ)\w*\s+)?"
    r"(?:отбор\w*|фильтр\w*|исключени\w*)"
    rf"|\b(?:верн|возвраща|восстанов|восстанавлива)\w*\s+{_FULL_HORIZON}\b"
    r"|\b(?:верн\w*|восстанов\w*)\s+(?:все\s+|исходн\w*\s+|прежн\w*\s+)?"
    r"(?:год\w*|период\w*|выборк\w*|как было)"
    r"|\b(?:undo|restore|(?:remove|cancel|clear) (?:the )?(?:current )?"
    r"(?:filter|selection|exclusion))\b"
)


def annual_series(text):
    return bool(_ANNUAL_SERIES.search(text))


def undated_annual_series(question):
    text = without_titles(question)
    return annual_series(text) and not re.search(
        rf"{_PERIOD}|\b(?:лет|год[ауые]?|годах|years?|перв\w*|последн\w*|first|last)\b", text
    )


def requests_horizon(question):
    """The entire requested set may itself be a selection."""
    text = without_titles(question)
    complete = re.search(rf"\b(?:полн(?:ый|ого|ом)|complete) {_ANNUAL_SERIES.pattern}", text)
    if complete and undated_annual_series(question):
        return True
    return any(
        _ALL.search(sentence) and not requests_matches(sentence)
        for sentence in re.split(r"[.!?;]", text)
    )


def all_years(question):
    """Only an explicit full horizon can replace a previously selected window."""
    text = without_titles(question)
    if SAME_WINDOW.search(text) and not RESTORE_WINDOW.search(text):
        return False
    return requests_horizon(question)


def year_horizon(question):
    """'Every year' requires annual points. 'Every period' need not be annual."""
    return annual_values(question) or any(
        re.search(r"\b(?:год\w*|лет|years?)\b", match[0])
        for match in _ALL.finditer(without_titles(question))
    )


def horizon_phase(question):
    phases = {
        "forecast" if word.startswith(("прогноз", "forecast")) else "actual"
        for match in _ALL.finditer(without_titles(question))
        for word in re.findall(rf"\b(?:{_PHASE})\b", match[0])
    }
    return phases.pop() if len(phases) == 1 else None


def annual_values(question):
    return bool(
        re.search(
            r"\b(?:годов(?:ая|ые|ую|ой|ых|ого|ым|ом)|annual|yearly)\b", without_titles(question)
        )
    )


_SERIES = re.compile(r"\b(?:ряд|таблиц[ау]|по годам|series|table|year by year)\b")


def horizon_description(key):
    """Recognise an entire descriptor. A qualifier may itself name a restriction."""
    text = norm(key)
    return bool(
        _ALL.fullmatch(text)
        or _ANNUAL_SERIES.fullmatch(text)
        or text in {"год", "годы", "годовой", "по годам", "year", "years", "annual", "yearly"}
    )


_VALUE_QUESTION = re.compile(
    r"\b(?:каков[аоы]?|как(?:ая|ое|ой|ие)|сколько(?: состав\w*)?|"
    r"what(?: is| was| are| were)?|how much)\b"
)
_DISPLAY = re.compile(
    r"\b(?:покажи\w*|выведи\w*|перечисли\w*|дай\w*|нуж[ен]\w*|представь\w*|show|display|list|give|return)\b"
)
_OVER = re.compile(
    r"\b(?:из|за|по|в|на|среди|для|in|for|of|from|over|across|within)\s+"
    r"(?:the\s+)?(?:(?:весь|всю|entire|whole|full)\s+)?$"
)

# Accept only a display instruction referring to the same result. An extra
# condition, named measure or period is a separate obligation.
_TIE_CONDITION = re.compile(
    r"если (?:(?:сумм\w*|значени\w*|результат\w*|он[аио]?) )?(?:повторя\w*|повторит\w*|совпад\w*)"
    r"|при (?:совпадении|равенстве)(?: значений| сумм)?"
    r"|if (?:(?:(?:the )?(?:amount|value|result|it) )?(?:is )?(?:tied|repeats)"
    r"|there (?:is a tie|are ties))|in case of (?:a tie|ties)"
)
_LIST_MATCHES = re.compile(
    r"\b(?:покажи\w*|выведи\w*|укажи\w*|перечисли\w*|назови\w*|show|display|list|give|return)"
    r"\s+(?:все|оба|all|both)(?:\s+(?:такие|эти|совпавшие|matching|tied|the))?\s+"
    r"(?:годы|периоды|совпадения|years|periods|matches|ties)\b"
)


def requests_matches(clause):
    """A result annotation, with no independent measure, calendar or operation."""
    text = norm(clause).strip(" .?!;")
    listing = _LIST_MATCHES.search(text)
    if not listing:
        return False
    condition = (text[: listing.start()] + text[listing.end() :]).strip(" ,—-")
    if condition:
        return bool(_TIE_CONDITION.fullmatch(condition))
    return bool(re.search(r"совпадения|совпавшие|matching|matches|tied|ties", text))


def requests_series(question, *, duration=False, mentions=None):
    """An explicit display is a second deliverable. 'Across the series' is a scope."""
    text = question
    if mentions is None:
        text, _ = split_restrictions(without_titles(question))
        mentions = signed_mentions(text, operation_spans(text))
    for sentence in re.finditer(r"[^.!?;]+", text):
        if requests_matches(sentence[0]):
            continue
        cuts = [
            sentence.start(),
            *(m.end() for m in _SERIES_BREAK.finditer(text, *sentence.span())),
            sentence.end(),
        ]
        for start, end in pairwise(cuts):
            if (
                _DISPLAY.search(text, start, end)
                and (
                    duration
                    or requests_horizon(text[start:end])
                    or len(set(re.findall(_PERIOD, sentence[0]))) > 1
                )
                and not any(start <= m.start < end for m in mentions)
            ):
                return True
    for hit in _SERIES.finditer(text):
        prefix = re.split(r"[.!?;,]", text[: hit.start()])[-1]
        if _OVER.search(prefix):
            continue
        if _DISPLAY.search(prefix) or not prefix.strip() or re.search(r"\b(?:и|and)\s+$", prefix):
            return True
    return False


# A known concept can veto a different measure even when no matching row was
# published. It cannot establish which of several sources is the right one.
_CASH = r"(?:денежн(?:ые|ых|ыми) средств(?:а|ах|ами)?|деньги|денег|дс)"
_CASH_EN = r"cash(?![ -]?flows?\b)"
_CASH_NOUN = re.compile(rf"\b(?:{_CASH}|{_CASH_EN})\b")
_CASH_POINT = rf"(?:остат(?:ок|ки|ка|ков) )?{_CASH}(?: было)? на"
_CONCEPTS = (
    (r"выручк(?:а|и|у|е|ой|ою)", r"revenues?", r"sales", r"продаж[аи]?"),
    (r"ebitda", r"ебитда"),
    (r"прибыл(?:ь|и|ью)", r"profits?"),
    (r"чист(?:ый|ого|ому|ым|ом) долг(?:а|у|ом|е)?", r"net debt"),
    (r"долг(?:а|у|ом|е)?", r"debt"),
    (r"расход(?:ы|ов|ам|ами|ах)", r"expenses?"),
    (r"капвложени[яй]", r"капзатрат[ыа]?", r"capex"),
    # The time boundary is part of a balance's identity. "Cash flow" and
    # balances of other assets cannot be admitted through a search alias.
    (rf"{_CASH_POINT} начало(?: периода)?", r"cash bop", r"opening cash(?: balance)?"),
    (rf"{_CASH_POINT} конец(?: периода)?", r"cash eop", r"closing cash(?: balance)?"),
    (rf"{_CASH} и (?:их )?эквивалент\w*", r"cash and (?:cash )?equivalents"),
    (_CASH, _CASH_EN),
)
_CONCEPT = re.compile(
    r"\b(?:"
    + "|".join(f"(?P<c{i}>{'|'.join(words)})" for i, words in enumerate(_CONCEPTS))
    + r")\b"
)


def uses_synonym(text, noun):
    """Distinguish a name substitution from an inflection of the same word."""
    words = _CONCEPTS[noun.lastindex - 1]
    form = next(p for p in words if re.fullmatch(p, noun[0]))
    return any(
        m.lastgroup == noun.lastgroup and not re.fullmatch(form, m[0])
        for m in _CONCEPT.finditer(text)
    )


def _concepts(text):
    return {m.lastgroup for m in _CONCEPT.finditer(text)}


_ADJECTIVE_END = re.compile(r"(?<=[а-я]{3})(?:ая|ой|ую|ого|ый|ому|ым|ые|ых|им)\b")


def _canonical(text):
    text = _CONCEPT.sub(lambda m: "_" + m.lastgroup, text)
    return _ADJECTIVE_END.sub("", text)


def _contains(text, title):
    return bool(
        title and title in text and re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", text)
    )


def named_subject(question, label):
    """Match a full label. A component of a derived measure is not its name."""
    return _contains(_canonical(without_titles(question)), _canonical(norm(label)))


def _measure_head(title):
    """A named quantity may carry an adjective or a checked component qualifier.

    Its occurrence as the object of another noun (e.g. a share) is insufficient.
    """
    noun = _CONCEPT.search(title)
    if not noun:
        return False
    prefix = title[: noun.start()].split()
    suffix = title[noun.end() :].strip()
    return all(_ADJECTIVE_END.search(word) for word in prefix) and (
        not suffix or _MODIFIER.match(suffix) or suffix.startswith((",", "("))
    )


def check_measure(question, label, catalog=()):
    requested = _concepts(without_titles(question))
    observed = _concepts(norm(label))
    if len(requested) > 1 and not requested <= observed:
        raise Gap("Разделите расчёты по разным показателям на части поручения", "ambiguous")
    if len(requested) == 1 and requested.isdisjoint(observed):
        raise Gap("Запрошен другой показатель. Уточните строку для нового расчёта", "missing")
    # A shared noun is insufficient when the full inflected title names a
    # different published row. Keep literal and synonymous matches eligible.
    if len(requested) == 1:
        text, selected = _canonical(without_titles(question)), _canonical(norm(label))
        matched = _contains(text, selected)
        # A restricted balance is a different amount. An adjective or a
        # parenthesis on a cash row is not evidence for the total balance.
        if not matched and (_CASH_NOUN.search(norm(label)) or not _measure_head(norm(label))):
            raise Gap("Подтвердите строку запрошенного показателя", "ambiguous")
        for row in catalog:
            title = norm(row.get("label"))
            if (
                row.get("kind") != "abstract"
                and not row.get("hidden")
                and row.get("disposition") != "excluded"
                and _concepts(title) == requested
            ):
                other = _canonical(title)
                if (
                    other != selected
                    and _contains(text, other)
                    and (not matched or _contains(other, selected))
                ):
                    raise Gap("В вопросе указана другая строка каталога", "missing")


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
_POINT_FRAME = re.compile(r"\b(?:где|какой|теперь|год|where|what|is|the|now)\b")


def extremum_remainder(text):
    return _POINT_FRAME.sub(" ", _OP["min"].sub(" ", _OP["max"].sub(" ", text)))


def independent_point(text, label, year):
    """A date attached to a different instruction cannot narrow the extremum."""
    prefix, _, suffix = text.partition(year)
    qualifier = _OVER.search(prefix)
    if not qualifier:
        return False
    body = prefix[: qualifier.start()] + " " + suffix
    body = re.sub(r"\b(?:только|only)\b", " ", _DISPLAY.sub(" ", _VALUE_QUESTION.sub(" ", body)))
    # Strip question words before normalizing adjective endings in the label.
    body = _canonical(body).replace(_canonical(norm(label)), " ", 1)
    return not extremum_remainder(body).strip(' .,!?«»"')


_DIFFERENCE = re.compile(r"\b(?:разниц\w*|difference)\b")
_FROM = re.compile(r"\b(?:из|from)\b")
_SUBTRACT = re.compile(r"\b(?:вычти\w*|вычесть|отними\w*|subtract\w*|deduct\w*)\b")
_MINUS = re.compile(r"\b(?:минус|minus|вычти\w*|вычесть|отними\w*)\b|−|\s-\s")
_TO = re.compile(r"\b(?:по|к|до|to|through)\b")
_BASE = re.compile(
    r"\b(?:к|относительно|по сравнению с|против|relative to|compared (?:to|with)|vs|versus)\b"
)


# A display instruction about rounding does not reverse the action or its inputs.
NEGATION = re.compile(r"\b(?:не|not|don['’]t|never)\b(?!\s+(?:округл\w*|round\w*)\b)")
_CLAUSE_BREAK = re.compile(r"[,!?;]|\.(?!\w)|\b(?:а|but)\b")
_JOIN = re.compile(r"\b(?:и|and)\b")
_SERIES_BREAK = re.compile(rf",|{_JOIN.pattern}")
_WHOLE_SET = re.compile(r"\b(?:всего|всех)\b")
_PERIOD_CHOICE = re.compile(
    r"\b(?:когда|где|(?:в|за) как(?:ой|ом|ие) (?:год[уы]?|период\w*|квартал\w*|месяц\w*)|"
    r"(?:год|период|квартал|месяц),?\s+в котором|"
    r"when|(?:in )?which (?:year|period|quarter|month)s?(?!\s+to\b))\b"
)
_LEFT = re.compile(r"\b(?:уменьшаем\w*|minuend)\b")
_RIGHT = re.compile(r"\b(?:вычитаем\w*|subtrahend)\b")
_LEVEL = re.compile(
    r"\b(?:был[аои]?|будет|будут|когда|где|в каком(?: году)?|значение|показатель|она?|оно)\s*$"
)
_CHANGE_VERB = re.compile(
    r"\b(?:изменени[еяю]|измени(?:л[аои]?|т)(?:ся|сь)|вырос(?:л[аои])?|"
    r"снизил[аои]?сь|снизился|упал[аои]?|(?:how )?did|changed?|grow|grew|fall|fell|"
    r"increased?|decreased?)\b"
)


class Mention(NamedTuple):
    operation: str
    start: int
    end: int
    negation: tuple[int, int] | None = None
    subject_start: int | None = None


def _comparative_extrema(text, left, right, quantifiers):
    """A strict comparison to the whole set orders levels, not changes or thresholds."""
    for quantifier in quantifiers:
        if not left <= quantifier.start() < right:
            continue
        span = _operator_span(text[left : quantifier.start()])
        if not span or span[1] not in {"lt", "gt"}:
            continue
        start, direction = span
        # Only a state or a bare subject can order the published values.
        # An intervening predicate may instead order changes or deviations.
        head = text[left : left + start].rstrip()
        if (
            head
            and not _LEVEL.search(head)
            and not any(m.end() == len(head) for m in _CONCEPT.finditer(head))
        ):
            continue
        # A following noun or amount is an operand ("ниже всех затрат").
        # Only the end of the phrase or a calendar can close the comparison.
        tail = text[quantifier.end() : right].lstrip()
        if tail and tail[0] not in ".,;!?" and not _JOIN.match(tail):
            window = re.sub(r"^(?:за|с|в|по|среди|из)\s+", "", tail)
            if not (
                re.match(_PERIOD, window)
                or _ALL.match(window)
                or SAME_WINDOW.match(window)
                or _PERIOD_CHOICE.fullmatch(tail.strip(" ,.?!"))
            ):
                continue
        yield Mention(
            "min" if direction == "lt" else "max",
            left + start,
            quantifier.end(),
            subject_start=left,
        )


def operation_spans(text):
    """Resolve implied actions within their own clause, before any planner split."""
    masked = _MONEY_OUTPUT.sub(lambda m: m[0].replace(".", " "), text)
    result = []
    for sentence in re.finditer(r"[^.!?;]+", masked):
        start, end = sentence.span()
        explicit = [
            Mention(op, *m.span()) for op, p in _OP.items() for m in p.finditer(text, start, end)
        ]
        for m in re.compile(r"\b(?:экстремум(?:ы|ов|ам|ами|ах)|extrema)\b").finditer(
            text, start, end
        ):
            explicit.extend(Mention(op, *m.span()) for op in ("min", "max"))
        changes = list(_CHANGE_VERB.finditer(text, start, end))
        differences = list(_DIFFERENCE.finditer(text, start, end))
        quantifiers = list(_WHOLE_SET.finditer(text, start, end))
        # Split only between action markers. A link between dates can join
        # the operands of a single percentage difference.
        anchors = sorted(
            [(m.start, m.end) for m in explicit]
            + [m.span() for m in changes + differences + quantifiers]
            + [m.span() for m in _DISPLAY.finditer(text, start, end)]
        )
        cuts = [
            link.end()
            for (_, a), (b, _) in pairwise(anchors)
            for link in _SERIES_BREAK.finditer(text, a, b)
            if not re.match(rf"\s*{_PERIOD}", text[link.end() : b])
        ]
        for left, right in pairwise([start, *cuts, end]):
            local = [m for m in explicit if left <= m.start < right]
            if not any(m.operation == "pct_change" for m in local):
                local.extend(
                    Mention("sub", *m.span()) for m in differences if left <= m.start() < right
                )
            verbs = [m for m in changes if left <= m.start() < right]
            clause = text[left:right]
            if not verbs and not re.search(r"\bна\s+[+-]?(?!\d{4}\b)\d|\d\s*%", clause):
                local.extend(_comparative_extrema(text, left, right, quantifiers))
            if not local:
                if money_request(clause, scoped=True) and len(re.findall(_PERIOD, clause)) == 2:
                    local.extend(
                        Mention("sub", *m.span()) for m in verbs if m[0] not in {"did", "how did"}
                    )
                a, b = _LEFT.search(text, left, right), _RIGHT.search(text, left, right)
                if a and b:
                    local.append(Mention("sub", min(a.start(), b.start()), max(a.end(), b.end())))
            result.extend(local)
    return result


def signed_mentions(text, mentions):
    """Bind polarity before looking at a quote, which may omit the negation."""
    if not mentions:
        return []
    result = []
    boundaries = [0, *(m.end() for m in _CLAUSE_BREAK.finditer(text)), len(text)]
    for start, stop in pairwise(boundaries):
        local = [m for m in mentions if start <= m.start < stop]
        negated = NEGATION.search(text, start, stop)
        if negated and not local:
            raise Gap("Уточните действие при отрицании", "ambiguous")
        for m in local:
            sign = negated or re.search(r"\b(?:вместо|rather than)\s+$", text[: m.start])
            result.append(m._replace(negation=sign.span() if sign else None))
    found = {m.operation for m in result if not m.negation}
    negative = {m.operation for m in result if m.negation}
    if negative and (not found or negative & found):
        raise Gap("Уточните требуемую операцию", "ambiguous")
    return sorted(result, key=lambda m: m.start)


def distinct_requests(text, mentions):
    last = {}
    for m in mentions:
        if m.negation:
            continue
        if m.operation in last and any(
            p.search(text, last[m.operation], m.start) for p in (_CLAUSE_BREAK, _JOIN)
        ):
            return False
        last[m.operation] = m.end
    return True


def operations(question, *, distinct=False):
    """Only explicit operations are binding. 'Change' alone leaves its unit open."""
    text, _ = split_restrictions(without_titles(question))
    mentions = signed_mentions(text, operation_spans(text))
    if distinct and not distinct_requests(text, mentions):
        raise Gap("Укажите отдельную часть ответа для каждого расчёта", "ambiguous")
    return {m.operation for m in mentions if not m.negation}


def check_distinct_requests(question):
    """Repeated actions in separate clauses need separately scoped proofs."""
    operations(question, distinct=True)


def operand_periods(question, op, *, explicit=False):
    """Resolve the two lexical roles before looking at any retrieved cells."""
    text = without_titles(question)
    periods = list(re.finditer(_PERIOD, text))
    if not periods:
        if explicit or op in operations(question):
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
    return expected


def ordered_roles(question, op, citations):
    """Bind lexical order to source roles, separately from the time sort of a read."""
    expected = operand_periods(question, op)
    if not expected:
        return []
    if not all(matches_period(k, c) for k, c in zip(expected, citations, strict=True)):
        raise Gap("Порядок входов не соответствует указанным периодам")
    return expected
