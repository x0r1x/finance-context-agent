"""Bind ordered calendar operations to the user's actual words."""

import calendar as civil
import re
from datetime import date

from .data_contract import Gap, make_ref, norm
from .period_scope import canonical_dates, matches_period, split_restrictions, verified_bases
from .question_scope import _PERIOD, display_precision, without_titles
from .scope_request import NEGATION, annual_series, horizon_phase, operations, requests_horizon

_DROP = (
    r"исключ(?:и(?:в|ть|те)?|ая)|уб(?:ери\w*|рав|рать)|пропуст\w*|отброс\w*|"
    r"откин\w*|выкин\w*|выброс\w*|исключены|"
    r"exclud(?:e|ed|ing)|omit(?:ted|ting)?|skip(?:ped|ping)?|remov(?:e|ed|ing)|drop(?:ped|ping)?"
)
_RETAIN = r"остав(?:ь(?:те)?|ив|ить|ля\w*)|возьми\w*|выбер\w*|только|keep|only|take|retain"
_ACTION = (
    rf"\b(?:(?P<exclude>без(?: учета)?|кроме|за исключением|except(?: for)?|without|{_DROP})|"
    rf"(?P<keep>{_RETAIN}))\b"
)
_PREFIX = (
    _ACTION + r"\s+(?:(?:only|только|just)\s+)?(?:(?:the|из расчета|из выборки|из ряда|за)\s+)?"
)
_BEFORE = re.compile(_PREFIX + "$")
_AFTER = re.compile(r"^\s*(?:[,–—-]\s*)?(?:(?:пожалуйста|please)\s*,?\s*)?" + _ACTION)
_WITHIN = re.compile(
    r"\b(?:покажи(?:те)?|выведи(?:те)?|за|для|по|среди|в|на|show|for|in|during|over|among)"
    r"(?: the)?\s+$"
)
_CUE = re.compile(_ACTION)
_CLAUSE = re.compile(r"[,.!?;]|\b(?:и|но|and|but)\b")
_PHASE = r"прогноз\w*|факт(?:ическ\w*)?|forecast|actual"
_COUNTS = {
    word: n
    for n, words in enumerate(
        (
            "один одного одном one",
            "два две двух two",
            "три трех three",
            "четыре четырех four",
            "пять пяти five",
            "шесть шести six",
            "семь семи seven",
            "восемь восьми eight",
            "девять девяти nine",
            "десять десяти ten",
            "одиннадцать одиннадцати eleven",
            "двенадцать двенадцати twelve",
        ),
        1,
    )
    for word in words.split()
}
_COUNT = r"\d+|" + "|".join(_COUNTS)
_EDGE = r"перв(?:ый|ые|ых|ого|ом|ую|ая|ой|ым|ыми)|последн\w*|first|last"
_UNIT = (
    r"лет|год(?:а|ы|у|ов|ах|ом)?|квартал\w*|месяц\w*|период\w*|years?|quarters?|months?|periods?|"
    r"прогноз(?:а|ов)?|forecasts?|гг?|yrs?"
)
# A position near a time unit is an obligation even if the narrower grammar
# below cannot bind a number, or a planner never received a parameter ref.
_POSITION = re.compile(
    rf"\b(?:{_EDGE}|половин\w*|half)\b"
    rf"(?=(?:[\s\-–—/]+\w+(?:[.,]\s*\d+)?){{0,5}}\s+(?:{_UNIT}|кв|мес|qtrs?)\b)"
    rf"|\b(?:{_EDGE})\b(?=\s+(?:{_COUNT})\b)"
    rf"|\b(?:втор\w*|трет\w*|четверт\w*|second|third|fourth)\s+(?:(?:{_PHASE})\s+)?(?:{_UNIT})\b"
)
_MORE = re.compile(rf"\b(?:и|а также|или|and|or|plus)\s+(?:the )?(?:{_EDGE})\b")
_ROW_TITLE = re.compile(
    r"""\b(?:показател\w*|ряд\w*|строк\w*|row|measure|series|metric)\s+[«"“']([^»"”']+)[»"”']"""
)
_ORDINAL = re.compile(
    rf"(?P<quote>\b(?:(?P<before>{_COUNT})\s+)?(?P<edge>{_EDGE})\s+"
    rf"(?:(?P<after>{_COUNT})\s+)?"
    rf"(?:(?P<phase>{_PHASE})\s+)?"
    rf"(?P<unit>{_UNIT})"
    r"(?:\s+(?:of (?:the )?)?(?P<trailing>прогноза|факта|forecast|actuals?))?\b)"
)
_SINGULAR = re.compile(
    r"год[ау]?|квартал[ае]?|месяц[ае]?|период[ае]?|прогноза?|year|quarter|month|period|forecast"
)
_EXTRA = re.compile(
    rf"\b(?!\d{{4}}\b)(?:{_COUNT}|или|либо|or|несколько|примерно|около|более|менее|about|around|several|"
    r"least|most|двадцать|тридцать|twenty|thirty)(?:\s+(?:и|and|из|of|of the))?[\s\-–—/,.]+$"
)
# A unit between two period names does not release the second from the
# governing action. Share the separator with lists and input/output bans.
_LIST_LINK = rf"(?:\s+(?:{_UNIT})\b)?(?:\s*,\s*|\s+(?:и|and)\s+)"
_PERIOD_LINK = rf"(?:{_LIST_LINK}|\s*(?:[–—-]|по|to|through)\s*)"
_EXPLICIT = re.compile(rf"{_PREFIX}(?P<quote>{_PERIOD}(?:{_PERIOD_LINK}{_PERIOD})*)")
_PHASE_ONLY = re.compile(rf"{_PREFIX}(?P<phase>{_PHASE})\b")
_YEAR = r"\b(?:19|20)\d{2}\b(?!-\d{2}\b)"
_LIST = re.compile(rf"(?P<quote>{_PERIOD}(?:{_LIST_LINK}{_PERIOD})+)")
_RANGE = re.compile(
    rf"(?P<quote>({_YEAR})(?:\s+год[ауе]?)?\s*(?:[–—-]|по|до|to|through)\s*({_YEAR}))"
)
_Q = r"(?:\d{4}\s*[-/]?\s*)?[qк][1-4](?:\s+\d{4})?"
_QUARTER_RANGE = re.compile(rf"\b{_Q}\s*(?:[–—-]|по|до|to|through)\s*{_Q}\b")
_NEGATED = re.compile(NEGATION.pattern + r"(?:\s+\w+){0,3}\s+$")
_NEGATED_AFTER = re.compile(r"\s*[,–—-]?\s*" + NEGATION.pattern + r"\s+")
_WINDOW = re.compile(
    r"\s+(?:внутри окна|в (?:выборке|окне)|из выборки|(?:in|within) the (?:window|selection))\b\s*"
)
_MODEL = re.compile(r"\s+(?:всей модели|(?:of|in) the (?:whole |entire )?model)\b\s*")


def _count(match):
    token = match["before"] or match["after"]
    if not token:
        if not _SINGULAR.fullmatch(match["unit"]) or match["edge"].endswith(
            ("ые", "ие", "ых", "их", "ыми", "ими")
        ):
            raise Gap("Уточните число групп для отбора", "ambiguous")
        return 1
    if token.isdecimal():
        if len(token) > 2 or not 1 <= int(token) <= 32:
            raise Gap("Допустимо от 1 до 32 групп", "invalid")
        return int(token)
    return _COUNTS[token]


def _suffix(tail):
    suffix = _AFTER.match(tail)
    if suffix and re.match(
        rf"\s+(?:the )?(?:(?:{_COUNT})\s+)?(?:{_PERIOD}|{_PHASE}|{_EDGE})", tail[suffix.end() :]
    ):
        return None  # e.g. "keep the last three years, exclude 2024"
    return suffix


def _ordinal_action(text, match, tail):
    """Anchor the action to this group. A count by itself proves neither polarity."""
    head = text[: match.start()]
    prefix = _BEFORE.search(head)
    suffix = _suffix(tail)
    within = _WITHIN.search(head)
    if not prefix and within:
        # A temporal preposition may follow the object of an explicit
        # instruction ("exclude observations for ..."). Stay in this clause.
        clause = _CLAUSE.split(head[: within.start()])[-1].strip()
        for cue in _CUE.finditer(clause):
            bridge = clause[cue.end() :].strip()
            if _ORDINAL.search(bridge) or re.search(_PERIOD, bridge):
                continue
            # A modifier inside a measure ("EBITDA without subsidies") is
            # distinct from an exclusion governing the period phrase.
            if (
                cue[0] in {"без", "without", "кроме", "except"}
                and cue.start()
                and not re.match(
                    r"(?:данн\w*|значени\w*|наблюдени\w*|data|values?|observations?)\b", bridge
                )
            ):
                continue
            prefix = cue
            break
    actions = {"exclude" if m["exclude"] else "keep" for m in (prefix, suffix) if m}
    if not actions and within:
        return "keep"
    return actions.pop() if len(actions) == 1 else None


def selection_source(question):
    """A phase in an ordinal describes its group, not all source observations."""
    text = norm(question)
    titles = [m.span(1) for m in _ROW_TITLE.finditer(text)]
    return _ORDINAL.sub(lambda m: m[0] if any(a <= m.start() < b for a, b in titles) else " ", text)


def selection_subject(question):
    """'Keep forecast' names a filter. A quoted row title remains a subject."""
    return _PHASE_ONLY.sub(" ", selection_source(question))


def _ordinals(text):
    """Bind whole phrases. Never promote a partial match to a default of one."""
    text = _ROW_TITLE.sub(lambda m: " " * len(m[0]), text)
    matches = {m.start("edge"): m for m in _ORDINAL.finditer(text)}
    cues = {cue.start() for cue in _POSITION.finditer(text)}
    cues.update(m.start(1) for m in re.finditer(rf"\b(?:{_COUNT})\s+({_EDGE})\b", text))
    if cues - matches.keys():
        raise Gap("Уточните число, фазу и единицу отбора периодов", "ambiguous")
    if matches and _MORE.search(text):
        raise Gap("Укажите полный список периодов для нескольких границ", "ambiguous")
    for match in matches.values():
        head, tail = text[: match.start()], text[match.end() :]
        origin = {}
        if anchor := _MODEL.match(tail) or _WINDOW.match(tail):
            origin = {"origin": "calendar" if anchor.re is _MODEL else "selection"}
            tail = " " + tail[anchor.end() :]
        if _NEGATED.search(head) or _NEGATED_AFTER.match(tail):
            raise Gap("Уточните, какие периоды оставить при отрицании", "ambiguous")
        if (
            match["before"]
            and match["after"]
            or _EXTRA.search(head)
            or re.match(rf"[\s,(–—-]+(?:или|либо|or|(?!(?:\d{{4}})\b)(?:{_COUNT}))\b", tail)
            or re.match(
                r"\s+(?:(?:по|из|среди|для|in|of|among)\s+(?:the )?)?"
                r"(?:прогноз\w*|факт\w*|forecasts?|actuals?)\b",
                tail,
            )
            or match["phase"]
            and match["trailing"]
            or _WINDOW.match(tail)
            or _MODEL.match(tail)
        ):
            raise Gap("Уточните количество и условие отбора периодов", "ambiguous")
        unit = match["unit"]
        by = "year"
        if unit.startswith(("квартал", "quarter")):
            by = "quarter"
        elif unit.startswith(("месяц", "month")):
            by = "month"
        forecast = unit.startswith(("прогноз", "forecast"))
        annual = forecast or unit.startswith(("период", "period"))
        yield (
            match.start(),
            {
                **origin,
                **({"annual_only": True} if annual else {}),
                "quote": match["quote"],
                "value": _count(match),
                "unit": by,
                "position": "first" if match["edge"].startswith(("перв", "first")) else "last",
                "phase": "forecast" if forecast else _phase(match["phase"] or match["trailing"]),
                "action": _ordinal_action(text, match, tail),
            },
        )


# A recurring subperiod or an unbound duration is not the published horizon.
# Reject unsupported windows before a read or use of a saved selection.
_SUBPERIOD = re.compile(
    r"\b(?:[qкh]\s*[1-4]|[1-4][qкh]|кв|квартал\w*|мес(?:яц\w*)?|полугод\w*|"
    r"quarters?|months?|half[ -]year|"
    r"(?:январ|феврал|апрел|ию[нл]|сентябр|октябр|ноябр|декабр)(?:[ьяею]|ем)|"
    r"(?:март|август)(?:[аеу]|ом)?|ма[йяею]|янв|февр?|мар|апр|авг|сент?|окт|ноя|дек|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may(?! (?:i|we|you)\b)|"
    r"june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
)
_UNBOUND_COUNT = re.compile(
    rf"\b(?:{_COUNT}|(?:[а-я]+надцат|двадцат|тридцат)[ьи]|"
    r"(?:thir|four|fif|six|seven|eigh|nine)teen|twenty|thirty)\b"
)
_SHORT_DATE = re.compile(
    r"\b(?:fy\s*|(?:с|по|до|from|to|through) +)['’]?\d{2}\b|"
    r"(?<!\d)\d{1,2}[./-]\d{1,2}(?!\d)"
)
_YEARS = re.compile(
    rf"\b(?:за|из|for|over|of|during)\s+(?P<n>(?!\d{{4}}\b)(?:{_COUNT}))\s+(?:лет|года?|years?)\b"
)
_DURATION = re.compile(
    rf"(?!\d{{4}}\b){_UNBOUND_COUNT.pattern}(?:\s+\w+){{0,2}}[\s–—-]+"
    r"(?:лет|летн\w*|год(?:а|ов|ы)?|years?)\b"
)
# In a stated duration the unit may be elided in the next clause ("except
# the first"). An unbound edit must not turn into an unchanged full series.
_DETACHED_POSITION = re.compile(
    rf"\b(?:{_EDGE}|втор\w*|трет\w*|четверт\w*|пят(?:ого|ый|ом|ому)|половин\w*|"
    r"second|third|fourth|fifth|half)\b"
)
_WINDOW_EDIT = re.compile(
    rf"\b(?:{_DROP}|кроме|за исключением|except|"
    r"не учитыва\w*|не бери\w*|не используй\w*|не показыва\w*|ignore|disregard)\b"
)


def _duration(match):
    word = match["n"]
    return int(word) if word.isdecimal() and len(word) <= 2 else _COUNTS.get(word, 0)


def requested_year_count(question):
    """An unpositioned duration constrains the length, never the starting point."""
    text = _ROW_TITLE.sub(" ", without_titles(question))
    match = _YEARS.search(text)
    return _duration(match) if match else None


def unresolved_window(text):
    # After binding dates, titles and ordinal selections, a remaining count
    # may constrain the horizon regardless of word order or intervening words.
    remaining = selection_source(_ROW_TITLE.sub(" ", text))
    _, remaining = display_precision(remaining)
    if _DETACHED_POSITION.search(remaining):
        return True
    if match := _YEARS.search(remaining):
        # A duration alone cannot identify a subset, combine two constraints,
        # or override a dated, negated or filtered selection.
        if (
            not 1 <= _duration(match) <= 32
            or _NEGATED.search(remaining[: match.start()])
            or _ORDINAL.search(text)
            or _WINDOW_EDIT.search(remaining)
            or re.search(_PERIOD, remaining)
            or _PHASE_ONLY.search(remaining)
            or _BEFORE.search(remaining[: match.start()])
        ):
            return True
        remaining = remaining[: match.start()] + " " + remaining[match.end() :]
    remaining = re.sub(_PERIOD, " ", canonical_dates(remaining))
    remaining = re.sub(r"\b\d+(?:[.,]\d+)?\s*%", " ", remaining)
    return (
        _SUBPERIOD.search(remaining)
        or _UNBOUND_COUNT.search(remaining)
        or _SHORT_DATE.search(remaining)
    )


def check_selection_intent(question, *, binary=False):
    """Don't reinterpret a negated instruction as a positive phase predicate."""
    text = without_titles(question)
    if (
        requests_horizon(text) or annual_series(text) or _DURATION.search(selection_source(text))
    ) and unresolved_window(text):
        raise Gap("Уточните полный перечень требуемых периодов", "ambiguous")
    if _QUARTER_RANGE.search(text):
        raise Gap("Диапазон кварталов требует явного списка всех ключей", "ambiguous")
    if any(_NEGATED.search(text[: m.start()]) for m in re.finditer(_PERIOD, text)):
        raise Gap("Уточните выбор периодов при отрицании", "ambiguous")
    for _, p in _ordinals(text):
        if not p["action"]:
            raise Gap(f"Уточните, оставить или исключить «{p['quote']}»", "ambiguous")
    if not binary:
        for m in _RANGE.finditer(text):
            if not 0 <= int(m[3]) - int(m[2]) < 32:
                raise Gap("Нужен возрастающий диапазон до 32 лет", "ambiguous")


def check_selection_coverage(question, fragments):
    """Splitting a task cannot drop a count, polarity, phase or counting origin."""
    check_selection_intent(question, binary=True)
    count = requested_year_count(question)
    places, _ = display_precision(without_titles(question))
    if (count is not None or places is not None) and not any(
        requested_year_count(q) == count and display_precision(without_titles(q))[0] == places
        for q in fragments
    ):
        raise Gap("Сохраните число лет и точность в одной части поручения", "ambiguous")
    original = [p for _, p in _ordinals(without_titles(question))]
    parts = [p for q in fragments for _, p in _ordinals(without_titles(q))]
    # A filter-only clause is not an independent request. Splitting it off
    # would count on a different calendar even with the same ordinal text.
    separated = original and any(
        _PHASE_ONLY.search(without_titles(q))
        and not operations(q)
        and not any(_ordinals(without_titles(q)))
        for q in fragments
    )
    if original != parts or separated:
        raise Gap("Сохраните условие отбора целиком в одной части поручения", "ambiguous")


def _same_rule(param, previous):
    # The quote proves provenance. Rewording or changing the counting origin
    # cannot authorize a second reduction of the previously selected set.
    fields = ("unit", "action", "position", "value", "phase")
    for prior in previous:
        if all(param.get(k) == prior.get(k) for k in fields):
            if param.get("origin") and param["origin"] != prior.get("origin"):
                raise Gap("Изменено начало отсчёта. Уточните исходную выборку", "ambiguous")
            return True
    return False


def _phase(word):
    if not word:
        return None
    return "forecast" if word.startswith(("прогноз", "forecast")) else "actual"


def _ordered_conditions(text, *, include_points=False):
    """Keep occurrence offsets until every relative instruction has been ordered."""
    result = list(_ordinals(text))

    def add(match, param):
        start = match.start("quote")
        if not _NEGATED.search(text[:start]):
            result.append((start, param))

    explicit = list(_EXPLICIT.finditer(text))
    for match in explicit:
        if include_points and _NEGATED.search(text[: match.start()]):
            raise Gap("Уточните действие при отрицании", "ambiguous")
        if _QUARTER_RANGE.search(match["quote"]):
            continue
        keys = re.findall(_PERIOD, match["quote"])
        if re.search(r"[–—-]|по|to|through", match["quote"]) and all(k.isdigit() for k in keys):
            if len(keys) != 2 or not 0 <= int(keys[1]) - int(keys[0]) < 32:
                if include_points:
                    raise Gap("Уточните состав диапазона и списка", "ambiguous")
                continue
            keys = [str(y) for y in range(int(keys[0]), int(keys[1]) + 1)]
        if include_points and len(keys) > 32:
            raise Gap("Уточните список периодов", "ambiguous")
        if len(keys) <= 32:
            add(
                match,
                {
                    "quote": match["quote"],
                    "value": keys,
                    "unit": "periods",
                    "action": "exclude" if match["exclude"] else "keep",
                },
            )
    # The endpoint in "2025–2030, 2028 ..." cannot start a second list.
    lists = _RANGE.sub(lambda m: " " * len(m[0]), text) if include_points else text
    for match in _LIST.finditer(lists):
        if any(m.start() <= match.start() < m.end() for m in explicit):
            continue
        add(
            match,
            {
                "quote": match["quote"],
                "unit": "periods",
                "action": "keep",
                "implicit": True,
                "value": re.findall(_PERIOD, match["quote"]),
            },
        )
    for match in _RANGE.finditer(text):
        if any(m.start() <= match.start() < m.end() for m in explicit):
            continue
        start, end = int(match[2]), int(match[3])
        if 0 <= end - start < 32:
            add(
                match,
                {
                    "quote": match["quote"],
                    "unit": "periods",
                    "action": "keep",
                    "implicit": True,
                    "value": [str(year) for year in range(start, end + 1)],
                },
            )
    for m in _PHASE_ONLY.finditer(text):
        if include_points and _NEGATED.search(text[: m.start()]):
            raise Gap("Уточните направление отбора по фазе", "ambiguous")
        result.append(
            (
                m.start(),
                {
                    "action": "exclude" if m["exclude"] else "keep",
                    "phase": _phase(m["phase"]),
                },
            )
        )
    if phase := horizon_phase(text):
        result.append((-1, {"action": "keep", "phase": phase}))
    if include_points:
        # A second mention of a range endpoint has its own role. Do not use
        # membership in the expanded range or the parameter ID as evidence.
        spans = [(i, i + len(p["quote"])) for i, p in result if "quote" in p]
        for m in re.finditer(_PERIOD, text):
            if not any(a <= m.start() < b for a, b in spans):
                result.append(
                    (
                        m.start(),
                        {
                            "quote": m[0],
                            "unit": "periods",
                            "value": [m[0]],
                            "implicit": True,
                            "action": "keep",
                        },
                    )
                )
    result.sort(key=lambda pair: pair[0])
    # The window is an input to the ordinal, even when named after it.
    for i in range(1, len(result)):
        start, before = result[i - 1]
        end, after = result[i]
        if before.get("origin") == "selection" and after.get("implicit"):
            if _WINDOW.fullmatch(text[start + len(before["quote"]) : end]):
                result[i - 1], result[i] = result[i], result[i - 1]
    return result


def _ref(p):
    return make_ref("p", "", "", p) if "quote" in p else None


def condition_parameters(conditions):
    """Use the same handles for a checked condition and its public hint."""
    return {ref: p for p in conditions if (ref := _ref(p))}


def _conditions(question, requirement=None):
    if requirement is not None:
        if "selection" in requirement.get("unresolved", ()):
            raise Gap("unresolved_selection", "ambiguous")
        return [(_ref(p), p) for p in requirement["conditions"]]
    return [(_ref(p), p) for _, p in _ordered_conditions(without_titles(question))]


_LEAVE = re.compile(r"\bleave\s+(?P<out>out\s+)?(?:(?:only|the)\s+)?$")
_UNIT_AFTER = re.compile(rf"\s+(?:{_UNIT})\b")
_UNBOUND_EXCLUSION = re.compile(
    rf"\b(?:без(?: учета)?|without|except(?: for)?)\s+"
    rf"(?:(?:данных|значени\w*|за|по|the|data|for|{_UNIT})\s+)*$"
)


def selection_evidence(text, *, hints=False):
    """Attach the whole action to each mention, retaining the existing execution order."""
    spans, missed = [], False
    for start, p in _ordered_conditions(text, include_points=True):
        if start < 0:  # A phase of the horizon is grounded by the horizon itself.
            spans.append((start, start, p))
            continue
        if "quote" not in p:
            spans.append((start, _PHASE_ONLY.match(text, start).end(), p))
            continue
        end = start + len(p["quote"])
        head, tail = text[:start], text[end:]
        if origin := _WINDOW.match(tail) or _MODEL.match(tail):
            end += len(origin[0].rstrip())
        # An optional trailing year unit is needed only to reach a verb after it.
        unit = _UNIT_AFTER.match(tail) if p["unit"] == "periods" else None
        after = end + (unit.end() if unit else 0)
        prefix = _BEFORE.search(head)
        suffix = _suffix(text[after:])
        if _NEGATED_AFTER.match(text[after:]):
            raise Gap("Уточните отбор при отрицании", "ambiguous")
        if prefix:
            start = prefix.start()
        if suffix:
            end = after + suffix.end()
        # A hint may describe an unresolved ordinal so that the agent can
        # ask what to do with it. Admission still requires an action.
        if not p["action"] and not hints:
            raise Gap("Уточните направление отбора", "ambiguous")
        if p["unit"] == "periods":
            if p.get("implicit") and _UNBOUND_EXCLUSION.search(head):
                raise Gap("Нужно подтвердить исключаемый период", "ambiguous")
            # If a connector survived the list parser, the next item could still
            # belong to the preceding exclusion. Never infer a positive selection.
            if (
                p.get("implicit")
                and spans
                and spans[-1][2]["action"] == "exclude"
                and re.search(_PERIOD_LINK + "$", head[spans[-1][1] :])
            ):
                raise Gap("Уточните состав исключаемого списка", "ambiguous")
            leave = _LEAVE.search(head)
            if leave:
                start = leave.start()
                if not leave["out"]:
                    out = re.match(r"\s+out\b", text[after:])
                    if not out:
                        raise Gap("Уточните направление отбора", "ambiguous")
                    end = after + out.end()
            if leave or suffix and suffix["exclude"]:
                if prefix and prefix["keep"] and not leave:
                    raise Gap("Противоречивые условия отбора", "ambiguous")
                missed |= p["action"] != "exclude"
                p["action"] = "exclude"
                p.pop("implicit", None)
            elif suffix and suffix["keep"] and p["action"] == "exclude":
                raise Gap("Противоречивые условия отбора", "ambiguous")
        spans.append((start, end, p))
    return spans, missed


def parameters(question: str) -> dict:
    """Hints only. An ambiguous request must never break graph preparation."""
    try:
        visible, _ = split_restrictions(_ROW_TITLE.sub(" ", without_titles(question)))
        spans, _ = selection_evidence(visible, hints=True)
        # Expose the same handles admission will check, including later edits.
        # A bare date may be an operand, not an instruction to narrow the series.
        return condition_parameters(
            p for _, _, p in spans if not (p.get("implicit") and p.get("value") == [p.get("quote")])
        )
    except Gap:
        return {}


def expected_steps(question, *, origin="calendar", requirement=None):
    """Replay an instruction on a known parent, without accepting planner defaults."""
    if requirement is None:
        check_selection_intent(question)
    steps = []
    for ref, p in _conditions(question, requirement):
        if not ref:
            rule = {"phase": p["phase"]}
        elif p["unit"] == "periods":
            rule = {"periods": ref}
        else:
            rule = {p["position"]: ref, "by": p["unit"], "from": p.get("origin", origin)}
            if p["phase"]:
                rule["where"] = {"phase": p["phase"]}
        steps.append({p["action"]: rule})
    return steps


def annual_key(key, point):
    if re.fullmatch(r"\d{4}", key):
        return key
    if "full_year" in verified_bases({"period_id": key, "timeline": point}):
        return point["end_date"][:4]
    return None


def _period_keys(calendar, keys, periods):
    if all(re.fullmatch(r"\d{4}", k) for k in periods):
        return {k: annual_key(k, calendar[k]) for k in keys}
    mapped = {k: norm(k) for k in keys}
    for key in keys:
        # A closing date can name a physical year only if this axis
        # establishes its complete interval and no other matching period.
        end = calendar[key].get("end_date")
        if end not in periods or not re.fullmatch(r"\d{4}", key):
            continue
        source = {"period_id": key, "timeline": calendar[key]}
        if "full_year" not in verified_bases(source):
            continue
        if key in periods or any(
            other != key and matches_period(end, {"period_id": other, "timeline": point})
            for other, point in calendar.items()
        ):
            raise Gap("Дата неоднозначно задаёт период", "ambiguous")
        mapped[key] = end
    return mapped


def interval(point):
    try:
        start, end = (date.fromisoformat(point[f]) for f in ("start_date", "end_date"))
    except (ValueError, KeyError, TypeError):
        raise Gap("Для отсчёта нужны подтверждённые даты календаря", "missing") from None
    if (
        start.year != end.year
        or start.day != 1
        or end.day != civil.monthrange(end.year, end.month)[1]
        or end.month - start.month not in {0, 2, 11}
        or (end.month - start.month == 2 and end.month % 3)
    ):
        raise Gap("Не подтверждены границы года, квартала или месяца")
    return start, end


def group(point, by):
    if by == "year" and point.get("ordinal_year") is not None:
        return point["ordinal_year"]
    start, end = interval(point)
    if by == "year":
        return start.year
    if by == "quarter" and (start.month - 1) // 3 == (end.month - 1) // 3:
        return start.year, (start.month - 1) // 3
    if by == "month" and start.month == end.month:
        return start.year, start.month
    raise Gap("Интервал выходит за пределы выбранной группы")


def filtered(keys, calendar, phase):
    if not phase:
        return keys
    if any(calendar[k]["phase"] not in ("forecast", "actual") for k in keys):
        raise Gap("Не подтверждена фаза одного из периодов календаря", "partial")
    return [k for k in keys if calendar[k]["phase"] == phase]


def _group_keys(pool, calendar, p):
    """Count distinct calendar groups before looking up any observation."""
    groups = {}
    for key in filtered(pool, calendar, p["phase"]):
        point = calendar[key]
        if p.get("annual_only") and point.get("ordinal_year") is None:
            start, end = interval(point)
            if start.month != 1 or end.month != 12:
                raise Gap("Уточните единицу отсчёта периодов", "ambiguous")
        groups.setdefault(group(point, p["unit"]), []).append(key)
    order = sorted(groups, reverse=p["position"] == "last")
    take = order[: p["value"]]
    if len(take) != p["value"]:
        raise Gap("В календаре недостаточно групп для отсчёта", "partial")
    return {key for g in take for key in groups[g]}


def _match(rule, action, keys, calendar, params, index):
    if "phase" in rule:
        return filtered(keys, calendar, rule["phase"]), {"action": action, **rule}
    field = next(k for k in ("periods", "first", "last") if k in rule)
    p = params.get(rule[field])
    if not p:
        raise Gap(
            f"select[{index}].{action}.{field}: неизвестная ссылка. "
            "Скопируй точный ключ из confirmed_focus.parameters, если он есть."
        )
    if p["action"] != action:
        raise Gap(
            f"select[{index}].{action}.{field}: действие не совпадает с параметром. "
            "Сверь keep и exclude с action в confirmed_focus.parameters."
        )
    if field == "periods":
        if p["unit"] != "periods":
            raise Gap("Нужен параметр со списком периодов")
        mapped = _period_keys(calendar, calendar, p["value"])
        chosen = [k for k in calendar if mapped[k] in p["value"]]
        if len(chosen) != len(p["value"]) or {mapped[k] for k in chosen} != set(p["value"]):
            raise Gap("Период не найден в календаре")
        return chosen, p
    phase = (rule.get("where") or {}).get("phase")
    if p.get("position") != field or p["unit"] != rule["by"] or p["phase"] != phase:
        raise Gap("Отсчёт, фаза или единица не соответствуют параметру")
    if p.get("origin", rule["from"]) != rule["from"] or not 1 <= p["value"] <= 32:
        raise Gap("Не подтверждены начало отсчёта или размер группы")
    pool = list(calendar) if rule["from"] == "calendar" else keys
    return _group_keys(pool, calendar, p), p


def select(parent, calendar, steps, question, *, binary=False, requirement=None):
    if requirement is None:
        check_selection_intent(question, binary=binary)
    conditions = _conditions(question, requirement)
    params = dict(conditions)
    keys = parent["selected"]
    removed = dict(parent["excluded"])
    reasons = []
    inherited = parent.get("parameters", [])
    if len(inherited) + len(steps) > 32:
        raise Gap("Слишком длинная цепочка отбора")
    supplied = {rule.get("periods") for step in steps for rule in step.values()}
    required = []
    for ref, p in conditions:
        if _same_rule(p, inherited):
            continue
        if p.get("implicit"):
            available = set(_period_keys(calendar, keys, p["value"]).values())
            if not binary and not set(p["value"]) <= available:
                raise Gap(
                    "В выборке нет всех запрошенных лет. Уточните исходную область", "ambiguous"
                )
            if ref not in supplied and (binary or available == set(p["value"])):
                continue
        required.append(p)
    for index, step in enumerate(steps):
        [(action, rule)] = step.items()
        chosen, param = _match(rule, action, keys, calendar, params, index)
        if (
            rule.get("from") == "calendar"
            and not param.get("origin")
            and any("quote" not in p for p in reasons)
        ):
            raise Gap("Нужно подтвердить отсчёт до отбора по фазе", "ambiguous")
        if action == "keep":
            unread = sorted(set(chosen) - set(keys) - set(removed))
            if unread:
                raise Gap("Не прочитаны периоды отбора: " + ", ".join(unread), "partial")
        if _same_rule(param, reasons) or _same_rule(param, inherited):
            raise Gap("Условие отбора уже применено")
        reasons.append(param)
        for key in keys:
            if (key in chosen) == (action == "exclude"):
                removed[key] = {"action": action, "rule": rule}
        keys = [k for k in keys if k not in removed]
    if reasons != required:
        if requirement and any(
            matches_period(period, {"period_id": key, "timeline": calendar[key]})
            for p in required
            if p["action"] == "exclude" and p.get("unit") == "periods"
            for period in p["value"]
            for key in keys
        ):
            raise Gap("excluded_period_used")
        # A read may itself already be exactly the requested time window.
        if len(required) != 1 or reasons or required[0]["action"] != "keep":
            raise Gap("Не выполнены условия отбора в порядке вопроса")
        p = required[0]
        if "quote" not in p:
            matches = all(calendar[k]["phase"] == p["phase"] for k in keys)
        elif p["unit"] == "periods":
            matches = set(_period_keys(calendar, keys, p["value"]).values()) == set(p["value"])
        else:
            matches = set(keys) == _group_keys(list(calendar), calendar, p)
        if not matches:
            raise Gap("Отбор по вопросу не выполнен")
    # A ban is effective even on an old scope which contains the prohibited
    # observation. Unlike a planner selection, it never needs a step or hint.
    if requirement and (banned := requirement.get("forbidden_inputs")):
        for key in keys:
            source = {"period_id": key, "timeline": calendar[key]}
            if any(matches_period(p, source) for p in banned):
                removed[key] = {"action": "forbid", "rule": {"periods": banned}}
        keys = [k for k in keys if k not in removed]
    if not keys:
        raise Gap("В выборке не осталось периодов", "missing")
    applied = []
    for reason, step in zip(reasons, steps, strict=True):
        [rule] = step.values()
        # Preserve the actual counting origin even if it was implicit in the first turn.
        applied.append({**reason, "origin": rule["from"]} if "from" in rule else reason)
    return keys, removed, [*inherited, *applied]
