"""Bind requested dimensions to published observations before resolving ambiguity."""

from __future__ import annotations

import re

from .data_contract import Gap, norm, phase_and_scenario
from .period_scope import (
    _QUARTER,
    _YEAR,
    YTD_PATTERN,
    requested_basis,
    split_restrictions,
    verified_bases,
)
from .question_scope import (
    _MODIFIER,
    _OUTPUT,
    _PERIOD,
    _SCENES,
    _TITLE,
    guard_observation,
    names_sheet,
    qualifier_conflict,
    scoped_text,
    sheet_pair,
    without_titles,
)
from .row_search import _PERIMETER, observed_perimeter, requested_perimeters
from .scope_request import (
    _ALL,
    _BASE,
    _CASH_NOUN,
    _CHANGE_VERB,
    _CONCEPT,
    _DISPLAY,
    _OP,
    _OVER,
    _SERIES,
    _TO,
    _VALUE_QUESTION,
    _WINDOW_EN,
    SAME_WINDOW,
    _canonical,
    annual_values,
    horizon_description,
    named_subject,
    requests_horizon,
    undated_annual_series,
    uses_synonym,
)
from .scope_select import (
    _COUNT,
    _UNIT,
    parameters,
    requested_year_count,
    selection_source,
    unresolved_window,
)

_RELATIVE_YEAR = re.compile(
    r"(?:(?:перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*|последн\w*|"
    r"first|second|third|fourth|fifth|last) "
    r"(?:(?:\d{1,2}|дв\w*|тр\w*|четыр\w*|пят\w*|one|two|three|four|five) )?"
    r"(?:(?:прогноз\w*|фактическ\w*|actual|forecast) )?"
    r"(?:год[ауы]?|лет|years?)(?: (?:прогноза|факта|модели))?)"
)


def relative_years(keys, question, *, requirement=None):
    """Only replace descriptions of positions already bound to the analyst's words."""
    if not keys or any(re.search(r"\d{3,}", k) for k in keys):
        return False
    phrases = {
        p["quote"]
        for p in (requirement["params"] if requirement else parameters(question)).values()
        if p.get("position") and p["action"] and p["unit"] == "year"
    }
    return bool(phrases) and all(
        norm(k) in phrases or _RELATIVE_YEAR.fullmatch(norm(k)) for k in keys
    )


def frequency_only(question):
    return annual_values(question) and not requested_basis(without_titles(question))


def calendar_obligation(part, previous=None, *, requirement=None):
    """Keep concrete constraints, even in a request that says 'every year'."""
    keys = part.get("periods")
    if not keys:
        return part
    if requirement:
        if not requirement["plain_calendar"]:
            return part
    else:
        if not (
            requests_horizon(part["quote"])
            or undated_annual_series(part["quote"])
            or requested_year_count(part["quote"])
        ):
            return part
        positive, _ = split_restrictions(without_titles(part["quote"]))
        if re.search(r"\d{4}", positive) or unresolved_window(positive):
            return part
    # A legacy planner can echo page keys after discovery. Only accept plain
    # years for a part that had no keys. Never rewrite an existing calendar.
    if all(map(horizon_description, keys)) or (
        previous is not None
        and not previous.get("periods")
        and all(re.fullmatch(r"\d{4}", k) for k in keys)
    ):
        return {k: v for k, v in part.items() if k != "periods"}
    return part


def matches_subject(part, row, *, scoped=False):
    """In scope, allow a known synonym of the full measure named by the analyst."""
    if part.get("sheet") and norm(part["sheet"]) != norm(row.get("sheet")):
        return False
    wanted = norm(part.get("label"))
    actual = norm(row.get("label"))
    return (
        not wanted
        or wanted == actual
        or scoped
        and _CONCEPT.search(wanted) is not None
        and _canonical(wanted) == _canonical(actual)
        and grounded_label(part["quote"], wanted)
    )


def normalized_subject(part, previous=None, *, requirement=None):
    """Keep the quoted constraints authoritative across lookup, read and compute in scope."""
    part = dict(part)
    question = part["quote"]
    if previous and previous.get("label") and matches_subject(previous, part, scoped=True):
        # A repeated task can echo a published alias. Keep the original constraint.
        part["label"] = previous["label"]
    if norm(part.get("sheet")) in sheet_pair(question):
        # A single optional planner hint cannot represent both requested titles.
        part.pop("sheet")
    if part.get("basis") == "full_year" and (
        requirement["frequency_only"] if requirement else frequency_only(question)
    ):
        part.pop("basis")
    # A position is not an FCB key. Replay it on the published calendar.
    # Never discard a mixed list containing an actual date or period key.
    if relative_years(part.get("periods"), question, requirement=requirement):
        part.pop("periods")
        if not re.search(
            r"\b(?:факт\w*|прогноз\w*|actuals?|forecasts?)\b",
            without_titles(requirement["source"])
            if requirement
            else selection_source(without_titles(question)),
        ):
            part.pop("phase", None)
    return calendar_obligation(part, previous, requirement=requirement)


def local_question(question, row, catalog):
    """For old clients, use only independently identifiable parts of a compound."""
    text = norm(question)
    if not text or not catalog or not row.get("label"):
        return question
    label = norm(row["label"])
    fragments = re.split(r"(?:[;!?]|\.(?=\s)|\s+(?:и|а|and|but)\s+)", text)
    exact = [p for p in fragments if label in p]
    if len(exact) == 1 and len(fragments) > 1:
        others = [p for p in fragments if p != exact[0] and p.strip()]
        if others and any(norm(r["label"]) in p for p in others for r in catalog if r.get("label")):
            return exact[0]
    return question


def _mentioned(text, title):
    return bool(
        title and title in text and re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", text)
    )


_SECTION = re.compile(rf"\b(?:раздел[ае]?|section)\s+(?:{_TITLE})?|{_TITLE}\s+section\b")


_QUESTION = re.compile(rf"{_VALUE_QUESTION.pattern}|\b(?:сравни(?:те)?|compare)\b")
_DATE_LINK = re.compile(rf"(?:{_BASE.pattern}|{_TO.pattern})(?=\s+{_PERIOD})")
_IMPLICIT_SUBJECT = re.compile(
    r"(?:[\s.,!?|]|\b(?:а|как|он[аои]?|показатель|в|с|от|за|and|the|it|this|that|"
    r"metric|indicator|in|from|how)\b)*"
)


def _complete_measure(text, label, *, replacing=False, bound_input=False):
    """Match the entire requested measure, including modifiers around a compound title."""
    comparison = _OP["pct_change"].search(text) and len(re.findall(_PERIOD, text)) == 2
    # A two-date change must identify the entire measure even if the model
    # chose the numerator directly and neither title needs translation.
    if not (
        replacing
        or comparison
        or _CASH_NOUN.search(label)
        and _CASH_NOUN.search(text)
        or any(uses_synonym(text, noun) for noun in _CONCEPT.finditer(label))
    ):
        return True
    title = _canonical(label)
    span = re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)")
    original = _canonical(norm(text))
    head = span.search(original)
    if not head and not (comparison and bound_input):
        return False
    # A component can be named after the date or another condition. Keep
    # calendar exclusions subject to the same checks as adjacent modifiers.
    if head and any(
        qualifier_conflict(f"{title} {original[m.start() :]}", title)
        for m in _MODIFIER.finditer(original, head.end())
    ):
        return False
    # Remove intervening dates without losing modifiers on either side.
    if comparison:
        # The comparison verb and base-period marker belong to ordered_roles.
        text = _DATE_LINK.sub(" | ", text)
        if not head:
            # An existing input can survive an elliptical follow-up. Never
            # strip a free-form span before '%' that could name a new measure.
            if "%" in text:
                return False
            rest = _CHANGE_VERB.sub(" ", _OP["pct_change"].sub(" ", text))
            rest = re.sub(rf"{_PERIOD}(?: (?:{_UNIT}))?", " ", rest)
            return bool(_IMPLICIT_SUBJECT.fullmatch(rest))
        text = _CHANGE_VERB.sub(" | ", text)
    text = _ALL.sub(" ", text)
    text = re.sub(rf"{_PERIOD}(?: (?:{_UNIT}))?|\b(?:{_COUNT}) (?:{_UNIT})\b", " ", text)
    # Delimit the noun phrase with conditions checked elsewhere. Unknown
    # content inside it needs a more specific title, not a guessed synonym.
    for marker in (
        _SECTION,
        _OUTPUT,
        _PERIMETER,
        SAME_WINDOW,
        _DISPLAY,
        _SERIES,
        *_OP.values(),
        _QUESTION,
    ):
        text = marker.sub(" | ", text)
    text = re.sub(
        rf"\b(?:{'|'.join(_SCENES.values())}|on (?:that|this) (?:{_WINDOW_EN}))\b",
        " | ",
        text,
    )
    # Bind a compound cash label before splitting independent subjects on "and".
    if _CASH_NOUN.search(label):
        # A turn marker at the start of a new clause does not qualify the
        # balance. Keep every word inside the measure itself.
        text = re.sub(r"(^|\bи\s+)(?:уже|теперь|сейчас)\s+", r"\1", _canonical(text))
    matched = False
    for phrase in re.split(r"[|,.;!?]|\b(?:и|and)\b", text):
        remainder, count = span.subn(" ", _canonical(norm(phrase)))
        if not count:
            continue
        matched = True
        if re.search(r"\bhow much\b", original):
            remainder = re.sub(
                r"\b(?:do|did) (?:we|they|you) (?:earn|generate|receive)\b", " ", remainder
            )
        words = re.findall(r"\w+", remainder)
        if any(
            word not in {"с", "от", "the"}
            and not _OVER.fullmatch(word + " ")
            and not annual_values(word)
            for word in words
        ):
            return False
    return matched


def grounded_label(question, label):
    return named_subject(question, label) and _complete_measure(
        selection_source(without_titles(question)), norm(label), replacing=True
    )


def _section_matches(text, row, catalog):
    """A unique label does not override an explicitly named section."""
    for hit in _SECTION.finditer(text):
        if re.search(
            r"\b(?:не|без|кроме|исключ\w*|not|without|except|exclud\w*)\s+"
            r"(?:(?:из|в|from|in) (?:the )?)?$",
            text[: hit.start()],
        ):
            return False
        title = hit[1] or hit[2]
        if not title:
            tail = text[hit.end() :]
            names = {norm(p) for r in catalog or () for p in r.get("label_path") or ()}
            title = max(
                (p for p in names if tail.startswith(p) and re.match(r"(?![\w-])", tail[len(p) :])),
                key=len,
                default=None,
            )
        if not title or title not in map(norm, row.get("label_path") or ()):
            return False
    return True


def resolve_reply(task, question, row, catalog):
    """Resolve an answer against known titles. An imperative alone cannot reset scope."""
    if not task.get("parent") or task.get("scoped") and task.get("requirements"):
        return task
    answer = norm(question).strip(' .!?«»"“”')
    if task.get("slot") == "sheet" and answer in {norm(r.get("sheet")) for r in catalog}:
        if answer != norm(row["sheet"]):
            raise Gap("Указан другой лист", "missing")
        # A bare title such as "План" must not also become a scenario.
        return {**task, "sheet_answer": row["sheet"]}
    label = norm(row["label"])
    current = scoped_text(question, {"sheet": row["sheet"]}) or ""
    if _mentioned(current, label) and all(
        p.get("label") and norm(p["label"]) != label for p in task["parts"]
    ):
        return {}
    return task


def check_subject(
    part,
    row,
    catalog,
    structured=False,
    sheets=(),
    *,
    scoped=False,
    scoped_sheet=None,
    bound_input=False,
):
    text = scoped_text(part["quote"], {"sheet": row["sheet"]}, catalog, sheets)
    if text is None or (scoped_sheet and row["sheet"] != scoped_sheet):
        raise Gap("Выбран другой лист", "missing")
    if scoped and not _section_matches(text, row, catalog):
        raise Gap("Раздел источника не подтверждён", "missing")
    if qualifier_conflict(text, row.get("label")):
        raise Gap("Подпись противоречит условию вопроса", "missing")
    label = norm(row.get("label"))
    if scoped and label and not _complete_measure(text, label, bound_input=bound_input):
        raise Gap("Уточните полную подпись запрошенного показателя", "ambiguous")
    if scoped and _CONCEPT.search(label):
        title = _canonical(label)
        # "Sales excluding tax" cannot turn into just "Revenue". Neither a
        # query nor an alternative can pick between two synonymous titles.
        if qualifier_conflict(_canonical(text), title):
            raise Gap("Подпись противоречит условию вопроса", "missing")
        if not _mentioned(text, label) and any(
            r.get("kind") != "abstract"
            and not r.get("hidden")
            and r.get("disposition") != "excluded"
            and norm(r.get("label")) != label
            and _canonical(norm(r.get("label"))) == title
            and _section_matches(text, r, catalog)
            and scoped_text(part["quote"], {"sheet": r.get("sheet")}, catalog, sheets) is not None
            for r in catalog or ()
        ):
            raise Gap("Несколько подходящих подписей. Уточните источник", "ambiguous")
    if (
        structured
        and row.get("uniqueness", {}).get("book") is False
        and not (scoped_sheet == row["sheet"] and row["uniqueness"]["sheet"])
        and not names_sheet(part["quote"], row["sheet"])
        and requested_perimeters(text) != {row.get("confirmed_perimeter")}
    ):
        raise Gap("Для одноимённых строк нужен подтверждённый источник", "ambiguous")
    # Only a unique literal catalog match can establish an unstructured subject.
    # Do not force FCB labels onto synonyms or comparisons of several subjects.
    if catalog:
        named = {norm(r["label"]) for r in catalog if _mentioned(text, norm(r.get("label")))}
        named = {x for x in named if not any(x != y and _mentioned(y, x) for y in named)}
        if (
            len(named) == 1
            and norm(row["label"]) not in named
            and not re.search(r"сравн|отношени|разниц|compare|ratio|versus", text)
        ):
            raise Gap("Выбрана другая строка", "missing")


def axis_matches(obs, axes):
    timeline = obs.get("timeline") or {}
    records = [
        p
        for a in axes
        if a.get("id") == timeline.get("axis_id")
        for p in a.get("periods", [])
        if p.get("period_key") == obs.get("period_id")
    ]
    if not records and any(
        a.get("id") == timeline.get("axis_id") and a.get("periods") for a in axes
    ):
        return False
    for p in records:
        for name in ("start_date", "end_date"):
            if p.get(name) and timeline.get(name) and p[name] != timeline[name]:
                return False
        flags = timeline.get("flags") or {}
        if any(k in flags and flags[k] != v for k, v in (p.get("flags") or {}).items()):
            return False
        for observed, declared in zip(
            phase_and_scenario(obs), phase_and_scenario({"timeline": p}), strict=True
        ):
            if declared and observed and declared != observed:
                return False
    return True


def annual_frequency(obs, axes):
    """A complete interval or an unambiguous annual header can prove frequency."""
    timeline = obs.get("timeline") or {}
    matching = [a for a in axes if a.get("id") == timeline.get("axis_id")]
    if "full_year" in verified_bases(obs):
        return not any(a.get("grain") in {"month", "quarter", "day"} for a in matching)
    if len(matching) != 1 or matching[0].get("grain") != "year":
        return False
    periods = matching[0].get("periods") or []
    keys = [p.get("period_key") for p in periods]
    return (
        keys.count(obs["period_id"]) == 1
        and all(re.fullmatch(r"\d{4}", k or "") for k in keys)
        and all(not t.get("start_date") and not t.get("end_date") for t in [*periods, timeline])
    )


def matches_dimensions(obs, request):
    actual = phase_and_scenario(obs)
    if "conflicting" in actual:
        return False
    if any(
        (obs.get("timeline") or {}).get(k) != value
        for k, value in (request.get("interval") or {}).items()
    ):
        return False
    for observed, wanted in zip(actual, phase_and_scenario(request), strict=True):
        if wanted and observed != wanted:
            return False
    for key in ("perimeter", "report"):
        if request.get(key) and norm(request[key]) != norm(obs.get(key)):
            return False
    return not request.get("basis") or request["basis"] in verified_bases(obs)


SOURCE_SLOTS = frozenset({"phase", "scenario", "report", "basis", "perimeter"})


def source_choice(slot, answer):
    """Only a whole, positive field value can close an open source question."""
    text = norm(answer).rstrip(" .!?")
    if slot == "report":
        return text if text in {"мсфо", "рсбу", "ifrs"} else None
    if slot == "perimeter":
        match = _PERIMETER.fullmatch(text)
        return match.lastgroup if match else observed_perimeter(text)
    if slot == "basis":
        if text in {"за отдельный квартал", "за год"}:
            return "full_year" if text == "за год" else "standalone_quarter"
        if not re.search(r"\d", text) and re.fullmatch(rf"{_QUARTER}|{YTD_PATTERN}|{_YEAR}", text):
            return requested_basis(text)
        return None
    for key, pattern in _SCENES.items():
        if (slot == "phase") != (key in {"actual", "forecast"}):
            continue
        if text == key or re.fullmatch(pattern, text):
            return key
    return None


def matches_choice(source, requirement):
    choice = (requirement or {}).get("clarified")
    if not choice:
        return True
    if "perimeter" in choice:
        source = {**source, "perimeter": observed_perimeter(source.get("perimeter"))}
    return matches_dimensions(source, choice)


def source_matches(question, source, requirement):
    return matches_choice(source, requirement) and guard_observation(
        question, source, requirement=requirement
    )


def consistent(obs, row, part, axes, *, requirement=None):
    return (
        axis_matches(obs, axes)
        and matches_dimensions(obs, part)
        and source_matches(part["quote"], {**obs, "sheet": row["sheet"]}, requirement)
    )


def read_basis(part, row, args, structured, *, requirement=None):
    # A direct user constraint is authoritative over a conflicting model proposal.
    # In a structured request the action cannot silently resolve an unspecified basis.
    explicit = (
        requirement["basis"]
        if requirement
        else requested_basis(scoped_text(part["quote"], row) or "")
    )
    return explicit or part.get("basis") or (None if structured else args.basis)
