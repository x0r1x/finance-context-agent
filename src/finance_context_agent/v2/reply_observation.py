"""Ground a proposed observation in a confirmed reply before changing the task."""

import re

from .clarification_reply import _DISPLAY_COMMAND, _revise
from .interpretation import interpret
from .reply_proposal import _JOIN
from .tools.data_contract import Gap, Subject, make_ref, norm
from .tools.period_scope import _YEAR_KEY
from .tools.question_scope import _TITLE, matches_source_dimensions
from .tools.scope_request import _canonical

_DATE = re.compile(rf"\b(?:(?:за|на|в|for|on|in) )?{_YEAR_KEY.pattern}(?: год[ау]?)?\b")
_SAME = re.compile(
    r"\b(?:(?:за |в )?тот же (?:год|период)|for (?:that|the same) (?:year|period))\b"
)
_SHEET_PROMPT = re.compile(
    r"(?:(?:сначала|first) )?(?:уточни(?:те)? лист|clarify (?:the )?sheet)"
    r"(?: (?:сначала|first))?[.!?]*"
)
_CALENDAR = ("conditions", "params", "explicit", "date_count", "plain_calendar")


def _title(text):
    text = norm(text).removeprefix("the ")
    quoted = re.fullmatch(_TITLE, text)
    return _canonical(quoted[1] if quoted else text)


def _measure(text, *, bare=False, adding=False):
    """Remove one display command and its date, never an arbitrary prefix or suffix."""
    text = norm(text).rstrip(" .!?")
    text, commands = _DISPLAY_COMMAND.subn(" ", text)
    text, dates = _DATE.subn(" ", text)
    text, same = _SAME.subn(" ", text)
    if commands > 1 or not (commands or bare) or dates + same > 1:
        raise Gap("unconfirmed_extra_subject")
    text = norm(text)
    return _title(text.removeprefix("еще ") if adding else text), bool(same)


def _check_direct(req):
    if any(
        req.get(key)
        for key in (
            "operations",
            "unresolved",
            "blocked_input",
            "forbidden_inputs",
            "excluded_outputs",
            "horizon",
            "year_count",
            "phase",
            "basis",
            "clarified",
            "swap",
            "open_criteria",
            "base_scope",
            "operands",
        )
    ):
        raise Gap("ambiguous_extra_scope")


def _annual_point(entry):
    if len(entry["conditions"]) != 1:
        raise Gap("ambiguous_extra_scope")
    [point] = entry["conditions"]
    if not (
        point.get("implicit")
        and point["action"] == "keep"
        and point.get("unit") == "periods"
        and len(point["value"]) == 1
        and _YEAR_KEY.fullmatch(point["value"][0])
    ):
        raise Gap("ambiguous_extra_scope")
    return point["value"]


def _replacement(quote, previous):
    """Verify the discarded title and locate the positive words in the user's text."""
    # Only a sheet clarification can be discharged by the choice. Leave other
    # qualifiers in the original phrase so the comparison below fails closed.
    clauses = re.split(r"(?<=[.?!])\s+", norm(previous["quote"]))
    body = [clause for clause in clauses if not _SHEET_PROMPT.fullmatch(clause)]
    if len(body) != 1:
        raise Gap("unconfirmed_replacement")
    title, _ = _measure(body[0], bare=True)
    if previous.get("label") and _title(previous["label"]) != title:
        raise Gap("unconfirmed_replacement")

    text = quote.rstrip(" .!?")
    if prefix := re.match(r"\s*(?:вместо|instead of)\s+", text, re.I):
        # Use the confirmed title to find the boundary, not the position of the verb.
        for gap in re.finditer(r",?\s+", text[prefix.end() :]):
            start = prefix.end() + gap.end()
            old = text[prefix.end() : prefix.end() + gap.start()]
            if _title(old) == title:
                return text[start:], title, start
        raise Gap("unconfirmed_replacement")
    if match := re.fullmatch(
        r"\s*(?:замени(?:те)?|replace)\s+(.+?)\s+(?:на|with|by)\s+(.+)", text, re.I
    ):
        old, new = 1, 2
    elif match := re.fullmatch(r"(.+?),\s*(.+?)\s+не\s+(?:надо|нуж(?:ен|на|но|ны))", text, re.I):
        old, new = 2, 1
    elif match := re.fullmatch(r"(.+?)\s+(?:вместо|instead of)\s+(.+)", text, re.I):
        old, new = 2, 1
    else:
        raise Gap("unconfirmed_replacement")
    if _title(match[old]) != title:
        raise Gap("unconfirmed_replacement")
    return match[new], title, match.start(new)


def _observation(task, extra, rows, *, replace):
    if len(task["changed"]) != 1:
        raise Gap("ambiguous_extra_scope")
    [target] = task["changed"]
    previous = task["requirements"][target - 1]
    subject = task["parts"][target - 1]
    sheet = subject.get("sheet")
    if not sheet or any(
        subject.get(k) for k in ("phase", "scenario", "report", "perimeter", "basis", "interval")
    ):
        raise Gap("ambiguous_extra_scope")
    _check_direct(previous)
    quote = extra.quote
    start = task["question"].index(quote)
    label = _canonical(norm(extra.label))
    if replace:
        if (
            task["reply"]["slot"] != "sheet"
            or len(task["parts"]) != 1
            or subject.get("forbidden_inputs")
            or subject.get("excluded_outputs")
            or previous.get("precision") is not None
            or previous.get("money")
            or subject.get("periods")
            and subject["periods"] != _annual_point(previous)
        ):
            raise Gap("ambiguous_extra_scope")
        quote, old, offset = _replacement(quote, previous)
        start += offset
        # The discarded phrase must be a complete published title. A matching
        # repetition of "revenue under IFRS" cannot erase its report constraint.
        if (
            old == label
            or subject.get("label")
            and _title(subject["label"]) != old
            or not matches_source_dimensions(norm(previous["quote"]), {})
            or sum(r["sheet"] == sheet and _title(r["label"]) == old for r in rows) != 1
        ):
            raise Gap("unconfirmed_replacement")
        title, same = _measure(quote, bare=True)
    else:
        text, joined = re.subn(rf"^{_JOIN} ", "", norm(quote))
        prefix = norm(task["question"][task["reply"]["end"] : start])
        title, same = _measure(
            text, bare=bool(joined or re.search(rf"\b{_JOIN}$", prefix)), adding=True
        )
    if not title or title != label or re.search(r"\b(?:и|and|только|only)\b", norm(extra.label)):
        raise Gap("unconfirmed_extra_subject")
    matches = [
        r["label"] for r in rows if r["sheet"] == sheet and _canonical(norm(r["label"])) == title
    ]
    if len(matches) > 1 or replace and not matches:
        raise Gap("ambiguous_extra_subject")

    entry = interpret(quote, None)
    _check_direct(entry)
    if entry["conditions"]:
        if same or replace:
            raise Gap("ambiguous_extra_scope")
    else:
        if entry["mentions_window"] and not same:
            raise Gap("ambiguous_extra_scope")
        entry.pop("link", None)
        entry.update({k: previous[k] for k in _CALENDAR})
        if not replace:
            entry["shared_from"] = target
    part = Subject(
        quote=quote,
        label=matches[0] if matches else extra.label,
        sheet=sheet,
        periods=_annual_point(entry),
    )
    entry.update(
        quote=quote,
        sheet=sheet,
        label=part.label,
        origin={"turn": task["turn"], "start": start, "end": start + len(quote)},
    )
    return target, part.model_dump(exclude_none=True, exclude_defaults=True), entry


def append_request(task, extra, rows):
    """Add one independently provable observation to a confirmed single-source reply."""
    if len(task["parts"]) >= 8:
        raise Gap("ambiguous_extra_scope")
    target, part, entry = _observation(task, extra, rows, replace=False)
    number = len(task["parts"]) + 1
    entry.update(part=number, source_from=target)
    entry["revision"] = make_ref("req", task["job"], task["turn"], [task["parent"], entry])
    return {
        **task,
        "parts": [*task["parts"], part],
        "requirements": [*task["requirements"], entry],
        "changed": [target, number],
        "reply": {**task["reply"], "added": [number]},
    }


def replace_request(task, extra, rows):
    """Revise the chosen observation, invalidating old read and search references."""
    target, part, entry = _observation(task, extra, rows, replace=True)

    def update(req, subject):
        history = {key: req[key] for key in ("part", "changes", "revision")}
        req.clear()
        req.update(history, **entry)
        subject.clear()
        subject.update(part)

    result = _revise(task, [target], "label", part["label"], extra.quote, task["turn"], update)
    result.pop("presented_refs", None)
    result["reply"] = {**task["reply"], "replaced": [target]}
    return result
