"""Bind an answer to the question and ordered choices that actually reached the user."""

from __future__ import annotations

import re

from .interpretation import interpret
from .tools.data_contract import Gap, make_ref, norm
from .tools.question_scope import _PERIOD, _SHEET, _TITLE, names_sheet, scoped_text, sheet_pair
from .tools.scope_request import _DISPLAY, _OP, NEGATION, _canonical, _concepts, named_subject
from .tools.selection import _QUESTION, _VALUE_QUESTION, SOURCE_SLOTS, source_choice

BOUND_SLOTS = SOURCE_SLOTS | {"sheet", "row", "period"}
_DISPLAY_COMMAND = re.compile(
    rf"{_DISPLAY.pattern}|{_VALUE_QUESTION.pattern}|\b(?:как(?:ая|ое|ой|ие)|найди(?:те)?|find)\b"
)


def _targets(requirements, slot):
    for req in requirements:
        if slot == "sheet" and (
            req.get("sheet") or _SHEET.search(norm(req["quote"])) or sheet_pair(req["quote"])
        ):
            continue
        if (
            slot == "period"
            and not req.get("shared_from")
            and (req["date_count"] or req["conditions"] or req["horizon"] or req["year_count"])
        ):
            continue
        yield {"part": req["part"], "revision": req["revision"]}


def _prompt_id(task, fields):
    return make_ref(
        "pause",
        task["job"],
        fields["turn"],
        [fields, task["parts"], task["requirements"], task.get("choice_refs", [])],
    )


def open_prompt(task, identity, slot, question, options):
    """Issue the pause together with the rendered question, never on a speculative lookup."""
    requirements = task["requirements"]
    task = {**task, "parts": task.get("parts") or [{"quote": r["quote"]} for r in requirements]}
    targets = list(_targets(requirements, slot))
    if slot == "period" and len(requirements) > 1 and len(targets) == 1:
        question = f"За какой период нужны данные для части {targets[0]['part']}?"
    fields = {
        "turn": task["turn"],
        "slot": slot,
        "targets": targets,
        "question": question,
        "options": options,
        "identity": identity,
    }
    opened = {**fields, "id": _prompt_id(task, fields)}
    return {**task, "awaiting": slot, "open": opened}


def check_prompt(task, owner):
    opened = task["open"]
    fields = {k: v for k, v in opened.items() if k != "id"}
    identity = opened.get("identity") or []
    if (
        len(identity) != 6
        or identity[:4] != owner
        or not task.get("parent")
        or task.get("parent") != opened.get("turn")
        or not task.get("turn")
        or task["turn"] == task["parent"]
        or task.get("slot") != opened.get("slot")
        or not task.get("requirements")
        or not task.get("parts")
        or opened.get("options")
        and not all(identity[4:])
        or opened.get("id") != _prompt_id(task, fields)
    ):
        raise Gap("stale_clarification", "unavailable")
    return identity


def _revise(task, numbers, slot, value, quote, turn, update):
    requirements = list(task["requirements"])
    parts = list(task["parts"])
    start = task["question"].find(quote)
    for number in numbers:
        req = dict(requirements[number - 1])
        part = dict(parts[number - 1])
        update(req, part)
        change = {
            "slot": slot,
            "turn": turn,
            "quote": quote,
            "start": start,
            "end": start + len(quote),
            "value": value,
            "parent": req["revision"],
        }
        req["changes"] = [*req.get("changes", []), change]
        req["revision"] = make_ref("req", task["job"], turn, req)
        requirements[number - 1], parts[number - 1] = req, part
    return {
        **task,
        "changed": numbers,
        "parts": parts,
        "requirements": requirements,
        "reads": [r for r in task.get("reads", []) if r["part"] not in numbers],
    }


def change_period(task, part, quote, turn):
    """Replace one point and its dependants. A local date breaks inheritance for that part."""
    # Imported here because the graph's clarification helpers depend on runtime/admission.
    from .clarification import _period

    key = _period(quote.strip(), {"period_id": ""})
    requirements = task["requirements"]
    if not key or not 1 <= part <= len(requirements) or quote not in task["question"]:
        raise Gap("unconfirmed_period", "ambiguous")
    update = interpret(key, None)
    numbers = [r["part"] for r in requirements if r["part"] == part or r.get("shared_from") == part]

    def replace(req, subject):
        if (
            req["horizon"]
            or req["year_count"]
            or req["operands"]
            or req["date_count"] > 1
            or any(
                not c.get("implicit")
                or c.get("unit") != "periods"
                or c["action"] != "keep"
                or len(c["value"]) != 1
                for c in req["conditions"]
            )
            or subject.get("interval")
        ):
            raise Gap("incompatible_period", "ambiguous")
        for field in ("conditions", "params", "explicit", "date_count", "plain_calendar"):
            req[field] = update[field]
        if req["part"] == part:
            req.pop("shared_from", None)
        req["unresolved"] = [u for u in req["unresolved"] if u != "selection"]
        subject["periods"] = [key]

    return _revise(task, numbers, "period", key, quote, turn, replace)


_ORDINALS = (
    ("первый", "первая", "первую", "первому", "первой", "first"),
    ("второй", "вторая", "вторую", "второму", "second"),
    ("третий", "третья", "третью", "третьему", "третьей", "third"),
    ("четвертый", "четвертая", "четвертую", "четвертому", "четвертой", "fourth"),
    ("пятый", "пятая", "пятую", "пятому", "пятой", "fifth"),
)

_CANCEL = re.compile(
    r"(?:(?:пожалуйста|please)[, ]+)?"
    r"(?:(?:отмени(?:те)?|забудь(?:те)?)(?: (?:этот |текущий )?"
    r"(?:запрос|вопрос|расчет|задачу|поручение))?(?:[,.! ]+больше не (?:нужно|надо))?"
    r"|cancel(?: (?:this|(?:(?:this|the|my|current) )?(?:request|question|task|calculation)))?)"
    r"(?:[, ]+(?:пожалуйста|please))?[.!]*"
)


def ordinal_number(word):
    if re.fullmatch(r"\d{1,2}", word):
        return int(word)
    return next((i for i, words in enumerate(_ORDINALS, 1) if word in words), None)


def ordinal_mentions(text):
    """Keep the original spelling so a proposed choice still needs its exact quote."""
    return [word for word in re.findall(r"\w+", text) if ordinal_number(norm(word))]


def _choice(answer, slot, options, rows, *, question=None):
    """Ordinals index the presentation. Literal answers must name one visible title."""
    field = "sheet" if slot == "sheet" else "label"
    titles = {r[field] for r in rows}
    if question is not None and question != answer:
        start = question.index(answer)
        end = start + len(answer)
        # Preserve quotation marks even if the planner cited just their contents.
        if start and re.fullmatch(_TITLE, question[start - 1 : end + 1]):
            answer = question[start - 1 : end + 1]
        else:
            # A prefix like "Sheet" can belong to the actual name. A fragment
            # inside that name cannot independently select a different option.
            source = norm(question)
            fragment = norm(answer).rstrip(" .!?")
            offset = len(norm(question[:end])) - len(norm(answer))
            for title in titles:
                name = norm(title)
                if len(name) <= len(fragment) or fragment not in name or name not in source:
                    continue
                for hit in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", source):
                    if hit.start() <= offset and offset + len(fragment) <= hit.end():
                        return None
    text = norm(answer).rstrip(" .!?")
    if _CANCEL.fullmatch(text):
        return None
    if NEGATION.search(text) and not re.fullmatch(_TITLE, text):
        words = re.findall(r"\w+", text)
        if any(ordinal_number(word) or _CANCEL.fullmatch(word) for word in words):
            return None
    ordinal = text.removeprefix("the ").removesuffix(" one")
    for noun in ("лист", "sheet") if slot == "sheet" else ("строка", "строку", "row"):
        ordinal = ordinal.removesuffix(" " + noun)
    number = ordinal_number(ordinal)
    if number is not None:
        if 1 <= number <= len(options) and options[number - 1] in titles:
            selected = options[number - 1]
            if any(t != selected and norm(t) in {ordinal, text} for t in titles):
                return None
            return selected
        return None
    quoted = re.fullmatch(_TITLE, text)
    literal = quoted[1] if quoted else text
    matches = {
        title
        for title in titles
        if norm(title) == literal
        or not quoted
        and slot == "sheet"
        and names_sheet(answer, title)
        and (rest := scoped_text(answer, {"sheet": title}, sheets=titles)) is not None
        and not rest.strip(" .!?")
    }
    return matches.pop() if len(matches) == 1 else None


def standalone_title(question, *, additional=False):
    """A fresh display must account for the full turn: command, label and optional date."""
    answer = norm(question).rstrip(" .!?")
    fresh = re.match(
        r"(?:(?:начни )?новый (?:запрос|вопрос)|(?:start a )?new (?:question|request))[.!:]\s*",
        answer,
    )
    if fresh:
        answer = answer[fresh.end() :]
    command = _DISPLAY_COMMAND.match(answer)
    if not additional and not command:
        command = _QUESTION.match(answer)
    if not command:
        return None
    label = re.sub(
        rf"\s+(?:(?:за|на|в|for|on|in)\s+)?{_PERIOD}(?:\s*[–—-]\s*{_PERIOD})?(?:\s+год[ауы]?)?$",
        "",
        answer[command.end() :].strip(),
    )
    if additional:
        # An exclusive request or a calculation is not a second direct observation.
        # Do not strip qualifiers that could cancel or change the original goal.
        if fresh or re.search(r"\b(?:только|only)\b", label):
            return None
        label = label.removeprefix("еще ").removeprefix("the ")
    else:
        label = re.sub(r"^(?:(?:только|only) )?(?:the )?", "", label)
        for op in _OP.values():
            if marker := op.match(label):
                label = label[marker.end() :].strip()
                break
    quoted = re.fullmatch(_TITLE, label)
    return quoted[1] if quoted else label


def new_subject(task, rows):
    """Only a complete independent display may supersede a pending clarification."""
    title = standalone_title(task["question"])
    if not title:
        return task
    candidates = {r["label"] for r in rows if _canonical(norm(r["label"])) == _canonical(title)}
    fresh = {"turn": task["turn"], "job": task["job"], "question": task["question"], "reads": []}
    if candidates:
        if any(named_subject(p["quote"], name) for name in candidates for p in task["parts"]):
            return task
        return fresh
    # An independent question can name a measure the catalogue does not contain.
    # Discard stale suggestions, but do not turn a missing title into a binding.
    prior = _concepts(" ".join(norm(p["quote"]) for p in task["parts"]))
    named = _concepts(title)
    if (
        _QUESTION.match(norm(task["question"]))
        and len(named) == 1
        and named.isdisjoint(prior)
        and re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+)*", title)
        and not NEGATION.search(title)
    ):
        return {**fresh, "unmatched_subject": True}
    return task


def apply_reply(task, identity, rows, *, quote=None):
    """Fill one slot from a complete answer or an already checked fragment."""
    opened = task["open"]
    slot = opened["slot"]
    answer, turn = task["question"] if quote is None else quote, task["turn"]
    start = task["question"].find(answer)
    if start < 0 or not answer.strip():
        return task
    numbers = [target["part"] for target in opened["targets"]]
    if slot == "period" and len(numbers) == 1:
        try:
            updated = change_period(task, numbers[0], answer, turn)
        except Gap:
            return task
        value = updated["parts"][numbers[0] - 1]["periods"][0]
    elif slot in {"sheet", "row"} and numbers:
        value = _choice(answer, slot, opened["options"], rows, question=task["question"])
        if value is None:
            return task
        if slot == "row" and len(numbers) != 1:
            return task
        field = "sheet" if slot == "sheet" else "label"

        def choose(req, part):
            req[field] = part[field] = value

        updated = _revise(task, numbers, slot, value, answer, turn, choose)
    elif slot in SOURCE_SLOTS and numbers:
        value = source_choice(slot, answer)
        if not value or any(
            r.get("clarified", {}).get(slot, value) != value for r in task["requirements"]
        ):
            return task

        def qualify(req, part):
            req["clarified"] = {**req.get("clarified", {}), slot: value}
            if slot == "basis" and not req.get("basis"):
                req["basis"] = value

        updated = _revise(task, numbers, slot, value, answer, turn, qualify)
    else:
        return task
    updated.pop("open")
    if refs := updated.pop("choice_refs", None):
        updated["presented_refs"] = refs
    updated["reply_identity"] = identity
    updated["reply"] = {
        "id": opened["id"],
        "slot": slot,
        "targets": opened["targets"],
        "turn": turn,
        "quote": answer,
        "start": start,
        "end": start + len(answer),
        "value": value,
    }
    return updated
