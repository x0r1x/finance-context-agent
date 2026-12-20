"""Bind requested dimensions to published observations before resolving ambiguity."""

from __future__ import annotations

import re

from .data_contract import Gap, norm, phase_and_scenario
from .period_scope import requested_basis, verified_bases
from .question_scope import guard_observation, names_sheet, scoped_text
from .row_search import qualifier_conflict, requested_perimeters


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


def resolve_reply(task, question, row, catalog):
    """Resolve an answer against known titles. An imperative alone cannot reset scope."""
    if not task.get("parent"):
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


def check_subject(part, row, catalog, structured=False, sheets=()):
    text = scoped_text(part["quote"], {"sheet": row["sheet"]}, catalog, sheets)
    if text is None:
        raise Gap("Выбран другой лист", "missing")
    if qualifier_conflict(text, row.get("label")):
        raise Gap("Подпись противоречит условию вопроса", "missing")
    if (
        structured
        and row.get("uniqueness", {}).get("book") is False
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


def consistent(obs, row, part, axes):
    return (
        axis_matches(obs, axes)
        and matches_dimensions(obs, part)
        and guard_observation(part["quote"], {**obs, "sheet": row["sheet"]})
    )


def read_basis(part, row, args, structured):
    # A direct user constraint is authoritative over a conflicting model proposal.
    # In a structured request the action cannot silently resolve an unspecified basis.
    explicit = requested_basis(scoped_text(part["quote"], row) or "")
    return explicit or part.get("basis") or (None if structured else args.basis)
