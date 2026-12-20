"""Bind requested dimensions to published observations before resolving ambiguity."""

from __future__ import annotations

import re

from .data_contract import Gap, norm, phase_and_scenario
from .period_scope import requested_basis, verified_bases
from .question_scope import guard_observation, scoped_text


def local_question(question, row, catalog):
    """For old clients, use only independently identifiable parts of a compound."""
    text = norm(question)
    if not text:
        return ""
    label = norm(row["label"])
    fragments = re.split(r"(?:[;!?]|\.(?=\s)|\s+(?:и|а|and|but)\s+)", text)
    exact = [p for p in fragments if label in p]
    if len(exact) == 1 and len(fragments) > 1:
        others = [p for p in fragments if p != exact[0] and p.strip()]
        if others and any(norm(r["label"]) in p for p in others for r in catalog if r.get("label")):
            return exact[0]
    return question


def check_subject(part, row, catalog):
    text = scoped_text(part["quote"], row)
    if text is None:
        raise Gap("Выбран другой лист", "missing")
    # Only a unique literal catalog match can establish an unstructured subject.
    # Do not force FCB labels onto synonyms or comparisons of several subjects.
    if catalog and norm(row["label"]) not in text:
        named = {
            norm(r["label"])
            for r in catalog
            if r.get("label")
            and norm(r["label"]) in text
            and re.search(r"(?<!\w)" + re.escape(norm(r["label"])) + r"(?!\w)", text)
        }
        if len(named) == 1 and not re.search(r"сравн|отношени|разниц|compare|ratio|versus", text):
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


def consistent(obs, row, args, part, axes):
    if not axis_matches(obs, axes):
        return False
    actual = phase_and_scenario(obs)
    if "conflicting" in actual:
        return False
    for request in (part, args.model_dump()):
        for observed, wanted in zip(actual, phase_and_scenario(request), strict=True):
            if wanted and observed != wanted:
                return False
        for key in ("perimeter", "report"):
            if request.get(key) and norm(request[key]) != norm(obs.get(key)):
                return False
    source = {**obs, "sheet": row["sheet"]}
    # A direct user constraint is authoritative over a conflicting model proposal.
    basis = (
        requested_basis(scoped_text(part["quote"], row) or "") or part.get("basis") or args.basis
    )
    if basis and basis not in verified_bases(obs):
        return False
    return guard_observation(part["quote"], source)
