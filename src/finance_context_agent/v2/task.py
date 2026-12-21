"""Turn-scoped, checkpointable obligations. Proposals never establish source metadata."""

from __future__ import annotations

from .tools.arithmetic import extreme
from .tools.coverage import _same_series, missing_keys, obligations, same_source, source_ref
from .tools.data_contract import Gap, Subject, dec, norm, phase_and_scenario
from .tools.period_scope import matches_period, split_restrictions
from .tools.question_scope import names_sheet, sheet_pair, without_titles
from .tools.scope_calendar import OPERAND_ROLES
from .tools.scope_request import (
    check_distinct_requests,
    named_subject,
    operations,
    ordered_roles,
    requests_matches,
    requests_series,
)
from .tools.scope_select import (
    check_selection_coverage,
    requested_year_count,
    selection_source,
    selection_subject,
)
from .tools.selection import (
    calendar_obligation,
    check_subject,
    grounded_label,
    local_question,
    matches_choice,
    matches_dimensions,
    matches_subject,
    normalized_subject,
    source_matches,
)


def initial_task(state, job: str) -> dict:
    prior = state.get("task") or {}
    previous = state.get("preceding_prompt") or {}
    if previous and prior.get("open"):
        # Preserve the complete obligations. No contents can reach the model until
        # resume_prompt checks the owner, catalogue and exact interrupt in prepare.
        opened = prior["open"]
        if (
            prior.get("job") != job
            or not prior.get("turn")
            or not prior.get("awaiting")
            or prior.get("question") != previous.get("question")
            or opened.get("question") != previous.get("clarifying_question")
            or opened.get("id") != previous.get("prompt_id")
        ):
            raise Gap("stale_clarification", "unavailable")
        return {
            **{
                k: prior[k]
                for k in ("scoped", "parts", "requirements", "reads", "open", "choice_refs")
                if k in prior
            },
            "job": job,
            "question": state["question"],
            "parent": prior["turn"],
            "slot": prior["awaiting"],
            "turn": state["turn_id"],
        }
    if previous and prior.get("scoped") and prior.get("awaiting") in {"sheet", "row", "period"}:
        # A pre-pause checkpoint proves neither the list order nor the publication.
        raise Gap("stale_clarification", "unavailable")
    if (
        previous
        and prior.get("job") == job
        and prior.get("question") == previous.get("question")
        and prior.get("awaiting")
    ):
        # A short response can supply missing dimensions. Never copy prior values or refs.
        return {
            "job": job,
            "question": state["question"],
            "parent": prior["turn"],
            "slot": prior["awaiting"],
            "turn": state["turn_id"],
            "parts": prior.get("parts") or [{"quote": prior["question"]}],
            "prior_reads": [
                {k: v for k, v in r.items() if k != "bound"}
                for r in prior.get("reads") or prior.get("prior_reads", [])
            ],
            "reads": [],
        }
    return {"turn": state["turn_id"], "job": job, "question": state["question"], "reads": []}


def _restore_calendar(task):
    """Drop only a failed lookup of the same descriptor in an old checkpoint."""
    original = task["parts"]
    parts = [calendar_obligation(p) for p in original]
    hints = {i: p["periods"] for i, p in enumerate(original, 1) if p != parts[i - 1]}
    if not hints:
        return task
    reads = []
    for read in task.get("reads", []):
        hint = hints.get(read.get("part"))
        if (
            hint
            and read.get("bound") == {}
            and not read.get("forbidden_inputs")
            and not read.get("excluded_outputs")
            and all(read.get(k) == hint for k in ("expected", "required", "unavailable"))
        ):
            continue
        reads.append(read)
    return {**task, "parts": parts, "reads": reads}


def _requirements(task):
    """Old, unversioned callers still need their original checks."""
    entries = task.get("requirements", [])
    return entries if all("explicit" in entry for entry in entries) else []


def accept_task(task: dict, proposed: list[Subject] | None, question: str, *, scoped=False) -> dict:
    accepted = _requirements(task) if scoped else []
    if scoped and not accepted and task.get("parts") and not task.get("parent"):
        # A clarification can supply explicit periods outside the original quote.
        task = _restore_calendar(task)
    if not proposed:
        return task
    if task.get("reads") and not task.get("parts"):
        raise Gap("task_already_started")
    parts = [p.model_dump(exclude_none=True, exclude_defaults=True) for p in proposed]
    if scoped and task.get("reply"):
        # An echo of the accepted action is optional. Its search hints cannot
        # rename a part, add a condition or override the user's chosen value.
        if len(parts) != len(accepted):
            raise Gap("task_changed_during_turn")
        for old, new, req in zip(task["parts"], parts, accepted, strict=True):
            if new["quote"] != old["quote"] and not (len(parts) == 1 and new["quote"] == question):
                raise Gap("task_changed_during_turn")
            for key, value in new.items():
                if key == "quote" or value == old.get(key):
                    continue
                if key == "label" and not old.get(key) and named_subject(old["quote"], value):
                    continue
                if key == "sheet" and not old.get(key) and names_sheet(old["quote"], value):
                    continue
                if (
                    key == "periods"
                    and not old.get(key)
                    and any(
                        c["action"] == "keep" and c["value"] == value for c in req["conditions"]
                    )
                ):
                    continue
                raise Gap("clarification_changed_existing_constraint")
        return task
    resume = scoped and task.get("parent") and task.get("slot") == "sheet"
    if "".join(p.quote for p in proposed).strip() != question.strip() and not (
        resume and [p["quote"] for p in parts] == [p["quote"] for p in task["parts"]]
    ):
        # Quotes may omit blanks at a part boundary, never words or punctuation.
        if " ".join(" ".join(p.quote for p in proposed).split()) != " ".join(question.split()):
            raise Gap("task_quotes_do_not_cover_question")
    if scoped:
        if [p["quote"] for p in parts] != [r["quote"] for r in accepted]:
            accepted = []
        if len(parts) > 1 and not resume and not accepted:
            check_selection_coverage(question, [p["quote"] for p in parts])
        previous = task.get("parts") or []
        if task.get("parent") or len(previous) != len(parts):
            previous = [None] * len(parts)
        for i, (part, old) in enumerate(zip(parts, previous, strict=True)):
            limits = accepted[i] if accepted else None
            parts[i] = normalized_subject(part, old, requirement=limits)
            if limits is None:
                _, limits = split_restrictions(without_titles(part["quote"]))
            for field in ("forbidden_inputs", "excluded_outputs"):
                if {key.upper() for key in part.get(field, [])} - set(limits.get(field, [])):
                    raise Gap(
                        f"{field}: нужен явный запрет в цитате. Для отбора используйте select."
                    )
    if task.get("parts") and parts != task["parts"]:
        # A newly proposed label can displace an ungrounded guess only when
        # the original words independently name it. No other field can change.
        if (
            scoped
            and not task.get("parent")
            and len(task["parts"]) == len(parts)
            and all(
                old == new
                or new.get("label")
                and grounded_label(old["quote"], new["label"])
                and not named_subject(old["quote"], old.get("label"))
                and new == {**old, "label": new["label"]}
                for old, new in zip(task["parts"], parts, strict=True)
            )
        ):
            return {**task, "parts": parts}
        if not task.get("parent") or task.get("reads") or len(task["parts"]) != len(parts):
            raise Gap("task_changed_during_turn")
        for old, part in zip(task["parts"], parts, strict=True):
            for field, value in old.items():
                if field != "quote" and part.get(field, value) != value:
                    raise Gap("clarification_changed_existing_constraint")
                part[field] = value
        return {**task, "parts": parts}
    return {**task, "parts": parts, "parent": task.get("parent") if resume else None}


def subject_for(task, args, row, question, catalog, *, scoped=False) -> tuple[int, dict]:
    parts = task.get("parts") or [{"quote": question}]
    if args.part is None and len(parts) > 1:
        raise Gap("Для строки нужен номер части поручения")
    index = args.part or 1
    if index > len(parts):
        raise Gap("Часть поручения не найдена")
    part = dict(parts[index - 1])
    if not task.get("parts"):
        part["quote"] = local_question(question, row, catalog)
    if not matches_subject(part, row, scoped=scoped):
        raise Gap("Источник не соответствует предмету поручения")
    if task.get("parent") and task.get("parts") and not (scoped and _requirements(task)):
        answer = f"на листе «{task['sheet_answer']}»" if task.get("sheet_answer") else question
        part["quote"] = part["quote"].rstrip(".!? ") + " " + answer
    # Explicitly scoped period bans still apply if a planner omits those fields.
    accepted = _requirements(task) if scoped else []
    return index, with_restrictions(part, accepted[index - 1] if accepted else None)


def with_restrictions(part: dict, requirement=None) -> dict:
    part = dict(part)
    limits = requirement
    if limits is None:
        _, limits = split_restrictions(without_titles(part["quote"]))
    for field in ("forbidden_inputs", "excluded_outputs"):
        if extra := limits.get(field):
            part[field] = list(dict.fromkeys([*part.get(field, []), *extra]))
    return part


def restricted(periods: list, source: dict) -> bool:
    return any(matches_period(p, source) for p in periods)


def _subjects(task, question, source, catalog=(), *, scoped=False):
    parts = task.get("parts") or [{"quote": local_question(question, source, catalog)}]
    accepted = _requirements(task) if scoped else []
    for index, part in enumerate(parts, 1):
        if not matches_subject(part, source, scoped=scoped):
            continue
        req = accepted[index - 1] if accepted else None
        if task.get("parent") and not req:
            reply = question
            if task.get("slot") == "sheet":
                # An old witness already has a published sheet. A bare response
                # must match it literally before reusing that witness.
                sheet = source.get("sheet")
                if sheet and norm(question).strip(' .!?«»"“”') == norm(sheet):
                    reply = f"на листе «{sheet}»"
                elif not sheet or not names_sheet(question, sheet):
                    continue
            part = {**part, "quote": part["quote"].rstrip(".!? ") + " " + reply}
            if req:
                # A clarification can supply a sheet, report or perimeter.
                req = {**req, **{k: req[k] + " " + reply for k in ("subject", "source")}}
        yield index, with_restrictions(part, req), req


def _matches_input(source, part, catalog, sheets, scoped, requirement):
    # Reuse the same longest-title and literal-label checks as a new read.
    # A mismatch rules out this part only, not an independent second part.
    subject = question = part["quote"]
    if requirement:
        subject, question = requirement["subject"], requirement["source"]
    elif scoped:
        subject, question = selection_subject(subject), selection_source(question)
    try:
        check_subject(
            {**part, "quote": subject},
            source,
            catalog,
            sheets=sheets,
            scoped=scoped,
            bound_input=True,
        )
    except Gap:
        return False
    return (
        matches_dimensions(source, part)
        and (not part.get("periods") or restricted(part["periods"], source))
        and source_matches(question, source, requirement)
    )


def check_inputs(task, question, refs, store, catalog, sheets, comparator, *, scoped=False):
    """Old refs and derived values retain their original sources across turns."""
    for ref in refs:
        item = store["obs"].get(ref)
        if item:
            subjects = set()
            for source in item.get("lineage") or [item["citation"]]:
                # A cell comparator has two different subjects. The operator checks
                # the exact left and right phrases, including the threshold address.
                matches = {
                    index
                    for index, part, req in _subjects(
                        task, question, source, catalog, scoped=scoped
                    )
                    if not restricted(part.get("forbidden_inputs", []), source)
                    and (
                        comparator
                        and not task.get("parts")
                        or _matches_input(source, part, catalog, sheets, scoped, req)
                    )
                }
                if not matches:
                    raise Gap("Источник вне текущего поручения")
                subjects.update(matches)
            item["parts"] = sorted(subjects)


def _legacy_request(task, item, proofs):
    """Only unversioned checkpoints and stand-alone adapters lack accepted requirements."""
    question = item.quote
    if task.get("parent") and len(task.get("parts", [])) == 1:
        question = task["parts"][0]["quote"] + " " + question
    requested = operations(question)
    if not item.missing and requested:
        check_distinct_requests(question)
    supplied = {p["operation"] for p in proofs if p.get("requirement")}
    if requested and (supplied - requested or (requested - supplied and not item.missing)):
        raise ValueError("unverified_operation")
    duration = requested_year_count(question) is not None
    series = requests_series(question, duration=duration) or (duration and not requested)
    for proof in proofs:
        if proof.get("requirement", {}).get("basis") == "ordered_pair":
            order = ordered_roles(question, proof["operation"], proof["citations"])
            if order != proof["requirement"]["periods"]:
                raise ValueError("unverified_operand_order")
    return series, requests_matches(question)


def _answer_goals(accepted, item, proofs):
    # A resumed answer can refer to several earlier parts. A tie annotation
    # deliberately refers to the calculation of the preceding part.
    exact = [r for r in accepted if norm(r["quote"]) == norm(item.quote)]
    if exact:
        return exact
    numbers = {n for p in proofs for n in p.get("parts") or [p.get("part")]}
    return [r for r in accepted if r["part"] in numbers or len(accepted) == 1]


def _supporting_inputs(task, item, facts, refs):
    """Only exact operands or winning cells may accompany a proved result."""
    if not refs:
        return {}
    proofs = [facts[r] for r in refs]
    scoped = task.get("scoped", any(f.get("scoped") or f.get("requirement") for f in proofs))
    if not scoped:
        return {}
    if accepted := _requirements(task):
        goals = _answer_goals(accepted, item, proofs)
        series = any(r["series"] or r["year_count"] and not r["operations"] for r in goals)
        matches = any(r["matches"] for r in goals)
        if not item.missing:
            for req in goals:
                if not req["distinct"]:
                    raise ValueError("unverified_operation")
                supplied = {
                    p["operation"]
                    for p in proofs
                    if p.get("requirement") and req["part"] in p.get("parts", [])
                }
                if set(req["operations"]) - supplied:
                    raise ValueError("unverified_operation")
                if req["series"] and not any(
                    p.get("direct_read") and p.get("part") == req["part"] for p in proofs
                ):
                    raise ValueError("requested_series_not_displayed")
    else:
        series, matches = _legacy_request(task, item, proofs)
    if matches and not item.missing and not any(p.get("extrema_refs") for p in proofs):
        raise ValueError("repeat_extremum_for_matching_periods")
    displayed = {source_ref(c) for p in proofs if p.get("direct_read") for c in p["citations"]}
    if series and not item.missing and not displayed:
        raise ValueError("requested_series_not_displayed")
    support = {}
    for ref, proof in zip(refs, proofs, strict=True):
        if proof.get("extrema_refs") and not proof.get("missing_keys"):
            if series and not item.missing:
                if not set(map(source_ref, proof["citations"])) <= displayed:
                    raise ValueError("requested_series_missing_inputs")
            # A full series shown alongside the result is a separate display.
            # Removing its winning cell would leave an artificial gap.
            if not series and displayed <= set(proof["extrema_refs"]):
                support.update(dict.fromkeys(proof["extrema_refs"], ref))
        if proof.get("requirement", {}).get("basis") == "ordered_pair":
            pair = {source_ref(c) for c in proof["citations"]}
            if series and not item.missing and not pair <= displayed:
                raise ValueError("requested_series_missing_inputs")
            if not series:
                support.update(dict.fromkeys(pair, ref))
    return support


def _check_read(req, fact):
    coverage = fact.get("coverage") or {}
    if (
        fact.get("revision") != req["revision"]
        or coverage.get("part") != req["part"]
        or len(fact.get("citations", [])) != 1
    ):
        raise ValueError("unverified_read")
    [citation] = fact["citations"]
    ref = source_ref(citation)
    if not _same_series(coverage, citation) or not any(
        ref == bound and matches_period(key, citation)
        for key, bound in coverage.get("bound", {}).items()
    ):
        raise ValueError("unverified_read_source")


def _check_calculation(req, fact):
    """Bind every actual operand, including ties and non-winning candidates."""
    binding = fact["requirement"]
    operation = fact.get("operation")
    inputs, citations = fact.get("inputs", []), fact.get("citations", [])
    if (
        binding.get("revision") != req["revision"]
        or operation not in req["operations"]
        or operation not in binding.get("operation", [])
        or not inputs
        or len(inputs) != len(citations)
        or len(inputs) != fact.get("input_count")
    ):
        raise ValueError("unverified_calculation")
    refs = []
    for operand, source in zip(inputs, citations, strict=True):
        ref = source_ref(source)
        if (
            operand.get("ref") != ref
            or operand.get("sheet") != source["sheet"]
            or operand.get("cell") != source["cell"]
            or operand.get("status") != source["value_status"]
            or source["timeline"].get("axis_id") != binding.get("axis_id")
            or not matches_period(operand.get("period_id"), source)
        ):
            raise ValueError("unverified_calculation_input")
        refs.append(ref)
    used = [i["period_id"] for i in inputs]
    if len(set(refs)) != len(refs) or len(set(used)) != len(used):
        raise ValueError("duplicate_calculation_input")
    roles = [i.get("role") for i in inputs]
    periods = binding.get("periods", [])
    if operation in OPERAND_ROLES:
        if (
            binding.get("basis") != "ordered_pair"
            or roles != OPERAND_ROLES[operation]
            or len(periods) != 2
            or periods != req["operands"]
            or req.get("swap")
            and (
                refs != req.get("operand_refs")
                or fact.get("refs", {}).get("scope_ref") != req.get("base_scope")
            )
            or not all(matches_period(k, c) for k, c in zip(periods, citations, strict=True))
        ):
            raise ValueError("unverified_operand_order")
        return
    missing = set(fact.get("missing_keys", []))
    if (
        roles != ["candidate"] * len(inputs)
        or binding.get("basis") not in ("selection", "published_axis")
        or set(used) - set(periods)
        or set(periods) - set(used) - missing
    ):
        raise ValueError("unverified_calculation_scope")
    # same_source requires an identical unit and scale across all candidates.
    _, hits = extreme([dec(c["value"]) for c in citations], operation)
    if [refs[i] for i in hits] != fact.get("extrema_refs"):
        raise ValueError("unverified_extremum_matches")


def _check_shared_source(req, source, seen):
    """An added row can change the measure and year, not the reporting context."""
    target = req.get("source_from")
    if not target:
        return
    parent = seen.get((target, None, None))
    if (
        not parent
        or any(
            parent.get(key) != source.get(key)
            for key in ("job_id", "snapshot", "sheet", "report", "perimeter")
        )
        or phase_and_scenario(parent) != phase_and_scenario(source)
        or norm((parent.get("unit") or {}).get("currency"))
        != norm((source.get("unit") or {}).get("currency"))
    ):
        raise ValueError("different_source_after_reply")


def _check_sources(task, parts, facts):
    """A previous calculation or page cannot stand in for the corrected subject."""
    goals = task.get("parts") or [{"quote": task.get("question", "")}]
    accepted = _requirements(task)
    # One unstructured table may display several independently certified rows.
    # Keep those rows separate. This does not apply to combining different pages
    # or to calculations, even if they cite the same table.
    reads = {facts[r].get("table_read") for answer in parts.parts for r in answer.refs}
    one_table = not task.get("parts") and len(reads) == 1 and None not in reads
    seen = {}
    for number, answer in enumerate(parts.parts, 1):
        for ref in answer.refs:
            fact = facts[ref]
            indices = fact.get("parts") or [fact.get("part")]
            if task.get("reply") and (
                not accepted
                or indices != [number]
                or not (fact.get("direct_read") or fact.get("requirement"))
            ):
                raise ValueError("wrong_task_part")
            if accepted and (fact.get("direct_read") or fact.get("requirement")):
                if len(indices) != 1 or indices[0] not in range(1, len(accepted) + 1):
                    raise ValueError("unscoped_evidence")
                req = accepted[indices[0] - 1]
                if not all(matches_choice(c, req) for c in fact["citations"]):
                    raise ValueError("source_does_not_match_reply")
                correction = task.get("period_edit")
                if correction and req["part"] == correction["part"]:
                    if not all(
                        same_source(correction["anchor"], c)
                        and source_matches(task["question"], c, req)
                        for c in fact["citations"]
                    ):
                        raise ValueError("different_source_after_correction")
                if fact.get("direct_read"):
                    _check_read(req, fact)
                    _check_shared_source(req, fact["citations"][0], seen)
                else:
                    _check_calculation(req, fact)
                limits = req["forbidden_inputs"] + req["excluded_outputs"]
                if any(restricted(limits, c) for c in fact["citations"]):
                    raise ValueError("excluded_output")
            for index in indices:
                if not index or index > len(goals):
                    continue
                goal = goals[index - 1]
                pair = sheet_pair(goal["quote"])
                for c in fact.get("citations", []):
                    if not c.get("period_id"):
                        continue
                    if not matches_subject(goal, c, scoped=True):
                        raise ValueError("source_no_longer_matches_task")
                    key = index, c["sheet"] if pair else None, c["row_key"] if one_table else None
                    if not same_source(seen.setdefault(key, c), c):
                        raise ValueError("incompatible_series_sources")


def check_answer(task, parts, facts) -> dict:
    """Bind each answer to its own question fragment and the actual selected inputs."""
    goals = task.get("parts") or []
    accepted = _requirements(task)
    # For an accepted task, the calendar binding is authoritative even on
    # an old handle. Legacy obligations can synthesize a window from prose.
    coverage_task = {**task, "parts": []} if accepted else task
    checked = dict(facts)
    independent = set()
    if task.get("scoped"):
        _check_sources(task, parts, facts)
    shared_support = None
    # A planner cannot erase an obligation by splitting only the final quotes.
    if len(parts.parts) > 1 and not any(item.missing for item in parts.parts):
        original = task.get("question") or " ".join(item.quote for item in parts.parts)
        if task.get("scoped") and not accepted and len(goals) <= 1:
            check_distinct_requests(original)
        pair = sheet_pair(original)
        if pair:
            shown = {
                norm(c["sheet"])
                for item in parts.parts
                for r in item.refs
                if facts[r].get("direct_read")
                for c in facts[r]["citations"]
            }
            if shown != set(pair):
                raise ValueError("missing_sheet")
        if len(accepted) == 1 and accepted[0]["operations"]:
            # One admitted part may display the series and its results in
            # separate fragments. All their sources passed the same binding.
            refs = list(dict.fromkeys(r for item in parts.parts for r in item.refs))
            shared_support = _supporting_inputs(task, parts.parts[0], facts, refs)
    for item in parts.parts:
        support = shared_support
        if support is None:
            support = _supporting_inputs(task, item, facts, item.refs)
        direct = [facts[r] for r in item.refs if facts[r].get("direct_read")]
        pair = sheet_pair(item.quote)
        if pair and not item.missing:
            if {norm(c["sheet"]) for f in direct for c in f["citations"]} != set(pair):
                raise ValueError("missing_sheet")
        for ref in item.refs:
            fact = facts[ref]
            if not fact.get("direct_read"):
                indices = fact.get("parts") or []
                if (
                    "reduction" in fact
                    and fact.get("requirement", {}).get("basis") != "ordered_pair"
                ):
                    # Later reads can extend the required calendar. Only pointwise
                    # outputs may share witnesses. A filter's threshold is not a point.
                    inputs = fact["citations"][: fact.get("input_count")]
                    sources = (
                        inputs
                        if fact["reduction"]
                        else [
                            c
                            for r in item.refs
                            if facts[r].get("parts") == indices
                            and facts[r].get("reduction") is False
                            for c in facts[r].get("citations", [])
                        ]
                    )
                    scopes = obligations(coverage_task, indices, [], inputs)
                    missing = list(fact.get("missing_keys", []))
                    if fact["reduction"] is False and missing:
                        # Recheck newly bound keys against the points actually
                        # selected for this answer. Keep gaps outside these reads.
                        bound = {k for scope in scopes for k in scope.get("bound", {})}
                        missing = [k for k in missing if k not in bound]
                    for scope in scopes:
                        missing.extend(missing_keys(scope, sources, fact.get("excluded", [])))
                    if missing or fact.get("missing_keys"):
                        checked[ref] = {
                            **fact,
                            "partial": bool(missing or fact.get("incomplete_sum")),
                            "missing_keys": list(dict.fromkeys(missing)),
                        }
                if len(goals) > 1 and indices and not task.get("parent"):
                    quotes = {norm(goals[i - 1]["quote"]) for i in indices}
                    if linked := fact.get("matches_part"):
                        main = goals[linked - 2]["quote"]
                        tail = goals[linked - 1]["quote"]
                        quotes.add(norm(main + " " + tail))
                        if any(norm(p.quote) == norm(main) and ref in p.refs for p in parts.parts):
                            quotes.add(norm(tail))
                    if norm(item.quote) not in quotes:
                        raise ValueError("wrong_task_part")
                if accepted and fact.get("requirement"):
                    # _check_sources has verified the actual inputs on this revision.
                    continue
                for source in fact.get("citations", []):
                    if not source.get("period_id"):
                        continue
                    eligible = [
                        part
                        for i, part, _ in _subjects(
                            task, task.get("question", ""), source, scoped=task.get("scoped")
                        )
                        if (not indices or i in indices)
                        and (
                            task.get("parent")
                            or len(goals) <= 1
                            or norm(item.quote) == norm(part["quote"])
                            or fact.get("matches_part")
                        )
                    ]
                    if eligible and all(
                        restricted(
                            p.get("forbidden_inputs", []) + p.get("excluded_outputs", []), source
                        )
                        for p in eligible
                    ):
                        raise ValueError("excluded_output")
                continue
            n = fact.get("part")
            witness = None
            if support and len(fact["citations"]) == 1 and ref not in independent:
                witness = support.get(source_ref(fact["citations"][0]))
            if witness and n in facts[witness]["parts"]:
                checked[ref] = {
                    **fact,
                    "partial": False,
                    "missing_keys": [],
                }
                if facts[witness].get("extrema_refs"):
                    checked[ref]["supporting_result"] = witness
            elif fact.get("coverage"):
                independent.add(ref)
                sources = [c for f in direct if f.get("part") == n for c in f["citations"]]
                if "display_periods" in fact:
                    keys = fact["display_periods"]
                    if accepted and not accepted[n - 1]["excluded_outputs"]:
                        if set(keys) != set(fact["coverage"]["required"]):
                            raise ValueError("unverified_display_scope")
                    if not all(restricted(keys, c) for c in fact["citations"]):
                        raise ValueError("outside_requested_selection")
                    scopes = [{**fact["coverage"], "required": keys}]
                else:
                    scopes = obligations(coverage_task, [n], [], fact["citations"])
                    if accepted and not scopes:
                        scopes = [fact["coverage"]]
                missing = list(
                    dict.fromkeys(k for scope in scopes for k in missing_keys(scope, sources))
                )
                checked[ref] = {**fact, "partial": bool(missing), "missing_keys": missing}
                # Pin one complete selection after displaying several pages.
                # Preserve every original citation and its user-visible text.
                if task.get("scoped") and not missing:
                    for page in direct:
                        complete = page.get("coverage") or {}
                        if (
                            page.get("part") == n
                            and page.get("refs")
                            and (
                                set(complete["required"]) <= complete["bound"].keys()
                                and set(complete["required"]) == set(fact["coverage"]["required"])
                                and page.get("revision") == fact.get("revision")
                                if accepted
                                else not complete.get("unavailable")
                            )
                            and page.get("display_periods") == fact.get("display_periods")
                            and complete.get("bound", {}).items()
                            > fact["coverage"]["bound"].items()
                        ):
                            checked[ref].update(refs=page["refs"], coverage=complete)
                            break
            if not goals:
                continue
            if not n or n > len(goals):
                raise ValueError("unscoped_read")
            goal = goals[n - 1]
            if len(goals) > 1:
                if (
                    task.get("parent")
                    and not task.get("reply")
                    and norm(item.quote) == norm(task["question"])
                ):
                    seen = {
                        n
                        for r in item.refs
                        for n in facts[r].get("parts") or [facts[r].get("part")]
                    }
                    if not item.missing and not all(i in seen for i in range(1, len(goals) + 1)):
                        raise ValueError("missing_resumed_part")
                elif norm(item.quote) != norm(goal["quote"]) and not (
                    checked[ref].get("supporting_result") == witness
                    and witness
                    and facts[witness].get("matches_part")
                ):
                    raise ValueError("wrong_task_part")
            if any(restricted(goal.get("excluded_outputs", []), c) for c in fact["citations"]):
                raise ValueError("excluded_output")
    return checked


def after_read(task: dict, out: dict) -> dict:
    reads = list(task.get("reads", []))
    data = out.get("data") or {}
    for group in data.get("rows", [data]):
        if coverage := group.get("coverage"):
            reads.append(coverage)
    return {**task, "reads": reads}
