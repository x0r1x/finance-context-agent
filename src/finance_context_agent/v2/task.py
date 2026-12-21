"""Turn-scoped, checkpointable obligations. Proposals never establish source metadata."""

from __future__ import annotations

from .tools.coverage import missing_keys, obligations, same_source, source_ref
from .tools.data_contract import Gap, Subject, norm
from .tools.period_scope import matches_period, split_restrictions
from .tools.question_scope import guard_observation, names_sheet, sheet_pair, without_titles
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
    matches_dimensions,
    matches_subject,
    normalized_subject,
)


def initial_task(state, job: str) -> dict:
    prior = state.get("task") or {}
    previous = state.get("preceding_prompt") or {}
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


def accept_task(task: dict, proposed: list[Subject] | None, question: str, *, scoped=False) -> dict:
    if scoped and task.get("parts") and not task.get("parent"):
        # A clarification can supply explicit periods outside the original quote.
        task = _restore_calendar(task)
    if not proposed:
        return task
    if task.get("reads") and not task.get("parts"):
        raise Gap("task_already_started")
    parts = [p.model_dump(exclude_none=True, exclude_defaults=True) for p in proposed]
    resume = scoped and task.get("parent") and task.get("slot") == "sheet"
    if "".join(p.quote for p in proposed).strip() != question.strip() and not (
        resume and [p["quote"] for p in parts] == [p["quote"] for p in task["parts"]]
    ):
        # Quotes may omit blanks at a part boundary, never words or punctuation.
        if " ".join(" ".join(p.quote for p in proposed).split()) != " ".join(question.split()):
            raise Gap("task_quotes_do_not_cover_question")
    if scoped:
        if len(parts) > 1 and not resume:
            check_selection_coverage(question, [p["quote"] for p in parts])
        previous = task.get("parts") or []
        if task.get("parent") or len(previous) != len(parts):
            previous = [None] * len(parts)
        parts = [normalized_subject(p, old) for p, old in zip(parts, previous, strict=True)]
        for part in parts:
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
    if task.get("parent") and task.get("parts"):
        answer = f"на листе «{task['sheet_answer']}»" if task.get("sheet_answer") else question
        part["quote"] = part["quote"].rstrip(".!? ") + " " + answer
    # Explicitly scoped period bans still apply if a planner omits those fields.
    return index, with_restrictions(part)


def with_restrictions(part: dict) -> dict:
    part = dict(part)
    _, limits = split_restrictions(without_titles(part["quote"]))
    for field, extra in limits.items():
        part[field] = list(dict.fromkeys([*part.get(field, []), *extra]))
    return part


def restricted(periods: list, source: dict) -> bool:
    return any(matches_period(p, source) for p in periods)


def _subjects(task, question, source, catalog=(), *, scoped=False):
    parts = task.get("parts") or [{"quote": local_question(question, source, catalog)}]
    for index, part in enumerate(parts, 1):
        if not matches_subject(part, source, scoped=scoped):
            continue
        if task.get("parent"):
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
        yield index, with_restrictions(part)


def _matches_input(source, part, catalog, sheets, scoped):
    # Reuse the same longest-title and literal-label checks as a new read.
    # A mismatch rules out this part only, not an independent second part.
    try:
        subject = {**part, "quote": selection_subject(part["quote"])} if scoped else part
        check_subject(subject, source, catalog, sheets=sheets, scoped=scoped, bound_input=True)
    except Gap:
        return False
    question = selection_source(part["quote"]) if scoped else part["quote"]
    return (
        matches_dimensions(source, part)
        and (not part.get("periods") or restricted(part["periods"], source))
        and guard_observation(question, source)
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
                    for index, part in _subjects(task, question, source, catalog, scoped=scoped)
                    if not restricted(part.get("forbidden_inputs", []), source)
                    and (
                        comparator
                        and not task.get("parts")
                        or _matches_input(source, part, catalog, sheets, scoped)
                    )
                }
                if not matches:
                    raise Gap("Источник вне текущего поручения")
                subjects.update(matches)
            item["parts"] = sorted(subjects)


def _supporting_inputs(task, item, facts):
    """Only exact operands or winning cells may accompany a proved result."""
    if not item.refs:
        return {}
    proofs = [facts[r] for r in item.refs]
    scoped = task.get("scoped", any(f.get("scoped") or f.get("requirement") for f in proofs))
    if not scoped:
        return {}
    question = item.quote
    if task.get("parent") and len(task.get("parts", [])) == 1:
        question = task["parts"][0]["quote"] + " " + question
    requested = operations(question)
    if not item.missing and requested:
        check_distinct_requests(question)
    supplied = {p["operation"] for p in proofs if p.get("requirement")}
    if requested and (supplied - requested or (requested - supplied and not item.missing)):
        raise ValueError("unverified_operation")
    if (
        requests_matches(question)
        and not item.missing
        and not any(proof.get("extrema_refs") for proof in proofs)
    ):
        raise ValueError("repeat_extremum_for_matching_periods")
    duration = requested_year_count(question) is not None
    series = requests_series(question, duration=duration) or (duration and not requested)
    displayed = {source_ref(c) for p in proofs if p.get("direct_read") for c in p["citations"]}
    if series and not item.missing and not displayed:
        raise ValueError("requested_series_not_displayed")
    support = {}
    for ref, proof in zip(item.refs, proofs, strict=True):
        if proof.get("extrema_refs") and not proof.get("missing_keys"):
            if series and not item.missing:
                if not set(map(source_ref, proof["citations"])) <= displayed:
                    raise ValueError("requested_series_missing_inputs")
            # A full series shown alongside the result is a separate display.
            # Removing its winning cell would leave an artificial gap.
            if not series and displayed <= set(proof["extrema_refs"]):
                support.update(dict.fromkeys(proof["extrema_refs"], ref))
        if proof.get("requirement", {}).get("basis") == "ordered_pair":
            order = ordered_roles(question, proof["operation"], proof["citations"])
            if order != proof["requirement"]["periods"]:
                raise ValueError("unverified_operand_order")
            pair = {source_ref(c) for c in proof["citations"]}
            if series and not item.missing and not pair <= displayed:
                raise ValueError("requested_series_missing_inputs")
            if not series:
                support.update(dict.fromkeys(pair, ref))
    return support


def _check_sources(task, parts, facts):
    """A previous calculation or page cannot stand in for the corrected subject."""
    goals = task.get("parts") or [{"quote": task.get("question", "")}]
    # One unstructured table may display several independently certified rows.
    # Keep those rows separate. This does not apply to combining different pages
    # or to calculations, even if they cite the same table.
    reads = {facts[r].get("table_read") for answer in parts.parts for r in answer.refs}
    one_table = not task.get("parts") and len(reads) == 1 and None not in reads
    seen = {}
    for answer in parts.parts:
        for ref in answer.refs:
            fact = facts[ref]
            for index in fact.get("parts") or [fact.get("part")]:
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
    checked = dict(facts)
    independent = set()
    if task.get("scoped"):
        _check_sources(task, parts, facts)
    # A planner cannot erase an obligation by splitting only the final quotes.
    if len(parts.parts) > 1 and not any(item.missing for item in parts.parts):
        original = task.get("question") or " ".join(item.quote for item in parts.parts)
        if task.get("scoped") and len(goals) <= 1:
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
    for item in parts.parts:
        support = _supporting_inputs(task, item, facts)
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
                    scopes = obligations(task, indices, [], inputs)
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
                for source in fact.get("citations", []):
                    if not source.get("period_id"):
                        continue
                    eligible = [
                        part
                        for i, part in _subjects(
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
                    if not all(restricted(keys, c) for c in fact["citations"]):
                        raise ValueError("outside_requested_selection")
                    scopes = [{**fact["coverage"], "required": keys}]
                else:
                    scopes = obligations(task, [n], [], fact["citations"])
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
                            and not complete.get("unavailable")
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
                if task.get("parent") and norm(item.quote) == norm(task["question"]):
                    seen = {facts[r].get("part") for r in item.refs}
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
