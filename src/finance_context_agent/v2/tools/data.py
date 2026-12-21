"""FCB-backed evidence tools for the v2 graph. Raw workbooks never enter FCA."""

from __future__ import annotations

import copy
import re
from itertools import chain, islice
from typing import Any

from pydantic import ValidationError

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.v2.admission import (
    Interpreted,
    admit,
    append_request,
    input_blocked,
    replace_request,
    unsafe_inputs,
)
from finance_context_agent.v2.clarification_reply import (
    _CANCEL,
    BOUND_SLOTS,
    apply_reply,
    check_prompt,
    new_subject,
    standalone_title,
)
from finance_context_agent.v2.continuation import inherited_window_source, requirement_for
from finance_context_agent.v2.reply_proposal import (
    ChoiceQuoteRequired,
    confirm_reply,
    confirmed_cancel,
)
from finance_context_agent.v2.task import accept_task, check_inputs, restricted, subject_for

from .catalog_cache import turn_rows
from .compute import calculate
from .data_contract import (
    CellKind,
    Compute,
    ComputeBatch,
    Find,
    Formula,
    Gap,
    Overview,
    Read,
    ReadTable,
    make_ref,
    norm,
    phase_and_scenario,
    reply,
    scene,
    source_label,
)
from .period_scope import (
    _INPUT_BAN,
    matches_period,
    quarter_keys,
    split_restrictions,
    verified_bases,
)
from .question_scope import (
    implicit_sheet,
    names_sheet,
    qualifier_conflict,
    requested_money_display,
    scoped_text,
    waived_keys,
    without_titles,
)
from .row_search import probe_perimeter, rank_candidate, requested_perimeters
from .scope_calendar import (
    check_horizon_axis,
    confirmed_window,
    display_selection,
    needs_calendar,
    published_window,
)
from .scope_request import (
    all_years,
    annual_values,
    check_measure,
    named_subject,
    undated_annual_series,
)
from .scope_select import (
    check_selection_intent,
    requested_year_count,
    selection_source,
    selection_subject,
)
from .scoped_compute import ScopedCompute, calculate_scoped, save_scope
from .selection import (
    annual_frequency,
    check_subject,
    consistent,
    frequency_only,
    matches_dimensions,
    read_basis,
    relative_years,
    resolve_reply,
)
from .trace import inspect_cell_kind, inspect_links

_MAX_SECTIONS = 20
_MAX_ROWS_STORED = 256
_MAX_OBS_STORED = 256
_CELL = re.compile(r"\$?[A-Z]{1,3}\$?[1-9]\d{0,6}", re.ASCII)


class ScopedFind(Find, Interpreted):
    pass


class ScopedRead(Read, Interpreted):
    pass


class ScopedTable(ReadTable, Interpreted):
    pass


class ComputeAction(ScopedCompute, Interpreted):
    pass


def data_specs(*, scoped=False):
    specs = {
        "find_rows": (
            ScopedFind if scoped else Find,
            "Найти по подписи и вариантам на листе/в разделе; возвращает ссылки и периоды, "
            "не числа. Не угадывай между дублями.",
        ),
        "book_overview": (
            Overview,
            "Оглавление книги по листам и разделам, с примерами строк. Для финансовых "
            "выводов затем прочитай строки.",
        ),
        "read_series": (
            ScopedRead if scoped else Read,
            "Прочитать периоды одной выданной строки. Ключи периодов из find_rows; передай "
            "все явные условия: ось, сценарий, базис, валюту.",
        ),
        "inspect_formula": (
            Formula,
            "Показать текст формулы и прямые входы конкретной уже прочитанной ячейки, не "
            "путать зависимость с причиной.",
        ),
        "read_table": (
            ScopedTable if scoped else ReadTable,
            "Точные подписи на указанных листах, при необходимости в разделах; общие периоды. "
            "До 24 пар строка × период. Если подпись неизвестна, сначала find_rows.",
        ),
        "compute_batch": (
            ComputeBatch,
            "До 12 проверяемых вычислений. В refs можно ссылаться на числовой результат "
            "раннего шага как @1, @2 (нумерация с единицы), иначе используй выданные ref.",
        ),
        "inspect_cell_kind": (
            CellKind,
            "По выданной исходной ячейке отличить числовую константу от сохранённого результата "
            "формулы по графу FCB. Нет формулы в проекции не означает ручной ввод.",
        ),
        "compute": (
            Compute,
            "Вычислить по выданным ссылкам. Для change_pct/percentage_points сначала база, "
            "потом сравниваемое значение; для difference/ratio наоборот. Экстремумы и "
            "фильтры только среди переданных элементов; передай весь запрошенный набор.",
        ),
    }

    if scoped:
        del specs["compute_batch"]
        specs["compute"] = (
            ComputeAction,
            "Вычислить по сохранённой выборке. scope — scope_ref, select — изменения "
            "отбора по порядку, expr — min/max по series_ref или sub/pct_change "
            "по двум наблюдениям. Не перечисляй периоды для экстремума.",
        )
    return specs


def _store(bucket, limit, key, data):
    if key not in bucket and len(bucket) >= limit:
        del bucket[next(iter(bucket))]
    bucket[key] = data


async def _snapshot(parser, job):
    summary, snap = await parser.get_summary(job)
    axes, cat = await parser.get_axes(job)
    if not snap or not cat:
        raise Gap("FCB не вернул версию публикации", "unavailable")
    return summary, str(snap), axes.get("axes") or [], str(cat)


async def confirm_publication(ctx):
    """A previous observation must still belong to the checked publication at delivery."""
    _, snap, _, cat = await _snapshot(ctx.parser, ctx.job_id)
    identity = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id, snap, cat]
    if ctx.state.get("data_v2", {}).get("identity") != identity:
        raise Gap("stale_followup", "unavailable")


async def names_new_subject(ctx):
    """After cancellation only a visible, independently named subject can start over."""
    if not ctx.job_id:
        return False
    _, snap, _, cat = await _snapshot(ctx.parser, ctx.job_id)
    identity = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id, snap, cat]
    catalog = await turn_rows(ctx, identity)
    return any(
        row.get("kind") != "abstract"
        and not row.get("hidden")
        and row.get("disposition") != "excluded"
        and named_subject(ctx.question, row.get("label"))
        for row in _rows(catalog, None)
    )


async def resume_prompt(ctx, task, state, *, propose=None):
    """Called after checking the registry, before exposing the previous prompt or any refs."""
    owner = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id]
    saved = check_prompt(task, owner)
    if task["slot"] == "inputs":
        # A bare date cannot replace a whole prohibition or authorize an old source.
        # A restated request must pass normal admission from scratch.
        question = task["question"]
        text = without_titles(question)
        ban = _INPUT_BAN.search(text)
        if standalone_title(question) or (ban and re.search(r"[^\W\d_]", text[: ban.start()])):
            fresh = {"turn": task["turn"], "job": ctx.job_id, "question": question, "reads": []}
            return fresh, state
        return task, state
    if unsafe_inputs(task["requirements"]):
        raise Gap("stale_clarification", "unavailable")
    if not ctx.job_id:
        if any(saved[4:]):
            raise Gap("stale_clarification", "unavailable")
        return task, state
    _, snap, _, cat = await _snapshot(ctx.parser, ctx.job_id)
    identity = [*owner, snap, cat]
    if (
        any(old and old != new for old, new in zip(saved, identity, strict=True))
        or state.get("data_v2", {}).get("identity", identity) != identity
        or state.get("fcb_etag", snap) != snap
        or state.get("active_job", ctx.job_id) != ctx.job_id
    ):
        raise Gap("stale_clarification", "unavailable")
    cancellation = bool(_CANCEL.fullmatch(norm(task["question"])))
    lookup = task["slot"] in {"sheet", "row"}
    if not lookup:
        resolved = apply_reply(task, identity, [])
        if not resolved.get("open") or (task["slot"] not in BOUND_SLOTS and not cancellation):
            return resolved, state
    catalog = await turn_rows(ctx, identity)
    rows = [r for r in _rows(catalog, None) if r.get("kind") != "abstract"]

    async def recheck():
        # The catalogue and each proposal are awaited independently. Even reissuing
        # a question must not expose choices after a revocation or republication.
        if ctx.job_id not in await ctx.registry.jobs(owner_key(ctx.client, ctx.user_id)):
            raise Gap("stale_clarification", "unavailable")
        _, after, _, cat_after = await _snapshot(ctx.parser, ctx.job_id)
        if (after, cat_after) != (snap, cat) or check_prompt(task, owner) != saved:
            raise Gap("stale_clarification", "unavailable")

    await recheck()
    if lookup:
        resolved = apply_reply(task, identity, rows)
    if resolved.get("open"):
        resolved = new_subject(resolved, rows)
    opened = resolved.get("open")
    # Cancellation targets the prompt itself, including source dimensions
    # that cannot be changed by a model proposal. It needs no selected part.
    if not opened or not propose:
        return resolved, state
    selectable = opened["targets"] and opened["slot"] in {"sheet", "row", "period"}
    if not (selectable or cancellation):
        return resolved, state

    def revise(candidate, proposal):
        if proposal.additional:
            return append_request(candidate, proposal.additional, rows)
        if proposal.replacement:
            return replace_request(candidate, proposal.replacement, rows)
        return candidate

    proposal = await propose(resolved)
    await recheck()
    if not proposal:
        return resolved, state
    if confirmed_cancel(resolved, proposal, rows=rows):
        return {"cancelled": True}, state
    if not selectable or cancellation or not proposal.choice:
        return resolved, state
    try:
        candidate = confirm_reply(resolved, identity, rows, proposal)
        return revise(candidate, proposal), state
    except ChoiceQuoteRequired as exc:
        # A bad quote is repairable only if the entire proposed action is
        # admissible. Never use this preview as authority for execution.
        try:
            preview = revise(exc.candidate, exc.proposal)
        except (Gap, ValidationError):
            return resolved, state
        corrected = await propose(resolved, error=exc.reason)
    except (Gap, ValidationError):
        return resolved, state

    await recheck()
    if not corrected or not corrected.choice:
        return resolved, state
    try:
        candidate = confirm_reply(resolved, identity, rows, corrected)
        candidate = revise(candidate, corrected)
        if candidate["reply"]["value"] != proposal.choice or candidate["parts"] != preview["parts"]:
            return resolved, state
        return candidate, state
    except (Gap, ValidationError):
        return resolved, state


async def execute_data(name: str, args: dict, ctx: Any, *, scoped=False) -> dict:
    """Serialize allowed evidence only; commit cloned state after a publication fence."""
    try:
        specs = data_specs(scoped=scoped)
        if name not in specs:
            raise Gap("Неизвестный инструмент")
        model = specs[name][0].model_validate(args)
        question = getattr(ctx, "question", "")
        job = ctx.job_id
        if not job or job not in await ctx.registry.jobs(owner_key(ctx.client, ctx.user_id)):
            raise Gap("Нет доступной открытой книги", "unavailable")
        if scoped and input_blocked(question, getattr(ctx, "task", None)):
            raise Gap("Уточните, какие данные запрещено использовать", "ambiguous")
        proposed_ctx = ctx
        if scoped and getattr(ctx, "task", {}).get("open"):
            task, _ = await resume_prompt(ctx, ctx.task, ctx.state)
            if task.get("open"):
                raise Gap("unconfirmed_clarification", "ambiguous")
            proposed_ctx = copy.copy(ctx)
            proposed_ctx.task = task
        if isinstance(model, Interpreted):
            try:
                task = admit(proposed_ctx, model)
            except Gap as exc:
                return {**reply(exc.status, missing=[exc.reason]), "code": exc.reason}
            # The accepted requirements survive a lookup failure. Bindings and facts
            # still require the publication fences below. Stateless calls stay local.
            if getattr(ctx, "turn_id", None):
                ctx.task = task
        else:
            task = accept_task(
                getattr(proposed_ctx, "task", {}),
                getattr(model, "task", None),
                question,
                scoped=scoped,
            )
            if scoped:
                task = {**task, "scoped": True}
        if scoped and any(req.get("blocked_input") for req in task.get("requirements", [])):
            raise Gap("Уточните, какие данные запрещено использовать", "ambiguous")
        summary, snap, axes, cat = await _snapshot(ctx.parser, job)
        if not task.get("turn"):
            # A direct tool consumer may have no graph turn identifier.
            task = {**task, "turn": make_ref("question", job, snap, question)}
        state = dict(ctx.state)
        if state.get("fcb_etag") and state["fcb_etag"] != snap:
            raise Gap("Публикация книги изменилась; заново откройте книгу", "unavailable")
        ident = [ctx.client, ctx.user_id, ctx.thread_id, job, snap, cat]
        prior = state.get("data_v2") or {}
        if (prior and prior.get("identity") != ident) or task.get("reply_identity", ident) != ident:
            raise Gap("Книга или версия предыдущего выбора изменилась", "unavailable")
        st = copy.deepcopy(prior) if prior else {"identity": ident, "rows": {}, "obs": {}}
        if isinstance(model, (Overview, Find, ReadTable)) or isinstance(model, Read) and question:
            catalog = await turn_rows(ctx, ident)
        else:
            catalog = None
        if (
            scoped
            and state.get("scope_focus")
            and not task.get("parent")
            and isinstance(model, (Find, Read, ReadTable, ScopedCompute))
            and implicit_sheet(
                (requirement_for(task) or {}).get("sheet_question", question),
                chain(summary.get("sheets") or (), (r.get("sheet") for r in catalog or ())),
            )
            and catalog
            and len(task.get("parts") or []) <= 1
        ):
            # Local to this tool call. Never treat a planner's hint as a sheet
            # choice or append the previous sheet name to the analyst's quote.
            source = inherited_window_source(state, question, requirement_for(task))
            if (
                source
                and scoped_text(question, source, catalog, summary.get("sheets") or ()) is not None
            ):
                task = {**task, "window_sheet": source["sheet"]}
        if isinstance(model, (Compute, ComputeBatch, CellKind, Formula)):
            if isinstance(model, (CellKind, Formula)):
                checks = [([model.observation_ref], False)]
            else:
                steps = model.calculations if isinstance(model, ComputeBatch) else [model]
                checks = [
                    ([*step.refs, step.threshold_ref], bool(step.threshold_ref)) for step in steps
                ]
            prior_input = any(
                ref in st["obs"] and st["obs"][ref].get("turn") != task.get("turn")
                for refs, _ in checks
                for ref in refs
            )
            split_question = st.get("split_question_turn") == task["turn"]
            catalog = (
                await turn_rows(ctx, ident)
                if prior_input
                or split_question
                or (question and not task.get("parts") and len(st["rows"]) > 1)
                else []
            )
            for refs, comparator in checks:
                check_inputs(
                    task,
                    question,
                    refs,
                    st,
                    catalog,
                    summary.get("sheets") or (),
                    comparator,
                    scoped=scoped,
                )
        if isinstance(model, Overview):
            result = await _overview(
                ctx.parser,
                job,
                snap,
                model,
                summary,
                axes,
                catalog,
                sample=not _restricted_inputs(task, without_titles(question)),
            )
        elif isinstance(model, Find):
            result = await _find(
                ctx.parser, job, snap, model, st, axes, question, task, catalog, scoped=scoped
            )
        elif isinstance(model, (Read, ReadTable)):
            read = _read if isinstance(model, Read) else _table
            independent = (not task.get("parent") or task.get("reply")) and not any(
                state.get(k) for k in ("scope_focus", "pending_selection", "requested_window")
            )
            result = await read(
                ctx.parser,
                job,
                snap,
                model,
                st,
                axes,
                question,
                task,
                summary,
                catalog,
                scoped=scoped,
                independent=independent,
            )
        elif isinstance(model, ScopedCompute):
            result = calculate_scoped(
                model,
                st,
                job,
                snap,
                question,
                task,
                await turn_rows(ctx, ident),
                summary.get("sheets") or (),
                initial=not confirmed_window(state, model.scope),
                axes=axes,
                memory=state,
            )
        elif isinstance(model, ComputeBatch):
            result = _calculate_batch(model, st, job, snap, question, task, catalog)
        elif isinstance(model, CellKind):
            obs = st["obs"].get(model.observation_ref)
            if not obs or not obs.get("usable") or "lineage" in obs:
                raise Gap("Нужна ссылка на проверенную исходную ячейку")
            result = await inspect_cell_kind(ctx.parser, job, obs["citation"])
        elif isinstance(model, Formula):
            result = await _formula(ctx.parser, job, snap, model, st)
        else:
            result = calculate(model, st, job, snap, question, task, catalog)
        _, after, _, cat_after = await _snapshot(ctx.parser, job)
        if (after, cat_after) != (snap, cat):
            raise Gap("Книга обновилась во время чтения; результат не использован", "unavailable")
        result["state"] = {**state, "fcb_etag": snap, "data_v2": st}
        if scoped:
            for fact in result["facts"]:
                fact["scoped"] = True
        return result
    except ValidationError:
        return reply("invalid", missing=["Аргументы не соответствуют схеме инструмента"])
    except Gap as exc:
        return reply(exc.status, missing=[exc.reason])
    except ParserError as exc:
        return reply("unavailable", missing=[f"FCB: {exc.status} {exc.code}"])


def _rows(catalog, sheet):
    for row in catalog:
        if (
            not isinstance(row, dict)
            or not row.get("row_key")
            or not row.get("sheet")
            or not row.get("label")
        ):
            continue
        if sheet and norm(row["sheet"]) != norm(sheet):
            continue
        if row.get("hidden") is True or row.get("disposition") == "excluded":
            continue
        yield row


def _row_uniqueness(catalog, row):
    # Catalog is the complete paginated public FCB catalogue. Exclusions/sections
    # used for the lookup cannot turn a sheet-local name into a global one.
    matches = [
        r
        for r in _rows(catalog, None)
        if r.get("kind") != "abstract" and norm(r["label"]) == norm(row["label"])
    ]
    return {
        "book": len(matches) == 1,
        "sheet": sum(norm(r["sheet"]) == norm(row["sheet"]) for r in matches) == 1,
        "other_sheets": any(norm(r["sheet"]) != norm(row["sheet"]) for r in matches),
    }


def _path(row):
    return [str(s) for s in row.get("label_path") or [] if isinstance(s, str) and s.strip()]


def _restricted_inputs(task, text):
    """Discovery probes cannot filter a sample by the allowed calendar."""
    if requirements := task.get("requirements"):
        return any(req.get("forbidden_inputs") for req in requirements)
    _, limits = split_restrictions(text)
    return limits.get("forbidden_inputs") or any(
        p.get("forbidden_inputs") for p in task.get("parts", [])
    )


async def _overview(parser, job, snap, args, summary, axes, rows, *, sample):
    from .overview import describe

    sections = {}
    probes = {}
    linked = {}
    for row in _rows(rows, args.sheet):
        if row.get("kind") == "abstract":
            continue
        sheet, path = row["sheet"], tuple(_path(row))
        if sample:
            probes.setdefault(sheet, row)
        for axis_id in row.get("axis_ids") or []:
            linked.setdefault((sheet, axis_id), row["label"])
        section = sections.setdefault(
            (sheet, path),
            {"sheet": sheet, "path": list(path), "examples": [], "count": 0, "hints": {}},
        )
        section["count"] += 1
        if len(section["examples"]) < 3:
            section["examples"].append(row["label"])
        hints = row.get("hints") or {}
        unit = tuple(hints.get(k) for k in ("unit", "currency", "scale"))
        if any(unit):
            section["hints"].setdefault(unit, row["label"])

    # One witness per sampled sheet. Never give a discovery probe a usable value/ref.
    witnesses = []
    for sheet, row in islice(probes.items(), 6):
        page = await parser.get_observations(job, row_key=row["row_key"], limit=1)
        for obs in (page.get("observations") or [])[:1]:
            src = obs.get("source") or {}
            axis_id = (obs.get("timeline") or {}).get("axis_id")
            if (
                src.get("sheet") == sheet
                and _CELL.fullmatch(str(src.get("cell", "")))
                and obs.get("row_key") == row["row_key"]
                and obs.get("label") == row["label"]
                and obs.get("period_id")
                and (not row.get("axis_ids") or axis_id in row["axis_ids"])
            ):
                witnesses.append(
                    {
                        "sheet": sheet,
                        "cell": src["cell"],
                        "label": row["label"],
                        "row_key": row["row_key"],
                        "axis_id": axis_id,
                        "period_id": obs["period_id"],
                        "scenario": obs.get("scenario"),
                        "value_status": obs.get("value_status"),
                        "truncated": page.get("truncated"),
                    }
                )

    return describe(
        job, snap, args.sheet, summary, axes, linked, sections, witnesses, _MAX_SECTIONS
    )


def _axes(row, axes):
    return [
        a
        for a in axes
        if a.get("id") in (row.get("axis_ids") or [])
        and (not a.get("sheet") or norm(a["sheet"]) == norm(row["sheet"]))
    ]


def _sheet_chosen(question, sheet, task):
    if correction := task.get("period_edit"):
        return correction["anchor"]["sheet"] == sheet
    if task.get("reply"):
        return any(
            req.get("sheet") == sheet or names_sheet(req.get("sheet_question", req["quote"]), sheet)
            for req in task["requirements"]
        )
    return (
        names_sheet((requirement_for(task) or {}).get("sheet_question", question), sheet)
        or task.get("window_sheet") == sheet
        or (
            task.get("parent")
            and task.get("slot") == "sheet"
            and norm(question).strip(' .!?«»"“”') == norm(sheet)
        )
    )


def _ambiguity(question, row, task, uniqueness):
    if uniqueness["other_sheets"] and not _sheet_chosen(question, row["sheet"], task):
        return "одноимённые строки на разных листах, уточните лист"
    if not uniqueness["sheet"]:
        return "несколько строк на одном листе, уточните раздел"
    return "уточните лист"


def _chosen_section(catalog, row, question, task, section, requests=()):
    """A named section can distinguish duplicates. A table can show all of them."""
    if not section:
        return False
    siblings = [
        r
        for r in _rows(catalog, None)
        if r.get("kind") != "abstract" and norm(row["label"]) == norm(r["label"])
    ]
    named_sheet = _sheet_chosen(question, row["sheet"], task)
    if not named_sheet and any(norm(r["sheet"]) != norm(row["sheet"]) for r in siblings):
        return False
    prefix = r"""\b(?:разделе?|section)\s+[«“"']?"""
    if re.search(prefix + re.escape(norm(section)) + r"(?!\w)", norm(question)):
        return True
    sections = {
        norm(q.section)
        for q in requests
        if q.section and norm(q.sheet) == norm(row["sheet"]) and norm(q.label) == norm(row["label"])
    }
    by_section = {
        s: [
            r["row_key"]
            for r in siblings
            if norm(row["sheet"]) == norm(r["sheet"]) and s in map(norm, _path(r))
        ]
        for s in sections
    }
    covered = {keys[0] for keys in by_section.values() if len(keys) == 1}
    return len(covered) > 1 and all(
        r["row_key"] in covered for r in siblings if norm(r["sheet"]) == norm(row["sheet"])
    )


async def _find(parser, job, snap, args, st, axes, question, task, catalog, *, scoped=False):
    if task.get("reply"):
        requirements = task["requirements"]
        question = requirements[0]["quote"] if len(requirements) == 1 else args.query
    if scoped:
        question = (requirement_for(task) or {}).get("sheet_question", question)
    ranked = []
    text = without_titles(question or args.query)
    wanted = requested_perimeters(text)
    queries = [args.query, *args.alternatives]
    for row in _rows(catalog, args.sheet):
        if task.get("window_sheet") and row["sheet"] != task["window_sheet"]:
            continue
        if row.get("kind") == "abstract" or (
            args.section and norm(args.section) not in [norm(s) for s in _path(row)]
        ):
            continue
        rank = rank_candidate(row, queries)
        if rank and (
            qualifier_conflict(text, row["label"]) or qualifier_conflict(args.query, row["label"])
        ):
            rank = 1
        if rank:
            ranked.append((rank, row))
    if not ranked:
        return reply("missing", {"rows": []}, missing=["В выбранной области нет совпадений"])
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            norm(pair[1]["sheet"]),
            norm(pair[1]["label"]),
            pair[1]["row_key"],
        )
    )
    # A full label may still represent multiple reports or legal entities.
    exact = [r for rank, r in ranked if rank == 3]
    single_subject = len(task.get("parts", [])) <= 1
    if scoped and question and (single_subject or task.get("reply")) and not args.sheet:
        named = {
            sheet
            for sheet in {r["sheet"] for r in exact}
            if _sheet_chosen(question, sheet, task)
            and scoped_text(question, {"sheet": sheet}, catalog) is not None
        }
        if named:
            exact = [r for r in exact if r["sheet"] in named]
    confirmed = {}
    selected = None
    if wanted:
        # Do not fetch unrestricted observations when some inputs are forbidden.
        if (
            len(wanted) == 1
            and "unsupported" not in wanted
            and len(exact) <= 6
            and not _restricted_inputs(task, text)
        ):
            for candidate in exact:
                confirmed[candidate["row_key"]] = await probe_perimeter(
                    parser, job, candidate, _scope
                )
            matches = [r for r in exact if confirmed[r["row_key"]] in wanted]
            if len(matches) == 1 and all(confirmed.values()):
                selected = matches[0]
    elif len(exact) == 1:
        selected = exact[0]
    uniqueness = _row_uniqueness(catalog, selected) if selected else {}
    if selected and scoped and single_subject and scoped_text(question, selected, catalog) is None:
        selected = None
    if selected and (task.get("question") or (scoped and question)) and not uniqueness["book"]:
        # Tool hints cannot stand in for the analyst's choice of a duplicate.
        if (not wanted or args.sheet or args.section) and not (
            uniqueness["sheet"]
            and _sheet_chosen(question, selected["sheet"], task)
            or _chosen_section(catalog, selected, question, task, args.section)
        ):
            selected = None
    ambiguous = selected is None
    ranked.sort(key=lambda pair: pair[1] is not selected)
    result = []
    for _, row in islice(ranked, args.limit):
        data = {k: row.get(k) for k in ("row_key", "label", "sheet", "axis_ids", "label_path")}
        ref = make_ref(
            "row",
            job,
            snap,
            {
                "row": data,
                "query": args.query,
                "alternatives": args.alternatives,
                "sheet": args.sheet,
                "section": args.section,
            },
        )
        # All unresolved candidates are discovery only. The model must refine (sheet/section/label).
        allowed = row is selected
        perimeter = confirmed.get(row["row_key"])
        _store(
            st["rows"],
            _MAX_ROWS_STORED,
            ref,
            {
                **data,
                "selectable": allowed,
                "uniqueness": uniqueness if allowed else {},
                **({"confirmed_perimeter": perimeter} if allowed and perimeter else {}),
            },
        )
        row_axes = _axes(row, axes)
        result.append(
            {
                "ref": ref,
                "label": row["label"],
                "sheet": row["sheet"],
                "section": _path(row),
                "selectable": allowed,
                **({"perimeter": perimeter} if perimeter else {}),
                "axes": [
                    {
                        "id": a["id"],
                        "grain": a.get("grain"),
                        "periods": [p.get("period_key") for p in a.get("periods", [])][:96],
                        "total_periods": len(a.get("periods", [])),
                    }
                    for a in row_axes[:4]
                ],
            }
        )
    reason = "Уточните подпись, лист или раздел"
    if wanted and exact:
        reason = "Не подтверждён единственный источник для запрошенного периметра"
    elif scoped and ambiguous and len({norm(r["label"]) for r in exact}) == 1:
        reason = _ambiguity(question, exact[0], task, _row_uniqueness(catalog, exact[0]))
    return reply(
        "ambiguous" if ambiguous else "ok",
        {"rows": result, "total": len(ranked), "truncated": len(result) < len(ranked)},
        missing=[reason] if ambiguous else [],
    )


def _scope(obs, row, args=None):
    src = obs.get("source") or {}
    if obs.get("row_key") != row["row_key"] or norm(src.get("sheet")) != norm(row["sheet"]):
        return False
    if norm(obs.get("label")) != norm(row["label"]) or not _CELL.fullmatch(
        str(src.get("cell", ""))
    ):
        return False
    timeline = obs.get("timeline") or {}
    axis = timeline.get("axis_id")
    if row.get("axis_ids") and axis not in row["axis_ids"]:
        return False
    if args and args.axis_id and args.axis_id != axis:
        return False
    if (
        args
        and args.currency
        and norm(args.currency) != norm((obs.get("unit") or {}).get("currency"))
    ):
        return False
    return True


async def _read(
    parser,
    job,
    snap,
    args,
    st,
    axes,
    question,
    task,
    summary,
    catalog=None,
    *,
    scoped=False,
    independent=False,
    read_limit=32,
):
    row = st["rows"].get(args.row_ref)
    if not row:
        raise Gap("Инструмент принимает только ранее выданную строку")
    if scoped and not row["selectable"] and args.row_ref in task.get("presented_refs", []):
        # An unselectable lookup reference can become usable only after the missing
        # dimension was filled and the same row is unique in the complete catalogue.
        choice = task["reply"]
        unique = _row_uniqueness(catalog, row)
        if unique["sheet"] and (
            choice["slot"] == "sheet"
            and row["sheet"] == choice["value"]
            or choice["slot"] == "row"
            and row["label"] == choice["value"]
        ):
            row = {**row, "selectable": True, "uniqueness": unique}
    if not row["selectable"]:
        raise Gap("Строка не была однозначно выбрана", "ambiguous")
    task = resolve_reply(task, question, row, catalog or [])
    index, part = subject_for(task, args, row, question, catalog or [], scoped=scoped)
    req = requirement_for(task, index) if scoped else None
    if req and "selection" in req["unresolved"]:
        raise Gap("unresolved_selection", "ambiguous")
    if scoped and not req:
        check_selection_intent(part["quote"], binary=True)
    structured = bool(task.get("parts"))
    same_text = req and req["quote"] == part["quote"]
    subject = part
    if scoped:
        subject = {
            **part,
            "quote": req["subject"] if same_text else selection_subject(part["quote"]),
        }
    check_subject(
        subject,
        row,
        catalog,
        structured,
        summary.get("sheets") or (),
        scoped=scoped,
        scoped_sheet=(req or {}).get("sheet") or task.get("window_sheet"),
    )
    if scoped:
        check_measure(subject["quote"], row["label"], catalog or ())
        if args.basis == "full_year" and (
            req["frequency_only"] if req else frequency_only(part["quote"])
        ):
            args = args.model_copy(update={"basis": None})
    part["basis"] = read_basis(part, row, args, structured, requirement=req)
    periods = list(dict.fromkeys(args.periods))
    declared = part.get("periods")
    if not structured and norm(part["quote"]) != norm(question):
        # A later calculation needs the same catalog even if the other
        # independently named series has not been fetched yet.
        st["split_question_turn"] = task["turn"]
        # A table has a shared list of periods. Each independently named clause
        # can ask for a subset of those keys.
        declared = sorted(quarter_keys(part["quote"]))
    row_axes = _axes(row, axes)
    if scoped and relative_years(periods, part["quote"], requirement=req):
        if len(row_axes) != 1:
            raise Gap("Для относительных периодов нужна одна ось календаря", "ambiguous")
        keys = [p.get("period_key") for p in row_axes[0].get("periods", [])]
        if not keys or not all(keys) or len(keys) > read_limit or len(keys) != len(set(keys)):
            raise Gap("Передайте опубликованные ключи периодов из find_rows", "ambiguous")
        periods = keys
    expected = declared or periods
    forbidden = list(
        dict.fromkeys(
            [*part.get("forbidden_inputs", []), *(req["forbidden_inputs"] if req else [])]
        )
    )
    outputs = list(
        dict.fromkeys(
            [*part.get("excluded_outputs", []), *(req["excluded_outputs"] if req else [])]
        )
    )
    banned = {
        p
        for p in set(expected).union(periods)
        if restricted(forbidden, {"period_id": p})
        or any(
            matches_period(p, entry) and restricted(forbidden, entry)
            for a in row_axes
            for entry in a.get("periods", [])
        )
    }
    if req and banned.intersection(args.periods):
        # The tool can retry with a legal page. Never silently turn a
        # request for prohibited inputs into a different successful read.
        raise Gap("Действие явно запрашивает запрещённые периоды", "ambiguous")
    local = {}
    for text in periods:
        # Request all evidenced aliases, including possible competitors. The
        # actual observation must independently confirm its own key and dates.
        if text in banned or restricted(forbidden, {"period_id": text}):
            continue
        candidates = [p for a in row_axes for p in a.get("periods", []) if matches_period(text, p)]
        if (
            declared
            and not restricted(declared, {"period_id": text})
            and not any(restricted(declared, p) for p in candidates)
        ):
            continue
        keys = {p["period_key"] for p in candidates if not restricted(forbidden, p)}
        if candidates and not keys:
            continue
        if not keys:
            keys.add(text)
        local[text] = keys
    requested = sorted(set().union(*local.values()))
    if len(requested) > 48:
        raise Gap("Слишком много возможных ключей периода", "partial")
    doc = {}
    if requested:
        doc = await parser.get_observations(
            job, row_key=row["row_key"], period_ids=requested, precedent_depth=0, limit=48
        )
    if doc.get("truncated"):
        raise Gap("FCB обрезал ряд: единственность и полнота не подтверждены", "partial")
    facts, observations, failures, states = [], [], {}, []
    covered = {}
    observed = {}
    if req:
        # An exclusion belongs to the subsequent calendar binding. It
        # cannot change the underlying page or its observation handles.
        exempt = {*forbidden, *outputs}
    else:
        exempt = waived_keys(scoped_text(part["quote"], row) or "")
    optional = {p for p in expected if p.upper() in exempt}
    for p in expected:
        aliases = [
            entry
            for axis in row_axes
            for entry in axis.get("periods", [])
            if matches_period(p, entry)
        ]
        if aliases and all(restricted(exempt, a) for a in aliases):
            optional.add(p)
    ambiguous = False
    unqualified = args.model_copy(update={"axis_id": None, "currency": None})
    legacy = args.model_copy(update={"axis_id": None})
    proposed = args.model_dump(exclude={"interpretation"})
    # Action hints can reject a mismatch, never settle a tie left by the accepted task.
    filters = {**proposed, "basis": None}
    # Both a structured task and the read action come from the planner. In
    # scoped mode neither can make a second published scenario disappear.
    constraints = part
    if scoped:
        constraints = {"quote": req["source"] if same_text else selection_source(part["quote"])}
    for text, keys in local.items():
        options = [
            o
            for o in doc.get("observations") or []
            if o.get("period_id") in keys
            and _scope(o, row, unqualified if structured or scoped else legacy)
            and matches_period(text, o)
            and restricted(expected, o)
            and not restricted(forbidden, o)
            and consistent(o, row, constraints, row_axes, requirement=req)
            and (scoped or structured or matches_dimensions(o, {**filters, "interval": None}))
        ]
        if len(options) != 1:
            ambiguous |= len(options) > 1
            failures[text] = "несколько наблюдений" if options else "нет данных в указанной области"
            continue
        o = options[0]
        if (
            not _scope(o, row, args)
            or not matches_dimensions(o, filters)
            or (scoped and not matches_dimensions(o, part))
        ):
            failures[text] = "выбор действия расходится с подтверждённой областью"
            continue
        if not part["basis"] and args.basis and args.basis not in verified_bases(o):
            failures[text] = "не подтверждён базис периода"
            continue
        observed[text] = o
        period = o["period_id"]
        src = o["source"]
        unit = o.get("unit") or {}
        timeline = o.get("timeline") or {}
        val, status = o.get("value"), o.get("value_status")
        if status not in {"cached", "zero_explicit"} or val in (None, "", "—", "–", "-"):
            states.append(
                {"period_id": period, "cell": src["cell"], "value_status": status, "value": val}
            )
            failures[text] = f"{status or 'нет статуса'}; это не ноль"
            continue
        c = {
            "job_id": job,
            "snapshot": snap,
            "sheet": row["sheet"],
            "cell": src["cell"],
            "row_key": row["row_key"],
            "label": row["label"],
            "label_path": _path(row),
            "period_id": period,
            "unit": unit,
            "scale_factor": o.get("scale_factor"),
            "value": val,
            "value_status": status,
            "timeline": timeline,
            "scenario": scene(o),
            "phase": phase_and_scenario(o)[0],
            **{k: o[k] for k in ("report", "perimeter") if o.get(k)},
        }
        display = requested_money_display(
            scoped_text(part["quote"], c) or "", c, scoped=scoped, requirement=req
        )
        if display is False:
            failures[text] = "не подтверждены запрошенная валюта или масштаб"
            continue
        ref = make_ref("obs", job, snap, c)
        covered.update({p: ref for p in expected if matches_period(p, c)})
        unique_period = (
            sum(
                o.get("period_id") in keys and _scope(o, row, unqualified)
                for o in doc.get("observations") or []
            )
            == 1
        )
        _store(
            st["obs"],
            _MAX_OBS_STORED,
            ref,
            {
                "citation": c,
                "turn": task.get("turn"),
                "usable": True,
                "row_scope": row.get("uniqueness") or {},
                "period_unique": unique_period,
            },
        )
        scale_words = {"k": "тыс.", "m": "млн", "bn": "млрд", "unit": ""}
        scale = scale_words.get(unit.get("scale"), unit.get("scale") or "")
        u = " ".join(str(s) for s in [scale, unit.get("currency") or unit.get("kind")] if s)
        presented = display or f"{val} {u}"
        if any(item["ref"] == ref for item in observations):
            raise Gap("Повторное чтение одного периода под разными ключами", "ambiguous")
        observations.append({"ref": ref, **c})
        if restricted(exempt, c):
            optional.update(p for p in expected if matches_period(p, c))
        if restricted(outputs, c):
            continue
        facts.append(
            {
                "text": f"{source_label(c)}, {period}: {presented} ({src['sheet']}!{src['cell']}).",
                "part": index,
                "period_unique": unique_period,
                "citations": [c],
            }
        )
    count = req["year_count"] if req else requested_year_count(part["quote"]) if scoped else None
    if (
        scoped
        and ((req["annual_values"] if req else annual_values(part["quote"])) or count)
        and any(not annual_frequency(o, row_axes) for o in observed.values())
    ):
        raise Gap("Не подтверждена годовая частота выбранного ряда", "ambiguous")
    # A new undated series needs complete coverage. Its frequency alone
    # cannot reset a previously confirmed selection in a continuation.
    full = scoped and (
        (req["all_years"] if req else all_years(part["quote"]))
        or count
        or (
            independent
            and (req["undated_annual_series"] if req else undated_annual_series(part["quote"]))
        )
    )
    if observed and (full or needs_calendar(req, independent=independent)):
        published = published_window(expected, row_axes, observed, part["quote"], requirement=req)
        if not published:
            raise Gap("Не подтверждён полный календарь выбранного ряда", "ambiguous")
        # published_window established one axis among the observed points.
        axis_id = next(iter(observed.values()))["timeline"]["axis_id"]
        check_horizon_axis(row, row_axes, axis_id, part["quote"], requirement=req)
        if full:
            expected = published
    coverage = {
        "part": index,
        "row_key": row["row_key"],
        "sheet": row["sheet"],
        "label": row["label"],
        "snapshot": snap,
        "expected": expected,
        "required": [p for p in expected if p not in optional],
        "bound": covered,
        "unavailable": [p for p in expected if p not in covered and p not in banned],
        "forbidden_inputs": forbidden,
        "excluded_outputs": outputs,
        "dimensions": {
            key: part.get(key, proposed[key])
            for key in (
                "phase",
                "scenario",
                "perimeter",
                "report",
                "basis",
                "interval",
                "axis_id",
                "currency",
            )
            if part.get(key, getattr(args, key))
        },
    }
    observed_axes = {o["timeline"].get("axis_id") for o in observations}
    if len(observed_axes) == 1 and None not in observed_axes:
        coverage["dimensions"]["axis_id"] = observed_axes.pop()
    scenarios = {phase_and_scenario(o)[1] for o in observations}
    if len(scenarios) == 1 and None not in scenarios:
        coverage["dimensions"]["scenario"] = scenarios.pop()
    gaps = {
        p: f"{p}: точка поручения не прочитана" for p in coverage["unavailable"] if p not in local
    }
    missing = [f"{p}: {reason}" for p, reason in failures.items()]
    saved = {}
    binding = None
    if scoped:
        saved = save_scope(
            st,
            job,
            snap,
            coverage,
            row_axes,
            observed,
            question,
            task,
            missing=[*missing, *gaps.values()],
            requested=local,
            independent=independent,
        )
        if refs := saved.get("refs"):
            series = st["series"][refs["series_ref"]]
            coverage = series["coverage"]
            covered = coverage["bound"]
            binding = series.get("binding")
            if binding:
                # Reconcile this page's diagnostic with the full accepted selection.
                # An unread required point survives. An excluded blank is irrelevant.
                unknown = set(coverage["unavailable"])
                missing = [
                    f"{p}: {reason}"
                    for p, reason in failures.items()
                    if p in unknown or local[p] & unknown
                ]
                for key in unknown:
                    if key not in local:
                        gaps[key] = f"{key}: точка поручения не прочитана"
    for entry in observations:
        st["obs"][entry["ref"]]["coverage"] = coverage
    for fact in facts:
        fact["coverage"] = coverage
        if req:
            fact["revision"] = req["revision"]
        fact["missing_keys"] = [p for p in coverage["required"] if p not in covered]
    missing.extend(gaps[p] for p in coverage["unavailable"] if p in gaps)
    if not local:
        missing.append("В запросе нет разрешённых периодов этой части поручения")
    status = ("partial" if facts else "ambiguous" if ambiguous else "missing") if missing else "ok"
    if scoped:
        refs, keys = display_selection(st, saved, part["quote"], requirement=req)
        if binding and outputs:
            visible = binding["required"] if keys is None else keys
            keys = [
                k
                for k in visible
                if not restricted(outputs, {"period_id": k})
                and not any(
                    matches_period(k, p) and restricted(outputs, p)
                    for axis in row_axes
                    for p in axis.get("periods", [])
                )
            ]
        for fact in facts:
            if binding and binding.get("excluded"):
                fact["selection_exclusions"] = list(binding["excluded"])
            if refs:
                fact["refs"] = refs
            if keys is not None:
                fact["display_periods"] = keys
    return reply(
        status,
        {
            "observations": observations,
            "unavailable_observations": states,
            "coverage": coverage,
            **saved,
        },
        facts=facts,
        missing=missing,
    )


async def _formula(parser, job, snap, args, st):
    existing = st["obs"].get(args.observation_ref)
    if not existing:
        raise Gap("Нужна ссылка на проверенное наблюдение")
    if "lineage" in existing:
        raise Gap("Для Excel-формулы нужна исходная ячейка, а не вычисленный результат")
    c = existing["citation"]
    if args.view != "formula":
        return await inspect_links(parser, job, args.view, c)
    doc = await parser.get_observations(
        job, row_key=c["row_key"], period_ids=[c["period_id"]], precedent_depth=1, limit=48
    )
    matches = [
        o
        for o in doc.get("observations", [])
        if (o.get("row_key"), o.get("period_id"), o.get("source"), o.get("value"))
        == (c["row_key"], c["period_id"], {"sheet": c["sheet"], "cell": c["cell"]}, c["value"])
    ]
    if doc.get("truncated") or len(matches) != 1:
        raise Gap("Исходная ячейка не подтверждена повторным чтением", "unavailable")
    formula = matches[0].get("formula") or {}
    raw = formula.get("text")
    if not raw:
        return reply("missing", missing=["FCB не опубликовал формулу этой ячейки"])
    refs = [p for p in formula.get("precedents") or [] if p.get("depth") == 1]
    selected = [str(p["cell"]) for p in refs if p.get("cell")][:24]
    total = formula.get("precedents_total")
    # FCB may publish bare Excel addresses (cell=node.addr) in observation projections.
    # Never implicitly attach those inputs to the formula's sheet. The graph route publishes
    # the edge plus both sheet-qualified node identities for inspect_formula(view=precedents).
    qualified = all(
        addr.rpartition("!")[0] and _CELL.fullmatch(addr.rpartition("!")[2]) for addr in selected
    )
    complete = bool(selected) and qualified and isinstance(total, int) and total == len(selected)
    codes = "; ".join(selected)
    formula_text = str(raw)[:1000]
    text = f"{c['sheet']}!{c['cell']}: {formula_text}. Прямые ссылки: {codes or 'не опубликованы'}."
    if not qualified:
        text += " Лист входной ячейки не подтверждён: нужен граф прямых ссылок."
    text += " Список ссылок не устанавливает, какая ветвь формулы исполнилась."
    return reply(
        "ok" if complete and len(str(raw)) <= 1000 else "partial",
        {"direction": "precedents", "formula": formula_text, "addresses": selected},
        facts=[{"text": text, "citations": [c]}],
        missing=[]
        if complete and len(str(raw)) <= 1000
        else ["Полнота формулы/ссылок не доказана"],
    )


async def _table(
    parser,
    job,
    snap,
    args,
    st,
    axes,
    question,
    task,
    summary,
    catalog,
    *,
    scoped=False,
    independent=False,
):
    if len(args.rows) * len(args.periods) > 24:
        raise Gap("Слишком много пар строка × период")
    if len(set(map(norm, args.periods))) != len(args.periods):
        raise Gap("Периоды в таблице должны быть уникальны")
    groups, facts, gaps = [], [], []
    for query in args.rows:
        matches = [
            r
            for r in _rows(catalog, query.sheet)
            if r.get("kind") != "abstract"
            and norm(r["label"]) == norm(query.label)
            and (not query.section or norm(query.section) in map(norm, _path(r)))
        ]
        scope = {"sheet": query.sheet, "label": query.label, "section": query.section}
        number = query.part or 1
        goals = task.get("parts") or []
        goal = goals[number - 1] if number <= len(goals) else {}
        keys = goal.get("periods") or args.periods
        unresolved = {
            **scope,
            "snapshot": snap,
            "part": number,
            "expected": keys,
            "unavailable": [p for p in keys if p not in goal.get("forbidden_inputs", [])],
            "forbidden_inputs": goal.get("forbidden_inputs", []),
            "excluded_outputs": goal.get("excluded_outputs", []),
        }
        uniqueness = _row_uniqueness(catalog, matches[0]) if len(matches) == 1 else {}
        # A planner can also ask for an exact table row without calling find_rows.
        # In a graph turn its sheet argument alone cannot resolve a duplicate.
        unproven = (
            (task.get("question") or (scoped and question))
            and uniqueness.get("book") is False
            and not (uniqueness["sheet"] and _sheet_chosen(question, query.sheet, task))
            and not _chosen_section(catalog, matches[0], question, task, query.section, args.rows)
        )
        if len(matches) != 1 or unproven:
            status = "ambiguous" if matches else "missing"
            reason = "несколько строк" if matches else "строка не найдена в указанной области"
            if scoped and matches:
                reason = _ambiguity(
                    question, matches[0], task, uniqueness or _row_uniqueness(catalog, matches[0])
                )
            groups.append({**scope, "status": status, "reason": reason, "coverage": unresolved})
            gaps.append(f"{query.sheet} / {query.label}: {reason}")
            continue
        row = matches[0]
        record = {k: row.get(k) for k in ("row_key", "label", "sheet", "axis_ids", "label_path")}
        ref = make_ref("row", job, snap, {"exact": record, "scope": scope})
        _store(
            st["rows"],
            _MAX_ROWS_STORED,
            ref,
            {**record, "selectable": True, "uniqueness": uniqueness},
        )
        try:
            res = await _read(
                parser,
                job,
                snap,
                Read(
                    row_ref=ref,
                    periods=args.periods,
                    **query.model_dump(exclude={"sheet", "label", "section"}),
                ),
                st,
                axes,
                question,
                task,
                summary,
                catalog,
                scoped=scoped,
                independent=independent,
                read_limit=min(12, 24 // len(args.rows)),
            )
        except Gap as exc:
            res = reply(exc.status, missing=[exc.reason])
        compact = [
            {k: o[k] for k in ("ref", "period_id", "cell", "value", "value_status")}
            for o in res["data"].get("observations", [])
        ]
        groups.append(
            {
                **scope,
                "ref": ref,
                "status": res["status"],
                "coverage": res["data"].get("coverage", unresolved),
                **({"refs": res["data"]["refs"]} if "refs" in res["data"] else {}),
                "observations": compact,
                "unavailable": res["data"].get("unavailable_observations", []),
            }
        )
        # A returned _read fact is exactly one certified observation; other
        # absent cells are reported below, not a weakening of that observation.
        facts.extend(
            {**fact, "partial": bool(fact["coverage"]["unavailable"])} for fact in res["facts"]
        )
        gaps.extend(f"{query.sheet} / {query.label}: {g}" for g in res["missing"])
    status = (
        (
            "partial"
            if facts
            else "ambiguous"
            if any(g["status"] == "ambiguous" for g in groups)
            else "missing"
        )
        if gaps
        else "ok"
    )
    return reply(status, {"rows": groups}, facts=facts, missing=gaps)


def _calculate_batch(args, st, job, snap, question, task, catalog):
    if sum(len(step.refs) for step in args.calculations) > 64:
        raise Gap("Слишком много операндов в пакете")
    original = set(st["obs"])
    steps, proofs, gaps = [], [], []
    incomplete = set()

    def step_number(token):
        return int(token[1:]) if re.fullmatch(r"@[1-9][0-9]?", token) else None

    def resolve(token):
        if token in original:
            return token
        n = step_number(token)
        if n and n <= len(steps) and steps[n - 1].get("ref"):
            return steps[n - 1]["ref"]
        raise Gap("Операнд не выдан или предыдущий шаг не вернул число")

    for i, step in enumerate(args.calculations, 1):
        try:
            update = {"refs": [resolve(token) for token in step.refs]}
            if step.threshold_ref:
                update["threshold_ref"] = resolve(step.threshold_ref)
            result = calculate(
                step.model_copy(update=update), st, job, snap, question, task, catalog
            )
        except Gap as exc:
            result = reply(exc.status, missing=[exc.reason])
        steps.append({"index": i, "status": result["status"], **result["data"]})
        proofs.append(result["facts"])
        if step.operation == "sum" and result["status"] != "ok":
            incomplete.add(i)
        gaps.extend(f"Шаг {i}: {g}" for g in result["missing"])
    # The inputs of a rejected sum cannot establish that sum at finish.
    # Follow only explicit backward dependencies, leaving independent facts intact.
    for i in range(len(steps), 0, -1):
        if i in incomplete:
            for token in args.calculations[i - 1].refs:
                n = step_number(token)
                if n and n < i:
                    incomplete.add(n)
    facts = [
        {
            **fact,
            "partial": i in incomplete or steps[i - 1]["status"] != "ok",
            "incomplete_sum": i in incomplete,
        }
        for i, proof in enumerate(proofs, 1)
        for fact in proof
    ]
    return reply(
        ("partial" if facts else "invalid") if gaps else "ok",
        {"steps": steps},
        facts=facts,
        missing=gaps,
    )
