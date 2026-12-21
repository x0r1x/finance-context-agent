"""A second, independently checkpointed graph. Agent proposes; Python authorizes and renders."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.pending_op import BOOK_READY, remove_book_build
from finance_context_agent.v2 import replay
from finance_context_agent.v2.admission import (
    Interpreted,
    admit,
    check_completion,
    input_blocked,
    unsafe_inputs,
)
from finance_context_agent.v2.argument_hints import argument_hint
from finance_context_agent.v2.books import allowed, books
from finance_context_agent.v2.clarification import (
    choice_refs,
    inspect_before_asking,
    keep_independent_parts,
    last_direct_cell,
    named_scope,
    orphaned_choice,
    paused_task,
    recovery_finish_matches,
    recovery_query_matches,
    recovery_result_matches,
)
from finance_context_agent.v2.clarification_reply import BOUND_SLOTS, check_prompt
from finance_context_agent.v2.continuation import check_display, interrupted, reconcile_reads
from finance_context_agent.v2.focus import (
    main_series,
    pin_scopes,
    previous_focus,
    remember,
    saved_scopes,
)
from finance_context_agent.v2.part_revision import (
    available_parts,
    fact_hints,
    remember_parts,
    retained_facts,
)
from finance_context_agent.v2.pending import has_unfinished_analysis
from finance_context_agent.v2.prompts import SCOPED, SELECTED_BOOK_SYSTEM, SYSTEM
from finance_context_agent.v2.protocol import (
    adapt_reply_finish,
    complete,
    decode,
    exchange,
    finish_output,
    proposed_ids,
    render,
)
from finance_context_agent.v2.reply_resolution import ACCEPTED, propose_reply
from finance_context_agent.v2.runtime import Finish, ToolContext, canonical, configured_tools, token
from finance_context_agent.v2.session import cancel_prompt, preceding_prompt
from finance_context_agent.v2.state import State
from finance_context_agent.v2.task import accept_task, after_read, check_answer, initial_task
from finance_context_agent.v2.tools.analysis import (
    arm_submission,
    pending_profiles,
    resume_analysis,
    resume_parked,
)
from finance_context_agent.v2.tools.data import (
    confirm_publication,
    names_new_subject,
    resume_prompt,
)
from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.scoped_compute import parameters
from finance_context_agent.v2.verify import assert_explicit_period, check_meaning

_UPSTREAM = (ModelError, FasError, ParserError, TimeoutError)


def _handles(data):
    """Model-visible bounded selections from the previous turn, not previous evidence IDs."""
    items = []

    def walk(value):
        if len(items) >= 18:
            return
        if isinstance(value, list):
            for child in value:
                walk(child)
        elif isinstance(value, dict):
            hint = {
                k: v
                for k, v in value.items()
                if (
                    k
                    in {
                        "ref",
                        "row_ref",
                        "observation_ref",
                        "book_ref",
                        "report_ref",
                        "view_ref",
                        "execution_ref",
                        "label",
                        "sheet",
                        "period_id",
                    }
                )
                and isinstance(v, str)
            }
            if any(k.endswith("ref") for k in hint):
                items.append(hint)
            for sub in value.values():
                if isinstance(sub, (list, dict)):
                    walk(sub)

    walk(data)
    return items


def _finish_version(s, ctx, args, facts):
    """Match the checked answer across the durable finish → verify boundary."""
    return token(
        "finish_",
        ctx.job_id,
        s["turn_id"],
        ctx.question,
        ctx.state.get("fcb_etag"),
        ctx.task,
        args,
        facts,
    )


def _end(code):
    # A partial fact from an unrelated intermediate action must not masquerade as the answer.
    out = {**finish_output([], ["v2:" + code]), "outcome": "check"}
    if code in {"model_budget", "finish_required", "repair_limit"}:
        out["draft"] = (
            "Не удалось проверить ответ в пределах этого хода. Это не означает, что данных нет."
        )
    elif code in {
        "gateway_unavailable",
        "operation_unavailable",
        "operation_not_available",
        "verification_unavailable",
    }:
        out["draft"] = (
            "Ответ не проверен: сервис временно недоступен. Отсутствие данных не установлено."
        )
    return out


def _report_output(out: dict) -> dict:
    return finish_output(
        out.get("facts", []), [] if out["status"] == "ok" else ["v2:operation_incomplete"]
    )


def _prior_ids(s: State) -> list[str]:
    # A checkpoint created before the ID ledger may resume in the middle of a turn.
    if "call_ids" in s:
        return list(s["call_ids"])
    ids = [c["id"] for m in s.get("transcript", []) for c in m.get("tool_calls", ()) if c.get("id")]
    if s.get("call", {}).get("id"):
        ids.append(s["call"]["id"])
    return ids


def build_v2_graph(parser, model, checkpointer, settings, *, registry, fas=None, tools=None):
    # Existing checkpoints without the additive mode field predate saved selections.
    # Both formats share the same graph, rights, recovery and verification.
    registries = {
        "refs": tools if tools is not None else configured_tools(),
        "scope": tools if tools is not None else configured_tools(scoped=True),
    }
    schemas = {mode: registry.schemas() for mode, registry in registries.items()}
    wire = settings.v2_tool_mode

    def mode(s):
        return s.get("compute_mode", "refs" if s.get("engine") else settings.v2_compute_mode)

    def context(s, cfg):
        identity = cfg["configurable"]
        action = s.get("call") or {}
        key = token(
            "act_",
            identity["thread_id"],
            s["turn_id"],
            s.get("job_id", ""),
            action.get("name"),
            # FAS binds the validated profile and selected snapshot in prepare().
            # Raw model arguments can spell optional fields as absent or null.
            None if action.get("name") == "run_analysis" else action.get("args"),
        )
        question = s["question"]
        if s.get("clarification"):
            question += "\n" + s["clarification"]
        return ToolContext(
            parser,
            registry,
            fas,
            settings,
            identity["client"],
            identity["user_id"],
            identity["thread_id"],
            s.get("job_id", ""),
            dict(s.get("memory") or {}),
            question,
            s["turn_id"],
            action.get("id", ""),
            key,
            s.get("task", {}),
        )

    async def prepare(s: State, config: RunnableConfig):
        profile = mode(s)
        tools = registries[profile]
        specs = schemas[profile]
        ctx = context(s, config)
        initial_ids = []
        initial_budget = 0

        def usage():
            return {
                "budget": initial_budget,
                "call_ids": initial_ids,
                "repairs": max(0, initial_budget - 1),
            }

        def cleared_prompt(memory):
            return {
                **usage(),
                "task": {},
                "preceding_prompt": {},
                "memory": memory,
                "facts": {},
                "steps": [],
                "transcript": [],
                "seen": [],
                "call": {},
                "last_direct_cell": None,
                "deferred_ask": {},
                "recovered_scope": {},
                "user_question": "",
            }

        async def propose(pending, *, error=None):
            nonlocal initial_budget
            # Reserve a read, finish and verification even after repairing a quote.
            limit = settings.v2_research_calls if mem.get("fas_v2") else settings.v2_model_calls
            deadline = config["configurable"].get("v2_deadline")
            if (
                limit - initial_budget < 4
                or not ctx.question.strip()
                or settings.v2_suspended
                or deadline is not None
                and asyncio.get_running_loop().time() >= deadline
            ):
                return None
            initial_budget += 1
            try:
                async with asyncio.timeout_at(deadline):
                    call_id, proposal = await propose_reply(model, wire, pending, error=error)
            except (ModelError, TimeoutError, TypeError, KeyError, ValueError):
                return None
            if call_id in initial_ids:
                return None
            initial_ids.append(call_id)
            return proposal

        mem = ctx.state
        build = s.get("pending_op", {})
        if build.get("kind") == "book_build":
            waiting_job = build.get("job_id")
            if waiting_job not in await allowed(ctx):
                return {**_end("book_not_available"), "facts": {}, "transcript": []}
            status = s.get("pending_view", {}).get("status")
            if status not in BOOK_READY:
                terminal = status in {"failed", "cancelled", "expired", "not_found"}
                return {
                    **_end("parse_failed" if terminal else "parse_pending"),
                    "draft": "Разбор книги не завершён; значения пока не подтверждены.",
                    "pending_op": remove_book_build(build, waiting_job) if terminal else build,
                }
            updated = remove_book_build(build, waiting_job)
            # An upload with several books must not choose the first without confirmation.
            if updated or (ctx.job_id and ctx.job_id != waiting_job):
                return {
                    **_end("choose_an_available_book"),
                    "pending_op": updated,
                    "draft": "Уточните, какую книгу открыть.",
                }
            ctx.job_id = waiting_job
        if ctx.job_id and ctx.job_id not in await allowed(ctx):
            return {**_end("book_not_available"), "facts": {}, "transcript": []}
        if ctx.job_id and mem.get("active_job") != ctx.job_id:
            if has_unfinished_analysis(mem):
                return _end("finish_pending_analysis_before_switch")
            mem = {"active_job": ctx.job_id}
        try:
            prior_owner = mem.get("data_v2", {}).get("identity")
            if (
                profile == "scope"
                and prior_owner
                and prior_owner[:4] != [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id]
            ):
                raise Gap("stale_clarification", "unavailable")
            task = initial_task(s, ctx.job_id)
            subjects = task.get("parts", [])
            if settings.v2_suspended and s["question"].strip():
                return {**_end("engine_suspended"), "facts": {}, "transcript": [], "memory": mem}
            if profile == "scope" and "cancelled_options" in mem and ctx.question.strip():
                if (
                    orphaned_choice(ctx.question, mem["cancelled_options"])
                    or input_blocked(ctx.question)
                    or not await names_new_subject(ctx)
                ):
                    return {
                        **cleared_prompt(mem),
                        "outcome": "ask_user",
                        "user_question": "Предыдущий запрос отменён. Что проверить в книге?",
                        "gaps": [],
                        "citations": [],
                        "satisfactory": False,
                    }
                mem.pop("cancelled_options")
            if profile == "scope" and input_blocked(ctx.question):
                # Even resuming an old choice would query the publication. Pause before
                # that lookup, and before exposing saved handles or values to a planner.
                if task.get("open"):
                    check_prompt(task, [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id])
                ctx.task = initial_task({**s, "preceding_prompt": {}}, ctx.job_id)
                ctx.task = admit(replace(ctx, state={}), None)
                return {
                    **resume_ask({"slot": "inputs"}, ctx, state=mem),
                    "facts": {},
                    "transcript": [],
                    "citations": [],
                    "satisfactory": False,
                }
            if profile == "scope" and task.get("open"):
                opened = task["open"]
                task, mem = await resume_prompt(ctx, task, mem, propose=propose)
                if task.get("cancelled"):
                    return {
                        **cleared_prompt(cancel_prompt(mem, opened["options"])),
                        **_end("request_cancelled"),
                        "draft": "Запрос отменён.",
                    }
                if task.get("open") and task["slot"] in BOUND_SLOTS | {"inputs"}:
                    # No grounded answer. Do not let a planner choose a source or a date.
                    # The same owner and publication were checked above. Reissue the same
                    # options, keeping partial work private until a reply passes admission.
                    ctx.task = task
                    return {
                        **resume_ask({"slot": task["slot"]}, ctx, state=mem),
                        "facts": s.get("facts") or {},
                        **usage(),
                        "steps": [],
                        "transcript": [],
                        "citations": [],
                        "satisfactory": False,
                    }
                subjects = task.get("parts", [])
                if not task.get("reply"):
                    task.pop("open", None)
        except (Gap, *_UPSTREAM):
            return {**cleared_prompt(mem), **_end("stale_clarification")}
        focus = {
            "open_book": bool(ctx.job_id),
            "previous": previous_focus(mem, ctx.job_id),
            "main_series": mem.get("main_series", []),
            "pending_analyses": pending_profiles(mem.get("fas_v2", {})),
            "saved_analyses": [
                {"report_ref": k, "profile": v.get("profile")}
                for k, v in mem.get("fas_v2", {}).get("reports", {}).items()
            ],
            "displayed_audits": mem.get("fas_v2", {}).get("displayed_views", []),
            "issued_references": mem.get("handles", []),
        }
        carried = {}
        if profile == "scope" and ctx.job_id and mem is ctx.state:
            if task.get("reply"):
                carried = retained_facts(task, mem, (s.get("facts") or {}).values())
                if carried:
                    focus["retained_facts"] = fact_hints(carried)
            elif not task.get("parent") and (available := available_parts(ctx)):
                focus["answered_parts"] = available
        if not ctx.job_id:
            focus["instructions"] = "Use list_books if the user refers to a workbook."
        system = SYSTEM
        if profile == "scope":
            if ctx.job_id:
                focus["instructions"] = "Книга уже выбрана. Доступ подтверждён на начало хода."
                system = SELECTED_BOOK_SYSTEM
            focus["scopes"] = saved_scopes(mem)
            if mem.get("pending_selection"):
                focus["pending_selection"] = mem["pending_selection"]
            if mem.get("requested_window"):
                focus["requested_window"] = mem["requested_window"]
            focus["parameters"] = (
                {k: v for r in task["requirements"] for k, v in r["params"].items()}
                if task.get("reply")
                else parameters(s["question"])
            )
            system += SCOPED
            if task.get("reply"):
                system += ACCEPTED
        if wire != "native":
            system += (
                '\nОтвет: JSON {"name":"tool","arguments":{…}} без разметки. Действия: '
                + canonical(specs)
            )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical(
                    {
                        "question": s["question"],
                        "pending_subjects": subjects,
                        **({"accepted_reply": task["reply"]} if task.get("reply") else {}),
                        "confirmed_focus": focus,
                        "preceding_clarification_exchange": s.get("preceding_prompt", {}),
                    }
                ),
            },
        ]
        target = (s.get("replay") or {}).get("poll_target")
        analysis = mem.get("fas_v2") or {}
        if target and target not in analysis.get("parked", {}):
            mem = {**mem, "fas_v2": {**analysis, "target": target}}
        pending = bool(target or analysis.get("pending"))
        dest = "poll" if pending and tools.resume and not s["question"].strip() else "agent"
        if settings.v2_suspended and dest != "poll":
            return {**_end("engine_suspended"), "facts": {}, "transcript": [], "memory": mem}
        return {
            "engine": "v2",
            "schema_version": 2,
            "compute_mode": profile,
            "task": task,
            "job_id": ctx.job_id,
            "pending_op": {} if build.get("kind") == "book_build" else build,
            "memory": mem,
            **usage(),
            "checked_clarification": False,
            "deferred_ask": {},
            "recovered_scope": {},
            "last_direct_cell": last_direct_cell(s, mem, ctx.job_id),
            "facts": carried,
            "seen": [],
            "transcript": messages,
            "draft": "",
            "gaps": [],
            "citations": [],
            "user_question": "",
            "satisfactory": False,
            "call": {},
            "steps": [],
            "outcome": dest,
        }

    def retry(s, code, messages=None):
        count = s.get("repairs", 0) + 1
        if count > 2:
            return {**_end("repair_limit"), "repairs": count}
        history = (
            messages
            if messages is not None
            else [
                *s["transcript"],
                {"role": "user", "content": canonical({"status": "invalid", "code": code})},
            ]
        )
        return {"repairs": count, "transcript": history, "outcome": "agent"}

    async def agent(s: State, config: RunnableConfig):
        if settings.v2_suspended:
            return _end("engine_suspended")
        deferred = s.get("deferred_ask") or {}
        limit = (
            settings.v2_research_calls
            if s.get("memory", {}).get("fas_v2")
            else settings.v2_model_calls
        )
        if s["budget"] >= limit:
            return _end("model_budget")
        seq = s["budget"] + 1
        terminal = seq >= limit - 1
        specs = schemas[mode(s)]
        messages, visible = s["transcript"], specs
        if terminal:
            visible = [spec for spec in specs if spec["function"]["name"] == "finish"]
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": canonical(
                        {
                            "stage": "finalize_with_available_evidence",
                            "instruction": "Верни finish. Раздели текущий вопрос на точные цитаты. "
                            "Выбери только доказанные ответы; пробелы отметь missing=true.",
                        }
                    ),
                },
            ]
        prior_ids = _prior_ids(s)
        updated_ids = prior_ids
        try:
            async with asyncio.timeout_at(config["configurable"].get("v2_deadline")):
                response = await complete(
                    model, messages=messages, tools=visible if wire == "native" else None
                )
            updated_ids = [*prior_ids, *proposed_ids(response)]
            call = decode(response, wire, seq, seen_ids=prior_ids)
            if terminal and call["name"] != "finish":
                result = (
                    resume_ask(deferred, context(s, config))
                    if deferred
                    else _end("finish_required")
                )
                return {**result, "budget": seq}
        except _UPSTREAM:
            return {**_end("gateway_unavailable"), "budget": seq}
        except (TypeError, KeyError, ValueError):
            result = (
                resume_ask(deferred, context(s, config)) if deferred else retry(s, "invalid_action")
            )
            return {**result, "budget": seq, "call_ids": updated_ids}
        return {"budget": seq, "call": call, "call_ids": updated_ids, "outcome": "execute"}

    def result_fields(s, out, key, *, action=None):
        status = out.get("status")
        if status not in (
            "ok",
            "partial",
            "ambiguous",
            "missing",
            "pending",
            "invalid",
            "unavailable",
        ):
            raise ValueError("invalid_adapter_status")
        facts = dict(s["facts"])
        ids = []
        for index, f in enumerate((out.get("facts") or [])[:48]):
            if not isinstance(f.get("text"), str) or not f["text"]:
                continue
            fid = token("fact_", s["turn_id"], key, index)
            # A failing sibling read/calculation is not evidence that a returned cell is
            # partial. Only these two server handlers establish completeness per fact.
            individual = action in {"read_table", "compute_batch"} and f.get("partial") is False
            partial = bool(f.get("partial")) or (
                status != "ok" and not (status == "partial" and individual)
            )
            facts[fid] = {
                **f,
                "partial": partial,
                "direct_read": action in {"read_series", "read_table"},
                **({"table_read": key} if action == "read_table" else {}),
            }
            ids.append(fid)
        data = {
            "status": status,
            **({"code": out["code"]} if "code" in out else {}),
            "data": out.get("data"),
            "missing": out.get("missing", []),
            "fact_refs": ids,
            "facts": [{"ref": i, "text": facts[i]["text"][:640]} for i in ids],
        }
        if len(canonical(data)) > 20000:
            data = {"status": "partial", "missing": ["narrow_the_request"], "fact_refs": []}
            facts = dict(s["facts"])
        return facts, data

    async def execute(s: State, config: RunnableConfig):
        tools = registries[mode(s)]
        call = s["call"]
        name = call["name"]

        def invalid(code, **details):
            result = {"status": "invalid", "code": code, **details}
            return retry(
                s,
                code,
                [*s["transcript"], *exchange(call, result, wire)],
            )

        deferred = s.get("deferred_ask") or {}
        ctx = context(s, config)
        if ctx.job_id and ctx.job_id not in await allowed(ctx):
            return _end("book_not_available")
        if settings.v2_suspended:
            return _end("engine_suspended")
        if deferred and name not in deferred["allow"]:
            return resume_ask(deferred, ctx)
        if name not in tools.specs:
            return invalid("unknown_action")
        try:
            args = tools.specs[name][0].model_validate(call["args"], strict=True)
        except ValidationError as exc:
            if deferred:
                return resume_ask(deferred, ctx)
            details = {}
            if mode(s) == "scope":
                details = argument_hint(name, call["args"], schemas["scope"], exc)
            return invalid("arguments_do_not_match_schema", **details)
        if deferred and not recovery_query_matches(deferred, name, args):
            return resume_ask(deferred, ctx)
        try:
            # Data actions have a single admission point in execute_data, shared
            # with direct adapters. A pause has no adapter, so admit it here.
            if (
                name == "finish"
                and mode(s) == "scope"
                and any(f.get("scoped") for f in s["facts"].values())
            ):
                # Includes an old in-flight checkpoint created before admission.
                ctx.task = admit(ctx, args)
            elif name == "clarify" and mode(s) == "scope":
                ctx.task = admit(ctx, args)
            elif not isinstance(args, Interpreted):
                ctx.task = accept_task(
                    ctx.task, getattr(args, "task", None), ctx.question, scoped=mode(s) == "scope"
                )
        except ValueError as exc:
            return invalid(str(exc))
        if name == "finish":
            parts = Finish.model_validate(call["args"])
            if mode(s) == "scope":
                pending = [r for r in ctx.task.get("requirements", []) if r.get("open_criteria")]
                # A failed lookup alone must not open a dialogue that captures the
                # next request. Ask on a claim of completeness or an unproved goal.
                if pending and (
                    not any(p.missing for p in parts.parts)
                    or not any(p.refs for p in parts.parts)
                    and any(r.get("proposal") for r in pending)
                ):
                    return resume_ask({"slot": "method"}, ctx)
            try:
                if mode(s) == "scope":
                    parts = adapt_reply_finish(ctx.task, parts, s["facts"])
                render(parts, s["question"], s["facts"], task=ctx.task)
                checked = check_answer(
                    {**ctx.task, "scoped": mode(s) == "scope"}, parts, s["facts"]
                )
                assert_explicit_period(parts, checked, task=ctx.task)
                if mode(s) == "scope":
                    check_completion(ctx.task, parts, checked)
                    check_display(
                        ctx.state, s["question"], parts, checked, s["turn_id"], task=ctx.task
                    )
                scope = s.get("recovered_scope") or {}
                if scope:
                    parts = keep_independent_parts(scope, parts, s["facts"])
                    if not recovery_finish_matches(scope, parts, s["facts"]):
                        return resume_ask(scope, ctx)
            except ValueError as exc:
                return invalid(str(exc))
            finished = {**call, "args": parts.model_dump()}
            if mode(s) == "scope" and ctx.task.get("requirements"):
                finished["checked_version"] = _finish_version(s, ctx, finished["args"], checked)
            return {
                "outcome": "verify",
                "task": ctx.task,
                "call": finished,
                "facts": checked,
            }
        if name == "clarify":
            scoped = mode(s) == "scope"
            if scoped and ctx.task.get("reply", {}).get("slot") == args.slot and not s["steps"]:
                return invalid("clarification_already_answered", accepted_reply=ctx.task["reply"])
            if not scoped:
                ctx.task = {**ctx.task, "awaiting": args.slot}
            prompt = {"slot": args.slot} if scoped else {"question": args.question}
            limit = (
                settings.v2_research_calls if ctx.state.get("fas_v2") else settings.v2_model_calls
            )
            hint = inspect_before_asking(s, ctx, args.slot, limit, tools)
            if hint:
                allow = hint.pop("allow")
                return {
                    "user_question": "",
                    "checked_clarification": True,
                    "task": ctx.task,
                    "deferred_ask": {**prompt, "allow": allow, **hint},
                    "transcript": [
                        *s["transcript"],
                        *exchange(call, {"status": "check_before_asking", **hint}, wire),
                    ],
                    "outcome": "agent",
                }
            return resume_ask(prompt, ctx)
        return await execute_tool(s, ctx, args, call, invalid, deferred)

    async def verify(s: State, config: RunnableConfig):
        tools = registries[mode(s)]
        ctx = context(s, config)
        if ctx.job_id and ctx.job_id not in await allowed(ctx):
            return _end("book_not_available")
        if settings.v2_suspended:
            return _end("engine_suspended")
        parts = Finish.model_validate(s["call"]["args"])
        if mode(s) == "scope" and unsafe_inputs(ctx.task.get("requirements", [])):
            return _end("unverified_saved_task")
        version = s["call"].get("checked_version")
        if version and version != _finish_version(s, ctx, s["call"]["args"], s["facts"]):
            return _end("unverified_saved_task")
        requirements = ctx.task.get("requirements", [])
        if mode(s) == "scope" and (
            ctx.task.get("reply")
            or (
                not version
                or not requirements
                or any("operation_evidence" not in r for r in requirements)
            )
            and any(f.get("scoped") for f in s["facts"].values())
        ):
            # A valid old finish token only establishes that its contents are
            # unchanged. Recheck the goals under the current admission contract.
            try:
                ctx.task = admit(ctx, parts)
                parts = adapt_reply_finish(ctx.task, parts, s["facts"])
                render(parts, s["question"], s["facts"], task=ctx.task)
                checked = check_answer(ctx.task, parts, s["facts"])
                assert_explicit_period(parts, checked, task=ctx.task)
                check_completion(ctx.task, parts, checked)
                check_display(ctx.state, s["question"], parts, checked, s["turn_id"], task=ctx.task)
                s = {**s, "facts": checked}
            except (KeyError, ValueError):
                return _end("unverified_saved_task")
        limit = settings.v2_research_calls if ctx.state.get("fas_v2") else settings.v2_model_calls
        if s["budget"] >= limit:
            return _end("model_budget")
        ids = _prior_ids(s)
        try:
            async with asyncio.timeout_at(config["configurable"].get("v2_deadline")):
                supported = await check_meaning(
                    model,
                    wire,
                    s["question"],
                    s["clarification"],
                    parts,
                    s["facts"],
                    s["budget"] + 1,
                    prior=previous_focus(ctx.state, ctx.job_id),
                    preceding=s.get("preceding_prompt"),
                    seen_ids=ids,
                )
                if (
                    supported
                    and any(part.refs for part in supported.parts)
                    and mode(s) == "scope"
                    and (
                        ctx.task.get("reply_identity")
                        or ctx.task.get("period_edit")
                        or any(r.get("edit") for r in ctx.task.get("requirements", []))
                    )
                ):
                    await confirm_publication(ctx)
        except (Gap, *_UPSTREAM):
            return {**_end("verification_unavailable"), "budget": s["budget"] + 1}
        except (TypeError, ValueError, KeyError):
            supported = None
        if supported is None:
            messages = [
                *s["transcript"],
                *exchange(
                    s["call"],
                    {"status": "invalid", "code": "question_and_proof_do_not_match"},
                    wire,
                ),
            ]
            return {
                **retry(s, "meaning_unverified", messages),
                "budget": s["budget"] + 1,
                "call_ids": ids,
            }
        parts = supported
        final = render(parts, s["question"], s["facts"], task=ctx.task)
        memory = {
            **ctx.state,
            "focus": remember(ctx.state, ctx.job_id, s["question"], parts, s["facts"]),
        }
        if final["satisfactory"]:
            selected = [s["facts"][r] for p in parts.parts for r in p.refs]
            memory["main_series"] = main_series(memory, selected)
            if mode(s) == "scope":
                remember_parts(memory, ctx.task, selected)
                if pinned := pin_scopes(memory, selected, s["question"], task=ctx.task):
                    memory["scope_focus"] = pinned
                    memory.pop("pending_selection", None)
                    memory.pop("requested_window", None)
        if tools.pin_findings is not None:
            refs = dict.fromkeys(r for p in parts.parts for r in p.refs)
            memory = tools.pin_findings(memory, [s["facts"][r] for r in refs])
        return {
            **final,
            "memory": memory,
            "task": ctx.task,
            "outcome": "check",
            "budget": s["budget"] + 1,
        }

    def resume_ask(deferred, ctx, *, state=None):
        memory = ctx.state if state is None else state
        task = ctx.task
        if slot := deferred.get("slot"):
            task = paused_task(ctx, slot, memory)
            question = task["open"]["question"]
        else:
            question = deferred["question"]
        return {
            "user_question": question,
            "task": task,
            "memory": memory,
            "deferred_ask": {},
            "outcome": "ask_user",
        }

    async def execute_tool(s, ctx, args, call, invalid, deferred):
        tools = registries[mode(s)]
        name = call["name"]
        # Admission metadata is not an operand. Keep historical action and fact IDs stable.
        key = token(
            "step_",
            ctx.job_id,
            ctx.state.get("fcb_etag"),
            name,
            args.model_dump(exclude={"interpretation", "edit"}),
            *([args.edit.model_dump()] if getattr(args, "edit", None) else []),
        )
        if key in s["seen"]:
            if deferred:
                return resume_ask(deferred, ctx)
            return invalid("already_executed_use_returned_references")
        try:
            if name in ("list_books", "open_book"):
                out = await books(ctx, name, args.model_dump(), scoped=mode(s) == "scope")
            elif not ctx.job_id:
                out = {"status": "missing", "missing": ["open_a_book_first"]}
            else:
                out = await tools.handlers[name](name, args.model_dump(by_alias=True), ctx)
        except _UPSTREAM:
            out = {"status": "unavailable", "missing": ["upstream_unavailable"]}
        recovery = {}
        recovered = s.get("recovered_scope")
        if recovered and name in {"read_series", "read_table"} and not out.get("facts"):
            return resume_ask(recovered, ctx)
        if mode(s) == "scope":
            # A failed publication check invalidates choices from any previous lookup.
            if out["status"] == "unavailable":
                ctx.task = {**ctx.task, "choice_refs": []}
            elif name == "find_rows":
                rows = (out.get("data") or {}).get("rows", [])
                refs = choice_refs(ctx.question, args.query, rows)
                ctx.task = {**ctx.task, "choice_refs": refs}
        if deferred:
            if out["status"] == "unavailable":
                return _end("gateway_unavailable")
            if deferred["phase"] == "lookup":
                scope = named_scope(deferred, out, ctx.job_id)
                if not scope:
                    state = out.get("state") if mode(s) == "scope" else None
                    return resume_ask(deferred, ctx, state=state)
                recovery["deferred_ask"] = {
                    **deferred,
                    "phase": "named_read",
                    "scope": scope,
                    "allow": ["read_series", "read_table"],
                }
            elif not recovery_result_matches(deferred, out):
                return resume_ask(deferred, ctx)
            else:
                recovery.update(deferred_ask={}, recovered_scope=deferred)
        # Only the server's book adapter can change the active book.
        swapped = (
            name == "open_book"
            and out.get("selected_job")
            and (
                out["selected_job"] != ctx.job_id
                or out.get("state", {}).get("fcb_etag") != ctx.state.get("fcb_etag")
            )
        )
        if swapped and has_unfinished_analysis(ctx.state):
            # A different publication discards book-local state. Retain the receipt.
            return invalid("finish_pending_analysis_before_switch")
        base = {**s, "facts": {}} if swapped else s
        facts, public = result_fields(base, out, key, action=name)
        mem = dict(out.get("state", ctx.state))
        if (
            ctx.task.get("period_edit")
            and out.get("state")
            and out["status"] in {"ok", "partial"}
            and not ctx.task.get("reissued")
        ):
            prior = mem.get("answered_parts", {}).get("record", {})
            if prior.get("turn") == ctx.task["parent"]:
                carried = retained_facts(ctx.task, mem, prior["proofs"])
                if carried:
                    # Only offer fresh handles after the adapter checked the publication.
                    enriched = {**public, "retained_facts": fact_hints(carried)}
                    if len(canonical(enriched)) <= 20000:
                        public = enriched
                        facts.update(carried)
                        ctx.task = {**ctx.task, "reissued": True}
        if out["status"] in {"ok", "partial", "ambiguous"}:
            mem["handles"] = [
                *mem.get("handles", [])[-5:],
                {"action": name, "issued": _handles(public["data"] if "data" in public else {})},
            ]
        update = {
            **recovery,
            "task": (
                initial_task({**s, "preceding_prompt": {}}, out["selected_job"])
                if swapped
                else after_read(ctx.task, out)
                if name in {"read_table", "read_series"}
                else ctx.task
            ),
            "memory": mem,
            "facts": facts,
            "steps": [*s["steps"], name],
            "transcript": [*s["transcript"], *exchange(call, public, wire)],
            "seen": [*([] if swapped else s["seen"]), key]
            if out["status"] in {"ok", "pending"}
            else s["seen"],
            "outcome": "agent",
        }
        if mode(s) == "scope" and name in {"read_series", "read_table"}:
            update["task"] = reconcile_reads(mem, ctx.question, update["task"])
        if name == "open_book" and out.get("selected_job"):
            update["job_id"] = out["selected_job"]
        if name in {"analysis_status", "run_analysis"} and out.get("settled_id"):
            # An explicit status question can finish the original client's deferred GET.
            update["replay"] = replay.settle(
                s.get("replay") or {}, out["settled_id"], _report_output(out)
            )
        if out["status"] == "invalid":
            return {**update, **retry(s, "invalid", update["transcript"])}
        if out["status"] == "pending":
            update["outcome"] = "poll"
        return update

    async def poll(s: State, config: RunnableConfig):
        tools = registries[mode(s)]
        ctx = context(s, config)
        if not ctx.job_id or ctx.job_id not in await allowed(ctx):
            return _end("book_not_available")
        analysis = ctx.state.get("fas_v2") or {}
        receipts = s.get("replay") or {}
        target = receipts.get("poll_target")
        parked = bool(target and target in analysis.get("parked", {}))
        origin = target if parked else analysis.get("origin_key")
        pending_before = {} if parked else analysis.get("pending") or {}
        phase = pending_before.get("phase")
        if settings.v2_suspended and phase in {"submit", "sending"}:
            return {
                **_end("new_operations_suspended"),
                "gaps": ["v2:new_operations_suspended", "v2:operation_pending"],
                "draft": "Новые отправки приостановлены. Запрос сохранён для сверки.",
            }
        invocation = config["configurable"].get("v2_dispatch_id", "")
        if phase == "submit" and tools.resume is resume_analysis:
            if not invocation:
                return _end("dispatch_identity_required")
            # Both HTTP paths run with synchronous persistence. A restarted invocation
            # cannot post using a previously armed checkpoint, even after cancellation.
            armed = arm_submission(ctx, invocation)
            if armed == ctx.state:
                return _end("operation_not_available")
            return {"memory": armed, "outcome": "poll"}
        until = asyncio.get_running_loop().time() + min(float(settings.op_wait_sec), 10.0)
        deadline = config["configurable"].get("v2_deadline")
        if deadline is not None:
            until = min(until, deadline - 1.0)
        out = None
        try:
            async with asyncio.timeout_at(deadline):
                if parked:
                    out = await resume_parked(ctx, target)
                elif tools.resume is resume_analysis:
                    out = await resume_analysis(ctx, invocation_id=invocation)
                else:
                    out = await tools.resume(ctx) if tools.resume else None
                delay = 0.25
                # Only a GET of the same confirmed operation may repeat in this node.
                # Every phase transition / POST is separated by a persisted checkpoint.
                while out and "operation_running" in out.get("missing", []):
                    mem = out.get("state", ctx.state)
                    if (mem.get("fas_v2", {}).get("pending") or {}).get("phase") != "operation":
                        break
                    if asyncio.get_running_loop().time() + delay >= until:
                        break
                    ctx.state = mem
                    await asyncio.sleep(delay)
                    out = await tools.resume(ctx)
                    delay = min(2.0, delay * 2)
        except _UPSTREAM:
            return _end("operation_unavailable")
        if not out:
            return _end("operation_not_available")
        # Two distinct results in one turn must not overwrite each other's proof handles.
        identity = (out.get("data") or {}).get("analysis_id") or (out.get("data") or {}).get(
            "report_ref"
        )
        facts, public = result_fields(s, out, token("poll_", identity, pending_before.get("key")))
        mem = out.get("state", ctx.state)
        # One reconciliation step per node, durably persisted before repeating.
        updated = mem.get("fas_v2") or {}
        pending = {} if parked else updated.get("pending") or {}
        n = s.get("steps", []).count("operation_status")
        result = {"memory": mem, "facts": facts, "steps": [*s["steps"], "operation_status"]}
        if origin and origin in updated.get("actions", {}):
            # The selected profile may be B. Answer only A's waiting receipts with A's facts.
            settled = out.get("settled", out)
            if settled.get("status") in {"ok", "partial"}:
                result["replay"] = replay.settle(receipts, origin, _report_output(settled))
        if origin and origin in updated.get("failures", {}):
            reason = updated["failures"][origin]["reason"]
            failure = {
                **_end("analysis_failed"),
                "draft": f"FAS не выполнил анализ. Код отказа — {reason}.",
            }
            result["replay"] = replay.settle(receipts, origin, failure)
            if out["status"] != "pending":
                return {**result, **failure}
        if (
            out["status"] == "unavailable"
            and origin
            and (origin in updated.get("parked", {}) or phase == "operation")
        ):
            # A receipt with an operation/analysis ID can still be read after a transient
            # error. Do not let an unrelated finish turn this into a completed response.
            requested = target or analysis.get("target") or origin
            if receipts.get("active"):
                # A's operation can still be running while the client is waiting for B.
                # Pin the requested profile before any queue promotion or parking.
                result["replay"] = {**receipts, "poll_target": requested}
            return {
                **result,
                "draft": "Запрос сохранён. Результат пока не удалось подтвердить.",
                "gaps": ["v2:operation_pending", "v2:operation_unavailable"],
                "satisfactory": False,
                "outcome": "check",
            }
        if pending.get("phase") == "reconcile":
            return {
                **result,
                "draft": (
                    "Не удалось подтвердить, принят ли анализ. Запрос сохранён для сверки. "
                    "До сверки новые анализы в этой очереди приостановлены."
                ),
                "gaps": ["v2:operation_pending", "v2:submission_outcome_unknown"],
                "satisfactory": False,
                "outcome": "check",
            }
        if out["status"] == "pending":
            if (
                n < 16
                and "operation_running" not in public.get("missing", [])
                and pending != (ctx.state.get("fas_v2", {}).get("pending") or {})
            ):
                return {**result, "outcome": "poll"}
            return {
                **result,
                "draft": (
                    "Книга ещё готовится; завершение анализа не подтверждено."
                    if pending.get("op_kind") == "book.load"
                    else "Результат ещё не подтверждён. Состояние запроса сохранено."
                ),
                "gaps": ["v2:operation_pending"],
                "satisfactory": False,
                "outcome": "check",
            }
        if settings.v2_suspended or not s["question"].strip():
            if tools.pin_findings is not None:
                result["memory"] = tools.pin_findings(mem, list(facts.values()))
            return {
                **result,
                **finish_output(
                    list(facts.values()),
                    [] if out["status"] == "ok" else ["v2:operation_incomplete"],
                ),
                "outcome": "check",
            }
        return {
            **result,
            "transcript": [
                *s["transcript"],
                {"role": "user", "content": canonical({"operation_result": public})},
            ],
            "outcome": "agent",
        }

    def ask_user(s: State):
        answer = interrupt(s["user_question"])
        if (
            not isinstance(answer, dict)
            or not isinstance(answer.get("text"), str)
            or not answer.get("turn_id")
        ):
            return _end("invalid_clarification")
        # A response may be an actual clarification, or a wholly new request. Treat the
        # latest utterance as authoritative; show the question that was actually asked separately.
        return {
            "question": answer["text"],
            **selection_checkpoint(s),
            "turn_id": answer["turn_id"],
            "replay": answer.get("replay", {}),
            "clarification": "",
            "preceding_prompt": (
                {} if "cancelled_options" in s.get("memory", {}) else preceding_prompt(s)
            ),
            "outcome": "prepare",
        }

    def selection_checkpoint(s: State):
        """Capture failed requests even if no valid tool call ever ran."""
        memory = s.get("memory") or {}
        if (
            mode(s) != "scope"
            or s.get("satisfactory")
            or (s.get("task") or {}).get("open")
            or (s.get("task") or {}).get("reply")
            or not s.get("question")
            or not s.get("job_id")
            or memory.get("active_job") != s["job_id"]
            or "cancelled_options" in memory
            or "v2:book_not_available" in s.get("gaps", [])
            or "v2:unverified_saved_task" in s.get("gaps", [])
            or "v2:stale_clarification" in s.get("gaps", [])
            or any("explicit" not in req for req in (s.get("task") or {}).get("requirements", []))
        ):
            return {}
        updated = interrupted(memory, s["question"], task=s.get("task"))
        pending = updated.get("pending_selection")
        if not pending:
            return {"memory": updated} if updated is not memory else {}
        if pending.get("selected"):
            years = ", ".join(pending["selected"])
            hint = f"Подтвердите периоды для расчёта — {years}."
        else:
            hint = (
                pending.get("reason", "")
                + " Уточните показатель и периоды, которые нужно оставить."
            )
        return {
            "memory": updated,
            "draft": f"{s.get('draft', '')}\nНе завершён отбор «{pending['question']}». {hint}",
        }

    graph = StateGraph(State)
    for name, fn in (
        ("prepare", prepare),
        ("agent", agent),
        ("execute", execute),
        ("poll", poll),
        ("verify", verify),
        ("ask_user", ask_user),
    ):
        graph.add_node(name, fn)
    graph.add_node("check", selection_checkpoint)
    graph.add_edge(START, "prepare")
    for node in ("prepare", "agent", "execute", "poll", "ask_user", "verify"):
        graph.add_conditional_edges(
            node,
            lambda s: s["outcome"],
            {d: d for d in ("prepare", "agent", "execute", "poll", "ask_user", "verify", "check")},
        )
    graph.add_edge("check", END)
    return graph.compile(checkpointer=checkpointer)
