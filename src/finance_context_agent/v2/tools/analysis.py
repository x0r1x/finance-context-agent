"""Model-callable analysis actions. Only server-issued references and typed bodies cross FAS."""

from __future__ import annotations

import hashlib
import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.v2.pending import (
    Action,
    FasAdapter,
    reconcile,
    ref,
    safe_id,
    scoped_memory,
    snapshot,
    step,
)
from finance_context_agent.v2.runtime import canonical
from finance_context_agent.v2.tools.analysis_report import (
    MAX_REPORTS,
    EvidenceError,
    finding_page,
    inspect_finding,
    metric_page,
    retain,
    validate_report,
)

Name = Annotated[str, Field(min_length=1, max_length=160)]
Names = Annotated[list[Name], Field(min_length=1, max_length=64)]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Find(Args):
    query: str = Field(default="", max_length=100)
    limit: int = Field(default=20, ge=1, le=64)


class Status(Args):
    intent_ref: Name | None = None


class AuditScope(Args):
    sheets: Names | None = None
    row_keys: Names | None = None
    concepts: Names | None = None
    markers: Names | None = None
    axis_id: Name | None = None
    period_from: Name | None = None
    period_to: Name | None = None


class MetricSelection(Args):
    period: Name | None = None
    axis_id: Name | None = None
    variant: Name | None = None
    required_inputs: Names | None = None


class Run(Args):
    type: Literal["ratios", "audit", "full"]
    metrics: Names | None = None
    rules: list[Name] | None = Field(default=None, max_length=64)

    scope: AuditScope | None = None
    selection: MetricSelection | None = None

    @model_validator(mode="after")
    def profile(self):
        if self.type == "ratios" and (not self.metrics or self.rules is not None):
            raise ValueError("ratios requires metrics and does not accept rules")
        if self.type == "audit" and self.metrics is not None:
            raise ValueError("audit does not compute metrics; use full")
        if self.type == "audit" and self.selection is not None:
            raise ValueError("selection applies to metrics only")
        if self.type == "ratios" and self.scope is not None:
            raise ValueError("audit scope does not restrict computed rows; use selection")
        return self


class AuditPage(Args):
    report_ref: Name | None = None
    code: Name | None = None
    severity: Name | None = None
    start: int = Field(default=1, ge=1)
    limit: int = Field(default=5, ge=1, le=20)


class Finding(Args):
    view_ref: Name | None = None
    number: int = Field(ge=1, le=20)


class Explain(MetricSelection):
    report_ref: Name | None = None
    metric: Name | None = None
    start: int = Field(default=1, ge=1)
    limit: int = Field(default=10, ge=1, le=20)
    traces: bool = False
    execution_ref: Name | None = None


def analysis_specs():
    return {
        "find_metrics": (
            Find,
            "Найти зарегистрированные расчёты FAS и их определения; не готовая строка Excel.",
        ),
        "analysis_status": (Status, "Проверить ранее запрошенный анализ по выданному intent_ref."),
        "find_audit_rules": (Find, "Искать коды и названия доступных проверок FAS."),
        "run_analysis": (
            Run,
            "Запросить audit, ratios или full в FAS. Для ratios укажи metrics. У full без metrics "
            "профиль содержит все доступные метрики. rules=[] отключает правила. "
            "Не обещай, что все проверки выполнены.",
        ),
        "query_audit": (
            AuditPage,
            "Показать страницу сохранённого аудита с его report_ref и порядком находок.",
        ),
        "get_finding": (
            Finding,
            "Открыть номер замечания из показанного списка (view_ref), его основания и ячейки.",
        ),
        "explain_result": (
            Explain,
            "Прочесть результаты метрики по периоду и варианту или её опубликованные traces "
            "из конкретного сохранённого анализа. Не искать свежую замену.",
        ),
    }


def answer(status: str, reason: str = "", **data):
    return {"status": status, "data": data, "missing": [reason] if reason else [], "facts": []}


def output(ctx: Any, m: dict, result: dict):
    return {**result, "state": {**ctx.state, "fas_v2": m}}


async def authorized(ctx):
    return (
        ctx.fas is not None
        and bool(ctx.job_id)
        and ctx.job_id in await ctx.registry.jobs(owner_key(ctx.client, ctx.user_id))
    )


def pending_profiles(m):
    entries = [
        (m.get("origin_key"), m.get("pending")),
        *((e["key"], e["action"]) for e in m.get("queue", [])),
    ]
    active = [
        {
            "intent_ref": ref("i_", key),
            "phase": action["phase"],
            "kind": action.get("op_kind"),
            "profile": {
                k: v
                for k, v in action["body"].items()
                if k in ("type", "metrics", "rules", "scope")
            },
        }
        for key, action in entries
        if key and action
    ]
    for k, row in m.get("parked", {}).items():
        a = row["action"]
        active.append(
            {
                "intent_ref": ref("i_", k),
                "phase": "report_unavailable",
                "analysis_id": a["analysis"],
                "kind": "analysis",
                "profile": {
                    n: v for n, v in a["body"].items() if n in ("type", "rules", "metrics", "scope")
                },
            }
        )
    return active


def _pin_publication(m, snapshot):
    m["pinned_request_snapshot"] = {
        k: v for k, v in snapshot.items() if k in ("state_seq", "derive_key", "build_key")
    }


def advance(m):
    m.pop("pending", None)
    old = m.pop("origin_key", None)
    if m.get("queue"):
        entry = m["queue"].pop(0)
        a = entry["action"]
        # A second profile accepted while the book was cold shares the initial published book,
        # but not the first profile or its report. Pin before its first ever POST.
        pinned = {**m.get("pinned_request_snapshot", {}), **a["accepted_snapshot"]}
        a["accepted_snapshot"] = pinned
        if pinned.get("build_key"):
            a["body"]["build_key"] = pinned["build_key"]
        if pinned.get("state_seq") is not None:
            a["body"]["min_state_seq"] = pinned["state_seq"]
        a["fingerprint"] = Action.model_validate(a).body_digest()
        m["origin_key"], m["pending"] = entry["key"], a
    if m.get("target") == old:
        m["target"] = m.get("origin_key")


def normalized_profile(args: Run) -> dict:
    profile = args.model_dump(exclude_none=True)
    for field in ("metrics", "rules"):
        if field in profile:
            profile[field] = list(dict.fromkeys(profile[field]))
    for field in ("scope", "selection"):
        if profile.get(field) == {}:
            del profile[field]
    return profile


def suspended(ctx) -> bool:
    return getattr(getattr(ctx, "settings", None), "v2_suspended", False)


async def prepare(ctx, args: Run, m):
    owner = owner_key(ctx.client, ctx.user_id)
    issuer = getattr(ctx, "action_key", None)
    if not issuer:
        return answer("invalid", "missing_server_action_key")
    # Identify the requested profile BEFORE resolving defaults against a live catalog.
    # Preserve the expanded body and snapshot chosen on first delivery.
    body = normalized_profile(args)
    key = hashlib.sha256(canonical([m["scope"], issuer, body]).encode()).hexdigest()
    if key in m.get("parked", {}):
        return await read_parked(ctx, m, key)
    if key in m["actions"]:
        report_ref = m["actions"][key]
        if report_ref not in m["reports"]:
            return answer("unavailable", "saved_report_evicted", replay=True)
        return answer("ok", "", report_ref=report_ref, replay=True)
    if key in m.get("failures", {}):
        return answer("unavailable", m["failures"][key]["reason"], replay=True)
    if (key == m.get("origin_key") and m.get("pending")) or any(
        e["key"] == key for e in m.get("queue", [])
    ):
        m["target"] = key
        return answer("pending", "analysis_already_prepared", intent_ref=ref("i_", key))
    if suspended(ctx):
        return answer("unavailable", "new_operations_suspended")
    if (
        len(m.get("queue", [])) >= 4
        or len(m.get("parked", {})) + len(m.get("queue", [])) + bool(m.get("pending"))
        >= MAX_REPORTS
    ):
        return answer("unavailable", "too_many_pending_analyses")
    selection = body.pop("selection", {})
    if args.type in ("ratios", "full"):
        available = await ctx.fas.metric_ids(owner)
        metrics = body.get("metrics", list(dict.fromkeys(available)))
        if not metrics or set(metrics) - set(available):
            return answer("invalid", "unsupported_metric")
        body["metrics"] = metrics
    if args.rules and set(args.rules) - set(await ctx.fas.rule_titles(owner)):
        return answer("invalid", "unsupported_rule")
    expected = dict(m.get("pinned_request_snapshot") or {})
    if ctx.state.get("fcb_etag"):
        expected["summary_etag"] = ctx.state["fcb_etag"]
    if expected.get("build_key"):
        body["build_key"] = expected["build_key"]
    if expected.get("state_seq") is not None:
        body["min_state_seq"] = expected["state_seq"]
    body["async"] = True
    action = Action(
        action_id=key,
        key=key,
        owner=owner,
        thread=ctx.thread_id,
        job=ctx.job_id,
        body=body,
        created=time.time(),
        accepted_snapshot=expected,
        selection=selection,
    )
    action.fingerprint = action.body_digest()
    m["target"] = key
    if m.get("pending"):
        m.setdefault("queue", []).append({"key": key, "action": action.model_dump()})
    else:
        m["pending"], m["origin_key"] = action.model_dump(), key
    return answer("pending", "analysis_prepared", phase="submit", intent_ref=ref("i_", key))


async def read_pinned(ctx, m, key):
    key = key or m.get("last_report")
    info = m["reports"].get(key)
    if not info:
        raise EvidenceError("unknown_report_reference")
    report = await ctx.fas.get_analysis(owner_key(ctx.client, ctx.user_id), ctx.job_id, info["id"])
    validate_report(report, aid=info["id"], kind=info["profile"]["type"])
    if snapshot(report) != info["snapshot"]:
        raise EvidenceError("saved_analysis_snapshot_changed")
    return info, report


async def trace(ctx, m, args, info, report):
    adapter = FasAdapter(ctx.fas)
    owner = owner_key(ctx.client, ctx.user_id)
    aid = info["id"]
    inventory = await adapter.trace(owner, ctx.job_id, aid)
    if (
        not isinstance(inventory, dict)
        or inventory.get("analysis_id") != aid
        or not isinstance(inventory.get("items"), list)
    ):
        raise EvidenceError("trace_inventory_not_confirmed")
    choices = {}
    for item in inventory["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("execution_id"), str):
            continue
        if args.metric and item.get("metric") != args.metric:
            continue
        eid = item["execution_id"]
        choices[ref("t_", aid, eid)] = item
    if args.execution_ref is None:
        all_items = list(choices.items())
        page = all_items[args.start - 1 : args.start - 1 + args.limit]
        return {
            "status": "partial" if len(page) < len(all_items) or not page else "ok",
            "missing": (
                ["trace_unavailable"]
                if not page
                else ["only_a_page_shown"]
                if len(page) < len(all_items)
                else []
            ),
            "facts": [],
            "data": {
                "report_ref": info["ref"],
                "found": len(all_items),
                "items": [
                    {
                        "execution_ref": k,
                        "metric": v.get("metric"),
                        "branch_trace": v.get("branch_trace"),
                        "publication": v.get("publication"),
                    }
                    for k, v in page
                ],
            },
        }
    # A hashed string by itself is not proof the caller saw it: revalidate against the
    # authorised inventory of precisely this analysis. Never fetch a live book-level trace.
    item = choices.get(args.execution_ref)
    if not item:
        raise EvidenceError("trace_not_in_this_analysis")
    eid = item["execution_id"]
    captured = await adapter.trace(owner, ctx.job_id, aid, eid)
    if (
        not isinstance(captured, dict)
        or captured.get("analysis_id") != aid
        or captured.get("execution_id") != eid
        or not isinstance(captured.get("trace"), dict)
    ):
        raise EvidenceError("trace_identity_mismatch")
    body = captured["trace"]
    complete = captured.get("branch_trace") == "complete" and bool(body.get("actual_inputs"))
    # Return only bounded, structured metadata, not complete calculation trees to the model.
    keys = ("metric", "variant", "branch_id", "evidence_id", "evidence_complete")
    inputs = [x for x in body.get("actual_inputs", []) if isinstance(x, str)]
    periods = [x for x in body.get("actual_periods", []) if isinstance(x, str)]
    is_cut = bool(body.get("truncated")) or len(inputs) > 20 or len(periods) > 20
    complete = complete and body.get("evidence_complete") is not False and not is_cut
    facts = [
        {
            "text": "Опубликованный след FAS: "
            + (
                "ветвь и входы сохранены."
                if complete
                else "неполный, фактические входы не подтверждены."
            ),
            "citations": [],
            "analysis_id": aid,
        }
    ]
    if inputs:
        facts.append(
            {
                "text": "В опубликованном следе использованы входы: "
                + ", ".join(inputs[:20])
                + ".",
                "citations": [],
                "analysis_id": aid,
            }
        )
    return {
        "status": "ok" if complete else "partial",
        "missing": [] if complete else ["trace_incomplete"],
        "facts": facts,
        "data": {
            "analysis_id": aid,
            "execution_ref": args.execution_ref,
            "actual_inputs": inputs[:20],
            "actual_periods": periods[:20],
            **{k: body[k] for k in keys if k in body},
        },
    }


def pin_rendered_findings(memory: dict, rendered_facts: list[dict]) -> dict:
    """Retain the actually rendered order. Never use a latest analysis or an unseen page."""
    from copy import deepcopy

    if not isinstance(memory.get("fas_v2"), dict):
        return memory
    result = dict(memory)
    m = deepcopy(memory["fas_v2"])
    result["fas_v2"] = m
    pairs = []
    for fact in rendered_facts:
        issued = m["views"].get(fact.get("issued_view_ref"))
        fp = fact.get("finding_ref")
        if issued and fp in issued["fingerprints"]:
            pairs.append((issued["report_ref"], fp))
    if not pairs:
        return result
    reports = {r for r, _ in pairs}
    if len(reports) != 1 or len(set(pairs)) != len(pairs):
        m["last_view"] = None
        return result
    rr = pairs[0][0]
    ids = [fp for _, fp in pairs]
    k = ref("v_", rr, "rendered", *ids)
    retain(m["views"], k, {"report_ref": rr, "fingerprints": ids}, 24)
    m["last_view"] = k
    views = [v for v in m.get("displayed_views", []) if v["view_ref"] != k]
    m["displayed_views"] = [*views[-15:], {"view_ref": k, "report_ref": rr, "count": len(ids)}]
    return result


async def execute_analysis(name: str, args: dict, ctx: Any) -> dict:
    m = scoped_memory(ctx)
    specs = analysis_specs()
    try:
        if name not in specs:
            return answer("invalid", "unknown_analysis_action")
        a = specs[name][0].model_validate(args)
        if not await authorized(ctx):
            return answer("unavailable", "book_or_fas_unavailable")
        if isinstance(a, Status):
            if a.intent_ref:
                for key, failure in m.get("failures", {}).items():
                    if failure["op"] and ref("i_", key) == a.intent_ref:
                        return answer("unavailable", failure["reason"], intent_ref=a.intent_ref)
            choices = pending_profiles(m)
            if a.intent_ref is None and len(choices) > 1:
                return answer("ambiguous", "choose_analysis", items=choices)
            pick = next(
                (v for v in choices if not a.intent_ref or v["intent_ref"] == a.intent_ref), None
            )
            if pick is None:
                completed = [
                    (k, r)
                    for k, r in m["actions"].items()
                    if r in m["reports"] and (not a.intent_ref or ref("i_", k) == a.intent_ref)
                ]
                if len(completed) > 1:
                    return answer(
                        "ambiguous",
                        "choose_analysis",
                        items=[
                            {
                                "intent_ref": ref("i_", k),
                                "report_ref": rr,
                                "profile": m["reports"][rr]["profile"],
                            }
                            for k, rr in completed
                        ],
                    )
                if not completed:
                    return answer("missing", "unknown_pending_intent")
                _, rr = completed[0]
                info, _ = await read_pinned(ctx, m, rr)
                return {
                    **answer("ok", report_ref=rr, analysis_id=info["id"], profile=info["profile"]),
                    "facts": [
                        {
                            "text": "Результат FAS сохранён, анализ завершён.",
                            "analysis_id": info["id"],
                            "citations": [],
                        }
                    ],
                }

            if pick.get("phase") == "report_unavailable":
                key = next(k for k in m["parked"] if ref("i_", k) == pick["intent_ref"])
                return output(ctx, m, await read_parked(ctx, m, key))
            keys = [m["origin_key"], *(e["key"] for e in m.get("queue", []))]
            m["target"] = next(k for k in keys if ref("i_", k) == pick["intent_ref"])
            return output(
                ctx, m, answer("pending", "status_requested", intent_ref=pick["intent_ref"])
            )
        if isinstance(a, Find) and name == "find_audit_rules":
            catalog = await ctx.fas.rule_titles(owner_key(ctx.client, ctx.user_id))
            q = a.query.casefold()
            matched = [
                {"code": k, "title": t}
                for k, t in catalog.items()
                if q in (k + " " + str(t)).casefold()
            ]
            return answer(
                "ok" if matched else "missing",
                "" if matched else "no_matching_rules",
                items=matched[: a.limit],
                found=len(matched),
            )
        if isinstance(a, Find):
            ids, catalog = await ctx.fas.metric_registry(owner_key(ctx.client, ctx.user_id))
            q = a.query.casefold()
            matched = [i for i in ids if q in (i + " " + catalog.get(i, "")).casefold()]
            return answer(
                "ok" if matched else "missing",
                "" if matched else "no_matching_metrics",
                items=[{"id": i, "definition": catalog.get(i)} for i in matched[: a.limit]],
                found=len(matched),
                shown=min(len(matched), a.limit),
            )
        if isinstance(a, Run):
            out = await prepare(ctx, a, m)
        elif isinstance(a, AuditPage):
            info, report = await read_pinned(ctx, m, a.report_ref)
            out = finding_page(
                report,
                info,
                m,
                ctx.job_id,
                start=a.start,
                limit=a.limit,
                code=a.code,
                severity=a.severity,
            )
        elif isinstance(a, Finding):
            v = m["views"].get(a.view_ref or m.get("last_view"))
            if not v or a.number > len(v["fingerprints"]):
                raise EvidenceError("finding_not_in_shown_list")
            fp = v["fingerprints"][a.number - 1]
            info, report = await read_pinned(ctx, m, v["report_ref"])
            candidates = [
                f
                for f in report["result_data"].get("findings", [])
                if isinstance(f, dict) and f.get("fingerprint") == fp
            ]
            if len(candidates) != 1:
                raise EvidenceError("finding_changed_or_ambiguous")
            d, fact, missing = inspect_finding(candidates[0], report, ctx.job_id)
            out = {
                "status": "partial" if missing else "ok",
                "data": {**d, "analysis_id": info["id"]},
                "missing": missing,
                "facts": [fact],
            }
        else:
            info, report = await read_pinned(ctx, m, a.report_ref)
            if a.traces or a.execution_ref:
                out = await trace(ctx, m, a, info, report)
            else:
                out = metric_page(
                    report,
                    info,
                    ctx.job_id,
                    metric=a.metric,
                    period=a.period,
                    variant=a.variant,
                    axis_id=a.axis_id,
                    required_inputs=a.required_inputs,
                    limit=a.limit,
                    start=a.start,
                )
        return output(ctx, m, out)
    except ValidationError:
        return answer("invalid", "invalid_tool_arguments")
    except EvidenceError as e:
        return answer("missing", str(e))
    except FasError as e:
        return answer("unavailable", e.code or "fas_unavailable")


def record_report(m, origin, a, report):
    """Validate and store one exact result, without changing the active intent or latest scope."""
    body = validate_report(report, aid=a.analysis, kind=a.body["type"])
    snap = snapshot(body)
    if (snap.get("builder_ref") or {}).get("job_id") not in (None, a.job):
        raise EvidenceError("analysis_book_mismatch")
    comparable = {**snap, "summary_etag": (snap.get("builder_ref") or {}).get("summary_etag")}
    if any(comparable.get(k) != v for k, v in a.accepted_snapshot.items() if v is not None):
        raise EvidenceError("requested_snapshot_mismatch")
    key = ref("a_", a.owner, a.job, a.analysis)
    info = {
        "id": a.analysis,
        "snapshot": snap,
        "ref": key,
        "profile": {k: a.body[k] for k in ("type", "metrics", "rules", "scope") if k in a.body},
        "selection": a.selection,
        "action_id": origin,
        "receipt": a.receipt(),
        "load_receipts": a.load_receipts,
    }
    if a.body["type"] in ("audit", "full"):
        # Build the view separately. Conflicting evidence can still invalidate the page.
        views = dict(m["views"])
        out = finding_page(body, info, {"views": views}, a.job)
        if a.body["type"] == "full":
            out["data"]["metrics"] = info["profile"]["metrics"]
            out["facts"].append(
                {
                    "analysis_id": a.analysis,
                    "citations": [],
                    "text": "Запрошенные метрики FAS: "
                    + ", ".join(info["profile"]["metrics"])
                    + ". Их расчёт и наличие входов нужно проверить по результатам.",
                }
            )
        m["views"] = views
    else:
        out = metric_page(body, info, a.job)
    retain(m["reports"], key, info, MAX_REPORTS)
    retain(m["actions"], origin, key, 64)
    return info, out


async def read_parked(ctx, m, key):
    row = m.get("parked", {}).get(key)
    if not isinstance(row, dict):
        return answer("unavailable", "parked_scope_unavailable")
    try:
        a = Action.model_validate(row.get("action"))
    except ValidationError:
        return answer("unavailable", "invalid_pending_state")
    if (
        a.phase != "result"
        or not safe_id(a.analysis)
        or (a.action_id and a.action_id != key)
        or a.owner != owner_key(ctx.client, ctx.user_id)
        or a.job != ctx.job_id
        or a.thread != ctx.thread_id
        or not await authorized(ctx)
    ):
        return answer("unavailable", "parked_scope_unavailable")
    # The operation already gave an analysis ID. Its publication can only be retried by GET.
    try:
        body = await ctx.fas.get_analysis(a.owner, a.job, a.analysis)
        info, out = record_report(m, key, a, body)
    except (FasError, EvidenceError):
        return answer(
            "unavailable",
            "analysis_report_unavailable",
            intent_ref=ref("i_", key),
            analysis_id=a.analysis,
            phase="report_unavailable",
        )
    del m["parked"][key]
    out["settled_id"] = key
    out["data"]["profile"] = info["profile"]
    return out


async def resume_parked(ctx: Any, key: str) -> dict:
    """Read only the report previously identified by this exact action in the authorized scope."""
    m = scoped_memory(ctx)
    return output(ctx, m, await read_parked(ctx, m, key))


def park_published_id(ctx, m, a, reason):
    """A missing result object is not an uncertain POST or an unconfirmed book.load."""
    key = m["origin_key"]
    other = m.get("target") not in (None, key)
    m.setdefault("parked", {})[key] = {"action": a.model_dump(), "reason": reason}
    advance(m)
    if other and m.get("pending"):
        return output(ctx, m, answer("pending", "next_analysis_prepared"))
    return output(
        ctx,
        m,
        answer(
            "unavailable",
            reason if reason == "requested_snapshot_mismatch" else "analysis_report_unavailable",
            intent_ref=ref("i_", key),
            analysis_id=a.analysis,
            phase="report_unavailable",
        ),
    )


def arm_submission(ctx: Any, invocation_id: str) -> dict:
    """Persist this memory synchronously before dispatch, in a separate graph node.

    A later invocation cannot tell if the process died before or after the POST.
    It must reconcile the intent instead of reusing the dispatch permission.
    """
    m = scoped_memory(ctx)
    if not invocation_id or suspended(ctx) or (m.get("pending") or {}).get("phase") != "submit":
        return ctx.state
    try:
        a = Action.model_validate(m["pending"])
    except ValidationError:
        m["pending"].update(phase="reconcile", blocked_reason="invalid_pending_state")
        return {**ctx.state, "fas_v2": m}
    if not a.action_id or a.action_id != m.get("origin_key"):
        reconcile(a, "submission_outcome_unknown")
    else:
        a.phase, a.send_token = "sending", invocation_id
    m["pending"] = a.model_dump()
    return {**ctx.state, "fas_v2": m}


async def resume_analysis(ctx: Any, *, invocation_id: str = "") -> dict | None:
    m = scoped_memory(ctx)
    if not m.get("pending"):
        return None
    try:
        a = Action.model_validate(m["pending"])
        if (
            a.owner != owner_key(ctx.client, ctx.user_id)
            or a.job != ctx.job_id
            or a.thread != ctx.thread_id
            or not await authorized(ctx)
        ):
            return answer("unavailable", "pending_scope_unavailable")
        if a.phase in ("submit", "sending") and suspended(ctx):
            return output(ctx, m, answer("unavailable", "new_operations_suspended"))
        if a.phase == "operation" and not a.action_id:
            # Legacy 202 receipt is safe to read, even for an unfinished book.load.
            a.action_id = m["origin_key"]
        reading_result = a.phase == "result" and bool(safe_id(a.analysis))
        state, report, reason = await step(a, ctx.fas, invocation_id=invocation_id)
        m["pending"] = a.model_dump()
        if state == "pending" and reason == "book_ready_not_analysis":
            # A load binds the entire queue before ANY analysis is posted. A rejected
            # or temporarily unreadable first report must not unpin the next profile.
            _pin_publication(m, a.accepted_snapshot)
        if state in ("pending", "uncertain") and reading_result:
            return park_published_id(ctx, m, a, reason)
        if state == "pending":
            return output(ctx, m, answer("pending", reason, phase=a.phase))
        if state != "ready":
            # Unknown outcome cannot be silently re-submitted with a fresh key.
            if state == "failed":
                retain(
                    m.setdefault("failures", {}),
                    m["origin_key"],
                    {
                        "reason": reason,
                        "op": a.op,
                        "key": a.key,
                        "fingerprint": a.fingerprint,
                    },
                    64,
                )
                other = m.get("target") not in (None, m.get("origin_key"))
                advance(m)
                if other and m.get("pending"):
                    return output(ctx, m, answer("pending", "next_analysis_prepared"))
            return output(ctx, m, answer("unavailable", reason))
        try:
            info, out = record_report(m, m["origin_key"], a, report)
        except EvidenceError as ex:
            if a.phase == "result" and a.analysis:
                return park_published_id(ctx, m, a, str(ex))
            raise
        m["last_report"] = info["ref"]
        _pin_publication(m, info["snapshot"])
        other = m.get("target") not in (None, m.get("origin_key"))
        advance(m)
        if other and m.get("pending"):
            return {**output(ctx, m, answer("pending", "next_analysis_prepared")), "settled": out}
        return output(ctx, m, out)
    except (ValidationError, EvidenceError) as e:
        if m.get("pending") and m["pending"].get("phase") == "submit":
            m["pending"]["phase"] = "reconcile"
            m["pending"]["blocked_reason"] = "unconfirmed_analysis"
        return output(
            ctx,
            m,
            answer(
                "unavailable", str(e) if isinstance(e, EvidenceError) else "invalid_pending_state"
            ),
        )
    except FasError as e:
        return output(ctx, m, answer("unavailable", e.code or "fas_unavailable"))
