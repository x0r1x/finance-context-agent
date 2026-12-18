"""Model-callable analysis actions. Only server-issued references and typed bodies cross FAS."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.v2.pending import Action, FasAdapter, ref, scoped_memory, snapshot, step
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
    rules: Names | None = None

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
        "run_analysis": (
            Run,
            "Запросить audit, ratios или full в FAS. Для ratios укажи metrics. У full без metrics "
            "профиль содержит все доступные метрики. Не обещай, что все проверки выполнены.",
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


async def prepare(ctx, args: Run, m):
    import hashlib
    import json
    import time

    owner = owner_key(ctx.client, ctx.user_id)
    if active := m.get("pending"):
        return answer("pending", "previous_operation_pending", phase=active["phase"])
    issuer = getattr(ctx, "action_key", None)
    if not issuer:
        return answer("invalid", "missing_server_action_key")
    body = args.model_dump(exclude_none=True, exclude={"selection"})
    if args.type in ("ratios", "full"):
        available = await ctx.fas.metric_ids(owner)
        metrics = list(dict.fromkeys(args.metrics if args.metrics is not None else available))
        if not metrics or set(metrics) - set(available):
            return answer("invalid", "unsupported_metric")
        body["metrics"] = metrics
    if args.rules is not None:
        available_rules = await ctx.fas.rule_titles(owner)
        if set(args.rules) - set(available_rules):
            return answer("invalid", "unsupported_rule")
        body["rules"] = list(dict.fromkeys(args.rules))
    key = hashlib.sha256(
        json.dumps(
            [
                ctx.client,
                ctx.user_id,
                ctx.thread_id,
                ctx.job_id,
                issuer,
                body,
                args.selection.model_dump(exclude_none=True) if args.selection else {},
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    # On re-delivery never start the same completed user action again, even if the
    # result has already been evicted locally. The transport receives this same key.
    if key in m["actions"]:
        return answer("ok", "", report_ref=m["actions"][key], replay=True)
    expected = dict(m.get("pinned_request_snapshot") or {})
    if ctx.state.get("fcb_etag"):
        expected["summary_etag"] = ctx.state["fcb_etag"]
    if expected.get("build_key"):
        body["build_key"] = expected["build_key"]
    if expected.get("state_seq") is not None:
        body["min_state_seq"] = expected["state_seq"]
    body["async"] = True
    m["pending"] = Action(
        key=key,
        owner=owner,
        thread=ctx.thread_id,
        job=ctx.job_id,
        body=body,
        created=time.time(),
        accepted_snapshot=expected,
        selection=args.selection.model_dump(exclude_none=True) if args.selection else {},
    ).model_dump()
    m["origin_key"] = key
    return answer("pending", "analysis_prepared", phase="submit")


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


async def resume_analysis(ctx: Any) -> dict | None:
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
        state, report, reason = await step(a, ctx.fas)
        m["pending"] = a.model_dump()
        if state == "pending":
            return output(ctx, m, answer("pending", reason, phase=a.phase))
        if state != "ready":
            # Unknown outcome cannot be silently re-submitted with a fresh key.
            if state == "failed":
                m.pop("pending", None)
            elif state == "uncertain" and a.phase == "submit":
                m["pending"]["phase"] = "reconcile"
                m["pending"]["blocked_reason"] = reason
            return output(ctx, m, answer("unavailable", reason))
        body = validate_report(report, aid=a.analysis, kind=a.body["type"])
        snap = snapshot(body)
        if (snap.get("builder_ref") or {}).get("job_id") not in (None, a.job):
            raise EvidenceError("analysis_book_mismatch")
        comparable = {**snap, "summary_etag": (snap.get("builder_ref") or {}).get("summary_etag")}
        if any(comparable.get(k) != v for k, v in a.accepted_snapshot.items() if v is not None):
            raise EvidenceError("requested_snapshot_mismatch")
        key = ref("a_", a.owner, ctx.job_id, a.analysis)
        info = {
            "id": a.analysis,
            "snapshot": snap,
            "ref": key,
            "profile": {k: a.body[k] for k in ("type", "metrics", "rules", "scope") if k in a.body},
            "selection": a.selection,
        }
        retain(m["reports"], key, info, MAX_REPORTS)
        retain(m["actions"], m["origin_key"], key, 64)
        m["last_report"] = key
        m["pinned_request_snapshot"] = {
            k: v for k, v in snap.items() if k in ("state_seq", "derive_key", "build_key")
        }
        m.pop("pending", None)
        if a.body["type"] in ("audit", "full"):
            out = finding_page(body, info, m, ctx.job_id)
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
        else:
            out = metric_page(body, info, ctx.job_id)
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
