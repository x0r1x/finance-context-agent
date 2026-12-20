"""Inspect an immutable FAS report; model-visible handles never select a 'latest' report."""

from __future__ import annotations

from typing import Any

from finance_context_agent.v2.pending import ref, safe_id, snapshot

MAX_VIEWS = 24
MAX_REPORTS = 24
MAX_OUTPUT = 20


class EvidenceError(ValueError):
    """Cannot support the requested claim using the saved report."""


def retain(d: dict, key: str, value: Any, cap: int) -> None:
    d.pop(key, None)
    d[key] = value
    while len(d) > cap:
        del d[next(iter(d))]


def validate_report(body: Any, *, aid: str, kind: str) -> dict:
    if not isinstance(body, dict) or not safe_id(aid) or body.get("analysis_id") != aid:
        raise EvidenceError("analysis_identity_mismatch")
    if body.get("status") != "succeeded" or not isinstance(body.get("result_data"), dict):
        raise EvidenceError("analysis_not_published")
    if (body.get("summary") or {}).get("code") != f"{kind}_completed":
        raise EvidenceError("analysis_type_mismatch")
    if not snapshot(body).get("build_key"):
        raise EvidenceError("analysis_snapshot_unknown")
    return body


def citations(report: dict, ids: list[str], job: str) -> list[dict]:
    wanted = set(ids)
    by_id = {}
    for c in report.get("citations") or []:
        if not isinstance(c, dict) or c.get("cell_id") not in wanted:
            continue
        if not c.get("sheet") or not c.get("cell") or c["cell_id"] != f"{c['sheet']}!{c['cell']}":
            continue
        result = {
            "job_id": job,
            "snapshot": report["build_key"],
            "analysis_id": report["analysis_id"],
            **{
                k: c[k]
                for k in (
                    "sheet",
                    "cell",
                    "cell_id",
                    "row_key",
                    "axis_id",
                    "period_id",
                    "label",
                    "unit",
                    "value",
                    "value_status",
                    "normalized_value",
                )
                if k in c
            },
        }
        if "scale_factor" in c:
            result["scale"] = c["scale_factor"]
        if c["cell_id"] in by_id and by_id[c["cell_id"]] != result:
            raise EvidenceError("conflicting_citations")
        by_id[c["cell_id"]] = result
    return [by_id[k] for k in dict.fromkeys(ids) if k in by_id]


def inspect_finding(f: dict, report: dict, job: str) -> tuple[dict, dict, list]:
    if not isinstance(f, dict) or not safe_id(f.get("fingerprint")) or not f.get("code"):
        raise EvidenceError("finding_identity_unconfirmed")
    locations = f.get("locations")
    ids = [x["cell_id"] for x in locations or [] if isinstance(x, dict) and x.get("cell_id")]
    cites = citations(report, ids, job)
    missing = []
    if not cites:
        missing.append("finding_source_cell_unavailable")
    if f.get("truncated") or f.get("evidence_complete") is False or len(set(ids)) > len(cites):
        missing.append("finding_evidence_incomplete")
    code = str(f["code"])
    assessment = "unchecked" if code.endswith("_unchecked") else "finding"
    data = {
        "code": code,
        "assessment": assessment,
        "fingerprint": f["fingerprint"],
        "severity": f.get("severity"),
        "kind": f.get("finding_kind"),
    }
    prefix = "Сверку не удалось выполнить" if assessment == "unchecked" else "Замечание FAS"
    params = f.get("params") if isinstance(f.get("params"), dict) else {}
    # Preserve the recorded reasons/operands without treating them as new instructions or
    # extrapolating them to other cells. Ignore whole-book formulas and long arrays here.
    details = {
        k: v
        for k, v in list(params.items())[:12]
        if isinstance(k, str)
        and (isinstance(v, (int, float, bool)) or isinstance(v, str) and len(v) <= 240)
    }
    if details:
        data["recorded_params"] = details
    text = f"{prefix}: {code}."
    if details:
        text += " Параметры FAS: " + "; ".join(f"{k}: {v}" for k, v in details.items()) + "."
    fact = {
        "text": text,
        "citations": cites,
        "analysis_id": report["analysis_id"],
        "finding_ref": f["fingerprint"],
    }
    return data, fact, missing


def finding_page(
    report: dict,
    info: dict,
    memory: dict,
    job: str,
    *,
    start: int = 1,
    limit: int = 5,
    code: str | None = None,
    severity: str | None = None,
) -> dict:
    rows = report["result_data"].get("findings")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise EvidenceError("finding_list_unavailable")
    lis = [
        r
        for r in rows
        if (code is None or r.get("code") == code)
        and (severity is None or r.get("severity") == severity)
    ]
    page = lis[start - 1 : start - 1 + limit]
    fingerprints = [r.get("fingerprint") for r in page]
    if any(not safe_id(f) for f in fingerprints) or len(set(fingerprints)) != len(fingerprints):
        raise EvidenceError("finding_identity_unconfirmed")
    key = ref("v_", info["ref"], str(start), code or "", severity or "", *fingerprints)
    view = {"report_ref": info["ref"], "fingerprints": fingerprints}
    retain(memory["views"], key, view, MAX_VIEWS)
    aid = report["analysis_id"]
    missing = []
    facts = []
    amount = len(page)
    if len(lis) > amount:
        missing.append("only_a_page_shown")
    if report.get("warnings") or report.get("needs_input"):
        missing.append("analysis_reports_limitations")
    # Coverage belongs to the requested rules, including ones with zero findings.
    # A pass for another period or another check cannot clear a recorded gap.
    coverage = report["result_data"].get("rule_coverage")
    rules = info.get("profile", {}).get("rules")
    incomplete = isinstance(coverage, list) and any(
        isinstance(point, dict)
        and isinstance(point.get("code"), str)
        and (rules is None or point["code"] in rules)
        and (code is None or point["code"] == code)
        and point.get("status") in ("not_checked", "insufficient_data")
        for point in coverage
    )
    if incomplete:
        missing.append("rule_coverage_incomplete")
    facts.append(
        {
            "analysis_id": aid,
            "citations": [],
            "text": (
                f"В сохранённом отчёте FAS найдено замечаний по указанному отбору: {len(lis)}. "
                "Это не подтверждает прохождение остальных проверок."
                + (
                    " Часть сверок FAS не выполнена или для них недостаточно данных."
                    if incomplete
                    else ""
                )
            ),
        }
    )
    items = []
    for number, f in enumerate(page, 1):
        d, fact, reasons = inspect_finding(f, report, job)
        # Missing source cells affect the drill-down, not the existence of a reported finding.
        items.append({"number": number, **d, "source_gaps": reasons})
        fact["issued_view_ref"] = key
        facts.append(fact)
    return {
        "status": "partial" if missing else "ok",
        "facts": facts,
        "missing": missing,
        "data": {
            "report_ref": info["ref"],
            "view_ref": key,
            "analysis_id": aid,
            "items": items,
            "found": len(lis),
            "shown": amount,
            "start": start,
            "next_start": start + amount if start + amount <= len(lis) and amount else None,
            "checks_passed": None,
            "is_latest": report.get("is_latest"),
        },
    }


def metric_page(
    report: dict,
    info: dict,
    job: str,
    *,
    metric: str | None = None,
    period: str | None = None,
    variant: str | None = None,
    axis_id: str | None = None,
    required_inputs: list[str] | None = None,
    limit: int = 10,
    start: int = 1,
) -> dict:
    rows = report["result_data"].get("ratios")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise EvidenceError("metric_rows_unavailable")
    requested = info["profile"].get("metrics", [])
    selected_scope = info.get("selection", {})
    period = period or selected_scope.get("period")
    axis_id = axis_id or selected_scope.get("axis_id")
    variant = variant or selected_scope.get("variant")
    required_inputs = required_inputs or selected_scope.get("required_inputs")
    selected = [
        r
        for r in rows
        if r.get("metric") in requested
        and (not metric or metric == r["metric"])
        and (not period or period == r.get("period_id"))
        and (not variant or variant == r.get("variant"))
        and (not axis_id or axis_id == r.get("axis_id"))
    ]
    facts = []
    missing = []
    for r in selected[start - 1 : start - 1 + limit]:
        ids = r.get("cell_ids")
        if not isinstance(ids, list) or not all(isinstance(c, str) for c in ids):
            ids = []
        cites = citations(report, ids, job)
        tag = " / ".join(
            str(x)
            for x in (r["metric"], r.get("period_id"), r.get("variant"), r.get("axis_id"))
            if x
        )
        confirmed = (
            r.get("status") == "computed"
            and r.get("value") is not None
            and r.get("period_id")
            and len(cites) == len(set(ids))
            and cites
        )
        inputs_match = (
            not required_inputs
            or isinstance(r.get("actual_inputs"), list)
            and set(r["actual_inputs"]) == set(required_inputs)
        )
        if not confirmed or not inputs_match:
            reason = (
                "requested_composition_not_proven"
                if not inputs_match
                else r.get("reason") or "inputs_or_citations_not_confirmed"
            )
            missing.append(f"{tag}: {reason}")
            facts.append(
                {
                    "text": f"{tag}: расчёт не подтверждён ({reason}).",
                    "analysis_id": report["analysis_id"],
                    "citations": [],
                }
            )
            continue
        facts.append(
            {
                "text": f"{tag}: {r['value']}" + (f" {r['unit']}" if r.get("unit") else "") + ".",
                "analysis_id": report["analysis_id"],
                "citations": cites,
            }
        )
    if not selected:
        missing.append("matching_metric_or_period_unavailable")
    if len(selected) > len(facts):
        missing.append("only_a_page_shown")
    if report.get("warnings") or report.get("needs_input"):
        missing.append("analysis_reports_limitations")
    return {
        "status": "partial" if missing else "ok",
        "facts": facts,
        "missing": missing,
        "data": {
            "report_ref": info["ref"],
            "analysis_id": report["analysis_id"],
            "found": len(selected),
            "shown": len(facts),
            "start": start,
            "next_start": start + len(facts)
            if start + len(facts) <= len(selected) and facts
            else None,
        },
    }
