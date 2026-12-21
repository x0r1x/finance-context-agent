"""Discovery never grants access. Only the authenticated registry issues book handles."""

from __future__ import annotations

from finance_context_agent.clients.registry import owner_key
from finance_context_agent.v2.runtime import ToolContext, token


async def allowed(ctx: ToolContext) -> list[str]:
    return await ctx.registry.jobs(owner_key(ctx.client, ctx.user_id))


async def books(ctx: ToolContext, name: str, args: dict, *, scoped: bool = False) -> dict:
    jobs = await allowed(ctx)
    if name == "list_books":
        selected = jobs[:20]
        entries, grants = [], {}
        for job in selected:
            summary, _ = await ctx.parser.get_summary(job)
            display = str(
                (summary.get("meta") or {}).get("source_filename")
                or summary.get("source_filename")
                or summary.get("source_name")
                or summary.get("filename")
                or job
            )[:256]
            key = token("book_", ctx.client, ctx.user_id, job)
            grants[key] = job
            entry = {"book_ref": key, "name": display}
            if scoped and job == ctx.job_id:
                entry["selected"] = True
            entries.append(entry)
        partial = len(selected) < len(jobs)
        note = "Доступные книги: " + (", ".join(x["name"] for x in entries) or "нет") + "."
        return {
            "status": "partial" if partial else "ok",
            "data": entries,
            "facts": [{"text": note, "citations": []}],
            "state": {**ctx.state, "book_refs": grants},
        }
    job = (ctx.state.get("book_refs") or {}).get(args["book_ref"])
    if job not in jobs:
        return {"status": "missing", "missing": ["book_not_available"]}
    summary, etag = await ctx.parser.get_summary(job)
    if not etag:
        return {"status": "missing", "missing": ["publication_unknown"]}
    title = str(
        (summary.get("meta") or {}).get("source_filename")
        or summary.get("source_filename")
        or summary.get("source_name")
        or summary.get("filename")
        or job
    )[:256]
    same = job == ctx.job_id and etag == ctx.state.get("fcb_etag")
    saved = dict(ctx.state) if same else {"book_refs": ctx.state.get("book_refs", {})}
    saved.update(fcb_etag=etag, active_job=job)
    return {
        "status": "ok",
        "state": saved,
        "selected_job": job,
        "data": {"book_name": title},
        "facts": [{"text": f"Открыта книга {title}.", "citations": []}],
    }
