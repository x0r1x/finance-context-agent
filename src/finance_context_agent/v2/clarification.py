"""Bounded read-before-ask policy and server-rendered choices for scope dialogues."""

from __future__ import annotations

import re

from finance_context_agent.v2.clarification_reply import open_prompt, ordinal_mentions
from finance_context_agent.v2.focus import previous_focus, source_scope
from finance_context_agent.v2.tools.data_contract import Gap, norm
from finance_context_agent.v2.tools.period_scope import matches_period, verified_bases
from finance_context_agent.v2.tools.period_scope import requested_basis as _requested_basis
from finance_context_agent.v2.tools.question_scope import (
    _TITLE,
    scoped_text,
    without_titles,
)
from finance_context_agent.v2.tools.scope_request import operations
from finance_context_agent.v2.tools.selection import SOURCE_SLOTS, source_choice

_QUESTIONS = {
    "inputs": (
        "Какие периоды запрещено читать и использовать? Повторите запрос целиком, "
        "указав запрет для каждого периода отдельной фразой."
    ),
    "book": "Какую книгу открыть?",
    "sheet": "Какой лист использовать?",
    "row": "Какую строку использовать? Укажите её название и при необходимости раздел.",
    "period": "Какие периоды нужно учесть?",
    "scenario": "Какой сценарий использовать?",
    "method": "Какую методику расчёта использовать?",
    "phase": "Какие периоды считать фактом, а какие — прогнозом?",
    "perimeter": "Какой периметр отчётности использовать?",
    "report": "Какой отчёт использовать?",
    "basis": "За какой интервал нужны данные — за отдельный квартал, с начала года или за год?",
    "other": "Какой результат вы хотите получить?",
}


def choice_refs(question, query, rows):
    """A lookup can propose synonyms. Only suggest literal, user-grounded candidates."""
    term = norm(query)
    if not term or not any(ch.isalpha() for ch in term):
        return []
    token = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
    if not token.search(without_titles(question)):
        return []
    return [
        r["ref"]
        for r in rows
        if token.search(norm(r.get("label"))) and scoped_text(question, r, rows) is not None
    ]


def _lookup_options(ctx, state, field):
    data = state.get("data_v2", {})
    snapshot = state.get("fcb_etag")
    identity = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id, snapshot]
    saved = data.get("identity") or []
    if not ctx.job_id or not snapshot or len(saved) != 6 or saved[:5] != identity or not saved[5]:
        return []
    rows = data.get("rows", {})
    titles = dict.fromkeys(rows[r][field] for r in ctx.task.get("choice_refs", []) if r in rows)
    # Never let a title break out of its quotation or introduce another line.
    if len(titles) < 2 or any(not t.isprintable() or "«" in t or "»" in t for t in titles):
        return []
    return list(titles) if len(_quoted_options(titles)) <= 1024 else []


def _quoted_options(titles):
    return ", ".join(f"«{title}»" for title in titles)


def paused_task(ctx, slot, state):
    text, options = scoped_question(ctx, slot, state)
    owner = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id]
    identity = state.get("data_v2", {}).get("identity")
    if not identity or identity[:4] != owner or len(identity) != 6:
        identity = [*owner, state.get("fcb_etag"), None]
    return open_prompt(ctx.task, identity, slot, text, options)


def scoped_question(ctx, slot, state):
    """Only the slot comes from clarify. A lookup supplies names, never facts or counts."""
    requirements = ctx.task.get("requirements", [])
    if slot in {"method", "other"}:
        for req in requirements:
            if req.get("open_criteria"):
                target = f" в части {req['part']}" if len(requirements) > 1 else ""
                if req["operations"]:
                    return f"По какому ещё условию выбрать период{target}?", []
                return (
                    f"По какому условию выбрать период{target} — "
                    "нужен минимум, максимум или другой критерий?",
                    [],
                )
    if slot == "method":
        try:
            requested = (
                {op for r in requirements for op in r["operations"]}
                if requirements
                else operations(ctx.question)
            )
            if requested == {"pct_change"}:
                return "Какую базу использовать для расчёта процентного изменения?", []
        except Gap:
            pass  # Ambiguous operation. Ask about the method without assuming one.
    if slot in {"sheet", "row"}:
        options = _lookup_options(ctx, state, "sheet" if slot == "sheet" else "label")
        if options:
            if slot == "sheet":
                return f"Какой лист использовать — {_quoted_options(options)} или другой?", options
            return f"Какую строку использовать — {_quoted_options(options)} или другую?", options
    return _QUESTIONS[slot], []


# Only an entire temporal follow-up may inherit a subject automatically. An added subject,
# book, operation, scenario or qualifier leaves the ordinary planner in control.
_PERIOD_ONLY = re.compile(
    r"(?:(?:а|и|теперь|тогда|and)\s+)*(?:(?:за|в|на|for|on)\s+)?"
    r"(?:(?:19|20)\d{2}(?:\s*[-/]?\s*[qк][1-4]|\s+год(?:у)?|-\d{2}-\d{2})?|"
    r"\d{2}\.\d{2}\.(?:19|20)\d{2}|"
    r"(?:прошл|предыдущ|следующ)\w*\s+(?:квартал|год)\w*)[?!.]*",
    re.I,
)
_QUOTED = re.compile(r'«([^«»]{1,180})»|"([^"]{1,180})"')
_PERIOD_KEY = re.compile(r"((?:19|20)\d{2})(?:Q([1-4]))?", re.I)
_EXPLICIT_SCOPE = re.compile(r"\b(?:лист\w*|раздел\w*|книг\w*|вкладк\w*)\b|!", re.I)


def orphaned_choice(question, options):
    """A choice by itself cannot start a task after the question was cancelled."""
    text = norm(question).strip(" .!?")
    titles = {norm(title).strip(" .!?") for title in options}
    if (
        text in titles
        or _PERIOD_ONLY.fullmatch(text)
        or any(source_choice(slot, text) for slot in SOURCE_SLOTS)
    ):
        return True
    text = re.sub(r"^(?:пожалуйста|please)[, ]+|[, ]+(?:пожалуйста|please)$", "", text)
    text = re.sub(
        r"^(?:(?:выбираю|давай(?:те)?|choose|use) )?(?:the )?"
        r"(?:(?:на )?листе? |строк[уа] |вариант |sheet |row |option )?",
        "",
        text,
    )
    if literal := re.fullmatch(_TITLE, text):
        return literal[1] in titles
    # A position in the cancelled menu has no binding. Use the same ordinal
    # detector as reply resolution, regardless of surrounding words.
    return text in titles or bool(ordinal_mentions(text))


def last_direct_cell(s, mem, job):
    """One direct cell from the immediately preceding successful, visible answer."""
    if not job or not s.get("satisfactory") or not mem.get("fcb_etag"):
        return None
    history = previous_focus(mem, job)
    displayed = history[-1]["ordered"] if history else []
    if len(displayed) != 1:
        return None
    fact = displayed[0]
    sources = fact.get("sources", [])
    if fact.get("partial") or not fact.get("direct_read") or len(sources) != 1:
        return None
    source = sources[0]
    if (
        len(s.get("citations") or []) != 1
        or source_scope(s["citations"][0]) != source
        or source.get("job_id") != job
        or source.get("snapshot") != mem["fcb_etag"]
        or not all(source.get(k) for k in ("sheet", "row_key", "label", "cell", "period_id"))
    ):
        return None
    # read_series/read_table arguments are model proposals, not user instructions.
    basis = _requested_basis(fact["quote"])
    if not _basis_ok(fact, source, basis):
        return None
    return {**source, "basis": basis}


def _period(text, source):
    if not _PERIOD_ONLY.fullmatch(text):
        return None
    if day := re.search(r"\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}", text):
        key = "-".join(reversed(day[0].split(".")))
        return key if matches_period(key, {"period_id": key}) else None
    year = re.search(r"(?:19|20)\d{2}", text)
    if year:
        quarter = re.search(r"[qк]([1-4])", text, re.I)
        return year[0] + ("Q" + quarter[1] if quarter else "")
    key = source["period_id"]
    quarter = "квартал" in text.casefold()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", key):
        # Relative shifts need evidence of the previous granularity, not just its end.
        if quarter:
            key = f"{key[:4]}Q{int(key[5:7]) // 3}"
        else:
            key = key[:4]
        if not matches_period(key, source):
            return None
    prior = _PERIOD_KEY.fullmatch(key)
    if not prior or bool(prior[2]) != quarter:
        return None
    delta = 1 if "следующ" in text.casefold() else -1
    if not quarter:
        return str(int(prior[1]) + delta)
    y, offset = divmod(int(prior[1]) * 4 + int(prior[2]) - 1 + delta, 4)
    return f"{y}Q{offset + 1}"


def recovery_query_matches(hint, name, args):
    if hint["phase"] == "lookup":
        # A pre-filtered catalog can make a duplicate look unique.
        return norm(args.query) == norm(hint["lookup_text"]) and not (
            args.sheet or args.section or args.alternatives
        )
    if hint["phase"] == "named_read":
        scope = hint["scope"]
        if name == "read_series":
            return args.row_ref == scope["row_ref"]
        if name == "read_table":
            return any(_named_group(r.sheet, r.label, scope) for r in args.rows)
    return True


_SCOPE = ("job_id", "snapshot", "sheet", "row_key")


def named_scope(hint, out, job):
    if out.get("status") != "ok":
        return None
    selected = [row for row in out.get("data", {}).get("rows", []) if row.get("selectable")]
    if len(selected) != 1 or norm(selected[0].get("label")) != norm(hint["lookup_text"]):
        return None
    ref = selected[0].get("ref")
    st = out.get("state") or {}
    # Internal record, not the model's chosen sheet/label or a displayed search rank.
    row = (st.get("data_v2") or {}).get("rows", {}).get(ref) or {}
    if not all((ref, row.get("row_key"), row.get("sheet"), st.get("fcb_etag"))):
        return None
    return {
        "job_id": job,
        "snapshot": st["fcb_etag"],
        "sheet": row["sheet"],
        "row_key": row["row_key"],
        "row_ref": ref,
        "label": row["label"],
    }


def _same_row(source, expected):
    return all(source.get(k) == expected.get(k) for k in _SCOPE)


def _named_group(sheet, label, scope):
    return norm(sheet) == norm(scope["sheet"]) and norm(label) == norm(scope["label"])


def _period_source_matches(hint, fresh):
    previous = hint["previous_cell"]
    prior = verified_bases(previous)
    current = verified_bases(fresh)
    return (
        _same_row(fresh, previous)
        and all(
            fresh.get(k) == previous.get(k) for k in ("scenario", "phase", "perimeter", "report")
        )
        and matches_period(previous["period_id"], previous)
        and matches_period(hint["wanted_period"], fresh)
        and (previous.get("timeline") or {}).get("axis_id")
        == (fresh.get("timeline") or {}).get("axis_id")
        and (previous.get("unit") or {}).get("currency")
        == (fresh.get("unit") or {}).get("currency")
        and bool(current)
        and (not prior or not set(prior).isdisjoint(current))
    )


def _basis_ok(fact, source, basis):
    if basis is None:
        return fact.get("period_unique") is True and matches_period(source.get("period_id"), source)
    return basis in verified_bases(source)


def recovery_result_matches(hint, out):
    facts = out.get("facts") or []
    if hint["phase"] == "named_read":
        scope = hint["scope"]
        if out.get("status") not in {"ok", "partial"}:
            return False
        if any(
            len(f.get("citations", [])) == 1 and _same_row(f["citations"][0], scope) for f in facts
        ):
            return True
        # A direct batch may have a missing named row while proving a different obligation.
        # The final guard still requires the missing row's fragment to explicitly be a gap.
        return (
            bool(facts)
            and out.get("status") == "partial"
            and any(
                _named_group(group.get("sheet"), group.get("label"), scope)
                and group.get("status") == "missing"
                for group in (out.get("data") or {}).get("rows", [])
            )
        )
    return (
        out.get("status") == "ok"
        and len(facts) == 1
        and len(facts[0].get("citations", [])) == 1
        and _period_source_matches(hint, facts[0]["citations"][0])
        and _basis_ok(facts[0], facts[0]["citations"][0], hint["previous_cell"]["basis"])
    )


def _named_parts(hint, parts):
    label = norm(hint["lookup_text"])
    return [
        part
        for part in parts.parts
        if label in {norm(a or b) for a, b in _QUOTED.findall(part.quote)}
    ]


def keep_independent_parts(hint, parts, facts):
    """A missing or wrong interval need not suppress a proven, independent row."""
    if hint["phase"] != "named_read":
        return parts
    blocked = {
        id(part)
        for part in _named_parts(hint, parts)
        if (basis := _requested_basis(part.quote))
        and any(
            basis not in verified_bases(source)
            for ref in part.refs
            for source in facts.get(ref, {}).get("citations", [])
            if _same_row(source, hint["scope"])
        )
    }
    if blocked:
        # A sibling using the same row (including a calculation with that cell in
        # its lineage) is not independent and cannot survive this basis gap.
        blocked.update(
            id(part)
            for part in parts.parts
            if any(
                _same_row(source, hint["scope"])
                for ref in part.refs
                for source in facts.get(ref, {}).get("citations", [])
            )
        )
    # If nothing answerable remains, the ordinary clarification guard asks the user.
    if not blocked or not any(part.refs and id(part) not in blocked for part in parts.parts):
        return parts
    return parts.model_copy(
        update={
            "parts": [
                part.model_copy(update={"refs": [], "missing": True})
                if id(part) in blocked
                else part
                for part in parts.parts
            ]
        }
    )


def recovery_finish_matches(hint, parts, facts):
    """Check the affected answer fragment; unrelated fragments keep normal verification."""
    named = hint["phase"] == "named_read"
    related = _named_parts(hint, parts) if named else parts.parts
    for part in related:
        basis = _requested_basis(part.quote) if named else hint["previous_cell"]["basis"]
        for ref in part.refs:
            fact = facts.get(ref, {})
            sources = fact.get("citations") or []
            if not fact.get("direct_read") or len(sources) != 1:
                return False
            source = sources[0]
            if not _basis_ok(fact, source, basis) or not (
                _same_row(source, hint["scope"]) if named else _period_source_matches(hint, source)
            ):
                return False
    # A premise marked missing with no selected evidence is not an asserted answer.
    return bool(related)


def inspect_before_asking(s, ctx, slot, limit, tools):
    """Return at most one scoped instruction when there is time for fresh read + verify.

    No action is taken on the model's behalf; the only allowed next step is a read
    or the original interrupt. No new retry once discovery in this turn has started.
    """
    if (
        not ctx.job_id
        or slot not in {"sheet", "row"}
        or s.get("checked_clarification")
        or set(s.get("steps") or []) - {"open_book", "list_books"}
        or s.get("preceding_prompt")
    ):
        return None
    q = ctx.question.strip()
    remaining = limit - s["budget"]
    source = s.get("last_direct_cell")
    if (
        source
        and source["job_id"] == ctx.job_id
        and source["snapshot"] == ctx.state.get("fcb_etag")
        and (wanted := _period(q, source))
        and "read_table" in tools.handlers
        and remaining >= 3
    ):
        return {
            "instruction": "Вопрос меняет только период. Проверь тот же показатель, лист и раздел "
            "свежим чтением. Применяй basis, только если он явно задан. Не переноси старое "
            "число. Если есть несколько вариантов и выбор не подтверждён, уточни.",
            "previous_cell": source,
            "wanted_period": wanted,
            "phase": "period_read",
            "allow": ["read_series", "read_table"],
        }
    quoted = [a or b for a, b in _QUOTED.findall(q)]
    if (
        slot == "sheet"
        and len(quoted) == 1
        and not _EXPLICIT_SCOPE.search(q)
        and "find_rows" in tools.handlers
        and remaining >= 4
    ):
        return {
            "instruction": "В открытой книге сначала найди названную строку по каталогу. "
            "Точное название из вопроса не доказывает уникальность. При дублях не выбирай "
            "первую строку; если различие меняет ответ, уточни.",
            "lookup_text": quoted[0],
            "phase": "lookup",
            "allow": ["find_rows"],
        }
    return None
