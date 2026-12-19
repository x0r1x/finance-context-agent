"""A bounded read-before-ask policy. It proposes a lookup, never an answer or source choice."""

from __future__ import annotations

import re

from finance_context_agent.v2.focus import previous_focus, source_scope
from finance_context_agent.v2.tools.data_contract import by_period, norm

# Only an entire temporal follow-up may inherit a subject automatically. An added subject,
# book, operation, scenario or qualifier leaves the ordinary planner in control.
_PERIOD_ONLY = re.compile(
    r"(?:(?:а|и|теперь|тогда)\s+)*(?:(?:за|в|на)\s+)?"
    r"(?:(?:19|20)\d{2}(?:\s*[-/]?\s*[qк][1-4]|\s+год(?:у)?)?|"
    r"(?:прошл|предыдущ|следующ)\w*\s+(?:квартал|год)\w*)[?!.]*",
    re.I,
)
_QUOTED = re.compile(r'«([^«»]{1,180})»|"([^"]{1,180})"')
_PERIOD_KEY = re.compile(r"((?:19|20)\d{2})(?:Q([1-4]))?", re.I)
_BASES = ("standalone_quarter", "year_to_date", "full_year")
_UNSUPPORTED_BASIS = "unsupported"
_EXPLICIT_SCOPE = re.compile(r"\b(?:лист\w*|раздел\w*|книг\w*|вкладк\w*)\b|!", re.I)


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


def _requested_basis(fragment):
    # Quoted row/sheet names can contain these words without requesting a basis.
    text = _QUOTED.sub(" ", norm(fragment))
    matches = [
        basis
        for basis, pattern in (
            (
                "standalone_quarter",
                r"\b(?:отдельно|только)\s+за\s+квартал\b|\bstandalone quarter\b",
            ),
            ("year_to_date", r"\bнарастающим итогом\b|\byear.to.date\b|\bytd\b"),
            ("full_year", r"\bза\s+(?:весь|полный)\s+год\b|\bfull year\b"),
        )
        if re.search(pattern, text)
    ]
    if not matches:
        return None
    if len(matches) != 1:
        return _UNSUPPORTED_BASIS
    # A basis mentioned for another clause is not permission to narrow this one.
    if re.search(
        r"\b(?:не|без|кроме|или|и|затем|также|сравн\w*|not|without|except|or|and|then|compare)\b"
        r"|[;!?](?=\s*\S)|\.(?=\s+\w)",
        text,
    ):
        return _UNSUPPORTED_BASIS
    return matches[0]


def _verified_bases(source):
    period = _PERIOD_KEY.fullmatch(str(source.get("period_id", "")))
    timeline = source.get("timeline") or {}
    if not period:
        return []
    year, quarter = period.groups()
    month = int(quarter) * 3 if quarter else 12
    # Dates must actually end in the requested period, not just describe *a* full quarter/year.
    if not str(timeline.get("end_date", "")).startswith(f"{year}-{month:02d}-"):
        return []
    bases = [b for b in _BASES if by_period(timeline, b)]
    if not quarter:
        return ["full_year"] if "full_year" in bases else []
    return [b for b in bases if b != "full_year"]


def _period(text, prior):
    if not _PERIOD_ONLY.fullmatch(text):
        return None
    year = re.search(r"(?:19|20)\d{2}", text)
    if year:
        quarter = re.search(r"[qк]([1-4])", text, re.I)
        return year[0] + ("Q" + quarter[1] if quarter else "")
    prior = _PERIOD_KEY.fullmatch(prior)
    quarter = "квартал" in text.casefold()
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
    return (
        _same_row(fresh, previous)
        and fresh.get("scenario") == previous.get("scenario")
        and norm(fresh.get("period_id")) == norm(hint["wanted_period"])
        and (previous.get("timeline") or {}).get("axis_id")
        == (fresh.get("timeline") or {}).get("axis_id")
        and (previous.get("unit") or {}).get("currency")
        == (fresh.get("unit") or {}).get("currency")
        and bool(_verified_bases(fresh))
    )


def _basis_ok(fact, source, basis):
    if basis is None:
        return fact.get("period_unique") is True
    return basis in _verified_bases(source)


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
    """In a compound answer suppress unsupported basis only; verify the survivor normally."""
    if hint["phase"] != "named_read":
        return parts
    blocked = {
        id(part)
        for part in _named_parts(hint, parts)
        if part.refs and _requested_basis(part.quote) == _UNSUPPORTED_BASIS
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
        and (wanted := _period(q, source["period_id"]))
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
