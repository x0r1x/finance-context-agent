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
    bases = _verified_bases(source)
    declared = fact.get("read_basis")
    if declared in bases:
        return {**source, "basis": declared}
    # Q1 is both quarterly and accumulated; dates alone do not identify a basis.
    if not declared and len(bases) == 1:
        return {**source, "basis": bases[0]}
    return None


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
    if hint["phase"] == "named_read" and name == "read_series":
        return args.row_ref == hint["scope"]["row_ref"]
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
        and previous["basis"] in _verified_bases(fresh)
    )


def recovery_result_matches(hint, out):
    facts = out.get("facts") or []
    if hint["phase"] == "named_read":
        return out.get("status") in {"ok", "partial"} and any(
            len(f.get("citations", [])) == 1 and _same_row(f["citations"][0], hint["scope"])
            for f in facts
        )
    return (
        out.get("status") == "ok"
        and len(facts) == 1
        and len(facts[0].get("citations", [])) == 1
        and _period_source_matches(hint, facts[0]["citations"][0])
    )


def recovery_finish_matches(hint, parts, facts):
    """Check the affected answer fragment; unrelated fragments keep normal verification."""
    if hint["phase"] == "named_read":
        related = [
            part
            for part in parts.parts
            if norm(hint["lookup_text"]) in {norm(a or b) for a, b in _QUOTED.findall(part.quote)}
        ]
        source_matches = lambda c: _same_row(c, hint["scope"])  # noqa: E731
    else:
        related = parts.parts
        source_matches = lambda c: _period_source_matches(hint, c)  # noqa: E731
    # A premise marked missing with no selected evidence is not an asserted answer.
    return bool(related) and all(
        facts.get(ref, {}).get("citations")
        and all(source_matches(c) for c in facts[ref]["citations"])
        for part in related
        for ref in part.refs
    )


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
            "свежим чтением запрошенного периода с прежним basis. Не переноси старое число. Если "
            "подтвердить выбор нельзя, задай исходное уточнение.",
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
