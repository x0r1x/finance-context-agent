"""A bounded read-before-ask policy. It proposes a lookup, never an answer or source choice."""

from __future__ import annotations

import re

from finance_context_agent.v2.focus import previous_focus, source_scope
from finance_context_agent.v2.tools.data_contract import norm

# Only an entire temporal follow-up may inherit a subject automatically. An added subject,
# book, operation, scenario or qualifier leaves the ordinary planner in control.
_PERIOD_ONLY = re.compile(
    r"(?:(?:а|и|теперь|тогда)\s+)*(?:(?:за|в|на)\s+)?"
    r"(?:(?:19|20)\d{2}(?:\s*[-/]?\s*[qк][1-4]|\s+год(?:у)?)?|"
    r"(?:прошл|предыдущ|следующ)\w*\s+(?:квартал|год)\w*)[?!.]*",
    re.I,
)
_QUOTED = re.compile(r'«([^«»]{1,180})»|"([^"]{1,180})"')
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
    return source


def _period(text, prior):
    if not _PERIOD_ONLY.fullmatch(text):
        return None
    year = re.search(r"(?:19|20)\d{2}", text)
    if year:
        quarter = re.search(r"[qк]([1-4])", text, re.I)
        return year[0] + ("Q" + quarter[1] if quarter else "")
    prior = re.fullmatch(r"((?:19|20)\d{2})(?:Q([1-4]))?", prior, re.I)
    quarter = "квартал" in text.casefold()
    if not prior or bool(prior[2]) != quarter:
        return None
    delta = 1 if "следующ" in text.casefold() else -1
    if not quarter:
        return str(int(prior[1]) + delta)
    y, offset = divmod(int(prior[1]) * 4 + int(prior[2]) - 1 + delta, 4)
    return f"{y}Q{offset + 1}"


def recovery_query_matches(hint, args):
    if "lookup_text" not in hint:
        return True
    # A pre-filtered catalog can make a duplicate look unique.
    return norm(args.query) == norm(hint["lookup_text"]) and not (
        args.sheet or args.section or args.alternatives
    )


def recovery_result_matches(hint, out):
    if out.get("status") != "ok":
        return False
    if "lookup_text" in hint:
        exact = [r for r in out.get("data", {}).get("rows", []) if r.get("selectable")]
        return len(exact) == 1 and norm(exact[0].get("label")) == norm(hint["lookup_text"])
    facts = out.get("facts") or []
    if len(facts) != 1 or len(facts[0].get("citations", [])) != 1:
        return False
    previous, fresh = hint["previous_cell"], facts[0]["citations"][0]
    if any(
        previous.get(k) != fresh.get(k)
        for k in ("job_id", "snapshot", "sheet", "row_key", "scenario")
    ):
        return False
    return (
        norm(fresh.get("period_id")) == norm(hint["wanted_period"])
        and previous.get("timeline", {}).get("axis_id") == fresh.get("timeline", {}).get("axis_id")
        and (previous.get("unit") or {}).get("currency")
        == (fresh.get("unit") or {}).get("currency")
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
            "свежим чтением запрошенного периода. Не переноси прежнее число. Если подтвердить "
            "выбор нельзя, задай исходное уточнение.",
            "previous_cell": source,
            "wanted_period": wanted,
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
            "allow": ["find_rows"],
        }
    return None
