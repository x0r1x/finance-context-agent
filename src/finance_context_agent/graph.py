"""One turn: the model talks and calls tools. Numbers are checked after."""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance_context_agent.citations import ground_reply
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserClient, ParserError
from finance_context_agent.clients.ranker import decide_margin
from finance_context_agent.periods import (
    calendar_years_in_question,
    periods_named_in_question,
    resolve_periods,
)
from finance_context_agent.prompts import (
    dialogue_state,
    summary_reminder,
    system_prompt,
    tool_reminder,
)
from finance_context_agent.scope import SCOPE_REPLY, needs_tool_reminder, outside
from finance_context_agent.select import (
    children_of,
    first_xlsx,
    is_book_list,
    is_greeting,
    is_summary,
    labels_named,
    markdown_table,
    summary_text,
    which_row,
)
from finance_context_agent.settings import Settings
from finance_context_agent.text_numbers import NUMBER
from finance_context_agent.tools import _periods, run_tool, tool_schemas

_NUMBER_TOOLS = frozenset({"read_cells", "book_brief", "calculate"})
_TOOL_NAMES = frozenset(
    item["function"]["name"] for item in tool_schemas() if item.get("function")
)
_BARE_CALL = re.compile(
    r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*\)|\{\s*\})$"
)
_OFFER = re.compile(r"\s*чем могу помочь[.!?…]*", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    question: str
    job_id: str
    book_name: str
    messages: list[dict[str, Any]]
    turn_messages: list[dict[str, Any]]
    pending_tools: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    calculations: list[dict[str, Any]]
    brief_values: list[str]
    draft: str
    citations: list[dict[str, Any]]
    gaps: list[str]
    satisfactory: bool
    steps: list[dict[str, Any]]
    nudged: bool
    nudge_now: bool
    summary_nudged: bool
    outside: bool


def build_graph(
    parser: ParserClient,
    model: Any,
    checkpointer: Any,
    settings: Settings | None = None,
    *,
    topic: Any = None,
    ranker: Any = None,
    embedder: Any = None,
) -> Any:
    settings = settings or Settings()

    def _system(book_name: str, job_id: str, prior_user: str, prior_answer: str) -> dict[str, str]:
        return {
            "role": "system",
            "content": system_prompt()
            + " "
            + dialogue_state(
                book_name=book_name,
                job_id=job_id,
                prior_user=prior_user,
                prior_answer=prior_answer,
            ),
        }

    async def _pick_filename(question: str, names: list[str]) -> str | None:
        if ranker is None or len(names) < 2:
            return None
        criteria = {name: name for name in names}
        try:
            choice = await ranker.choose(question, criteria)
        except ModelError:
            return None
        decision = decide_margin(choice.probabilities, set(names), menu_open=False)
        if decision.get("act") == "take":
            return str(decision.get("key") or "") or None
        return None

    async def _open_named(
        filename: str,
        *,
        question: str,
        job_id: str,
        book_name: str,
        evidence: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        choose_file: bool,
    ) -> dict[str, Any]:
        outcome = await run_tool(
            "open_book",
            {"filename": filename},
            parser=parser,
            job_id=job_id,
            evidence=evidence,
            settings=settings,
        )
        result = outcome.get("result") if isinstance(outcome.get("result"), dict) else {}
        if outcome.get("job_id"):
            steps.append({"kind": "tool", "name": "open_book"})
            return {
                "job_id": str(outcome["job_id"]),
                "book_name": str(result.get("source_filename") or book_name or filename),
                "steps": steps,
            }
        names = [str(item).strip() for item in (result.get("matches") or []) if str(item).strip()]
        if len(names) > 1 and choose_file:
            chosen = await _pick_filename(question, names)
            if chosen:
                return await _open_named(
                    chosen,
                    question=question,
                    job_id=job_id,
                    book_name=book_name,
                    evidence=evidence,
                    steps=steps,
                    choose_file=False,
                )
        reply = ", ".join(names) if names else "Книга не найдена."
        return {"reply": reply, "steps": steps, "job_id": job_id, "book_name": book_name}

    def _spoken(
        messages: list[dict[str, Any]],
        text: str,
        *,
        steps: list[dict[str, Any]],
        job_id: str,
        book_name: str,
        brief_values: list[str] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        gaps: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [*messages, {"role": "assistant", "content": text}],
            "turn_messages": [],
            "pending_tools": [],
            "draft": text,
            "steps": steps,
            "job_id": job_id,
            "book_name": book_name,
            "brief_values": list(brief_values or []),
            "evidence": list(evidence or []),
            "nudge_now": False,
            "outside": False,
            "summary_nudged": True,
        }
        if gaps:
            payload["gaps"] = gaps
        return payload

    async def _summary_turn(
        state: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        question: str,
        job_id: str,
        book_name: str,
        prior_user: str,
        prior_answer: str,
    ) -> dict[str, Any] | None:
        if not is_summary(question):
            return None
        if any(step.get("name") == "book_brief" for step in state.get("steps") or []):
            return None
        steps = list(state.get("steps") or [])
        evidence = list(state.get("evidence") or [])
        brief_values = list(state.get("brief_values") or [])
        filename = first_xlsx(question)
        if filename:
            opened = await _open_named(
                filename,
                question=question,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
                steps=steps,
                choose_file=True,
            )
            if opened.get("reply"):
                return _spoken(
                    messages,
                    str(opened["reply"]),
                    steps=list(opened.get("steps") or steps),
                    job_id=str(opened.get("job_id") or job_id),
                    book_name=str(opened.get("book_name") or book_name),
                )
            job_id = str(opened["job_id"])
            book_name = str(opened["book_name"])
            steps = list(opened.get("steps") or steps)
        elif not job_id:
            return None
        brief_outcome = await run_tool(
            "book_brief",
            {},
            parser=parser,
            job_id=job_id,
            evidence=evidence,
            settings=settings,
        )
        steps.append({"kind": "tool", "name": "book_brief"})
        brief = brief_outcome.get("result") if isinstance(brief_outcome.get("result"), dict) else {}
        if brief.get("error"):
            code = str(brief.get("error") or "")
            text = "Книга ещё собирается." if code == "report_not_ready" else "Книга не найдена."
            gaps = [code] if code in ("report_not_ready", "not_found") else []
            return _spoken(
                messages,
                text,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
                gaps=gaps,
            )
        brief_values.extend(brief_outcome.get("brief_values") or [])
        steps[-1]["rendered"] = True
        await _speak_brief(
            messages,
            brief,
            book_name=book_name,
            job_id=job_id,
            prior_user=prior_user,
            prior_answer=prior_answer,
        )
        return _spoken(
            messages,
            summary_text(brief),
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            brief_values=brief_values,
            evidence=evidence,
        )

    async def _speak_brief(
        messages: list[dict[str, Any]],
        brief: dict[str, Any],
        *,
        book_name: str,
        job_id: str,
        prior_user: str,
        prior_answer: str,
    ) -> None:
        turn = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "brief-0",
                        "type": "function",
                        "function": {"name": "book_brief", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "brief-0",
                "content": json.dumps(brief, ensure_ascii=False),
            },
        ]
        packet = [
            _system(book_name, job_id, prior_user, prior_answer),
            *messages,
            *turn,
        ]
        result = await model.complete(messages=packet, tools=[])
        text = str(result.get("content") or "")
        if needs_tool_reminder(text, book_name=book_name):
            await model.complete(
                messages=[
                    *packet,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": summary_reminder()},
                ],
                tools=[],
            )

    async def _ask_row(
        labels: list[str],
        messages: list[dict[str, Any]],
        *,
        steps: list[dict[str, Any]],
        job_id: str,
        book_name: str,
        prior_user: str,
        prior_answer: str,
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        prompt = "Спроси, какая строка нужна, и не называй число. Строки: " + ", ".join(labels)
        result = await model.complete(
            messages=[
                _system(book_name, job_id, prior_user, prior_answer),
                *messages,
                {"role": "user", "content": prompt},
            ],
            tools=[],
        )
        text = _drop_offer(str(result.get("content") or "").strip())
        if not text or NUMBER.findall(text):
            text = which_row(labels)
        return _spoken(
            messages,
            text,
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            evidence=evidence,
        )

    async def _offer_children(
        rows: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        *,
        question: str,
        steps: list[dict[str, Any]],
        job_id: str,
        book_name: str,
        evidence: list[dict[str, Any]],
        catalog: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        read_keys = {str(row.get("row_key") or "") for row in rows}
        kids: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            for kid in children_of(str(row.get("label") or ""), catalog):
                key = str(kid.get("row_key") or "")
                if not key or key in read_keys or key in seen:
                    continue
                seen.add(key)
                kids.append(kid)
        if not kids:
            return None
        if len(seen) == 1:
            return await _read_row(
                kids[:1],
                messages,
                question=question,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
                catalog=catalog,
                follow=False,
            )
        return _spoken(
            messages,
            which_row(_menu_labels(kids)),
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            evidence=evidence,
        )

    async def _read_row(
        rows: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        *,
        question: str,
        steps: list[dict[str, Any]],
        job_id: str,
        book_name: str,
        evidence: list[dict[str, Any]],
        catalog: list[dict[str, Any]],
        follow: bool = True,
    ) -> dict[str, Any]:
        keys, missed = await _period_keys(question, rows, job_id)
        if missed or not keys:
            return _spoken(
                messages,
                "не нашёл",
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
            )
        row_keys = [str(row.get("row_key") or "") for row in rows if str(row.get("row_key") or "")]
        outcome = await run_tool(
            "read_cells",
            {"row_keys": row_keys, "periods": keys},
            parser=parser,
            job_id=job_id,
            evidence=evidence,
            settings=settings,
        )
        result = outcome.get("result") if isinstance(outcome.get("result"), dict) else {}
        found = [item for item in (result.get("observations") or []) if isinstance(item, dict)]
        steps = [*steps, {"kind": "tool", "name": "read_cells"}]
        if _series_blank(found):
            if follow:
                offered = await _offer_children(
                    rows,
                    messages,
                    question=question,
                    steps=steps,
                    job_id=job_id,
                    book_name=book_name,
                    evidence=evidence,
                    catalog=catalog,
                )
                if offered is not None:
                    return offered
            return _spoken(
                messages,
                "не нашёл",
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
            )
        return _spoken(
            messages,
            _series_text(found),
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            evidence=[*evidence, *found],
        )

    async def _period_keys(
        question: str, rows: list[dict[str, Any]], job_id: str
    ) -> tuple[list[str], bool]:
        catalog, _etag = await parser.get_axes(job_id)
        axes = [axis for axis in (catalog.get("axes") or []) if isinstance(axis, dict)]
        named = periods_named_in_question(question, axes)
        years = calendar_years_in_question(question)
        axis_ids = _axis_ids(rows, axes)
        if named or years:
            resolved, error = resolve_periods(named or years, axes, axis_ids)
            return (resolved, True) if error or not resolved else (resolved, False)
        allowed = set(axis_ids)
        pool = [axis for axis in axes if not allowed or str(axis.get("id") or "") in allowed]
        keys: list[str] = []
        seen: set[str] = set()
        for period in _periods(pool):
            key = str(period.get("period_key") or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            keys.append(key)
        if not keys:
            return [], True
        return keys[: settings.observation_cap], False

    async def _row_turn(
        state: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        question: str,
        job_id: str,
        book_name: str,
        prior_user: str,
        prior_answer: str,
    ) -> dict[str, Any] | None:
        if is_greeting(question) or is_summary(question) or is_book_list(question):
            return None
        filename = first_xlsx(question)
        if not job_id and not filename:
            return None
        steps = list(state.get("steps") or [])
        evidence = list(state.get("evidence") or [])
        if filename and not job_id:
            opened = await _open_named(
                filename,
                question=question,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
                steps=steps,
                choose_file=False,
            )
            if opened.get("reply"):
                return _spoken(
                    messages,
                    str(opened["reply"]),
                    steps=list(opened.get("steps") or steps),
                    job_id=str(opened.get("job_id") or job_id),
                    book_name=str(opened.get("book_name") or book_name),
                    evidence=evidence,
                )
            job_id = str(opened["job_id"])
            book_name = str(opened["book_name"])
            steps = list(opened.get("steps") or steps)
        try:
            loaded = await parser.list_rows(job_id)
        except ParserError as exc:
            code = exc.code
            text = "Книга ещё собирается." if code == "report_not_ready" else "Книга не найдена."
            gaps = [code] if code in ("report_not_ready", "not_found") else []
            return _spoken(
                messages,
                text,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
                gaps=gaps,
            )
        catalog = (
            [row for row in loaded if isinstance(row, dict)] if isinstance(loaded, list) else []
        )
        matched = labels_named(question, catalog)
        if not matched:
            return None
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in matched:
            label = " ".join(str(row.get("label") or "").split())
            grouped.setdefault(label.casefold(), []).append(row)
        ambiguous = [
            str(group[0].get("label") or "")
            for group in grouped.values()
            if len({str(item.get("row_key") or "") for item in group}) > 1
        ]
        if ambiguous:
            return await _ask_row(
                ambiguous,
                messages,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                prior_user=prior_user,
                prior_answer=prior_answer,
                evidence=evidence,
            )
        chosen = [group[0] for group in grouped.values()]
        opened = _rows_under(chosen, catalog)
        if not opened:
            return _spoken(
                messages,
                "не нашёл",
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
            )
        if len({str(row.get("row_key") or "") for row in opened}) > 1:
            return _spoken(
                messages,
                which_row(_menu_labels(opened)),
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
            )
        return await _read_row(
            opened,
            messages,
            question=question,
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            evidence=evidence,
            catalog=catalog,
        )

    async def model_node(state: dict[str, Any]) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        question = str(state.get("question") or "")
        turn = list(state.get("turn_messages") or [])
        if not turn:
            last = messages[-1] if messages else {}
            if last.get("role") != "user" or last.get("content") != question:
                messages = [*messages, {"role": "user", "content": question}]
        prior_user, prior_answer = _previous_exchange(messages, question)
        book_name = str(state.get("book_name") or "")
        job_id = str(state.get("job_id") or "")
        if not turn and not state.get("nudged"):
            if await outside(ranker, question, book_name, prior_answer):
                messages = [*messages, {"role": "assistant", "content": SCOPE_REPLY}]
                return {
                    "messages": messages,
                    "turn_messages": [],
                    "pending_tools": [],
                    "draft": SCOPE_REPLY,
                    "nudge_now": False,
                    "outside": True,
                }
            summary = await _summary_turn(
                state,
                messages,
                question=question,
                job_id=job_id,
                book_name=book_name,
                prior_user=prior_user,
                prior_answer=prior_answer,
            )
            if summary is not None:
                return summary
            picked = await _row_turn(
                state,
                messages,
                question=question,
                job_id=job_id,
                book_name=book_name,
                prior_user=prior_user,
                prior_answer=prior_answer,
            )
            if picked is not None:
                return picked
        result = await model.complete(
            messages=[
                _system(book_name, job_id, prior_user, prior_answer),
                *messages,
                *turn,
            ],
            tools=tool_schemas(),
        )
        calls = list(result.get("tool_calls") or [])
        spoken = str(result.get("content") or "")
        if not calls:
            bare = _bare_tool(spoken, state.get("steps") or [])
            if bare == "":
                spoken = ""
            elif bare:
                calls = [
                    {
                        "id": "bare-0",
                        "name": bare,
                        "arguments": {},
                        "raw": "{}",
                    }
                ]
        if calls:
            turn.append(
                {
                    "role": "assistant",
                    "content": result.get("content") or "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": call.get("raw")
                                or json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for call in calls
                    ],
                }
            )
            return {
                "messages": messages,
                "turn_messages": turn,
                "pending_tools": calls,
                "nudge_now": False,
            }
        text = _drop_offer(spoken.strip())
        files = _listed_files(turn)
        listed = _listed_reply(text, files, state.get("steps") or [])
        if listed is not None:
            text = listed
        elif not text and files is not None:
            text = _file_line(files)
        elif not text and not turn and not state.get("nudged") and not state.get("steps"):
            return {
                "messages": messages,
                "turn_messages": [{"role": "user", "content": tool_reminder()}],
                "pending_tools": [],
                "nudged": True,
                "nudge_now": True,
            }
        elif not text:
            text = "Не удалось получить ответ."
        cell_tools = any(
            step.get("name") in _NUMBER_TOOLS for step in (state.get("steps") or [])
        )
        if (
            not turn
            and not state.get("nudged")
            and not state.get("steps")
            and (
                needs_tool_reminder(text, book_name=str(state.get("book_name") or ""))
                or (bool(NUMBER.findall(text)) and not cell_tools)
            )
        ):
            return {
                "messages": messages,
                "turn_messages": [{"role": "user", "content": tool_reminder()}],
                "pending_tools": [],
                "nudged": True,
                "nudge_now": True,
            }
        if _needs_summary(question, state):
            return {
                "messages": messages,
                "turn_messages": [*turn, {"role": "user", "content": summary_reminder()}],
                "pending_tools": [],
                "summary_nudged": True,
                "nudge_now": True,
            }
        messages = [*messages, {"role": "assistant", "content": text}]
        return {
            "messages": messages,
            "turn_messages": [],
            "pending_tools": [],
            "draft": text,
            "nudge_now": False,
        }

    async def tools_node(state: dict[str, Any]) -> dict[str, Any]:
        turn = list(state.get("turn_messages") or [])
        evidence = list(state.get("evidence") or [])
        calculations = list(state.get("calculations") or [])
        brief_values = list(state.get("brief_values") or [])
        steps = list(state.get("steps") or [])
        gaps = list(state.get("gaps") or [])
        job_id = str(state.get("job_id") or "")
        book_name = str(state.get("book_name") or "")
        for call in state.get("pending_tools") or []:
            name = str(call.get("name") or "")
            if call.get("error"):
                result: Any = {"error": call["error"]}
            else:
                outcome = await run_tool(
                    name,
                    call.get("arguments"),
                    parser=parser,
                    job_id=job_id,
                    evidence=evidence,
                    settings=settings,
                )
                result = outcome.get("result")
                if outcome.get("job_id"):
                    job_id = str(outcome["job_id"])
                if isinstance(result, dict) and outcome.get("job_id"):
                    filename = str(result.get("source_filename") or "")
                    if filename:
                        book_name = filename
                evidence.extend(outcome.get("observations") or [])
                if outcome.get("calculation"):
                    calculations.append(outcome["calculation"])
                brief_values.extend(outcome.get("brief_values") or [])
            steps.append({"kind": "tool", "name": name})
            if isinstance(result, dict) and result.get("error") in (
                "report_not_ready",
                "not_found",
            ):
                gaps.append(str(result["error"]))
            turn.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        return {
            "job_id": job_id,
            "book_name": book_name,
            "turn_messages": turn,
            "pending_tools": [],
            "evidence": evidence,
            "calculations": calculations,
            "brief_values": brief_values,
            "steps": steps,
            "gaps": gaps,
            "nudge_now": False,
        }

    async def check(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state.get("question") or "")
        raw = _drop_offer(str(state.get("draft") or "").strip()) or "Не удалось получить ответ."
        steps = list(state.get("steps") or [])
        saw_numbers = any(step.get("name") in _NUMBER_TOOLS for step in steps)
        rendered_brief = any(
            step.get("name") == "book_brief" and step.get("rendered") for step in steps
        )
        saw_cells = any(step.get("name") in {"read_cells", "calculate"} for step in steps)
        model_brief = (
            any(step.get("name") == "book_brief" for step in steps) and not rendered_brief
        )
        listed = any(step.get("name") == "list_books" for step in steps)
        bare_number = (
            bool(NUMBER.findall(raw))
            and not saw_cells
            and not model_brief
            and not rendered_brief
            and not listed
        )
        grounded = ground_reply(
            question=question,
            text=raw,
            observations=list(state.get("evidence") or []),
            calculations=list(state.get("calculations") or []),
            brief_values=list(state.get("brief_values") or []),
            enforce_numbers=saw_cells
            or model_brief
            or (bool(state.get("nudged")) and bare_number),
        )
        draft = str(grounded["draft"])
        citations = list(grounded["citations"])
        gaps = [*list(state.get("gaps") or []), *list(grounded["gaps"])]
        satisfactory = bool(grounded["satisfactory"]) and not state.get("gaps")
        if state.get("outside") and not saw_numbers and NUMBER.findall(draft):
            draft = SCOPE_REPLY
            citations = []
            gaps = [gap for gap in gaps if not str(gap).startswith("number:")]
            satisfactory = not state.get("gaps")
        steps.append({"kind": "verdict", "satisfactory": satisfactory, "gaps": gaps})
        messages = _publish(list(state.get("messages") or []), draft)
        return {
            "draft": draft,
            "citations": citations,
            "gaps": gaps,
            "satisfactory": satisfactory,
            "steps": steps,
            "messages": messages,
            "turn_messages": [],
            "pending_tools": [],
            "nudge_now": False,
        }

    def route_model(state: dict[str, Any]) -> str:
        if state.get("pending_tools"):
            return "tools"
        if state.get("nudge_now"):
            return "model"
        return "check"

    builder = StateGraph(AgentState)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("check", check)
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model",
        route_model,
        {"tools": "tools", "model": "model", "check": "check"},
    )
    builder.add_edge("tools", "model")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)


def _axis_ids(rows: list[dict[str, Any]], axes: list[dict[str, Any]]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for item in row.get("axis_ids") or []:
            name = str(item)
            if name and name not in seen:
                seen.add(name)
                found.append(name)
    if found:
        return found
    return [str(axis.get("id")) for axis in axes if axis.get("id")]


def _is_heading(row: dict[str, Any]) -> bool:
    return row.get("kind") == "abstract" or row.get("disposition") == "header"


def _rows_under(
    chosen: list[dict[str, Any]], catalog: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    opened: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in chosen:
        rows = children_of(str(row.get("label") or ""), catalog) if _is_heading(row) else [row]
        for item in rows:
            key = str(item.get("row_key") or "")
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            opened.append(item)
    return opened


def _menu_labels(rows: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        label = " ".join(str(row.get("label") or "").split())
        folded = label.casefold()
        if not label or folded in seen:
            continue
        seen.add(folded)
        names.append(label)
    return names


_BLANK_STATUS = frozenset({"not_applicable", "empty"})


def _observation_blank(item: dict[str, Any]) -> bool:
    if str(item.get("value_status") or "") in _BLANK_STATUS:
        return True
    value = item.get("value")
    return value is None or str(value).strip() == ""


def _series_blank(observations: list[dict[str, Any]]) -> bool:
    return all(_observation_blank(item) for item in observations)


def _series_text(observations: list[dict[str, Any]]) -> str:
    if len(observations) == 1:
        item = observations[0]
        value = "" if item.get("value") is None else str(item.get("value"))
        period = str(item.get("period_id") or "")
        return f"{value} {period}".strip()
    if len(observations) < 2:
        return "не нашёл"
    records = [_series_record(item) for item in observations]
    records = [record for record in records if record]
    return markdown_table(records) or "не нашёл"


def _series_record(item: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in ("period_id", "value", "normalized_value"):
        raw = item.get(key)
        if raw is None or str(raw).strip() == "":
            continue
        record[key] = raw
    for key in ("value_status", "label"):
        raw = item.get(key)
        if raw is None or str(raw).strip() == "" or NUMBER.findall(str(raw)):
            continue
        record[key] = raw
    return record


def _bare_tool(text: str, steps: list[dict[str, Any]]) -> str | None:
    """A registered name with empty braces, ``\"\"`` if that tool already ran, else None."""
    match = _BARE_CALL.fullmatch(text.strip())
    if not match:
        return None
    name = match.group("name")
    if name not in _TOOL_NAMES:
        return None
    if any(step.get("name") == name for step in steps):
        return ""
    return name


def _needs_summary(question: str, state: dict[str, Any]) -> bool:
    if state.get("summary_nudged"):
        return False
    if not is_summary(question):
        return False
    return not any(step.get("name") == "book_brief" for step in state.get("steps") or [])


def _drop_offer(text: str) -> str:
    return _OFFER.sub("", text).strip()


def _listed_files(turn: list[dict[str, Any]]) -> list[str] | None:
    found: list[str] | None = None
    for message in turn:
        if message.get("role") != "tool":
            continue
        raw = message.get("content")
        try:
            body = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            continue
        if not isinstance(body, dict) or "books" not in body:
            continue
        books = body.get("books")
        if not isinstance(books, list):
            continue
        found = []
        for item in books:
            if not isinstance(item, dict):
                continue
            name = str(item.get("source_filename") or "").strip()
            if name:
                found.append(name)
    return found


def _listed_reply(text: str, files: list[str] | None, steps: list[dict[str, Any]]) -> str | None:
    """A table when this turn only listed books and the names are tabular."""
    names = [step.get("name") for step in steps if step.get("kind") == "tool"]
    if files is None or not names or any(name != "list_books" for name in names):
        return None
    table = markdown_table([{"source_filename": name} for name in files])
    if table:
        return table
    if not files:
        return "Готовых книг нет."
    if not text:
        return files[0]
    return None


def _file_line(names: list[str]) -> str:
    if not names:
        return "Готовых книг нет."
    return ", ".join(names)


def _previous_exchange(messages: list[dict[str, Any]], question: str) -> tuple[str, str]:
    history = list(messages)
    if history and history[-1].get("role") == "user" and history[-1].get("content") == question:
        history = history[:-1]
    prior_user = ""
    prior_answer = ""
    for message in reversed(history):
        role = message.get("role")
        if role == "assistant" and not prior_answer:
            prior_answer = str(message.get("content") or "")
        elif role == "user" and prior_answer and not prior_user:
            prior_user = str(message.get("content") or "")
            break
    return prior_user, prior_answer


def _publish(messages: list[dict[str, Any]], draft: str) -> list[dict[str, Any]]:
    if messages and messages[-1].get("role") == "assistant":
        messages[-1] = {**messages[-1], "content": draft}
    return messages
