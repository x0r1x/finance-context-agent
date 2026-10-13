"""One turn: the model talks and calls tools. Numbers are checked after."""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance_context_agent.citations import direct_precedents, ground_reply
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
    ambiguous_phrases,
    first_xlsx,
    heading_named,
    is_book_list,
    is_greeting,
    is_summary,
    labels_named,
    markdown_table,
    summary_text,
)
from finance_context_agent.settings import Settings
from finance_context_agent.text_numbers import NUMBER, fold_decimal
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

    async def _asks_period(question: str, job_id: str) -> bool:
        catalog, _etag = await parser.get_axes(job_id)
        axes = [axis for axis in (catalog.get("axes") or []) if isinstance(axis, dict)]
        named = periods_named_in_question(question, axes)
        return bool(named or calendar_years_in_question(question))

    async def _stored_periods(
        job_id: str, row_key: str
    ) -> tuple[list[dict[str, Any]], bool]:
        document = await parser.get_observations(
            job_id,
            row_key=row_key,
            period_ids=None,
            precedent_depth=1,
            limit=_OBSERVATION_PAGE,
        )
        return _kept_observations(document, _OBSERVATION_PAGE)

    async def _axis_periods(
        job_id: str, row_key: str, keys: list[str]
    ) -> tuple[list[dict[str, Any]], bool]:
        found: list[dict[str, Any]] = []
        cut = False
        for start in range(0, len(keys), _OBSERVATION_PAGE):
            chunk = keys[start : start + _OBSERVATION_PAGE]
            document = await parser.get_observations(
                job_id,
                row_key=row_key,
                period_ids=chunk,
                precedent_depth=1,
                limit=len(chunk),
            )
            kept, piece_cut = _kept_observations(document, len(chunk))
            found.extend(_in_period_order(kept, chunk))
            cut = cut or piece_cut
        return found, cut

    async def _reading_note(messages: list[dict[str, Any]], text: str) -> str:
        result = await model.complete(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Заключение по-русски по суммам из сообщения ниже. "
                        "Не здоровайся и не пиши, что работаешь с книгами. "
                        "Косая черта между секцией и подписью — заголовок блока, "
                        "не деление и не другая операция. "
                        "Не переписывай строки таблицы. "
                        "Не добавляй число, которого нет в таблице."
                    ),
                },
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Заключение по суммам таблицы ниже. Не переписывай строки таблицы заново. "
                        "Не считай новый показатель и не добавляй число, которого нет в таблице.\n"
                        + text
                    ),
                },
            ],
            tools=[],
        )
        note = str(result.get("content") or "").strip()
        if not note:
            return text
        return f"{text}\n\n{note}"

    async def _read_row(
        rows: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        *,
        question: str,
        steps: list[dict[str, Any]],
        job_id: str,
        book_name: str,
        evidence: list[dict[str, Any]],
        aspect: str,
    ) -> dict[str, Any]:
        asks_period = await _asks_period(question, job_id)
        found: list[dict[str, Any]] = []
        partial = False
        for row in rows:
            row_key = str(row.get("row_key") or "")
            if not row_key:
                continue
            if _own_axis(row):
                keys, missed = await _period_keys(question, [row], job_id)
                if missed or not keys:
                    continue
                items, cut = await _axis_periods(job_id, row_key, keys)
                partial = partial or cut
            else:
                if asks_period:
                    continue
                items, cut = await _stored_periods(job_id, row_key)
                partial = partial or cut
            steps = [*steps, {"kind": "tool", "name": "read_cells"}]
            found.extend(_stamp(item, row) for item in items)
        kept = [item for item in found if not _observation_blank(item)]
        if aspect == "formula":
            text = _formula_table(found)
        elif aspect == "inputs":
            text = _inputs_table(found)
        elif aspect == "adjustments":
            text = _adjustments_table(found)
        else:
            if not kept:
                return _spoken(
                    messages,
                    "не нашёл",
                    steps=steps,
                    job_id=job_id,
                    book_name=book_name,
                    evidence=evidence,
                )
            text = _values_table(kept)
            if partial:
                text = f"{text}\n\nПоказана только часть интервала."
            if aspect == "reading":
                text = await _reading_note(messages, text)
            return _spoken(
                messages,
                text,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=[*evidence, *kept],
            )
        if text == "не нашёл":
            return _spoken(
                messages,
                text,
                steps=steps,
                job_id=job_id,
                book_name=book_name,
                evidence=evidence,
            )
        return _spoken(
            messages,
            text,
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
        if not axis_ids:
            return [], True
        allowed = set(axis_ids)
        pool = [axis for axis in axes if str(axis.get("id") or "") in allowed]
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
        return keys, False

    async def _row_turn(
        state: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        question: str,
        job_id: str,
        book_name: str,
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
        roles = await _phrase_choices(question, catalog)
        matched = labels_named(question, catalog, roles)
        if not matched:
            _prior_user, prior_answer = _previous_exchange(messages, question)
            if prior_answer:
                roles = await _phrase_choices(prior_answer, catalog)
                matched = labels_named(prior_answer, catalog, roles)
        if not matched:
            if heading_named(question, catalog):
                return _spoken(
                    messages,
                    "не нашёл",
                    steps=steps,
                    job_id=job_id,
                    book_name=book_name,
                    evidence=evidence,
                )
            return None
        aspect = await _aspect(question)
        return await _read_row(
            matched,
            messages,
            question=question,
            steps=steps,
            job_id=job_id,
            book_name=book_name,
            evidence=evidence,
            aspect=aspect,
        )

    async def _phrase_choices(
        text: str, catalog: list[dict[str, Any]]
    ) -> dict[str, str]:
        if ranker is None:
            return {}
        decided: dict[str, str] = {}
        for phrase, options in ambiguous_phrases(text, catalog).items():
            if options <= {"header", "label"}:
                continue
            criteria = {role: _ROLE_TEXT[role] for role in sorted(options) if role in _ROLE_TEXT}
            if len(criteria) < 2:
                continue
            try:
                choice = await ranker.choose(f"{text}\nФраза: {phrase}", criteria)
            except ModelError:
                continue
            decision = decide_margin(choice.probabilities, set(criteria), menu_open=False)
            taken = str(decision.get("key") or "")
            if decision.get("act") == "take" and taken in criteria:
                decided[phrase] = taken
        return decided

    async def _aspect(question: str) -> str:
        if ranker is None:
            return "values"
        coarse = await _narrow(
            question,
            {
                "values": "Лицевые значения строки по её периодам.",
                "structure": (
                    "Как строка устроена: формула, входы или место, где формула обрывается."
                ),
                "reading": "Письменное заключение по названным строкам.",
            },
        )
        if coarse != "structure":
            return coarse if coarse in {"values", "reading"} else "values"
        fine = await _narrow(
            question,
            {
                "formula": "Текст формулы этой строки.",
                "inputs": "Подписи строк, из которых формула берёт вход, не их значения.",
                "adjustments": (
                    "Периоды, где формулы нет, она другая, чем у остального ряда, "
                    "или внутри неё записано число."
                ),
            },
        )
        if fine in {"formula", "inputs", "adjustments"}:
            return fine
        return "values"

    async def _narrow(question: str, criteria: dict[str, str]) -> str:
        menu = dict(criteria)
        shrunk = False
        while True:
            if len(menu) < 2 or ranker is None:
                return "values"
            try:
                choice = await ranker.choose(question, menu)
            except ModelError:
                return "values"
            decision = decide_margin(choice.probabilities, set(menu), menu_open=False)
            taken = str(decision.get("key") or "")
            if decision.get("act") == "take" and taken in menu:
                return taken
            if shrunk:
                return "values"
            weakest = min(menu, key=lambda name: float(choice.probabilities.get(name, 0.0)))
            smaller = {key: text for key, text in menu.items() if key != weakest}
            if len(smaller) < 2:
                return "values"
            menu = smaller
            shrunk = True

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


_OBSERVATION_PAGE = 48


_ROLE_TEXT = {
    "header": "Это заголовок секции. Спуститься к строкам под ним.",
    "sheet": "Это имя листа. Оставить строки только на этом листе.",
    "label": "Это подпись строки. Секцию под ней не открывать.",
}


def _own_axis(row: dict[str, Any]) -> bool:
    return any(str(item) for item in (row.get("axis_ids") or []))


def _axis_ids(rows: list[dict[str, Any]], _axes: list[dict[str, Any]]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for item in row.get("axis_ids") or []:
            name = str(item)
            if name and name not in seen:
                seen.add(name)
                found.append(name)
    return found


def _kept_observations(
    document: dict[str, Any], limit: int
) -> tuple[list[dict[str, Any]], bool]:
    raw = [item for item in (document.get("observations") or []) if isinstance(item, dict)]
    cut = bool(document.get("truncated")) or len(raw) > limit
    kept = [
        {key: value for key, value in item.items() if key != "concept_id"}
        for item in raw[:limit]
    ]
    return kept, cut


def _in_period_order(items: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        buckets.setdefault(str(item.get("period_id") or ""), []).append(item)
    ordered: list[dict[str, Any]] = []
    for key in keys:
        ordered.extend(buckets.get(key, []))
    return ordered


def _stamp(item: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    stamped = dict(item)
    stamped["sheet"] = str(row.get("sheet") or "")
    stamped["section"] = _section_name(row)
    label = " ".join(str(row.get("label") or "").split())
    if label:
        stamped["label"] = label
    if str(stamped.get("value_status") or "") == "zero_explicit":
        raw = stamped.get("value")
        if raw is None or str(raw).strip() == "":
            stamped["value"] = "0"
    return stamped


def _section_name(row: dict[str, Any]) -> str:
    path = row.get("label_path") or []
    if not isinstance(path, list):
        return ""
    label = " ".join(str(row.get("label") or "").split()).casefold()
    parts = [" ".join(str(item or "").split()) for item in path]
    parts = [part for part in parts if part]
    if not parts:
        return ""
    if parts[-1].casefold() == label:
        return parts[-2] if len(parts) > 1 else ""
    return parts[-1]


def _values_table(observations: list[dict[str, Any]]) -> str:
    grouped: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    sheet_order: list[str] = []
    label_order: dict[str, list[tuple[str, str]]] = {}
    for item in observations:
        sheet = str(item.get("sheet") or "")
        section = str(item.get("section") or "")
        label = str(item.get("label") or "")
        if sheet not in grouped:
            grouped[sheet] = {}
            sheet_order.append(sheet)
            label_order[sheet] = []
        identity = (section, label)
        if identity not in grouped[sheet]:
            grouped[sheet][identity] = []
            label_order[sheet].append(identity)
        grouped[sheet][identity].append(item)
    blocks = [_sheet_block(sheet, label_order[sheet], grouped[sheet]) for sheet in sheet_order]
    blocks = [block for block in blocks if block]
    return "\n\n".join(blocks) or "не нашёл"


def _sheet_block(
    sheet: str,
    order: list[tuple[str, str]],
    groups: dict[tuple[str, str], list[dict[str, Any]]],
) -> str:
    parts = [sheet] if sheet else []
    for section, label in order:
        title = " / ".join(part for part in (section, label) if part)
        table = markdown_table(
            _value_records(groups[(section, label)]),
            order=["sheet", "section", "label", "period_id", "value", "formula", "sources"],
        )
        if title:
            parts.append(title)
        if table:
            parts.append(table)
    return "\n\n".join(parts)


def _value_records(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "sheet": item.get("sheet") or "",
            "section": item.get("section") or "",
            "label": item.get("label") or "",
            "period_id": item.get("period_id") or "",
            "value": _shown_value(item),
            "formula": _linked_formula(item),
            "sources": _sources(item),
        }
        for item in observations
    ]


def _sources(item: dict[str, Any]) -> str:
    face = _shown_value(item)
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for precedent in _directs(item):
        label = str(precedent.get("label") or "").strip()
        if not label:
            continue
        if label not in grouped:
            grouped[label] = []
            order.append(label)
        grouped[label].append(precedent)
    return ", ".join(
        piece for label in order if (piece := _source_piece(label, grouped[label], face))
    )


def _source_piece(label: str, precedents: list[dict[str, Any]], face: Any) -> str:
    if len(precedents) >= 3:
        matched = [
            precedent
            for precedent in precedents
            if _same_amount(_shown_value(precedent), face)
        ]
        if len(matched) == 1:
            return _one_source(label, matched[0])
        cells = sorted(
            {_cell_body(precedent) for precedent in precedents if _cell_body(precedent)},
            key=_cell_sort,
        )
        if len(cells) >= 3:
            return f"{label} {cells[0]}:{cells[-1]}"
    return ", ".join(_one_source(label, precedent) for precedent in precedents)


def _one_source(label: str, precedent: dict[str, Any]) -> str:
    cell = _cell_body(precedent)
    shown = str(_shown_value(precedent)).strip()
    if cell and shown:
        return f"{label} {cell} = {shown}"
    if cell:
        return f"{label} {cell}"
    if shown:
        return f"{label} = {shown}"
    return label


def _cell_body(precedent: dict[str, Any]) -> str:
    text = str(precedent.get("cell") or "").strip()
    if "!" in text:
        text = text.rsplit("!", 1)[-1]
    return text.replace("$", "")


def _cell_sort(cell: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", cell)
    if not match:
        return (10**9, 10**9, cell)
    column = 0
    for char in match.group(1).upper():
        column = column * 26 + (ord(char) - 64)
    return (int(match.group(2)), column, cell)


def _same_amount(left: Any, right: Any) -> bool:
    first = "" if left is None else str(left).strip()
    second = "" if right is None else str(right).strip()
    if not first or not second:
        return False
    if first == second:
        return True
    folded_first = fold_decimal(first)
    folded_second = fold_decimal(second)
    return folded_first is not None and folded_first == folded_second


def _formula_table(observations: list[dict[str, Any]]) -> str:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    varied: set[tuple[str, str, str]] = set()
    grouped: dict[tuple[str, str, str], set[str]] = {}
    for item in observations:
        text = _linked_formula(item)
        if not text:
            continue
        identity = (_place(item, "sheet"), _place(item, "section"), _place(item, "label"))
        grouped.setdefault(identity, set()).add(text)
    for identity, texts in grouped.items():
        if len(texts) > 1:
            varied.add(identity)
    for item in observations:
        text = _linked_formula(item)
        if not text:
            continue
        identity = (_place(item, "sheet"), _place(item, "section"), _place(item, "label"))
        period = str(item.get("period_id") or "") if identity in varied else ""
        key = (*identity, text if not period else f"{text}|{period}")
        if key in seen:
            continue
        seen.add(key)
        record = {
            "sheet": identity[0],
            "section": identity[1],
            "label": identity[2],
            "formula": text,
        }
        if identity in varied:
            record["period_id"] = period
        records.append(record)
    if not records:
        return "не нашёл"
    order = ["sheet", "section", "label", "formula"]
    if any("period_id" in record for record in records):
        order = ["sheet", "section", "label", "period_id", "formula"]
    return markdown_table(records, order=order) or "не нашёл"


def _inputs_table(observations: list[dict[str, Any]]) -> str:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for item in observations:
        for precedent in _directs(item):
            label = str(precedent.get("label") or "").strip()
            cell = str(precedent.get("cell") or "").strip()
            if not label and not cell:
                continue
            key = (
                _place(item, "sheet"),
                _place(item, "section"),
                _place(item, "label"),
                label,
                cell,
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "sheet": key[0],
                    "section": key[1],
                    "label": key[2],
                    "input": label,
                    "cell": cell,
                }
            )
    if not records:
        return "не нашёл"
    return (
        markdown_table(records, order=["sheet", "section", "label", "input", "cell"])
        or "не нашёл"
    )


def _adjustments_table(observations: list[dict[str, Any]]) -> str:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in observations:
        if _observation_blank(item):
            continue
        identity = (_place(item, "sheet"), _place(item, "section"), _place(item, "label"))
        grouped.setdefault(identity, []).append(item)
    records: list[dict[str, Any]] = []
    for identity, items in grouped.items():
        texts = [_formula_of(item) for item in items]
        if not any(texts):
            records.append(
                {"sheet": identity[0], "section": identity[1], "label": identity[2], "formula": ""}
            )
            continue
        modal = _modal_formula(texts)
        for item, text in zip(items, texts, strict=True):
            if not _is_adjustment(text, modal):
                continue
            records.append(
                {
                    "sheet": identity[0],
                    "section": identity[1],
                    "label": identity[2],
                    "period_id": item.get("period_id") or "",
                    "formula": text,
                }
            )
    if not records:
        return "не нашёл"
    order = ["sheet", "section", "label", "period_id", "formula"]
    if all(not record.get("period_id") for record in records):
        order = ["sheet", "section", "label", "formula"]
    return markdown_table(records, order=order) or "не нашёл"


def _is_adjustment(text: str, modal: str) -> bool:
    if not text:
        return True
    if text != modal:
        return True
    return _literal_in_formula(text)


def _modal_formula(texts: list[str]) -> str:
    counts: dict[str, int] = {}
    for text in texts:
        if text:
            counts[text] = counts.get(text, 0) + 1
    if not counts:
        return ""
    return max(counts, key=lambda text: counts[text])


_CELL_REF = re.compile(
    r"(?:'[^']+'!|[A-Za-z_][\w.]*!)?"
    r"\$?[A-Za-z]{1,3}\$?\d+"
    r"(?::\$?[A-Za-z]{1,3}\$?\d+)?"
)


def _literal_in_formula(text: str) -> bool:
    return bool(NUMBER.findall(_CELL_REF.sub(" ", text)))


def _directs(item: dict[str, Any]) -> list[dict[str, Any]]:
    formula = item.get("formula") if isinstance(item.get("formula"), dict) else {}
    return direct_precedents(list(formula.get("precedents") or []))


def _formula_of(item: dict[str, Any]) -> str:
    formula = item.get("formula") if isinstance(item.get("formula"), dict) else {}
    return str(formula.get("text") or "").strip()


def _linked_formula(item: dict[str, Any]) -> str:
    """Formula of this cell. A blank class with no inputs is the row fingerprint."""
    formula = item.get("formula") if isinstance(item.get("formula"), dict) else {}
    text = str(formula.get("text") or "").strip()
    if not text:
        return ""
    if "class" in formula and not formula.get("class") and not _directs(item):
        return ""
    return text


def _place(item: dict[str, Any], key: str) -> str:
    return str(item.get(key) or "")


_BLANK_STATUS = frozenset({"not_applicable", "empty"})


def _observation_blank(item: dict[str, Any]) -> bool:
    status = str(item.get("value_status") or "")
    if status in _BLANK_STATUS:
        return True
    if status == "zero_explicit":
        return False
    value = item.get("value")
    return value is None or str(value).strip() == ""


def _shown_value(item: dict[str, Any]) -> Any:
    status = str(item.get("value_status") or "")
    raw = item.get("value")
    if status == "zero_explicit" and (raw is None or str(raw).strip() == ""):
        return "0"
    return "" if raw is None else raw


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
