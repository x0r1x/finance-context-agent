"""Ход работы в стриме: отдельное поле, а не текст ответа."""

from __future__ import annotations

import json
from typing import Any

from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import TURN_DEADLINE, run_config
from tests.fakes import ScriptedModel
from tests.test_analyst_graph import JOB, LLM, parser_with_books, reply

THREAD = "chat-1"


async def test_progress_is_apart_from_the_answer_and_the_history() -> None:
    seen: dict[str, Any] = {}

    async def analyst(**kwargs: Any) -> Any:
        seen["deadline"] = kwargs["deadline"]
        seen["var"] = TURN_DEADLINE.get()
        for line in ("Ищу строки", "Ищу строки", "Читаю DSCR", "Ищу строки", "Пишу вывод"):
            kwargs["progress"](line)
        return reply()

    parser = parser_with_books("model.xlsx")
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    settings = Settings(_env_file=None, auth_disabled=True)
    graph = build_graph(
        parser, ScriptedModel().push_text("Черновик.").push_text("Черновик."), InMemorySaver(),
        settings, registry=registry, analyst=analyst,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry, parser=parser,
        redis=None, openwebui=None,
    )
    body = {
        "messages": [{"role": "user", "content": LLM}], "thread_id": THREAD, "job_id": JOB,
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        streamed = await client.post("/v1/chat/completions", json={**body, "stream": True})
        plain = await client.post("/v1/chat/completions", json=body)

    deltas = [
        json.loads(line.removeprefix("data: "))["choices"][0]["delta"]
        for line in streamed.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert "".join(d.get("content", "") for d in deltas) == "Вывод аналитика."
    assert "".join(d.get("reasoning_content", "") for d in deltas) == (
        "Ищу строки\nЧитаю DSCR\nПишу вывод\n"
    )
    assert plain.json()["choices"][0]["message"] == {
        "role": "assistant", "content": "Вывод аналитика.",
    }
    # Срок считает чат от начала запроса и короче блокировки с запасом 30 с.
    assert seen["var"] is not None and seen["deadline"] == seen["var"]
    values = (await graph.aget_state(run_config(THREAD))).values
    assert all("Ищу строки" not in str(m.get("content")) for m in values.get("messages") or [])
