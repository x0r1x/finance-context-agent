"""Проверка публичного ответа с локальными клиентами парсера и сервиса анализа."""

from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from tests.fakes import ScriptedModel
from tests.test_api import JOB, _payload


async def completion(parser, ranker, router, question, fas=None):
    settings = Settings(_env_file=None, auth_disabled=True, router_enabled=router)
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        parser, ScriptedModel(), InMemorySaver(), settings,
        registry=registry, ranker=ranker, fas=fas,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry,
        parser=parser, redis=None,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post("/v1/chat/completions", json=_payload(question))
    assert response.status_code == 200
    reply = response.json()
    return reply, reply["choices"][0]["message"]["content"]
