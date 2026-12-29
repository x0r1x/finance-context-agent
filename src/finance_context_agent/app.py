"""ASGI app. The graph and the Redis connection live for the process."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as aioredis
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from finance_context_agent.agent.engine import build_graph as build_agent_graph
from finance_context_agent.analyst.loop import make_answer
from finance_context_agent.api import router
from finance_context_agent.api.auth import ApiError, api_error_handler
from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.gateway import model_tls_context
from finance_context_agent.clients.llm import OpenAIChat
from finance_context_agent.clients.lock import RedisThreadLock
from finance_context_agent.clients.openwebui import OpenWebUIClient
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.clients.ranker import Margins, RankerClient
from finance_context_agent.clients.registry import RedisBookRegistry
from finance_context_agent.graph import OLD_PATH_SECONDS, build_graph
from finance_context_agent.request_id import (
    HEADER as REQUEST_ID_HEADER,
)
from finance_context_agent.request_id import (
    RequestIdFilter,
    bind_request_id,
    clear_request_id,
)
from finance_context_agent.settings import Settings

logger = logging.getLogger(__name__)


def log_auth_mode(settings: Settings) -> None:
    """Один раз при старте: без проверки ключей любой запрос идёт как local/local."""
    if settings.auth_disabled:
        logger.warning("auth disabled: every request runs as client=local user=local")


def log_compare_limit(settings: Settings) -> None:
    """Один раз при старте: действующий лимит сравнения книг; урезанный — WARNING."""
    effective = settings.compare_books_limit()
    if effective < settings.compare_books_max:
        logger.warning(
            "compare books limit reduced configured=%d effective=%d worst=%g lock_ttl=%d",
            settings.compare_books_max,
            effective,
            settings.compare_books_worst(settings.compare_books_max),
            settings.lock_ttl_sec,
        )
    else:
        logger.info("compare books limit=%d", effective)


def log_ranker_margins(margins: Margins) -> None:
    """Один раз при старте: пороги, по которым агент принимает ответы CLM."""
    logger.info(
        "ranker margins pick=%g gap=%g menu_floor=%g menu_cap=%d",
        margins.pick_floor,
        margins.pick_gap,
        margins.menu_floor,
        margins.menu_cap,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    tls_context = model_tls_context(settings.tls_cert_path)
    log_auth_mode(settings)
    log_compare_limit(settings)
    margins = Margins.from_settings(settings)
    log_ranker_margins(margins)
    parser = ParserClient(
        settings.resolved_parser_base_url(),
        api_key=settings.parser_api_key,
        timeout=settings.parser_timeout_sec,
    )
    openwebui = OpenWebUIClient(
        settings.resolved_openwebui_base_url(),
        settings.openwebui_api_key,
        timeout=settings.parser_timeout_sec,
    )
    model = OpenAIChat(
        settings.resolved_llm_base_url(),
        settings.llm_api_key,
        settings.llm_model,
        timeout=settings.llm_timeout_sec,
        temperature=settings.llm_temperature,
        quick_thinking=settings.llm_quick_thinking,
        tls_context=tls_context,
    )
    ranker = RankerClient(
        settings.resolved_ranker_base_url(),
        settings.ranker_api_key,
        settings.ranker_model,
        margins=margins,
        timeout=settings.ranker_timeout_sec,
        tls_context=tls_context,
    )
    fas = (
        FasClient(
            settings.resolved_fas_base_url(),
            api_key=settings.fas_api_key,
            timeout=settings.fas_timeout_sec,
            wait=settings.fas_wait_sec,
            # Старый путь живёт ``OLD_PATH_SECONDS``: операцию сервиса анализа клиент отпускает
            # раньше, иначе отмена потеряет её id.
            op_wait=min(settings.op_wait_sec, OLD_PATH_SECONDS - 10),
        )
        if settings.fas_base_url
        else None
    )
    redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    async with AsyncRedisSaver.from_conn_string(
        settings.redis_url, ttl=settings.saver_ttl()
    ) as checkpointer:
        await checkpointer.asetup()
        registry = RedisBookRegistry(redis)
        app.state.v2_graph = build_agent_graph(checkpointer)
        app.state.graph = build_graph(
            parser,
            model,
            checkpointer,
            settings,
            registry=registry,
            ranker=ranker,
            fas=fas,
            analyst=make_answer(model, parser),
        )
        app.state.registry = registry
        app.state.ranker = ranker
        app.state.fas = fas
        app.state.redis = redis
        app.state.lock = RedisThreadLock(redis, ttl_seconds=settings.lock_ttl_sec)
        app.state.parser = parser
        app.state.openwebui = openwebui
        app.state.model = model
        try:
            yield
        finally:
            await parser.aclose()
            await openwebui.aclose()
            await model.aclose()
            await ranker.aclose()
            if fas is not None:
                await fas.aclose()
            await redis.aclose()


def create_app(
    settings: Settings | None = None,
    *,
    graph: Any = None,
    lock: Any = None,
    registry: Any = None,
    parser: Any = None,
    redis: Any = None,
    openwebui: Any = None,
) -> FastAPI:
    app = FastAPI(lifespan=lifespan if graph is None else None)
    app.state.settings = settings or Settings()
    if graph is not None:
        app.state.graph = graph
        app.state.v2_graph = build_agent_graph(graph.checkpointer)
        app.state.lock = lock
        app.state.registry = registry
        app.state.parser = parser
        app.state.redis = redis
        app.state.openwebui = openwebui
    app.add_exception_handler(ApiError, api_error_handler)  # type: ignore[arg-type]
    app.include_router(router)
    app.middleware("http")(request_id_middleware)
    return app


async def request_id_middleware(request: Request, call_next: Any) -> Response:
    """Id запроса до любых зависимостей и заголовок ``X-Request-Id`` на каждом ответе.

    Непойманное исключение: ERROR с id и типом (текст исключения может нести тело ответа
    соседа) и ответ 500 ``internal``.
    """
    rid = bind_request_id(request.headers.get(REQUEST_ID_HEADER))
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("request failed rid=%s error=%s", rid, type(exc).__name__)
            response = JSONResponse({"error": "internal"}, status_code=500)
        response.headers[REQUEST_ID_HEADER] = rid
        return response
    finally:
        clear_request_id()


app = create_app()


# Корень пакета: main() выводит в консоль на уровне INFO его и все логгеры модулей
# (``getLogger(__name__)`` передаёт записи родителю). Список модулей не ведём: новый модуль
# раньше молчал, пока его не вписали сюда.
_LOGGER_NAMES = ("finance_context_agent",)


def configure_logging() -> None:
    for name in _LOGGER_NAMES:
        item = logging.getLogger(name)
        item.setLevel(logging.INFO)
        if not item.handlers:
            handler = logging.StreamHandler()
            # Фильтр на обработчике, а не на логгере: он видит и записи дочерних логгеров.
            handler.addFilter(RequestIdFilter())
            handler.setFormatter(logging.Formatter("%(levelname)s rid=%(rid)s %(message)s"))
            item.addHandler(handler)
        item.propagate = False


def main() -> None:
    settings = Settings()
    configure_logging()
    uvicorn.run(
        "finance_context_agent.app:app",
        host=settings.host,
        port=settings.port,
    )
