"""Запасная форма загрузки книги по ссылке с подписью.

Доступ даёт токен из ``upload_link``, ключ клиента не нужен. Без ``AGENT_PUBLIC_URL`` или
``UPLOAD_LINK_SECRET`` оба маршрута отвечают 404.
"""

from __future__ import annotations

import html
import logging
from typing import Annotated

import httpx
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from redis.exceptions import RedisError

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.upload_link import link_enabled, verify_token

router = APIRouter()
logger = logging.getLogger("finance_context_agent.api")

_PAGE = (
    '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
    "<title>Загрузка книги</title>"
    "<style>body{font-family:sans-serif;max-width:32rem;margin:3rem auto;padding:0 1rem}</style>"
    "</head><body>{body}</body></html>"
)


def _page(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(_PAGE.replace("{body}", body), status_code=status)


def _denied() -> HTMLResponse:
    return _page("<p>Ссылка недействительна или просрочена. Запросите новую в чате.</p>", 403)


def _not_found() -> JSONResponse:
    return JSONResponse({"error": "not_found"}, status_code=404)


@router.get("/upload", response_model=None)
async def upload_form(request: Request, token: str = "") -> Response:
    settings = request.app.state.settings
    if not link_enabled(settings):
        return _not_found()
    if verify_token(settings, token) is None:
        return _denied()
    return _page(
        "<h1>Загрузка книги</h1>"
        '<form method="post" action="/upload" enctype="multipart/form-data">'
        f'<input type="hidden" name="token" value="{html.escape(token, quote=True)}">'
        '<p><input type="file" name="file" accept=".xlsx,.xlsm,.xls" required></p>'
        '<p><button type="submit">Загрузить</button></p></form>'
    )


@router.post("/upload", response_model=None)
async def upload_book(
    request: Request,
    token: Annotated[str, Form()] = "",
    file: Annotated[UploadFile | None, File()] = None,
) -> Response:
    settings = request.app.state.settings
    if not link_enabled(settings):
        return _not_found()
    owner = verify_token(settings, token)
    if owner is None:
        return _denied()
    if file is None:
        return _page("<p>Выберите файл Excel.</p>", 400)
    name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1] or "upload.xlsx"
    data = await file.read()
    try:
        job = await request.app.state.parser.create_job(name, data)
        await request.app.state.registry.add(owner_key(owner.client, owner.user_id), job["job_id"])
    except ParserError as exc:
        if exc.status >= 500:
            logger.warning("upload failed", exc_info=exc)
            return _page("<p>Парсер сейчас недоступен. Попробуйте позже.</p>", 503)
        message = f"Парсер не принял файл {html.escape(name)}: {html.escape(exc.code)}."
        return _page(f"<p>{message}</p>", 400)
    except (httpx.HTTPError, RedisError) as exc:
        logger.warning("upload failed", exc_info=exc)
        return _page("<p>Сервис сейчас недоступен. Попробуйте позже.</p>", 503)
    return _page(
        f"<p>Книга {html.escape(name)} принята. Вернитесь в чат и спросите о ней.</p>"
    )
