"""Сквозной id запроса: один на ход чата, виден в каждой строке лога и у сервиса анализа.

Id приходит в заголовке ``X-Request-Id`` или создаётся на входе чата. Он лежит в
``ContextVar``: граф и клиенты работают в той же задаче и читают его без передачи по цепочке.
"""

from __future__ import annotations

import logging
import re
import uuid
from contextvars import ContextVar

logger = logging.getLogger(__name__)

HEADER = "X-Request-Id"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_current: ContextVar[str | None] = ContextVar("request_id", default=None)


def current_request_id() -> str | None:
    """Id запроса, внутри которого идёт вызов; вне запроса — ``None``."""
    return _current.get()


def bind_request_id(incoming: str | None = None) -> str:
    """Привязывает id к текущему запросу: входной, если он допустим, иначе новый.

    Недопустимый входной id в лог не пишем (его присылает клиент): только длину.
    """
    if incoming is not None and _REQUEST_ID.fullmatch(incoming) is not None:
        rid = incoming
    else:
        if incoming is not None:
            logger.warning("request id rejected len=%d", len(incoming))
        rid = uuid.uuid4().hex
    _current.set(rid)
    return rid


def clear_request_id() -> None:
    """Запрос кончился: следующие строки лога в этой задаче идут без id."""
    _current.set(None)


class RequestIdFilter(logging.Filter):
    """Кладёт в запись лога поле ``rid``: id запроса или ``-`` вне запроса."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.rid = current_request_id() or "-"
        return True
