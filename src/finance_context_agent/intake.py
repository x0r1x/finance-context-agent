"""Вложения в последнем сообщении пользователя. Разбор без сети.

Два клиента присылают файл по-разному:

- LibreChat кладёт в сообщение часть ``{"type": "file", "file": {"filename", "file_data"}}``,
  где ``file_data`` — ``data:...;base64,...`` с самим файлом;
- Open WebUI оставляет в тексте тег ``<attached_files><file id=".." name=".."/></attached_files>``
  со ссылкой на файл (в 0.9.5 вместо ``id`` атрибут ``url`` с голым id файла).
  Байты забирает отдельный запрос к Open WebUI (``clients/openwebui.py``).

Здесь только разбор и очистка текста. Решает, чьи вложения брать, ``api/routes/chat.py``.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Расширения те же, что принимает парсер (finance_context/api/http.py).
EXCEL_EXTENSIONS = (".xlsx", ".xlsm", ".xls")

_TAG_BLOCK = re.compile(r"<attached_files>.*?</attached_files>", re.DOTALL)
_FILE_TAG = re.compile(r"<file\b([^>]*?)/?>", re.DOTALL)
_ATTRIBUTE = re.compile(r'([A-Za-z_][\w-]*)="([^"]*)"')
_FILE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


@dataclass(frozen=True)
class Attachment:
    """Один Excel-файл из сообщения.

    ``data`` заполнен, когда байты пришли в сообщении (LibreChat). ``file_id`` заполнен, когда
    пришла только ссылка (Open WebUI). ``problem`` — текст для пользователя, если вложение
    не удалось прочитать.
    """

    filename: str
    data: bytes | None = None
    file_id: str | None = None
    problem: str | None = None


def text_of(content: Any) -> str:
    """Текстовые части содержимого сообщения, склеенные как есть (с тегами вложений)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
        return "".join(parts)
    return ""


def strip_attached_files(text: str) -> str:
    """Текст без тегов ``<attached_files>…</attached_files>``."""
    return _TAG_BLOCK.sub("", text)


def attachments_from(content: Any) -> list[Attachment]:
    """Excel-вложения содержимого сообщения: сначала теги в тексте, затем файловые части.

    Файлы с другим расширением (pdf, картинки) пропускаются без сообщения.
    """
    found: list[Attachment] = []
    for block in _TAG_BLOCK.findall(text_of(content)):
        for tag in _FILE_TAG.findall(block):
            attrs = dict(_ATTRIBUTE.findall(tag))
            name = (attrs.get("name") or "").strip()
            # Open WebUI 0.9.5 пишет id файла в атрибут ``url``; в более новых версиях есть ``id``.
            file_id = (attrs.get("id") or attrs.get("url") or "").strip()
            if not _is_excel(name):
                logger.info("intake tag skipped reason=not_excel name=%r", name)
            elif not _FILE_ID.fullmatch(file_id):
                logger.warning("intake tag skipped reason=bad_file_id name=%r", name)
            else:
                found.append(Attachment(filename=name, file_id=file_id))
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "file":
                inline = _inline(part.get("file"))
                if inline is not None:
                    found.append(inline)
    return found


def _is_excel(filename: str) -> bool:
    return filename.lower().endswith(EXCEL_EXTENSIONS)


def _inline(file: Any) -> Attachment | None:
    if not isinstance(file, dict):
        return None
    name = str(file.get("filename") or "").strip()
    if not _is_excel(name):
        logger.info("intake inline file skipped reason=not_excel name=%r", name)
        return None
    raw = file.get("file_data")
    header, comma, payload = raw.partition(",") if isinstance(raw, str) else ("", "", "")
    if not comma or not header.startswith("data:") or not header.endswith(";base64"):
        logger.warning("intake inline file unreadable reason=not_data_url name=%r", name)
        return Attachment(name, problem=f"Не удалось прочитать файл {name}: нет данных base64.")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        logger.warning("intake inline file unreadable reason=bad_base64 name=%r", name)
        return Attachment(name, problem=f"Не удалось прочитать файл {name}: неверный base64.")
    return Attachment(name, data=data)
