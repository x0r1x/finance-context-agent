"""Разбор вложений из сообщения: без сети и без приложения."""

from __future__ import annotations

import base64

from finance_context_agent.api.schemas import (
    ChatMessage,
    first_user_text,
    last_user_text,
    prior_dialogue,
)
from finance_context_agent.intake import Attachment, attachments_from, strip_attached_files

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
BOOK = b"PK\x03\x04 workbook bytes"


def _inline(name: str, data: bytes = BOOK) -> dict:
    encoded = base64.b64encode(data).decode()
    return {
        "type": "file",
        "file": {"filename": name, "file_data": f"data:{XLSX_MIME};base64,{encoded}"},
    }


def _tag(file_id: str, name: str, content_type: str = XLSX_MIME) -> str:
    return (
        f'<file type="file" id="{file_id}" content_type="{content_type}" name="{name}"/>'
    )


def _wrapped(*tags: str) -> str:
    return "<attached_files>\n" + "\n".join(tags) + "\n</attached_files>\n\n"


def test_librechat_part_gives_the_name_and_the_bytes() -> None:
    content = [{"type": "text", "text": "Какой DSCR?"}, _inline("book.xlsx")]
    assert attachments_from(content) == [Attachment("book.xlsx", data=BOOK)]


def test_open_webui_tag_gives_the_id_and_the_name() -> None:
    text = _wrapped(_tag("f-1", "book.xlsx"), _tag("f-2", "other.xlsm")) + "Какой DSCR?"
    assert attachments_from(text) == [
        Attachment("book.xlsx", file_id="f-1"),
        Attachment("other.xlsm", file_id="f-2"),
    ]
    # Тег внутри текстовой части списка разбирается так же.
    assert attachments_from([{"type": "text", "text": text}]) == attachments_from(text)


def test_only_excel_attachments_are_taken() -> None:
    content = [
        {"type": "text", "text": _wrapped(_tag("f-1", "scan.pdf"), _tag("f-2", "pic.png"))},
        _inline("report.pdf"),
        _inline("BOOK.XLS"),
    ]
    assert attachments_from(content) == [Attachment("BOOK.XLS", data=BOOK)]


def test_a_tag_with_an_unsafe_id_is_skipped() -> None:
    text = _wrapped(_tag("../users", "book.xlsx"), _tag("", "book.xlsx"))
    assert attachments_from(text) == []


def test_broken_inline_data_becomes_a_message_for_the_user() -> None:
    broken = {"type": "file", "file": {"filename": "a.xlsx", "file_data": "data:x;base64,!!!"}}
    plain = {"type": "file", "file": {"filename": "b.xlsx", "file_data": "UEsDBA=="}}
    missing = {"type": "file", "file": {"filename": "c.xlsx"}}
    found = attachments_from([broken, plain, missing])
    assert [item.filename for item in found] == ["a.xlsx", "b.xlsx", "c.xlsx"]
    for item in found:
        assert item.data is None
        prefix = f"Не удалось прочитать файл {item.filename}"
        assert item.problem and item.problem.startswith(prefix)


def test_the_tag_is_cut_from_the_last_message_and_from_the_history() -> None:
    older = _wrapped(_tag("f-1", "book.xlsx")) + "Первый вопрос"
    newest = _wrapped(_tag("f-2", "book.xlsx")) + "Какой DSCR?"
    messages = [
        ChatMessage(role="user", content=older),
        ChatMessage(role="assistant", content="Ответ"),
        ChatMessage(role="user", content=[{"type": "text", "text": newest}, _inline("x.xlsx")]),
    ]
    assert last_user_text(messages) == "Какой DSCR?"
    assert first_user_text(messages) == "Первый вопрос"
    assert prior_dialogue(messages) == [
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Ответ"},
    ]
    assert strip_attached_files(newest).strip() == "Какой DSCR?"


def test_open_webui_0_9_5_tag_carries_the_bare_file_id_in_url() -> None:
    legacy = f'<file type="file" url="f-9" content_type="{XLSX_MIME}" name="book.xlsx"/>'
    both = '<file type="file" id="f-1" url="f-2" name="a.xlsx"/>'
    text = _wrapped(legacy, both)
    assert attachments_from(text) == [
        Attachment("book.xlsx", file_id="f-9"),
        Attachment("a.xlsx", file_id="f-1"),
    ]


def test_a_url_that_is_not_a_bare_id_is_skipped() -> None:
    data_url = '<file type="file" url="data:image/png;base64,AAAA" name="book.xlsx"/>'
    path = '<file type="file" url="/api/v1/files/f-1/content" name="book.xlsx"/>'
    assert attachments_from(_wrapped(data_url, path)) == []
