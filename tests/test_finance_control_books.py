"""Регресс финпроверок на контрольных книгах: вымышленная компания, в каждой одна ошибка.

Модель и сеть не нужны. Данные и пересборка - ``tests/fixtures/control`` (``pack.py``).
"""

import asyncio
import functools
import json
import logging
import re
from datetime import date

import pytest

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.finance import audit, controls
from tests.fixtures.control.pack import HERE, load

EXPECTED = json.loads((HERE / "expected.json").read_text("utf-8"))
CASES = {case["book"]: case for case in EXPECTED["cases"]}
BOOKS = load()
FOUND = {controls.BROKEN, controls.SIGNAL}


class Parser:
    def __init__(self, book):
        self.book = book

    async def head_catalog_etag(self, job):
        return job

    async def get_context(self, job):
        return self.book["context"]

    async def get_graph(self, job):
        return self.book["graph"]

    async def trace(self, job, address, **kwargs):
        raise ParserError(501, "not_recorded")


class Failures(logging.Handler):
    """Записи о сбое: проверка, дополнительный шаг, отрезок после горизонта, чтение книги."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.seen = []

    def emit(self, record):
        message = record.getMessage()
        if "=failed" in message:
            self.seen.append(message)


@functools.cache
def run(name):
    """{код проверки: пункт}. Любой сбой внутри аудита - не AssertionError,
    чтобы ``xfail`` известного пропуска его не проглотил."""
    audit._cache.clear()
    log, failures = logging.getLogger("finance_context_agent.finance"), Failures()
    log.addHandler(failures)
    try:
        result = asyncio.run(
            audit.check(
                parser=Parser(BOOKS[name]),
                llm=None,
                job_id=name,
                analysis_date=date(2026, 12, 30),
            )
        )
    finally:
        log.removeHandler(failures)
    broken = [
        f"{item['code']}: {item['detail'][:200]} {item['gaps']}"
        for item in result["checks"]
        if item["failed"] or any("сбой" in gap for gap in item["gaps"])
    ]
    if result["errors"] or broken or failures.seen:
        pytest.fail(f"{name}: сбой аудита: {result['errors']} {broken} {failures.seen}")
    return {item["code"]: item for item in result["checks"]}


def numbers(text):
    """Числа текста со знаком. Адреса ячеек и годы - место ошибки, а не её размер."""
    text = re.sub(r"![A-Z]{1,3}\d+|\b(?:19|20)\d\d\b(?![.,]\d)", " ", text)
    found = re.findall(
        r"-?\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?", text.replace("\u2212", "-")
    )
    return [float(x.replace(" ", "").replace("\u00a0", "").replace(",", ".")) for x in found]


def named(cell, detail):
    """Ячейка названа в тексте: ``А!H1`` не находится внутри ``А!H10`` и ``БА!H1``."""
    return re.search(r"(?<!\w)" + re.escape(cell) + r"(?!\d)", detail) is not None


def wrong(case, item):
    """Чего не хватает, чтобы ошибка считалась пойманной; пусто - поймана."""
    outcomes = {controls.PARTIAL} if case.get("outcome") == "partial" else FOUND
    if item["status"] not in outcomes:
        return [f"исход «{item['status']}», ждали {sorted(outcomes)}"]
    detail, out = item["detail"], []
    if case["place"] and not any(words in detail for words in case["place"]):
        out.append(f"место нарушения названо не так: ждали {case['place']}")
    got = numbers(detail)
    if not any(abs(g - w) <= max(abs(w) * 0.005, 0.005) for w in case["numbers"] for g in got):
        out.append(f"нет числа из {case['numbers']}")
    cells = [cell for cell in case["cells"] if named(cell, detail)]
    if "no_cell" in case:
        if cells:
            out.append(f"ячейки {cells} теперь названы: убрать no_cell")
        if not set(case["cells"]) & set(item["cells"]):
            out.append(f"нет ячейки из {case['cells']} и в списке ячеек")
    elif not cells:
        out.append(f"в тексте не названа ни одна ячейка из {case['cells']}")
    return out


def test_the_reader_of_the_text_is_strict():
    assert numbers("в 2026 (Лист!H12) -38, 1 200,5 и 2003.5") == [-38, 1200.5, 2003.5]
    assert named("А!H1", "см. А!H1.") and not named("А!H1", "БА!H1, А!H10")


def test_every_book_has_an_expectation():
    assert sorted(BOOKS) == sorted([*CASES, "ru_clean", "en_clean"])
    assert len(BOOKS) == 2 * 28


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=case["xfail"])
            if "xfail" in case
            else (),
        )
        for name, case in CASES.items()
    ],
)
def test_the_injected_error_is_found(name):
    case = CASES[name]
    item = run(name)[case["code"]]
    problems = wrong(case, item)
    assert not problems, f"{name} {case['code']} ({case['what']}): {problems}\n{item['detail']}"


@pytest.mark.parametrize("name", sorted(BOOKS))
def test_every_check_keeps_its_status(name):
    """Статусы всех проверок: как на чистой книге, кроме записанных отличий."""
    changed = CASES.get(name, {}).get("status", {})
    expected = EXPECTED["clean"] | {code: status for code, (status, _why) in changed.items()}
    items = run(name)
    got = {code: item["status"] for code, item in items.items()}
    problems = [
        f"{name} {code}: ждали «{expected.get(code)}», вышло «{got.get(code)}»: "
        f"{items.get(code, {}).get('detail', '')[:300]}"
        for code in sorted(expected.keys() | got.keys())
        if expected.get(code) != got.get(code)
    ]
    assert not problems, "\n".join(problems) + "\nЕсли так и должно быть - поправить expected.json."
