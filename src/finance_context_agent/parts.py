"""Части вопроса: показатель или строка (предмет) и значения слотов — период, книга.

Чистые функции шага 6 фазы 6в (docs/architecture.md §8, «Часть вопроса и её слоты»): отрезки
текста делятся между слотами одним правилом, значения привязываются к частям
(``routing.bind_slot``),
ответы частей собираются в один. Граф зовёт их, сам частей не разбирает.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from finance_context_agent.aggregates import (
    KIND_SUM,
    SOURCE_BOOK,
    aggregate_mentions,
    condition_value,
    detect_aggregates,
    detect_conditions,
    strip_aggregate_words,
    threshold_spans,
    with_aggregate,
    with_conditions,
)
from finance_context_agent.anchors import period_phrases
from finance_context_agent.intake import EXCEL_EXTENSIONS
from finance_context_agent.operations import (
    OP_CHANGE,
    OP_CHANGE_NOUN,
    OP_CHANGE_PERCENT,
    OP_DIFF,
    OP_FIRST,
    OP_RATIO,
    OP_SHARE,
    detect_operations,
    operation_mentions,
    strip_operation_words,
    with_operation,
)
from finance_context_agent.periods import period_spans, quarter_window, question_with_periods
from finance_context_agent.routing import (
    SLOT_AGGREGATE,
    SLOT_BOOK,
    SLOT_BOOK_OVER,
    SLOT_CONDITION,
    SLOT_OPERATION,
    SLOT_PERIOD,
    SLOT_REFERENCE,
    VIA_ASKED,
    MetricRest,
    SlotValue,
    Subject,
    _words,
    bind_slot,
    bounded_spans,
    label_may_name_metric,
    label_spans,
)
from finance_context_agent.select import book_key, confirmed_label_span, xlsx_names
from finance_context_agent.sheets import named_sheet_spans
from finance_context_agent.tools import book_name_matches

logger = logging.getLogger(__name__)

# Первый показатель, выбранный человеком в меню: его отрезка нет, слоты ждут под этим именем.
FIRST_PART = "first"
# Служебный «предмет» слотов, не часть вопроса: значения книги, названные без совпадения со своими.
SLOT_BOOK_SOFT = "book_soft"
SHARED_KEY = "*"

# Слова перед названием книги: без них слово из имени файла («Model», «Plan») книгой не считается.
_BOOK_MARKERS = (
    "по", "из", "в", "во", "для", "с", "со", "книге", "книга", "книги", "файле", "файл",
    "модели", "модель", "for", "from", "in", "with", "vs", "book", "file", "model",
)
# Непонятое название книги — только с явным признаком: слово «книга / файл / модель» перед ним.
_UNKNOWN_AFTER_MARKER = re.compile(
    r"(?<!\w)(?i:книга|книге|книги|файл|файле|модель|модели|book|file|model)\s+"
    r"[«\"']?([^\s,;.«»\"'()]{2,})"
)
# Признак книги в вопросе: имя файла Excel, слово «книга / файл / модель» или слово-маркер с
# названием после него (число и токен периода названием не бывают). Нет признака — список книг
# не читается.
_BOOK_SIGN = re.compile(
    r"\.xlsx\b|(?<!\w)(?i:книга|книге|книги|файл|файле|модель|модели|book|file|model)(?!\w)|"
    r"(?<!\w)(?i:по|из|в|во|для|с|со|for|from|in|with|vs)\s+[^\W\d]",
    re.IGNORECASE,
)
# Имя файла с пробелами после слова-маркера: «по Other Plan.xlsx» (список книг мог не прочитаться).
_SPACED_XLSX = re.compile(
    r"(?<!\w)(?i:по|из|в|во|для|for|from|in)\s+((?:[^\s,;.]+\s+){1,4}[^\s,;]+\.xlsx)(?!\w)",
    re.IGNORECASE,
)
_CONJUNCTIONS = ("и", "или", "and", "or")
_CONTRAST = re.compile(r"(?<!\w)(?:а|но|but|while)(?!\w)", re.IGNORECASE)
# Одно число или токен периода книгой не бывает: «в 2026 году», «в Q3».
_NOT_A_BOOK = re.compile(r"(?:(?:19|20)\d{2}|\d+|q[1-4]|[1-4]q|h[12])", re.IGNORECASE)


# --- Зависимые части: «какая выручка в эти годы» берёт периоды условной части ---

_REFERENCE = re.compile(
    r"(?<!\w)(?:(?:в|за|на)\s+(?:эти|эт[иоы]х|те\s+же|тех\s+же|указанные|названные)\s+"
    r"(?:год\w*|лет|период\w*|квартал\w*|месяц\w*)|в\s+них|"
    r"in\s+(?:these|those|the\s+same)\s+(?:years|periods|quarters|months))(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConditionResult:
    """Итог условия части: где оно выполнено и сколько периодов проверено."""

    subject: str
    periods: tuple[str, ...]
    checked: int
    # Вывод, с которого начинается ответ.
    text: str = ""


# Последний итог условия хода: (messages хода, итог). Ход узнаётся по объекту ``messages``, а не по
# значению: итог прошлого хода зависимой части не достаётся.
_CONDITION_RESULT: ContextVar[tuple[Any, ConditionResult] | None] = ContextVar(
    "condition_result", default=None
)


def has_period_reference(question: str) -> bool:
    """Вопрос части ссылается на периоды другой части: «в эти годы», «в те же периоды»."""
    return _REFERENCE.search(question) is not None


def record_condition(messages: Any, result: ConditionResult) -> None:
    logger.info(
        "condition result recorded hits=%d checked=%d", len(result.periods), result.checked
    )
    _CONDITION_RESULT.set((messages, result))


def condition_text(messages: Any) -> str:
    """Вывод последнего условия этого хода; нет условия - пусто."""
    stored = _CONDITION_RESULT.get()
    return stored[1].text if stored is not None and stored[0] is messages else ""


def reference_periods(
    question: str, messages: Any, subject: str
) -> tuple[str, str, list[str]]:
    """Периоды по ссылке «в эти годы»: ``(вопрос, ответ-причина, gaps)``.

    Нет ссылки — вопрос как был. Ссылка есть, условия в этом ходе нет или оно не выполнилось
    нигде — ответ называет причину (``period_reference_unresolved`` / ``period_reference_empty``),
    часть не показывается по всем периодам. Иначе слова ссылки заменяются периодами условия.
    """
    if not has_period_reference(question):
        return question, "", []
    stored = _CONDITION_RESULT.get()
    if stored is None or stored[0] is not messages:
        logger.warning("period reference unresolved reason=no_condition subject=%s", subject)
        return (
            question,
            f"«{subject}»: названы «те же периоды», а условия, из которого их взять, в этом "
            "вопросе нет или оно не посчитано. Назовите периоды явно.",
            ["period_reference_unresolved"],
        )
    result = stored[1]
    if not result.periods:
        logger.info("period reference empty subject=%s checked=%d", subject, result.checked)
        return (
            question,
            f"«{subject}»: условие выше не выполнено ни в одном из проверенных периодов "
            f"({result.checked}), поэтому набор «тех же периодов» пуст и значения не показаны.",
            ["period_reference_empty"],
        )
    stripped = _REFERENCE.sub(" ", question)
    logger.info("period reference applied subject=%s periods=%d", subject, len(result.periods))
    return question_with_periods(stripped, list(result.periods)), "", []


def union(*groups: Any) -> list[Any]:
    """Элементы всех списков по порядку, без повторов."""
    merged: list[Any] = []
    for group in groups:
        for item in group or []:
            if item not in merged:
                merged.append(item)
    return merged


def literals_calculation(labels: Iterable[Any]) -> dict[str, Any]:
    """Названия, которые код показал сам, целиком: сверка принимает такую строку как данные.

    Цифры внутри названия («Участок 42», «Факт_2023») отдельными числами не разрешаются: они не
    подтверждают сумму в другом месте ответа."""
    literals: list[str] = [str(label) for label in labels]
    return {"ok": True, "result": "", "literals": list(dict.fromkeys(literals))}


def first_with_note(
    first: dict[str, Any],
    messages: list[dict[str, Any]],
    note: str,
    gap: str,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Ответ по первому показателю, а к нему строка о том, чего не дали, и gap.

    ``labels`` — подписи из данных, которые код вписал в ``note`` (см. ``_say``): их цифры
    сверка не принимает за числа без источника.
    """
    text = f"{first['draft']}\n\n{note}"
    noted = dict(first)
    noted["draft"] = text
    noted["messages"] = [*messages, {"role": "assistant", "content": text}]
    noted["gaps"] = [*list(first.get("gaps") or []), gap]
    noted["shown_labels"] = [*list(first.get("shown_labels") or []), *(labels or [])]
    return noted


def rows_not_shown_note(names: list[str], why: str = "") -> tuple[str, str]:
    """Строки, которые ответ не показал: ``(строка ответа, gap)``. Один текст на все места."""
    joined = ", ".join(names)
    where = f" {why}" if why else ""
    return (
        f"Строки {joined}{where} не показаны: спросите про них отдельно.",
        f"rows_not_shown:{joined}",
    )


def rows_not_shown(
    out: dict[str, Any], messages: list[dict[str, Any]], names: list[str], *, why: str = ""
) -> dict[str, Any]:
    """Те же строки в ответе: строка в конец текста и gap ``rows_not_shown``."""
    note, gap = rows_not_shown_note(names, why)
    return first_with_note(out, messages, note, gap)


# --- Один кусок текста — один слот ---


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in taken)


def slot_values(
    question: str,
    filenames: list[str],
    metric_spans: list[tuple[int, int]],
    rows: list[tuple[str, int, int]],
) -> tuple[list[SlotValue], list[SlotValue], list[SlotValue]]:
    """Отрезки вопроса по слотам: ``(периоды, книги, непонятые названия книг)``.

    Отрезки не делят текст между собой, порядок старшинства один: полное имя файла (``.xlsx``),
    подписи строк и показатели (``metric_spans``, ``rows``: чужие слоты внутри них не считаются:
    год в «Revenue 2026 budget»), начало имени книги после слова-маркера («по Solar»; одно число
    или токен периода книгой не бывает: «в 2026 году», «в Q3»), период. Значение, вложенное в
    отрезок старшего, не считается. Начало имени книги из нескольких слов («по Plan 2026») идёт
    раньше периода: год в нём часть имени. Непонятое: слово с заглавной буквы после маркера, которое
    не заняла ни одна часть («по Stranger»): ответ называет его, а не угадывает. Координаты — в
    вопросе, приведённом к ``_words``.
    """
    haystack = _words(question)
    taken = list(metric_spans) + [(start, end) for _label, start, end in rows]
    books: list[SlotValue] = []
    # Сначала имена открытой и своих книг (в них бывают пробелы), затем названные в вопросе.
    spaced = [_without_book_words(match.group(1)) for match in _SPACED_XLSX.finditer(question)]
    names = [*filenames, *spaced, *xlsx_names(question)]
    for name in sorted(dict.fromkeys(names), key=len, reverse=True):
        folded = _words(name)
        if not folded.endswith(".xlsx"):
            continue
        for start, end in bounded_spans(haystack, folded):
            if not _overlaps(start, end, [*taken, *[(b.start, b.end) for b in books]]):
                books.append(SlotValue(name, start, end))
    # Имя файла — слот части, только если его вводит слово-маркер («по Solar.xlsx») или союз после
    # такой книги («по a.xlsx и b.xlsx»): «сравни с b.xlsx» — не книга части, а вторая сторона.
    books = _introduced(haystack, books)
    for name in filenames:
        words = _words(name).removesuffix(".xlsx").split()
        for size in range(len(words), 0, -1):
            prefix = " ".join(words[:size])
            if size == 1 and _NOT_A_BOOK.fullmatch(prefix):
                continue
            for start, end in bounded_spans(haystack, prefix):
                before = haystack[:start].rstrip().rsplit(" ", 1)[-1]
                claimed = [*taken, *[(b.start, b.end) for b in books]]
                if before in _BOOK_MARKERS and not _overlaps(start, end, claimed):
                    # В слот идёт настоящее имя из списка книг, сравнивают через ``book_key``.
                    books.append(SlotValue(name, start, end))
    books.sort(key=lambda item: item.start)
    held = [*taken, *[(item.start, item.end) for item in books]]
    # Число порога не должно попасть в слот периода ни одной части.
    threshold_text = blank_spans(haystack, [*held, *file_spans(question)])
    periods_text = blank_spans(haystack, threshold_spans(threshold_text))
    periods = [
        SlotValue(text, start, end)
        for text, start, end in period_spans(periods_text)
        if not _overlaps(start, end, held)
    ]
    claimed_words = {
        word for start, end in [*held, *[(p.start, p.end) for p in periods]]
        for word in haystack[start:end].split()
    }
    unknown: list[SlotValue] = []
    for match in _UNKNOWN_AFTER_MARKER.finditer(question):
        written = match.group(1)
        word = _words(written)
        known = {w for name in filenames for w in _words(name).split()}
        if word in claimed_words or word in known or _NOT_A_BOOK.fullmatch(word):
            continue
        found = bounded_spans(haystack, word)
        if found and not _overlaps(found[0][0], found[0][1], held):
            unknown.append(SlotValue(written, found[0][0], found[0][1]))
    return periods, books, unknown


def blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Текст вопроса, где отрезки предметов заменены пробелами: смещения не меняются."""
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def file_spans(question: str) -> list[tuple[int, int]]:
    """Отрезки имён файлов в ``_words(question)``: слово из имени («Max_plan.xlsx») не оператор."""
    haystack = _words(question)
    names = [*xlsx_names(question), *(m.group(1) for m in _SPACED_XLSX.finditer(question))]
    return [span for name in names for span in bounded_spans(haystack, _words(name))]


_BOOK_TITLE_SEPARATOR = r"[\s_\-‐‑–—]+"


def _title_words(value: str) -> list[str]:
    return [word for word in re.split(_BOOK_TITLE_SEPARATOR, value.casefold()) if word]


def resolved_book_spans(
    question: str, book_name: str, *, row_labels: Iterable[str] = (),
) -> list[tuple[int, int]]:
    """Точное вхождение названия уже открытой книги; координаты исходного текста.

    Без расширения принимаем полное название из нескольких слов или название после явного
    маркера книги. Второе, явно названное вхождение листа не относится к этой ссылке.
    """
    filename = book_name.strip()
    suffix = next((ext for ext in EXCEL_EXTENSIONS if filename.casefold().endswith(ext)), "")
    if not filename:
        return []
    title = filename[:-len(suffix)] if suffix else filename
    words = _title_words(title)
    if not words:
        return []
    token = _BOOK_TITLE_SEPARATOR.join(re.escape(word) for word in words)
    extension = rf"(?:{re.escape(suffix)})?" if suffix else ""
    explicit = {match.start(1) for match in _UNKNOWN_AFTER_MARKER.finditer(question)}
    sheets = named_sheet_spans(question, [title, filename])
    candidates = []
    for match in re.finditer(rf"(?<!\w){token}{extension}(?!\w)", question, re.IGNORECASE):
        if _overlaps(*match.span(), sheets):
            continue
        file_named = bool(suffix and match.group().casefold().endswith(suffix))
        if file_named or match.start() in explicit or len(words) > 1:
            candidates.append((match.span(), file_named or match.start() in explicit))
    # При нескольких одинаковых безымянных ссылках нельзя угадывать их владельца.
    marked = [span for span, certain in candidates if certain]
    if marked or len(candidates) != 1:
        return marked
    if any(_title_words(label) == words for label in row_labels):
        logger.info("book title not masked reason=row_name_collision")
        return []
    return [candidates[0][0]]


def without_resolved_book_title(
    question: str, book_name: str, *, row_labels: Iterable[str] = (),
) -> str:
    """Сохраняет длину и остальной текст; выбор книги, история и меню получают исходник."""
    spans = resolved_book_spans(question, book_name, row_labels=row_labels)
    if spans:
        logger.info("book title masked spans=%d", len(spans))
    return blank_spans(question, spans)


def operator_text(
    question: str, labels: Iterable[str] = (), *, confirmed_labels: Iterable[str] = (),
) -> str:
    """Вопрос (в ``_words``), где подписи предметов и имена файлов заменены пробелами.

    Слова агрегата, условия и периода («минимум», «ниже», «начало строительства») ищутся только
    здесь: в подписи показателя или строки («Minimum DSCR», «Начало строительства») они не
    операторы. Единственное место этого правила: его зовут все три пути (показатель, строка, части).
    """
    spans = [span for label in labels if label for span in label_spans(question, label)]
    text = _words(question)
    spans.extend(span for label in confirmed_labels if (span := confirmed_label_span(text, label)))
    return blank_spans(text, [*spans, *file_spans(question)])


def phrase_count(
    question: str, labels: Iterable[str] = (), spans: Iterable[tuple[int, int]] = ()
) -> int:
    """Сколько фраз периода в вопросе вне подписей предметов (метка ``labels`` и ``spans`` в
    ``_words``) и имён файлов: число идёт в бюджет времени («N выборов CLM»)."""
    text = blank_spans(operator_text(question, labels), list(spans))
    # Порог из книги — два чтения парсера (2 × PARSER_TIMEOUT_SEC), не больше одного выбора CLM:
    # в бюджете он идёт как одна фраза.
    books = sum(
        1 for item in detect_conditions(text) if item.source == SOURCE_BOOK and item.phrase
    )
    return len(period_phrases(text)) + books


def ask_slot_values(
    question: str, taken: list[tuple[int, int]]
) -> tuple[list[SlotValue], list[SlotValue]]:
    """Слова агрегата и условия вопроса как значения слотов: ``(агрегаты, условия)``.

    Слово внутри отрезка показателя или подписи строки («Average daily rate») слотом не
    считается, как год внутри подписи. Значение агрегата — его вид (``min``), условия — запись
    «ниже 1.2»; условие без числа в слот не идёт (его спрашивает ``period_ask.plan_ask``).
    Координаты — в вопросе, приведённом к ``_words``.
    """
    haystack = blank_spans(_words(question), [*taken, *file_spans(question)])
    aggregates = [
        SlotValue(item.kind, item.start, item.end)
        for item in aggregate_mentions(haystack)
        if not _overlaps(item.start, item.end, taken)
    ]
    conditions: list[SlotValue] = []
    for cond in detect_conditions(haystack):
        value = condition_value(cond)
        if value is not None and not _overlaps(cond.start, cond.end, taken):
            conditions.append(SlotValue(value, cond.start, cond.end))
    return aggregates, conditions


def _introduced(haystack: str, books: list[SlotValue]) -> list[SlotValue]:
    """Книги, которых вводит слово-маркер или союз после уже введённой книги (по порядку текста)."""
    kept: list[SlotValue] = []
    for item in sorted(books, key=lambda book: book.start):
        words = haystack[: item.start].split()
        before = words[-1] if words else ""
        if before in _BOOK_MARKERS:
            kept.append(item)
        elif before in _CONJUNCTIONS and kept:
            between = haystack[kept[-1].end : item.start].replace(",", " ").split()
            if between == [before]:
                kept.append(item)
    return kept


def _without_book_words(name: str) -> str:
    """Имя файла без слов-признаков впереди: «книге Solar Plan.xlsx» — книга «Solar Plan.xlsx»."""
    words = name.split()
    while len(words) > 1 and _words(words[0]) in _BOOK_MARKERS:
        words.pop(0)
    return " ".join(words)


def has_book_sign(question: str) -> bool:
    """В вопросе есть признак названной книги (иначе список книг не нужен и не читается)."""
    return bool(_BOOK_SIGN.search(question))


def other_books(values: list[SlotValue], open_name: str) -> list[str]:
    """Названные книги, кроме открытой: без повторов, в порядке вопроса."""
    kept: dict[str, str] = {}
    for item in values:
        if not is_open_name(item.text, open_name):
            kept.setdefault(book_key(item.text), item.text)
    return list(kept.values())


def is_open_name(value: str, open_name: str) -> bool:
    """Значение называет открытую книгу (``tools.book_name_matches``: не подстрока в середине)."""
    return book_name_matches(value, open_name)


# --- Привязка слотов ---


def slots_of(rest: MetricRest, subject: str) -> dict[str, list[str]]:
    """Слоты части. Первый показатель, выбранный в меню, берёт слоты ``FIRST_PART``.

    Нет ни своих, ни ``FIRST_PART`` — слотов у части нет (период общий, книга открытая): это норма.
    """
    own = rest.slots.get(subject)
    if own is not None:
        return own
    shared = rest.slots.get(FIRST_PART)
    if shared is not None and subject not in rest.more and not subject.startswith("row:"):
        return shared
    return {}


# Виды операции CLM → виды слов вопроса, с которыми он согласен. ``sum`` — агрегат, не операция.
_CLM_AGREES = {
    "change": {OP_CHANGE, OP_CHANGE_NOUN, OP_DIFF},
    "change_percent": {OP_CHANGE_PERCENT},
    "ratio": {OP_RATIO},
    "share": {OP_SHARE},
    "first": {OP_FIRST},
}
def model_operation(
    question: str, labels: Iterable[str], choice: str, act: str, parts: int = 1
) -> str:
    """Вид операции CLM для плана вопроса: слова главнее, текст вопроса не меняется.

    ``choice`` и ``act`` — ``RouteChoice.operation`` и ``operation_act``. Возвращается вид
    (``change``, ``share``, ``sum``…), если CLM уверен (``take``), ответил не ``none`` и слов
    операции в вопросе нет; иначе пусто. Вид идёт в план структурным полем
    (``state["route"]``, затем аргумент ``plan_ask``), а не словами в тексте: текст читают выбор
    строки и другие вопросы CLM. Слова есть и не согласны с CLM — берутся слова
    (``source=conflict``). Одна строка лога на вызов: ``router operation choice=… outcome=take|
    menu|none|absent|miss source=words|clm|both|conflict|none``.
    """
    text = operator_text(question, labels)
    words = set(detect_operations(text))
    aggregates = set(detect_aggregates(text))
    taken = act == "take" and choice in _CLM_AGREES | {"sum": set()}
    if not taken:
        outcome = act if act in ("menu", "absent", "miss") else "none"
        logger.info(
            "router operation choice=%s outcome=%s source=%s",
            choice,
            outcome,
            "words" if words else "none",
        )
        return ""
    if parts > 1:
        # Вид CLM один на весь вопрос, а частей несколько: какой части он принадлежит, неизвестно.
        logger.info("router operation scope=multi_part ignored choice=%s parts=%d", choice, parts)
        return ""
    if choice == "sum":
        agrees = KIND_SUM in aggregates and not words
        clashes = bool(words or aggregates - {KIND_SUM})
    else:
        agrees = bool(words & _CLM_AGREES[choice])
        clashes = bool(words)
    if agrees or clashes:
        logger.info(
            "router operation choice=%s outcome=take source=%s",
            choice,
            "both" if agrees else "conflict",
        )
        return ""
    window = quarter_window(text) if choice == "sum" else None
    if window and window[0] == "ytd":
        logger.info("router operation choice=sum outcome=ignored source=calendar_endpoint")
        return ""
    logger.info("router operation choice=%s outcome=take source=clm", choice)
    return choice


def part_question(rest: MetricRest, subject: str, question: str) -> str:
    """Вопрос для части: периоды заменены её собственными (слот ``period``), если они есть.

    Слова агрегата и условия убираются и пишутся заново только вне подписей предметов: «Minimum
    DSCR» чужой части не теряет слово «Minimum».
    """
    slots = slots_of(rest, subject)
    values = slots.get(SLOT_PERIOD)
    text = question_with_periods(question, list(values)) if values else question
    labels = [
        subject_name(item) for item in (subject, *rest.more, *[f"row:{r}" for r in rest.rows])
    ]
    # Слово условия или агрегата у чужой части этой части не принадлежит: без своего слота оно
    # убирается («DSCR ниже 1,2 и какая выручка»: условие считает только DSCR).
    owned = {name for value in rest.slots.values() for name in value}
    if SLOT_REFERENCE in owned and not slots.get(SLOT_REFERENCE):
        text = _REFERENCE.sub(" ", text)
    if slots.get(SLOT_CONDITION) or SLOT_CONDITION in owned:
        folded = _words(text)
        found = detect_conditions(operator_text(folded, labels))
        text = with_conditions(folded, found, list(slots.get(SLOT_CONDITION) or []))
    if slots.get(SLOT_AGGREGATE):
        folded = _words(text)
        text = with_aggregate(folded, list(slots[SLOT_AGGREGATE]), operator_text(folded, labels))
    elif SLOT_AGGREGATE in owned:
        folded = _words(text)
        text = strip_aggregate_words(folded, operator_text(folded, labels))
    if slots.get(SLOT_OPERATION):
        folded = _words(text)
        text = with_operation(folded, list(slots[SLOT_OPERATION]), operator_text(folded, labels))
    elif SLOT_OPERATION in owned:
        folded = _words(text)
        text = strip_operation_words(folded, operator_text(folded, labels))
    return text


def part_subjects(rest: MetricRest, first: str) -> list[str]:
    """Части вопроса по порядку: первый показатель, остальные, строки (``row:<подпись>``)."""
    return [*([first] if first else []), *rest.more, *[f"row:{label}" for label in rest.rows]]


def subject_name(subject: str) -> str:
    return subject[4:] if subject.startswith("row:") else subject


def reference_clauses(
    question: str, rows: list[tuple[str, int, int]],
) -> tuple[tuple[str, str], ...]:
    """Two distinct, explicitly separated row clauses. Ambiguous boundaries are not guessed."""
    ordered = sorted(rows, key=lambda row: row[1])
    if len(ordered) != 2 or ordered[0][0] == ordered[1][0]:
        return ()
    left, right = ordered
    between = question[left[2]:right[1]]
    separators = list(_CONTRAST.finditer(between))
    if not separators:
        separators = list(re.finditer(r"[;.!?]|(?<!\w)(?:и|and)(?!\w)", between, re.I))
    if len(separators) != 1:
        return ()
    separator = separators[0]
    return (
        (left[0], question[:left[2] + separator.start()].strip(" ,;")),
        (right[0], question[left[2] + separator.end():].strip(" ,;")),
    )


def operation_slot_values(question: str, taken: list[tuple[int, int]]) -> list[SlotValue]:
    """Слова операции вопроса как значения слота ``operation``: вид (``change``, ``share``…).

    Слово внутри отрезка предмета или имени файла операцией не считается (как у агрегата).
    """
    haystack = blank_spans(_words(question), [*taken, *file_spans(question)])
    return [
        SlotValue(item.kind, item.start, item.end)
        for item in operation_mentions(haystack)
        if item.end > item.start and not _overlaps(item.start, item.end, taken)
    ]


def bind_parts(
    rest: MetricRest,
    question: str,
    first: str,
    more: list[str],
    rows: list[tuple[str, int, int]],
    hits: list[tuple[int, int, str]],
    periods: list[SlotValue],
    books: list[SlotValue],
    unknown: list[SlotValue],
    book_over: set[str],
    *,
    menu_first: bool,
    aggregates: list[SlotValue] | None = None,
    conditions: list[SlotValue] | None = None,
    operations: list[SlotValue] | None = None,
) -> MetricRest:
    """Слоты частей вопроса (период, книга): одно правило привязки ``bind_slot``.

    Часть — предмет (показатель или строка) со значениями слотов. Период, одинаковый у всех частей
    (как в вопросе целиком), в слоты не пишется. Книга пишется всегда и не бывает общей, кроме
    значения до всех частей. Первый показатель — меню: его слоты ждут под ``FIRST_PART`` (отрезок —
    самый ранний показатель вопроса вне ``more``), после ответа человека его берёт ``slots_of``.
    Непонятые названия книг идут в слот книги как «мягкие» (``SLOT_BOOK_SOFT``): ответ называет их
    и показывает часть по открытой. Каждая привязка — строка лога ``router part``.
    """
    spans: dict[str, tuple[int, int]] = {}
    for start, end, key in hits:
        spans.setdefault(key, (start, end))
    subjects = [
        Subject(key, "metric", *spans.get(key, (None, None)))
        for key in ([first] if first else []) + more
    ]
    if menu_first:
        outside = [span for key, span in spans.items() if key not in more]
        if outside:
            start, end = min(outside)
            subjects.insert(0, Subject(FIRST_PART, "metric", start, end))
        else:
            # У первого показателя своего слова в вопросе нет (меню по тому же слову, что у
            # ``more``): он не часть текста, слотов у него нет.
            logger.info("router part skipped reason=first_metric_menu")
    subjects += [Subject(f"row:{label}", "row", start, end) for label, start, end in rows]
    if not subjects or (len(subjects) < 2 and not books and not unknown):
        return rest
    haystack = _words(question)
    breaks = [match.start() for match in _CONTRAST.finditer(haystack)]
    soft = [item.text for item in unknown]
    slots: dict[str, dict[str, list[str]]] = {}
    ambiguous: dict[str, tuple[list[str], list[str]]] = {}
    for name, values, share in (
        (SLOT_PERIOD, periods, True),
        (SLOT_BOOK, sorted([*books, *unknown], key=lambda item: item.start), False),
        (SLOT_AGGREGATE, aggregates or [], True),
        # Условие не бывает общим: «DSCR ниже 1,2 и какая выручка» — условие у одной части.
        (SLOT_CONDITION, conditions or [], False),
        # Операция общая, пока части не названы своими: «изменение и доля» у разных частей —
        # каждой своя.
        (SLOT_OPERATION, operations or [], True),
    ):
        bound, lacking = bind_slot(name, subjects, values, breaks=breaks, share_default=share)
        everything = list(dict.fromkeys(item.text for item in values))
        for subject_id, slot in bound.items():
            logger.info(
                "router part subject=%s slot=%s value=%s via=%s",
                subject_id,
                name,
                ",".join(slot.values),
                slot.via,
            )
            if name in (SLOT_AGGREGATE, SLOT_CONDITION, SLOT_OPERATION) and len(subjects) < 2:
                continue
            if name == SLOT_BOOK:
                # Книга сверх потолка бюджета не читается: часть называется с gap (``_part_books``).
                kept = [value for value in slot.values if value not in book_over]
                over = [value for value in slot.values if value in book_over]
                slots.setdefault(subject_id, {})[name] = kept
                if over:
                    slots[subject_id][SLOT_BOOK_OVER] = over
            elif list(slot.values) != everything or not share:
                slots.setdefault(subject_id, {})[name] = list(slot.values)
        for subject_id in lacking:
            logger.info(
                "router part subject=%s slot=%s value=- via=%s", subject_id, name, VIA_ASKED
            )
        if lacking:
            ambiguous[name] = (lacking, everything)
    # «какая выручка в эти годы»: ссылка принадлежит ближайшей части слева от неё.
    for match in _REFERENCE.finditer(haystack):
        before = [
            item for item in subjects if item.start is not None and item.start < match.start()
        ]
        if not before:
            logger.warning("router part reference skipped reason=no_part_before")
            continue
        owner = max(before, key=lambda item: item.start or 0)
        slots.setdefault(owner.id, {})[SLOT_REFERENCE] = ["same"]
        logger.info("router part subject=%s slot=%s value=same via=own", owner.id, SLOT_REFERENCE)
    if soft:
        slots[SHARED_KEY] = {SLOT_BOOK_SOFT: soft}
    return replace(rest, slots=slots, ambiguous=ambiguous)


_SLOT_NAMES = {
    SLOT_PERIOD: "периоды",
    SLOT_BOOK: "книги",
    SLOT_AGGREGATE: "агрегаты",
    SLOT_CONDITION: "условия",
    SLOT_OPERATION: "операции",
}


def slot_clarification(
    rest: MetricRest,
    state: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    job_id: str,
    book_name: str,
) -> dict[str, Any]:
    """Значение слота не привязывается к части: вопрос человеку текстом, ничего не считается.

    Значений несколько, а у части своего нет — не угадываем. gap ``part_slot_ambiguous:<слот>``.
    """
    lines: list[str] = []
    gaps: list[str] = []
    said: list[str] = []
    for slot, (lacking, values) in rest.ambiguous.items():
        names = ", ".join(
            f"«{item[4:]}»" if item.startswith("row:") else item.upper() for item in lacking
        )
        # Значения и названия вписал код в текст: сверка не принимает их за числа без источника.
        said.extend(
            [*values, *(item[4:] if item.startswith("row:") else item.upper() for item in lacking)]
        )
        logger.info(
            "router part clarify slot=%s parts=%d values=%d", slot, len(lacking), len(values)
        )
        label = _SLOT_NAMES.get(slot, slot)
        lines.append(
            f"В вопросе несколько значений ({label}: {', '.join(values)}), и не ясно, к чему "
            f"относится каждое. Для {names} значения нет: напишите его рядом с каждой частью."
        )
        gaps.append(f"part_slot_ambiguous:{slot}")
    text = "\n\n".join(lines)
    return ask_text_payload(state, messages, text, gaps, job_id, book_name, said)


def ask_text_payload(
    state: dict[str, Any],
    messages: list[dict[str, Any]],
    text: str,
    gaps: list[str],
    job_id: str,
    book_name: str,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Ответ-уточнение обычным текстом (как ``dual_clarification``): ход закончен, ask нет.

    ``labels`` — подписи из данных и вопроса, которые код вписал в ``text`` (см. ``_say``).
    """
    return {
        "messages": [*messages, {"role": "assistant", "content": text}],
        "turn_messages": [],
        "pending_tools": [],
        "draft": text,
        "steps": list(state.get("steps") or []),
        "job_id": job_id,
        "book_name": book_name,
        "brief_values": [],
        "evidence": list(state.get("evidence") or []),
        "gaps": gaps,
        "shown_labels": list(labels or []),
        "nudge_now": False,
        "outside": False,
        "summary_nudged": True,
    }


# --- Книга части ---


@dataclass(frozen=True)
class PartBook:
    """Книга части вопроса: ``job_id`` и имя файла либо причина, по которой её нет.

    ``kind`` пуст — книга найдена. Иначе код причины: ``not_found``, ``not_ready``, ``ambiguous``,
    ``unavailable`` (парсер не отдал список книг), ``ceiling``, ``several``. ``value`` — как книга
    названа в вопросе (gap ``part_book_<kind>:<value>``). ``soft``: название не совпало со своими
    книгами («по Stranger»): часть читается из открытой, а ответ называет причину.
    """

    job_id: str = ""
    name: str = ""
    kind: str = ""
    text: str = ""
    value: str = ""
    soft: bool = False

    @property
    def unread(self) -> bool:
        """Части нечего читать: книга названа жёстко и недоступна."""
        return bool(self.kind) and not self.soft


def source_of(book: PartBook | None, job_id: str, book_name: str) -> PartBook | None:
    """Откуда читать часть: ``None`` — открытая книга без подписи; иначе книга части.

    Мягкое название без книги читается из открытой, но подписано ею; жёсткая проблема сюда не
    доходит (``PartBook.unread`` проверяет вызывающий раньше).
    """
    if book is None:
        return None
    if book.kind:
        return PartBook(job_id=book.job_id, name=book.name) if book.soft else None
    return book


BOOK_PROBLEMS = {
    "book_not_found": "not_found",
    "book_building": "not_ready",
    "several_books": "ambiguous",
    "parser_failed": "unavailable",
}


def book_problem_note(
    out: dict[str, Any],
    messages: list[dict[str, Any]],
    subject: str,
    book: PartBook,
    *,
    open_name: str = "",
) -> dict[str, Any]:
    """Книга части не читается: строка ответа и gap. Одно место для основы и для добавки.

    Жёсткая (``unread``): часть не показана. Мягкая: «показываю по открытой»; строка и gap — один
    раз на название (вызывает ``soft_book_notes``).
    """
    logger.warning(
        "router part book unread subject=%s reason=%s soft=%s", subject, book.kind, book.soft
    )
    if book.soft:
        text = f"{book.text} — показываю по открытой «{open_name}»."
    else:
        text = f"{book.text} {subject_name(subject)} по ней не показан."
    return first_with_note(out, messages, text, f"part_book_{book.kind}:{book_key(book.value)}")


def book_problem_base(
    state: dict[str, Any],
    messages: list[dict[str, Any]],
    subject: str,
    book: PartBook,
    job_id: str,
    book_name: str,
) -> dict[str, Any]:
    """Основа ответа, когда первая часть не прочитана: тот же текст и gap, что у добавки."""
    base = ask_text_payload(state, messages, "", [], job_id, book_name)
    base["calculations"] = []
    noted = book_problem_note(base, messages, subject, book)
    noted["draft"] = noted["draft"].strip()
    noted["messages"] = [*messages, {"role": "assistant", "content": noted["draft"]}]
    noted["calculations"] = [literals_calculation([noted["draft"]])]
    return noted


def soft_book_notes(
    out: dict[str, Any],
    messages: list[dict[str, Any]],
    books: dict[str, PartBook],
    open_name: str,
) -> dict[str, Any]:
    """Мягкие названия книг («по Stranger»): по одной строке ответа и gap на название."""
    seen: set[str] = set()
    for book in books.values():
        if book.soft and book.kind and book_key(book.value) not in seen:
            seen.add(book_key(book.value))
            out = book_problem_note(out, messages, "", book, open_name=open_name)
    return out


def in_book(reply: dict[str, Any], book: PartBook, job_id: str, book_name: str) -> dict[str, Any]:
    """Ответ по части, подписанный книгой; состояние хода остаётся у открытой книги.

    Имена книг в тексте проходят сверку чисел как литералы.
    """
    label = book.name or "открытая книга"
    text = f"По книге «{label}»:\n\n{reply['draft']}"
    out = dict(reply)
    out["draft"] = text
    out["job_id"] = job_id
    out["book_name"] = book_name
    out["calculations"] = union(
        reply.get("calculations"),
        [literals_calculation([book.name if reply.get("calculations") else text])],
    )
    earlier = list(reply.get("messages") or [])[:-1]
    out["messages"] = [*earlier, {"role": "assistant", "content": text}]
    return out


def ask_note(metric: str, subject: str, book: str = "") -> tuple[str, str, list[str]]:
    """Вопрос сервиса у не первой части или из другой книги паузой не становится.

    Результат: ``(строка, gap, подписи)``: подписи — то, что код вписал в строку из данных (см.
    ``_say``): имя показателя по числу вхождений, понятие, имя книги.

    Одно место для ``_first_part`` и цикла остальных показателей. ``book`` — имя книги, если часть
    читалась не из открытой.
    """
    where = f" по книге {book}" if book else ""
    text = (
        f"Для {metric}{where} сервис анализа спрашивает, какая строка соответствует "
        f"понятию «{subject}»: спросите про {metric}{' по этой книге' if book else ''} отдельно."
    )
    labels = [metric, metric, subject, *([book] if book else [])]
    return text, f"metric_needs_input:{metric}", labels


# --- Строки: подпись, которая называет показатель ---


async def rows_naming_metric(
    judge: Callable[[str], Awaitable[str]],
    metric: str,
    rows: list[tuple[str, int, int]],
) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Подписи строк, которые CLM считает названием показателя: ``(части, такие подписи)``.

    Это не две части, а меню «показатель или строка». Решает CLM (``judge(подпись)`` — исход
    ``judge_named`` по тексту подписи); слова ключа только отбирают, кого спрашивать
    (``label_may_name_metric``). Любой исход, кроме ``dropped``, — такая подпись: переспрашиваем.
    """
    parts: list[tuple[str, int, int]] = []
    same: list[str] = []
    for label, start, end in rows:
        if not label_may_name_metric(label, metric):
            parts.append((label, start, end))
            continue
        outcome = await judge(label)
        logger.info("router mixed row_vs_metric outcome=%s", outcome)
        if outcome == "dropped":
            parts.append((label, start, end))
        else:
            same.append(label)
    if same:
        logger.info("router mixed same_row reason=clm_names_metric count=%d", len(same))
    return parts, same


# --- Сборка ответов частей ---


def merge_row_reply(
    first: dict[str, Any], row: dict[str, Any], messages: list[dict[str, Any]]
) -> dict[str, Any]:
    """Ответ по строкам к ответу по показателям: тексты подряд, у каждого свои цитаты.

    ``row`` читался поверх состояния ``first``: шаги и доказательства в нём уже накопились.
    Расчёты обеих сторон сливаются (агрегат строки — число, посчитанное кодом); числа значений
    строки сверяются по её доказательствам. Предупреждения,
    допущения и приложения обеих сторон сливаются, а не затираются.
    """
    text = f"{first['draft']}\n\n{row['draft']}"
    merged = dict(first)
    merged["draft"] = text
    merged["messages"] = [*messages, {"role": "assistant", "content": text}]
    merged["steps"] = row.get("steps", first.get("steps"))
    merged["evidence"] = row.get("evidence", first.get("evidence"))
    literals = [] if first.get("calculations") else [literals_calculation([first["draft"]])]
    merged["calculations"] = union(first.get("calculations"), row.get("calculations"), literals)
    merged["brief_values"] = union(first.get("brief_values"), row.get("brief_values"))
    merged["plan_items"] = union(first.get("plan_items"), row.get("plan_items"))
    merged["plan_required"] = union(first.get("plan_required"), row.get("plan_required"))
    merged["warnings"] = union(first.get("warnings"), row.get("warnings"))
    merged["assumptions"] = union(first.get("assumptions"), row.get("assumptions"))
    appendix = "\n".join(item for item in (first.get("appendix"), row.get("appendix")) if item)
    merged["appendix"] = appendix
    gaps = [*list(first.get("gaps") or []), *list(row.get("gaps") or [])]
    if gaps:
        merged["gaps"] = gaps
    return merged


_CARRIED_KEYS = (
    "draft", "calculations", "plan_items", "plan_required", "gaps", "warnings", "assumptions",
    "brief_values", "appendix",
)
# Определения показанных показателей несутся с паузой, пока их немного; иначе ответ идёт без них.
_APPENDIX_CAP = 4000


def carried_reply(out: dict[str, Any], question: str) -> dict[str, Any]:
    """Готовые ответы, которые пауза несёт до ответа человека (``ask["done"]``): только нужное.

    Текст, расчёты для сверки чисел, пробелы, предупреждения, допущения, значения брифа; шаги и
    доказательства уже в состоянии паузы, приложение определений не несётся. ``question`` — вопрос
    части, которая ждёт ответа (её период).
    """
    carried: dict[str, Any] = {key: out[key] for key in _CARRIED_KEYS if out.get(key)}
    if len(str(carried.get("appendix") or "")) > _APPENDIX_CAP:
        logger.info("router part appendix skipped reason=size")
        del carried["appendix"]
    carried["question"] = question
    return carried


def read_carried(ask: dict[str, Any]) -> dict[str, Any] | None:
    """``ask["done"]``: словарь или ``None``; не словарь — WARNING (пауза повреждена)."""
    done = ask.get("done")
    if done is None:
        return None
    if not isinstance(done, dict):
        logger.warning("router part carried malformed type=%s", type(done).__name__)
        return None
    return done


def merge_carried(
    carried: dict[str, Any], row: dict[str, Any], messages: list[dict[str, Any]]
) -> dict[str, Any]:
    """Ответ по строке после паузы и готовые ответы по показателям — один сводный ответ.

    Поля хода (``job_id``, служебные) берутся у ответа по строке.
    """
    base = {key: value for key, value in carried.items() if key != "question"}
    base.setdefault("draft", "")
    return {**row, **merge_row_reply(base, row, messages)}


def rows_left_note(
    out: dict[str, Any], messages: list[dict[str, Any]], rest: MetricRest
) -> dict[str, Any]:
    """Строки вопроса, которые этот ход не прочитал (выбрана одна строка меню): ответ их называет.

    Ответ-пауза (место подписи) несёт их в ``ask``: их назовёт ответ после неё.
    """
    names = [*rest.rows, *rest.rows_unshown]
    if not names:
        return out
    if out.get("ask"):
        logger.warning("router rows carried reason=row_pause count=%d", len(names))
        return {
            **out,
            "ask": {
                **out["ask"],
                **MetricRest(rows=list(rest.rows), rows_unshown=list(rest.rows_unshown)).to_ask(),
            },
        }
    logger.warning("router rows unanswered reason=row_chosen count=%d", len(names))
    return rows_not_shown(out, messages, names)


def carried_when_closed(ask: dict[str, Any]) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Пауза закрыта без выбора места: готовые ответы по показателям не теряются.

    ``(текст, gaps, расчёты)``: готовый ответ, строка о непрочитанных строках вопроса и gap
    ``row_place_unanswered``. Готовых ответов нет — пустой текст.
    """
    done = read_carried(ask)
    if not done or not str(done.get("draft") or "").strip():
        return "", [], []
    rest = MetricRest.from_ask(ask)
    names = [*rest.rows, *rest.rows_unshown]
    logger.warning("router part carried shown reason=place_not_chosen rows=%d", len(names))
    listed = f" Строки {', '.join(names)} не показаны." if names else ""
    text = done["draft"] + "\n\n" + f"Место подписи не выбрано.{listed}"
    gaps = [*list(done.get("gaps") or []), "row_place_unanswered"]
    if names:
        gaps.append(f"rows_not_shown:{', '.join(names)}")
    calculations = list(done.get("calculations") or [])
    calculations.append(literals_calculation([text]))
    return text, gaps, calculations


def mode_books_note(names: list[str], open_name: str) -> tuple[str, str]:
    """Режим «почему» не читает другую книгу части: ``(строка ответа, gap)``. Источник назван."""
    listed = ", ".join(f"«{name}»" for name in names)
    word = "книгу" if len(names) == 1 else "книги"
    where = f"открытой книге «{open_name}»" if open_name else "открытой книге"
    text = f"Разбор «почему» делаю по {where}, {word} {listed} не учёл."
    gap = "part_book_unsupported_mode:" + ", ".join(book_key(name) for name in names)
    return text, gap
