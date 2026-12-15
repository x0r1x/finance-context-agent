"""Лист, сценарий и «факт/план» из вопроса как фильтр строк до ранжирования (§8, «Операция»).

Фильтр строится по каталогу книги, а не по списку подписей: имя листа ищется среди имён листов
каталога (``select.book_key`` с обеих сторон), а слово сценария («факт», «план», «прогноз»,
«бюджет») сопоставляется со словами имён листов тем же разбором. Слово, которому не соответствует
ни один лист, фильтром не становится (это может быть просто слово вопроса). Лист, названный
явно («на листе «X»»), которого в каталоге нет, — отдельный gap, а не молчаливый поиск везде.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from finance_context_agent.select import book_key, xlsx_names

logger = logging.getLogger(__name__)

# Понятия сценария: слово вопроса и слово имени листа проверяются одним и тем же выражением.
_SCENARIOS: dict[str, re.Pattern[str]] = {
    "fact": re.compile(r"(?:факт(?:а|у|ом|е|ы|ов)?|фактическ\w*|fact|facts|actual\w*)", re.I),
    "plan": re.compile(r"(?:план(?:а|у|ом|е|ы|ов)?|плановы\w*|plan|planned)", re.I),
    "forecast": re.compile(r"(?:прогноз\w*|forecast\w*)", re.I),
    "budget": re.compile(r"(?:бюджет\w*|budget\w*)", re.I),
}
_NEGATION = frozenset({"не", "без", "кроме", "not", "except", "excluding", "вместо"})
_SHEET_MARK = re.compile(r"(?<!\w)(?:лист\w*|вкладк\w*|sheet)(?!\w)", re.I)
_QUOTE = r"[«\"“]([^»\"”]{1,60})[»\"”]"
_QUOTE_RE = re.compile(_QUOTE)
# После слова «лист» названы в кавычках один или несколько листов: «листах «Q», «QA» и «Мост»».
_QUOTED_RUN = re.compile(
    rf"(?<!\w)(?:лист\w*|вкладк\w*|sheet\w*)\s*((?:{_QUOTE}\s*(?:,|;|и|или|and|or)?\s*)+)", re.I
)
_TOKEN = re.compile(r"[\w]+", re.UNICODE)


@dataclass
class SheetFilter:
    """Листы, из которых берутся строки; пусто — фильтра нет. ``missing`` — названные явно листы
    без такого в каталоге (каждый — свой исход). ``scenarios`` — понятия, по которым выбраны
    листы (для лога и текста)."""

    sheets: frozenset[str] = frozenset()
    missing: tuple[str, ...] = ()
    scenarios: list[str] = field(default_factory=list)
    # Слова сценария из вопроса, которым не соответствует ни один лист книги.
    absent: list[str] = field(default_factory=list)
    absent_concepts: list[str] = field(default_factory=list)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(book_key(text))


def _concepts(tokens: list[str]) -> dict[str, bool]:
    """Понятия сценария в словах: ``{понятие: отрицается ли}``; первое упоминание решает."""
    found: dict[str, bool] = {}
    for index, token in enumerate(tokens):
        for concept, pattern in _SCENARIOS.items():
            if pattern.fullmatch(token) and concept not in found:
                before = tokens[max(index - 2, 0) : index]
                found[concept] = any(word in _NEGATION for word in before)
    return found


def section_scenarios(section: Iterable[str]) -> frozenset[str]:
    """Положительные признаки из раздела; это подсказка, а не готовый выбор."""
    concepts = _concepts([word for label in section for word in _tokens(label)])
    return frozenset(name for name, negated in concepts.items() if not negated)


def _sheet_like(name: str) -> bool:
    """Имя листа похоже на идентификатор (``_``, цифра, латиница без пробелов): его названия в
    вопросе достаточно и без слова «лист»."""
    return " " not in name.strip() and bool(re.search(r"[_\d]|^[A-Za-z]+$", name))


def sheet_filter(question: str, catalog: list[dict[str, Any]]) -> SheetFilter:
    """Листы вопроса: названные по имени, затем по понятию сценария; пусто — фильтра нет."""
    sheets = sorted({str(row.get("sheet") or "") for row in catalog if row.get("sheet")})
    if not sheets:
        return SheetFilter()
    folded = book_key(question)
    marked = bool(_SHEET_MARK.search(question))
    labels = {book_key(str(row.get("label") or "")) for row in catalog}
    # Лист, названный в кавычках после слова «лист», назван явно: каждое такое имя — свой исход,
    # какой бы короткой ни была подпись («Q», «QA»). Нет такого листа в каталоге — ``missing``.
    by_key = {book_key(sheet): sheet for sheet in sheets}
    asked = quoted_sheets(question)
    explicit = [
        sheet for name in asked for sheet in _sheets_of_name(name, sheets, by_key)
    ]
    absent = tuple(dict.fromkeys(name for name in asked if book_key(name) not in by_key))
    # Лист, названный после слова «лист» без кавычек: любая длина имени, но только имя из каталога
    # целиком («QA» не «Q»).
    for sheet in sheets:
        if sheet not in explicit and re.search(
            rf"(?<!\w)(?:лист\w*|вкладк\w*|sheet\w*)\s+{re.escape(book_key(sheet))}(?!\w)", folded
        ):
            explicit.append(sheet)
    explicit = list(dict.fromkeys(explicit))
    taken_keys = {book_key(sheet) for sheet in explicit}
    named = [
        sheet
        for sheet in sheets
        if sheet not in explicit
        # «Резерв_1» не входит в запрос листа «Резерв 1»: имя названо один раз.
        and book_key(sheet) not in taken_keys
        and len(book_key(sheet)) >= 3
        and re.search(rf"(?<!\w){re.escape(book_key(sheet))}(?!\w)", folded)
        # Имя листа, совпадающее с подписью строки, без слова «лист» неоднозначно: его
        # разбирает выбор «лист или подпись» (``graph._phrase_choices``).
        and (marked or (_sheet_like(sheet) and book_key(sheet) not in labels))
    ]
    if named or explicit:
        logger.info(
            "sheet filter by=name sheets=%d missing=%d", len(named) + len(explicit), len(absent)
        )
        return SheetFilter(frozenset([*named, *explicit]), missing=absent)
    if absent:
        logger.warning("sheet filter missing by=name count=%d", len(absent))
        return SheetFilter(missing=absent)
    # Слово сценария внутри подписи строки («план продаж») — подпись, а не лист: её закрываем.
    masked = folded
    for name in xlsx_names(question):
        masked = masked.replace(book_key(name), " ")
    for label in sorted((item for item in labels if len(item) >= 3), key=len, reverse=True):
        masked = re.sub(rf"(?<!\w){re.escape(label)}(?!\w)", " ", masked)
    asked = _concepts(_TOKEN.findall(masked))
    if not asked:
        return SheetFilter()
    words = _concept_words(_TOKEN.findall(masked))
    sheet_concepts = {sheet: set(_concepts(_tokens(sheet))) for sheet in sheets}
    present = set().union(*sheet_concepts.values())
    positive = [concept for concept, negated in asked.items() if not negated]
    negative = [concept for concept, negated in asked.items() if negated]
    missing_concepts = [c for c in positive if c not in present]
    absent = [words[c] for c in missing_concepts]
    positive = [concept for concept in positive if concept in present]
    picked = [
        sheet
        for sheet in sheets
        if not sheet_concepts[sheet] & set(negative)
        and (not positive or sheet_concepts[sheet] & set(positive))
    ]
    if not picked:
        # «не факт» при единственном листе факта: исключать нечего, остаются все листы.
        missing_concepts += negative
        absent += [words[c] for c in negative if words[c] not in absent]
        picked = sheets
    if absent:
        logger.info("sheet filter scenario absent words=%d", len(absent))
    if picked == sheets:
        logger.info("sheet filter skipped reason=no_sheet_to_select absent=%d", len(absent))
        return SheetFilter(absent=absent, absent_concepts=missing_concepts)
    logger.info("sheet filter by=scenario sheets=%d", len(picked))
    return SheetFilter(
        frozenset(picked),
        scenarios=[*positive, *[f"not_{c}" for c in negative]],
        absent=absent,
        absent_concepts=missing_concepts,
    )


def _concept_words(tokens: list[str]) -> dict[str, str]:
    """Слово вопроса, которое назвало понятие сценария (для текста ответа)."""
    found: dict[str, str] = {}
    for token in tokens:
        for concept, pattern in _SCENARIOS.items():
            if pattern.fullmatch(token):
                found.setdefault(concept, token)
    return found


_GENITIVE = {"fact": "факта", "plan": "плана", "forecast": "прогноза", "budget": "бюджета"}


def absent_note(found: SheetFilter) -> tuple[str, str]:
    """Строка ответа и gap, когда понятие сценария названо, а листа для него в книге нет."""
    named = ", ".join(_GENITIVE.get(c, c) for c in found.absent_concepts)
    words = ", ".join(found.absent)
    text = f"Листа {named} в книге нет, показываю строки без отбора по листу."
    return text, f"scenario_sheet_absent:{words}"


def _sheets_of_name(name: str, sheets: list[str], by_key: dict[str, str]) -> list[str]:
    """Листы каталога по названному имени: точное имя главнее (листы «Резерв 1» и «Резерв_1» —
    разные), иначе имя как ``book_key``."""
    exact = [sheet for sheet in sheets if sheet.strip().casefold() == name.strip().casefold()]
    if exact:
        return exact
    found = by_key.get(book_key(name))
    return [found] if found else []


def quoted_sheet_spans(question: str) -> list[tuple[str, int, int]]:
    """Явные имена листов и их позиции в переданном тексте."""
    return [
        (name.group(1), run.start(1) + name.start(1), run.start(1) + name.end(1))
        for run in _QUOTED_RUN.finditer(question)
        for name in _QUOTE_RE.finditer(run.group(1))
    ]


def quoted_sheets(question: str) -> list[str]:
    """Листы, названные в вопросе явно, без поиска по каталогу."""
    return [name.strip() for name, _, _ in quoted_sheet_spans(question)]


def without_sheet_names(question: str) -> str:
    """Вопрос без имён листов, названных явно: «2023» в «Факт_2023» не период."""
    return _QUOTED_RUN.sub(
        lambda run: _QUOTE_RE.sub(lambda quote: quote.group(0)[:1], run.group(0)), question
    )


def named_sheet_spans(question: str, sheets: Iterable[str]) -> list[tuple[int, int]]:
    """Координаты явно названных листов вместе с маркером «лист», для общего приоритета ссылок."""
    spans = []
    for sheet in sorted(set(sheets), key=lambda name: (-len(name), name)):
        words = _tokens(sheet)
        if not words:
            logger.info("sheet name without tokens length=%d", len(sheet))
            continue
        name = r"[\s_]+".join(re.escape(word) for word in words)
        pattern = (
            r"(?<!\w)(?:лист\w*|вкладк\w*|sheet\w*)\s*[«\"“]?\s*"
            + name + r"(?!\w)\s*[»\"”]?"
        )
        spans.extend(match.span() for match in re.finditer(pattern, question, re.IGNORECASE))
    return spans


def without_named_sheets(question: str, sheets: frozenset[str]) -> str:
    """Убирает явную ссылку, сохраняя похожие слова вне неё."""
    chars = list(question)
    for start, end in named_sheet_spans(question, sheets):
        chars[start:end] = " " * (end - start)
    return " ".join("".join(chars).split())


def only_sheets(catalog: list[dict[str, Any]], found: SheetFilter) -> list[dict[str, Any]]:
    """Строки каталога только с выбранных листов; нет фильтра — каталог как есть."""
    if not found.sheets:
        return catalog
    return [row for row in catalog if str(row.get("sheet") or "") in found.sheets]
