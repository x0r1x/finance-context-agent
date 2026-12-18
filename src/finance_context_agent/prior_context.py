"""Контекст прошлого хода на диалог и продолжение вопроса через него (docs/architecture.md §2).

В следующий ход переходит не текст, а структура: вопрос хода, его предметы, периоды, операции,
листы и подтверждённые значения с цитатами. Продолжение («а за 2027?», «а доля?», «а на листе
План?», «а ICR?») заменяет ровно ту часть, которую назвали, остальное берёт из контекста. «Что
заменено» решают те же разборы, что у вопроса целиком: периоды (``periods``), операции
(``operations``), листы (``sheets``), предмет (подписи показателей и строк).

Два вида записи, хранятся отдельно (``next_context``):
- ``confirmed``: ход ответил и прошёл проверку; в ней значения с цитатами;
- ``open``: ход не закончился подтверждённым ответом (меню, пауза, отказ, ошибка, ``gaps``);
  вопрос и разбор хранятся, чисел нет, значения из него не наследуются.

Контекст живёт в состоянии диалога (``thread_id``), поэтому второй человек с тем же файлом свой
контекст не видит. Чекпоинт без поля читается как «контекста нет».
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations
from typing import Any

from finance_context_agent.anchors import period_phrase_spans, period_phrases
from finance_context_agent.calculate import calculate
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import MAX_OPTIONS, Margins, decide_margin
from finance_context_agent.operations import (
    CANON_OPERATION,
    OP_DIFF,
    OP_RATIO,
    OP_SHARE,
    ROLE_BASE,
    ROLE_COMPARED,
    STEPPED_OPERATIONS,
    RolePlan,
    detect_operations,
    operand_hints,
    operation_mentions,
    operation_outcome,
    with_operation,
)
from finance_context_agent.parts import blank_spans, literals_calculation, operator_text
from finance_context_agent.periods import period_mentions, period_spans, resolve_subyear_periods
from finance_context_agent.reference_check import ReferenceCheck, confirm_reference
from finance_context_agent.routing import label_spans
from finance_context_agent.select import book_key
from finance_context_agent.sheets import quoted_sheets
from finance_context_agent.text_numbers import fold_decimal, observation_unit_text

logger = logging.getLogger(__name__)

CONFIRMED = "confirmed"
OPEN = "open"
# Подтверждённых значений в контексте не больше: остальное — ряд, а не операнды операции. Потолок
# по предметам и по периодам каждого, а не по числу ячеек подряд: иначе четвёртый предмет за
# несколько лет терялся целиком. Срезанное названо (``values_cut``): расчёт по неполным рядам
# не строится, ход идёт обычным путём.
MAX_SUBJECTS = 8
MAX_PERIODS = 12

SLOT_SUBJECT = "subject"
SLOT_PERIOD = "period"
SLOT_OPERATION = "operation"
SLOT_SHEET = "sheet"
# Год периода, достроенный из прошлого хода («за Q4», «в четвёртом»): период назван человеком
# не целиком, и недостающая часть — тоже слот из прошлого хода.
SLOT_PERIOD_YEAR = "period_year"

_VALUE_KEYS = (
    "row_key", "sheet", "section", "label", "period_id", "value", "value_status",
    "normalized_value", "scale_factor", "unit", "source", "timeline",
)
# «на листе План» без кавычек: одно слово или токен; в кавычках — ``sheets.quoted_sheets``.
_SHEET_PHRASE = re.compile(r"(?<!\w)на\s+листе\s+(?!«)([\w.\-]{2,40})", re.IGNORECASE)
_QUOTED_PHRASE = re.compile(
    r"(?<!\w)(?:на\s+)?(?:лист\w*|вкладк\w*|sheet)\s*[«\"“][^»\"”]{2,60}[»\"”]", re.I
)


def _identity(cell: dict[str, Any], job_id: str = "") -> tuple[str, str, str, str, str]:
    """Ячейка целиком: (книга, лист, строка, период, адрес). Без ``job_id`` в записи книга —
    текущая (``job_id`` аргумента): запись одной книги чужой не бывает."""
    source = cell.get("source") if isinstance(cell.get("source"), dict) else {}
    return (
        str(cell.get("job_id") or job_id),
        str(cell.get("sheet") or source.get("sheet") or ""),
        str(cell.get("row_key") or ""),
        str(cell.get("period_id") or ""),
        str(source.get("cell") or cell.get("cell") or ""),
    )


def _cited(item: dict[str, Any], ids: set[tuple[str, str, str, str, str]], job_id: str) -> bool:
    """Ячейка evidence текущей книги с собственной цитатой: книга, лист и адрес те же.
    Цитата без листа сверяется без него (лист из неё не узнать)."""
    book, sheet, *rest = _identity(item, job_id)
    if book != job_id or not all(rest):
        return False
    return (book, sheet, *rest) in ids or (book, "", *rest) in ids


def _sheets_of(question: str) -> list[str]:
    named = quoted_sheets(question)
    named += [m.group(1) for m in _SHEET_PHRASE.finditer(question)]
    return list(dict.fromkeys(named))


def periods_of(question: str, labels: Any = ()) -> list[str]:
    """Периоды вопроса: годы, кварталы, диапазоны (тексты как в вопросе), иначе фразы периода."""
    text = operator_text(question, labels)
    spans = [value for value, _start, _end in period_spans(book_key(text))]
    return spans or period_phrases(text)


def context_of(
    *,
    job_id: str,
    question: str,
    asked: str,
    plan: Any,
    steps: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    satisfactory: bool,
    labels: list[str],
) -> dict[str, Any]:
    """Контекст хода по тому, чем он закончился; пусто — хода для продолжения нет."""
    if not job_id or not question.strip():
        return {}
    subjects: list[dict[str, str]] = []
    read: set[str] = set()
    calculation: dict[str, Any] = {}
    calculated = False
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("kind") == "metric" and step.get("metric"):
            item = {"kind": "metric", "key": str(step["metric"])}
        elif step.get("kind") == "tool" and step.get("name") == "read_cells" and step.get("part"):
            item = {"kind": "row", "key": str(step["part"])}
            read.add(_norm(step["part"]))
        elif step.get("kind") == "tool" and step.get("name") == "calculate":
            # Операция над значениями прошлого хода несёт его предметы (``ValuesAnswer``).
            calculation = step.get("calculation") or calculation
            calculated = True
            for carried in step.get("subjects") or []:
                if isinstance(carried, dict) and carried not in subjects:
                    subjects.append(carried)
            continue
        else:
            continue
        if item not in subjects:
            subjects.append(item)
    operations = list(getattr(plan, "operations", None) or [])
    ids = {_identity(item, job_id) for item in citations if isinstance(item, dict)}
    own = [item for item in evidence if isinstance(item, dict) and _cited(item, ids, job_id)]
    foreign = sum(
        1 for i in evidence if isinstance(i, dict) and _identity(i, job_id)[0] != job_id
    )
    if foreign:
        logger.info("prior context values skipped reason=other_book count=%d", foreign)
    if calculation:
        read = set()  # Все ячейки расчёта — его операнды.
    values, cut = _capped(_asked(
        [{key: item[key] for key in _VALUE_KEYS if key in item} for item in own], read,
    ))
    if satisfactory and not (values or subjects):
        # Разговорный ход («Привет»): продолжать его нечем, контекст прошлых ходов он не трогает.
        return {}
    confirmed = satisfactory
    resolved_periods = _confirmed_read_periods(steps, values) if confirmed and not cut else []
    return {
        "job_id": job_id,
        "status": CONFIRMED if confirmed else OPEN,
        "question": question,
        # Вопрос так, как его написал человек: по нему видно, что прошлый ход был последним.
        "asked": asked,
        "subjects": subjects,
        "periods": periods_of(question, labels),
        **({"resolved_periods": resolved_periods} if resolved_periods else {}),
        "operations": operations,
        "sheets": _sheets_of(question),
        "labels": list(labels),
        "values": values if confirmed else [],
        "values_cut": bool(cut and confirmed),
        **({"calculation": calculation} if calculation else {}),
        **({"calculated": True} if calculated else {}),
    }


def _confirmed_read_periods(
    steps: list[dict[str, Any]], values: list[dict[str, Any]],
) -> list[str]:
    """Область одиночного чтения; победитель агрегата не заменяет диапазон вопроса."""
    reads = [
        step for step in steps if isinstance(step, dict) and step.get("kind") == "tool"
        and step.get("name") in {"read_cells", "calculate"}
    ]
    if len(reads) != 1 or reads[0]["name"] != "read_cells":
        return []
    scope = reads[0].get("resolved_scope")
    if not isinstance(scope, dict) or not scope.get("row_key"):
        return []
    requested = scope.get("periods")
    if not isinstance(requested, list) or not all(isinstance(p, str) and p for p in requested):
        logger.warning("prior period scope rejected reason=invalid_scope")
        return []
    observed = {
        str(item.get("period_id") or "") for item in values
        if item.get("row_key") == scope["row_key"]
    }
    if not observed or observed != set(requested):
        logger.info("prior period scope skipped reason=unproven_scope")
        return []
    logger.info("prior period keys saved count=%d source=cited_rows", len(observed))
    return list(dict.fromkeys(requested))


def _asked(values: list[dict[str, Any]], read: set[str]) -> list[dict[str, Any]]:
    """Одна запись на ячейку. Ячейки, показанные рядом со спрошенными строками (входы показателя),
    не хранятся: они доказательство ответа, а не операнды следующего вопроса."""
    def asked(item: dict[str, Any]) -> bool:
        return bool({_norm(item.get("label")), _norm(item.get("row_key"))} & read)

    found: dict[tuple[str, str], dict[str, Any]] = {}
    for index, item in enumerate(values):
        key = (str(item.get("row_key") or index), str(item.get("period_id") or ""))
        if key not in found or asked(item):
            found[key] = item
    kept = [item for item in found.values() if asked(item)] or list(found.values())
    if len(kept) < len(found):
        logger.info(
            "prior context values dropped reason=not_asked count=%d", len(found) - len(kept)
        )
    return kept


def _capped(values: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Значения не больше ``MAX_SUBJECTS`` предметов по ``MAX_PERIODS`` периодов каждого; срезанное
    считается и называется в логе (без подписей)."""
    per: dict[tuple[str, str, str, str], int] = {}
    kept: list[dict[str, Any]] = []
    for item in values:
        ident = _identity_of(item)
        if ident not in per and len(per) >= MAX_SUBJECTS:
            continue
        per[ident] = per.get(ident, 0) + 1
        if per[ident] <= MAX_PERIODS:
            kept.append(item)
    if len(kept) < len(values):
        logger.warning(
            "prior context values cut subjects=%d cells=%d kept=%d",
            len({_identity_of(v) for v in values}),
            len(values),
            len(kept),
        )
    return kept, len(kept) < len(values)


def next_context(old: Any, built: dict[str, Any]) -> dict[str, Any]:
    """Контекст после хода: подтверждённый заменяет подтверждённый и закрывает открытый.

    Открытый ход подтверждённый результат прошлого не стирает; новый открытый (меню другого
    предмета) заменяет прежний открытый. Другая книга: чужой контекст отбрасывается. Ход без
    результата (``built`` пуст, разговорный) базу не перекрывает, но стареет её: ``idle`` растёт,
    и база, которой уже больше ``max_idle`` таких ходов, не берётся (``base_context``).
    """
    current = old if isinstance(old, dict) else {}
    if not built:
        aged: dict[str, Any] = {}
        for status in (CONFIRMED, OPEN):
            item = current.get(status)
            if isinstance(item, dict):
                aged[status] = {**item, "idle": int(item.get("idle") or 0) + 1}
        logger.info("prior context kept reason=empty")
        return aged
    job_id = built["job_id"]
    kept: dict[str, Any] = {}
    for status in (CONFIRMED, OPEN):
        item = current.get(status)
        if isinstance(item, dict) and item.get("job_id") == job_id:
            kept[status] = item
        elif item:
            logger.info("prior context dropped reason=other_book")
    built = {**built, "idle": 0}
    if built["status"] == CONFIRMED:
        previous = kept.get(CONFIRMED, {})
        # Только два соседних подтверждённых хода с одной ячейкой каждый, а не
        # подбор данных из старых вопросов. Меню и незавершённый ход обрывают пару.
        old_values = previous.get("values") or []
        new_values = built.get("values") or []
        if (
            OPEN not in kept and not previous.get("idle")
            and not previous.get("operations") and not built.get("operations")
            and len(old_values) == len(new_values) == 1
            and not previous.get("values_cut") and not built.get("values_cut")
            and old_values[0].get("row_key") != new_values[0].get("row_key")
            and old_values[0].get("period_id") == new_values[0].get("period_id")
        ):
            built["previous_value"] = old_values[0]
        result = {CONFIRMED: built}
    else:
        result = {**({CONFIRMED: kept[CONFIRMED]} if CONFIRMED in kept else {}), OPEN: built}
    logger.info(
        "prior context saved book=%s parts=%d status=%s",
        job_id,
        len(built["subjects"]),
        built["status"],
    )
    return result


def base_context(raw: Any, job_id: str, max_idle: int = 1) -> dict[str, Any] | None:
    """База продолжения: самая свежая запись, открытая или подтверждённая (одна на «продолжает
    ли» и на достройку). ``max_idle`` — сколько ходов без результата (приветствие) база терпит;
    граф передаёт ``Settings.prior_turns`` (глубина прошлых ходов, которые вообще читаются).
    """
    if not isinstance(raw, dict) or not raw:
        return None
    for status in (OPEN, CONFIRMED):
        item = raw.get(status)
        if not isinstance(item, dict) or not item.get("question"):
            continue
        if item.get("job_id") != job_id:
            logger.info("prior context dropped reason=other_book")
            return None
        if int(item.get("idle") or 0) > max_idle:
            logger.info("prior context dropped reason=stale idle=%d", int(item["idle"]))
            return None
        return item
    return None


def context_prior(ctx: dict[str, Any]) -> dict[str, str]:
    """Запись прошлого хода для вопроса «продолжает ли» и текста роутера: из той же базы."""
    subjects = [item for item in ctx.get("subjects") or [] if isinstance(item, dict)]
    first = subjects[0] if subjects else {}
    kind = "metric" if first.get("kind") == "metric" else "row" if first else ""
    return {
        "job_id": str(ctx.get("job_id") or ""),
        "question": str(ctx.get("question") or ""),
        "kind": kind,
        "metric": str(first.get("key") or "") if kind == "metric" else "",
        "row": str(first.get("key") or "") if kind == "row" else "",
    }


# Служебные слова продолжения: само по себе такое слово предмета не называет. Закрытый список,
# одно место; всё остальное, что осталось в вопросе после периода, операции и листа, — возможный
# предмет («базовая», «по ICR»), и вопрос идёт к роутеру как есть, а не подменяется контекстом.
_FUNCTION_WORDS = frozenset(
    "а и в во за на по с со до от же ли то как что а также ещё еще теперь тогда".split()
)
# Слова единицы периода: после вычеркивания периода они сами предмета не называют.
_UNIT_WORDS = frozenset("год году года г".split())
_SAME_PERIOD = re.compile(
    r"(?<!\w)(?:за\s+тот\s+же\s+(?P<acc>год|период)|в\s+том\s+же\s+(?P<loc>году|периоде))(?!\w)",
    re.IGNORECASE,
)
_PERIOD_WORD = re.compile(
    r"(?<!\w)(?:январ|феврал|март|апрел|ма[йяе]|июн|июл|август|сентябр|октябр|ноябр|декабр"
    r"|месяц|квартал|полугод|прошл|предыдущ|следующ|текущ|последн|этот|эт[оо]м)\w*"
    r"|(?<!\w)(?:год|году|года)(?!\w)",
    re.IGNORECASE,
)


def names_other_subject(question: str, labels: Any) -> bool:
    """После вычеркивания периода, операции и листа в вопросе остались слова кроме служебных."""
    folded = book_key(operator_text(question, labels))
    spans = [(start, end) for _value, start, end in period_spans(folded)]
    spans += [(m.start(), m.end()) for m in _QUOTED_PHRASE.finditer(folded)]
    spans += [(m.start(), m.end()) for m in _SHEET_PHRASE.finditer(folded)]
    spans += [(m.start, m.end) for m in operation_mentions(folded)]
    spans += [(m.start(), m.end()) for m in _YEARLESS.finditer(folded)]
    for phrase in period_phrases(folded):
        at = folded.find(phrase)
        if at >= 0:
            spans.append((at, at + len(phrase)))
    rest = blank_spans(folded, spans)
    return any(
        word not in _FUNCTION_WORDS and word not in _UNIT_WORDS for word in re.findall(r"\w+", rest)
    )


# Порядковое числительное продолжения: основа слова → номер. Закрытый список, одно место.
_ORDINALS = {"перв": 1, "втор": 2, "трет": 3, "четв": 4}
_ORDINAL_WORD = re.compile(r"(перв|втор|трет|четв)\w*")
_QUARTER_NOUN = re.compile(r"квартал\w*")
_HALF_NOUN = re.compile(r"полугод\w*")
_YEAR_NOUN = re.compile(r"(?:год\w*|г)")
_MONTH_NOUN = re.compile(r"месяц\w*")
_PERIOD_PREPOSITIONS = r"(?:за|в|на|по|с|со|до|для|from|for|in)"
_GONE = "\x00"


def _bare_ordinal(question: str) -> tuple[int, str] | None:
    """Вопрос состоит только из порядкового числительного и слова единицы:
    ``(номер, единица)``, единица ``quarter``/``half``/``year``/``month``/пусто. Иное — ``None``.

    «Год» с порядковым — не голое порядковое квартала: это «четвёртый год» (фраза периода), единица
    ``year`` возвращается, чтобы вызывающий оставил её обычному разбору периодов.
    """
    words = [w for w in re.findall(r"\w+", book_key(question)) if w not in _FUNCTION_WORDS]
    number, unit = 0, ""
    for word in words:
        found = _ORDINAL_WORD.fullmatch(word)
        if found and not number:
            number = _ORDINALS[found.group(1)]
            continue
        noun = next(
            (
                name
                for name, pattern in (
                    ("quarter", _QUARTER_NOUN),
                    ("half", _HALF_NOUN),
                    ("year", _YEAR_NOUN),
                    ("month", _MONTH_NOUN),
                )
                if pattern.fullmatch(word)
            ),
            "",
        )
        if not noun or unit:
            return None
        unit = noun
    return (number, unit) if number else None


def _granularities(periods: list[str], unit: str) -> set[tuple[str, int]]:
    """Гранулярности и годы прошлого хода: ``{(quarter|half, год)}``; несколько периодов разных
    годов или видов дают несколько элементов (тогда порядковое неоднозначно).

    Формы записи («Q2'25», «2Q25», «2025-Q2») читает тот же нормализатор, что у вопроса
    (``periods.period_mentions``). ``unit`` — слово в вопросе («в четвёртом квартале»): если оно
    есть, оно и решает единицу, год берётся из прошлого периода любой гранулярности.
    """
    found: set[tuple[str, int]] = set()
    for text in periods:
        folded = book_key(text)
        seen = [m for m in period_mentions(folded) if m.kind in ("quarter", "half")]
        for mention in seen:
            if unit in ("", mention.kind):
                found.add((mention.kind, int(mention.key[:4])))
        year = re.fullmatch(r"(\d{4})", folded)
        if not seen and year and unit in ("quarter", "half"):
            found.add((unit, int(year.group(1))))
    return found


def _ordinal_continuation(
    ctx: dict[str, Any], question: str, names: dict[str, str] | None = None
) -> Continuation | None:
    """«а в четвёртом?»: порядковое заменяет номер периода той же гранулярности, что у
    прошлого хода (квартал того же года, полугодие того же года). Гранулярность не определить,
    лет или видов периода в прошлом ходе несколько, месяц, номер вне полугодия — уточнение,
    не догадка. «Год» с порядковым («четвёртый год») — фраза периода, её разбирает обычный путь."""
    ordinal = _bare_ordinal(question)
    if ordinal is None or ordinal[1] == "year":
        return None
    number, unit = ordinal
    previous = [str(p) for p in ctx.get("periods") or []]
    found = _granularities(previous, unit) if unit != "month" else set()
    if len(found) != 1 or (next(iter(found))[0] == "half" and number > 2):
        logger.info("prior context ambiguous reason=ordinal_granularity found=%d", len(found))
        asked = ", ".join(previous) or "не назван"
        return Continuation(
            clarify=(
                f"Порядковое число без однозначной единицы: в прошлом вопросе период — {asked}. "
                "Это квартал, полугодие, месяц или год, и какого года? Назовите период, "
                "например «за 4 квартал 2026»."
            ),
            replaced=[SLOT_PERIOD],
            gaps=["period_form_unrecognized"],
        )
    kind, year = next(iter(found))
    period = f"{'q' if kind == 'quarter' else 'h'}{number} {year}"
    logger.info("prior context replaced slot=%s via=ordinal", SLOT_PERIOD)
    # Названа только доля года: год, операция, лист и предмет — из прошлого хода.
    taken = {
        SLOT_PERIOD_YEAR: [str(year)],
        **_carried_slots(ctx, names, period=False, operation=True, sheet=True, subject=True),
    }
    logger.info("prior context carried slots=%s", ",".join(taken))
    return Continuation(
        with_period(str(ctx.get("question") or ""), [period]),
        [SLOT_PERIOD],
        labels=list(ctx.get("labels") or []),
        carried=taken,
    )


def _period_cuts(question: str) -> list[tuple[int, int]]:
    """Отрезки периода в вопросе: годы, кварталы, диапазоны и слова («первый год»); слитые."""
    spans = [(start, end) for _value, start, end in period_spans(question)]
    spans += period_phrase_spans(question)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def with_period(question: str, periods: list[str]) -> str:
    """Вопрос с новым периодом: прежние периоды и их предлоги вычеркнуты, новый назван один раз.

    Предмет и остальные слова остаются, период собирается заново («… за 2017»): ни «за» без
    периода, ни «за и за» не остаётся. Вычёркиваются и относительные периоды («за первый год»):
    период заменяется целиком. Периоды разбирает тот же ``periods.period_spans``.
    """
    text = question
    for start, end in reversed(_period_cuts(question)):
        text = text[:start] + _GONE + text[end:]
    unit = r"(?:\s+(?:год\w*|г\.?))?"
    link = r"(?:\s*(?:,|и|или|по|до|–|-)?\s*" + _GONE + r")*"
    text = re.sub(
        rf"(?:{_PERIOD_PREPOSITIONS}\s+)?{_GONE}{unit}{link}{unit}", " ", text, flags=re.I
    )
    text = " ".join(text.replace(_GONE, " ").split()).rstrip(" ?!.,")
    if not periods:
        return text
    return f"{text} за {' и '.join(periods)}".strip()


@dataclass(frozen=True)
class ScopedReference:
    label: str
    question: str
    periods: tuple[str, ...] = ()
    gap: str = ""


@dataclass
class Continuation:
    """Исход продолжения: новый вопрос хода, уточнение человеку или ответ над значениями."""

    question: str = ""
    replaced: list[str] = field(default_factory=list)
    clarify: str = ""
    labels: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    # Ответ операции над подтверждёнными значениями (``ValuesAnswer``): вопрос роутеру не нужен.
    answer: Any = None
    # Слоты, взятые из прошлого хода, а не из вопроса: слот → значения. Ответ называет каждый
    # (``carried_note``): ложное «продолжает» CLM иначе портило бы ответ молча.
    carried: dict[str, list[str]] = field(default_factory=dict)
    reference_periods: tuple[str, ...] = ()
    reference_operation: str = ""
    # Прошлый расчёт показывал формулу файла: повтор показывает её же для нового периода.
    with_formula: bool = False
    scoped_references: tuple[ScopedReference, ...] = ()


_CARRIED_WORDS = {
    SLOT_SUBJECT: "Предмет взят",
    SLOT_PERIOD: "Период взят",
    SLOT_PERIOD_YEAR: "Год периода взят",
    SLOT_OPERATION: "Операция взята",
    SLOT_SHEET: "Лист взят",
}
_QUOTED_SLOTS = (SLOT_SHEET, SLOT_SUBJECT)


def carried_note(carried: dict[str, list[str]]) -> str:
    """Строки ответа о слотах из прошлого хода: «Период взят из прошлого вопроса: …» по слоту."""
    lines = []
    for slot, values in carried.items():
        words = _CARRIED_WORDS.get(slot)
        if words is None or not values:
            logger.warning("prior context carried note skipped slot=%s", slot)
            continue
        shown = ", ".join(f"«{item}»" if slot in _QUOTED_SLOTS else item for item in values)
        lines.append(f"{words} из прошлого вопроса: {shown}.")
    return "\n".join(lines)


def _carried_slots(
    ctx: dict[str, Any],
    names: dict[str, str] | None,
    *,
    period: bool,
    operation: bool,
    sheet: bool,
    subject: bool,
) -> dict[str, list[str]]:
    """Слоты, которых нет в вопросе человека и которые взяты из контекста (значения как в нём)."""
    found: dict[str, list[str]] = {}
    if subject:
        keys = [
            str(item.get("key")) for item in ctx.get("subjects") or [] if isinstance(item, dict)
        ]
        found[SLOT_SUBJECT] = [(names or {}).get(key, key) for key in keys]
        fallback = sum(1 for key in keys if key not in names) if names is not None else 0
        if fallback:
            # Подписи предмета в справочнике нет: ответу достаётся ключ записи прошлого хода.
            logger.info("prior context carried label_fallback slot=%s count=%d",
                        SLOT_SUBJECT, fallback)
    if period:
        found[SLOT_PERIOD] = [str(p) for p in ctx.get("periods") or []]
    if operation:
        found[SLOT_OPERATION] = [
            CANON_OPERATION.get(str(kind), str(kind)) for kind in ctx.get("operations") or []
        ]
    if sheet:
        found[SLOT_SHEET] = [str(item) for item in ctx.get("sheets") or []]
    return {slot: values for slot, values in found.items() if values}


def _with_sheets(question: str, sheets: list[str]) -> str:
    """Вопрос с названными листами вместо прежних: «на листе «A» и листе «B»»."""
    text = _QUOTED_PHRASE.sub(" ", question)
    text = _SHEET_PHRASE.sub(" ", text)
    named = " и листе ".join(f"«{sheet}»" for sheet in sheets)
    return f"{' '.join(text.split())} на листе {named}"


# «Q2», «2 кв», «H1» без года: период разбор периодов не принял (год нужен), но предметом он
# не бывает. Год берётся из прошлого хода.
_YEARLESS = re.compile(
    r"(?<![\w.'’/-])(?:(?P<qa>q)(?P<qn>[1-4])|(?P<qb>[1-4])\s*-?\s*(?:кв(?:артал\w*|\.)?)"
    r"|(?P<ha>h)(?P<hn>[12])|(?P<hb>[12])\s*-?\s*(?:п/г|пг|полугод\w*))(?![\w/'’])",
    re.IGNORECASE,
)


def _yearless(question: str, labels: Any) -> list[tuple[str, int, int]]:
    """Квартал и полугодие без года в вопросе: ``(вид, номер, ...)`` — в порядке текста."""
    folded = book_key(operator_text(question, labels))
    for _value, start, end in period_spans(folded):
        folded = folded[:start] + " " * (end - start) + folded[end:]
    found: list[tuple[str, int, int]] = []
    for match in _YEARLESS.finditer(folded):
        quarter = match.group("qn") or match.group("qb")
        number = int(quarter or match.group("hn") or match.group("hb"))
        found.append(("q" if quarter else "h", number, match.start()))
    return found


_ORDINAL_PERIOD = re.compile(r"(?<!\w)(перв|втор|трет|четв)\w*\s+(квартал\w*|полугод\w*)")


def _ordinal_periods(question: str, labels: Any) -> list[tuple[str, int]]:
    """Порядковый квартал или полугодие без года («в третьем квартале»): ``(q|h, номер)``."""
    found: list[tuple[str, int]] = []
    for match in _ORDINAL_PERIOD.finditer(book_key(operator_text(question, labels))):
        number = _ORDINALS[match.group(1)]
        kind = "q" if match.group(2).startswith("квартал") else "h"
        if kind == "h" and number > 2:
            logger.info("prior context ordinal period skipped reason=half_out_of_range")
            continue
        found.append((kind, number))
    return found


def _years_of_periods(periods: list[str]) -> set[str]:
    """Годы прошлых периодов: год, квартал или полугодие любой формы записи."""
    years: set[str] = set()
    for text in periods:
        folded = book_key(text)
        mentions = [m for m in period_mentions(folded) if m.kind in ("quarter", "half", "year")]
        years |= {m.key[:4] for m in mentions}
        years |= set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", folded)) if not mentions else set()
    return years


def _clarify_period(*, no_year: bool) -> Continuation:
    if no_year:
        logger.warning("prior context ambiguous reason=quarter_without_year")
    else:
        logger.warning("prior context ambiguous reason=period_form_unrecognized")
    return Continuation(
        clarify=(
            "Не понял период в этом вопросе: назовите его годом, кварталом или диапазоном "
            "(например, «за 2027» или «за Q3 2026»)."
        ),
        replaced=[SLOT_PERIOD],
        gaps=["period_form_unrecognized"],
    )



@dataclass(frozen=True)
class ReferenceChoice:
    """Решение по слотам, без переписывания текста запроса."""

    status: str
    periods: tuple[str, ...] = ()
    operation: str = ""
    operands: tuple[int, ...] = ()
    candidates: tuple[str, ...] = ()
    checks: tuple[ReferenceCheck, ...] = ()


def _reference_periods(ctx: dict[str, Any]) -> tuple[str, ...]:
    if ctx.get("status") != CONFIRMED:
        return ()
    # Старые чекпоинты не хранят ключи оси; их прежнее чтение оставляем.
    stored = ctx.get("resolved_periods") or ctx.get("periods") or []
    return tuple(dict.fromkeys(str(p) for p in stored if p))


def _reference_values(ctx: dict[str, Any]) -> list[Any]:
    if ctx.get("status") != CONFIRMED:
        return []
    if "observations" in ctx:
        return list(ctx["observations"] or [])
    values = list(ctx.get("values") or [])
    previous = ctx.get("previous_value")
    if len(values) == 1 and isinstance(previous, dict):
        return [previous, *values]
    return values


def _reference_pairs(ctx: dict[str, Any]) -> dict[str, tuple[int, int]]:
    values = _reference_values(ctx)
    if ctx.get("values_cut"):
        return {}
    indices = [
        i for i, item in enumerate(values)
        if isinstance(item, dict)
        and item.get("value_status") in {"cached", "zero_explicit"}
        and item.get("period_id")
        and fold_decimal(item.get("value")) is not None
    ]
    pairs = {
        f"v{i}_{j}": (i, j)
        for i, j in combinations(indices, 2)
        if values[i]["period_id"] == values[j]["period_id"]
        and _identity_of(values[i]) != _identity_of(values[j])
    }
    return pairs if len(pairs) <= MAX_OPTIONS - 2 else {}


def _describe_reference_value(item: dict[str, Any]) -> str:
    location = " / ".join(
        str(item[key]) for key in ("label", "sheet", "section", "period_id") if item.get(key)
    )
    unit = observation_unit_text(item)
    return f"{location} = {item['value']} {unit}".rstrip()


def _elliptic_quarter(phrase: str, previous: tuple[str, ...]) -> tuple[str, ...] | None:
    """A temporal ordinal without its noun cannot license carrying the old slot."""
    previous = tuple(value.upper().replace("-Q", "Q") for value in previous)
    if not previous or not all(re.fullmatch(r"\d{4}Q[1-4]", value) for value in previous):
        return None
    words = list(re.finditer(r"\w+", phrase.casefold()))
    candidates = [
        (word, ordinal)
        for before, word in zip(words, words[1:], strict=False)
        if re.fullmatch(_PERIOD_PREPOSITIONS, before[0])
        and not phrase[before.end():word.start()].strip()
        and (ordinal := _ORDINAL_WORD.fullmatch(word[0]))
    ]
    if not candidates:
        return None
    years = _years_of_periods(list(previous))
    word, ordinal = candidates[0]
    tail = phrase[word.end():].lstrip()
    if len(candidates) != 1 or len(years) != 1 or (tail and tail[0] not in ",.;?!"):
        # An adjoining noun or modifier could make the ordinal refer to something else.
        logger.info("prior context period ambiguous reason=unbound_temporal_ordinal")
        return ()
    logger.info("prior context period resolved via=elliptic_quarter")
    return (f"{next(iter(years))}Q{_ORDINALS[ordinal[1]]}",)


def reference_period_targets(
    question: str, labels: Any, previous: tuple[str, ...],
    calendar_year: str, axis: tuple[str, ...], crosscheck: bool,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]:
    """An explicit period wins. A bare subyear phrase has possible years, not a fixed one."""
    phrase = operator_text(question, labels)
    formal = resolve_subyear_periods(phrase, previous)
    if crosscheck and formal is None and not period_spans(phrase):
        ordinal = _elliptic_quarter(phrase, previous)
        if ordinal is not None:
            return ordinal, previous, (), not ordinal
    if not crosscheck:
        return formal or tuple(periods_of(question, labels)), previous, (), formal == ()
    bare = resolve_subyear_periods(phrase) == () and not period_spans(phrase)
    if not bare and formal == ():
        return (), previous, (), True
    explicit = () if bare else formal or tuple(periods_of(question, labels))
    old_years = _years_of_periods(list(previous))
    targets = (formal or ()) if bare else previous
    calendar: tuple[str, ...] = ()
    if calendar_year and calendar_year not in old_years:
        proposed = (
            resolve_subyear_periods(phrase, (calendar_year,)) or ()
            if bare else (calendar_year,)
        )
        if proposed and set(proposed) <= set(axis):
            calendar = proposed
    return explicit, targets, calendar, False


@dataclass(frozen=True)
class ReferenceDemand:
    """Slots which could actually consume prior evidence, not just a related turn."""

    period: bool = False
    operands: bool = False

    def __bool__(self) -> bool:
        return self.period or self.operands


# Case endings only: derived adjectives («годовая», «квартальная») describe a subject,
# not a missing time argument. The calendar grammar still handles formal month/quarter names.
_TEMPORAL_NOUN = re.compile(
    r"(?<!\w)(?:(?:год|период|квартал|месяц)(?:а|у|ом|ем|е|ы|и|ов|ев|ам|ами|ах)?"
    r"|полугоди[еяю]|полугодием)(?!\w)",
    re.IGNORECASE,
)
_NEGATED_PERIOD_PREFIX = re.compile(
    rf"(?<!\w)(?:не(?:\s+{_PERIOD_PREPOSITIONS})?|без)\s+(?:[«\"]\s*)?$",
    re.IGNORECASE,
)
# Relative scope can omit the noun altogether. A demonstrative followed by a named object
# is not this construction: the span has to end at the clause boundary.
_DEICTIC_TIME = re.compile(
    r"(?<!\w)(?:за|в)\s+(?:(?:эт|т)(?:от|ом|о|у))(?:\s+же)?(?=\W*\Z|\s*[,.;!?])",
    re.IGNORECASE,
)
# When temporal scope falls directly under clause-initial negation, do not allow an
# implicit carry. An intervening request verb is possible; this can require clarification
# even for a polite negative question, rather than presume it answers for the old period.
_SCOPED_TEMPORAL_NEGATION = re.compile(
    rf"(?<!\w)(?:не(?:\s+\w+)?\s+{_PERIOD_PREPOSITIONS}(?:\s+\w+){{0,2}}"
    r"|без(?:\s+\w+)?)\s*$",
    re.IGNORECASE,
)


def reference_period_polarity(
    question: str, labels: Any = (),
) -> tuple[bool, list[tuple[int, int]]]:
    """Recognize direct negative scope; a different, positive explicit period still wins."""
    phrase = operator_text(question, labels)
    named = period_spans(phrase)
    spans = [(start, end) for _, start, end in named] or [
        match.span() for pattern in (_TEMPORAL_NOUN, _DEICTIC_TIME)
        for match in pattern.finditer(phrase)
    ]
    negative = []
    for start, end in spans:
        left = phrase[:start]
        prefix = _NEGATED_PERIOD_PREFIX.search(left)
        if prefix is None and not named:
            prefix = _SCOPED_TEMPORAL_NEGATION.search(left)
        if prefix:
            negative.append((prefix.start(), end))
    return bool(spans) and len(negative) == len(spans), negative



def reference_demand(
    ctx: dict[str, Any], question: str, labels: Any = (), *, operation_hint: str = "",
    current_operands: int = 0,
) -> ReferenceDemand:
    if ctx.get("status") != CONFIRMED:
        return ReferenceDemand()
    text = operator_text(question, labels)
    formal = resolve_subyear_periods(text)
    explicit = formal or periods_of(question, labels)
    period = not explicit and bool(
        _reference_periods(ctx) and (
            formal == () or period_phrase_spans(text) or _TEMPORAL_NOUN.search(text)
            or _DEICTIC_TIME.search(text)
            or _elliptic_quarter(text, _reference_periods(ctx)) is not None
        )
    )
    pairs = _reference_pairs(ctx)
    if not pairs:
        return ReferenceDemand(period=period)
    obs = _reference_values(ctx)
    indexes = sorted({i for pair in pairs.values() for i in pair})
    values = [obs[i] for i in indexes]
    known = _named_operand_count(question, values)
    ordinal_refs = {
        _ORDINALS[match.group(1)]
        for word in re.findall(r"\w+", book_key(text))
        if (match := _ORDINAL_WORD.fullmatch(word))
    }
    # Ordinals in an unresolved temporal window are not ordinal operands.
    positional = not period and len(ordinal_refs) >= 2
    arithmetic = bool(
        (set(detect_operations(text)) & {OP_RATIO, OP_SHARE, OP_DIFF})
        or operation_hint in {OP_RATIO, OP_SHARE, OP_DIFF}
        or followup_calculation(question)
    )
    # Current-book matches can be entirely new: absence from old values is not absence
    # from the current question. Do not send a complete pair on a detour through history.
    operands = max(known, current_operands) < 2 and (positional or arithmetic)
    return ReferenceDemand(
        period=period or bool(operands and not explicit and _reference_periods(ctx)),
        operands=operands,
    )


def reference_menu(
    ctx: dict[str, Any], question: str, labels: Any = (), *, enabled: bool = True,
    crosscheck: bool = False, calendar_year: str = "", axis: tuple[str, ...] = (),
    demand: ReferenceDemand | None = None,
) -> dict[str, tuple[str, dict[str, str]]]:
    """Build independent semantic slots only where there is an actual decision."""
    periods = _reference_periods(ctx)
    pairs = _reference_pairs(ctx)
    observations = _reference_values(ctx)
    explicit, targets, calendar, invalid = reference_period_targets(
        question, labels, periods, calendar_year, axis, crosscheck,
    )
    unresolved_period = not explicit and not invalid and (demand is None or demand.period)
    if demand is not None and not demand.operands:
        pairs = {}
    calendar_choice = {
        "calendar": "текущий календарный год по часам сервера: " + ", ".join(calendar),
    } if calendar else {}
    menu: dict[str, tuple[str, dict[str, str]]] = {}
    if unresolved_period and len(periods) == 1 and targets:
        prompt = (
            f"В вопросе назван период или момент времени, отличный от {periods[0]}? "
            "Отсылка к тому же периоду или отсутствие даты не называют другой период."
        )
        if crosscheck:
            prompt = (
                f"Какой период просят в этом продолжении? Подтверждённый: {periods[0]}; "
                f"период с тем же годом: {', '.join(targets)}. Не подменяйте текущий год старым."
            )
        menu["different_period"] = (
            prompt,
            {
                **calendar_choice,
                "yes": "да: назван другой период или момент",
                "no": "нет: другой период не назван",
            },
        )
    if len(pairs) == 1:
        left, right = next(iter(pairs.values()))
        menu["outside_pair"] = (
            "Назван ли предмет, которого нет среди двух подтверждённых значений: "
            f"{_describe_reference_value(observations[left])}; "
            f"{_describe_reference_value(observations[right])}?",
            {
                "yes": "да: назван другой предмет, которого нет в паре",
                "no": "нет: другой предмет не назван",
            },
        )
    if not enabled:
        return menu
    if demand is None or demand.operands:
        menu["operation"] = (
            "Какую операцию просят над уже подтверждёнными значениями диалога?",
            {
                **{kind: CANON_OPERATION[kind] for kind in sorted(STEPPED_OPERATIONS)},
                "none": "не просят операции именно над прошлыми значениями",
                "outside_context": "для операции запрошен предмет вне подтверждённого контекста",
            },
        )
    if unresolved_period and not (len(periods) == 1 and targets):
        choices = {
            **calendar_choice,
            "relative_or_missing": "календарный период, отсчитываемый от текущей даты",
            "outside_context": "назван другой период вне подтверждённого контекста",
            "unmentioned": "не просит никакого периода",
        }
        if len(targets) <= MAX_OPTIONS - len(choices) - 1:
            choices.update({f"p{i}": value for i, value in enumerate(targets)})
            if len(targets) > 1:
                choices["all"] = "явно просит все подтверждённые периоды: " + ", ".join(targets)
        menu["period"] = (
            "К какому периоду относится вопрос? Не выбирай прошлый период, если его не просят.",
            choices,
        )
    if len(pairs) > 1:
        descriptions = {
            i: _describe_reference_value(observations[i])
            for i in {index for pair in pairs.values() for index in pair}
        }
        menu["operands"] = (
            "Какие подтверждённые значения являются операндами? "
            "Порядок не важен: не заменяй отсутствующий предмет похожим.",
            {
                **{key: f"{descriptions[i]}; {descriptions[j]}" for key, (i, j) in pairs.items()},
                "none": "не просят пару или непонятно, какие значения имеют в виду",
                "outside_context": "хотя бы один запрошенный предмет новый или не подтверждён",
            },
        )
    return menu


async def resolve_reference(
    ranker: Any, ctx: dict[str, Any], question: str, margins: Margins, labels: Any = (), *,
    enabled: bool = True, crosscheck: bool = False, calendar_year: str = "",
    axis: tuple[str, ...] = (), demand: ReferenceDemand | None = None,
) -> ReferenceChoice:
    previous = _reference_periods(ctx)
    explicit, targets, calendar, invalid = reference_period_targets(
        question, labels, previous, calendar_year, axis, crosscheck,
    )
    candidates = tuple(dict.fromkeys((*previous, *targets, *calendar)))
    if invalid:
        return ReferenceChoice("ambiguous", candidates=candidates)
    menu = reference_menu(
        ctx, question, labels, enabled=enabled, crosscheck=crosscheck,
        calendar_year=calendar_year, axis=axis, demand=demand,
    )
    if not menu:
        return ReferenceChoice(
            "resolved" if explicit else "disabled", explicit, candidates=candidates,
        )
    try:
        replies = await ranker.choose_many(question, menu)
        keys = {}
        for slot, (_, options) in menu.items():
            decision = decide_margin(
                dict(replies[slot].probabilities), set(options), menu_open=False, margins=margins
            )
            keys[slot] = str(decision["key"]) if decision["act"] == "take" else ""
    except (ModelError, TimeoutError, KeyError) as exc:
        logger.warning("prior reference failed reason=model_error error=%s", type(exc).__name__)
        return ReferenceChoice("failed", candidates=candidates)
    period = keys.get("period", "")
    if explicit:
        periods = explicit
    elif "different_period" in keys:
        match keys["different_period"]:
            case "calendar":
                periods = calendar
            case "no":
                periods = targets
                logger.info("prior context inherited reason=single_candidate")
            case "yes":
                return ReferenceChoice("outside_context", candidates=candidates)
            case _:
                return ReferenceChoice("ambiguous", candidates=candidates)
    elif not enabled or (demand is not None and not demand.period):
        periods = ()
    elif period == "outside_context":
        return ReferenceChoice("outside_context", candidates=candidates)
    elif period == "unmentioned":
        if crosscheck:
            # Unknown or declined is not permission to reinsert every past period.
            return ReferenceChoice("ambiguous", candidates=candidates)
        periods = ()
    elif period == "all":
        periods = targets
    elif period == "calendar":
        periods = calendar
    elif period.startswith("p"):
        periods = (targets[int(period[1:])],)
    else:
        status = "relative_or_missing" if period == "relative_or_missing" else "ambiguous"
        logger.info("prior reference status=%s slot=period", status)
        return ReferenceChoice(status, candidates=candidates)
    if "outside_pair" in keys:
        if keys["outside_pair"] == "yes":
            return ReferenceChoice("outside_context", periods, candidates=candidates)
        if keys["outside_pair"] != "no":
            return ReferenceChoice("ambiguous", periods, candidates=candidates)
    checks: list[ReferenceCheck] = []
    if crosscheck and periods and not explicit:
        source = "binary" if "different_period" in keys else "menu"
        checks.append(ReferenceCheck("period", source, (
            "Пользователь действительно хочет получить ответ за " + ", ".join(periods)
            + "; это не отмена выбора и не просьба оставить период пустым."
        )))
    if not enabled:
        choice = ReferenceChoice(
            "resolved" if periods else "disabled", periods, candidates=candidates,
        )
        return await _confirmed_reference(ranker, ctx, question, choice, tuple(checks), margins)
    operation = keys.get("operation", "none")
    if operation == "outside_context" or (
        operation not in {"", "none"} and keys.get("operands") == "outside_context"
    ):
        return ReferenceChoice("outside_context", periods, candidates=candidates)
    pairs = _reference_pairs(ctx)
    operands = ()
    if operation not in {"", "none"}:
        operands = (
            next(iter(pairs.values())) if len(pairs) == 1
            else pairs.get(keys.get("operands", ""), ())
        )
        if periods and operands:
            actual = str(_reference_values(ctx)[operands[0]]["period_id"])
            if tuple(periods) != (actual,):
                return ReferenceChoice("outside_context", periods, operation, candidates=candidates)
    if not operation or (operation != "none" and not operands):
        logger.info("prior reference status=ambiguous slot=operation_or_operands")
        return ReferenceChoice("ambiguous", periods, candidates=candidates)
    logger.info(
        "prior reference status=resolved periods=%d operands=%d", len(periods), len(operands),
    )
    if crosscheck and operation != "none":
        checks.append(ReferenceCheck("operation", "menu", (
            f"Требуется именно операция: {CANON_OPERATION[operation]}."
        )))
        values = _reference_values(ctx)
        checks.append(ReferenceCheck("operands", "binary" if "outside_pair" in keys else "menu", (
            "Оба операнда — именно эти значения из прошлого ответа: "
            + "; ".join(_describe_reference_value(values[index]) for index in operands)
        )))
    choice = ReferenceChoice(
        "resolved", periods, "" if operation == "none" else operation, operands,
        candidates if crosscheck else (),
    )
    if operation in {OP_RATIO, OP_SHARE, OP_DIFF}:
        # Validate the selected slots and the ordered roles in the same verification request.
        return ReferenceChoice(
            choice.status, choice.periods, choice.operation, choice.operands, candidates,
            tuple(checks),
        )
    return await _confirmed_reference(ranker, ctx, question, choice, tuple(checks), margins)


async def _confirmed_reference(
    ranker: Any, ctx: dict[str, Any], question: str, choice: ReferenceChoice,
    checks: tuple[ReferenceCheck, ...], margins: Margins,
) -> ReferenceChoice:
    verdict = await confirm_reference(
        ranker, question, checks, margins, context=str(ctx.get("question") or ""),
    )
    if verdict == "yes":
        return choice
    return ReferenceChoice(
        "failed" if verdict == "error" else "ambiguous", candidates=choice.candidates,
    )


def continue_question(
    ctx: dict[str, Any],
    question: str,
    *,
    labels: list[str],
    subject_named: bool,
    names: dict[str, str] | None = None,
    structured_period: bool = False,
    same_request: bool = False,
) -> Continuation:
    """Вопрос хода, продолженный контекстом: заменяются все названные слоты, остальные — из
    контекста.

    ``subject_named``: в вопросе целиком названа подпись показателя или строки. Слотов четыре:
    предмет, период, операция, лист. Названные заменяются все сразу («за 2028 на листе «Север»» —
    период и лист), неназванные берутся из контекста. Названо ничего — уточнение, а не пустой
    вопрос роутеру. Предмет в контексте не один, а слот операции или листа назван без предмета —
    уточнение с этими предметами. Слово периода, которое разбор периодов не понял («за январь»,
    «за прошлый год»), — уточнение с gap ``period_form_unrecognized``, а не склейка со старым
    периодом. Квартал без года («за Q2») берёт год прошлого периода, если он один, иначе
    уточнение.
    """
    ordinal = _ordinal_continuation(ctx, question, names)
    if ordinal is not None:
        return ordinal
    asked_periods = periods_of(question, labels)
    previous = [str(p) for p in ctx.get("periods") or []]
    borrowed_year: list[str] = []
    period_text = book_key(operator_text(question, labels))
    references = list(_SAME_PERIOD.finditer(period_text))
    if references:
        rest = _SAME_PERIOD.sub("", period_text)
        if len(references) != 1 or asked_periods or _PERIOD_WORD.search(rest):
            return _clarify_period(no_year=False)
        ref = references[0]
        if (ref["acc"] or ref["loc"]).startswith("год"):
            resolved = sorted(_years_of_periods(previous))
        else:
            resolved = list(dict.fromkeys(previous))
        if len(resolved) != 1:
            return _clarify_period(no_year=False)
        asked_periods = resolved
        question = _SAME_PERIOD.sub("", question, count=1)
        logger.info("prior context period borrowed via=explicit_reference")
    if not asked_periods:
        bare = _yearless(question, labels)
        if bare:
            years = _years_of_periods(previous)
            if len(years) != 1 or len({(kind, number) for kind, number, _ in bare}) != len(bare):
                return _clarify_period(no_year=True)
            year = next(iter(years))
            asked_periods = [f"{kind}{number} {year}" for kind, number, _ in bare]
            borrowed_year = [year]
        elif _PERIOD_WORD.search(book_key(operator_text(question, labels))):
            return _clarify_period(no_year=False)
    elif not period_spans(book_key(operator_text(question, labels))):
        # Периоды названы только фразой: «в третьем квартале» без года год не называет.
        ordinal = _ordinal_periods(question, labels)
        if ordinal:
            years = _years_of_periods(previous)
            if len(years) != 1:
                logger.warning(
                    "prior context ambiguous reason=ambiguous_year years=%d ordinals=%d",
                    len(years), len(ordinal),
                )
                return _clarify_period(no_year=True)
            year = next(iter(years))
            asked_periods = [f"{kind}{number} {year}" for kind, number in ordinal]
            borrowed_year = [year]
            logger.info("prior context year borrowed via=ordinal_period parts=%d", len(ordinal))
    asked_ops = detect_operations(operator_text(question, labels))
    asked_sheets = _sheets_of(question)
    base = str(ctx.get("question") or "")
    carried_labels = list(ctx.get("labels") or [])
    # ``same_request``: CLM подтвердила, что слова вопроса нового предмета не называют.
    if subject_named or (not same_request and names_other_subject(question, labels)):
        # Предмет назван: вопрос человека, а слоты, которых в нём нет, — из контекста.
        text = question
        replaced = [SLOT_SUBJECT]
        if asked_periods:
            replaced.append(SLOT_PERIOD)
            text = with_period(text, asked_periods)
        elif previous and not structured_period:
            text = with_period(text, previous)
        if asked_ops:
            replaced.append(SLOT_OPERATION)
        elif ctx.get("operations"):
            text = with_operation(text, [str(k) for k in ctx["operations"]])
        if asked_sheets:
            replaced.append(SLOT_SHEET)
        elif ctx.get("sheets"):
            text = _with_sheets(text, [str(s) for s in ctx["sheets"]])
        for slot in replaced:
            logger.info("prior context replaced slot=%s", slot)
        taken = _carried_slots(
            ctx,
            names,
            period=not asked_periods,
            operation=not asked_ops,
            sheet=not asked_sheets,
            subject=False,
        )
        taken = _with_year(taken, borrowed_year)
        if taken:
            logger.info("prior context carried slots=%s", ",".join(taken))
        inherited = tuple(previous) if structured_period and not asked_periods else ()
        return Continuation(
            text, replaced, labels=carried_labels, carried=taken, reference_periods=inherited,
        )
    replaced = [
        slot
        for slot, named in (
            (SLOT_PERIOD, asked_periods),
            (SLOT_OPERATION, asked_ops),
            (SLOT_SHEET, asked_sheets),
        )
        if named
    ]
    if not replaced and same_request:
        # CLM подтвердила тот же предмет, а слотов реплика не меняет («а по шагам?»): прошлый
        # запрос целиком, с репликой в конце.
        taken = _carried_slots(ctx, names, period=True, operation=True, sheet=True, subject=True)
        logger.info("prior context kept request carried=%s", ",".join(taken))
        return Continuation(
            f"{base.rstrip()} {question.strip()}", [], labels=carried_labels,
            carried=_with_year(taken, borrowed_year),
        )
    if not replaced:
        logger.info("prior context ambiguous reason=no_slot_named")
        return Continuation(
            clarify=(
                "Не понял, что изменить в прошлом вопросе. Назовите предмет, период, операцию "
                "или лист."
            ),
            gaps=["part_slot_ambiguous:prior_context"],
        )
    subjects = [item for item in ctx.get("subjects") or [] if isinstance(item, dict)]
    if len(subjects) > 1 and any(slot != SLOT_PERIOD for slot in replaced):
        labelled = [
            (names or {}).get(str(item.get("key")), str(item.get("key"))) for item in subjects
        ]
        listed = " и ".join(f"«{name}»" for name in labelled)
        logger.info("prior context ambiguous parts=%d slot=%s", len(subjects), ",".join(replaced))
        text = (
            f"В прошлом ответе было два предмета: {listed}. К какому из них относится новое "
            "уточнение? Назовите предмет."
            if len(subjects) == 2
            else f"В прошлом ответе было несколько предметов: {listed}. К какому из них "
            "относится новое уточнение? Назовите предмет."
        )
        return Continuation(
            clarify=text,
            replaced=replaced,
            labels=labelled,
            gaps=["part_slot_ambiguous:prior_context"],
        )
    text = base
    if SLOT_PERIOD in replaced:
        text = with_period(text, asked_periods)
    if SLOT_OPERATION in replaced:
        text = with_operation(text, asked_ops)
    if SLOT_SHEET in replaced:
        text = _with_sheets(text, asked_sheets)
    for slot in replaced:
        logger.info("prior context replaced slot=%s", slot)
    taken = _carried_slots(
        ctx,
        names,
        period=SLOT_PERIOD not in replaced,
        operation=SLOT_OPERATION not in replaced,
        sheet=SLOT_SHEET not in replaced,
        subject=True,
    )
    taken = _with_year(taken, borrowed_year)
    if taken:
        logger.info("prior context carried slots=%s", ",".join(taken))
    return Continuation(text, replaced, labels=carried_labels, carried=taken)


def _with_year(taken: dict[str, list[str]], year: list[str]) -> dict[str, list[str]]:
    return {SLOT_PERIOD_YEAR: year, **taken} if year else taken


# --- Повтор прошлого расчёта на новом периоде ----------------------------------------------------


def repeated_periods(question: str, labels: list[str]) -> list[str]:
    """Период, если кроме него в вопросе нет ни операции, ни листа; что просят остальные слова,
    код не решает (``repeat_checks``)."""
    if detect_operations(operator_text(question, labels)) or _sheets_of(question):
        return []
    return periods_of(question, labels)


def calculation_of(ctx: dict[str, Any]) -> dict[str, Any]:
    """Прошлый расчёт: вид и упорядоченные операнды; другой формы (старый чекпоинт) — пусто."""
    raw = ctx.get("calculation")
    if not isinstance(raw, dict) or raw.get("kind") not in STEPPED_OPERATIONS:
        return {}
    operands = [i for i in raw.get("operands") or [] if isinstance(i, dict) and i.get("row_key")]
    return {**raw, "operands": operands} if len(operands) == 2 else {}


def _past_request(ctx: dict[str, Any]) -> str:
    past = str(ctx.get("question") or "")
    if calculation := calculation_of(ctx):
        first, second = (str(i.get("label") or i["row_key"]) for i in calculation["operands"])
        past = f"{CANON_OPERATION[calculation['kind']]}: «{first}» и «{second}»"
    return past


def _same_subject(past: str) -> ReferenceCheck:
    return ReferenceCheck(
        "repeat_subject", "binary",
        "Реплика не называет новой строки или показателя, нужны те же, что в прошлом запросе: "
        f"{past}.",
    )


def same_subject_checks(ctx: dict[str, Any]) -> tuple[ReferenceCheck, ...]:
    """Слова реплики, которых код не знает («по шагам», «подробнее»): тот ли это предмет и не
    меняет ли реплика период, действие или лист (их код мог не узнать). Нужны оба «да»."""
    past = _past_request(ctx)
    return (_same_subject(past), ReferenceCheck(
        "repeat_request", "binary",
        "Реплика не меняет период, действие или лист прошлого запроса, а только просит показать "
        f"его ответ иначе (подробнее, по шагам): {past}.",
    ))


def repeat_checks(ctx: dict[str, Any], periods: list[str]) -> tuple[ReferenceCheck, ...]:
    """Три простых утверждения вместо одного составного: нужны все."""
    past = _past_request(ctx)
    return (
        ReferenceCheck(
            "repeat", "binary",
            "Пользователь просит выполнить прошлый запрос ещё раз, но за период "
            f"{', '.join(periods)}. Прошлый запрос: {past}.",
        ),
        _same_subject(past),
        ReferenceCheck(
            "repeat_operation", "binary",
            "Реплика не просит сделать с этими числами что-то другое, нужно то же действие, что "
            f"в прошлом запросе: {past}.",
        ),
    )


def repeat_roles(kinds: list[str], names: dict[str, str]) -> RolePlan | None:
    """Роли повтора — подтверждённый порядок прошлого расчёта, CLM их заново не решает."""
    if len(names) != 2:
        logger.warning("operand roles skipped reason=prior_operands_merged count=%d", len(names))
        return None
    logger.info("operand roles via=prior_calculation kinds=%s", ",".join(kinds))
    first, second = names
    return RolePlan(roles={first: ROLE_COMPARED, second: ROLE_BASE})


def repeat_carried(ctx: dict[str, Any]) -> dict[str, list[str]]:
    calculation = calculation_of(ctx)
    return {
        SLOT_SUBJECT: [str(i.get("label") or i["row_key"]) for i in calculation["operands"]],
        SLOT_OPERATION: [CANON_OPERATION[calculation["kind"]]],
    }


# --- Операция над подтверждёнными значениями прошлого хода -------------------------------------

# Слова ответа, которые сами по себе операции не меняют: «в рублях», «мне нужен». Всё прочее
# в вопросе (период, лист, другая книга) — другой запрос, и ход идёт обычным путём.
_FILLER = frozenset(
    "а и мне нужен нужна нужно покажи дай он она его её на сколько насколько в рублях руб рублей "
    "тыс тысячах млн миллионах usd долларах евро eur".split()
)
# Здесь «отношение» однозначно относится к двум числам в диалоге, а не к подписи
# строки. Жёсткая граница не переносит контекст на новый вопрос с иной книгой/годом.
_FOLLOWUP_CALC = re.compile(
    r"^\s*(?:а\s+)?(?:(?:посчитай|рассчитай|вычисли|покажи|найди)(?:те)?\s+)?"
    r"(?P<operation>(?:их\s+(?:отношение|разность|разницу|долю)|"
    r"(?:отношение|разность|разницу|долю)\s+(?:этих\s+(?:двух\s+)?(?:чисел|значений)|между\s+ними)))"
    r"(?P<formula>\s*[,;]?\s*и\s+(?:(?:покажи|дай|укажи|приведи)(?:те)?\s+)?"
    r"(?:(?:соответствующую|исходную|саму)\s+)?(?:excel[-\s]+)?формулу"
    r"(?:\s+(?:из\s+(?:файла|книги|таблицы)|в\s+(?:файле|книге|таблице)|файла|книги|excel))?)?\s*[.!?]?\s*$",
    re.IGNORECASE,
)


def followup_calculation(question: str) -> tuple[str, bool] | None:
    match = _FOLLOWUP_CALC.fullmatch(book_key(question))
    if match is None:
        return None
    phrase = match["operation"]
    kind = OP_RATIO if "отношение" in phrase else OP_SHARE if "долю" in phrase else OP_DIFF
    return kind, bool(match["formula"])


_GENITIVE = {
    "бюджет": "бюджета", "budget": "бюджета", "прогноз": "прогноза", "forecast": "прогноза",
}


@dataclass
class ValuesAnswer:
    """Операция над подтверждёнными значениями: текст, ячейки, расчёты и названные причины."""

    text: str
    observations: list[dict[str, Any]]
    calculations: list[dict[str, Any]]
    labels: list[str]
    gaps: list[str] = field(default_factory=list)
    operation_facts: list[dict[str, Any]] = field(default_factory=list)
    operation_required: list[dict[str, Any]] = field(default_factory=list)
    formula_pairs: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Предметы и вопрос прошлого хода: ход с этим ответом хранит их, а не пустые списки.
    subjects: list[dict[str, Any]] = field(default_factory=list)
    question: str = ""
    # Слоты, взятые из прошлого хода (предметы и периоды значений): ответ называет их
    # (``carried_note``), как у достроенного вопроса.
    carried: dict[str, list[str]] = field(default_factory=dict)
    # Вид и упорядоченные операнды: по ним следующий ход повторяет расчёт на новом периоде.
    calculation: dict[str, Any] = field(default_factory=dict)


def _identity_of(item: dict[str, Any]) -> tuple[str, str, str, str]:
    return tuple(  # type: ignore[return-value]
        _norm(item.get(key)) for key in ("sheet", "section", "label", "row_key")
    )


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _plain(full: str) -> str:
    return format(Decimal(full).normalize(), "f")


def _is_known(word: str, known: set[str]) -> bool:
    """Слово вопроса называет подтверждённое значение: оно совпадает со словом подписи, листа или
    раздела значений, с точностью до падежного окончания («плана» — «План»)."""
    for item in known:
        if len(item) < 3 or len(word) < 3:
            continue
        common = len(os.path.commonprefix([word, item]))
        if common >= 3 and common >= min(len(word), len(item)) - 2:
            return True
    return False


def _named_operand_count(question: str, values: list[dict[str, Any]]) -> int:
    """Count distinct grounded identities named in the current request.

    A shared display label (same metric on two sheets) does not identify either row;
    a sheet or section can disambiguate it. Reuse label spans and the established
    inflection matcher for single labels, without lists of request formulations.
    """
    identities: dict[tuple[str, str, str, str], set[str]] = {}
    for value in values:
        identities.setdefault(_identity_of(value), set()).update(
            _norm(value.get(key)) for key in ("label", "sheet", "section") if value.get(key)
        )
    words = re.findall(r"\w+", book_key(question))
    matches: dict[str, set[tuple[str, str, str, str]]] = {}
    for identity, names in identities.items():
        for name in names:
            if label_spans(question, name) or (
                " " not in name and any(_is_known(word, {name}) for word in words)
            ):
                matches.setdefault(name, set()).add(identity)
    return len({next(iter(v)) for v in matches.values() if len(v) == 1})


def _asked_operations(question: str, values: list[dict[str, Any]]) -> list[str]:
    """Операции, если в вопросе только они: ни периода, ни листа, ни книги, ни другого предмета.

    Слова операции и сценариев вычёркиваются, остаются служебные, подписи и листы самих
    значений; любое другое слово — другой запрос (``[]``).
    """
    folded = book_key(question)
    mentions = operation_mentions(folded)
    kinds = [item.kind for item in mentions]
    if not kinds or any(kind not in STEPPED_OPERATIONS for kind in kinds):
        return []
    known = {
        word
        for item in values
        for key in ("label", "sheet", "section")
        for word in re.findall(r"\w+", _norm(item.get(key)))
    }
    rest = blank_spans(folded, [(item.start, item.end) for item in mentions])
    for word in re.findall(r"\w+", rest):
        if word in _FILLER or word in _FUNCTION_WORDS or _is_known(word, known):
            continue
        logger.info("prior context values skipped reason=operand_not_confirmed")
        return []
    return list(dict.fromkeys(kinds))


def _series_of(
    values: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str, str, str], list[tuple[str, str | None]]], dict[Any, str]] | None:
    """Ряды по предметам значений и их единицы; значение не годится для расчёта — ``None``."""
    series: dict[tuple[str, str, str, str], list[tuple[str, str | None]]] = {}
    units: dict[Any, str] = {}
    seen: set[tuple[Any, str]] = set()
    for item in values:
        period, raw = str(item.get("period_id") or ""), fold_decimal(item.get("value"))
        ident = _identity_of(item)
        if (
            not period
            or raw is None
            or not Decimal(raw).is_finite()
            or item.get("value_status") not in {"cached", "zero_explicit"}
            or "%" in str(item.get("value"))
            or (ident, period) in seen
        ):
            return None
        seen.add((ident, period))
        # Значение берётся в шкале ячейки, как его показал прошлый ответ; шкалы сверяет единица.
        series.setdefault(ident, []).append((period, raw))
        units[ident] = observation_unit_text(item)
    return series, units


async def operation_over_confirmed(
    question: str,
    ctx: dict[str, Any] | None,
    *,
    job_id: str,
    prior_user: str,
    roles_of: Any = None,
    kinds_override: list[str] | None = None,
    operands_override: tuple[int, ...] = (),
    reference_checks: tuple[ReferenceCheck, ...] = (),
    verify_reference: bool = False,
) -> ValuesAnswer | None:
    """«А насколько ниже?», «а доля?», «а в процентах?», «во сколько раз?»: операция над
    подтверждёнными значениями прошлого ответа (любые строки, листы, периоды, единицы).

    Только прошлый ход подряд (его вопрос — последний вопрос диалога), той же книги, со статусом
    ``confirmed``: открытый ход чисел не даёт. Считает тот же ``operations.operation_outcome``;
    единицы и шкала разные, роли операндов не определены — свой gap. Операндов не найти
    (пустые значения) — ``None``: ход идёт обычным путём.
    ``roles_of(question, kinds, names, sheets)`` — корутина плана ролей от CLM
    (``graph._operand_roles``); без неё роли видны только по структуре книги, а её здесь нет.
    """
    if not isinstance(ctx, dict) or not ctx:
        logger.info("prior context values skipped reason=no_context")
        return None
    if ctx.get("status") != CONFIRMED:
        logger.info("prior context values skipped reason=not_confirmed")
        return None
    if not job_id or ctx.get("job_id") != job_id:
        logger.info("prior context values skipped reason=other_book")
        return None
    if not prior_user or ctx.get("asked") != prior_user:
        logger.info("prior context values skipped reason=not_last_turn")
        return None
    if ctx.get("values_cut"):
        logger.info("prior context values skipped reason=values_cut")
        return None
    values = [v for v in ctx.get("values") or [] if isinstance(v, dict)]
    if not values:
        logger.info("prior context values skipped reason=no_values")
        return None
    previous_value = ctx.get("previous_value")
    if operands_override:
        offered = _reference_values(ctx)
        if operands_override not in _reference_pairs(ctx).values():
            logger.warning("prior context operands rejected reason=not_offered")
            return None
        values = [offered[i] for i in operands_override]
    elif kinds_override:
        if len(values) == 1 and isinstance(previous_value, dict):
            values = [previous_value, *values]
        if len({_identity_of(v) for v in values}) != 2:
            logger.info("prior context values skipped reason=operands_count")
            return None
    kinds = _asked_operations(question, values) if kinds_override is None else kinds_override
    if not kinds:
        logger.info("prior context values skipped reason=not_only_operation")
        return None
    built = _series_of(values)
    if built is None:
        logger.info("prior context values skipped reason=unconfirmed")
        return None
    if not built[0]:
        logger.info("prior context values skipped reason=operands_count")
        return None
    series, units = built
    labels = {ident: str(next(v for v in values if _identity_of(v) == ident).get("label"))
              for ident in series}
    clash = len(set(labels.values())) < len(labels)
    names = {
        ident: (f"{labels[ident]} ({next(v for v in values if _identity_of(v) == ident)['sheet']})"
                if clash else labels[ident])
        for ident in series
    }
    sheets = {names[i]: str(next(v for v in values if _identity_of(v) == i).get("sheet") or "")
              for i in series}
    labeled = {names[i]: labels[i] for i in series}
    order = list(labeled)
    roles = None
    if roles_of is not None:
        checks = reference_checks
        if verify_reference and not checks and _named_operand_count(question, values) < 2:
            checks = (ReferenceCheck(
                "operands", "binary",
                "Нужны именно подтверждённые значения прошлого ответа: "
                + "; ".join(_describe_reference_value(v) for v in values),
            ),)
        if checks:
            roles = await roles_of(question, kinds, labeled, sheets, checks=checks)
        else:
            roles = await roles_of(question, kinds, labeled, sheets)
    if operands_override and (roles is None or len(labeled) != len(names)):
        logger.info("prior context operands rejected reason=roles_unconfirmed")
        return None
    out = operation_outcome(
        kinds,
        order,
        {names[i]: series[i] for i in series},
        {names[i]: units[i] for i in series},
        _plain,
        roles=roles,
        hints=operand_hints(),
    )
    if not out.text and not out.gaps:
        logger.info("prior context values skipped reason=no_result")
        return None
    text = out.text
    extra: list[dict[str, Any]] = []
    diff_steps = [ops for done, ops in out.calc_steps if OP_DIFF in done.split(",")]
    if OP_DIFF in out.kinds_done and len(order) == 2 and clash and diff_steps:
        # Направление — по ролям плана: сравниваемое минус база (порядок упоминания не нужен).
        line, extra = _direction_line(list(diff_steps[0]), series, names, sheets, units, values)
        text = "\n\n".join(part for part in (text, line) if part)
    cells = [v for v in values if _identity_of(v) in series]
    formula_pairs = {}
    ordered: set[tuple[str, str]] = set()
    if len(kinds) == 1:
        for fact in out.operation_facts:
            if fact.get("gap") or len(fact["subjects"]) != 2:
                continue
            period = fact["period"]
            pair = [
                [v for v in cells
                 if v.get("period_id") == period and names[_identity_of(v)] == name]
                for name in fact["subjects"]
            ]
            if all(len(items) == 1 for items in pair):
                formula_pairs[period] = [items[0] for items in pair]
                ordered.add(tuple(fact["subjects"]))
    calculation = {}
    if len(ordered) == 1 and len(names) == 2:
        by_name = {name: ident for ident, name in names.items()}
        calculation = {"kind": kinds[0], "operands": [
            {key: cell[key] for key in ("row_key", "sheet", "section", "label") if cell.get(key)}
            for name in next(iter(ordered))
            for cell in [next(v for v in cells if _identity_of(v) == by_name[name])]
        ]}
    logger.info(
        "prior context replaced slot=%s via=values kinds=%s", SLOT_OPERATION, ",".join(kinds)
    )
    return ValuesAnswer(
        text,
        cells,
        [*out.calculations, *extra, literals_calculation(out.literals)],
        [*labeled.values(), *sheets.values()],
        out.gaps,
        operation_facts=out.operation_facts,
        operation_required=out.operation_required,
        formula_pairs=formula_pairs,
        subjects=[s for s in ctx.get("subjects") or [] if isinstance(s, dict)],
        question=str(ctx.get("question") or ""),
        carried=_carried_slots(
            ctx, None, period=True, operation=False, sheet=False, subject=True
        ),
        calculation=calculation,
    )


def _direction_line(
    order: list[str],
    series: dict[Any, Any],
    names: dict[Any, str],
    sheets: dict[str, str],
    units: dict[Any, str],
    values: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """«Прогноз ниже бюджета на 13 млн. руб.»: направление разности первого от второго.

    Модуль разности считает ``calculate`` по ячейкам (число лежит в расчётах, а не в тексте).
    """
    by_name = {names[ident]: ident for ident in series}
    first, second = (by_name[name] for name in order)
    cells = {
        key: next(v for v in values if _identity_of(v) == ident)
        for key, ident in (("a", first), ("b", second))
    }
    a, b = Decimal(series[first][0][1]), Decimal(series[second][0][1])
    unit = units[first]
    left, right = sheets[order[0]], sheets[order[1]]
    head = f"{left} — {_plain(str(a))} {unit}, «{right}» — {_plain(str(b))} {unit}."
    if a == b:
        return f"{head} Значения совпадают.", []
    done = calculate("b-a" if a < b else "a-b", cells)
    if not done.get("ok"):
        return head, []
    word = _GENITIVE.get(_norm(right), f"«{right}»")
    direction = "ниже" if a < b else "выше"
    return f"{head} {left} {direction} {word} на {done['result']} {unit}.", [done]
