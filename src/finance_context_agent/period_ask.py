"""Какие периоды спрошены и что с ними сделать: период словами, агрегат, условие (фаза 6в, 3–5).

Здесь склеено то, что граф зовёт одной строкой: ``period_scope`` читает оси книги и выбирает
периоды по фразам вопроса (опорные точки, ``anchors``), ``plan_ask`` разбирает агрегат и условие
и называет всё, чего не хватает для ответа (порог, направление, единицы), ``answer_ask`` считает
(``aggregates``). Сеть и CLM зовёт только ``period_scope`` и только когда в вопросе есть слова
периода. Правила и причины — docs/architecture.md §8, «Периоды, агрегаты и условия».
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from finance_context_agent.aggregates import (
    KIND_ARGMIN,
    KIND_MAX,
    KIND_MIN,
    KIND_SUM,
    SOURCE_BOOK,
    Condition,
    Outcome,
    aggregate_outcome,
    condition_outcome,
    detect_aggregates,
    detect_conditions,
    periods_word,
    threshold_spans,
    which_without_extremum,
)
from finance_context_agent.anchors import (
    AnchorChooser,
    apply_offset,
    axis_grain,
    axis_keys,
    build_anchors,
    expand_calendar_quarter_count,
    grain_problem,
    menu_text,
    month_hits,
    month_label,
    month_named,
    parse_offset,
    period_phrases,
)
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.operations import (
    MODEL_KINDS,
    OP_FIRST,
    detect_operations,
    first_period_line,
)
from finance_context_agent.parts import blank_spans, operator_text
from finance_context_agent.periods import (
    RANGE_YEARS_CAP,
    Canonical,
    annual_exclusion_scope,
    blank_end_of_year,
    blank_excluded,
    blank_quarter_lists,
    canonicalize,
    end_of_year_spans,
    excluded_phrases,
    exclusion_spans,
    normalize_quarter_lists,
    period_mentions,
    period_spans,
    subannual_grain_named,
    unrecognized_year_marker,
    year_keys,
    year_ranges,
)
from finance_context_agent.sheets import without_sheet_names

logger = logging.getLogger(__name__)

_SUB_ANNUAL = frozenset({"month", "model_month", "quarter", "model_quarter", "half_year",
                         "week", "biweek"})
_PER_YEAR = re.compile(r"(?<!\w)(?:за|в|per)\s+(?:один\s+)?(?:год|year)(?!\w)", re.IGNORECASE)
_YEAR_TOKEN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


@dataclass
class Scope:
    """Периоды, названные словами. ``reply`` не пуст — ход отвечает им (вопрос или причина),
    ничего не считая: названный период не подменяется другим. ``note`` — строка к ответу, когда
    периоды найдены, но не все названные (``gaps`` тогда идут в ответ вместе со значениями)."""

    keys: list[str] = field(default_factory=list)
    reply: str = ""
    gaps: list[str] = field(default_factory=list)
    asked: bool = False
    note: str = ""
    quarter_keys: list[str] = field(default_factory=list)
    # Доли года, исключённые вопросом («2024 без 3 квартала»): их вычитают из периодов года.
    excluded_keys: list[str] = field(default_factory=list)


def axes_for_periods(axes: list[dict[str, Any]], period_ids: list[str]) -> list[str]:
    """Оси книги, на которых есть хотя бы один из периодов ``period_ids``."""
    wanted = set(period_ids)
    return [
        str(axis.get("id"))
        for axis in axes
        if isinstance(axis, dict) and axis.get("id")
        and wanted.intersection(
            str(p.get("period_key")) for p in axis.get("periods") or [] if isinstance(p, dict)
        )
    ]


def period_question(question: str, labels: Iterable[str] = ()) -> str:
    """Для разбора периода исключаем имена файлов и листов, подписи и числовые пороги условий."""
    text = _masked_period_question(without_sheet_names(question), labels)
    return normalize_quarter_lists(blank_end_of_year(blank_excluded(text)))[0]


def row_year_exclusions(
    question: str, labels: Iterable[str] = (),
) -> tuple[str, tuple[str, ...], bool]:
    """Рабочий запрос периода без отрицательных дат, не меняет вопрос об операции."""
    canon, masked = _canonical_question(without_sheet_names(question), labels)
    text, excluded, conflict = annual_exclusion_scope(masked, grouped_years=True)
    return (canon.restore(text), excluded, conflict) if excluded else (question, (), conflict)


def extremum_window(question: str, labels: Iterable[str] = ()) -> str:
    """Область слота по формальным ключам, не доказательство источника или длительности."""
    positive, _, _ = row_year_exclusions(question, labels)
    expanded, valid = expand_calendar_quarter_count(operator_text(positive, labels))
    if not valid:
        return "period_quarter_count_invalid"
    text = period_question(expanded)
    years, invalid = year_ranges(text)
    if subannual_grain_named(text):
        return "quarter"
    years.extend(key for key, _, _ in period_spans(text) if _YEAR_TOKEN.fullmatch(key))
    return "year" if not invalid and len(set(years)) > 1 else ""


def sides_question(question: str, labels: Iterable[str] = ()) -> str:
    """Текст для сторон сравнения (``compared_pair``): как ``period_question``, но даты конца года
    («на 31.12.2026») остаются - они тоже сторона, а не только ось."""
    text = _masked_period_question(without_sheet_names(question), labels)
    return normalize_quarter_lists(blank_excluded(text))[0]


def _masked_period_question(question: str, labels: Iterable[str]) -> str:
    return _canonical_question(question, labels)[1]


def _canonical_question(question: str, labels: Iterable[str]) -> tuple[Canonical, str]:
    """Вопрос с канонными формами периода (для правил) и тот же текст без порогов условий."""
    canon = canonicalize(operator_text(question, labels))
    return canon, blank_spans(canon.text, threshold_spans(canon.text))


def range_reply(question: str) -> Scope | None:
    """Диапазон лет обратный или длиннее потолка: его годы не берутся, ответ называет диапазон."""
    _years, bad = year_ranges(question)
    if not bad:
        return None
    logger.warning("period range invalid count=%d cap=%d", len(bad), RANGE_YEARS_CAP)
    return Scope(
        reply=(
            f"Диапазон {', '.join(bad)} не подходит: годы идут не по порядку или их больше "
            f"{RANGE_YEARS_CAP}. Назовите диапазон короче."
        ),
        gaps=[f"period_range_invalid:{item}" for item in bad],
        asked=True,
    )


def _wants_scope(question: str, aggregates: bool, written: str) -> bool:
    return bool(
        period_phrases(written)
        or month_named(question)
        or (aggregates and _PER_YEAR.search(question) and not _YEAR_TOKEN.search(question))
    )


def axes_failure(exc: Exception) -> tuple[str, str]:
    """Сбой чтения осей: ``(причина, текст)``. Каждая причина — своя строка, как у списка книг.

    ``not_found`` — парсер не знает книгу (404), ``error`` — ответил ошибкой, ``timeout`` — не
    ответил вовремя, ``down`` — недоступен (сеть), ``retryable_http`` — временный статус HTTP,
    ``bad_response`` — ответ не разобрался.
    """
    if isinstance(exc, ParserError):
        if exc.status == 404:
            return "not_found", "парсер не нашёл эту книгу"
        if exc.status in {408, 429, 500, 502, 503, 504}:
            return "retryable_http", "парсер временно недоступен"
        return "error", "парсер ответил ошибкой"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout", "парсер не ответил вовремя"
    if isinstance(exc, httpx.HTTPError):
        return "down", "парсер недоступен"
    return "bad_response", "ответ парсера не разобрать"


async def period_scope(
    question: str,
    *,
    parser: Any,
    job_id: str,
    chooser: AnchorChooser,
    period_ids: list[str] | None = None,
    axis_ids: list[str] | None = None,
    aggregates: bool = False,
    labels: Iterable[str] = (),
    axes_reader: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
) -> Scope:
    """Периоды, которые вопрос назвал словами. Пустой ``Scope`` — слов периода нет.

    Оси книги читаются, а CLM зовётся, только если в вопросе есть слова периода или месяц. Сбой
    парсера и каждая неудача выбора — своя причина в ответе, в gap и в логе. ``axes_reader`` —
    общее на ход чтение осей (``graph``: кэш хода); без него ось читает ``parser.get_axes``.
    """
    canon, masked = _canonical_question(question, labels)
    excluded = excluded_phrases(masked)
    # CLM и текст ответа получают слова человека («кроме», «Q3 2025»), а не канон для правил.
    excluded_written = [
        canon.source[slice(*canon.origin(start, end))] for start, end in exclusion_spans(masked)
    ]
    written = canon.restore(blank_quarter_lists(blank_end_of_year(blank_excluded(masked))))
    end_years = [year for _s, _e, year in end_of_year_spans(blank_excluded(masked))]
    # Календарный период (год, квартал, полугодие, «конец N года») CLM не выбирает: он назван
    # прямо, его ключ берётся строго с оси. Тексту для слов-периодов остаются только относительные.
    question, quarter_keys = normalize_quarter_lists(blank_end_of_year(blank_excluded(masked)))
    if excluded:
        logger.info("period exclusion dropped count=%d", len(excluded))
    bad = range_reply(question)
    if bad is not None:
        return bad
    # Страховка: доля года или конец года рядом с годом, а запись грамматика не разобрала.
    marker = unrecognized_year_marker(
        blank_quarter_lists(blank_end_of_year(blank_excluded(masked)))
    )
    if marker:
        logger.warning("period form unrecognized marker=%s", marker)
        return Scope(
            reply="Не понял, какая часть года имеется в виду: запись периода мне незнакома. "
            "Назовите период иначе, например «3 квартал 2025», «1 полугодие 2025» или "
            "«на конец 2025 года».",
            gaps=["period_form_unrecognized"],
            asked=True,
        )
    if not (quarter_keys or end_years or excluded) and not _wants_scope(
        question, aggregates, written
    ):
        return Scope()
    try:
        if axes_reader is not None:
            axes = await axes_reader(job_id)
        else:
            catalog, _etag = await parser.get_axes(job_id)
            axes = [axis for axis in (catalog.get("axes") or []) if isinstance(axis, dict)]
    except (ParserError, httpx.HTTPError, ValueError) as exc:
        reason, why = axes_failure(exc)
        logger.warning(
            "period scope axes failed reason=%s error=%s status=%s",
            reason, type(exc).__name__, getattr(exc, "status", "-"),
        )
        return Scope(
            reply=f"Не удалось прочитать периоды книги ({why}), поэтому период из вопроса "
            "не определён.",
            gaps=[f"period_axes_unavailable:{reason}"],
        )
    if quarter_keys:
        allowed = set(axis_ids or [])
        available = {
            str(period.get("period_key"))
            for axis in axes if not allowed or str(axis.get("id")) in allowed
            for period in (axis.get("periods") or []) if isinstance(period, dict)
        }
        missing = [key for key in quarter_keys if key not in available]
        if missing:
            return Scope(
                reply=f"На оси книги нет кварталов: {', '.join(missing)}.",
                gaps=[f"period_quarter_absent:{key}" for key in missing],
            )
    if not axis_keys(axes) and (
        period_phrases(written) or month_named(question)
    ):
        logger.info("period scope none reason=no_axes")
        return Scope(
            reply="В книге нет разметки периодов (парсер не нашёл в ней осей), поэтому период "
            "из вопроса не определить. Назовите год или период так, как он подписан в книге.",
            gaps=["period_axes_none"],
            asked=True,
        )
    ids = axis_ids or axes_for_periods(axes, period_ids or [])
    year_ends: list[str] = []
    for year in dict.fromkeys(end_years):
        found = year_keys(year, axis_keys(axes, ids))
        if not found:
            logger.info(
                "period calendar absent kind=year_end axis_keys=%d", len(axis_keys(axes, ids))
            )
            return Scope(
                reply=f"В ряду периодов ({_axis_span(axis_keys(axes, ids))}) нет {year} года: "
                "конец года взять не из чего. Назовите период из ряда.",
                gaps=[f"period_year_absent:{year}"],
                asked=True,
            )
        year_ends.append(found[-1])
        logger.info("period calendar resolved kind=year_end keys=1")
    if quarter_keys:
        logger.info("period calendar resolved kind=quarters keys=%d", len(quarter_keys))
    problem = grain_problem(question, axes, ids)
    if problem is not None:
        return Scope(reply=problem.text, gaps=[problem.gap], asked=problem.ask)
    if (
        aggregates
        and _PER_YEAR.search(question)
        and not _YEAR_TOKEN.search(question)
        and axis_grain(axes, ids) in _SUB_ANNUAL
    ):
        logger.info("period scope asked reason=year_missing grain=%s", axis_grain(axes, ids))
        return Scope(
            reply="Ряд не годовой: за какой год считать? Назовите год.",
            gaps=["period_year_missing"],
            asked=True,
        )
    keys: list[str] = [*quarter_keys, *year_ends]
    notes: list[str] = []
    gaps: list[str] = []
    excluded_keys: list[str] = []
    if excluded:
        year, removed = _excluded_keys(excluded, question)
        row_keys = year_keys(year, axis_keys(axes, ids)) if year else []
        if not removed:
            applied = False
        elif keys:
            applied = not removed.intersection(keys)
        else:
            # Год и исключённая доля: квартальная ось строки раскрывает год в доли, годовая нет.
            excluded_keys = [key for key in sorted(removed) if key in row_keys]
            applied = any(key != year for key in row_keys)
        if applied:
            logger.info("period exclusion applied keys=%d", len(excluded_keys))
        else:
            excluded_keys = []
            notes.append(
                "Исключение из периода («" + "», «".join(excluded_written) + "») не применено: "
                "показываю период целиком."
            )
            gaps.append("period_exclusion_not_applied")
            logger.warning("period exclusion not applied count=%d", len(excluded))
    if month_named(question):
        found_months, missing_months = month_hits(question, axes, ids)
        if missing_months or not found_months:
            named = ", ".join(missing_months) or month_label(question)
            logger.info("period scope none reason=month_absent grain=%s", axis_grain(axes, ids))
            return Scope(
                reply=f"В ряду нет месяца «{named}»: есть периоды "
                f"{_axis_span(axis_keys(axes, ids))}. Назовите месяц из ряда.",
                gaps=[f"period_month_absent:{named}"],
                asked=True,
            )
        keys.extend(found_months)
    phrases = period_phrases(written)
    if phrases:
        logger.info("period relative phrases=%d", len(phrases))
    for phrase in phrases:
        anchors = build_anchors(axes, ids)
        choice = await chooser(phrase, anchors)
        if choice.anchor is None:
            return _anchor_reply(
                phrase, choice.status, choice.options or tuple(anchors),
                total=len(build_anchors(axes, ids, cap=10_000)),
            )
        order = axis_keys(axes, [choice.anchor.axis] if choice.anchor.axis else ids)
        offset = parse_offset(phrase)
        found = apply_offset(choice.anchor, order, offset)
        if not found:
            logger.info("period anchor none reason=offset_out_of_axis anchor=%s", choice.anchor.id)
            return Scope(
                reply=f"В ряду периодов ({_axis_span(order)}) нет такого периода: «{phrase}».",
                gaps=[f"period_offset_out_of_axis:{phrase}"],
                asked=True,
            )
        if offset is not None and offset.count and len(found) < offset.count:
            logger.warning(
                "period offset truncated anchor=%s asked=%d found=%d",
                choice.anchor.id, offset.count, len(found),
            )
            notes.append(
                f"В ряду только {len(found)} {periods_word(len(found))} из названных "
                f"{offset.count} («{phrase}»): показываю их."
            )
            gaps.append(f"period_offset_truncated:{phrase}")
        keys.extend(found)
    return Scope(
        keys=list(dict.fromkeys(keys)), gaps=gaps, note=" ".join(notes), quarter_keys=quarter_keys,
        excluded_keys=excluded_keys,
    )


def _excluded_keys(excluded: list[str], question: str) -> tuple[str, set[str]]:
    """Год вопроса и ключи исключённых долей года (``normalize_quarter_lists``: квартал — один
    ключ, полугодие — два). Год не один или долю не разобрать — пустой набор: применить нечем."""
    years = {m.group(0) for m in _YEAR_TOKEN.finditer(question)}
    if len(years) != 1:
        return "", set()
    year = next(iter(years))
    removed: set[str] = set()
    for phrase in excluded:
        qualified = f"{phrase} {year}" if not _YEAR_TOKEN.search(phrase) else phrase
        found = normalize_quarter_lists(re.sub(r"\bне\b", " ", qualified))[1]
        if not found:
            found = [mention.key for mention in period_mentions(qualified)
                     if mention.kind == "quarter"]
        if not found:
            found = [key.upper() for key, _, _ in period_spans(qualified)
                     if re.fullmatch(rf"{year}Q[1-4]", key, re.IGNORECASE)]
        found = [key for key in found if key.startswith(f"{year}Q")]
        if not found:
            return year, set()
        removed.update(found)
    return year, removed


def _axis_span(order: list[str]) -> str:
    return f"{order[0]}–{order[-1]}" if order else "-"


def _anchor_reply(phrase: str, status: str, options: Any, *, total: int = 0) -> Scope:
    if status in ("failed", "unavailable"):
        why = (
            "модель выбора ответила ошибкой" if status == "failed" else "модели выбора нет"
        )
        logger.warning("period anchor reply status=%s", status)
        return Scope(
            reply=f"Не удалось определить период «{phrase}»: {why}. Назовите период явно.",
            gaps=[f"period_anchor_{status}:{phrase}"],
        )
    near = menu_text(list(options))
    where = f" Ближайшие точки книги: {near}." if near else ""
    cut = (
        f" Показаны не все точки книги ({len(list(options))} из {total})."
        if total > len(list(options)) and status != "unsure" else ""
    )
    return Scope(
        reply=f"В книге не нашёл, какой период назван: «{phrase}».{where}{cut} Назовите период.",
        gaps=[f"period_anchor_none:{phrase}"],
        asked=True,
    )


# --- Агрегат и условие ---


@dataclass
class AskPlan:
    """Что спрошено над рядом: виды агрегата и условие; ``reply`` — чего не хватает."""

    aggregates: list[str] = field(default_factory=list)
    condition: Condition | None = None
    # Операция части (``operations``): изменение, доля, разность, «впервые».
    operations: list[str] = field(default_factory=list)
    reply: str = ""
    gaps: list[str] = field(default_factory=list)
    # Порог из книги: фраза, по которой граф ищет строку, и найденное — число или ряд по периодам.
    book_phrase: str = ""
    limits: dict[str, str] | None = None
    limit_label: str = ""
    # «Хватает ли»: слова вывода для периодов, где условие выполнено и где нет.
    words: tuple[str, str] = ("", "")
    # Порога в вопросе не было: что взял агент и как назвать свой. Идёт сразу после вывода.
    limit_note: str = ""

    def __bool__(self) -> bool:
        return bool(self.aggregates or self.condition or self.operations or self.reply)


def plan_ask(
    question: str, labels: Iterable[str] = (), operation: str = "", *, extremum: str = "",
) -> AskPlan:
    """Агрегат и условие вопроса; не хватает порога, направления или единиц — уточнение.

    ``labels`` — подписи предметов (показатель, строка): слова агрегата и условия ищутся вне
    них (``parts.operator_text``): «Minimum DSCR» — название, а не просьба о минимуме.
    """
    question = operator_text(question, labels)
    plan = AskPlan(aggregates=detect_aggregates(question), operations=detect_operations(question))
    if extremum:
        # Решение меню закрывает только вид экстремума, не ограничения и не прочие части.
        compatible = {extremum, KIND_MIN if extremum == KIND_ARGMIN else KIND_MAX}
        if (set(plan.aggregates) - compatible or plan.operations or detect_conditions(question)):
            logger.info("row aggregate rejected reason=compound_or_conflict")
            plan.reply = "Не смог однозначно связать экстремум с прочими условиями вопроса."
            plan.gaps = ["aggregate_operation_unresolved"]
            return plan
        logger.info("row aggregate confirmed kind=%s", extremum)
        plan.aggregates = [extremum]
    model = operation
    if model and question.strip() and not plan.operations and not plan.aggregates:
        # Операцию назвал CLM роутера, слов нет (``parts.model_operation``): вид — аргумент.
        if model == "sum":
            plan.aggregates = [KIND_SUM]
        elif model in MODEL_KINDS:
            plan.operations = [MODEL_KINDS[model]]
        logger.info("operation from model kind=%s", model)
    if not extremum and which_without_extremum(question) and not period_phrases(question):
        logger.info("aggregate asked reason=extremum_missing")
        plan.reply = (
            "Спрошен период («в каком году…»), а какое значение искать — наибольшее или "
            "наименьшее — не названо: экстремум не посчитан. Назовите, какой нужен."
        )
        plan.gaps = ["aggregate_extremum_missing"]
        return plan
    conditions = detect_conditions(question)
    if len(conditions) > 1:
        logger.info("condition asked reason=several count=%d", len(conditions))
        plan.reply = "В вопросе несколько условий для одной части: назовите по одному."
        plan.gaps = ["condition_ambiguous"]
        return plan
    if not conditions:
        if OP_FIRST in plan.operations:
            logger.info("operation asked reason=first_without_condition")
            plan.reply = (
                "Спрошено «впервые», а условие не названо: когда считать, что значение «пройдено» "
                "(выше или ниже какого порога)?"
            )
            plan.gaps = ["operation_first_condition"]
        return plan
    cond = conditions[0]
    plan.condition = cond
    if cond.percent:
        reply, gap = (
            "Порог назван в процентах, а в каком виде значения в книге (доли или проценты), не "
            "известно: назовите порог в тех же единицах, что и значения.",
            "condition_threshold_unit",
        )
    elif not cond.op and cond.threshold is not None:
        reply, gap = (
            f"Порог {cond.threshold} назван, а направление нет: нарушением считается значение "
            "ниже порога или выше?",
            "condition_direction",
        )
    elif not cond.op:
        reply, gap = (
            "Не назван порог: какой ковенант или значение считать границей?",
            "condition_threshold_missing",
        )
    elif cond.source == SOURCE_BOOK and cond.threshold is None and cond.phrase:
        # Порог назван описанием: строку ищет граф (``book_threshold_reply`` — если не нашлась).
        plan.book_phrase = cond.phrase
        logger.info("condition threshold from_book phrase_words=%d", len(cond.phrase.split()))
        return plan
    elif cond.threshold is None:
        reply, gap = (
            "Порог не назван числом. Назовите число или строку книги, где он записан.",
            "condition_threshold_book",
        )
    else:
        return plan
    logger.info("condition asked reason=%s", gap)
    plan.reply = reply
    plan.gaps = [gap]
    return plan


def book_threshold_reply(plan: AskPlan, status: str, detail: str = "") -> AskPlan:
    """Порог из книги не получен: свой текст и gap на каждую причину (план-уточнение)."""
    phrase = plan.book_phrase
    texts = {
        "none": (
            f"Порог «{phrase}» названа описанием, а строки с такой подписью в книге я не нашёл. "
            "Назовите порог числом или подпись строки точнее.",
            "condition_threshold_book",
        ),
        "many": (
            f"Под описание порога «{phrase}» подходит несколько строк книги ({detail}): "
            "какая из них нужна? Назовите подпись точнее или порог числом.",
            "condition_threshold_book_many",
        ),
        "empty": (
            f"Строка порога «{phrase}» в книге найдена ({detail}), но взять из неё число для "
            "порога нельзя. Назовите порог числом.",
            "condition_threshold_book_empty",
        ),
        "unreadable": (
            f"Строку порога «{phrase}» прочитать не удалось ({detail}). Назовите порог числом "
            "или спросите позже.",
            "condition_threshold_book_unavailable",
        ),
    }
    reply, gap = texts[status]
    logger.warning("condition asked reason=%s", gap)
    return replace(plan, reply=reply, gaps=[*plan.gaps, gap])


def answer_ask(
    plan: AskPlan,
    subject: str,
    series: list[tuple[str, str | None]],
    rounded: Callable[[str], str],
    reasons: dict[str, str] | None = None,
    unit: str = "",
) -> Outcome:
    """Агрегат и условие по ряду одним ответом: тексты, числа для сверки, gaps, учтённые периоды."""
    pieces: list[Outcome] = []
    if plan.aggregates:
        pieces.append(aggregate_outcome(subject, plan.aggregates, series, rounded, reasons, unit))
    if plan.condition is not None and (
        plan.condition.threshold is not None or plan.limits is not None
    ):
        cond = plan.condition
        pieces.append(
            condition_outcome(
                subject, cond.op, cond.threshold or "", series, rounded, reasons,
                source=cond.source, unit=unit, limits=plan.limits, limit_label=plan.limit_label,
                words=plan.words,
            )
        )
    if OP_FIRST in plan.operations and pieces and plan.condition is not None:
        # «Впервые»: первый период из тех, где условие выполнено; ряд и порядок — по оси строки.
        last = pieces[-1]
        pieces.append(first_period_line(subject, series, last.hits, last.checked))
    merged = Outcome()
    for piece in pieces:
        merged.text = "\n\n".join(part for part in (merged.text, piece.text) if part)
        merged.calculations.extend(piece.calculations)
        merged.literals.extend(piece.literals)
        merged.gaps.extend(piece.gaps)
        merged.hits = merged.hits or piece.hits
        merged.checked = merged.checked or piece.checked
    merged.gaps = list(dict.fromkeys(merged.gaps))
    return merged
