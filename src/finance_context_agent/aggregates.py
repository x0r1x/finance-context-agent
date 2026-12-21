"""Агрегаты и условия над рядом значений: слова вопроса и расчёт (фаза 6в, шаги 3 и 4).

Слова агрегата («минимальный», «средний», «сумма», «в каком году минимум») и слова условия
(«ниже», «выше», «отрицательный», ``<``) — закрытый список языковых операторов, грамматика, а не
данные книги: он лежит здесь и больше нигде (docs/architecture.md §8, «Периоды, агрегаты и
условия»). Число агрегата считает код по ряду, который уже вернул сервис анализа или парсер:
среднее и сумма — через ``calculate`` (входы и формула в ``calculations`` для сверки §5), минимум
и максимум выбирают одно из значений ряда. Модуль чистый: сеть и CLM он не зовёт.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from finance_context_agent.calculate import calculate
from finance_context_agent.text_numbers import NUMBER, fold_decimal

logger = logging.getLogger(__name__)

KIND_MIN = "min"
KIND_MAX = "max"
KIND_AVG = "avg"
KIND_SUM = "sum"
KIND_ARGMIN = "argmin"
KIND_ARGMAX = "argmax"

# Слово агрегата -> вид. Слово «total» без «over / for» и «итого» без «за» — часто подпись строки
# («Total revenue»), агрегатом не считается.
_AGGREGATE_WORDS: dict[str, re.Pattern[str]] = {
    KIND_MIN: re.compile(
        r"(?<!\w)(?:минимальн\w*|минимум\w*|наименьш\w*|min(?:imum)?|lowest|smallest|"
        r"(?:меньше|ниже|хуже)\s+всего)(?!\w)",
        re.IGNORECASE,
    ),
    KIND_MAX: re.compile(
        r"(?<!\w)(?:максимальн\w*|максимум\w*|наибольш\w*|наивысш\w*|max(?:imum)?|highest|"
        r"largest|peak|(?:больше|выше|лучше)\s+всего)(?!\w)",
        re.IGNORECASE,
    ),
    KIND_AVG: re.compile(
        r"(?<!\w)(?:средн\w*|average|avg|mean)(?!\w)", re.IGNORECASE
    ),
    KIND_SUM: re.compile(
        r"(?<!\w)(?:сумм\w*|суммарн\w*|совокупн\w*|итого\s+за|cumulative|sum|"
        r"total\s+(?:over|for|across))(?!\w)",
        re.IGNORECASE,
    ),
}
# «В каком году …», «когда …», «in which year …»: просят период экстремума, а не значение.
_WHICH = re.compile(
    r"(?<!\w)(?:в\s+как\w+\s+(?:год|лет|период|месяц|квартал)\w*|когда|"
    r"(?:in\s+)?which\s+(?:year|period|month|quarter)|when)(?!\w)",
    re.IGNORECASE,
)
# Вопрос о периоде без слов события: «в каком году …» (не «когда»: оно бывает и вопросом о дате).
_WHICH_PERIOD = re.compile(
    r"(?<!\w)(?:в\s+как\w+\s+(?:год|лет|период|месяц|квартал)\w*|"
    r"(?:in\s+)?which\s+(?:year|period|month|quarter))(?!\w)",
    re.IGNORECASE,
)
# Слово агрегата, стоящее перед названием показателя или строки в части вопроса.
CANON_AGGREGATE = {
    KIND_MIN: "минимальный",
    KIND_MAX: "максимальный",
    KIND_AVG: "средний",
    KIND_SUM: "сумма",
    KIND_ARGMIN: "в каком периоде минимальный",
    KIND_ARGMAX: "в каком периоде максимальный",
}
KIND_NAMES = {
    KIND_MIN: "минимум",
    KIND_MAX: "максимум",
    KIND_AVG: "среднее",
    KIND_SUM: "сумма",
    KIND_ARGMIN: "период минимума",
    KIND_ARGMAX: "период максимума",
}


@dataclass(frozen=True)
class AggregateMention:
    """Слово агрегата в вопросе: вид и место (для привязки к части)."""

    kind: str
    start: int
    end: int


# Рейтинг периодов (шаг 7): «самый большой год» — период максимума, «самый низкий квартал» —
# минимума. «Слабый», «сильный», «лучший», «худший» зависят от показателя (у долга лучше меньше):
# направление не угадывается, ``which_without_extremum`` спрашивает его.
_PERIOD_NOUN = r"(?:год\w*|лет|период\w*|квартал\w*|месяц\w*|year|period|quarter|month)"
_RANK_PERIOD_WORDS: dict[str, str] = {
    KIND_ARGMAX: r"самы\w+\s+(?:больш|высок)\w*",
    KIND_ARGMIN: r"самы\w+\s+(?:маленьк|низк|мал)\w*",
}
_RANK_PERIOD: dict[str, re.Pattern[str]] = {
    kind: re.compile(
        rf"(?<!\w)(?:{words}\s+{_PERIOD_NOUN}|{_PERIOD_NOUN}\s+{words})(?!\w)", re.IGNORECASE
    )
    for kind, words in _RANK_PERIOD_WORDS.items()
}
_JUDGEMENT = r"(?:слаб|сильн|лучш|худш)\w*"
_RANK_JUDGEMENT = re.compile(
    rf"(?<!\w)(?:(?:самы\w+\s+)?{_JUDGEMENT}\s+{_PERIOD_NOUN}|{_PERIOD_NOUN}\s+самы\w+\s+{_JUDGEMENT})"
    r"(?!\w)",
    re.IGNORECASE,
)


# В паре полей результата существительное «сумма» обозначает величину, а не действие.
# Границы нужны, чтобы отдельное «посчитай сумму» не исчезло вместе с таким полем.
_PERIOD_FIELD = r"(?:(?:год|квартал|месяц|период)(?:а|у|е|ом|ы|ов|ам|ами|ах|и|ев)?|лет)"
_AMOUNT_FIELD = r"сумм(?:а|у|ы|е|ой|ою)"
_FIELD_JOIN = r"(?:\s*,\s*(?:и\s+)?|\s+и\s+)"
_PERIOD_AMOUNT = re.compile(
    rf"(?<!\w)(?:{_PERIOD_FIELD}{_FIELD_JOIN}{_AMOUNT_FIELD}|"
    rf"{_AMOUNT_FIELD}{_FIELD_JOIN}{_PERIOD_FIELD})(?!\w)", re.IGNORECASE,
)


def period_amount_projection(question: str) -> bool:
    """Запрошены период и величина в одном перечне полей, а не вид операции."""
    return bool(_PERIOD_AMOUNT.search(question))


def aggregate_mentions(question: str) -> list[AggregateMention]:
    """Слова агрегата по порядку текста; «в каком году» + минимум/максимум — период экстремума."""
    found: list[AggregateMention] = []
    projections = [match.span() for match in _PERIOD_AMOUNT.finditer(question)]
    for kind, pattern in _AGGREGATE_WORDS.items():
        for match in pattern.finditer(question):
            if kind == KIND_SUM and any(a <= match.start() < b for a, b in projections):
                logger.info("aggregate mention skipped reason=amount_projection")
                continue
            found.append(AggregateMention(kind, match.start(), match.end()))
    for kind, pattern in _RANK_PERIOD.items():
        found.extend(AggregateMention(kind, m.start(), m.end()) for m in pattern.finditer(question))
    found.sort(key=lambda item: item.start)
    if projections or _WHICH.search(question):
        found = [
            AggregateMention(
                KIND_ARGMIN if item.kind == KIND_MIN else KIND_ARGMAX, item.start, item.end
            )
            if item.kind in (KIND_MIN, KIND_MAX)
            else item
            for item in found
        ]
    return found


def detect_aggregates(question: str) -> list[str]:
    """Виды агрегатов вопроса без повторов, в порядке текста."""
    return list(dict.fromkeys(item.kind for item in aggregate_mentions(question)))


def which_without_extremum(question: str) -> bool:
    """Спрошен период («в каком году …»), а какой экстремум, не названо и условия нет."""
    match = _WHICH_PERIOD.search(question) or _RANK_JUDGEMENT.search(question)
    return bool(
        match
        and not aggregate_mentions(question)
        and not detect_conditions(question)
        and not re.search(r"\d", question[match.end():])
    )


def strip_aggregate_words(question: str, mask: str | None = None) -> str:
    """Вопрос без слов агрегата: часть получает свои слова (``with_aggregate``).

    ``mask`` — тот же текст, где подписи предметов закрыты пробелами (``parts.operator_text``):
    слова ищутся в нём, а убираются из ``question``; слово внутри подписи остаётся.
    """
    found = question if mask is None else mask
    chars = list(question)
    for pattern in _AGGREGATE_WORDS.values():
        for match in pattern.finditer(found):
            chars[match.start() : match.end()] = " " * (match.end() - match.start())
    return " ".join("".join(chars).split())


def with_aggregate(question: str, kinds: list[str], mask: str | None = None) -> str:
    """Вопрос части: слова агрегата заменены её собственными (слот ``aggregate``)."""
    words = " и ".join(CANON_AGGREGATE[kind] for kind in kinds if kind in CANON_AGGREGATE)
    return f"{words} {strip_aggregate_words(question, mask)}".strip() if words else question


# --- Условие ---

OP_LT = "lt"
OP_LE = "le"
OP_GT = "gt"
OP_GE = "ge"
OP_NEG = "neg"
OP_POS = "pos"
OP_WORDS = {OP_LT: "ниже", OP_LE: "не выше", OP_GT: "выше", OP_GE: "не ниже"}
CANON_OP = {OP_LT: "ниже", OP_LE: "не выше", OP_GT: "выше", OP_GE: "не ниже"}
# Порядок важен: «не ниже» раньше «ниже». Слова целиком: «вышеуказанный» оператором не бывает;
# «больше всего» и «что больше» — не сравнение с порогом.
_OPERATORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (OP_GE, re.compile(
        r"(?<!\w)(?:не\s+(?:ниже|меньше|менее)|at\s+least|>=|≥)(?!\w)", re.IGNORECASE)),
    (OP_LE, re.compile(
        r"(?<!\w)(?:не\s+(?:выше|больше|более)|at\s+most|<=|≤)(?!\w)", re.IGNORECASE)),
    (OP_LT, re.compile(
        r"(?<!\w)(?:ниже|меньше|менее|below|under|less\s+than|lower\s+than)(?!\w)(?!\s+всего)|<",
        re.IGNORECASE)),
    (OP_GT, re.compile(
        r"(?<!что\s)(?<!\w)(?:выше|больше|более|превышает|превышают|above|greater\s+than|"
        r"higher\s+than|more\s+than|exceeds?)(?!\w)(?!\s+всего)|>",
        re.IGNORECASE)),
    (OP_NEG, re.compile(r"(?<!\w)(?:отрицательн\w*|negative)(?!\w)", re.IGNORECASE)),
    (OP_POS, re.compile(r"(?<!\w)(?:положительн\w*|positive)(?!\w)", re.IGNORECASE)),
)
# Слова «порог»: без числа в вопросе порог берётся из книги или спрашивается, но только при них:
# «что больше: DSCR или ICR» условием не становится.
THRESHOLD_WORDS = re.compile(
    r"(?<!\w)(?:порог\w*|норм[аыуе]|нормат\w*|ковенант\w*|covenant\w*|threshold|limit\w*|лимит\w*|"
    r"допущен\w*|assumption\w*|target|floor|минимальн\w*\s+\w+\s+из)(?!\w)",
    re.IGNORECASE,
)
# Разделители тысяч — пробелы, в том числе неразрывные.
_THRESHOLD_VALUE = r"[-−]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?"
_NUMBER_AFTER = re.compile(
    rf"^\s*(?:чем\s+|порога\s+|значения\s+|than\s+)?({_THRESHOLD_VALUE})\s*(%|x|х|раз)?(?!\w)",
    re.IGNORECASE,
)
_THRESHOLD_NUMBER = re.compile(
    rf"(?<!\w)(?:порог\w*|threshold|limit\w*|лимит\w*)\s*(?:=|:|—|-)?\s*({_THRESHOLD_VALUE})\s*"
    r"(%|x|х|раз)?(?!\w)",
    re.IGNORECASE,
)

SOURCE_QUESTION = "question"
SOURCE_BOOK = "book"
SOURCE_NONE = "none"
SOURCE_OP = "op"


@dataclass(frozen=True)
class Condition:
    """Условие вопроса. ``source``: число в вопросе, значение из книги (``phrase``), нет порога.

    ``op`` пуст: порог назван, а направление нет («если порог 5x»): спрашивается.
    ``percent``: порог написан в процентах; шкала значений неизвестна, спрашивается.
    """

    op: str
    threshold: str | None
    source: str
    phrase: str = ""
    percent: bool = False
    start: int = 0
    end: int = 0
    number_span: tuple[int, int] | None = None


def _clean(number: str) -> str | None:
    return fold_decimal(number.replace("−", "-").replace("\u202f", ""))


def _condition_at(question: str, op: str, match: re.Match[str]) -> Condition:
    """Условие по найденному оператору: порог — число сразу после него, слово «порог» или книга."""
    if op in (OP_NEG, OP_POS):
        return Condition(
            OP_LT if op == OP_NEG else OP_GT, "0", SOURCE_OP, start=match.start(), end=match.end()
        )
    rest = question[match.end():]
    number = _NUMBER_AFTER.match(rest)
    if number is not None:
        return Condition(
            op, _clean(number.group(1)), SOURCE_QUESTION, percent=number.group(2) == "%",
            start=match.start(), end=match.end() + number.end(),
            number_span=(match.end() + number.start(1), match.end() + number.end(1)),
        )
    anywhere = _THRESHOLD_NUMBER.search(question)
    if anywhere is not None:
        return Condition(
            op, _clean(anywhere.group(1)), SOURCE_QUESTION, percent=anywhere.group(2) == "%",
            start=match.start(), end=match.end(), number_span=anywhere.span(1),
        )
    if THRESHOLD_WORDS.search(question):
        phrase = re.split(r"[?.!;]", rest, maxsplit=1)[0].strip()
        return Condition(
            op, None, SOURCE_BOOK if phrase else SOURCE_NONE, phrase,
            start=match.start(), end=match.end(),
        )
    # Оператор без числа и без слова порога: «что больше», «выше по тексту» — не условие.
    return Condition("", None, SOURCE_NONE, start=-1, end=-1)


def detect_conditions(question: str) -> list[Condition]:
    """Условия вопроса по порядку текста. Пусто — условия нет.

    Один оператор — одно условие со своим порогом («DSCR ниже 1,2 и ICR ниже 2» — два).
    Порог без направления («если порог 5x») и вопрос про нарушение без порога — условие с
    пустым ``op``: направление или порог спрашивают.
    """
    hits: list[tuple[int, str, re.Match[str]]] = []
    for op, pattern in _OPERATORS:
        for match in pattern.finditer(question):
            hits.append((match.start(), op, match))
    hits.sort(key=lambda item: item[0])
    found: list[Condition] = []
    covered_until = -1
    for start, op, match in hits:
        if start < covered_until:
            continue
        cond = _condition_at(question, op, match)
        covered_until = max(cond.end, match.end())
        if cond.start < 0:
            continue
        found.append(cond)
    if found:
        return found
    bare = _THRESHOLD_NUMBER.search(question)
    if bare is not None:
        return [Condition(
            "", _clean(bare.group(1)), SOURCE_QUESTION, percent=bare.group(2) == "%",
            start=bare.start(), end=bare.end(), number_span=bare.span(1),
        )]
    if THRESHOLD_WORDS.search(question) and re.search(
        r"нарушает|нарушен|violat|breach", question, re.IGNORECASE
    ):
        return [Condition("", None, SOURCE_NONE)]
    return []


def threshold_spans(question: str) -> list[tuple[int, int]]:
    """Числовые пороги нельзя читать как годы. Позиции относятся к переданному тексту."""
    return [span for condition in detect_conditions(question) if (span := condition.number_span)]


def detect_condition(question: str) -> Condition | None:
    """Первое условие вопроса (``detect_conditions``) или ``None``."""
    found = detect_conditions(question)
    return found[0] if found else None


def condition_value(condition: Condition) -> str | None:
    """Значение слота «условие» в одной форме («ниже 1.2»); условие без числа в слот не идёт."""
    if condition.op and condition.threshold is not None and condition.source != SOURCE_BOOK:
        return f"{CANON_OP[condition.op]} {condition.threshold}"
    return None


def with_conditions(question: str, conditions: list[Condition], own: list[str]) -> str:
    """Вопрос части: чужие условия убраны, свои (слот ``condition``) записаны в одной форме."""
    text = question
    for cond in sorted(conditions, key=lambda item: item.start, reverse=True):
        if cond.end > cond.start >= 0 and condition_value(cond) is not None:
            text = text[: cond.start] + " " + text[cond.end:]
    return " ".join((text + " " + " ".join(own)).split())


# --- Расчёт ---

Series = list[tuple[str, str | None]]
CALC_CAP = 200


@dataclass
class Outcome:
    """Результат агрегата или условия: текст, числа (``calculations``, ``literals``), gaps."""

    text: str = ""
    calculations: list[dict[str, Any]] = field(default_factory=list)
    literals: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    # Периоды, где условие выполнено, и сколько проверено: зависимая часть берёт их («в эти годы»).
    hits: list[str] = field(default_factory=list)
    checked: int = 0
    # Операция (``operations``) хоть раз дала число: явный признак «выполнена», а не наличие полей.
    done: bool = False
    # Какие виды операции дали число (не все названные в вопросе): шаг ``calculate`` несёт их,
    # а ``coverage`` сверяет с требованием части.
    kinds_done: list[str] = field(default_factory=list)
    # Каждый удавшийся расчёт отдельно: ``(виды через запятую или один вид, операнды)``. Шаг
    # ``calculate`` пишется по расчёту, а не один на все строки: ``coverage`` не должен считать
    # расчётом части пару, которой не было.
    calc_steps: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    operation_facts: list[dict[str, Any]] = field(default_factory=list)
    operation_required: list[dict[str, Any]] = field(default_factory=list)


def _decimal(value: str | None) -> Decimal | None:
    folded = fold_decimal(value)
    if folded is None:
        return None
    try:
        return Decimal(folded)
    except InvalidOperation:
        logger.debug("aggregate value not a number value_type=%s", type(value).__name__)
        return None


SPAN_LIST_LIMIT = 12


def _span(periods: list[str]) -> str:
    """Периоды перечнем: пропуск внутри ряда не прячется за «первый–последний»."""
    if len(periods) <= SPAN_LIST_LIMIT:
        return ", ".join(periods)
    return f"{periods[0]}–{periods[-1]}"


def periods_word(count: int) -> str:
    """«период / периода / периодов» по числу."""
    last = count % 10
    if count % 100 in range(11, 15) or last == 0 or last >= 5:
        return "периодов"
    return "период" if last == 1 else "периода"


def _without(missing: list[str]) -> str:
    """«без 2 периодов: 2027, 2028» — в первой строке ответа, чтобы пропуск не прятался."""
    word = "периода" if len(missing) % 10 == 1 and len(missing) % 100 != 11 else "периодов"
    return f"без {len(missing)} {word}: {', '.join(missing)}"


def _unit_line(unit: str) -> str:
    return f"Единицы значений ряда: {unit}; сравнение и расчёт — в них." if unit else ""


def _missing_line(missing: list[str], reasons: dict[str, str]) -> str:
    if not missing:
        return ""
    named = ", ".join(f"{p}{reasons.get(p, '')}" for p in missing)
    return f"Без значения: {named}."


def _split(series: Series) -> tuple[list[tuple[str, Decimal, str]], list[str]]:
    values: list[tuple[str, Decimal, str]] = []
    missing: list[str] = []
    for period, raw in series:
        number = _decimal(raw)
        if number is None:
            missing.append(period)
        else:
            values.append((period, number, str(fold_decimal(raw))))
    return values, missing


def _record(full: str, rounded: Callable[[str], str]) -> list[dict[str, Any]]:
    return [
        {"ok": True, "result": full, "literals": []},
        {"ok": True, "result": rounded(full), "literals": []},
    ]


def aggregate_outcome(
    subject: str,
    kinds: list[str],
    series: Series,
    rounded: Callable[[str], str],
    reasons: dict[str, str] | None = None,
    unit: str = "",
) -> Outcome:
    """Агрегаты ``kinds`` по ряду ``series`` (период, полное значение или ``None``).

    Каждое число ответа лежит в ``calculations``: среднее и сумма — через ``calculate`` (входы и
    формула), минимум и максимум — значения ряда. Не посчитано — причина и gap, не подмена.
    """
    reasons = reasons or {}
    values, missing = _split(series)
    out = Outcome()
    if not values:
        names = ", ".join(KIND_NAMES[kind] for kind in kinds)
        logger.info("aggregate done kind=%s periods=0 missing=%d", "+".join(kinds), len(missing))
        out.text = f"{subject}: {names} не посчитан, значений по периодам нет. " + _missing_line(
            missing, reasons
        )
        out.gaps = [f"aggregate_empty:{kind}" for kind in kinds]
        out.literals = [*missing]
        out.text = out.text.strip()
        return out
    periods = [period for period, _n, _f in values]
    lines: list[str] = []
    for kind in kinds:
        piece = _one(subject, kind, values, rounded, missing)
        if piece is None:
            logger.warning("aggregate not_computed kind=%s periods=%d", kind, len(values))
            out.gaps.append(f"aggregate_not_computed:{kind}")
            lines.append(f"{subject}: {KIND_NAMES[kind]} не посчитан.")
            continue
        text, calcs = piece
        lines.append(text)
        out.calculations.extend(calcs)
        logger.info(
            "aggregate done kind=%s periods=%d missing=%d", kind, len(values), len(missing)
        )
    for _p, _n, full in values:
        out.calculations.extend(_record(full, rounded))
    where = f"Посчитано по периодам: {_span(periods)} (всего {len(periods)})."
    out.literals = [*periods, str(len(periods)), str(len(missing)), *missing]
    out.text = "\n".join(
        part for part in [*lines, where, _missing_line(missing, reasons), _unit_line(unit)] if part
    ).strip()
    if missing:
        out.gaps.append("aggregate_periods_missing:" + ",".join(missing))
    return out


def _one(
    subject: str,
    kind: str,
    values: list[tuple[str, Decimal, str]],
    rounded: Callable[[str], str],
    missing: list[str],
) -> tuple[str, list[dict[str, Any]]] | None:
    if kind in (KIND_MIN, KIND_MAX, KIND_ARGMIN, KIND_ARGMAX):
        pick = min if kind in (KIND_MIN, KIND_ARGMIN) else max
        best = pick(number for _p, number, _f in values)
        hits = [(p, full) for p, number, full in values if number == best]
        full = hits[0][1]
        word = "минимум" if kind in (KIND_MIN, KIND_ARGMIN) else "максимум"
        where = ", ".join(p for p, _f in hits)
        gap = f"; {_without(missing)}" if missing else ""
        if kind in (KIND_ARGMIN, KIND_ARGMAX):
            many = " (значения равны)" if len(hits) > 1 else ""
            text = f"{subject}: {word} — {rounded(full)}, период: {where}{many}{gap}."
        else:
            text = f"{subject}: {word} — {rounded(full)} (период: {where}{gap})."
        return text, []
    if len(values) > CALC_CAP:
        logger.warning("aggregate skipped kind=%s reason=too_long periods=%d", kind, len(values))
        return None
    cells = {
        f"c{index}": {
            "value": full,
            "value_status": "cached",
            "period_id": period,
            "row_key": subject,
        }
        for index, (period, _n, full) in enumerate(values)
    }
    total = "+".join(cells)
    expression = total if kind == KIND_SUM else f"({total})/{len(values)}"
    done = calculate(expression, cells)
    if not done.get("ok"):
        logger.warning("aggregate calc failed kind=%s reason=%s", kind, done.get("reason"))
        return None
    full = str(done["result"])
    word = "сумма" if kind == KIND_SUM else "среднее"
    without = f" ({_without(missing)})" if missing else ""
    text = f"{subject}: {word} — {rounded(full)}{without}."
    return text, [done, *_record(full, rounded)[1:]]


def threshold_text(op: str, threshold: str) -> str:
    return f"{OP_WORDS.get(op, op)} {threshold}"


def _holds(op: str, number: Decimal, limit: Decimal) -> bool:
    if op == OP_LT:
        return number < limit
    if op == OP_LE:
        return number <= limit
    if op == OP_GT:
        return number > limit
    return number >= limit


_REST_SHOWN = 12


def _finish_condition(
    out: Outcome, missing: list[str], reasons: dict[str, str], unit: str = "",
) -> Outcome:
    """Пропуски ряда указываем и при досрочном завершении проверки."""
    out.text = "\n".join(
        part for part in [out.text, _missing_line(missing, reasons), _unit_line(unit)] if part
    ).strip()
    if missing:
        out.literals.extend(missing)
        out.gaps.append("condition_periods_missing:" + ",".join(missing))
    return out


def condition_outcome(
    subject: str,
    op: str,
    threshold: str,
    series: Series,
    rounded: Callable[[str], str],
    reasons: dict[str, str] | None = None,
    *,
    source: str = SOURCE_QUESTION,
    unit: str = "",
    limits: dict[str, str] | None = None,
    limit_label: str = "",
    words: tuple[str, str] = ("", ""),
) -> Outcome:
    """Периоды ряда, где ``значение op порог``, с их значениями; «таких нет» с проверенным
    диапазоном; периоды без значения названы отдельно. Строгость — по оператору.

    Порог из книги — число (одна ячейка) или ряд ``limits`` (порог на каждый период, по оси
    ряда): ряд порогов должен покрывать все проверяемые периоды, иначе сравнивать построчно
    нечем — ответ говорит об этом (``condition_threshold_axes``). ``limit_label`` — подпись
    строки порога в книге.
    """
    reasons = reasons or {}
    if limits is not None:
        return _condition_by_series(
            subject, op, limits, limit_label, series, rounded, reasons, unit
        )
    limit = _decimal(threshold)
    values, missing = _split(series)
    out = Outcome()
    if limit is None:
        logger.warning("condition skipped reason=threshold_not_a_number op=%s", op)
        out.text = f"{subject}: порог «{threshold}» не число, сравнить нельзя."
        out.gaps = ["condition_threshold_invalid"]
        return _finish_condition(out, missing, reasons)
    if not values:
        logger.info(
            "condition done op=%s threshold_source=%s hits=0 checked=0", op, source
        )
        out.text = (
            f"{subject}: проверить условие «{threshold_text(op, threshold)}» нечем, значений нет."
        )
        out.gaps = ["condition_empty"]
        out.literals = [threshold]
        return _finish_condition(out, missing, reasons)
    hits = [(p, full) for p, number, full in values if _holds(op, number, limit)]
    if op == OP_GT and any(number == limit for _p, number, _f in values):
        # Ровно на пороге денег хватает, а «выше» не выполнено: слова вывода были бы неверны.
        words = ("", "")
    periods = [p for p, _n, _f in values]
    low = min(values, key=lambda item: item[1])[2]
    high = max(values, key=lambda item: item[1])[2]
    # Проверенный размах виден и при совпадениях, и при «таких нет»: порог не в тех единицах
    # (доли вместо процентов, тысячи вместо единиц) так заметен сразу.
    span = f"минимум {rounded(low)}, максимум {rounded(high)}"
    logger.info(
        "condition done op=%s threshold_source=%s hits=%d checked=%d",
        op, source, len(hits), len(values),
    )
    out.hits = [p for p, _full in hits]
    out.checked = len(values)
    head = f"{subject} {threshold_text(op, threshold)}"
    if limit_label:
        head += f" (порог — «{limit_label}» из книги)"
    rest = [(p, full) for p, number, full in values if not _holds(op, number, limit)]
    # «Хватает ли»: ноль - ни то ни другое, платежей или денег в этом периоде могло ещё не быть.
    zeros = [p for p, number, _f in values if not number] if words[0] and limit else []
    if zeros and len(zeros) == len(values):
        logger.info("condition skipped reason=all_zero op=%s checked=%d", op, len(values))
        out.hits, out.gaps = [], ["condition_empty"]
        where = "во всех периодах с данными" if missing else "во всех периодах"
        out.text = (
            f"{subject}: {where} ноль ({_span(zeros)}), вывода нет. "
            "В расчёте нет денег или нет платежей."
        )
        out.literals = [*zeros]
        return _finish_condition(out, missing, reasons)
    if zeros:
        out.hits = [p for p in out.hits if p not in zeros]
        hits = [item for item in hits if item[0] not in zeros]
        rest = [item for item in rest if item[0] not in zeros]
    if hits:
        body = "; ".join(f"{p} — {rounded(full)}" for p, full in hits)
        checked = f"проверено {len(values)}; {span}"
        text = (
            f"**{words[0]}:** {body} ({head}; {checked})." if words[0]
            else f"{head}: {body} ({checked})."
        )
        if 0 < len(rest) <= _REST_SHOWN:
            # Вывод по каждому периоду: где условие не выполнено, тоже видно без таблицы.
            other = f"**{words[1]}:**" if words[1] else f"Не {threshold_text(op, threshold)}:"
            text += f"\n\n{other} " + "; ".join(f"{p} — {rounded(v)}" for p, v in rest) + "."
            for _p, full in rest:
                out.calculations.extend(_record(full, rounded))
        elif not rest and words[1]:
            text += f"\n\n**{words[1]}:** таких периодов нет."
        for _p, full in hits:
            out.calculations.extend(_record(full, rounded))
    else:
        where = "там, где есть значения" if missing or zeros else "во всех периодах"
        lead = f"**{words[1]} {where}.** " if words[1] else ""
        text = (
            f"{lead}{head}: таких периодов нет "
            f"(проверено {len(values)}: {_span(periods)}; {span})."
        )
    if zeros:
        text += (
            f"\n\n**Ноль, вывода нет:** {_span(zeros)}. "
            "В расчёте тогда нет денег или ещё нет платежей."
        )
    out.calculations.extend([*_record(low, rounded), *_record(high, rounded)])
    out.literals = [threshold, str(len(hits)), str(len(values)), *periods]
    out.text = text
    out.calculations.append(
        {"ok": True, "result": str(len(hits)), "literals": [threshold], "compare": op}
    )
    return _finish_condition(out, missing, reasons, unit)


def _digits(text: str) -> list[str]:
    """Числа в подписи (она показана ответом как есть, сверка §5 принимает их как данные)."""
    return [text, *NUMBER.findall(text)] if text else []


def _condition_by_series(
    subject: str,
    op: str,
    limits: dict[str, str],
    label: str,
    series: Series,
    rounded: Callable[[str], str],
    reasons: dict[str, str],
    unit: str,
) -> Outcome:
    """Условие, где порог свой на каждый период (строка книги с осью)."""
    values, missing = _split(series)
    out = Outcome()
    if not values:
        logger.info("condition done op=%s threshold_source=book_series hits=0 checked=0", op)
        out.text = f"{subject}: проверить условие нечем, значений нет."
        out.gaps = ["condition_empty"]
        out.literals = [label]
        return _finish_condition(out, missing, reasons)
    uncovered = [p for p, _n, _f in values if _decimal(limits.get(p)) is None]
    if uncovered:
        logger.warning(
            "condition clarify reason=threshold_axes uncovered=%d checked=%d",
            len(uncovered), len(values),
        )
        out.text = (
            f"{subject}: порог «{label}» из книги задан не по всем периодам ряда (нет порога: "
            f"{', '.join(uncovered)}), сравнить по периодам нельзя. Назовите порог числом."
        )
        out.gaps = ["condition_threshold_axes"]
        out.literals = [label, *uncovered, *NUMBER.findall(label)]
        return _finish_condition(out, missing, reasons)
    hits = [
        (p, full, str(limits[p]))
        for p, number, full in values
        if _holds(op, number, _decimal(limits[p]) or Decimal(0))
    ]
    periods = [p for p, _n, _f in values]
    logger.info(
        "condition done op=%s threshold_source=book_series hits=%d checked=%d",
        op, len(hits), len(values),
    )
    head = f"{subject} {OP_WORDS.get(op, op)} порога «{label}» по периодам"
    if hits:
        body = "; ".join(
            f"{p} — {rounded(full)} (порог {rounded(limit)})" for p, full, limit in hits
        )
        text = f"{head}: {body} (проверено {len(values)})."
        for _p, full, limit in hits:
            out.calculations.extend([*_record(full, rounded), *_record(limit, rounded)])
    else:
        text = f"{head}: таких периодов нет (проверено {len(values)}: {_span(periods)})."
    out.hits = [p for p, _full, _limit in hits]
    out.checked = len(values)
    out.literals = [str(len(hits)), str(len(values)), *periods, *_digits(label)]
    out.text = text
    out.calculations.append(
        {"ok": True, "result": str(len(hits)), "literals": [], "compare": op}
    )
    return _finish_condition(out, missing, reasons, unit)
