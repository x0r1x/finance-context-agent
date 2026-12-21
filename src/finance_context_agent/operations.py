"""Операция над найденными значениями: слова вопроса и расчёт (docs/architecture.md §5, §8).

Часть вопроса — предмет, период, операция. Операция — закрытый список форм; слова ищутся только
вне подписей предметов и имён файлов (``parts.operator_text``), как слова агрегата и условия:
«Темп роста выручки» — подпись строки, а не просьба о приросте. Всё, что не из списка, операцией
не считается: вопрос остаётся чтением значений. Расчёт идёт через ``calculate``; не посчитанное
называется текстом и gap, а найденные значения без результата ответом не считаются.

Формы:
- ``change`` — изменение одной строки между двумя периодами (абсолют);
- ``change_percent`` — то же в процентах к базе;
- ``diff`` — разность двух строк по общим периодам («разница между A и B»); у одной строки —
  изменение между двумя периодами;
- ``share`` — доля первой строки во второй по общим периодам;
- ``first`` — «впервые»: первый период, где выполнено условие (условие считает ``aggregates``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import pairwise
from typing import Any

from finance_context_agent.aggregates import CALC_CAP, Outcome, Series, _decimal, _record
from finance_context_agent.calculate import calculate
from finance_context_agent.periods import compared_pair, period_spans, year_ranges
from finance_context_agent.text_numbers import scale_divisor

logger = logging.getLogger(__name__)

OP_CHANGE = "change"
OP_CHANGE_PERCENT = "change_percent"
OP_CHANGE_POINTS = "change_points"
# Существительное («рост», «изменение», «динамика»): операция, только если названы два периода.
OP_CHANGE_NOUN = "change_noun"
OP_DIFF = "diff"
OP_SHARE = "share"
OP_RATIO = "ratio"
OP_FIRST = "first"

# Вид CLM → вид операции вопроса. ``sum`` — агрегат, у него свой путь (``plan_ask``).
MODEL_KINDS = {
    "change": OP_CHANGE,
    "change_percent": OP_CHANGE_PERCENT,
    "ratio": OP_RATIO,
    "share": OP_SHARE,
    "first": OP_FIRST,
}

_FLAGS = re.IGNORECASE
# Только глаголы и «прирост»: существительные («изменение», «динамика», «рост») чаще подпись строки.
_CHANGE_WORDS = re.compile(
    r"(?<!\w)(?:прирост\w*|выр[оа]с\w*|подр[оа]с\w*|упал\w*|упа\w*|снизил\w*|сократил\w*|"
    r"увеличил\w*|уменьшил\w*|изменил\w*|подорожал\w*|подешевел\w*|"
    r"grew|fell|dropped|decreased|increased|changed)(?!\w)",
    _FLAGS,
)
_CHANGE_NOUNS = re.compile(
    r"(?<!\w)(?:рост(?:а|у|ом|е)?|падени\w*|изменени\w*|динамик\w*|growth)(?!\w)", _FLAGS
)
_WHY = re.compile(r"(?<!\w)(?:почему|отчего|зачем|why|из-за\s+чего)(?!\w)", _FLAGS)
_GROWTH_NOUN = re.compile(r"(?<!\w)прирост\w*", _FLAGS)
_PERCENT_WORDS = re.compile(
    r"(?<!\w)(?:(?:на\s+)?сколько\s+процент\w*|насколько\s+процент\w*|"
    r"процентн\w*\s+(?:прирост|рост|изменени|падени)\w*|"
    r"темп\w*\s+(?:роста|прироста|падения|изменения)|в\s+процентах|"
    r"percent(?:age)?\s+(?:change|growth)|growth\s+rate)(?!\w)",
    _FLAGS,
)
# Формальная единица разности долей, а не синоним относительного процента.
_PERCENT_POINTS = re.compile(
    r"(?<!\w)(?:процентн\w*\s+пункт\w*|п\s*\.\s*п\s*\.|percentage\s+points?)(?!\w)",
    _FLAGS,
)
# «на сколько» без «процентов»: просят и абсолют.
_ABSOLUTE_ASK = re.compile(
    r"(?<!\w)(?:(?:на\s+)?сколько|насколько)(?!\s+процент)(?!\w)|(?<!\w)абсолютн\w*", _FLAGS
)
_DIFF_WORDS = re.compile(
    r"(?<!\w)(?:разниц\w*|разност\w*|отличи\w*|отличает\w*|отклонени\w*|расхожден\w*|"
    r"(?:на\s+)?сколько\s+(?:\w+\s+){0,3}?(?:больше|меньше|выше|ниже)|"
    r"насколько\s+(?:\w+\s+){0,3}?(?:больше|меньше|выше|ниже)|difference|delta|gap\s+between)"
    r"(?!\w)",
    _FLAGS,
)
_SHARE_WORDS = re.compile(
    r"(?<!\w)(?:дол[яеюи]|удельн\w*\s+вес\w*|какой\s+процент|"
    r"сколько\s+процент\w*\s+(?:\w+\s+){0,4}?составля\w*|share\s+of|percent\s+of|"
    r"what\s+percent)(?!\w)",
    _FLAGS,
)
# Только явные обороты кратности. Существительное «отношение» слово операции не считается: оно
# чаще часть подписи («Отношение долга к капиталу»), а «Отношение A к B» без «во сколько раз»
# распознаёт CLM четвёртым вопросом роутера (``routing.OPERATION_CRITERIA``).
_RATIO_WORDS = re.compile(
    r"(?<!\w)(?:во\s+сколько\s+раз|how\s+many\s+times|ratio\s+of)(?!\w)",
    _FLAGS,
)
_FIRST_WORDS = re.compile(
    r"(?<!\w)(?:впервые|в\s+первый\s+раз|первый\s+раз|(?:for\s+the\s+)?first\s+time)(?!\w)", _FLAGS
)
_PATTERNS: dict[str, re.Pattern[str]] = {
    OP_CHANGE: _CHANGE_WORDS,
    OP_CHANGE_NOUN: _CHANGE_NOUNS,
    OP_CHANGE_PERCENT: _PERCENT_WORDS,
    OP_CHANGE_POINTS: _PERCENT_POINTS,
    OP_DIFF: _DIFF_WORDS,
    OP_SHARE: _SHARE_WORDS,
    OP_RATIO: _RATIO_WORDS,
    OP_FIRST: _FIRST_WORDS,
}
# Канонические слова части: слот ``operation`` пересобирает вопрос части из них.
CANON_OPERATION = {
    OP_CHANGE: "изменение",
    OP_CHANGE_NOUN: "изменение",
    OP_CHANGE_PERCENT: "изменение в процентах",
    OP_CHANGE_POINTS: "изменение в процентных пунктах",
    OP_DIFF: "разница",
    OP_SHARE: "доля",
    OP_RATIO: "во сколько раз",
    OP_FIRST: "впервые",
}


@dataclass(frozen=True)
class OperationMention:
    kind: str
    start: int
    end: int


def operation_mentions(question: str) -> list[OperationMention]:
    """Слова операции по порядку текста (``question`` — уже вне подписей: ``operator_text``).

    «На сколько процентов» — процент без абсолюта; «на сколько миллионов и на сколько процентов» —
    оба. Доля перекрывает «какой процент»: это не темп роста.
    """
    found = [
        OperationMention(kind, match.start(), match.end())
        for kind, pattern in _PATTERNS.items()
        for match in pattern.finditer(question)
    ]
    points = [item for item in found if item.kind == OP_CHANGE_POINTS]
    if points:
        found = [item for item in found if item.kind not in (OP_CHANGE, OP_CHANGE_NOUN, OP_DIFF)
                 and not (item.kind == OP_CHANGE_PERCENT and any(
                     item.start < p.end and p.start < item.end for p in points
                 ))]
    share = [item for item in found if item.kind in (OP_SHARE, OP_RATIO)]
    found = [
        item
        for item in found
        if not (
            item.kind in (OP_CHANGE, OP_CHANGE_NOUN, OP_CHANGE_PERCENT, OP_DIFF)
            and any(
                s.start <= item.start < s.end or item.start <= s.start < item.end for s in share
            )
        )
    ]
    kinds = {item.kind for item in found}
    if OP_CHANGE_PERCENT in kinds and not _ABSOLUTE_ASK.search(question):
        # «на сколько процентов упала»: слова изменения только называют направление.
        found = [item for item in found if item.kind not in (OP_CHANGE, OP_CHANGE_NOUN, OP_DIFF)]
    elif OP_CHANGE_PERCENT in kinds and not kinds & {
        OP_CHANGE, OP_CHANGE_NOUN, OP_CHANGE_POINTS, OP_DIFF,
    }:
        # «на сколько миллионов и на сколько процентов»: абсолют просят явно.
        found.append(OperationMention(OP_CHANGE, 0, 0))
    if _WHY.search(question):
        # «Почему выручка упала» — просьба объяснить, а не посчитать изменение.
        found = [item for item in found if item.kind not in (OP_CHANGE, OP_CHANGE_NOUN)]
    elif OP_CHANGE in kinds and not (
        _ABSOLUTE_ASK.search(question) or _GROWTH_NOUN.search(question)
    ):
        # Глагол без «на сколько» и «прироста» («выручка выросла в 2024?») — слабая форма:
        # считается, только если названы ровно два периода.
        found = [
            OperationMention(OP_CHANGE_NOUN, item.start, item.end) if item.kind == OP_CHANGE
            else item
            for item in found
        ]
    kinds = {item.kind for item in found}
    if OP_CHANGE in kinds:
        found = [item for item in found if item.kind != OP_CHANGE_NOUN]
    found.sort(key=lambda item: item.start)
    return found


# Операции, у которых ``operation_outcome`` ставит шаг ``calculate`` с полем ``operation``.
# ``first`` отвечает условие (``first_period_line``), существительное «рост» — операция только
# над двумя периодами и решает это путь: их ``coverage`` не требует.
STEPPED_OPERATIONS = frozenset({
    OP_CHANGE, OP_CHANGE_PERCENT, OP_CHANGE_POINTS, OP_DIFF, OP_SHARE, OP_RATIO,
})


def percentage_points_expression(unit: str) -> str:
    """FAS ratio уже доля; явно заданный масштаб процентов не умножаем повторно."""
    return {"ratio": "(b-a)*100", "percent": "b-a"}.get(unit, "")


def detect_operations(question: str) -> list[str]:
    """Виды операции вопроса без повторов, в порядке текста."""
    return list(dict.fromkeys(item.kind for item in operation_mentions(question)))


def strip_operation_words(question: str, mask: str | None = None) -> str:
    """Вопрос без слов операции (часть получает свои: ``with_operation``)."""
    found = question if mask is None else mask
    chars = list(question)
    for pattern in _PATTERNS.values():
        for match in pattern.finditer(found):
            chars[match.start() : match.end()] = " " * (match.end() - match.start())
    return " ".join("".join(chars).split())


def with_operation(question: str, kinds: list[str], mask: str | None = None) -> str:
    """Вопрос части: слова операции заменены её собственными (слот ``operation``)."""
    words = " и ".join(CANON_OPERATION[kind] for kind in kinds if kind in CANON_OPERATION)
    return f"{words} {strip_operation_words(question, mask)}".strip() if words else question


# --- Роли операндов: база и сравниваемые, любое число (docs/architecture.md §8) ---
# У доли, отношения и разности есть база (целое, знаменатель, точка отсчёта) и 1..N сравниваемых.
# Роли называет CLM по кандидатам, которых нашёл код (``routing.build_roles``); код проверяет их
# по книге: целое доли не противоречит структуре (аддитивная формула ячейки за каждый период).
# Нет ролей (CLM не отвечает, не уверена) и структура молчит — уточнение с кандидатами; порядок
# упоминания и связки речи роли не задают.
Span = tuple[int, int]

VIA_MODEL = "model"
# Роли предмета в плане CLM: база, сравниваемый, «упомянут, но не операнд».
ROLE_BASE = "base"
ROLE_COMPARED = "compared"
ROLE_MENTION = "mention"
ROLES = (ROLE_BASE, ROLE_COMPARED, ROLE_MENTION)


@dataclass(frozen=True)
class RolePlan:
    """План части от CLM: роль каждого кандидата и «вместе или по отдельности».

    ``roles`` — предмет → роль, только там, где решение CLM принято по порогам (``decide_margin``);
    ``unsure`` — предметы, чью роль CLM не назвала уверенно. ``together``: ``True`` — сравниваемые
    складываются и считаются против базы одной суммой, ``False`` — каждый отдельно, ``None`` —
    не уверена."""

    roles: dict[str, str] = field(default_factory=dict)
    unsure: tuple[str, ...] = ()
    together: bool | None = None
    verification: str = ""


@dataclass(frozen=True)
class OperandHints:
    """Что книга говорит о ролях операндов: доказанный состав итога по ячейке.

    ``parts_of`` — предмет → период → предметы, чьи ячейки того же периода входят в его
    аддитивную формулу. ``unread`` — почему структура прочитана не до конца (``depth``, ``reads``,
    ``failed``): уточнение называет это, а не молчит «не ясно, какая из строк целое»."""

    parts_of: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    unread: tuple[str, ...] = ()


@dataclass(frozen=True)
class PairPlan:
    """Пары (числитель или уменьшаемое, знаменатель или вычитаемое) по сравниваемым против базы.

    ``candidates`` непусто — роли не определены, ``reason`` объясняет; ``pairs`` тогда пуст.
    ``groups`` — сравниваемые, которые считаются вместе (CLM: «вместе»): имя суммы → её части.
    ``unread`` — почему структура книги прочитана не до конца (``OperandHints.unread``)."""

    pairs: tuple[tuple[str, str], ...] = ()
    via: str = ""
    candidates: tuple[str, ...] = ()
    reason: str = ""
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    unread: tuple[str, ...] = ()


def composed_of(
    inputs: dict[str, dict[str, frozenset[str]]], keys: dict[str, str]
) -> dict[str, dict[str, frozenset[str]]]:
    """Какие предметы входят в формулу каждого: по ячейке и периоду, по ``row_key``, не по подписи.

    ``inputs`` — предмет → период → ``row_key`` входов, доказанных аддитивной формулой ячейки
    (``graph._additive_inputs``); ``keys`` — предмет → его ``row_key``. Одноимённая строка другого
    листа — другой ``row_key`` и составом не считается."""
    owner = {key: name for name, key in keys.items() if key}
    found: dict[str, dict[str, frozenset[str]]] = {}
    for name, by_period in inputs.items():
        taken = {
            period: frozenset(owner[key] for key in row_keys if key in owner and owner[key] != name)
            for period, row_keys in by_period.items()
        }
        taken = {period: parts for period, parts in taken.items() if parts}
        if taken:
            found[name] = taken
    return found


def operand_hints(
    inputs: dict[str, dict[str, frozenset[str]]] | None = None,
    keys: dict[str, str] | None = None,
    unread: tuple[str, ...] = (),
) -> OperandHints:
    """Состав итогов по книге для проверки ролей (``inputs`` и ``keys`` — как у ``composed_of``)."""
    return OperandHints(composed_of(inputs or {}, keys or {}), unread)


def _structure_whole(
    names: list[str], parts_of: dict[str, dict[str, frozenset[str]]], periods: list[str]
) -> str | None:
    """Операнд, чья ячейка за каждый из ``periods`` складывается из всех остальных; единственный,
    иначе ``None``. Нет периодов расчёта — доказывать нечего."""
    if not periods:
        return None
    wholes = [
        name
        for name in names
        if all(
            parts_of.get(name, {}).get(period, frozenset())
            >= {other for other in names if other != name}
            for period in periods
        )
    ]
    return wholes[0] if len(wholes) == 1 else None


def _unclear(kind: str, names: list[str], reason: str, unread: tuple[str, ...] = ()) -> PairPlan:
    logger.info(
        "operation roles unclear kind=%s subjects=%d reason=%s unread=%s",
        kind, len(names), reason, ",".join(unread) or "-",
    )
    return PairPlan(candidates=tuple(names), reason=reason, unread=unread)


def operand_pairs(
    kind: str,
    names: list[str],
    hints: OperandHints,
    periods: list[str] | None = None,
    roles: RolePlan | None = None,
) -> PairPlan:
    """Пары операнда для доли, отношения и разности над ``names``.

    Решения, от которых зависит число (группировка, полярность, направление, база), берутся
    только из плана CLM (``roles``); структура книги (целое доли) план проверяет: CLM назвала
    базой не то целое, что доказано формулой, — уточнение (``conflict``). Нет плана или он
    неуверен — уточнение (``none_visible``, ``uncertain``), даже если структура целое доказала.
    Порядок упоминания и связки речи ролей не задают. Результат — по каждому
    сравниваемому против базы; у разности — сравниваемое минус база."""
    if len(names) < _TWO_PERIODS:
        return PairPlan(candidates=tuple(names), reason="few")
    plan = roles or RolePlan()
    active = [name for name in names if plan.roles.get(name) != ROLE_MENTION]
    if len(active) < _TWO_PERIODS:
        return _unclear(kind, names, "few_operands")
    whole = _structure_whole(active, hints.parts_of, periods or []) if kind == OP_SHARE else None
    named_base = [name for name in active if plan.roles.get(name) == ROLE_BASE]
    named_compared = [name for name in active if plan.roles.get(name) == ROLE_COMPARED]
    complete = not plan.unsure and len(named_base) + len(named_compared) == len(active)
    if complete:
        if len(named_base) != 1 or not named_compared:
            return _unclear(kind, names, "roles_shape")
        if whole is not None and named_base != [whole]:
            return _unclear(kind, names, "conflict")
        compared, base, via = named_compared, named_base, VIA_MODEL
    else:
        return _unclear(
            kind, names, "uncertain" if roles is not None else "none_visible",
            hints.unread if kind == OP_SHARE else (),
        )
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    if len(compared) > 1 and plan.together is None:
        return _unclear(kind, names, "together_unsure")
    if len(compared) > 1 and plan.together:
        group = " + ".join(compared)
        groups = ((group, tuple(compared)),)
        compared = [group]
    result = _pairs(kind, compared, base, via)
    return PairPlan(result.pairs, result.via, groups=groups)


def _pairs(kind: str, compared: list[str], base: list[str], via: str) -> PairPlan:
    """Пары по ролям: (сравниваемое, база) для долей, отношений и разностей."""
    pairs = tuple((item, whole) for item in compared for whole in base)
    logger.info("operation roles kind=%s via=%s pairs=%d", kind, via, len(pairs))
    return PairPlan(pairs=pairs, via=via)


# --- Расчёт ---

Rounded = Callable[[str], str]
_TWO_PERIODS = 2
_WHOLE_PERCENT = Decimal(100)
# Сколько кандидатов называет уточнение: длинный перечень не раздувает ответ.
_CANDIDATES_SHOWN = 8


def _cell(value: str, period: str, name: str) -> dict[str, Any]:
    return {"value": value, "value_status": "cached", "period_id": period, "row_key": name}


def _sign(full: str) -> str:
    return "+" if Decimal(full) > 0 else ""


def _scaled(full: str, divisor: int) -> str:
    """Нормализованное значение в шкале исходной ячейки (``divisor`` — её множитель)."""
    if divisor == 1:
        return full
    return format((Decimal(full) / divisor).normalize(), "f")


def _expr(expression: str, divisor: int) -> str:
    return expression if divisor == 1 else f"({expression})/{divisor}"


def _unit_of(units: dict[str, str], name: str, normalized: bool) -> tuple[str, int]:
    """Единица ряда для текста и множитель, на который делить нормализованные значения.

    Ряд из прошлого ответа уже в шкале ячейки (``normalized`` ложно): множитель 1, единица
    только подписывается."""
    unit = units.get(name, "")
    return unit, scale_divisor(unit) if normalized else 1


def _with_unit(text: str, unit: str) -> str:
    return f"{text} {unit}".strip()


def _fail(out: Outcome, text: str, gap: str, *, literals: list[str] | None = None) -> None:
    logger.warning("operation not_computed gap=%s", gap)
    out.text = "\n".join(part for part in (out.text, text) if part)
    out.gaps.append(gap)
    out.literals.extend(literals or [])


_CHANGE_KINDS = frozenset({OP_CHANGE, OP_CHANGE_PERCENT, OP_CHANGE_POINTS, OP_RATIO})
# shortcut: узкий список слов. Другие слова о каждом шаге не теряют шагов: они посчитаны всегда,
# но пустой год между концами тогда не станет пробелом ответа.
# «По каждой строке» и «по каждому показателю» - не шаги по годам: нужен сам год.
_EACH_STEP = re.compile(
    r"(?<!\w)(?:кажд\w*\s+(?:из\s+)?(?:год|лет|квартал|полугод|месяц|период)|ежегодн"
    r"|по\s+годам|год\s+к\s+году)",
    re.IGNORECASE,
)


def range_ends(question: str, kinds: list[str], series: Series) -> Series:
    """«На сколько вырос с 2019 по 2021»: концы названного промежутка - те самые два периода.

    Ряд не меняется, если промежуток не один или конца в ряду нет.
    """
    years, bad = year_ranges(question)
    spans = period_spans(question)
    if (
        _EACH_STEP.search(question) and len(spans) > 1 and set(kinds) <= _CHANGE_KINDS
        and compared_pair(question, spans)[0] == "listed"
    ):
        # «В 2019 и в 2020 год к году» - два перехода, а года перед первым в ряду нет.
        logger.info("operation range skipped reason=each_step periods=%d", len(series))
        return []
    if bad or len(years) < _TWO_PERIODS or len(spans) != 1 or not set(kinds) <= _CHANGE_KINDS:
        return series
    # По году, а не по паре: у дубля года пустое и число не сравниваются.
    ends = sorted((item for item in series if item[0] in (years[0], years[-1])), key=lambda i: i[0])
    # Дубль одного года - не два конца: изменение вышло бы ложным нулём.
    if [item[0] for item in ends] != [years[0], years[-1]]:
        logger.info("operation range skipped reason=no_ends found=%d", len(ends))
        # Длинный ряд остаётся целым: операция сама откажет по числу периодов. Из двух точек
        # не тех лет изменение за названный промежуток не посчитать.
        return series if len(series) > _TWO_PERIODS else []
    logger.info("operation range ends_of=%d", len(series))
    return ends


def change_outcome(
    question: str,
    kinds: list[str],
    names: list[str],
    series: dict[str, Series],
    units: dict[str, str],
    rounded: Rounded,
    **options: Any,
) -> Outcome:
    """Операции над рядами; изменение за промежуток лет - за весь срок и по каждому его году.

    «С 2019 по 2021» бывает вопросом и про итог, и про каждый год. Ответ называет оба числа с их
    годами и не выбирает за человека. Пробел в середине промежутка мешает ответу, только если
    шаги названы прямо («за каждый год»).
    """
    ends = {name: range_ends(question, kinds, values) for name, values in series.items()}
    out = operation_outcome(kinds, names, ends, units, rounded, **options)
    each = bool(_EACH_STEP.search(question))
    years = year_ranges(question)[0]
    lines: list[str] = []
    for name in names:
        if not ends.get(name):
            continue
        # Сортировка двух концов меняет порядок, но шаги добавляем только при сокращении ряда.
        if len(ends[name]) == len(series[name]):
            if years:
                logger.info("operation range steps skipped reason=no_reduction periods=%d",
                            len(series[name]))
            continue
        seen: dict[str, set[Any]] = {}
        for period, value in series[name]:
            seen.setdefault(period, set()).add(value)
        if any(len(found) > 1 for found in seen.values()):
            # У года два разных значения: какое верное, код не знает, шаги через него не считаем.
            logger.warning(
                "operation range steps skipped reason=duplicate_period periods=%d",
                sum(1 for found in seen.values() if len(found) > 1),
            )
            if each:
                out.gaps.append("operation_steps:duplicate_period")
                out.text = f"{out.text}\nПо годам не считаю: у одного года два разных значения."
            continue
        values = dict(series[name])
        for pair in pairwise(years):
            step = operation_outcome(
                kinds, [name], {name: [(year, values.get(year)) for year in pair]}, units, rounded,
                **options,
            )
            lines.append(step.text)
            out.calculations.extend(step.calculations)
            out.literals.extend(step.literals)
            if step.gaps:
                logger.warning("operation step not_computed gaps=%d asked=%s", len(step.gaps), each)
            if each:
                out.gaps.extend(gap for gap in step.gaps if gap not in out.gaps)
                out.operation_facts.extend(step.operation_facts)
                out.operation_required.extend(step.operation_required)
    if lines:
        out.text = "\n".join([out.text, "По годам:", *lines])
        logger.info("operation range steps=%d asked=%s", len(lines), each)
    return out


def _change(
    subject: str,
    series: Series,
    kinds: list[str],
    rounded: Rounded,
    out: Outcome,
    *,
    operands: bool = False,
    unit: str = "",
    divisor: int = 1,
    points_unit: str = "",
) -> None:
    """Изменение между двумя периодами ряда: абсолют и процент к базе.

    ``unit`` и ``divisor``: единица ряда и множитель шкалы исходных ячеек; абсолют и значения
    показаны в шкале источника («+36 млн.»), процент и кратность от шкалы не зависят.
    ``operands``: слово операции не называет, что менялось («отклонение», «разница»), и других
    операндов (второй строки, листа или сценария) нет: два периода — единственная надежда, и если
    их не два, ответ говорит, что сравнивать не с чем.
    """
    periods = [period for period, _v in series]
    if len(series) != _TWO_PERIODS and operands:
        _fail(
            out,
            f"Не понял, что с чем сравнить по «{subject}». Нужны два периода, две строки или два "
            "листа или сценария (например, план и факт), а в вопросе их нет.",
            "operation_operands_missing",
            literals=periods,
        )
        return
    if len(series) != _TWO_PERIODS:
        _fail(
            out,
            f"{subject}: для изменения нужны ровно два периода, в вопросе их {len(series)}; "
            "назовите начальный и конечный." if series else
            f"{subject}: не понял, какие периоды сравнить и какой из них база; назовите их так: "
            "«с … по …».",
            f"operation_periods:{len(series)}",
            literals=[str(len(series)), *periods],
        )
        return
    (first_p, first_v), (second_p, second_v) = series
    first, second = _decimal(first_v), _decimal(second_v)
    missing = [p for p, n in ((first_p, first), (second_p, second)) if n is None]
    if missing:
        _fail(
            out,
            f"{subject}: изменение не посчитано, нет значения за {', '.join(missing)} "
            "(ячейка пуста или значение не найдено).",
            "operation_value_missing:" + ",".join(missing),
            literals=periods,
        )
        return
    cells = {
        "a": _cell(str(first_v), first_p, subject),
        "b": _cell(str(second_v), second_p, subject),
    }
    lines: list[str] = []
    calcs: list[dict[str, Any]] = []
    done_kinds: list[str] = []
    if OP_CHANGE in kinds or OP_DIFF in kinds:
        done = calculate(_expr("b-a", divisor), cells)
        if not done.get("ok"):
            _fail(out, f"{subject}: изменение не посчитано ({done.get('reason')}).",
                  "operation_not_computed", literals=periods)
            return
        full = str(done["result"])
        calcs += [done, *_record(full, rounded)[1:]]
        done_kinds.extend(kind for kind in kinds if kind in (OP_CHANGE, OP_DIFF))
        out.operation_facts.extend({
            "kind": kind, "subjects": [subject], "period": f"{first_p}/{second_p}",
            "value": full, "calculation": done,
        } for kind in done_kinds)
        lines.append(
            f"{subject}: с {first_p} по {second_p} изменение "
            f"{_with_unit(_sign(full) + rounded(full), unit)} "
            f"({first_p}: {_with_unit(rounded(_scaled(str(first_v), divisor)), unit)}, "
            f"{second_p}: {_with_unit(rounded(_scaled(str(second_v), divisor)), unit)})."
        )
    if OP_RATIO in kinds:
        assert first is not None
        done = calculate("b/a", cells) if first != 0 else {"ok": False}
        if not done.get("ok"):
            _fail(out, f"{subject}: кратность не определена, база ({first_p}) равна нулю.",
                  "operation_zero_base", literals=periods)
        else:
            full = str(done["result"])
            calcs += [done, *_record(full, rounded)[1:]]
            done_kinds.append(OP_RATIO)
            out.operation_facts.append({
                "kind": OP_RATIO, "subjects": [subject], "period": f"{first_p}/{second_p}",
                "value": full, "calculation": done,
            })
            lines.append(f"{subject}: {second_p} к {first_p} — в {rounded(full)} раз.")
    if OP_CHANGE_POINTS in kinds:
        expression = percentage_points_expression(points_unit)
        if not expression:
            _fail(out, f"{subject}: не подтверждена шкала для разницы в п.п.",
                  "operation_points_unit", literals=periods)
        else:
            done = calculate(expression, cells)
            if not done.get("ok"):
                _fail(out, f"{subject}: разница в п.п. не посчитана ({done.get('reason')}).",
                      "operation_not_computed", literals=periods)
            else:
                full = str(done["result"])
                calcs += [done, *_record(full, rounded)[1:]]
                done_kinds.append(OP_CHANGE_POINTS)
                out.operation_facts.append({
                    "kind": OP_CHANGE_POINTS, "subjects": [subject],
                    "period": f"{first_p}/{second_p}", "value": full, "calculation": done,
                })
                lines.append(
                    f"{subject}: с {first_p} по {second_p} изменение "
                    f"{_sign(full)}{rounded(full)} п.п."
                )
    if OP_CHANGE_PERCENT in kinds:
        assert first is not None
        if first == 0:
            _fail(out, f"{subject}: процент роста не определён, база ({first_p}) равна нулю.",
                  "operation_zero_base", literals=periods)
        elif first < 0:
            _fail(out, f"{subject}: процент роста не определён, база ({first_p}) отрицательная.",
                  "operation_negative_base", literals=periods)
        else:
            done = calculate("(b-a)/a*100", cells)
            if not done.get("ok"):
                _fail(out, f"{subject}: процент не посчитан ({done.get('reason')}).",
                      "operation_not_computed", literals=periods)
            else:
                full = str(done["result"])
                calcs += [done, *_record(full, rounded)[1:]]
                done_kinds.append(OP_CHANGE_PERCENT)
                out.operation_facts.append({
                    "kind": OP_CHANGE_PERCENT, "subjects": [subject],
                    "period": f"{first_p}/{second_p}",
                    "value": full, "calculation": done,
                })
                lines.append(
                    f"{subject}: с {first_p} по {second_p} изменение в процентах "
                    f"{_sign(full)}{rounded(full)}%."
                )
    for value in (str(first_v), str(second_v)):
        calcs.extend(_record(value, rounded))
        if divisor != 1:
            calcs.extend(_record(_scaled(value, divisor), rounded))
    out.text = "\n".join(part for part in (out.text, *lines) if part)
    out.calculations.extend(calcs)
    out.literals.extend(periods)
    out.done = out.done or bool(calcs)
    out.kinds_done.extend(kind for kind in done_kinds if kind not in out.kinds_done)
    if done_kinds:
        out.calc_steps.append((",".join(done_kinds), (subject,)))
    logger.info("operation done kind=%s periods=2 subjects=1", "+".join(kinds))


def _pair(
    names: list[str],
    series: dict[str, Series],
    units: dict[str, str],
    kind: str,
    rounded: Rounded,
    out: Outcome,
    *,
    normalized: bool = False,
    via: str = "",
    operands: tuple[str, ...] = (),
) -> None:
    """Разность или доля двух строк по общим периодам.

    Единица строк одна (иначе ``operation_units_differ``): значения и разность показаны в шкале
    исходных ячеек с единицей; доля и кратность — безразмерные."""
    first, second = names[0], names[1]
    subject = tuple(operands or (first, second))
    own = {
        period: {"kind": kind, "subjects": list(subject), "period": period}
        for period, _ in series[first]
    }
    out.operation_facts.extend(own.values())
    if units.get(first, "") != units.get(second, ""):
        _fail(
            out,
            f"«{first}» и «{second}» в разных единицах ({units.get(first) or 'без шкалы'} и "
            f"{units.get(second) or 'без шкалы'}): не считаю.",
            "operation_units_differ",
        )
        for fact in own.values():
            fact["gap"] = "operation_units_differ"
        return
    unit, divisor = _unit_of(units, first, normalized)
    by_second = dict(series[second])
    rows: list[str] = []
    missing: list[str] = []
    calcs: list[dict[str, Any]] = []
    periods: list[str] = []
    zero: list[str] = []
    shares: dict[str, Decimal] = {}
    if len(series[first]) > CALC_CAP:
        # Хвост рядов за потолком не считается молча: называется и ставит gap.
        cut = [period for period, _v in series[first][CALC_CAP:]]
        for period in cut:
            own[period]["gap"] = "operation_periods_cut"
        logger.warning("operation pair periods cut cap=%d dropped=%d", CALC_CAP, len(cut))
        _fail(out, f"«{first}» и «{second}»: расчёт идёт не больше чем по {CALC_CAP} периодам, "
              f"не посчитаны: {', '.join(cut)}.", "operation_periods_cut", literals=cut)
    for period, a_value in series[first][:CALC_CAP]:
        b_value = by_second.get(period)
        if _decimal(a_value) is None or _decimal(b_value) is None:
            missing.append(period)
            own[period]["gap"] = "operation_value_missing"
            continue
        cells = {"a": _cell(str(a_value), period, first), "b": _cell(str(b_value), period, second)}
        expression = {OP_DIFF: _expr("a-b", divisor), OP_SHARE: "a/b*100", OP_RATIO: "a/b"}[kind]
        done = calculate(expression, cells)
        if not done.get("ok"):
            if done.get("reason") == "деление на ноль":
                zero.append(period)
                own[period]["gap"] = "operation_zero_base"
            else:
                missing.append(period)
                own[period]["gap"] = "operation_value_missing"
            continue
        full = str(done["result"])
        own[period].update(value=full, calculation=done)
        shares[period] = Decimal(full)
        calcs += [done, *_record(full, rounded)[1:]]
        for value in (str(a_value), str(b_value)):
            calcs.extend(_record(value, rounded))
            if divisor != 1:
                calcs.extend(_record(_scaled(value, divisor), rounded))
        periods.append(period)
        a_shown = _with_unit(rounded(_scaled(str(a_value), divisor)), unit)
        b_shown = _with_unit(rounded(_scaled(str(b_value), divisor)), unit)
        shown = {
            OP_DIFF: _with_unit(f"{_sign(full)}{rounded(full)}", unit),
            OP_SHARE: f"{rounded(full)}%",
            OP_RATIO: f"в {rounded(full)} раз",
        }[kind]
        rows.append(f"| {period} | {a_shown} | {b_shown} | {shown} |")
    over = [
        period
        for period, share in shares.items()
        if kind == OP_SHARE and share > _WHOLE_PERCENT
    ]
    if zero:
        what = "Отношение" if kind == OP_RATIO else "Доля"
        ending = "не определено" if kind == OP_RATIO else "не определена"
        _fail(out, f"{what} «{first}» к «{second}» {ending}: «{second}» равна нулю за "
              f"{', '.join(zero)}.", "operation_zero_base", literals=zero)
    if missing:
        # Пара названа своими операндами: у соседней пары своя причина, одинаковые не схлопываются.
        _fail(out, f"«{first}» и «{second}»: нет значения за {', '.join(missing)}.",
              f"operation_value_missing:{','.join(missing)}|{first}|{second}", literals=missing)
    if not rows:
        if not (zero or missing):
            _fail(out, f"У «{first}» и «{second}» нет общих периодов.",
                  "operation_no_common_period")
        return
    head = {
        OP_DIFF: f"разность ({first} − {second})",
        OP_SHARE: f"доля ({first} от {second})",
        OP_RATIO: f"во сколько раз ({first} к {second})",
    }[kind]
    head = f"| Период | {first} | {second} | {head}"
    table = "\n".join((head + " |", "| --- | --- | --- | --- |", *rows))
    out.text = "\n\n".join(part for part in (out.text, table) if part)
    if over:
        # Часть больше целого не прячется: оговорка в ответе и WARNING в логе. Роли названы
        # структурой книги или связкой вопроса — «доля факта от плана» больше 100% бывает верной,
        # gap не ставим. Роли пришли не оттуда (порядок, прошлый ход) — вероятна перестановка,
        # ответ неудовлетворителен: ``operation_roles_unverified``.
        listed = ", ".join(over)
        logger.warning(
            "operation share over_whole periods=%d kind=%s via=%s", len(over), kind, via or "-"
        )
        if via != VIA_MODEL:
            out.gaps.append("operation_roles_unverified")
        out.text += (
            f"\nДоля больше 100% за {listed}: «{first}» больше «{second}». Проверьте, что "
            f"целое — «{second}»."
        )
        out.literals.extend(over)
    out.calculations.extend(calcs)
    out.literals.extend(periods)
    out.done = True
    if kind not in out.kinds_done:
        out.kinds_done.append(kind)
    out.calc_steps.append((kind, operands or (first, second)))
    logger.info("operation done kind=%s periods=%d subjects=2", kind, len(periods))


_UNCLEAR_FORMS = {
    OP_SHARE: ("целое (база доли), а какие части", "«доля A и B в C»"),
    OP_RATIO: ("знаменатель, а какие числители", "«во сколько раз A больше B и C»"),
    OP_DIFF: ("точка отсчёта, а какие сравниваются", "«насколько A и B отличаются от C»"),
}


_UNREAD_TEXT = {
    "depth": "Структуру книги не удалось прочитать глубже лимита глубины, целое по формулам "
    "не доказано.",
    "reads": "Структуру книги не удалось прочитать до конца: лимит чтений промежуточных строк, "
    "целое по формулам не доказано.",
    "failed": "Формулу промежуточной строки не удалось прочитать (сбой чтения), целое по "
    "формулам не доказано.",
}


def _unclear_text(kind: str, names: list[str], reason: str, unread: tuple[str, ...] = ()) -> str:
    """Уточнение с кандидатами: каждый из названных может быть базой, порядок не угадываем."""
    what, example = _UNCLEAR_FORMS[kind]
    listed = ", ".join(f"«{name}»" for name in names[:_CANDIDATES_SHOWN])
    if len(names) > _CANDIDATES_SHOWN:
        listed += f" и ещё {len(names) - _CANDIDATES_SHOWN}"
    if reason == "together_unsure":
        return (
            f"Не ясно, считать строки {listed} вместе (их сумму) или каждую отдельно. "
            "Назовите, например «по каждой отдельно» или «вместе»."
        )
    head = (
        "Структура книги и разбор вопроса называют разное целое. "
        if reason == "conflict"
        else ""
    )
    why = " ".join(_UNREAD_TEXT[item] for item in unread if item in _UNREAD_TEXT)
    return (
        f"{head}{why + ' ' if why else ''}Не ясно, какая из строк {what}: {listed}. "
        f"Назовите роли, например {example}."
    )


def _candidate_literals(count: int) -> list[str]:
    """Числа, которые уточнение называет само: сколько строк, потолок показа и остаток."""
    shown = [str(count), str(_CANDIDATES_SHOWN)]
    if count > _CANDIDATES_SHOWN:
        shown.append(str(count - _CANDIDATES_SHOWN))
    return shown


def _sum_series(parts: list[Series]) -> Series:
    """Ряд суммы сравниваемых по периодам первого; нет значения у любой части — нет у суммы."""
    totals: list[tuple[str, str | None]] = []
    for period, _value in parts[0]:
        numbers = [_decimal(dict(part).get(period)) for part in parts]
        totals.append(
            (period, None if any(n is None for n in numbers) else str(sum(numbers, Decimal(0))))  # type: ignore[arg-type]
        )
    return totals


def _common_periods(names: list[str], series: dict[str, Series]) -> list[str]:
    """Периоды, за которые значения есть у всех предметов: за них считается расчёт."""
    if not names:
        return []
    have = [{period for period, value in series.get(name, []) if _decimal(value) is not None}
            for name in names]
    return [period for period, _v in series.get(names[0], []) if all(period in h for h in have)]


def operation_outcome(
    kinds: list[str],
    names: list[str],
    series: dict[str, Series],
    units: dict[str, str],
    rounded: Rounded,
    *,
    roles: RolePlan | None = None,
    normalized: bool = False,
    hints: OperandHints | None = None,
    points_units: dict[str, str] | None = None,
) -> Outcome:
    """Операции ``kinds`` над рядами предметов ``names``.

    ``units`` — единица ряда («млн.», «тыс. USD»); результат и значения идут с ней. ``normalized``:
    значения рядов нормализованы (полные числа), показать их надо в шкале ячеек; ложно — ряд уже
    в шкале ячеек (значения прошлого ответа).

    ``roles`` — план CLM (``RolePlan``); ``hints`` — состав итогов по книге: по ним
    ``operand_pairs`` находит базу и сравниваемых и проверяет одно другим. Без плана и без
    доказанного целого роли не видны — уточнение, порядок предметов их не задаёт.

    ``first`` здесь не считается: его даёт условие (``first_period_line``).
    """
    out = Outcome()
    wanted = [kind for kind in kinds if kind != OP_FIRST]
    if not wanted:
        return out
    if OP_CHANGE_NOUN in wanted:
        two = all(len(series.get(name, [])) == _TWO_PERIODS for name in names)
        logger.info("operation noun %s", "as_change" if two else "skipped_not_two_periods")
        wanted = [OP_CHANGE if kind == OP_CHANGE_NOUN and two else kind for kind in wanted]
        wanted = [kind for kind in wanted if kind != OP_CHANGE_NOUN]
        if not wanted:
            return out
    pair_kinds = [kind for kind in wanted if kind in (OP_DIFF, OP_SHARE, OP_RATIO)]
    # «Разница» без глагола изменения: операнды не названы, а второй строки нет.
    diff_only = OP_DIFF in wanted and OP_CHANGE not in wanted and len(names) < _TWO_PERIODS
    if len(names) < _TWO_PERIODS:
        # Одна строка: «разница» — изменение между двумя периодами, «во сколько раз» — кратность.
        wanted = [OP_CHANGE if kind == OP_DIFF else kind for kind in wanted]
        pair_kinds = [kind for kind in pair_kinds if kind == OP_SHARE]
    for kind in pair_kinds:
        if len(names) < _TWO_PERIODS:
            _fail(
                out,
                f"Для операции над строками нужно назвать минимум две, найдено {len(names)}.",
                f"operation_subjects:{len(names)}",
                literals=[str(len(names))],
            )
            continue
        if roles is not None and roles.verification == "error":
            _fail(out, "Сервис выбора недоступен. Повторите запрос позже.",
                  "clm_unavailable:reference_roles")
            continue
        plan = operand_pairs(
            kind, names, hints or OperandHints(), _common_periods(names, series), roles
        )
        if plan.candidates:
            _fail(out, _unclear_text(kind, list(plan.candidates), plan.reason, plan.unread),
                  "operation_base_unclear",
                  literals=_candidate_literals(len(plan.candidates)))
            continue
        shown_series, shown_units = dict(series), dict(units)
        grouped = dict(plan.groups)
        for group, parts in plan.groups:
            if len({units.get(part, "") for part in parts}) > 1:
                _fail(out, f"Строки «{group}» в разных единицах: сумму не считаю.",
                      "operation_units_differ")
                continue
            shown_series[group] = _sum_series([series[part] for part in parts])
            shown_units[group] = units.get(parts[0], "")
        for numerator, denominator in plan.pairs:
            if numerator in grouped and numerator not in shown_series:
                continue
            operands = [*grouped.get(numerator, (numerator,)), denominator]
            out.operation_required.extend({
                "kind": kind, "subjects": operands, "period": period,
            } for period, _ in shown_series[numerator])
            _pair(
                [numerator, denominator], shown_series, shown_units, kind, rounded, out,
                normalized=normalized, via=plan.via,
                operands=tuple(operands),
            )
    if len(names) >= _TWO_PERIODS:
        wanted = [kind for kind in wanted if kind != OP_RATIO]
    change_kinds = [kind for kind in wanted if kind in {
        OP_CHANGE, OP_CHANGE_PERCENT, OP_CHANGE_POINTS, OP_RATIO,
    }]
    if change_kinds:
        for name in names:
            unit, divisor = _unit_of(units, name, normalized)
            periods = [period for period, _ in series[name]]
            key = "/".join(periods) if len(periods) == _TWO_PERIODS else "*"
            expected = [
                {"kind": kind, "subjects": [name], "period": key} for kind in change_kinds
            ]
            out.operation_required.extend(expected)
            before = len(out.gaps)
            _change(
                name, series[name], change_kinds, rounded, out,
                operands=diff_only, unit=unit, divisor=divisor,
                points_unit=(points_units or {}).get(name, ""),
            )
            # Отказ относится к этому ряду и окну, а не к результату другой операции.
            reasons = out.gaps[before:]
            if reasons:
                for item in expected:
                    kind = item["kind"]
                    already = any(
                        fact["kind"] == kind and fact["subjects"] == [name]
                        and fact["period"] == key for fact in out.operation_facts
                    )
                    if not already:
                        out.operation_facts.append({**item, "gap": reasons[0]})
    out.text = out.text.strip()
    out.gaps = list(dict.fromkeys(out.gaps))
    return out


def first_period_line(subject: str, series: Series, hits: list[str], checked: int) -> Outcome:
    """«Впервые»: первый период из ``hits`` (периоды условия по порядку ряда)."""
    out = Outcome()
    if not hits:
        out.text = f"{subject}: условие не выполнено ни в одном из {checked} проверенных периодов."
        out.literals = [str(checked)]
        logger.info("operation done kind=first hit=none checked=%d", checked)
        return out
    first = hits[0]
    order = [period for period, _v in series]
    before_missing = [
        period
        for period, value in series[: order.index(first) if first in order else 0]
        if value is None
    ]
    out.text = f"{subject}: впервые условие выполнено в периоде {first}."
    out.literals = [first]
    if before_missing:
        out.text += f" До него нет значения за {', '.join(before_missing)}: «впервые» не проверено."
        out.gaps.append("operation_first_unverified:" + ",".join(before_missing))
        out.literals.extend(before_missing)
        logger.warning("operation first unverified missing=%d", len(before_missing))
    logger.info("operation done kind=first hit=yes checked=%d", checked)
    return out
