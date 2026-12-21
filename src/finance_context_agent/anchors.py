"""Периоды словами: опорные точки из осей парсера, выбор CLM, смещение, гранулярность.

Правило по данным (docs/architecture.md §8, «Периоды, агрегаты и условия»): из осей книги строятся
опорные точки — первый и последний период оси и первый, последний и все периоды каждой отметки
(флага), которая хоть раз включена; фаз («строительство», «эксплуатация») парсер отдельным полем
не отдаёт, их роль играют флаги. Какую точку
называет вопрос, решает CLM выбором из этих точек плюс «никакой» (``choose_anchor``); списка фраз
(«первый операционный год», «начало погашения») нет, невиданная книга и невиданная фраза идут тем
же путём. Порядковое смещение («второй год эксплуатации», «последние три года») — от выбранной
точки по порядку периодов оси. Слова-признаки периода, месяцы и числительные — закрытый список
языковых операторов (грамматика), он лежит здесь и нигде больше.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import MAX_OPTIONS, Margins, decide_margin
from finance_context_agent.periods import MONTH_NAMES, PERIOD_TOKEN, YEAR, canonicalize
from finance_context_agent.select import without_file_names

logger = logging.getLogger(__name__)

NONE_KEY = "none"
ANCHOR_QUESTION = "anchor"
ANCHOR_INSTRUCTIONS = "Какой период или отрезок времени называет вопрос?"
_NONE_TEXT = "ни один из перечисленных периодов в вопросе не назван"
# Одна опция — «никакой», остальным место в протоколе.
OPTIONS_CAP = MAX_OPTIONS - 1
CACHE_LIMIT = 512


@dataclass(frozen=True)
class Anchor:
    """Опорная точка (один период) или отрезок (первый и последний) оси."""

    id: str
    label: str
    keys: tuple[str, ...]
    axis: str = ""

    @property
    def is_span(self) -> bool:
        """Отрезок от первого до последнего периода оси (``axis_all``); ``flag_all`` — набор."""
        return len(self.keys) == 2 and self.id.split("@", 1)[0] == "axis_all"


def _periods(axis: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in (axis.get("periods") or []) if isinstance(p, dict) and p.get("period_key")]


def _selected(axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...]) -> list[dict]:
    clean = [axis for axis in axes if isinstance(axis, dict)]
    wanted = set(axis_ids)
    own = [axis for axis in clean if axis.get("id") in wanted] if wanted else []
    if not own:
        return clean
    # Соседняя ось с теми же периодами несёт отметки (флаги) для оси, у которой их нет:
    # строки «Debt service» живут на одной оси, а «начало погашения» отмечено на другой.
    signature = [p.get("period_key") for p in _periods(own[0])]
    siblings = [
        axis for axis in clean
        if axis not in own and signature
        and [p.get("period_key") for p in _periods(axis)] == signature
    ]
    return [*own, *siblings]


def axis_keys(axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...] = ()) -> list[str]:
    """Ключи периодов в порядке оси: первая подходящая ось, где они есть."""
    for axis in _selected(axes, axis_ids):
        keys = [str(p["period_key"]) for p in _periods(axis)]
        if keys:
            return keys
    return []


def axis_grain(axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...] = ()) -> str:
    for axis in _selected(axes, axis_ids):
        if axis.get("grain"):
            return str(axis["grain"])
    return ""


# Порядок отбора при потолке: сначала концы осей, потом начало каждой отметки, потом конец, потом
# весь набор периодов отметки.
_TIERS = {"axis_first": 0, "axis_last": 0, "axis_all": 0, "flag_first": 1, "flag_last": 2,
          "flag_all": 3}


def _span_label(members: list[str], order: list[str]) -> str:
    """Периоды отметки: ``первый–последний``, а с пропусками внутри — перечнем (или числом)."""
    positions = [order.index(key) for key in members if key in order]
    if positions and positions == list(range(positions[0], positions[0] + len(positions))):
        return f"{members[0]}–{members[-1]}"
    if len(members) <= 6:
        return ", ".join(members)
    return f"{members[0]}…{members[-1]}, всего {len(members)}"


def build_anchors(
    axes: list[dict[str, Any]],
    axis_ids: list[str] | tuple[str, ...] = (),
    *,
    cap: int = OPTIONS_CAP,
) -> list[Anchor]:
    """Опорные точки осей ``axis_ids`` (нет такой оси — всех осей книги), не больше ``cap``.

    Одна и та же точка двух осей с разными периодами («первый период ряда» у годовой оси и у
    модельной) не теряется: у второй id получает хвост ``@<ось>``. ``flag_all`` — ровно
    периоды отметки, а не отрезок от первого до последнего. Потолок режет с конца по ярусам:
    концы осей, потом начала отметок, потом концы, потом наборы (WARNING с числом).
    """
    found: dict[str, Anchor] = {}

    def add(anchor_id: str, label: str, keys: tuple[str, ...], axis: str) -> None:
        taken = found.get(anchor_id)
        if taken is not None:
            if taken.keys == keys:
                return
            anchor_id = f"{anchor_id}@{axis}"
        found.setdefault(anchor_id, Anchor(anchor_id, label, keys, axis))

    for axis in _selected(axes, axis_ids):
        periods = _periods(axis)
        keys = [str(p["period_key"]) for p in periods]
        if not keys:
            continue
        axis_id = str(axis.get("id") or "")
        add("axis_first", f"первый период ряда: {keys[0]}", (keys[0],), axis_id)
        add("axis_last", f"последний период ряда: {keys[-1]}", (keys[-1],), axis_id)
        if len(keys) > 1:
            add("axis_all", f"весь ряд: {keys[0]}–{keys[-1]}", (keys[0], keys[-1]), axis_id)
        flags: dict[str, list[str]] = {}
        for period in periods:
            for name, on in (period.get("flags") or {}).items():
                if on:
                    flags.setdefault(str(name), []).append(str(period["period_key"]))
        for name, members in flags.items():
            add(f"flag_first:{name}", f"первый период с отметкой «{name}»: {members[0]}",
                (members[0],), axis_id)
            if len(members) > 1:
                add(f"flag_last:{name}", f"последний период с отметкой «{name}»: {members[-1]}",
                    (members[-1],), axis_id)
                add(f"flag_all:{name}", f"все периоды с отметкой «{name}»: "
                    f"{_span_label(members, keys)}", tuple(members), axis_id)
    anchors = sorted(
        found.values(), key=lambda item: _TIERS.get(item.id.split(":")[0].split("@")[0], 9)
    )
    if len(anchors) > cap:
        logger.warning("period anchor options_cut total=%d cap=%d", len(anchors), cap)
        anchors = anchors[:cap]
    return anchors


def anchor_keys(anchor: Anchor, axes: list[dict[str, Any]]) -> list[str]:
    """Периоды точки или отрезка в порядке оси."""
    if not anchor.is_span:
        return list(anchor.keys)
    order = axis_keys(axes, [anchor.axis] if anchor.axis else [])
    first, last = anchor.keys
    if first in order and last in order:
        return order[order.index(first) : order.index(last) + 1]
    return list(anchor.keys)


# --- Выбор CLM ---


@dataclass(frozen=True)
class AnchorChoice:
    """Исход выбора: ``chosen`` / ``none`` / ``unsure`` (``options``: ближайшие) / ``failed`` /
    ``unavailable`` (CLM нет)."""

    status: str
    anchor: Anchor | None = None
    options: tuple[Anchor, ...] = ()


async def choose_anchor(
    ranker: Any,
    question: str,
    anchors: list[Anchor],
    margins: Margins,
    cache: OrderedDict[tuple[str, str, tuple[str, ...]], AnchorChoice] | None = None,
    model: str = "",
    *,
    on_error: Callable[[ModelError], None] | None = None,
) -> AnchorChoice:
    """Какую точку называет фраза: один запрос CLM, варианты — точки книги и «никакой».

    Нет точек — CLM не зовётся. Исход ``chosen`` при тех же точках и той же модели берётся из
    ``cache`` (общая фраза у нескольких частей — один запрос, как в формуле времени
    ``Settings.periods_worst``). «Никакой», неуверенность и сбой в кэш не идут: другая модель или
    повтор могут ответить иначе, а закреплённый отказ не отличить от ошибки. Кэш ограничен
    (вытесняется давно не нужное, а не очищается целиком). Каждый исход — строка лога без текста
    вопроса.
    """
    signature = (model, " ".join(question.casefold().split()),
                 tuple(f"{a.id}={a.keys}" for a in anchors))
    if cache is not None and signature in cache:
        cache.move_to_end(signature)
        logger.info("period anchor cached status=%s", cache[signature].status)
        return cache[signature]
    choice = await _choose_anchor(ranker, question, anchors, margins, on_error)
    if cache is not None and choice.status == "chosen":
        cache[signature] = choice
        if len(cache) > CACHE_LIMIT:
            cache.popitem(last=False)
            logger.info("period anchor cache evicted limit=%d", CACHE_LIMIT)
    return choice


async def _choose_anchor(
    ranker: Any, question: str, anchors: list[Anchor], margins: Margins,
    on_error: Callable[[ModelError], None] | None,
) -> AnchorChoice:
    if not anchors:
        logger.info("period anchor none reason=no_anchors_in_book")
        return AnchorChoice("none")
    if ranker is None:
        logger.warning("period anchor failed reason=no_ranker")
        return AnchorChoice("unavailable")
    keyed = {f"a{number}": anchor for number, anchor in enumerate(anchors, start=1)}
    criteria = {key: anchor.label for key, anchor in keyed.items()}
    criteria[NONE_KEY] = _NONE_TEXT
    try:
        answers = await ranker.choose_many(
            question, {ANCHOR_QUESTION: (ANCHOR_INSTRUCTIONS, criteria)}
        )
        probabilities = dict(answers[ANCHOR_QUESTION].probabilities)
    except ModelError as exc:
        if on_error is not None:
            on_error(exc)
        logger.warning(
            "period anchor failed reason=clm error=%s", type(exc.__cause__ or exc).__name__
        )
        return AnchorChoice("failed")
    decision = decide_margin(
        probabilities, set(keyed) | {NONE_KEY}, menu_open=False, margins=margins
    )
    act = decision.get("act")
    if act == "take":
        key = str(decision["key"])
        if key == NONE_KEY:
            logger.info("period anchor none reason=clm_none options=%d", len(anchors))
            return AnchorChoice("none")
        logger.info("period anchor chosen=%s options=%d", keyed[key].id, len(anchors))
        return AnchorChoice("chosen", keyed[key])
    if act == "menu":
        near = tuple(keyed[key] for key in decision.get("keys") or [] if key in keyed)
        if near:
            logger.info("period anchor none reason=unsure options=%d", len(near))
            return AnchorChoice("unsure", options=near)
    logger.info("period anchor none reason=below_floor options=%d", len(anchors))
    return AnchorChoice("none")


# Выбор точки для вызывающего без CLM в руках: (фраза, точки) -> исход.
AnchorChooser = Callable[[str, list[Anchor]], Awaitable[AnchorChoice]]


def menu_text(anchors: list[Anchor] | tuple[Anchor, ...], *, limit: int = 8) -> str:
    """Ближайшие точки книги строкой: человек назовёт период сам."""
    return "; ".join(anchor.label for anchor in list(anchors)[:limit])


# --- Слова-признаки периода (закрытый список) ---

_NUM_WORDS = (
    "один|одного|два|двух|три|трёх|трех|четыре|четырёх|четырех|пять|пяти|шесть|шести|семь|семи|"
    "восемь|восьми|девять|девяти|десять|десяти|одиннадцать|двенадцать"
)
_NOUN = r"(?:год\w*|лет|период\w*|месяц\w*|квартал\w*|полугоди\w*|недел\w*)"
_EN_NOUN = r"(?:year|period|month|quarter|week)s?"
_ORD = r"(?:перв\w+|последн\w+|втор\w+|трет\w+|четв[её]рт\w+|пят\w+|\d+-?[йоеюя]\w*)"
# Число перед существительным периода: год («за 2024 год») — это дата, а не количество периодов.
_COUNT_NUM = rf"(?!{YEAR}(?!\d))\d+"
_PERIOD_WORDS = re.compile(
    rf"(?<!\w)(?:"
    rf"{_ORD}\s+(?:\w+\s+)?{_NOUN}"
    rf"|(?:весь|вс[её]|вся|всю|всей)\s+(?:\w+\s+)?(?:время|период\w*|срок\w*|прогноз\w*|горизонт\w*|ряд\w*)"
    rf"|(?:за|на|в\s+течение|на\s+протяжении)\s+срок\w*(?:\s+(?:кредит|займ|ссуд|проект|жизни|"
    rf"погашен|аренд)\w*)?"
    rf"|(?:начал\w+|начин\w+|конец|конц\w+|окончани\w+|завершени\w+)\s+(?:(?!{YEAR}(?!\d))\w+\s+)?"
    rf"(?:строй\w+|строительств\w+|эксплуатац\w+|погашени\w+|кредит\w*|проект\w*|прогноз\w*|"
    rf"{_NOUN})"
    rf"|{_NOUN}\s+(?:выхода|рвэ|запуска|ввода|погашени\w+|начала|окончани\w+|закрыти\w+|"
    rf"завершени\w+)"
    rf"|(?:за|на|в\s+течение|на\s+протяжении)\s+(?:{_COUNT_NUM}|{_NUM_WORDS})\s+{_NOUN}"
    rf"|(?:first|last|final|second|third|\d+(?:st|nd|rd|th))\s+(?:\w+\s+)?{_EN_NOUN}"
    rf"|(?:whole|entire|full|all)\s+(?:\w+\s+)?(?:forecast|term|period|horizon|time)"
    rf"|(?:end|start|beginning)\s+of\s+(?:the\s+)?\w+"
    rf"|exit\s+year|year\s+of\s+exit"
    rf")(?!\w)",
    re.IGNORECASE,
)


def period_phrase_spans(question: str) -> list[tuple[int, int]]:
    """Отрезки слов периода («первый год», «весь срок») в вопросе, без хвоста окна."""
    return [(m.start(), m.end()) for m in _PERIOD_WORDS.finditer(question)]


def period_phrases(question: str) -> list[str]:
    """Фразы периода в вопросе: разные, в порядке текста (текст для выбора CLM и ключ кэша)."""
    # Слово из имени файла («first_year.xlsx») не фраза периода.
    question = without_file_names(question)
    found = (_window(question, match) for match in _PERIOD_WORDS.finditer(question))
    return list(dict.fromkeys(found))


# Слова, на которых фраза периода кончается: союзы и предлоги, дальше идёт другая часть вопроса.
_PHRASE_STOP = frozenset(
    "и или а но по для у при с со в во на за из от до и and or for by to with of".split()
)


def _window(question: str, match: re.Match[str]) -> str:
    """Совпадение и до трёх следующих слов («второй год» + «эксплуатации»), без союзов и знаков.

    Без хвоста CLM не отличит «год эксплуатации» от «год кредита»; хвост без названия показателя
    общий у частей вопроса, и выбор CLM для них один (кэш).
    """
    tail = re.split(r"[,;.?!:()]", question[match.end():], maxsplit=1)[0].split()
    words = [match.group(0)]
    for word in tail[:3]:
        # Календарный год в хвосте — уже не слова периода, а дата другой части вопроса.
        if word.casefold() in _PHRASE_STOP or re.fullmatch(YEAR, word):
            break
        words.append(word)
    return " ".join(" ".join(words).casefold().split())


def has_period_words(question: str) -> bool:
    """В вопросе есть слова периода («последний год прогноза», «за всё время», «конец стройки»).

    Это только условие, зовут ли CLM за опорной точкой: какая точка названа, решает CLM, а не
    список. Слово без существительного периода («первый показатель») не считается.
    """
    return _PERIOD_WORDS.search(without_file_names(question)) is not None


# --- Смещение ---

_ORDINALS = {
    "втор": 2, "трет": 3, "четвёрт": 4, "четверт": 4, "пят": 5, "шест": 6, "седьм": 7,
    "восьм": 8, "девят": 9, "десят": 10,
}
_COUNTS = {
    "один": 1, "одного": 1, "два": 2, "двух": 2, "три": 3, "трёх": 3, "трех": 3, "четыре": 4,
    "четырёх": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10, "десяти": 10,
    "одиннадцать": 11, "двенадцать": 12,
}
_COUNT_RE = re.compile(
    rf"(?<!\w)(?P<side>последни\w+|перв\w+(?=\s+(?:\d+|{_NUM_WORDS})\s)|за|first|last)?\s*"
    rf"(?P<n>{_COUNT_NUM}|{_NUM_WORDS})\s+(?P<grain>{_NOUN})(?!\w)",
    re.IGNORECASE,
)
_ORDINAL_RE = re.compile(
    rf"(?<!\w)(?:(?P<word>втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)(?:ой|ый|ий|ого|ому|ом|ую|ая|ое|ья|ье|ьего|ьем|ьей)|"
    rf"(?P<digit>\d+)-?[йоеюя]\w*)\s+(?:\w+\s+)?{_NOUN}(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Offset:
    """Смещение от точки: ``ordinal`` — k-й период от неё; ``count`` — N периодов (``side``:
    ``first`` — вперёд от точки, ``last`` — назад до точки, пусто — вперёд)."""

    ordinal: int | None = None
    count: int | None = None
    side: str = ""


def parse_offset(question: str) -> Offset | None:
    """Порядковое число («второй год») или счёт («последние три года», «за пять лет»)."""
    match = _ORDINAL_RE.search(question)
    if match is not None:
        number = (
            int(match.group("digit"))
            if match.group("digit")
            else _ORDINALS.get(match.group("word").casefold().replace("ё", "е"), 0)
            or _ORDINALS.get(match.group("word").casefold())
        )
        if number and number > 1:
            return Offset(ordinal=number)
    found = _COUNT_RE.search(question)
    if found is not None:
        raw = found.group("n").casefold()
        number = int(raw) if raw.isdigit() else _COUNTS.get(raw)
        side = (found.group("side") or "").casefold()
        if number:
            return Offset(
                count=number,
                side="last" if side.startswith(("послед", "last")) else
                     "first" if side.startswith(("перв", "first")) else "",
            )
    return None


def expand_calendar_quarter_count(question: str) -> tuple[str, bool]:
    """Доли явно указанного года. Относительные периоды по-прежнему решаются по оси."""
    parts: list[str] = []
    cursor = 0
    for match in _COUNT_RE.finditer(question):
        if not match["grain"].casefold().startswith("квартал"):
            continue
        offset = parse_offset(match.group())
        if not offset or not offset.side or not offset.count:
            continue
        tail = question[match.end():]
        gap = len(tail) - len(tail.lstrip())
        if not gap:
            continue
        suffix = canonicalize(tail)
        year = PERIOD_TOKEN.match(suffix.text, gap)
        if year is None or not re.fullmatch(YEAR, year.group()):
            continue
        if not 1 <= offset.count <= 4:
            logger.info("period quarter count rejected count=%d", offset.count)
            return question, False
        _, end = suffix.origin(gap, year.end())
        first = 5 - offset.count if offset.side == "last" else 1
        keys = [f"{year.group()}Q{n}" for n in range(first, first + offset.count)]
        parts.extend((question[cursor:match.start()], ", ".join(keys)))
        cursor = match.end() + end
    if not cursor:
        return question, True
    logger.info("period quarter count bound segments=%d", len(parts) // 2)
    return "".join((*parts, question[cursor:])), True


def apply_offset(anchor: Anchor, keys: list[str], offset: Offset | None) -> list[str]:
    """Периоды по точке и смещению в порядке оси ``keys``; за пределом оси — урезаются."""
    base = anchor_keys_in(anchor, keys)
    if not base:
        return []
    if offset is None:
        return base
    if offset.ordinal is not None:
        index = keys.index(base[0]) + offset.ordinal - 1
        return [keys[index]] if 0 <= index < len(keys) else []
    count = offset.count or 0
    if offset.side == "last":
        end = keys.index(base[-1]) + 1
        return keys[max(0, end - count) : end]
    start = keys.index(base[0])
    return keys[start : start + count]


def anchor_keys_in(anchor: Anchor, keys: list[str]) -> list[str]:
    """Периоды точки или отрезка среди ``keys`` (пусто, если их там нет)."""
    if not all(key in keys for key in anchor.keys):
        return []
    if anchor.is_span:
        return keys[keys.index(anchor.keys[0]) : keys.index(anchor.keys[1]) + 1]
    return list(anchor.keys)


# --- Гранулярность ---

_MONTHS = (
    ("январ", "january"), ("феврал", "february"), ("март", "march"), ("апрел", "april"),
    ("ма", "may"), ("июн", "june"), ("июл", "july"), ("август", "august"),
    ("сентябр", "september"), ("октябр", "october"), ("ноябр", "november"), ("декабр", "december"),
)
_MONTH_WORD = (
    r"(?:январ\w+|феврал\w+|март\w*|апрел\w+|ма[йеяю]|июн\w+|июл\w+|август\w*|сентябр\w+|"
    r"октябр\w+|ноябр\w+|декабр\w+|january|february|march|april|may|june|july|august|september|"
    r"october|november|december)"
)
_MONTH_RE = re.compile(
    # Без предлога («март 2023») месяц узнаётся по году после него.
    rf"(?<!\w)(?:(?:в|за|на|на\s+конец|in|for|at)\s+{_MONTH_WORD}(?!\w)"
    rf"|{_MONTH_WORD}(?=\s+{YEAR}(?!\d)))",
    re.IGNORECASE,
)
_YEAR_TOKEN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_COARSE = {
    "year": "годовая", "model_year": "годовая", "quarter": "квартальная",
    "model_quarter": "квартальная", "half_year": "полугодовая",
}


@dataclass(frozen=True)
class GrainProblem:
    """Гранулярность оси не даёт ответить: ``ask`` — человека спрашивают, иначе называют причину."""

    text: str
    gap: str
    ask: bool


def month_named(question: str) -> bool:
    """В вопросе назван календарный месяц («в октябре», «in March»)."""
    return _month_number(question) is not None


def _month_number(question: str) -> int | None:
    match = _MONTH_RE.search(question)
    if match is None:
        return None
    return _month_word_number(match.group(0).split()[-1])


def _month_word_number(word: str) -> int | None:
    word = word.casefold()
    for number, (ru, en) in enumerate(_MONTHS, start=1):
        if word.startswith(ru) or word == en:
            return number
    return None


_MONTH_ITEM = re.compile(
    rf"(?<!\w)(?P<word>{_MONTH_WORD})(?!\w)(?:\s+(?P<year>{YEAR})(?!\d)(?:\s*(?:года|году|год|г\.?)"
    r"(?!\w))?)?",
    re.IGNORECASE,
)
_MONTH_RANGE = re.compile(r"\s*[-–—]\s*|\s+(?:по|до)\s+", re.IGNORECASE)


def _months_asked(question: str) -> list[tuple[str, int]]:
    """Все названные месяцы: ``(год или пусто, номер)``; отрезок «с января по март» — целиком.

    Год после перечня общий: «февраль и март 2023» — оба месяца 2023-го.
    """
    items = list(_MONTH_ITEM.finditer(question))
    years = [m["year"] or "" for m in items]
    for index in range(len(years) - 2, -1, -1):
        years[index] = years[index] or years[index + 1]
    if items and not any(years):
        only = {m.group(0) for m in _YEAR_TOKEN.finditer(question)}
        years = [only.pop()] * len(items) if len(only) == 1 else years
    months: list[tuple[str, int]] = []
    for index, item in enumerate(items):
        year, number = years[index], _month_word_number(item["word"]) or 0
        if index and _MONTH_RANGE.fullmatch(question[items[index - 1].end() : item.start()]):
            last_year, last = months[-1]
            while last_year and year and (last_year, last + 1) < (year, number):
                last_year, last = (
                    (last_year, last + 1) if last < len(MONTH_NAMES)
                    else (str(int(last_year) + 1), 1)
                )
                months.append((last_year, last))
        months.append((year, number))
    return list(dict.fromkeys(months))


_MONTH_KEY = re.compile(r"^((?:19|20)\d{2})-(\d{2})$")


def _month_of(period: dict[str, Any]) -> tuple[str, int] | None:
    """Год и месяц периода: из ``start_date``, а у месячной оси без дат — из ключа ``2025-01``."""
    start = str(period.get("start_date") or "")
    if len(start) >= 7 and start[4] == "-" and start[:4].isdigit() and start[5:7].isdigit():
        return start[:4], int(start[5:7])
    found = _MONTH_KEY.match(str(period.get("period_key") or ""))
    return (found.group(1), int(found.group(2))) if found else None


def strip_month_phrase(question: str) -> str:
    """Вопрос без «в октябре 2027»: год месяца не второй, отдельный запрос «весь 2027»."""
    return _MONTH_ITEM.sub(" ", question) if month_named(question) else question


def month_label(question: str) -> str:
    """Месяц вопроса словами для ответа и gap: «октябрь 2031» (год — если назван)."""
    number = _month_number(question)
    if number is None:
        return ""
    year = _YEAR_TOKEN.search(question)
    return f"{MONTH_NAMES[number - 1]} {year.group(0)}" if year else MONTH_NAMES[number - 1]


def calendar_month_keys(
    question: str, axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...] = ()
) -> list[str]:
    """Периоды месячной оси, на которые указывают названные месяцы (и год, если назван)."""
    return month_hits(question, axes, axis_ids)[0]


def month_hits(
    question: str, axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...] = ()
) -> tuple[list[str], list[str]]:
    """Периоды названных месяцев и подписи месяцев, которых на оси нет."""
    asked = _months_asked(question) if month_named(question) else []
    keys: list[str] = []
    seen: set[tuple[str, int]] = set()
    for axis in _selected(axes, axis_ids):
        for period in _periods(axis):
            month = _month_of(period)
            if month is not None and (month in asked or ("", month[1]) in asked):
                keys.append(str(period["period_key"]))
                seen |= {month, ("", month[1])}
        if keys:
            break
    return keys, [
        f"{MONTH_NAMES[number - 1]} {year}".strip() for year, number in asked
        if (year, number) not in seen
    ]


def grain_problem(
    question: str, axes: list[dict[str, Any]], axis_ids: list[str] | tuple[str, ...] = ()
) -> GrainProblem | None:
    """Месяц назван, а гранулярность оси его не знает: честная причина или вопрос человеку."""
    number = _month_number(question)
    if number is None:
        return None
    grain = axis_grain(axes, axis_ids)
    if grain in _COARSE:
        logger.info("period grain problem grain=%s asked=month", grain)
        return GrainProblem(
            f"Модель {_COARSE[grain]}, месяцев в ней нет: назовите период оси "
            f"({', '.join(axis_keys(axes, axis_ids)[:3])}…).",
            "period_grain:month",
            False,
        )
    keys = axis_keys(axes, axis_ids)
    if grain == "model_month":
        logger.info("period grain problem grain=%s asked=calendar_month", grain)
        return GrainProblem(
            "В модели месяцы пронумерованы (" + ", ".join(keys[:2]) + "…), календаря в ней нет: "
            "назовите номер месяца.",
            "period_grain:calendar_month",
            True,
        )
    if grain == "month":
        hits = calendar_month_keys(question, axes, axis_ids)
        years = sorted({k[:4] for k in hits})
        if len(years) > 1 and not _YEAR_TOKEN.search(question):
            logger.info("period grain problem grain=month asked=year")
            return GrainProblem(
                f"Такой месяц есть в нескольких годах ({', '.join(years)}): какой год?",
                "period_grain:year",
                True,
            )
    return None
