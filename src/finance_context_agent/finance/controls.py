"""Каталог обязательных проверок: целостность I01-I14 и финансовые сигналы F01-F14.

Что проверять, решает КОД, а не LLM: состав каталога фиксирован, и у каждого
контроля всегда есть статус. Если строк для контроля нет - это видно в отчёте
как "нечем проверять", а не выглядит как отсутствие проблем.

Правила вывода:
- нормативные оценки запрещены: выводятся числа, динамика и пометка "порог не
  задан"; пороги приходят снаружи (параметры запроса/политика банка);
- знаковые соглашения модели не навязываются: тождество проверяется в нескольких
  вариантах знаков, в отчёт идёт тот, который модель реально использует;
- при нехватке данных статус закрывается в сторону "не проверено", а не "ок".
"""

import logging
import re
import statistics
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field

from .common import (
    EPS,
    SUBPERIODS_PER_YEAR,
    currencies_differ,
    currency_of,
    fmt_num,
    fold_to_years,
    label_freq,
    parse_ranges,
    probe,
    signed_refs,
    tolerance,
    unit_scale,
    zero_input,
)
from .model_groups import detect_groups, repeats
from .roles import ROLE_BY_CODE, _label_of, _lexical_score
from .sheet_axes import _col_letters

log = logging.getLogger(__name__)

ratios = ContextVar("ratios", default=None)
calculation = ContextVar("calculation", default=None)
# Свои сравнения проверок вне рядов: расхождение в пределах допуска должно дойти и из них.
matched = ContextVar("matched", default=None)


def match(label, left, right, allowed, cells, base=None, words=None, gap=None):
    """Что проверка сравнила и какой допуск применила: второй раз допуск не считается.
    cells - ячейки строк, в чьих единицах записаны числа, base - шкала, к которой их привели;
    words - допуск словами для ставок в пунктах."""
    if (found := matched.get()) is not None:
        gap = left - right if gap is None else gap
        found.append((label, gap, left, right, allowed, cells, base, words))


def cells_of(rec, period):
    """Ячейки значения периода: у свёрнутого периода - исходные."""
    return list(rec.get("origins", {}).get(period) or [_addr(rec, period)])

OK = "ПРОВЕРЕНО"
BROKEN = "НАРУШЕНО"
PARTIAL = "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
NO_DATA = "НЕ ПРОВЕРЕНО - НЕДОСТАТОЧНО ДАННЫХ"
NOT_APPLICABLE = "НЕ ПРИМЕНИМО"

# Абсолютный шум значения: меньше - это ноль (остаток -9e-08 в книге).
NOISE = 1e-6

FORECAST_CLASSES = {"FORECAST", "LIKELY_FORECAST", "CURRENT_ESTIMATE"}
ACTUAL_CLASSES = {"ACTUAL", "LIKELY_ACTUAL"}


@dataclass
class ControlResult:
    code: str
    title: str
    status: str
    detail: str = ""
    evidence: list = field(default_factory=list)
    periods: str = ""
    source: str = ""                # "" - роли определены кодом; llm_rows - строки указала LLM
    # Ключи строк индекса ("Лист!Показатель"), на которых построен вывод. Нужны,
    # чтобы эти ряды гарантированно попали в профиль промпта: иначе LLM видит
    # "НАРУШЕНО" без чисел, на которых оно посчитано, и обосновать находку нечем.
    rows: list = field(default_factory=list)
    # Что осталось непроверенным: пропущенный график, период, расхождение с
    # основной строкой. С непустым списком «ПРОВЕРЕНО» не бывает.
    gaps: list = field(default_factory=list)
    # Первая фраза для человека там, где из сверенных рядов её не вывести.
    lead: str = ""
    # Есть сверка с независимой величиной, которой нет среди точек рядов.
    independent: bool = False
    # Нарушение найдено внутри одного графика: связь строк уже доказана.
    proven: bool = False
    # Наборы строк (лист, номер), связь которых проверка доказала сама.
    linked: list = field(default_factory=list)
    # Расхождение целиком равно строке из формулы показателя: это состав, не ошибка.
    explained: bool = False
    # Строки (лист, номер) формулы показателя, которыми объяснилась разница.
    extras: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Работа с рядами
# ---------------------------------------------------------------------------

def _vals(rec):
    return {p: v[0] for p, v in rec["vals"].items() if v[0] is not None}

def _scale_of(rec):
    """Множитель единиц ряда; 1.0, если единицы не указаны или это проценты
    (проценты между собой не масштабируются)."""
    s = unit_scale((rec or {}).get("units"))

    return s if s > 0 else 1.0

def _common_scale(*recs):
    """Общая шкала для группы рядов - самая мелкая из указанных единиц; None -
    пересчитывать нельзя (у кого-то из рядов единица не указана).

    Приводим к мелкой, а не к крупной, чтобы не терять точность на целых:
    130 тыс. руб. и 0.13 млн руб. сравниваются как 130 000 и 130 000. Строка
    без единиц - не «рубли»: её масштаб неизвестен, и группа сравнивается как
    есть, иначе строка «тыс. руб.» умножалась на 1000 рядом с неподписанной."""
    live = [r for r in recs if r is not None]
    if any(unit_scale(r.get("units")) == 0 for r in live):
        return None
    scales = [_scale_of(r) for r in live]

    return min(scales) if scales else 1.0

def unit_of(recs, base):
    """(единица, шкала) чисел, взятых из строк recs и приведённых к base: подпись берём у
    строки, которая уже в этой шкале. None - единица не доказана, не угадываем."""
    units = {r.get("units") or "" for r in recs}
    if "" in units or currencies_differ(*units):
        return None
    if len(units) == 1 and base in (None, _scale_of(recs[0])):
        return units.pop(), _scale_of(recs[0])
    fit = [u for u in units if unit_scale(u) == base]
    return (max(sorted(fit), key=lambda u: bool(currency_of(u))), base) if fit else None

def _scaled_vals(*recs):
    """Значения рядов в общей шкале (или как есть, если шкала неизвестна)."""
    base = _common_scale(*recs)

    return [_vals_scaled(r, base) if r is not None else {} for r in recs]

def _vals_scaled(rec, base=None):
    """Значения ряда, приведённые к базовой шкале.

    Без этого тождества и коэффициенты складывали сырые числа разных единиц:
    сходящийся баланс 1000 тыс. руб. против 1.0 млн руб. давал "НАРУШЕНО", а
    эффективная ставка налога (тыс. руб. против млн руб.) - "ПРОВЕРЕНО: 99.6%"
    вместо 20%. Приведение единиц уже применялось в сверке одноимённых строк
    (I07/I14), но не в самих тождествах и коэффициентах."""
    raw = _vals(rec)
    if base is None:
        return raw
    k = _scale_of(rec) / base
    if k == 1.0:
        return raw

    return {p: v * k for p, v in raw.items()}

def _unit_note(*recs):
    """Пометка о приведении, если ряды заданы в разных единицах."""
    units = []
    for r in recs:
        u = (r or {}).get("units")
        if u and u not in units:
            units.append(u)

    return f"единицы приведены: {', '.join(units)}" if len(units) > 1 else ""

CURRENCY_NOTE = "разные валюты"

def _currency_conflict(*recs):
    """Пометка, если у рядов явно разные валюты (тыс. USD против тыс. руб.);
    "" - если валюты совпадают или не указаны."""
    units = [(r or {}).get("units") for r in recs if r is not None]
    if not currencies_differ(*units):
        return ""

    return f"{CURRENCY_NOTE} ({', '.join(dict.fromkeys(u for u in units if currency_of(u)))})"

def _unit_gap(a, b):
    """Почему отношение, разность или равенство двух строк не имеет смысла; "" -
    можно. Единицы у обеих - приводятся, ни у одной - считаются как есть (строки
    одного листа - тоже). Только у одной на разных листах - масштаб неизвестен."""
    cur = _currency_conflict(a, b)
    if cur:
        return cur
    if a is None or b is None or a.get("sheet") == b.get("sheet"):
        return ""
    sa, sb = unit_scale(a.get("units")), unit_scale(b.get("units"))
    if -1 in (sa, sb) or (sa == 0) == (sb == 0):
        return ""

    return f"единицы указаны только у одной строки ({_units_text(a)} / {_units_text(b)})"

def _shortfall(rec, revenue=None):
    """Периоды, где покрытие меньше 1: потока не хватает на платежи. Нули, пустые
    периоды и годы до первой выручки (проект ещё не начат) не считаются."""
    if rec is None or rec.get("percent"):
        return []
    started = [p[:4] for p, v in _vals(revenue or {"vals": {}}).items() if abs(v) > EPS]
    start = min(started, default="")

    return [
        (p, v) for p, v in _points(rec, _horizon(rec))
        if abs(v) > EPS and v < 1 and p[:4] >= start
    ]

def _shortfall_lead(code, short, address):
    worst = min(short, key=lambda x: x[1])
    return (
        f"{code}: поток меньше платежей в {len(short)} периодах "
        f"({_span_text([p for p, _v in short])}), хуже всего {worst[1]:.2f} в {worst[0]} "
        f"({address(worst[0])}); граница 1 - смысл показателя, не норматив."
    )

def _units_text(rec):
    u = (rec or {}).get("units")

    return u if u else "единицы не указаны"

def _incomparable(a, b):
    """Почему два денежных ряда нельзя сравнить как одну величину; "" - можно.

    компания F13: CAPEX «тыс. руб.» против CFO без подписи сравнивались как голые
    числа, и вышло ложное «CAPEX превышает операционный поток»."""
    cur = _unit_gap(a, b)
    if cur:
        return cur
    sa, sb = unit_scale((a or {}).get("units")), unit_scale((b or {}).get("units"))
    if (sa == 0) != (sb == 0):
        return f"единицы указаны только у одной строки ({_units_text(a)} / {_units_text(b)})"
    if _scale_conflict(a, b):
        return "масштабы строк различаются на порядки"

    return ""

def _addr(rec, period):
    cell = rec["vals"].get(period)

    return f"{rec['sheet']}!{cell[1]}" if cell else rec["sheet"]

def _classes(rec):
    return rec.get("period_class") or {}

def _forecast(rec):
    cls = _classes(rec)

    return [p for p in _vals(rec) if cls.get(p) in FORECAST_CLASSES]

def _actual(rec):
    cls = _classes(rec)

    return [p for p in _vals(rec) if cls.get(p) in ACTUAL_CLASSES]

def _marked(rec, mark):
    """Периоды с явной пометкой книги: «ACTUAL» или «FORECAST»."""
    cls = _classes(rec)
    return [p for p in _vals(rec) if cls.get(p) == mark]

def _horizon(rec):
    """Всё, кроме помеченного книгой факта. Прошедшее только по календарю - не
    факт: книга могла быть сделана раньше и посчитать эти периоды сама."""
    fact = set(_marked(rec, "ACTUAL"))

    return [p for p in _vals(rec) if p not in fact] or list(_vals(rec))

def _ahead(rec):
    """Периоды после сегодняшней даты и помеченные прогнозом, иначе весь ряд."""
    return _forecast(rec) or list(_vals(rec))

def _window_name(rec, periods):
    """Название окна. «Прогноз» и «факт» - только по пометке книги."""
    cls = _classes(rec)
    if periods and all(cls.get(p) == "FORECAST" for p in periods):
        return "на горизонте прогноза"
    if len(periods) < len(_vals(rec)):
        if periods and all(cls.get(p) in FORECAST_CLASSES for p in periods):
            return "по периодам после сегодняшней даты"
        if _marked(rec, "ACTUAL"):
            return "вне периодов с пометкой «факт»"

    return "по всем периодам"

def _window(rec, periods=None):
    """По какому окну посчитан показатель - в тексте всегда. Счётчики и минимумы
    считаются по горизонту, а текст этого не говорил: «отрицательных периодов 0»
    в книге агенты сверяли со всей историей и находили «противоречие» с I11."""
    periods = periods if periods is not None else _horizon(rec)
    span = f" {periods[0]} - {periods[-1]}" if periods else ""
    return _window_name(rec, periods) + span

def _last_past(rec):
    """(слова, период) последнего факта или последнего прошедшего периода."""
    fact = _marked(rec, "ACTUAL")
    if fact:
        return "последний факт {p}", fact[-1]
    past = _actual(rec)
    if past:
        return "последний прошедший период {p} (в книге фактом не помечен)", past[-1]

    return None

# Слова сравнения «прошлое против будущего»: по пометкам книги и без них.
_PHASE_WORDS = {
    True: {
        "short": "истории или прогноза недостаточно для сравнения",
        "few": "в факте {n} изменение - для сравнения с историей нужно не меньше {need} "
               "(от {periods} фактических периодов)",
        "median": "медиана исторического роста {med:+.1f}%, прогноз {low:+.1f}%..{high:+.1f}%",
        "off": "прогнозный темп {peak:+.1f}% заметно отличается от истории",
        "lead": "прогнозный темп {peak:+.1f}% в {period} против исторической медианы {med:+.1f}%",
    },
    False: {
        "short": "прошедших или следующих за сегодняшней датой периодов недостаточно "
                 "для сравнения",
        "few": "по прошедшим периодам {n} изменение - для сравнения нужно не меньше {need} "
               "(от {periods} прошедших периодов)",
        "median": "медиана роста по прошедшим периодам {med:+.1f}% (фактом не помечены), "
                  "после сегодняшней даты {low:+.1f}%..{high:+.1f}%",
        "off": "темп {peak:+.1f}% после сегодняшней даты заметно отличается от прошедших "
               "периодов",
        "lead": "темп {peak:+.1f}% в {period} против медианы прошедших периодов {med:+.1f}%",
    },
}

def _phase_words(rec):
    return _PHASE_WORDS[bool(_marked(rec, "ACTUAL") and _marked(rec, "FORECAST"))]

def _common_periods(*recs):
    sets = [set(_vals(r)) for r in recs if r]
    if not sets or not all(sets):
        return []
    common = set.intersection(*sets)
    order = list(_vals(recs[0]))

    return [p for p in order if p in common]

FOLD_NOTE = "периодичность рядов различается - детальные ряды свёрнуты к полным годам"

def _fold_rec(rec):
    """Годовой вид детального ряда или None, если свернуть нельзя."""
    if rec is None:
        return None
    vals = _vals(rec)
    if label_freq(vals) in (None, "year"):
        return None
    folded = fold_to_years(vals, rec.get("time_semantics"))
    if not folded:
        return None
    cls, out, classes = _classes(rec), {}, {}
    for year, (value, source) in folded.items():
        cell = rec["vals"].get(source[-1])
        out[year] = (value, cell[1] if cell else "", value)
        marks = {cls.get(p) for p in source if cls.get(p)}
        if len(marks) == 1:
            classes[year] = marks.pop()
    view = dict(rec)
    view["origins"] = {y:[_addr(rec,p) for p in ps] for y,(_,ps) in folded.items()}
    view["vals"], view["period_class"], view["cells"] = out, classes, {}

    return view

def _align(*recs):
    """(ряды, общие периоды, примечание). Если прямого пересечения периодов нет,
    детальные ряды сворачиваются к годам: проценты в годовом ОПУ и остаток долга
    в квартальном графике - одна и та же величина, а не «нет общих периодов»."""
    live = [r for r in recs if r is not None]
    direct = _common_periods(*live) if live else []
    if direct or len(live) < 2:
        return list(recs), direct, ""
    folded = [(_fold_rec(r) or r) if r is not None else None for r in recs]
    if all(a is b for a, b in zip(folded, recs, strict=False)):
        return list(recs), [], ""
    periods = _common_periods(*[r for r in folded if r is not None])

    return (folded, periods, FOLD_NOTE) if periods else (list(recs), [], "")

_NEXT_PERIOD = (
    (re.compile(r"^(\d{4})$"), lambda y, _n: str(y + 1)),
    (re.compile(r"^(\d{4}) Q([1-4])$"), lambda y, n: f"{y} Q{n + 1}" if n < 4 else f"{y + 1} Q1"),
    (re.compile(r"^(\d{4}) H([12])$"), lambda y, n: f"{y} H{n + 1}" if n < 2 else f"{y + 1} H1"),
    (
        re.compile(r"^(\d{4})-(\d{2})$"),
        lambda y, n: f"{y}-{n + 1:02d}" if n < 12 else f"{y + 1}-01",
    ),
)


def _next_period(label):
    """Следующий период по метке оси («2026» -> «2027», «2026 Q4» -> «2027 Q1»)
    или None, если метка не в едином формате (например, дата графика)."""
    s = str(label)
    for rx, step in _NEXT_PERIOD:
        m = rx.match(s)
        if m:
            return step(int(m.group(1)), int(m.group(2)) if m.lastindex > 1 else 0)
    return None

def _pairs(periods, rec=None):
    """Пары (предыдущий, текущий) из списка общих периодов - только календарно
    соседние. Общие периоды - это непустые у всех строк: дивиденды только в
    годы выплат или пустой год в строке оборотного капитала давали пару
    «2026 -> 2028», и изменение остатка за два года сравнивалось с потоком за
    один (ложное НАРУШЕНО в I02, I08). Метка не в едином формате - соседство по
    порядку всех периодов строки rec."""
    order = list((rec or {}).get("vals") or {})
    out = []
    for prev, cur in zip(periods, periods[1:], strict=False):
        nxt = _next_period(prev)
        if nxt is not None:
            if nxt == str(cur):
                out.append((prev, cur))
        elif prev in order and cur in order:
            if order.index(cur) == order.index(prev) + 1:
                out.append((prev, cur))
        else:
            out.append((prev, cur))
    return out

def _align_optional(recs, extra):
    """(ряды, extra в той же периодичности, общие периоды, примечание): периоды
    задают recs, а строка extra (дивиденды) внутри своего диапазона может быть
    пустой - там её значение 0. Раньше пересечение бралось и по ней, и проверка
    оставалась только на годах выплат. До первого и после последнего значения
    строки данных о ней нет (книга: формула дивидендов начинается с прогноза,
    в истории строка пуста) - такие периоды не сверяются, как и раньше. Если
    периоды extra с общими не пересекаются вовсе (другая периодичность),
    выравниваются все строки вместе."""
    aligned, periods, fold = _align(*recs)
    if extra is None:
        return aligned, None, periods, fold
    view = (_fold_rec(extra) or extra) if fold else extra
    own = _vals(view)
    if periods and not own:
        return aligned, view, periods, fold
    inside = [i for i, p in enumerate(periods) if p in own]
    if inside:
        # С периода перед первым значением: пара «N-1 -> N» берёт строку extra
        # только в периоде N.
        return aligned, view, periods[max(0, inside[0] - 1):inside[-1] + 1], fold
    together, periods, fold = _align(*recs, extra)
    return together[:-1], together[-1], periods, fold

def _span(periods):
    return f"{periods[0]}..{periods[-1]} ({len(periods)})" if periods else "-"

def _fmt(v):
    return fmt_num(v)

def _fmt_rec(rec, v):
    """Значение строки с учётом её формата: процентная ячейка хранит 0.12,
    показывать нужно 12%."""
    if v is not None and (rec or {}).get("percent"):
        return fmt_num(v * 100) + "%"

    return _fmt(v)


# ---------------------------------------------------------------------------
# Тождества
# ---------------------------------------------------------------------------

def _variants(n_flex):
    out = [()]
    for _ in range(n_flex):
        out = [v + (s,) for v in out for s in (1.0, -1.0)]

    return out

def identity_check(target, terms, label):
    """target = sum(coef * term). Термы с coef=None - "гибкие": знак подбирается
    по самой модели (расходы часто хранятся со знаком минус, и жёсткое "минус"
    давало ложные нарушения).

    Возвращает (bad_periods, detail, evidence, periods, note)."""
    cur = _currency_conflict(target, *[rec for _n, rec, _c in terms])
    if cur:
        return None, f"{cur} - тождество не сверялось", [], [], ""
    aligned, periods, fold = _align(target, *[rec for _n, rec, _c in terms])
    if not periods:
        return None, "нет общих периодов для сверки", [], [], ""
    target = aligned[0]
    terms = [(n, aligned[i + 1], c) for i, (n, _r, c) in enumerate(terms)]
    # Единицы приводятся к общей шкале: слагаемые тождества нередко живут на
    # разных листах ("тыс. руб." в ОПиУ против "млн руб." в ОДДС).
    base = _common_scale(target, *[rec for _n, rec, _c in terms])
    scaled = {id(target): _vals_scaled(target, base)}
    for _n, rec, _c in terms:
        scaled.setdefault(id(rec), _vals_scaled(rec, base))
    flex_idx = [i for i, (_n, _r, c) in enumerate(terms) if c is None]
    best = None
    for signs in _variants(len(flex_idx)):
        coefs = []
        it = iter(signs)
        for _n, _r, c in terms:
            coefs.append(next(it) if c is None else c)
        bad = []
        for p in periods:
            left = scaled[id(target)][p]
            right = sum(
                coef * scaled[id(rec)][p] for coef, (_n, rec, _c) in zip(coefs, terms, strict=False)
            )
            if abs(left - right) > tolerance(left, right):
                bad.append((p, left, right))
        if best is None or len(bad) < len(best[1]):
            best = (coefs, bad)
        if not bad:
            break
    coefs, bad = best
    if (trace := calculation.get()) is not None:
        for p in periods:
            left = scaled[id(target)][p]
            right = sum(k * scaled[id(rec)][p] for k, (_,rec,_) in zip(coefs,terms,strict=True))
            trace[p] = (left, right, [target], [rec for _,rec,_ in terms], base)
    expr = " ".join(
        f"{'+' if c > 0 else '-'} {name}" for c, (name, _r, _c) in zip(coefs, terms, strict=False)
    ).lstrip("+ ")
    unit_note = _unit_note(target, *[rec for _n, rec, _c in terms])
    note = (f"проверено как {label} = {expr}" + (f"; {fold}" if fold else "")
            + (f"; {unit_note}" if unit_note else ""))
    # Знак оценивается только у сошедшегося тождества: при расхождении выбранный
    # вариант знаков - просто наименее плохой, и пометка о знаке сбивает.
    implausible = [] if bad else _implausible_signs(terms, coefs, flex_idx, scaled, periods)
    if implausible:
        note += f"; {IMPLAUSIBLE_SIGN}: " + ", ".join(implausible)
    evidence = [f"{name}: {_addr(rec, periods[0])}" for name, rec, _c in terms]
    evidence.insert(0, f"{label}: {_addr(target, periods[0])}")
    detail = ""
    if bad:
        detail = "; ".join(
            f"{p}: {_fmt(left)} против {_fmt(r)} (дельта {_fmt(left - r)})"
            for p, left, r in bad[:4]
        )
        if len(bad) > 4:
            detail += f"; ещё {len(bad) - 4}"

    return bad, detail, evidence, periods, note

# Гибкий знак подбирается так, чтобы тождество сошлось. Но «EBIT = EBITDA +
# амортизация» при положительной амортизации и «валовая прибыль = выручка +
# себестоимость» при положительной себестоимости - не знаковая конвенция, а
# неверная связь строк: раньше это давало ПРОВЕРЕНО (ложное «всё в порядке»).
IMPLAUSIBLE_SIGN = "сходится только при неправдоподобном знаке"
SIGN_SHARE = 0.8

def _implausible_signs(terms, coefs, flex_idx, scaled, periods):
    """Гибкие слагаемые, знак которых в тождестве противоречит знаку их значений:
    «+» у ряда, который почти всегда положителен (вычитаемое прибавлено), или «-»
    у почти всегда отрицательного (вычитаемое вычтено дважды)."""
    out = []
    for i in flex_idx:
        name, rec, _c = terms[i]
        vals = [scaled[id(rec)][p] for p in periods if abs(scaled[id(rec)][p]) > NOISE]
        if not vals:
            continue
        pos = sum(1 for v in vals if v > 0) / len(vals)
        if (coefs[i] > 0 and pos >= SIGN_SHARE) or (coefs[i] < 0 and pos <= 1 - SIGN_SHARE):
            out.append(
                f"{'+' if coefs[i] > 0 else '-'} {name} при "
                f"{'положительных' if pos >= SIGN_SHARE else 'отрицательных'} "
                f"значениях строки"
            )
    return out

def rollforward_check(bop, eop, flows, label, model=None, idx=None):
    """Остаток на конец = остаток на начало + потоки, и остаток на конец периода N
    равен остатку на начало N+1."""
    terms = [("остаток на начало", bop, 1.0)] + flows
    results = identity_check(eop, terms, label)
    bad, detail, evidence, periods, note = results
    if bad is None:
        return results, [], ""
    extras, added = [], ""
    # Формула остатка складывает ещё строки (капитализация, курсовая разница):
    # состав тождества неполон, а не книга ошибается.
    if bad and (found := _with_extras(model, idx, eop, terms, label, every_period=True)):
        if len(found[0][0]) < len(bad):
            (bad, detail, evidence, periods, note), names, extras, totals = found
            note += f" с учётом строки {names} из формулы остатка"
            added = _added_to_debt(model, idx, eop, extras, totals)
    # Непрерывность: конец N -> начало N+1.
    full = eop
    (eop, bop), order, _fold = _align(eop, bop)
    eop_v, bop_v = _scaled_vals(eop, bop)
    breaks = []
    for prev, cur in _pairs(order, full):
        close, nxt = eop_v[prev], bop_v[cur]
        allowed = tolerance(close, nxt)
        match(cur, close, nxt, allowed, cells_of(eop, prev) + cells_of(bop, cur),
              _common_scale(eop, bop))
        if abs(close - nxt) > allowed:
            breaks.append(f"{prev}->{cur}: {_fmt(close)} против {_fmt(nxt)}")
    if breaks:
        detail = (
            (detail + "; " if detail else "") + "разрыв переноса остатка: " + "; ".join(breaks[:3])
        )
        bad = list(bad) + [(b, 0, 0) for b in breaks]

    return (bad, detail, evidence, periods, note), extras, added

def _added_to_debt(model, idx, eop, rows, totals):
    """Фраза о строках сверх обычного состава долга: название, строка и сумма."""
    names = {(rec.get("sheet"), rec.get("row")): key for key, rec in (idx or {}).items()}
    units = f" {eop['units']}" if eop.get("units") else ""
    parts = []
    for (sheet, row), total in zip(rows, totals, strict=True):
        name = names.get((sheet, row), f"{sheet}!строка {row}").split("!", 1)[-1]
        where = "" if sheet == eop.get("sheet") else f"лист «{sheet}», "
        parts.append(f"«{name}» ({where}стр. {row}; за все периоды {_fmt(total)}{units})")
    one = len(parts) == 1
    verb = "увеличивать" if all(total >= 0 for total in totals) else "менять"

    return (
        f"Долг сходится только вместе со {'строкой' if one else 'строками'} "
        f"{', '.join(parts)}, {'она' if one else 'они'} не из обычного состава долга: "
        f"проверьте, что {'она должна' if one else 'они должны'} {verb} долг."
    )


# ---------------------------------------------------------------------------
# Контроли целостности I01-I14
# ---------------------------------------------------------------------------

def _result(code, title, status, detail="", evidence=(), periods=(), lead=""):
    return ControlResult(
        code, title, status, detail, list(evidence), _span(list(periods)), lead=lead
    )

def _span_text(periods):
    return f"{periods[0]}–{periods[-1]}" if len(periods) > 1 else str(periods[0])

def _amount(value, rec):
    units = (rec or {}).get("units")
    return f"{_fmt(value)} {units}" if units else f"{_fmt(value)} (в единицах книги)"

def _negative_lead(label, rec, negatives, horizon):
    periods = [p for p, _v in negatives]
    worst = min(negatives, key=lambda x: x[1])
    return (
        f"{label}: отрицательные значения в {len(negatives)} периодах из {len(horizon)} "
        f"({_span_text(periods)}), хуже всего {_amount(worst[1], rec)} в {worst[0]} "
        f"({_addr(rec, worst[0])})."
    )

def _cross_block_note(target, terms):
    """Строки тождества взяты из разных отчётов: показатель с одним названием
    там считается по-разному (EBIT в ОПиУ против EBITDA в сводном листе дают
    постоянную дельту), и расхождение говорит о составе показателя, а не об
    ошибке модели. Возвращает пояснение или ''."""
    sheets = {}
    for name, rec in [("проверяемый показатель", target)] + [(n, r) for n, r, _c in terms]:
        if rec is not None:
            sheets.setdefault(rec.get("sheet"), []).append(name)
    if len(sheets) < 2:
        return ""

    return ("строки взяты с разных листов (" + "; ".join(
        f"{sh}: {', '.join(n for n in names if n)}" for sh, names in sheets.items())
        + ") - состав показателя в разных отчётах может отличаться")

# Тождества, которые обязаны выполняться независимо от того, на каких листах
# лежат строки: баланс сходится всегда, и "актив и пассив на разных листах" -
# обычная компоновка модели, а не повод смягчить статус.
_CROSS_BLOCK_EXEMPT = frozenset({"I01"})

_MAX_EXTRA_TERMS = 3

def _formula_extras(model, target, terms):
    """Строки, которые формула target складывает ПОМИМО слагаемых тождества:
    {(лист, строка): {период: (значение со знаком формулы, адрес, значение)}}.

    Разбирается формула каждого периода: промежуточный итог со слагаемыми внутри
    раскрывается, добавки берутся только из того же столбца. Пусто, если вывод
    сделать нельзя: формулы не читают все слагаемые или добавок слишком много."""
    if model is None or any(rec.get("row") is None for _n, rec, _c in terms):
        return {}
    term_rows = {(rec.get("sheet"), rec["row"]) for _n, rec, _c in terms}

    def leaves(sheet, row, col, depth):
        sh = model.by_name.get(sheet)
        refs = signed_refs(sh.formula(row, col), sheet) if sh is not None else None
        if not refs or any(c != col for *_, c in refs):
            return None
        found = []
        for sign, s, r, _c in refs:
            inner = leaves(s, r, col, depth + 1) if (s, r) not in term_rows and depth < 3 else None
            # Итог без слагаемых тождества внутри - сам по себе добавка.
            if inner and any((s2, r2) in term_rows for _s, s2, r2 in inner):
                found += [(sign * s1, s2, r2) for s1, s2, r2 in inner]
            else:
                found.append((sign, s, r))
        return found

    reached, extras = set(), {}
    for p, (row, col) in (target.get("cells") or {}).items():
        found = leaves(target.get("sheet"), row, col, 0) or []
        used = [(s, r) for _sign, s, r in found if (s, r) in term_rows]
        if len(used) != len(set(used)):
            # Слагаемое сложено дважды - это не состав, а двойной счёт.
            continue
        reached.update(used)
        for sign, s, r in found:
            if (s, r) in term_rows or s not in model.by_name:
                # Листа нет в книге (внешняя ссылка): добавка неизвестна.
                continue
            v = model.by_name[s].val(r, col)
            if v is None and not model.by_name[s].formula(r, col):
                # Пустая ячейка без формулы - ноль: строка прочитана.
                v = 0.0
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values = extras.setdefault((s, r), {})
                before = values.get(p, (0.0,))[0]
                values[p] = (before + sign * v, f"{_col_letters(col)}{r}", v)
    if reached != term_rows or len(extras) > _MAX_EXTRA_TERMS:
        log.info(
            "finance check=- step=formula_extras outcome=skipped reason=%s",
            "terms_not_read" if reached != term_rows else "too_many_rows",
        )
        return {}

    return extras

def _blank(sheet, row, col):
    """Ячейка прочитана и равна нулю или пуста. Непрочитанная нулём не считается:
    val() называет её недостающей, и аудит дочитывает."""
    value = sheet.val(row, col)
    if value is None:
        return (row, col) in sheet._map and not sheet.formula(row, col)
    return value == 0

def _with_extras(model, idx, target, terms, label, every_period=False):
    """Та же сверка с добавками из формул target: (её результат, имена, строки,
    суммы строк за все периоды). every_period: где формула есть, а строку не
    читает, строка должна быть нулём или пустой."""
    extras = _formula_extras(model, target, terms)
    if extras and every_period:
        sh = model.by_name[target.get("sheet")]
        written = {p: col for p, (row, col) in target["cells"].items() if sh.formula(row, col)}
        # Строка с числами, подцепленная в отдельных периодах, - не состав, а находка.
        kept = {}
        for (sheet, row), values in extras.items():
            silent = [written[p] for p in written if p not in values]
            # Список, а не генератор: все недостающие ячейки должны попасть в дочитывание.
            if all([_blank(model.by_name[sheet], row, col) for col in silent]):
                kept[sheet, row] = values
        if len(kept) < len(extras):
            log.info(
                "finance check=- step=formula_extras outcome=rejected "
                "reason=nonzero_or_unread_outside_formula rows=%d",
                len(extras) - len(kept),
            )
        extras = kept
    if not extras:
        return None
    names = {(rec.get("sheet"), rec.get("row")): key for key, rec in (idx or {}).items()}
    extra_terms = []
    for (sheet, row), values in extras.items():
        rec = {
            "sheet": sheet,
            "row": row,
            "units": target.get("units"),
            "time_semantics": "FLOW",
            # Где формула строку не читает, добавка - ноль, а не пропуск периода.
            "vals": {
                p: values.get(p, (0.0, f"{_col_letters(col)}{row}", 0.0))
                for p, (_row, col) in (target.get("cells") or {}).items()
            },
            "cells": {},
        }
        name = names.get((sheet, row), f"{sheet}!строка {row}").split("!", 1)[-1]
        extra_terms.append((name, rec, 1.0))
    checked = identity_check(target, list(terms) + extra_terms, label)
    if checked[0] is None:
        log.info("finance check=- step=formula_extras outcome=skipped reason=not_comparable")
        return None
    log.info(
        "finance check=- step=formula_extras outcome=checked rows=%d unexplained=%d",
        len(extra_terms),
        len(checked[0]),
    )
    parts = []
    for name, rec, _c in extra_terms:
        where = "" if rec["sheet"] == target.get("sheet") else f"лист «{rec['sheet']}», "
        parts.append(f"«{name}» ({where}стр. {rec['row']})")
    text = ", ".join(parts)
    totals = [sum(v[0] for v in values.values()) for values in extras.values()]

    return checked, text, list(extras), totals

def _row_values(sh, row, target):
    """Значения строки row в столбцах периодов target - как ряд для identity_check."""
    vals = {}
    for p, (_r, c) in (target.get("cells") or {}).items():
        v = sh.val(row, c)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals[p] = (float(v), f"{_col_letters(c)}{row}", v)
    return vals

def _explain_by_formula_row(model, idx, target, terms, label):
    """Итог считается в модели не из той строки, которую выбрала роль.

    Книга: валовая прибыль = строка 94 (выручка без НДС) - строка 95, а ролью
    «выручка» выбрана строка 11 (с НДС) - I05 давал ложное НАРУШЕНО два прогона
    подряд. Если формула итога ссылается на все слагаемые, кроме одного, и ещё
    ровно на одну строку, и с этой строкой вместо него тождество сходится, - это,
    вероятно, неверный выбор строки, а не ошибка модели. Возвращает пояснение или ''.

    Подпись подставляемой строки обязана подходить роли слагаемого: с формулой
    итога тождество сходится всегда, и без этой проверки настоящая ошибка
    модели (валовая прибыль из «Прочих доходов») списывалась бы на выбор роли."""
    sheet = target.get("sheet")
    sh = model.by_name.get(sheet) if model is not None else None
    if sh is None:
        return ""
    start = next(
        ((r, c) for r, c in (target.get("cells") or {}).values() if sh.formula(r, c)), None
    )
    if start is None:
        return ""
    refs = set()
    for s, r1, c1, r2, c2 in parse_ranges(str(sh.formula(*start)), sheet, None, model.sheetnames,
                                          model.names_for(sheet)):
        if s != sheet or c1 != start[1] or c2 != start[1] or r2 - r1 > 50:
            return ""
        refs.update(range(r1, r2 + 1))
    same = [(n, rec, c) for n, rec, c in terms if rec.get("sheet") == sheet]
    missing = [t for t in terms if not (t[1].get("sheet") == sheet and t[1].get("row") in refs)]
    extra = sorted(refs - {rec.get("row") for _n, rec, _c in same} - {target.get("row")})
    if len(missing) != 1 or len(extra) != 1:
        return ""
    row = extra[0]
    names = {(rec.get("sheet"), rec.get("row")): key for key, rec in (idx or {}).items()}
    name = names.get((sheet, row))
    m_name, m_rec, m_coef = missing[0]
    code = _TERM_ROLES.get(m_name)
    if name is None or code is None or _lexical_score(_label_of(name), ROLE_BY_CODE[code])[0] <= 0:
        return ""
    sub = {"sheet": sheet, "row": row, "units": target.get("units"), "cells": {},
           "vals": _row_values(sh, row, target)}
    swapped = [(name, sub, m_coef) if t is missing[0] else t for t in terms]
    bad, _detail, _ev, periods, _note = identity_check(target, swapped, label)
    if bad or not periods:
        return ""

    return (f"по формуле модели {label} считается из строки «{name}», а не из «{m_name}» "
            f"({_addr(m_rec, next(iter(_vals(m_rec)), None))}); с ней тождество сходится - "
            f"вероятно, ролью выбрана не та строка, а не ошибка модели")

# Слагаемые тождеств I05/I06 по имени - роль, подписи которой обязана подходить
# строка из формулы итога (_explain_by_formula_row).
_TERM_ROLES = {
    "выручка": "REVENUE",
    "себестоимость": "COGS",
    "EBITDA": "EBITDA",
    "амортизация": "DA",
}


def _explain_by_extras(model, idx, target, terms, label):
    """Расхождение тождества, которое целиком объясняется статьями, входящими в
    формулу самого показателя.

    Реальный случай (эталонная книга): EBIT = «EBITDA после субсидий» -
    амортизация, а ролью EBITDA выбрана строка до субсидий. Разница 4 000 во
    всех годах - это субсидии, то есть состав показателя в модели, а не ошибка
    расчёта. Возвращает пояснение или ''. Если с добавками тождество всё равно
    не сходится, пояснения нет - нарушение остаётся нарушением."""
    found = _with_extras(model, idx, target, terms, label)
    if not found or found[0][0] or not found[0][3]:
        return "", []
    _checked, names, rows, _totals = found
    text = (f"разница целиком равна строкам, входящим в формулу «{label}»: {names}"
            "; проверьте, что так задумано")
    return text, rows

# Роли одного равенства: первая - итог, остальные - слагаемые.
EQUALITY = {
    "I01": ("ASSETS", "LIABILITIES", "EQUITY"),
    "I02": ("RETAINED_EARNINGS", "NET_INCOME", "DIVIDENDS"),
    "I03": ("CASH_EOP", "CASH_BOP"),
    "I05": ("GROSS_PROFIT", "REVENUE", "COGS"),
    "I06": ("EBIT", "EBITDA", "DA"),
    "I09": ("DEBT_EOP", "DEBT_BOP", "DEBT_DRAW", "DEBT_REPAY"),
    "I15": ("DSCR", "CFADS", "DEBT_SERVICE"),
}


# Что по определению уже учтено в показателе: выручка и себестоимость - в EBITDA и ниже.
_TRADE = {"REVENUE", "COGS", "GROSS_PROFIT"}
INSIDE = {
    "GROSS_PROFIT": {"REVENUE", "COGS"},
    "EBITDA": _TRADE,
    "EBIT": _TRADE | {"EBITDA", "DA"},
    "NET_INCOME": _TRADE | {"EBITDA", "EBIT", "DA", "INTEREST", "TAX"},
}
# Равенства с одним итогом: знак каждого слагаемого.
_SIGNS = {
    "I05": ("GROSS_PROFIT", (("REVENUE", 1), ("COGS", -1))),
    "I06": ("EBIT", (("EBITDA", 1), ("DA", -1))),
    "I09": ("DEBT_EOP", (("DEBT_BOP", 1), ("DEBT_DRAW", 1), ("DEBT_REPAY", -1))),
}


def _already_inside(model, code, records, extras):
    """Строка, «объяснившая» разницу, уже учтена в другом слагаемом: это двойной счёт."""
    for role in EQUALITY.get(code, ())[1:]:
        term = records.get(role)
        if not term:
            continue
        for sheet, row in extras:
            extra = dict(sheet=sheet, row=row)
            same = {
                name
                for name, rec in records.items()
                if (rec["sheet"], rec["row"]) == (sheet, row) or _row_covered_by(model, rec, extra)
            }
            if _row_covered_by(model, term, extra) or same & INSIDE.get(role, set()):
                return (
                    f"Строка {sheet} стр. {row} уже учтена в «{term.get('primary', '')}» и "
                    "прибавлена ещё раз: двойной счёт."
                )
    return ""


def _artifact(code, records):
    """Расхождение целиком создано самим двойным слагаемым, а не книгой."""
    if code not in _SIGNS:
        return True
    total, terms = _SIGNS[code]
    present = [(records[r], sign) for r, sign in terms if records.get(r)]
    if not records.get(total) or not present:
        return True
    values = [(_vals(rec), sign) for rec, sign in present]
    for p, value in _vals(records[total]).items():
        if any(p not in v for v, _ in values):
            continue
        gap = value - sum(sign * abs(v[p]) if sign < 0 else v[p] for v, sign in values)
        if abs(gap) > tolerance(value, gap) and not any(
            abs(abs(gap) - abs(v[p])) <= tolerance(gap, v[p]) for v, _ in values[1:]
        ):
            return False
    return True


def doubled(model, code, records):
    """Одна строка в двух ролях или слагаемое, уже входящее в другое слагаемое:
    такое равенство проверяет строку саму с собой или считает её дважды."""
    named = [(role, records[role]) for role in EQUALITY.get(code, ()) if records.get(role)]
    for i, (first, a) in enumerate(named):
        for j, (second, b) in enumerate(named[i + 1 :], i + 1):
            # В балансе общий итог правой части разбирает _balance_control.
            if code == "I01" and i:
                continue
            name = f"«{b.get('primary', '')}» ({b['sheet']}, стр. {b['row']})"
            if (a["sheet"], a["row"], a.get("vals")) == (b["sheet"], b["row"], b.get("vals")):
                return f"строка {name} занимает две роли: {first} и {second}"
            if i and j and code != "I03":
                for whole, part in ((a, b), (b, a)):
                    if _row_covered_by(model, whole, part):
                        return (
                            f"«{part.get('primary', '')}» уже входит по формуле в "
                            f"«{whole.get('primary', '')}» "
                            f"({whole['sheet']}, стр. {whole['row']}): "
                            "посчитана дважды"
                        )
    return ""


def _identity_control(
    code, title, target, terms, label, cross_block_note=True, model=None, idx=None
):
    if target is None or any(rec is None for _n, rec, _c in terms):
        missing = ([label] if target is None else []) + [n for n, rec, _c in terms if rec is None]

        return _result(code, title, NO_DATA, "не определены строки: " + ", ".join(missing))
    bad, detail, evidence, periods, note = identity_check(target, terms, label)
    if bad is None:
        return _result(code, title, _unchecked_status(detail), detail, evidence)
    status = BROKEN if bad else OK
    if status == OK and IMPLAUSIBLE_SIGN in note:
        status = PARTIAL
    # Тождество выполнилось - значит строки сопоставимы, и лист роли не важен.
    # А вот расхождение между строками РАЗНЫХ отчётов нарушением не объявляем:
    # это чаще разный состав показателя, чем ошибка модели.
    explained, rows = "", []
    cross = (_cross_block_note(target, terms)
             if bad and cross_block_note and code not in _CROSS_BLOCK_EXEMPT else "")
    if cross:
        status = PARTIAL
        note = f"{note} || {cross}"
    elif bad and model is not None:
        # Пробные равенства не перезаписывают исходные числа в отчёте.
        token = calculation.set(None)
        try:
            with probe(model):
                explained, rows = _explain_by_extras(model, idx, target, terms, label)
                extra = explained or _explain_by_formula_row(model, idx, target, terms, label)
        finally:
            calculation.reset(token)
        if explained:
            status = CALC
            note = f"{note} || {explained}"
        elif extra:
            status = PARTIAL
            note = f"{note} || {extra}"

    result = _result(
        code, title, status, (detail + " || " + note) if detail else note, evidence, periods
    )
    if explained:
        result.explained, result.extras = True, rows
        result.detail = f"{explained[:1].upper()}{explained[1:]}. " + result.detail.replace(
            f" || {explained}", ""
        )
    return result


def _unchecked_status(detail):
    """Разные валюты - данные есть, сверить их нельзя; иначе данных не хватило."""
    return PARTIAL if detail.startswith(CURRENCY_NOTE) else NO_DATA

def _continuity_only(code, title, bop, eop, note):
    """Только перенос остатка: конец периода N = начало N+1. Состав потоков не
    проверяется - неполный набор потоков дал бы ложное нарушение."""
    # Остатки с разных листов - обычно разные величины или единицы (компания:
    # «Лизинг!Долг» против «Итоги!Долг», 1 395 000 против 0.4193): «разрыв
    # переноса» между ними - артефакт выбора строк, а не ошибка модели.
    if bop.get("sheet") != eop.get("sheet"):
        return _result(
            code,
            title,
            PARTIAL,
            f"остаток на конец ({eop.get('sheet')}) и на начало ({bop.get('sheet')}) взяты "
            f"с разных листов - перенос остатка не сверялся || {note}",
            [f"остаток на конец: {eop.get('sheet')}", f"остаток на начало: {bop.get('sheet')}"],
        )
    cur = _currency_conflict(eop, bop)
    if cur:
        return _result(code, title, PARTIAL, f"{cur} - перенос остатка не сверялся || {note}")
    full = eop
    (eop, bop), order, fold = _align(eop, bop)
    pairs = _pairs(order, full)
    if not pairs:
        return _result(
            code, title, NO_DATA, "недостаточно общих периодов для проверки переноса остатка"
        )
    note = f"{note}; {fold}" if fold else note
    base = _common_scale(eop, bop)
    eop_v, bop_v = _vals_scaled(eop, base), _vals_scaled(bop, base)
    breaks = []
    for prev, cur in pairs:
        close, nxt = eop_v[prev], bop_v[cur]
        if (trace:=calculation.get()) is not None:
            prior=dict(eop,origins={cur:eop.get("origins",{}).get(prev) or [_addr(eop,prev)]})
            trace[cur]=close,nxt,[prior],[bop],base
        if abs(close - nxt) > tolerance(close, nxt):
            breaks.append(f"{prev}->{cur}: {_fmt(close)} против {_fmt(nxt)}")
    detail = (
        ("разрыв переноса остатка: " + "; ".join(breaks[:4]))
        if breaks
        else "перенос остатка сходится"
    )

    return _result(code, title, BROKEN if breaks else PARTIAL, detail + " || " + note,
                   [f"остаток на конец: {_addr(eop, order[0])}",
                    f"остаток на начало: {_addr(bop, order[0])}"], order)

def _rollforward_control(code, title, bop, eop, flows, label, model=None, idx=None):
    """Остаток на конец = остаток на начало + потоки. Если хотя бы один поток не
    определён, состав не проверяется: неполное тождество нарушено по построению."""
    if bop is None or eop is None:
        return _result(code, title, NO_DATA,
                       "не определены строки остатка на начало и/или на конец периода")
    if bop.get("sheet") != eop.get("sheet"):
        return _continuity_only(code, title, bop, eop, "остатки взяты с разных листов")
    missing = [n for n, rec, _c in flows if rec is None]
    if missing:
        return _continuity_only(code, title, bop, eop,
                                "состав не проверялся: не определены потоки " + ", ".join(missing))
    # Потоки с другого листа, чем сами остатки: график долга и ОДДС показывают
    # движение по-разному (в одном - по траншам, в другом - итогом за период),
    # и разложение остатка по ним даёт ложное нарушение. Перенос остатка при
    # этом проверить можно - он опирается только на сами остатки.
    outside = [
        n for n, rec, _c in flows if rec is not None and rec.get("sheet") != eop.get("sheet")
    ]
    if outside:
        return _continuity_only(code, title, bop, eop,
                                "состав не проверялся: потоки " + ", ".join(outside)
                                + f" взяты с другого листа, чем остатки ({eop.get('sheet')})")
    checked, extras, added = rollforward_check(bop, eop, list(flows), label, model, idx)
    bad, detail, evidence, periods, note = checked
    if bad is None:
        return _result(code, title, _unchecked_status(detail), detail, evidence)

    status = BROKEN if bad else (PARTIAL if added or IMPLAUSIBLE_SIGN in note else OK)
    text = (detail + " || " + note) if detail else note
    if added and not bad:
        text = f"{added} {text}"
    res = _result(code, title, status, text, evidence, periods)
    if added and not bad:
        # Дальнейшие шаги не поднимают статус: пропуск опускает его снова, а
        # explained не даёт назвать это «сходится по построению».
        res.explained = True
        res.gaps.append("место строки сверх обычного состава долга подтверждает человек")
    # Для проверки двойного счёта: добавка не должна сидеть внутри слагаемого.
    res.extras = extras

    return res

def _movement(prev, p, delta, expected, retained, income, div):
    if (trace := calculation.get()) is None:
        return
    origins = []
    for period in (prev,p):
        origins.extend(retained.get("origins",{}).get(period) or [_addr(retained,period)])
    lhs = dict(retained, origins={p:origins})
    rhs = [income]
    if div and p in _vals(div):
        rhs.append(div)
    trace[p] = delta,expected,[lhs],rhs,_common_scale(retained,income,div)


def _other_rows(model, idx, retained, pairs, expected, base):
    """Расхождение движения, равное строкам из формулы самой накопленной прибыли
    (выплаты под своим названием, переоценка): названия этих строк или None."""
    sh = model.by_name.get(retained["sheet"]) if model is not None else None
    names, records = set(), {(r["sheet"], r["row"]): r for r in (idx or {}).values()}

    def value(name, row, col):
        # Слагаемое - в шкале движения; без названной единицы - как есть.
        rec = records.get((name, row))
        known = base and rec and unit_scale(rec.get("units")) > 0
        return (model.by_name[name].val(row, col) or 0) * (_scale_of(rec) / base if known else 1)

    for prev, cur in pairs:
        delta, want, income = expected[cur]
        if abs(delta - want) <= tolerance(delta, want):
            continue
        cell, before = retained["cells"].get(cur), retained["cells"].get(prev)
        if sh is None or not cell or not before:
            return None
        terms = signed_refs(sh.formula(*cell), sh.name) or []
        rest = [t for t in terms if (t[1], t[2], t[3]) != (sh.name, *before)]
        if len(rest) != len(terms) - 1:
            return None
        values = [(s * value(n, r, col), n, r) for s, n, r, col in rest]
        own = next((v for v in values if abs(v[0] - income) <= tolerance(v[0], income)), None)
        if own is None:
            return None
        values.remove(own)
        extra = [v for v in values if abs(v[0]) > NOISE]
        rows = sum(v[0] for v in extra)
        match(cur, delta, want + rows, tolerance(delta, want),
              cells_of(retained, prev) + cells_of(retained, cur)
              + [f"{n}!{_col_letters(col)}{r}" for _, n, r, col in rest], base,
              gap=delta - want - rows)
        if abs(delta - want - rows) > tolerance(delta, want):
            return None
        names.update((n, r) for _, n, r in extra)
    labels = {(r["sheet"], r["row"]): r["primary"] for r in (idx or {}).values()}
    text = ", ".join(
        f"«{labels.get((n, r), 'без подписи')}» ({n}, стр. {r})" for n, r in sorted(names)
    )
    return (text, sorted(names)) if names else None


def _retained_control(code, title, re_rec, ni, div, focus="", model=None, idx=None):
    """Нераспределённая прибыль: остаток(N) - остаток(N-1) = чистая прибыль - дивиденды."""
    if re_rec is None:
        return _result(code, title, NO_DATA, "строка нераспределённой прибыли не определена")
    if ni is None:
        return _result(code, title, PARTIAL, "чистая прибыль не определена - движение не разложить")
    cur = _currency_conflict(re_rec, ni, div)
    if cur:
        return _result(code, title, PARTIAL, f"{cur} - движение не сверялось")
    full = re_rec
    (re_rec, ni), div, periods, fold = _align_optional((re_rec, ni), div)
    pairs = _pairs(periods, full)
    if not pairs:
        return _result(code, title, NO_DATA, "недостаточно общих периодов")
    re_vals, ni_vals, div_vals = _scaled_vals(re_rec, ni, div)
    bad, shown, moved = [], [], {}
    for prev, cur in pairs:
        delta = re_vals[cur] - re_vals[prev]
        expected = ni_vals[cur] - abs(div_vals.get(cur, 0.0))
        _movement(prev,cur,delta,expected,re_rec,ni,div)
        shown.append(f"{cur}: изменение {_fmt(delta)}, прибыль минус дивиденды {_fmt(expected)}")
        moved[cur] = delta, expected, ni_vals[cur]
        if abs(delta - expected) > tolerance(delta, expected):
            bad.append(shown[-1])
    note = focus or ("дивиденды учтены" if div is not None else
                     "строка дивидендов не найдена - движение проверено без них")
    if fold:
        note += f"; {fold}"
    status, lead, extras = BROKEN if bad else OK, "", []
    base = _common_scale(re_rec, ni, div)
    if bad and not fold and (found := _other_rows(model, idx, full, pairs, moved, base)):
        rows, extras = found
        status = CALC
        lead = (
            f"Разница целиком равна строке {rows}, она входит в формулу накопленной "
            "прибыли; проверьте, что так задумано. "
        )

    result = _result(code, title, status,
                   lead + ("; ".join(bad[:4]) if bad else "; ".join(shown[:3])) + " || " + note,
                   [f"нераспределённая прибыль: {_addr(re_rec, periods[0])}",
                    f"чистая прибыль: {_addr(ni, periods[0])}"], periods)
    result.explained, result.extras = bool(lead), extras
    return result

# Так в книгах пишут пустую клетку.
_BLANK = {"", "-", "–", "—", "x", "х", "n/a", "na", "н/д", "н.д."}


def _not_number(value, raw):
    """Вместо числа ошибка Excel или текст."""
    return value is None and isinstance(raw, str) and raw.strip().casefold() not in _BLANK


def _dividends_control(code, title, re_rec, ni, div):
    """Дивиденды уменьшают нераспределённую прибыль - только в периодах выплат.

    Раньше I12 вызывал ту же сверку, что I02, на тех же строках: одно
    расхождение движения давало два НАРУШЕНО. Здесь нарушение - только то, что
    объясняется дивидендами: изменение остатка равно прибыли без их вычета.
    Остальные расхождения движения - предмет I02."""
    if re_rec is None or ni is None:
        return _result(
            code, title, NO_DATA, "нераспределённая прибыль или чистая прибыль не определены"
        )
    cur = _currency_conflict(re_rec, ni, div)
    if cur:
        return _result(code, title, PARTIAL, f"{cur} - не сверялось")
    full, whole = re_rec, div
    (re_rec, ni), div, periods, fold = _align_optional((re_rec, ni), div)
    pairs = _pairs(periods, full)
    if not pairs:
        return _result(code, title, NO_DATA, "недостаточно общих периодов")
    re_vals, ni_vals, div_vals = _scaled_vals(re_rec, ni, div)
    paid = [(prev, p) for prev, p in pairs if abs(div_vals.get(p, 0.0)) > NOISE]
    if not paid:
        # «Не выплачиваются» решает вся строка, а не обрезок под сверку, и неизвестное
        # значение - не ноль.
        own = _vals(whole) if whole else {}
        beside = (whole or {}).get("beside") or {}
        own |= {p: v[0] for p, v in beside.items() if v[0] is not None}
        elsewhere = [p for p, v in own.items() if abs(v) > NOISE]
        known = bool(own) and all(p in div_vals for _, p in pairs) and not (
            whole.get("unknown")
            or whole.get("beside_unknown")
            or any(_not_number(v, raw) for v, _, raw in [*whole["vals"].values(), *beside.values()])
        )
        nothing = "влияние на капитал проверять не на чем"
        status = CALC
        said = f"выплат не видно, но значения дивидендов известны не за все периоды - {nothing}"
        if elsewhere:
            said = ("выплаты есть только в периодах, где сверять не с чем: "
                    + ", ".join(elsewhere[:4]) + (" и другие" if len(elsewhere) > 4 else ""))
        elif known:
            status = NOT_APPLICABLE
            said = (f"в строке дивидендов за {_span_text(sorted(own))} только нули, "
                    f"выплат нет - {nothing}")
        log.info("finance check=%s step=dividends outcome=%s reason=%s", code,
                 "not_applicable" if status == NOT_APPLICABLE else "calculated",
                 "paid_elsewhere" if elsewhere else "all_zero" if known else "value_unknown")
        for prev, p in pairs:
            _movement(prev, p, re_vals[p] - re_vals[prev], ni_vals[p], re_rec, ni, div)
        return _result(
            code,
            title,
            status,
            said + (f" || {fold}" if fold else ""),
            [f"дивиденды: {_addr(div, periods[0])}"],
            periods,
        )
    ok, bad, other = [], [], []
    for prev, p in paid:
        delta, d = re_vals[p] - re_vals[prev], abs(div_vals[p])
        expected = ni_vals[p] - d
        _movement(prev,p,delta,expected,re_rec,ni,div)
        line = f"{p}: изменение {_fmt(delta)}, прибыль {_fmt(ni_vals[p])}, дивиденды {_fmt(d)}"
        if abs(delta - expected) <= tolerance(delta, expected):
            ok.append(line)
        elif abs(delta - ni_vals[p]) <= tolerance(delta, ni_vals[p]):
            bad.append(line + " - дивиденды не уменьшили остаток")
        else:
            other.append(p)
    note = (
        f"в {len(other)} периодах выплат движение не объясняется ни с дивидендами, ни без них - "
        f"см. I02"
        if other
        else "проверены периоды выплат дивидендов"
    )
    if fold:
        note += f"; {fold}"
    status = BROKEN if bad else (OK if ok and not other else PARTIAL)

    return _result(
        code,
        title,
        status,
        ("; ".join(bad[:4]) if bad else "; ".join(ok[:3]) or "-") + " || " + note,
        [
            f"дивиденды: {_addr(div, paid[0][1])}",
            f"нераспределённая прибыль: {_addr(re_rec, paid[0][1])}",
        ],
        periods,
    )

def _cash_control(code, title, bop, eop, cfo, fcf):
    """Денежные средства: перенос остатка проверяется строго, состав - справочно.
    Полный состав потока (операционный + инвестиционный + финансовый) в модели
    может быть не локализован, поэтому нарушением расхождение не считается."""
    if bop is None or eop is None:
        return _result(code, title, NO_DATA,
                       "остаток денежных средств на начало и/или на конец не определён")
    res = _continuity_only(code, title, bop, eop, "состав потока показан справочно")
    (eop, bop, flow), order, _fold = _align(eop, bop, cfo or fcf)
    if flow is not None and order:
        rows = []
        eop_v, bop_v, flow_v = _scaled_vals(eop, bop, flow)
        for p in order[:4]:
            change = eop_v[p] - bop_v[p]
            known = flow_v.get(p)
            if known is None:
                continue
            rows.append(f"{p}: изменение остатка {_fmt(change)}, известный поток {_fmt(known)}")
        if rows:
            res.detail += " || " + "; ".join(rows)

    return res

def _aligned_ratio(num, den):
    """Коэффициент по двум рядам с приведением периодичности (долг/EBITDA,
    маржа, ICR): годовой знаменатель и квартальный числитель - не повод
    отказаться от расчёта."""
    if num is None or den is None:
        return {}, ""
    if _unit_gap(num, den):
        return {}, ""
    (num, den), periods, fold = _align(num, den)

    return _ratio_series(num, den, periods), fold

def _per_year(periods, fold):
    """Сколько периодов этой частоты в году (месяц 12, квартал 4); после
    свёртки к годам и для годовых меток - 1."""
    if fold:
        return 1
    return SUBPERIODS_PER_YEAR.get(label_freq(list(periods)) or "", 1)

def _stock_to_annual_flow(stock, flow, nonpositive=None):
    """({период: остаток / поток за год}, пояснение).

    Периоды с потоком за год <= 0 в отношение не входят и, если передан список
    nonpositive, дописываются в него: долг / отрицательная EBITDA = «-20x» -
    не нагрузка, а её отсутствие покрытия, и печатать это как коэффициент нельзя.

    Долг - это остаток на дату, EBITDA - поток за период. На помесячной модели
    их прямое отношение делило долг на EBITDA ОДНОГО месяца: компания получал
    «долг/EBITDA 17.6x ... 80x» при годовых ~1.5x. Поток приводится к году:
    сумма за последние 12 месяцев / 4 квартала (LTM). В начале ряда, где
    полного года ещё нет, отношение не считается: поток первого месяца x 12 на
    разгоне проекта давал «долг / EBITDA 833x». Только если полного года нет во
    всём ряду, поток периода умножается на число периодов в году - с пометкой."""
    if stock is None or flow is None or _unit_gap(stock, flow):
        return {}, ""
    (stock_a, flow_a), periods, fold = _align(stock, flow)
    if not periods:
        return {}, ""
    k = _per_year(periods, fold)
    base = _common_scale(stock_a, flow_a)
    s, f = _vals_scaled(stock_a, base), _vals_scaled(flow_a, base)
    order = list(f)
    out = OrderedDict()
    full_year = k > 1 and any(order.index(p) >= k - 1 for p in periods)
    skipped = 0
    for p in periods:
        i = order.index(p)
        if k > 1 and i < k - 1 and full_year:
            skipped += 1
            continue
        year = sum(f[q] for q in order[i - k + 1:i + 1]) if k > 1 and i >= k - 1 else f[p] * k
        if year > EPS or (nonpositive is None and abs(year) > EPS):
            out[p] = s[p] / year
            if (data := ratios.get()) is not None:
                window = order[max(0,i-k+1):i+1] if i>=k-1 else [p]
                data[p] = (out[p], [(stock_a,p), *((flow_a,q) for q in window)])
        elif nonpositive is not None:
            nonpositive.append(p)
    notes = [fold] if fold else []
    if k > 1 and full_year:
        notes.append(
            f"поток приведён к году: сумма за последние {k} периодов (LTM)"
            + (f"; первые {skipped} периодов без полного года не считались" if skipped else "")
        )
    elif k > 1:
        notes.append(f"полного года в ряду нет - поток периода умножен на {k} (оценка)")

    return out, "; ".join(notes)

def _ratio_series(num, den, periods):
    """Коэффициент num/den по общим периодам.

    Единицы обязательны к приведению: долг в млн против EBITDA в тыс. давал
    2000x вместо 2.0x, а маржа - 0.0% вместо 25%. Проценты не масштабируются
    (доля к деньгам не приводится), поэтому _scale_of возвращает для них 1.0."""
    base = _common_scale(num, den)
    if _unit_gap(num, den):
        return OrderedDict()
    nvals, dvals = _vals_scaled(num, base), _vals_scaled(den, base)
    out = OrderedDict()
    for p in periods:
        d = dvals.get(p)
        n = nvals.get(p)
        if n is None or d is None or abs(d) < EPS:
            continue
        out[p] = n / d
        if (data := ratios.get()) is not None:
            data[p] = (out[p],[(num,p),(den,p)])

    return out


_COVER_DEPTH = 3

def _row_covered_by(model, target, other, depth=_COVER_DEPTH):
    """Строка other входит в итог target - напрямую или через промежуточные
    итоги того же листа.

    Обход по цепочке обязателен: в типовой форме «Пассив = SUM(Обязательства,
    Капитал)», а ролью EQUITY может быть выбрана ПОДСТРОКА капитала
    («Акционерный/уставный капитал»). Проверка на один шаг её не видела, капитал
    добавлялся в тождество вторым слагаемым и давал ложное «баланс не сходится»
    ровно на величину этой строки (реальный случай: эталонная книга,
    дельта -215 000 во всех периодах при сходящемся балансе)."""
    sh = model.by_name.get(target["sheet"]) if model is not None else None
    if sh is None or other is None or other.get("row") is None:
        return False
    if other["sheet"] != target["sheet"]:
        return False
    sheet = target["sheet"]
    row = other["row"]
    seen = set()
    # (строка, столбец) итогов, состав которых ещё предстоит раскрыть.
    frontier = [(r, c) for _p, (r, c) in list((target.get("cells") or {}).items())[:3]]
    for _ in range(max(1, depth)):
        nxt = []
        for r, c in frontier:
            if (r, c) in seen:
                continue
            seen.add((r, c))
            f = sh.formula(r, c)
            if not f:
                continue
            # Только слагаемое: множитель, MIN и IF строку в итог не включают.
            for _sign, s, rr, cc in signed_refs(f, sheet) or ():
                if s != sheet or cc != c:
                    continue
                if rr == row:
                    return True
                # Промежуточные итоги этого же столбца - раскрываем на следующем шаге.
                if (rr, c) not in seen and sh.formula(rr, c):
                    nxt.append((rr, c))
        if not nxt:
            break
        frontier = nxt

    return False

# Подпись называет и капитал, и обязательства: это итог всей правой части, даже
# когда значения пришли ссылками с другого листа и формулы сложения нет.
_BOTH_SIDES = re.compile(
    r"капитал.*(долг|обязательств)|обязательств.*капитал|equity.*liabilit|liabilit.*equity", re.I
)


def _balance_control(code, title, model, assets, liabilities, equity):
    """Баланс сходится. В типовой форме итог пассива УЖЕ включает капитал, и
    тождество «актив = обязательства + капитал» дало бы ложное нарушение;
    состав пассива раскладываем только если по формуле капитал в итог не входит."""
    if assets is None or liabilities is None:
        missing = [n for n, rec in (("итог актива", assets),
                                    ("итог пассива / обязательства", liabilities)) if rec is None]

        return _result(code, title, NO_DATA, "не определены строки: " + ", ".join(missing))
    one_total = ""
    if equity is not None:
        if (equity["sheet"], equity["row"]) == (liabilities["sheet"], liabilities["row"]) or (
            _BOTH_SIDES.search(str(liabilities.get("primary") or ""))
        ):
            equity, one_total = None, " || итог правой части один - актив сверен с ним напрямую"
        elif _row_covered_by(model, equity, liabilities):
            liabilities, equity = equity, None
            one_total = " || итог правой части уже включает обязательства - сверен с ним"
    if equity is not None and not _row_covered_by(model, liabilities, equity):
        return _identity_control(code, title, assets,
                                 [("обязательства", liabilities, 1.0), ("капитал", equity, 1.0)],
                                 "активы")
    res = _identity_control(code, title, assets, [("пассивы", liabilities, 1.0)], "активы")
    res.detail += one_total or (" || итог пассива по формуле уже включает капитал - сверены итоги"
                   if equity is not None else
                   " || строка капитала не определена - сверены итоги актива и пассива")

    return res

def integrity_controls(model, idx, roles, *, only=None):
    """I01-I14: у каждого контроля всегда есть статус."""
    r = lambda code: roles[code].rec if code in roles else None  # noqa: E731
    out = []

    re_rec, ni, div = r("RETAINED_EARNINGS"), r("NET_INCOME"), r("DIVIDENDS")
    if only is None or only == "I01":
        out.append(_balance_control("I01", "Баланс сходится", model,
                                    r("ASSETS"), r("LIABILITIES"), r("EQUITY")))

    if only is None or only == "I02":
        out.append(
            _retained_control(
                "I02", "Нераспределённая прибыль", re_rec, ni, div, model=model, idx=idx
            )
        )

    if only is None or only == "I03":
        out.append(_cash_control("I03", "Денежные средства: перенос остатка и поток",
                                 r("CASH_BOP"), r("CASH_EOP"), r("CFO"), r("FCF")))

    if only is None or only == "I04":
        out.append(_sum_formula_control("I04", "Выручка = сумма составляющих", model, r("REVENUE")))

    if only is None or only == "I05":
        out.append(_identity_control(
            "I05", "Валовая прибыль = выручка - себестоимость", r("GROSS_PROFIT"),
            [("выручка", r("REVENUE"), 1.0), ("себестоимость", r("COGS"), None)], "валовая прибыль",
            model=model, idx=idx))

    if only is None or only == "I06":
        out.append(_identity_control(
            "I06", "EBIT = EBITDA - амортизация", r("EBIT"),
            [("EBITDA", r("EBITDA"), 1.0), ("амортизация", r("DA"), None)], "EBIT",
            model=model, idx=idx))

    if only is None or only == "I07":
        out.append(_da_control("I07", "Амортизация согласована между отчётами", idx, roles, model))

    if only is None or only == "I08":
        out.append(_nwc_control("I08", "Оборотный капитал", idx, roles))

    if only is None or only == "I09":
        out.append(_rollforward_control(
            "I09", "Долг: начало + выборка - погашение = конец", r("DEBT_BOP"), r("DEBT_EOP"),
            [("выборка", r("DEBT_DRAW"), 1.0), ("погашение", r("DEBT_REPAY"), None)],
            "долг на конец", model=model, idx=idx))

    if only is None or only == "I10":
        out.append(
            _interest_control("I10", "Проценты соответствуют ставке и базе долга", model, roles)
        )

    if only is None or only == "I11":
        out.append(_tax_control("I11", "Налог на прибыль", roles))

    if only is None or only == "I12":
        if r("DIVIDENDS") is None:
            out.append(_result("I12", "Дивиденды и капитал", NOT_APPLICABLE,
                               "строки дивидендов в модели не найдены"))
        else:
            out.append(_dividends_control("I12", "Дивиденды уменьшают капитал", re_rec, ni, div))

    if only is None or only == "I13":
        out.append(_scenario_control("I13", "Сценарии", model, idx))

    if only is None or only == "I14":
        out.append(_capex_control("I14", "CAPEX и график инвестиций", idx, roles, model))

    records = {role: match.rec for role, match in roles.items()}
    for at, item in enumerate(out):
        if item.extras and (inside := _already_inside(model, item.code, records, item.extras)):
            item.status, item.explained, item.proven = BROKEN, False, True
            item.detail = f"{inside} {item.detail}"
        if not (text := doubled(model, item.code, records)):
            continue
        if item.status == BROKEN and not _artifact(item.code, records):
            item.detail = f"{item.detail} Кроме того, {text}."
        else:
            out[at] = _result(item.code, item.title, PARTIAL, text + " - не сверялось")

    return annotate_sources(out, roles, model)


# =SUM(диапазон[; диапазон...]) и ничего больше: аргументы - ссылки и диапазоны.
_PURE_SUM_RE = re.compile(
    r"^=\s*(?:SUM|СУММ)\s*\(\s*(?:'[^']+'!|[^\s(),;'!]+!)?\$?[A-Z]{1,3}\$?\d*(?::\$?[A-Z]{1,3}\$?\d*)?"
    r"(?:\s*[,;]\s*(?:'[^']+'!|[^\s(),;'!]+!)?\$?[A-Z]{1,3}\$?\d*(?::\$?[A-Z]{1,3}\$?\d*)?)*\s*\)\s*$",
    re.I)

def _sum_formula_control(code, title, model, rec):
    """Строка-итог сверяется с суммой ячеек собственного диапазона.

    Совпадение ничего не доказывает о составе: Excel сам посчитал эту сумму,
    и в пересчитанной модели она всегда равна сумме своего диапазона. Поэтому
    совпадение - не «ПРОВЕРЕНО», а частичный результат с пояснением. Полнота
    диапазона (забытая строка, перезаписанное значение) - находки шага 1.
    Расхождение - реальный сигнал: кеш не пересчитан или значение вписано
    поверх формулы."""
    if rec is None:
        return _result(code, title, NO_DATA, "строка не определена")
    sh = model.by_name.get(rec["sheet"])
    checked, bad, evidence = [], [], []
    for period, (row, col) in list(rec.get("cells", {}).items()):
        f = sh.formula(row, col) if sh else None
        # Только формула, которая целиком является суммой. «=SUM(C5:C6)-C3»
        # раньше проходило по префиксу, а складывались ВСЕ ссылки, включая
        # вычитаемую: верное значение 25 против «суммы» 45 - ложное НАРУШЕНО.
        if not f or not _PURE_SUM_RE.match(str(f)):
            continue
        total = 0.0
        found = False
        unknown = False
        inputs = []
        for s, r1, c1, r2, c2 in parse_ranges(f, rec["sheet"], None, model.sheetnames,
                                              model.names_for(rec["sheet"])):
            src = model.by_name.get(s)
            if src is None:
                continue
            # Весь диапазон, а не первые 500 строк (SUM(C:C), длинный график),
            # но не дальше последней строки листа.
            # У парсера границы наблюдений не ограничивают явную ссылку.
            last_row = r2 if r2 < 1048576 else src.max_row
            last_col = c2 if c2 < 16384 else src.max_col
            for rr in range(r1, last_row + 1):
                for cc in range(c1, last_col + 1):
                    v = src.val(rr, cc)
                    stored = getattr(src, "_map", None)
                    if stored is not None:
                        # Не прочитанная ячейка или формула без значения: сумма неполная.
                        cell = stored.get((rr, cc))
                        unknown = unknown or cell is None or bool(cell[0] and cell[1] is None)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        total += float(v)
                        found = True
                        if calculation.get() is not None:
                            inputs.append(f"{s}!{_col_letters(cc)}{rr}")
        value = rec["vals"].get(period, (None,))[0]
        if unknown or not found or value is None:
            continue
        checked.append(period)
        if (trace := calculation.get()) is not None:
            rhs = dict(rec, origins={period:inputs})
            trace[period] = value, total, [rec], [rhs], None
        if abs(value - total) > tolerance(value, total):
            bad.append(f"{period}: значение {_fmt(value)}, сумма диапазона {_fmt(total)}")
            evidence.append(f"{_addr(rec, period)} {f[:80]}")
    if not checked:
        return _result(code, title, NO_DATA,
                       "строка не является суммой диапазона - состав проверить нечем")

    if bad:
        return _result(code, title, BROKEN, "; ".join(bad[:4]), evidence, checked)

    return _result(code, title, PARTIAL,
                   "итог - формула суммы, значение совпадает с суммой её диапазона; состав "
                   "выручки этим не проверяется (полноту диапазона см. в находках шага 1)",
                   evidence, checked)


def _rescale(a, b, vb):
    """Значение строки b в единицах строки a (млн руб. -> тыс. руб. и т.п.).

    Без этого «Амортизация» в ОДДС (млн руб.) и в ОПУ (тыс. руб.) сравнивались
    как голые числа: 60 против 0.06 уходило в отчёт как НАРУШЕНО."""
    sa, sb = unit_scale((a or {}).get("units")), unit_scale((b or {}).get("units"))
    if sa > 0 and sb > 0 and sa != sb:
        return vb * sb / sa, f"{b.get('units')} -> {a.get('units')}"

    return vb, ""

def _unit_conflict(a, b):
    """Проценты против денег или разные валюты: приводить нечем, сравнение
    бессмысленно."""
    sa, sb = unit_scale((a or {}).get("units")), unit_scale((b or {}).get("units"))

    return (sa == -1) != (sb == -1) or bool(_currency_conflict(a, b))

def _cross_lead(anchor_key, key, anchor, rec, diff, total):
    """Первая фраза расхождения отчётов: что с чем, на сколько, когда и где."""
    deltas = []
    for p in diff:
        va, vb = _vals(anchor)[p], _rescale(anchor, rec, _vals(rec)[p])[0]
        if va * vb < 0:
            vb = -vb  # расход со знаком минус - та же величина
        deltas.append(va - vb)
    low, high = min(deltas, key=abs), max(deltas, key=abs)
    size = _amount(low, anchor)
    if abs(high - low) > tolerance(high, low):
        size = f"от {size} до {_amount(high, anchor)}"
    cells = [
        (r.get("origins", {}).get(diff[0]) or [_addr(r, diff[0])])[0] for r in (anchor, rec)
    ]
    left, right = (k.split("!", 1)[-1] for k in (anchor_key, key))
    return (
        f"«{left}» не сходится с «{right}»: разница {size} в {len(diff)} из {total} "
        f"периодов, {_span_text(diff)} ({', '.join(cells)})."
    )


def _values_match(a, b, period):
    """Совпадение с учётом знаковой конвенции (в ОДДС расход часто со знаком
    минус) и разного масштаба единиц измерения."""
    va = _vals(a)[period]
    vb, _note = _rescale(a, b, _vals(b)[period])
    tol = tolerance(va, vb)

    return abs(va - vb) <= tol or abs(abs(va) - abs(vb)) <= tol

SEMANTICS_RU = {
    "BOP": "остаток на начало",
    "EOP": "остаток на конец",
    "FLOW": "поток за период",
    "RATE": "ставка/доля/цена",
    "BALANCE": "остаток",
    "CUMULATIVE": "накопительный итог",
}
# Ставка и поток несопоставимы; остаток и поток - тоже. Остальные пары
# (BALANCE/EOP, UNKNOWN с чем угодно) оставляем сверке: там расхождение
# содержательно.
_SEM_KIND = {"RATE": "rate", "FLOW": "flow", "BOP": "stock", "EOP": "stock",
             "BALANCE": "stock", "CUMULATIVE": "stock"}

def _semantics_conflict(a, b):
    ka = _SEM_KIND.get((a or {}).get("time_semantics"))
    kb = _SEM_KIND.get((b or {}).get("time_semantics"))

    return bool(ka and kb and ka != kb)

# Разница масштабов, при которой строки заведомо не одна величина: коэффициент
# (0.000004) против денежной суммы (10 460). Подпись и единицы тут не помогают -
# "Рост CAPEX на рост ИЦП" по словам выглядит как CAPEX и единиц не имеет.
_SCALE_GAP = 1e4

def _scale_conflict(a, b):
    def typical(rec):
        vals = [abs(v) for v in _vals(rec).values() if abs(v) > EPS]

        return sorted(vals)[len(vals) // 2] if vals else None

    ta, tb = typical(a), typical(b)
    if not ta or not tb:
        return False
    sa, sb = unit_scale((a or {}).get("units")), unit_scale((b or {}).get("units"))
    if sa > 0 and sb > 0:           # приводим к общей шкале, если единицы известны
        ta, tb = ta * sa, tb * sb
    hi, lo = max(ta, tb), min(ta, tb)

    return hi / lo >= _SCALE_GAP

COMPONENT_RATIO = 5.0

def _typical_ratio(a, b):
    """|b| / |a| по медианам ненулевых значений, в общих единицах; None - если не
    посчитать."""
    def typical(rec):
        vals = sorted(abs(v) for v in _vals(rec).values() if abs(v) > EPS)
        return vals[len(vals) // 2] if vals else None
    ta, tb = typical(a), typical(b)
    if not ta or not tb:
        return None
    sa, sb = unit_scale((a or {}).get("units")), unit_scale((b or {}).get("units"))
    if sa > 0 and sb > 0:
        ta, tb = ta * sa, tb * sb
    return tb / ta

_UNIT_STEPS = (1e3, 1e6, 1e9)

def _unlabeled_scale(a, b, periods, ratio):
    """Множитель b -> a (1000, 1/1000, ...), если b отличается ровно на степень
    тысячи и после пересчёта совпадает с a в каждом общем периоде; иначе None."""
    va, vb = _vals(a), _vals(b)
    for step in _UNIT_STEPS:
        for k in (step, 1 / step):
            if abs(ratio * k - 1) > 0.02:
                continue
            pts = [p for p in periods if p in va and p in vb]
            if pts and all(abs(va[p] - vb[p] * k) <= tolerance(va[p], vb[p] * k)
                           or abs(abs(va[p]) - abs(vb[p] * k)) <= tolerance(va[p], vb[p] * k)
                           for p in pts):
                return k

    return None

_BREAKDOWN_SPLIT_RE = re.compile(r"\s*[(,]\s*")
_UNIT_TAIL_RE = re.compile(
    r"^(?:тыс\.?|млн\.?|млрд\.?)?\s*(?:руб\.?|рублей|долл\.?|usd|eur)?\.?$|^%$|^x$", re.I)

_TOTAL_WORD_RE = re.compile(r"\s+(всего|итого|total)\s*$", re.I)
_NOT_QUALIFIER_RE = re.compile(r"^(?:к|в|на|от|до|за|per|to|as|of|/|%)(?:\s|$)", re.I)

def _is_unit_tail(text):
    return bool(_UNIT_TAIL_RE.match(text.strip()))

def _breakdown_parts(key):
    """(основа подписи, уточнение): "Капитальные затраты (фин. кредитом компании)" ->
    ("капитальные затраты", "фин. кредитом компании")."""
    label = _label_of(key).strip().lower().replace("ё", "е")
    chunks = _BREAKDOWN_SPLIT_RE.split(label, 1)
    head = chunks[0].strip()
    tail = chunks[1].strip().rstrip(")") if len(chunks) > 1 else ""
    # "Капитальные затраты всего" - тот же показатель, что "Капитальные
    # затраты", но итоговый: слово-итог уезжает в уточнение, иначе
    # составляющая и итог выглядят как разные показатели.
    m = _TOTAL_WORD_RE.search(head)
    if m:
        head, tail = head[:m.start()].strip(), (tail or m.group(1))

    return head, tail

def _breakdown_components(keys):
    """Ключи строк, которые являются СОСТАВЛЯЮЩИМИ разбивки: у строки есть
    содержательное уточнение (не единица и не "всего"), и рядом есть строка с
    той же основой и другим уточнением.

    Опору ("Капитальные вложения") с составляющими чужой разбивки
    ("Капитальные затраты (фин. кредитом компании)", "... (фин. прочими
    кредиторами)") сравнивать нельзя: у них разная основа подписи, поэтому
    попарная проверка _breakdown_siblings их не отсеивала, и итог сверялся с
    частью - ложное НАРУШЕНО (эталонная книга, I14)."""
    parts = {k: _breakdown_parts(k) for k in keys}
    # Уточнение без скобок и запятой: «Амортизация ОС», «Амортизация НМА» при
    # строке «Амортизация» - та же разбивка, что «Амортизация (ОС)». Раньше без
    # скобок они сверялись с итогом и давали НАРУШЕНО.
    heads = {h for h, t in parts.values() if h}
    for k, (head, tail) in list(parts.items()):
        if tail:
            continue
        base = max((h for h in heads if head.startswith(h + " ")), key=len, default=None)
        rest = head[len(base) + 1:].strip() if base else ""
        # «Амортизация к выручке», «Амортизация в % от выручки» - отношение, а
        # не составляющая: такие хвосты разбивкой не считаются.
        if base and len(rest.split()) <= 3 and not _NOT_QUALIFIER_RE.match(rest):
            parts[k] = (base, rest)
    out = set()
    for k, (head, tail) in parts.items():
        if not tail or _is_unit_tail(tail) or _TOTAL_WORD_RE.search(" " + tail):
            continue
        if any(h == head and t != tail for k2, (h, t) in parts.items() if k2 != k):
            out.add(k)

    return out

def _breakdown_siblings(key_a, key_b):
    """Две строки - слагаемые одной разбивки: общий префикс подписи и разные
    уточнения в скобках/после запятой ("Капитальные затраты (фин. кредитом компании)"
    и "Капитальные затраты (фин. операционной деятельностью)")."""
    ha, ta = _breakdown_parts(key_a)
    hb, tb = _breakdown_parts(key_b)
    if not (ha and ha == hb) or ta == tb:
        return False
    # Уточнение должно быть содержательным ("фин. кредитом компании", "всего"),
    # а не единицей измерения: "Амортизация, тыс. руб." и "Амортизация" -
    # одна и та же строка, её сверять нужно.
    qualifiers = [t for t in (ta, tb) if t and not _is_unit_tail(t)]

    return bool(qualifiers)

_SHIFT_RE = re.compile(r"[+\-−–]\s*\d+(?:[.,]\d+)?\s*%")
_PRECEDENT_CELLS = 400

def _same_values(a, b):
    """Строки совпадают на всех общих периодах (с учётом единиц и знака) -
    ссылка-копия, а не слагаемое."""
    (a2, b2), periods, _fold = _align(a, b)
    return bool(periods) and all(_values_match(a2, b2, p) for p in periods)

_PRECEDENT_DEPTH = 5

def _precedent_rows(model, rec, depth=_PRECEDENT_DEPTH):
    """{(лист, строка)}, из которых по формулам собираются первая и последняя
    ячейки ряда - с переходом на другие листы, до depth уровней. Первая ячейка
    бывает фактом-числом, поэтому берётся и последняя; глубина 5 - потому что
    «Maintenance DC CAPEX» входил в итог CAPEX компания через 4 уровня."""
    out = set()
    if model is None or rec is None:
        return out
    items = list((rec.get("cells") or {}).values())
    cells = [(rec.get("sheet"), r, c) for r, c in dict.fromkeys(items[:1] + items[-1:])]
    seen = set()
    for _ in range(depth):
        nxt = []
        for sheet, r, c in cells:
            if (sheet, r, c) in seen or len(seen) > _PRECEDENT_CELLS:
                continue
            seen.add((sheet, r, c))
            sh = model.by_name.get(sheet)
            f = sh.formula(r, c) if sh else None
            if not f:
                continue
            for s, r1, c1, r2, c2 in parse_ranges(
                f, sheet, None, model.sheetnames, model.names_for(sheet)
            ):
                if (r2 - r1 + 1) * (c2 - c1 + 1) > 200:
                    continue
                src = model.by_name.get(s)
                for rr in range(r1, r2 + 1):
                    out.add((s, rr))
                    for cc in range(c1, c2 + 1):
                        if src is not None and src.formula(rr, cc):
                            nxt.append((s, rr, cc))
        if not nxt:
            break
        cells = nxt

    return out

def _cross_report_control(code, title, anchor, others, empty_note, single_note, model=None,
                          groups=None, repeated=((), {})):
    """Одна величина в разных отчётах должна совпадать.

    Опорная строка - та, что определена ролью; сравниваем со ВСЕМИ остальными
    одноимёнными строками. Раньше брались первые две строки по порядку индекса,
    и на демо-модели сравнивались «Capex 2024!Амортизация» с «P&L!Амортизация» -
    пара, которую никто не выбирал."""
    if anchor is None:
        return _result(code, title, NOT_APPLICABLE, empty_note)
    anchor_key, anchor_rec = anchor
    compared, bad, evidence, used, notes = [], [], [], [], []
    gaps = []
    leads = []
    components = _breakdown_components([anchor_key] + [k for k, _r in others]) - {anchor_key}
    # Строки, из которых формула опоры собирает итог: компания «CAPEX =
    # IaaS CAPEX + DC CAPEX» сверялся с каждым слагаемым и получал НАРУШЕНО
    # (LLM сама пересчитала сумму и написала, что ошибка - в контроле).
    parts = _precedent_rows(model, anchor_rec)
    for key, rec in others:
        if key in components:
            notes.append(f"«{key}» - составляющая разбивки, а не итог - не сверялась")
            continue
        # Листы одного шаблона - разные компании группы (или компания и её свод)
        # либо разные сценарии: одноимённые строки там - разные величины.
        # компания: «Амортизация» Компания В против «Итоги»/компания и CAPEX
        # Компания В против CAPEX компания давали НАРУШЕНО.
        if groups and groups.same_template(anchor_rec.get("sheet"), rec.get("sheet")):
            notes.append(f"«{key}» - лист другой компании или сценария того же шаблона "
                         f"(«{rec.get('sheet')}»), а не та же величина - не сверялась")
            continue
        variants, copies = repeated
        spot, here = ((r.get("sheet"), r.get("row")) for r in (rec, anchor_rec))
        if spot != here and (spot in copies or frozenset((spot, here)) in variants):
            log.info("finance check=%s step=rows outcome=skipped reason=typed_variant", code)
            (first, second), periods, _fold = _align(anchor_rec, rec)
            differ = sum(not _values_match(first, second, p) for p in periods)
            variant = f"«{key}» - вписанный вариант того же блока строк"
            if differ:
                # Расхождение - не «сошлось»: пропуск опускает статус до частичного.
                gaps.append(f"{variant}, расходится в {differ} из {len(periods)} периодов, "
                            f"не сверялся")
            else:
                said = "совпадает" if periods else "общих периодов нет"
                notes.append(f"{variant}, а не та же величина - не сверялась ({said})")
            continue
        if (rec.get("sheet"), rec.get("row")) in parts and not _same_values(anchor_rec, rec):
            notes.append(f"«{key}» входит в формулу «{anchor_key}» (слагаемое или исходные данные "
                         f"расчёта), а не та же величина - не сверялась")
            continue
        # "CAPEX + 10%", "Выручка -5%" - строка анализа чувствительности: та же
        # статья в стресс-сценарии, расхождение с базой заложено по построению.
        if _SHIFT_RE.search(_label_of(key)):
            notes.append(f"«{key}» - сценарий чувствительности, а не та же величина - не сверялась")
            continue
        # Ставка/доля против денежного потока - не расхождение модели, а неверно
        # составленная пара ("Амортизация" 3.5 млн против "Ставка амортизации" 0.09).
        # Единицы тут не спасают: у обеих строк подпись без единиц измерения,
        # а вот временная семантика посчитана и различается.
        if _semantics_conflict(anchor_rec, rec):
            notes.append(
                f"«{key}» - {SEMANTICS_RU.get(rec.get('time_semantics'), 'другой тип строки')}"
                f", а не та же величина - не сверялась"
            )
            continue
        # Слагаемые одной разбивки обязаны различаться: "CAPEX, фин. кредитом компании"
        # против "CAPEX, фин. прочими кредиторами" - это части одного итога,
        # а не одна величина в двух отчётах.
        if _breakdown_siblings(anchor_key, key):
            notes.append(
                f"«{key}» - составляющая той же разбивки, а не та же величина - не сверялась"
            )
            continue
        if _scale_conflict(anchor_rec, rec):
            notes.append(f"«{key}» отличается по масштабу на порядки (коэффициент, а не та же "
                         f"величина) - не сверялась")
            continue
        # Опора НЕ перезаписывается: свёртка к годам нужна только для текущей
        # пары. Раньше anchor_rec оставался свёрнутым навсегда, и после первой
        # годовой строки поквартальное расхождение (40/0/0/0 против
        # 10/10/10/10 при равной сумме года) переставало находиться - статус
        # зависел от порядка строк в индексе.
        (anchor_cmp, rec_cmp), periods, fold = _align(anchor_rec, rec)
        if not periods:
            continue
        if fold:
            notes.append(f"«{key}»: {fold}")
        if _unit_conflict(anchor_cmp, rec_cmp):
            notes.append(f"«{key}» в других единицах ({rec.get('units')}) - не сверялась")
            continue
        # Та же величина в другом отчёте не бывает в 5 раз больше или меньше:
        # это составляющая итога или другая статья (компания: CAPEX -809 против
        # «Maintenance DC CAPEX» 45.2 - НАРУШЕНО). Настоящее расхождение отчётов
        # - это пропущенная статья или ошибка, и величины остаются сопоставимы.
        ratio = _typical_ratio(anchor_cmp, rec_cmp)
        if ratio and (ratio >= COMPONENT_RATIO or ratio <= 1 / COMPONENT_RATIO):
            k = _unlabeled_scale(anchor_cmp, rec_cmp, periods, ratio)
            if not k:
                notes.append(f"«{key}» по величине отличается в {max(ratio, 1 / ratio):.0f} раз - "
                             f"составляющая или другая статья, а не та же величина - не сверялась")
                continue
            # Ровно в 1000 раз и совпадает по каждому периоду - та же величина
            # в неподписанных единицах (тыс. против руб.), а не «другая статья».
            times = max(k, 1 / k)
            notes.append(f"«{key}» совпадает с опорой по всем периодам "
                         f"при пересчёте в {times:g} раз - "
                         f"вероятно, другие единицы, в модели не подписанные")
            first, second = _vals(anchor_cmp), _vals(rec_cmp)
            for p in periods:
                if p in first and p in second:
                    one, two = abs(first[p]), abs(second[p] * k)
                    # Числа пересчитаны в шкалу опоры: единицу называют только её ячейки.
                    match(p, one, two, tolerance(one, two), cells_of(anchor_cmp, p),
                          _scale_of(anchor_cmp))
            used = used or periods
            compared.append(key)
            evidence.append(f"{key}: {_addr(rec, periods[0])}")
            continue
        used = used or periods
        compared.append(key)
        if (trace := calculation.get()) is not None:
            for p in periods:
                value, other = _vals(anchor_cmp)[p], _rescale(anchor_cmp, rec_cmp,
                                                              _vals(rec_cmp)[p])[0]
                # Расход с минусом - та же величина; сами числа сторон остаются как в ячейках.
                trace[f"{key} / {p}"] = (
                    value, other, [anchor_cmp], [rec_cmp], _scale_of(anchor_cmp), None, p,
                    value + other if value * other < 0 else value - other,
                )
        _v, scale_note = _rescale(anchor_cmp, rec_cmp, _vals(rec_cmp)[periods[0]])
        if scale_note:
            notes.append(f"«{key}»: единицы приведены {scale_note}")
        diff = [p for p in periods if not _values_match(anchor_cmp, rec_cmp, p)]
        evidence.append(f"{key}: {_addr(rec, periods[0])}")
        if diff:
            leads.append(_cross_lead(anchor_key, key, anchor_cmp, rec_cmp, diff, len(periods)))
            bad.append(f"«{anchor_key}» против «{key}» - "
                       + "; ".join(f"{p}: {_fmt(_vals(anchor_cmp)[p])} против "
                                   f"{_fmt(_rescale(anchor_cmp, rec_cmp, _vals(rec_cmp)[p])[0])}"
                                   for p in diff[:3]))
    if not compared:
        head = (single_note.format(key=anchor_key) if not notes and not gaps else
                f"одноимённые с «{anchor_key}» строки есть, но ни одна не является той же "
                f"величиной - сверять не с чем")
        res = _result(code, title, PARTIAL, " || ".join([head] + notes), [f"{anchor_key}"])
        res.gaps = gaps
        return res
    # used[] может содержать метку свёрнутого года, которой в исходном
    # (несвёрнутом) ряду опоры нет - тогда берём первый её собственный период.
    anchor_period = (
        used[0] if used[0] in anchor_rec["vals"] else next(iter(_vals(anchor_rec)), None)
    )
    evidence.insert(0, f"{anchor_key}: {_addr(anchor_rec, anchor_period)}")
    detail = ("; ".join(bad[:3]) if bad else
              f"«{anchor_key}» совпадает с: {', '.join(compared)}")

    res = _result(code, title, BROKEN if bad else OK,
                  " || ".join([detail] + notes), evidence, used)
    if leads:
        # Фразу строит сама сверка: только она знает знаковую конвенцию отчётов.
        res.lead = leads[0]
        if len(leads) > 1:
            res.lead += f" Расхождения есть и с другими строками: {len(leads) - 1}."
    # Сверяемые строки найдены по подписи, а не через роль: без явного списка
    # профиль о них не узнает, и LLM получит "НАРУШЕНО" без обеих сторон.
    res.rows = [anchor_key] + compared
    res.gaps = gaps

    return res

def _label_rows(idx, words, exclude=()):
    """Строки, чья подпись содержит одно из слов."""
    out = []
    for key, rec in idx.items():
        low = key.split("!", 1)[-1].lower().replace("ё", "е")
        if any(w in low for w in words) and not any(x in low for x in exclude):
            out.append((key, rec))

    return out

def _anchor_and_others(idx, roles, role_code, words, exclude=()):
    """Опора - строка роли; остальные - одноимённые строки на других листах."""
    rows = _label_rows(idx, words, exclude)
    role_rec = roles[role_code].rec if role_code in roles else None
    anchor = next(((k, r) for k, r in rows if r is role_rec), None)
    if anchor is None and role_rec is not None:
        anchor = (roles[role_code].key, role_rec)
    if anchor is None:
        anchor = rows[0] if rows else None
    others = [(k, r) for k, r in rows if anchor and r is not anchor[1]]

    return anchor, others

def _groups(model, idx):
    return (
        detect_groups(model, idx) if model is not None and getattr(model, "sheets", None) else None
    )


def _da_control(code, title, idx, roles, model=None):
    anchor, others = _anchor_and_others(idx, roles, "DA", ("амортизац", "depreciation"),
                                        exclude=("долг", "кредит"))

    return _cross_report_control(code, title, anchor, others,
                                 "строки амортизации не найдены",
                                 "амортизация найдена только в «{key}» - сверять не с чем", model,
                                 _groups(model, idx), repeats(model, idx))


def _nwc_control(code, title, idx, roles):
    parts = [
        (c, roles[c].rec) for c in ("AR", "AP", "INVENTORY", "NWC", "NWC_CHANGE") if c in roles
    ]
    if not parts:
        return _result(code, title, NOT_APPLICABLE, "строки оборотного капитала не найдены")
    names = ", ".join(ROLE_BY_CODE[c].title for c, _r in parts)
    nwc = roles["NWC"].rec if "NWC" in roles else None
    change = roles["NWC_CHANGE"].rec if "NWC_CHANGE" in roles else None
    if nwc is None or change is None:
        return _result(code, title, PARTIAL,
                       f"найдены только: {names}; для сверки нужны и остаток оборотного капитала, "
                       f"и его изменение в денежном потоке")
    cur = _currency_conflict(nwc, change)
    if cur:
        return _result(code, title, PARTIAL, f"{cur} - изменение оборотного капитала не сверялось")
    full = nwc
    (nwc, change), periods, fold = _align(nwc, change)
    pairs = _pairs(periods, full)
    if not pairs:
        return _result(code, title, NO_DATA, "недостаточно общих периодов")
    bad = []
    nwc_v, change_v = _scaled_vals(nwc, change)
    # Знак: в потоке рост оборотного капитала - это отток (поток = -изменение),
    # но строка «Изменение ОК» бывает и в знаке самого остатка. Допустима любая
    # из двух конвенций - но одна на все периоды. Раньше сравнивались модули, и
    # перевёрнутый или скачущий между периодами знак давал ПРОВЕРЕНО.
    same, opposite = [], []
    for prev, cur in pairs:
        delta = nwc_v[cur] - nwc_v[prev]
        reported = change_v[cur]
        line = f"{cur}: изменение остатка {_fmt(delta)}, в потоке {_fmt(reported)}"
        if abs(abs(delta) - abs(reported)) > tolerance(delta, reported):
            bad.append(line)
        elif abs(delta) > NOISE and abs(reported) > NOISE:
            (same if (delta > 0) == (reported > 0) else opposite).append(line)
    if (trace:=calculation.get()) is not None:
        for prev,cur in pairs:
            rhs=dict(nwc,origins={cur:[_addr(nwc,prev),_addr(nwc,cur)]})
            value=(nwc_v[cur]-nwc_v[prev])*(-1 if len(opposite)>len(same) else 1)
            trace[cur]=change_v[cur],value,[change],[rhs],_common_scale(change,nwc)
    convention = ""
    if same and opposite:
        minority = same if len(same) < len(opposite) else opposite
        bad += [ln + " - знак не тот, что в остальных периодах" for ln in minority]
    elif opposite:
        convention = "знак потока обратный изменению остатка (рост оборотного капитала - отток)"
    elif same:
        convention = "знак потока совпадает со знаком изменения остатка"

    return _result(
        code,
        title,
        BROKEN if bad else OK,
        ("; ".join(bad[:4]) if bad else "изменение остатка совпадает с потоком")
        + (f" || {convention}" if convention else "")
        + (f" || {fold}" if fold else ""),
        [f"остаток: {_addr(nwc, periods[0])}", f"поток: {_addr(change, periods[0])}"],
        periods,
    )


def _source_sheets(model, rec):
    """Листы, на которые ссылается строка: модель сама указывает, к какому блоку
    относится показатель."""
    if not rec:
        return set()
    # Собственный лист строки входит всегда: иначе показатель и его база на
    # одном листе выглядели бы как разные блоки модели.
    out = {rec["sheet"]}
    sh = model.by_name.get(rec["sheet"]) if model is not None else None
    if sh is None:
        return out
    for _p, (r, c) in list((rec.get("cells") or {}).items())[:3]:
        f = sh.formula(r, c)
        if not f:
            continue
        for s, *_rest in parse_ranges(f, rec["sheet"], None, model.sheetnames,
                                      model.names_for(rec["sheet"])):
            out.add(s)

    return out

def _interest_control(code, title, model, roles):
    interest = roles["INTEREST"].rec if "INTEREST" in roles else None
    rate = roles["INTEREST_RATE"].rec if "INTEREST_RATE" in roles else None
    bop = roles["DEBT_BOP"].rec if "DEBT_BOP" in roles else None
    eop = roles["DEBT_EOP"].rec if "DEBT_EOP" in roles else None
    base = bop or eop
    if interest is None:
        return _result(code, title, NO_DATA, "строка процентных расходов не определена")
    if base is None:
        return _result(
            code, title, PARTIAL, "остаток долга не определён - базу начисления не проверить"
        )
    # Проценты одного кредита и остаток ДРУГОГО - не расхождение модели, а
    # неверно составленная пара: расчётная ставка по ней бессмысленна.
    base_key = "DEBT_BOP" if bop is not None else "DEBT_EOP"
    if base["sheet"] not in _source_sheets(model, interest):
        return _result(
            code,
            title,
            PARTIAL,
            f"проценты ({interest['sheet']}) и остаток долга ({base['sheet']}) относятся "
            f"к разным блокам модели - база начисления не подтверждена формулой, "
            f"расчётная ставка не считалась",
            [f"проценты: {roles['INTEREST'].key}", f"база: {roles[base_key].key}"],
        )
    # Конечный остаток - вторая база, только если он в том же блоке, что и
    # начальный: проценты на средний остаток при выдаче/погашении внутри
    # периода расходились с расчётом от начального остатка на 20%+ - ложное
    # НАРУШЕНО при верной модели.
    if eop is not None and base is not eop and eop["sheet"] != base["sheet"]:
        eop = None
    (interest, bop, eop, rate), periods, fold = _align(interest, bop, eop, rate)
    if not periods:
        return _result(code, title, NO_DATA, "нет общих периодов процентов и долга")
    bases = [
        (name, rec)
        for name, rec in (
            ("остаток на начало", bop),
            ("средний остаток", _average_rec(bop, eop)),
            ("остаток на конец", eop),
            (PREV_BASE, _previous_period(eop) if bop is None else None),
        )
        if rec is not None
    ]
    # Ставка в модели - годовая, а проценты - за период: на помесячной модели
    # отношение «проценты за месяц / долг» в 12 раз меньше ставки, и сверка с
    # заявленной ставкой давала ложное нарушение.
    k = _per_year(periods, fold)
    # Периоды без процентов при ненулевом долге (до выдачи кредита, льготный
    # период, капитализация) - не «расчётная ставка 0%»: компания 2024 давал
    # I10 НАРУШЕНО «0.0% против заявленных 4-7.5%».
    iv = _vals(interest)
    no_interest = [p for p in periods if iv.get(p) is not None and abs(iv[p]) < EPS]
    periods = [p for p in periods if p not in no_interest]
    # Ноль, который книга объясняет сама (нулевая ставка или база), не пропуск.
    unexplained = [
        p
        for p in no_interest
        if p not in interest["cells"]
        or not zero_input(model, interest["sheet"], interest["cells"][p])
    ]
    if not periods:
        return _result(code, title, PARTIAL, "проценты нулевые во всех периодах с долгом - "
                       "ставку не с чем сверить (кредит не выдан или проценты капитализируются)")
    skipped = (f" || в {len(no_interest)} периодах проценты нулевые ({no_interest[0]}"
               + (f" - {no_interest[-1]}" if len(no_interest) > 1 else "")
               + ") - не сверялись: кредит не выдан, льготный период или капитализация"
               if no_interest else "")
    cands, currency = [], ""
    for name, rec in bases:
        cur = _currency_conflict(interest, rec)
        if cur:
            currency = currency or cur
            continue
        implied = _ratio_series(interest, rec, periods)
        if implied:
            cands.append((name, rec, OrderedDict((p, v * k) for p, v in implied.items())))
    if not cands and currency:
        return _result(
            code, title, PARTIAL, f"{currency} у процентов и базы начисления - ставка не считалась"
        )
    if not cands:
        return _result(code, title, NO_DATA, "база начисления нулевая во всех периодах")
    # Проценты за год больше самого долга - это не «завышенная ставка», а неверно
    # выбранная база: одна малая строка долга против процентов по всему портфелю
    # (компания: «141-449%», резюме вердикта начиналось с «ставка завышена в
    # 6-20 раз», хотя долг Bank #1 был нулевым, а общий - в другой строке).
    sane = [
        c
        for c in cands
        if len([v for v in c[2].values() if abs(v) > MAX_PLAUSIBLE_RATE]) * 2 <= len(c[2])
    ]
    if not sane:
        _n, base, implied = cands[0]
        absurd = [p for p, v in implied.items() if abs(v) > MAX_PLAUSIBLE_RATE]
        # Сами «ставки» не печатаются: LLM выносила «1692-5396%» в резюме как
        # факт о модели, хотя это частное двух несопоставимых строк.
        return _result(
            code,
            title,
            PARTIAL,
            f"база начисления не подтверждена: в {len(absurd)} из {len(implied)} периодов "
            f"проценты за год больше выбранного остатка долга - строка долга, вероятно, "
            f"не та, от которой начисляются проценты (часть портфеля или другой "
            f"инструмент); расчётная ставка не считалась и НЕ является фактом о модели"
            + (f" || {fold}" if fold else ""),
            [f"проценты: {_addr(interest, periods[0])}", f"база: {_addr(base, periods[0])}"],
            periods,
        )
    gaps_of = {c[0]: _rate_gaps(c[2], rate) for c in sane} if rate is not None else {}
    # Из нескольких баз - та, с которой заявленная ставка сходится лучше всего,
    # а без заявленной - та, при которой ставка постоянна.
    # Сначала база, покрывающая больше периодов с процентами.
    name, base, implied = min(
        sane,
        key=lambda c: (-len(c[2]), len(gaps_of.get(c[0], ())), -steady_value(c[2].values())[1]),
    )
    lone = [p for p in periods if p not in implied]
    level, repeats = steady_value(implied.values())
    steady = (
        f"; ставка постоянна: {level * 100:.2f}% на {name}"
        if repeats == len(implied) > 1
        else ""
    )
    if rate is not None:
        _rate_gaps(implied, rate, report=interest)
    shown = "; ".join(f"{p}: {abs(v) * 100:.1f}%" for p, v in list(implied.items())[:6])
    base_name = name if len(cands) > 1 or name == PREV_BASE else "остаток долга"
    detail = (f"расчётная годовая ставка (проценты / {base_name}"
              + (f", проценты за период x{k}" if k > 1 else "") + f"): {shown}"
              + steady + (f" || {fold}" if fold else "") + skipped)
    evidence = [
        f"проценты: {_addr(interest, periods[0])}",
        f"база: {_addr(bop or eop, periods[0])}",
    ]
    if rate is not None:
        gaps = gaps_of[name]
        # компания: проценты и база совпали в одном квартале (разовая выплата
        # накопленных процентов при погашении) - ставка по такой точке ничего
        # не говорит, и НАРУШЕНО по ней было бы выводом из шума.
        if gaps and len(implied) < MIN_RATE_PERIODS:
            return _result(code, title, PARTIAL,
                           detail + f" || проценты и база совпадают только в {len(implied)} "
                           f"пер. - вероятно, проценты капитализируются и платятся разово; "
                           f"по такому числу периодов вывод о ставке не делается",
                           evidence, periods)
        if gaps:
            if len(sane) > 1:
                detail += (
                    f" || ни с одной базой ({', '.join(c[0] for c in sane)}) ставка не сходится"
                )
            return _result(code, title, BROKEN, detail + " || " + "; ".join(gaps[:4]),
                           [f"проценты: {_addr(interest, periods[0])}",
                            f"ставка: {_addr(rate, periods[0])}"], periods)
        detail += "; совпадает с заявленной ставкой"

    result = _result(code, title, OK if rate is not None else PARTIAL, detail, evidence, periods)
    if unexplained:
        result.gaps.append(
            f"проценты нулевые при долге в {len(unexplained)} периодах: "
            + ", ".join(f"{p} ({_addr(interest, p)})" for p in unexplained[:3])
        )
    if lone:
        result.gaps.append(
            f"проценты без долга (база нулевая) в {len(lone)} периодах: "
            + ", ".join(f"{p} ({_addr(interest, p)})" for p in lone[:3])
        )
    return result


def steady_value(values):
    """Ставка, повторяющаяся чаще всего (с точностью 0,1%), и число повторов."""
    positive = [abs(v) for v in values if 0 < abs(v) <= MAX_PLAUSIBLE_RATE]
    if not positive:
        return 0.0, 0
    best = max(positive, key=lambda v: sum(abs(x - v) <= 1e-3 * v for x in positive))
    return best, sum(abs(x - best) <= 1e-3 * best for x in positive)


def _rate_gaps(implied, rate, report=None):
    """Периоды, где расчётная ставка отличается от заявленной больше чем на 20%."""
    stated = _vals(rate)
    gaps = []
    for p, v in implied.items():
        s = stated.get(p)
        if s is None:
            continue
        # Процентный формат ячейки надёжнее эвристики "меньше 1 - это доля".
        s = s * 100 if rate.get("percent") or abs(s) <= 1 else s
        allowed = max(0.5, 0.2 * abs(s))
        if report is not None:
            match(p, abs(v) * 100, s, allowed, cells_of(report, p) + cells_of(rate, p),
                  words="0,5 п.п. или 20% ставки")
        if abs(abs(v) * 100 - s) > allowed:
            gaps.append(f"{p}: расчётная {abs(v) * 100:.1f}% против заявленной {s:.1f}%")

    return gaps


PREV_BASE = "остаток на конец прошлого периода"
# Меньше периодов сверки - НАРУШЕНО по ставке не ставится (I10).
MIN_RATE_PERIODS = 2

def _previous_period(eop):
    """Остаток на конец прошлого периода - база начисления, когда строки «на
    начало» в модели нет. компания: проценты платятся только в 2029 Q3, в момент
    полного погашения; остаток на конец этого квартала 0, и без сдвига у I10 не
    оставалось ни одного периода с базой («недостаточно данных»)."""
    if eop is None:
        return None
    order = list(eop["vals"])
    vals = {cur: eop["vals"][prev] for prev, cur in zip(order, order[1:], strict=False)}
    return {**eop, "vals": vals} if vals else None


LINKED_SHARE = 0.5

def _carried_over(bop, eop):
    """Начальный и конечный остаток - один и тот же долг: конец периода N равен
    началу N+1 хотя бы в половине пар периодов."""
    if _currency_conflict(bop, eop):
        return False
    eop_v, bop_v = _scaled_vals(eop, bop)
    order = [p for p in eop_v if p in bop_v]
    pairs = _pairs(order, eop)
    hits = sum(
        1
        for prev, cur in pairs
        if abs(eop_v[prev] - bop_v[cur]) <= tolerance(eop_v[prev], bop_v[cur])
    )

    return bool(pairs) and hits >= LINKED_SHARE * len(pairs)

def _average_rec(bop, eop):
    """Средний остаток (начало + конец) / 2 в единицах начального остатка.

    Только для остатков одного и того же долга: компания - начальный остаток
    кредита Bank #1 и конечный остаток всего портфеля на одном листе, их
    «среднее» - не база начисления ни для чего (регресс dc38033)."""
    if bop is None or eop is None or not _carried_over(bop, eop):
        return None
    # Среднее - в единицах начального остатка; при неизвестных единицах как есть.
    base = _common_scale(bop, eop)
    bv, ev = _vals_scaled(bop, base), _vals_scaled(eop, base)
    back = (base / _scale_of(bop)) if base else 1.0
    vals = {p: ((v + ev[p]) / 2 * back, None, None) for p, v in bv.items() if p in ev}
    if not vals:
        return None

    return {**bop, "vals": vals}


# Годовая ставка выше этой - не ставка, а несопоставимые строки процентов и долга.
MAX_PLAUSIBLE_RATE = 1.0

def _tax_control(code, title, roles):
    tax = roles["TAX"].rec if "TAX" in roles else None
    ni = roles["NET_INCOME"].rec if "NET_INCOME" in roles else None
    if tax is None:
        return _result(code, title, NOT_APPLICABLE, "строка налога на прибыль не найдена")
    if ni is None:
        return _result(
            code, title, PARTIAL, "чистая прибыль не определена - эффективную ставку не посчитать"
        )
    cur = _currency_conflict(tax, ni)
    if cur:
        return _result(code, title, PARTIAL, f"{cur} - эффективная ставка не считалась")
    (tax, ni), periods, fold = _align(tax, ni)
    if not periods:
        return _result(code, title, NO_DATA, "нет общих периодов налога и прибыли")
    # Налог и прибыль часто лежат в разных отчётах и разных единицах: без
    # приведения эффективная ставка получалась 99.6% вместо 20%.
    base = _common_scale(tax, ni)
    tax_vals, ni_vals = _vals_scaled(tax, base), _vals_scaled(ni, base)
    bad, shown, rates, loss = [], [], [], []
    # Прибыль есть, налога нет: может быть перенос убытка, поэтому не «нарушено»,
    # но и подтверждённым период не считается.
    untaxed = [p for p in periods if ni_vals[p] > EPS and abs(tax_vals[p]) <= NOISE]
    for p in periods:
        t, n = abs(tax_vals[p]), ni_vals[p]
        ebt = n + t
        # Убыточный период: эффективная ставка экономически не определена.
        # Формула ebt = прибыль + |налог| при убытке даёт малый знаменатель и
        # ставку в сотни процентов (реальный случай: убыток -1.017 и возврат
        # налога 1.577 -> "281.6%"), то есть сервис уверенно сообщал число,
        # которого не существует. Такие периоды показываем отдельно фактом.
        if n < 0 or ebt < 0:
            loss.append(f"{p}: убыток {_fmt(n)}, налог {_fmt(tax_vals[p])}")
            continue
        if abs(ebt) < EPS:
            continue
        rate = t / ebt
        rates.append((p, rate))
        if (trace := calculation.get()) is not None:
            trace[p] = (tax_vals[p], ebt, [tax], [tax, ni], base)
        if (data := ratios.get()) is not None:
            data[p] = rate,[(tax,p),(ni,p)]
        shown.append(f"{p}: {rate * 100:.1f}%")
        if rate < 0 or rate > 1:
            bad.append(f"{p}: эффективная ставка {rate * 100:.1f}% вне диапазона 0-100%")
    # Список обрезался молча: компания - показаны 4 убыточных периода из 7, и
    # агент считал их полным списком; разброс считался по всем периодам, а
    # проверялся по 6 показанным.
    detail = ("эффективная ставка: " + "; ".join(shown[:6])
              + (f" (показаны 6 из {len(shown)})" if len(shown) > 6 else "")
              + (f" || {fold}" if fold else ""))
    if loss:
        detail += (
            " || в убыточных периодах ставка не определена: "
            + "; ".join(loss[:4])
            + (f" (показаны 4 из {len(loss)})" if len(loss) > 4 else "")
        )
    if bad:
        outside = [p for p, v in rates if v < 0 or v > 1]
        return _result(code, title, BROKEN, "; ".join(bad[:4]) + " || " + detail,
                       [f"налог: {_addr(tax, periods[0])}"], periods,
                       lead=f"Налог не укладывается в 0–100% прибыли до налога в {len(outside)} "
                            f"периодах ({_span_text(outside)}), первая ставка "
                            f"{dict(rates)[outside[0]] * 100:.1f}% ({_addr(tax, outside[0])}).")
    if not shown:
        if loss:
            return _result(code, title, PARTIAL,
                           "во всех сопоставимых периодах убыток - эффективная ставка "
                           "не определена: " + "; ".join(loss[:4]),
                           [f"налог: {_addr(tax, periods[0])}"], periods)
        return _result(code, title, NO_DATA, "прибыль до налога нулевая во всех периодах")
    # Разброс ставки - факт, а не норматив: постоянная ставка по периодам
    # ожидаема, сильный разброс означает, что налог считается не от прибыли.
    lo_r, hi_r = min(rates, key=lambda x: x[1]), max(rates, key=lambda x: x[1])
    spread = (hi_r[1] - lo_r[1]) * 100
    if spread > 20:
        return _result(code, title, PARTIAL,
                       f"{detail} || разброс ставки {spread:.0f} п.п. по {len(rates)} периодам "
                       f"(минимум {lo_r[1] * 100:.1f}% в {lo_r[0]}, максимум {hi_r[1] * 100:.1f}% "
                       f"в {hi_r[0]}) - "
                       f"налог считается не только от прибыли до налога, состав требует проверки",
                       [f"налог: {_addr(tax, periods[0])}", f"прибыль: {_addr(ni, periods[0])}"],
                       periods)

    res = _result(
        code,
        title,
        OK,
        detail,
        [f"налог: {_addr(tax, periods[0])}", f"прибыль: {_addr(ni, periods[0])}"],
        periods,
    )
    if untaxed:
        res.gaps.append("налог нулевой при прибыли: " + ", ".join(untaxed[:4])
                        + (f" (всего {len(untaxed)})" if len(untaxed) > 4 else ""))
    return res


_SCENARIO_LABEL_RE = re.compile(r"сценар|scenario|базов|base case|стресс|пессимист|оптимист", re.I)
_SWITCH_FUNC_RE = re.compile(r"\b(CHOOSE|ВЫБОР|INDEX|ИНДЕКС|SWITCH|ПЕРЕКЛЮЧ)\s*\(", re.I)

def _scenario_control(code, title, model, idx):
    labels = [k for k in idx if _SCENARIO_LABEL_RE.search(k)]
    switches = []
    for sh in model.sheets:
        for r, c, f, _v in sh.cells:
            if f and _SWITCH_FUNC_RE.search(f) and _SCENARIO_LABEL_RE.search(f):
                switches.append(f"{sh.name}!R{r}C{c}")
    if not labels and not switches:
        return _result(code, title, NOT_APPLICABLE, "сценарный блок в модели не обнаружен")
    detail = []
    if labels:
        detail.append("строки сценариев: " + ", ".join(labels[:4]))
    if switches:
        detail.append("переключатели сценария: " + ", ".join(switches[:4]))

    return _result(code, title, PARTIAL,
                   "; ".join(detail) + " || согласованность сценариев требует проверки аналитиком",
                   labels[:3])


def _capex_control(code, title, idx, roles, model=None):
    anchor, others = _anchor_and_others(
        idx, roles, "CAPEX", ("капвлож", "капитальные затрат", "capex", "инвестиционные затрат"))

    return _cross_report_control(code, title, anchor, others,
                                 "строки капитальных затрат не найдены",
                                 "капитальные затраты найдены только в «{key}» - "
                                 "сверить с графиком инвестиций нечем", model,
                                 _groups(model, idx), repeats(model, idx))


# ---------------------------------------------------------------------------
# Финансовые сигналы F01-F14
#
# Нормативные оценки запрещены: выводятся числа и динамика, а также факт
# нарушения порога, если порог задан снаружи (параметры запроса/политика банка).
# ---------------------------------------------------------------------------

CALC = "РАССЧИТАНО"
SIGNAL = "ЕСТЬ СИГНАЛ"

_MONTH_LABEL_RE = re.compile(r"^\d{4}-\d{2}$")

def _threshold_note(thresholds, key):
    value = (thresholds or {}).get(key)

    return f"порог {key} = {value}" if value is not None else "порог не задан"

def _points(rec, periods=None):
    vals = _vals(rec)

    return [(p, vals[p]) for p in (periods or list(vals)) if p in vals]

def _shown(rec):
    """Точки коэффициента, которые F07 покажет: нули на горизонте не считаются."""
    return [(p, v) for p, v in _points(rec, _horizon(rec)) if abs(v) > EPS]

def _profile(rec, label):
    """Ключевые точки ряда: последний факт, начало и конец горизонта, минимум и максимум."""
    last_past, horizon = _last_past(rec), _horizon(rec)
    parts = []
    if len(_vals(rec)) == 1:
        (p, v), = _vals(rec).items()
        return (f"{label}: заполнен один период {p} = {_fmt_rec(rec, v)} "
                f"({_addr(rec, p)}), динамики нет")
    if last_past:
        words, p = last_past
        parts.append(
            f"{words.format(p=p)} = {_fmt_rec(rec, _vals(rec)[p])} ({_addr(rec, p)})"
        )
    if horizon:
        # Адрес - у каждой точки: без него LLM досчитывала столбец сама и
        # ошибалась на один (компания: «начало горизонта ... (Cash flow!H102)» при
        # значении из G102, «максимум (901ф!R13)» при значении в S13).
        first, last = horizon[0], horizon[-1]
        parts.append(
            f"начало горизонта {first} = {_fmt_rec(rec, _vals(rec)[first])} ({_addr(rec, first)})"
        )
        parts.append(
            f"конец горизонта {last} = {_fmt_rec(rec, _vals(rec)[last])} ({_addr(rec, last)})"
        )
        pts = _points(rec, horizon)
        lo, hi = min(pts, key=lambda x: x[1]), max(pts, key=lambda x: x[1])
        where = _window_name(rec, horizon)
        parts.append(f"{where}: минимум {_fmt_rec(rec, lo[1])} ({lo[0]}, {_addr(rec, lo[0])}), "
                     f"максимум {_fmt_rec(rec, hi[1])} ({hi[0]}, {_addr(rec, hi[0])})")

    return f"{label}: " + "; ".join(parts) if parts else f"{label}: ряд пуст"

def series_profile(rec, label):
    """Публичный доступ к сжатому описанию ряда (используется шагом 04)."""
    return _profile(rec, label)

def _changes(rec, periods, lag=1):
    """Изменения по периодам (lag - к какому периоду назад: 12 - к тому же месяцу
    прошлого года). Процент не считается при переходе через ноль и от нулевой
    базы: выводится абсолютная дельта.

    Процент - от модуля базы: при двух отрицательных v1/v0 - 1 переворачивал
    знак (убыток -10 -> -30 выходил «+200%», будто рост)."""
    out = []
    pts = _points(rec, periods)
    for (_p0, v0), (p1, v1) in zip(pts, pts[lag:], strict=False):
        if v0 == 0 or (v0 < 0 < v1) or (v1 < 0 < v0):
            out.append((p1, None, v1 - v0))
        else:
            out.append((p1, (v1 - v0) / abs(v0) * 100.0, v1 - v0))

    return out

def _changes_text(changes, limit=6):
    parts = [f"{p}: {pct:+.1f}%" if pct is not None else f"{p}: {_fmt(delta)} (переход через ноль)"
             for p, pct, delta in changes[:limit]]

    return "; ".join(parts)

def _negatives(rec, periods):
    return [(p, v) for p, v in _points(rec, periods) if v < 0]

# Существенность сигналов динамики. Раньше любое снижение давало ЕСТЬ СИГНАЛ:
# сезонная помесячная выручка с ростом +10% год к году и маржа 30.0 -> 29.9%.
F01_DROP_PCT = float(10)
F02_MARGIN_PP = float(2)

def _yearly_view(rec):
    """(ряд для сравнения, lag, пояснение): детальный ряд - свёрнутый к полным
    годам; если свернуть нельзя - сравнение с тем же периодом прошлого года."""
    folded = _fold_rec(rec)
    if folded is not None and len(_vals(folded)) >= 2:
        return folded, 1, "детальный ряд свёрнут к полным годам"
    k = SUBPERIODS_PER_YEAR.get(label_freq(list(_vals(rec))) or "", 1)
    return rec, k, ("сравнение с тем же периодом прошлого года" if k > 1 else "")

def _has_monthly_axis(idx):
    return any(_MONTH_LABEL_RE.match(str(p)) for rec in idx.values() for p in rec["vals"])

F11_MIN_HIST_CHANGES = 2

# Долг / EBITDA больше этого в большинстве периодов при долге и EBITDA с разных
# листов - не нагрузка, а несопоставимые строки (компания: долг «Группа» в тыс.
# за квартал против EBITDA «Итоги» за год - «85.87x», и вердикт делал из этого
# «Критическую ошибку единиц»).
LEVERAGE_ABSURD = 50.0


def _ebitda_on_sheet(model, idx, sheet):
    """(ключ, строка, скользящая) - EBITDA на листе долга или None.

    Скользящая сумма за год (компания: Группа!300 = SUM(H282:K282, H285:K285)) -
    лучший знаменатель долговой нагрузки: это база ковенанта самой модели, она
    уже годовая и в тех же единицах, что и долг. Для роли EBITDA она штрафуется
    (квартал с годом в I06 не сравнить), а для F06 - то, что нужно.

    Кандидат проходит те же отсевы, что и роль EBITDA (стоп-слова, строка-
    отношение, подпись другой роли): «Рентабельность по EBITDA» без единиц иначе
    становилась знаменателем - «долг / EBITDA 4000x»."""
    from . import roles as roles_mod
    spec = ROLE_BY_CODE["EBITDA"]
    ctx = None
    best, best_rank = None, None
    for key, rec in (idx or {}).items():
        if rec.get("sheet") != sheet:
            continue
        lex, _hit = _lexical_score(_label_of(key), spec)
        if lex <= 0:
            continue
        if roles_mod._unit_kind(rec.get("units")) not in (roles_mod.ANY, roles_mod.MONEY):
            continue
        if model is not None and getattr(model, "by_name", None):
            if ctx is None:
                ctx = {
                    "semantics": roles_mod._semantics_by_row(idx),
                    "by_row": roles_mod._index_by_row(idx),
                    "by_row_rec": dict(idx),
                }
            if roles_mod._candidate(model, key, rec, spec, ctx) is None:
                continue
        width = roles_mod._rolling_width(model, rec) if model is not None else 0
        if width and width != _per_year(list(_vals(rec)), ""):
            continue
        if not width and (rec.get("time_semantics") or "UNKNOWN") not in ("FLOW", "UNKNOWN"):
            continue
        rank = (bool(width), not rec.get("alias_of"), lex, -int(rec.get("row") or 0))
        if best_rank is None or rank > best_rank:
            best, best_rank = (key, rec, bool(width)), rank
    return best


def _stock_to_ltm(model, stock, ltm, nonpositive):
    """({период: остаток / годовая EBITDA}, сколько периодов пропущено), когда
    годовая сумма уже посчитана моделью: повторно суммировать её нельзя. Берутся
    только периоды, где окно суммы в ячейке - ровно год: в начале ряда оно
    короче (SUM(E:E), SUM(E:F)...), и нагрузка там завышалась в разы."""
    from . import roles as roles_mod
    if _unit_gap(stock, ltm):
        return {}, 0
    (stock_a, ltm_a), periods, _fold = _align(stock, ltm)
    k = _per_year(list(_vals(ltm)), "")
    widths = roles_mod.rolling_widths(model, ltm) if model is not None else {}
    base = _common_scale(stock_a, ltm_a)
    s, f = _vals_scaled(stock_a, base), _vals_scaled(ltm_a, base)
    out, skipped = OrderedDict(), 0
    for p in periods:
        if s.get(p) is None or f.get(p) is None:
            continue
        if widths and widths.get(p) != k:
            skipped += 1
            continue
        if f[p] > EPS:
            out[p] = s[p] / f[p]
            if (data := ratios.get()) is not None:
                data[p] = (out[p],[(stock_a,p),(ltm_a,p)])
        else:
            nonpositive.append(p)
    return out, skipped


def _absurd(lev):
    return bool(lev) and len([v for v in lev.values() if v > LEVERAGE_ABSURD]) * 2 > len(lev)


def _leverage(model, idx, base, ebitda, roles):
    """(долг / EBITDA по периодам, пояснение, периоды с EBITDA <= 0, строка EBITDA).

    EBITDA ищется сначала на листе долга; если её там нет или она даёт
    абсурдную нагрузку - роль EBITDA, как раньше (долг на «Debt», EBITDA на
    «P&L» - обычное устройство модели). Если строки с разных листов дают
    больше LEVERAGE_ABSURD в большинстве периодов, отношение не публикуется:
    это ограничение сопоставления строк. Валюта сверяется с той строкой EBITDA,
    которая взята, а не с ролью."""
    own = None
    if ebitda is None or ebitda.get("sheet") != base.get("sheet"):
        own = _ebitda_on_sheet(model, idx, base.get("sheet"))
    if own is not None and not _unit_gap(base, own[1]):
        key, rec, rolling = own
        no_ebitda = []
        if rolling:
            lev, skipped = _stock_to_ltm(model, base, rec, no_ebitda)
            note = f"EBITDA за год - скользящая сумма модели «{key}» на листе долга" + (
                f"; в {skipped} периодах сумма модели короче года - они не считались"
                if skipped
                else ""
            )
        else:
            lev, fold = _stock_to_annual_flow(base, rec, no_ebitda)
            note = f"EBITDA взята с листа долга: «{key}»" + (f"; {fold}" if fold else "")
        if (lev or no_ebitda) and not _absurd(lev):
            return lev, note, no_ebitda, key
    if (data := ratios.get()) is not None:
        data.clear()
    if ebitda is None:
        return {}, "", [], ""
    cur = _unit_gap(base, ebitda)
    if cur:
        return {}, f"долг / EBITDA не рассчитан: {cur}", [], ""
    no_ebitda = []
    lev, fold = _stock_to_annual_flow(base, ebitda, no_ebitda)
    if ebitda.get("sheet") != base.get("sheet") and _absurd(lev):
        if (data := ratios.get()) is not None:
            data.clear()
        absurd = [p for p, v in lev.items() if v > LEVERAGE_ABSURD]
        e_key = roles["EBITDA"].key if "EBITDA" in roles else ebitda.get("sheet")
        return (
            {},
            (
                f"долг / EBITDA не рассчитан: в {len(absurd)} из {len(lev)} периодов больше "
                f"{LEVERAGE_ABSURD:g}x, а долг и EBITDA «{e_key}» взяты с разных листов "
                f"(«{base.get('sheet')}» и «{ebitda.get('sheet')}») - строки, вероятно, "
                f"несопоставимы по единицам, периодичности или периметру. Это ограничение "
                f"сопоставления строк сервисом, а не ошибка модели: находкой не является"
            ),
            [],
            "",
        )
    return lev, fold, no_ebitda, ""


def risk_signals(model, idx, roles, thresholds=None, *, only=None):
    """F01-F14: числа, динамика и сигналы. Без нормативных оценок."""
    r = lambda code: roles[code].rec if code in roles else None  # noqa: E731
    out = []
    revenue, ebitda, ni = r("REVENUE"), r("EBITDA"), r("NET_INCOME")
    cfo, fcf, capex = r("CFO"), r("FCF"), r("CAPEX")
    cash, interest, repay, div = r("CASH_EOP"), r("INTEREST"), r("DEBT_REPAY"), r("DIVIDENDS")
    base = r("NET_DEBT") or r("DEBT_EOP")
    base_key = next((roles[c].key for c in ("NET_DEBT", "DEBT_EOP") if r(c) is not None), "")
    # Долг - один из нескольких равных кредитов (roles._mark_tranches): нагрузка
    # по нему занижена в разы (книга: 0.65x против 7.64x в строке модели).
    # Берём строку, которая их складывает, а если её нет - нагрузку не считаем.
    tranche_note = ""
    debt_m = roles.get("DEBT_EOP")
    if r("NET_DEBT") is None and debt_m is not None and getattr(debt_m, "tranches", 0):
        if getattr(debt_m, "total_rec", None) is not None:
            base, base_key = debt_m.total_rec, debt_m.total_key
            tranche_note = (f"долг взят строкой «{base_key}», которая складывает {debt_m.tranches} "
                            f"кредитов, а не одним кредитом")
        else:
            base = None
            tranche_note = (
                f"строка долга «{debt_m.key}» - один из {debt_m.tranches} равных кредитов, "
                f"итоговой строки долга в модели не найдено - долговая нагрузка не считается"
            )

    if only is None or only == "F01":
        # F01
        if revenue is None:
            out.append(_result("F01", "Динамика выручки", NO_DATA, "строка выручки не определена"))
        else:
            horizon = _horizon(revenue)
            view, lag, how = _yearly_view(revenue)
            changes = _changes(view, _horizon(view), lag)
            drops = [
                c
                for c in changes
                if (c[1] is not None and c[1] < -F01_DROP_PCT) or (c[1] is None and c[2] < 0)
            ]
            out.append(
                _result(
                    "F01",
                    "Динамика выручки",
                    SIGNAL if drops else CALC,
                    _profile(revenue, "выручка")
                    + f" || порог сигнала: снижение больше {F01_DROP_PCT:g}%"
                    + " || изменения"
                    + (f" ({how})" if how else "")
                    + ": "
                    + _changes_text(changes)
                    + (
                        f" || снижение больше порога: {', '.join(c[0] for c in drops[:5])}"
                        if drops
                        else ""
                    ),
                    [_addr(revenue, horizon[0])] if horizon else [],
                    horizon,
                    lead=(
                        f"Выручка падает больше чем на {F01_DROP_PCT:g}% в {len(drops)} периодах "
                        f"({_span_text([d[0] for d in drops])}), сильнее всего на "
                        f"{_amount(min(d[2] for d in drops), view)} "
                        f"({_addr(view, min(drops, key=lambda d: d[2])[0])})."
                        if drops
                        else ""
                    ),
                )
            )

    if only is None or only == "F02":
        # F02
        if ebitda is None:
            out.append(
                _result("F02", "EBITDA и маржинальность", NO_DATA, "строка EBITDA не определена")
            )
        else:
            horizon = _horizon(ebitda)
            detail, signal, lead = _profile(ebitda, "EBITDA"), False, ""
            cur = _unit_gap(ebitda, revenue) if revenue is not None else ""
            if cur:
                detail += f" || маржа EBITDA не рассчитана: {cur}"
            if revenue is not None and not cur:
                # Маржа - по годам: помесячная сезонность не сигнал.
                eb_view = _fold_rec(ebitda) or ebitda
                margin, _fold = _aligned_ratio(eb_view, _fold_rec(revenue) or revenue)
                # Сигнал - только по горизонту прогноза, как у F01: падение маржи в
                # прошлых фактических годах давало ЕСТЬ СИГНАЛ на пяти моделях.
                horizon_m = set(_horizon(eb_view))
                # Маржа больше 100% по модулю физически невозможна: это строки разных
                # листов, масштабов или периодичности (компания: выручка «Итоги» в
                # млн за год против EBITDA «Группа» в тыс. за квартал - «97 665%»,
                # вердикт начинался с «метрики недостоверны»). Такое число не
                # публикуется как расчёт. И это ограничение выбора строк сервисом, а не
                # ошибка модели: LLM делала из него [Критический] (компания, выручка -
                # «внутренняя»).
                absurd = [p for p, v in margin.items() if abs(v) > 1.0]
                if margin and len(absurd) * 2 > len(margin):
                    detail += (
                        f" || маржа EBITDA не рассчитана: в {len(absurd)} из {len(margin)} "
                        f"периодов EBITDA больше выручки по модулю - строки выручки "
                        f"«{roles['REVENUE'].key}» и EBITDA «{roles['EBITDA'].key}», вероятно, "
                        f"несопоставимы по единицам, периодичности или периметру. Это ограничение "
                        f"сопоставления строк сервисом, а не ошибка модели: находкой не является"
                    )
                    margin = {}
                    if (data := ratios.get()) is not None:
                        data.clear()
                if margin:
                    shown = list(margin.items())
                    detail += " || маржа EBITDA: " + "; ".join(
                        f"{p}: {v * 100:.1f}%" for p, v in shown[:8]
                    )
                    ahead = set(_ahead(eb_view))
                    for window in (horizon_m, ahead):
                        items = [(p, v) for p, v in shown if p in window] or shown
                        # Снижение между соседними периодами или за всё окно.
                        falls = [
                            (p1, (v1 - v0) * 100)
                            for (_p0, v0), (p1, v1) in zip(items, items[1:], strict=False)
                            if (v1 - v0) * 100 < -F02_MARGIN_PP
                        ]
                        total = (items[-1][1] - items[0][1]) * 100
                        if falls or total < -F02_MARGIN_PP:
                            break
                    if len(items) >= 2 and (falls or total < -F02_MARGIN_PP):
                        signal = True
                        lead = (
                            f"Маржа EBITDA снижается: {items[0][1] * 100:.1f}% в {items[0][0]} и "
                            f"{items[-1][1] * 100:.1f}% в {items[-1][0]} ({total:+.1f} п.п.), "
                            f"периодов снижения больше {F02_MARGIN_PP:g} п.п.: {len(falls)} "
                            f"({_addr(ebitda, horizon[0])})."
                        )
                        detail += (f" || маржа изменилась с {items[0][1] * 100:.1f}% до "
                                   f"{items[-1][1] * 100:.1f}% ({total:+.1f} п.п.)")
                        if falls:
                            detail += (f"; снижение больше {F02_MARGIN_PP:g} п.п.: "
                                       + ", ".join(f"{p} ({d:+.1f} п.п.)" for p, d in falls[:5]))
                    else:
                        detail += f" || снижений маржи больше {F02_MARGIN_PP:g} п.п."
                        detail += f" {_window_name(eb_view, _horizon(eb_view))} нет"
            out.append(_result("F02", "EBITDA и маржинальность", SIGNAL if signal else CALC, detail,
                               [_addr(ebitda, horizon[0])] if horizon else [], horizon,
                               lead=lead))

    if only is None or only == "F03":
        # F03
        parts, signal, used, leads = [], False, [], []
        for label, rec in (("EBITDA", ebitda), ("чистая прибыль", ni)):
            if rec is None:
                parts.append(f"{label}: строка не определена")
                continue
            horizon = _horizon(rec)
            used = used or horizon
            neg = _negatives(rec, horizon)
            signal = signal or bool(neg)
            if neg:
                leads.append(_negative_lead(label[0].upper() + label[1:], rec, neg, horizon))
            text = (f"{label} {_window(rec, horizon)}: отрицательных периодов {len(neg)}"
                    + (f" ({', '.join(p for p, _v in neg[:5])}{' и др.' if len(neg) > 5 else ''})"
                       if neg else ""))
            if _marked(rec, "ACTUAL"):
                past = _negatives(rec, _marked(rec, "ACTUAL"))
                text += f"; в факте: {len(past)}" + (
                    f" ({', '.join(p for p, _v in past[:5])}{' и др.' if len(past) > 5 else ''})"
                    if past
                    else ""
                )
            parts.append(text)
        out.append(_result("F03", "Убытки и отрицательная EBITDA",
                           SIGNAL if signal else (CALC if (ebitda or ni) else NO_DATA),
                           "; ".join(parts), (), used, lead=" ".join(leads)))

    if only is None or only == "F04":
        # F04
        parts, signal, used, leads = [], False, [], []
        for label, rec in (("CFO", cfo), ("FCF", fcf)):
            if rec is None:
                parts.append(f"{label}: строка не определена")
                continue
            horizon = _horizon(rec)
            used = used or horizon
            neg = _negatives(rec, horizon)
            signal = signal or bool(neg)
            if neg:
                name = "Операционный поток" if label == "CFO" else "Свободный поток"
                leads.append(_negative_lead(name, rec, neg, horizon))
            parts.append(_profile(rec, label)
                         + f"; отрицательных периодов {_window(rec, horizon)}: {len(neg)}")
        if ni is not None and cfo is not None and not _unit_gap(ni, cfo):
            (ni_a, cfo_a), periods, fold = _align(ni, cfo)
            ni_v, cfo_v = _scaled_vals(ni_a, cfo_a)
            if periods:
                parts.append("прибыль против потока: " + "; ".join(
                    f"{p}: {_fmt(ni_v[p])} / {_fmt(cfo_v[p])}" for p in periods[:6])
                    + (f" ({fold})" if fold else ""))
        out.append(_result("F04", "Операционный и свободный денежный поток",
                           SIGNAL if signal else (CALC if (cfo or fcf) else NO_DATA),
                           " || ".join(parts), (), used, lead=" ".join(leads)))

    if only is None or only == "F05":
        # F05
        wc = [c for c in ("NWC", "NWC_CHANGE", "AR", "AP", "INVENTORY") if c in roles]
        if not wc:
            out.append(_result("F05", "Оборотный капитал", NOT_APPLICABLE,
                               "строки оборотного капитала в модели не найдены"))
        else:
            main = roles[wc[0]].rec
            horizon = _horizon(main)
            out.append(_result("F05", "Оборотный капитал", CALC,
                               _profile(main, ROLE_BY_CODE[wc[0]].title) + " || найдены: "
                               + ", ".join(ROLE_BY_CODE[c].title for c in wc),
                               [_addr(main, horizon[0])] if horizon else [], horizon))

    if only is None or only == "F06":
        # F06
        if base is None:
            out.append(_result("F06", "Долговая нагрузка", PARTIAL if tranche_note else NO_DATA,
                               tranche_note or "строка долга не определена"))
        else:
            horizon = _horizon(base)
            # Строка долга - по имени: LLM подписывала чистый долг компания как
            # «Bank #1» (кредит, по которому считался I10).
            base_code = "NET_DEBT" if r("NET_DEBT") is not None else "DEBT_EOP"
            used_rows = []
            base_label = ("чистый долг" if base_code == "NET_DEBT" else "долг на конец периода")
            detail, signal = _profile(base, f"{base_label} «{base_key}»"), False
            if tranche_note:
                detail += f" || {tranche_note}"
            # Валюта сверяется в _leverage - с той строкой EBITDA, которая взята.
            lev, lev_fold, no_ebitda, lev_key = _leverage(model, idx, base, ebitda, roles)
            if lev_key and lev_key not in used_rows:
                used_rows.append(lev_key)
            if lev or no_ebitda or lev_fold:
                detail += (f" || {lev_fold}" if lev_fold else "")
            if lev:
                detail += (" || долг / EBITDA: "
                           + "; ".join(f"{p}: {v:.2f}x" for p, v in list(lev.items())[:8])
                           + f" ({_threshold_note(thresholds, 'DEBT_EBITDA')})")
            if no_ebitda:
                detail += (
                    f" || EBITDA <= 0 в {len(no_ebitda)} периодах ({', '.join(no_ebitda[:5])}"
                    + ("..." if len(no_ebitda) > 5 else "")
                    + ") - долг / EBITDA не имеет смысла, "
                    "долг не обслуживается операционным результатом"
                )
            # Порог проверяется всегда, а не только при EBITDA <= 0 (регресс dc38033).
            limit = (thresholds or {}).get("DEBT_EBITDA")
            over = [p for p, v in lev.items() if limit is not None and v > limit]
            if over:
                signal = True
                detail += f" || выше порога: {', '.join(over[:5])}"
            pts = _points(base, horizon)
            if len(pts) >= 2 and pts[-1][1] > pts[0][1]:
                detail += f" || долг растёт: {_fmt(pts[0][1])} -> {_fmt(pts[-1][1])}"
            lead = ""
            if signal:
                marked = over or no_ebitda or list(lev)
                lead = (
                    "Долговая нагрузка требует проверки: "
                    + (f"долг / EBITDA выше порога {limit} " if over else
                       "EBITDA не покрывает долг " if no_ebitda else "признак нагрузки ")
                    + (f"в {len(marked)} периодах ({_span_text(marked)}) " if marked else "")
                    + f"({_addr(base, horizon[0])})."
                )
            out.append(_result("F06", "Долговая нагрузка", SIGNAL if signal else CALC, detail,
                               [_addr(base, horizon[0])] if horizon else [], horizon, lead=lead))
            out[-1].rows += [k for k in used_rows if k not in out[-1].rows]

    if only is None or only == "F07":
        # F07
        detail, found, signal, used, leads = [], [], False, [], []
        for code in ("DSCR", "ICR", "LLCR", "PLCR"):
            rec = r(code)
            if rec is None:
                continue
            horizon = _horizon(rec)
            used = used or horizon
            pts = _shown(rec)
            if not pts:
                detail.append(f"{code}: значения отсутствуют или равны нулю во всех периодах")
                continue
            lo = min(pts, key=lambda x: x[1])
            # компания: одно ненулевое значение называлось «минимумом».
            head = (f"единственное ненулевое значение {lo[1]:.2f} в {lo[0]}" if len(pts) == 1
                    else f"минимум {lo[1]:.2f} в {lo[0]}")
            note = (f"{code} {_window(rec, horizon)} (нули не учитываются): {head} "
                    f"({_addr(rec, lo[0])}); {_threshold_note(thresholds, code)}")
            limit = (thresholds or {}).get(code)
            below = [p for p, v in pts if limit is not None and v < limit]
            short = _shortfall(rec, revenue) if code in ("DSCR", "ICR") else []
            if short:
                signal = True
                leads.append(_shortfall_lead(code, short, lambda p, rec=rec: _addr(rec, p)))
                note += "; меньше 1: " + _span_text([p for p, _v in short])
            if below:
                signal = True
                note += f"; ниже порога: {', '.join(below[:5])}"
                leads.append(
                    f"{code} ниже порога {limit} в {len(below)} периодах "
                    f"({_span_text(below)}), минимум {lo[1]:.2f} в {lo[0]} ({_addr(rec, lo[0])})."
                )
            detail.append(note)
            found.append(code)
        if not found and ebitda is not None and interest is not None:
            # Проценты в моделях хранятся и с минусом, и с плюсом - делим на модуль.
            # Раньше модулем брался сам коэффициент: EBITDA -200 при процентах 100
            # давала «минимум ICR 2.00», как будто покрытие есть.
            interest_abs = {
                **interest,
                "vals": {
                    p: ((abs(v[0]) if v[0] is not None else None),) + tuple(v[1:])
                    for p, v in interest["vals"].items()
                },
            }
            icr, _fold = _aligned_ratio(ebitda, interest_abs)
            cur = _unit_gap(ebitda, interest)
            if cur:
                detail.append(f"ICR не рассчитан: {cur}")
            # Только горизонт, как у остальных показателей F07. компания: строка
            # модели «LTM EBITDA/Interest» не находилась, сервис считал ICR сам по
            # всем месяцам и выдал «минимум 1.19 в 2022-12» - месяц истории с
            # провалом EBITDA, а не LTM-покрытие модели (3.54-7.84).
            horizon = set(_horizon(ebitda))
            within = {p: v for p, v in icr.items() if p in horizon}
            icr_window = _window_name(ebitda, list(within or icr))
            icr = within or icr
            if icr:
                lo = min(icr.items(), key=lambda x: x[1])
                uncovered = [p for p, v in icr.items() if v <= 0]
                started = [p[:4] for p, v in _vals(revenue or {"vals": {}}).items() if v]
                short = [
                    (p, v) for p, v in icr.items()
                    if abs(v) > EPS and v < 1 and p[:4] >= min(started, default="")
                ]
                if short:
                    signal = True
                    leads.append(_shortfall_lead(
                        "ICR", short, lambda p: f"{_addr(ebitda, p)}, {_addr(interest, p)}"
                    ))
                detail.append(
                    f"ICR рассчитан сервисом как EBITDA / проценты за период (не коэффициент "
                    f"модели), {icr_window}: минимум {lo[1]:.2f} в {lo[0]}; "
                    f"{_threshold_note(thresholds, 'ICR')}"
                    + (
                        f"; EBITDA <= 0 - проценты не покрываются: {', '.join(uncovered[:5])}"
                        if uncovered
                        else ""
                    )
                )
                found.append("ICR")
        out.append(_result("F07", "Покрытие процентов и обслуживания долга",
                           SIGNAL if signal else (CALC if found else NO_DATA),
                           " || ".join(detail) if detail else "коэффициенты покрытия не найдены",
                           (), used, lead=" ".join(leads)))

    if only is None or only == "F08":
        # F08
        if cash is None:
            out.append(_result("F08", "Ликвидность и минимальный остаток", NO_DATA,
                               "строка остатка денежных средств не определена"))
        else:
            horizon = _horizon(cash)
            # -9e-08 - шум округления Excel в «нулевом» остатке (компания), а не минус.
            neg = [p for p, v in _points(cash, horizon) if v < -NOISE]
            detail = _profile(cash, "остаток денежных средств")
            status = SIGNAL if neg else CALC
            if neg:
                detail += f" || отрицательный остаток: {', '.join(neg[:5])}"
            if _has_monthly_axis(idx) and not any(
                _MONTH_LABEL_RE.match(str(p)) for p in _vals(cash)
            ):
                detail += (
                    " || ПОЛНОТА: в модели есть помесячные оси, а остаток локализован только на "
                    "более крупной - внутримесячные разрывы не видны"
                )
            lead = (
                _negative_lead("Остаток денежных средств", cash,
                               [x for x in _points(cash, horizon) if x[1] < -NOISE], horizon)
                if neg
                else ""
            )
            out.append(_result("F08", "Ликвидность и минимальный остаток", status, detail,
                               [_addr(cash, horizon[0])] if horizon else [], horizon, lead=lead))

    if only is None or only == "F09":
        # F09
        if repay is None:
            out.append(_result("F09", "Профиль и концентрация погашений", NO_DATA,
                               "строка погашения долга не определена"))
        else:
            horizon = _horizon(repay)
            pts = [(p, abs(v)) for p, v in _points(repay, horizon) if abs(v) > EPS]
            history = False
            # Доля крупнейшего периода в широком окне меньше: сигнал, видный
            # только после сегодняшней даты, оно не отменяет.
            near = _ahead(repay)
            future = [(p, abs(v)) for p, v in _points(repay, near) if abs(v) > EPS]
            if (
                len(near) >= 2
                and future
                and max(v for _p, v in future) * 2 >= sum(v for _p, v in future)
                and (not pts or max(v for _p, v in pts) * 2 < sum(v for _p, v in pts))
            ):
                horizon, pts = near, future
            if not pts and _actual(repay):
                horizon = list(_vals(repay))
                pts = [(p,abs(v)) for p,v in _points(repay,horizon) if abs(v)>EPS]
                history = True
            if not pts:
                out.append(_result("F09", "Профиль и концентрация погашений", NO_DATA,
                                   "ненулевых погашений на горизонте нет", (), horizon))
            else:
                total = sum(v for _p, v in pts)
                top = max(pts, key=lambda x: x[1])
                share = top[1] / total * 100 if total else 0.0
                # компания: «98% суммы» - доля среди погашений прогноза (с 2026-10), а
                # агент считал и фактические 2026-08/09 и получал 95.3%.
                detail = ("профиль: " + "; ".join(f"{p}: {_fmt(v)}" for p, v in pts[:8])
                          + (f" и ещё {len(pts) - 8} пер." if len(pts) > 8 else "")
                          + f" || крупнейший период {top[0]} = {_fmt(top[1])} ({share:.0f}% суммы "
                            f"погашений {_window(repay, horizon)})")
                if history:
                    detail = "Вне помеченного факта выплат нет, взят весь ряд. " + detail
                # Горизонт из одного периода - все погашения в нём по построению:
                # «100% суммы» там не концентрация, а длина горизонта.
                concentrated = share >= 50 and len(horizon) >= 2
                if concentrated:
                    detail += (
                        " || более половины погашений в одном периоде (эвристика, не норматив)"
                    )
                elif len(horizon) < 2:
                    detail += " || в горизонте один период - концентрация погашений не оценивается"
                out.append(_result("F09", "Профиль и концентрация погашений",
                                   SIGNAL if concentrated else CALC, detail,
                                   [_addr(repay, top[0])], horizon,
                                   lead=(
                                       f"Погашения сосредоточены в одном периоде: {top[0]} — "
                                       f"{_amount(top[1], repay)}, это {share:.0f}% всей суммы "
                                       f"({_addr(repay, top[0])})."
                                       if concentrated
                                       else ""
                                   )))

    if only is None or only == "F10":
        # F10
        parts, complete = [], True
        if interest is not None:
            parts.append(_profile(interest, "процентные расходы"))
        else:
            parts.append("процентные расходы не определены")
            complete = False
        rate = r("INTEREST_RATE")
        if rate is not None:
            values = {round(v, 6) for v in _vals(rate).values()}
            parts.append(f"ставка: {'постоянная' if len(values) <= 1 else 'меняется по периодам'}, "
                         f"значения {', '.join(_fmt(v) for v in list(values)[:4])}")
        else:
            parts.append("процентная ставка не локализована")
            complete = False
        fx = [k for k in idx if re.search(r"курс|exchange rate|\bfx\b", k, re.I)]
        if fx:
            parts.append("валютные строки: " + ", ".join(fx[:4]))
        else:
            parts.append(
                "строки валютного курса не найдены - валютная экспозиция по модели не определяется"
            )
            complete = False
        out.append(_result("F10", "Процентный и валютный риск", CALC if complete else PARTIAL,
                           " || ".join(parts)))

    if only is None or only == "F11":
        # F11
        parts, signal, leads = [], False, []
        for label, rec in (("выручка", revenue), ("EBITDA", ebitda)):
            if rec is None:
                continue
            hist = [c[1] for c in _changes(rec, _actual(rec)) if c[1] is not None]
            # Изменения считаются по всему ряду: переход из прошедшего периода в
            # первый следующий иначе выпадает из обоих окон.
            near = set(_ahead(rec))
            coming = [c for c in _changes(rec, list(_vals(rec))) if c[0] in near]
            fut = [c[1] for c in coming if c[1] is not None]
            words = _phase_words(rec)
            if not hist or not fut:
                parts.append(f"{label}: {words['short']}")
                continue
            # Одно историческое изменение - не «собственная история»: его «медиана»
            # и давала сигнал по любой модели с двумя фактическими годами.
            if len(hist) < F11_MIN_HIST_CHANGES:
                few = words["few"].format(
                    n=len(hist), need=F11_MIN_HIST_CHANGES, periods=F11_MIN_HIST_CHANGES + 1
                )
                parts.append(f"{label}: {few}")
                continue
            # Медиана двух ростов - их среднее, а не больший (компания: +22.3% вместо +14.5%).
            med = statistics.median(hist)
            peak = max(fut, key=abs)
            median = words["median"].format(med=med, low=min(fut), high=max(fut))
            parts.append(f"{label}: {median}")
            if abs(peak) > abs(med) * 1.5 + 5:
                signal = True
                parts[-1] += "; " + words["off"].format(peak=peak)
                period = next(c[0] for c in coming if c[1] == peak)
                lead = words["lead"].format(peak=peak, period=period, med=med)
                leads.append(
                    f"{label[0].upper() + label[1:]}: {lead}, расхождение {peak - med:+.1f} п.п. "
                    f"({_addr(rec, period)})."
                )
        out.append(_result("F11", "Предпосылки против собственной истории",
                           SIGNAL if signal else (CALC if parts else NO_DATA),
                           " || ".join(parts) if parts else "нет рядов с историей и прогнозом",
                           lead=" ".join(leads)))

    if only is None or only == "F12":
        # F12
        moves, sheets, units = [], set(), set()
        for label, rec in (("выручка", revenue), ("EBITDA", ebitda), ("CAPEX", capex),
                           ("долг", base), ("CFO", cfo), ("FCF", fcf)):
            if rec is None:
                continue
            window = _horizon(rec)
            if len(window) == 1 and _actual(rec):
                window = [_actual(rec)[-1], *window]
            pts = _points(rec, window)
            if len(pts) >= 2:
                # Без единиц LLM сравнивала «CAPEX 400 000 -> ...» в тыс. с CFO без подписи.
                # Лист - чтобы LLM не делила CAPEX одного листа на выручку другого
                # (компания: выручка «Итоги» 87 842 рядом с CAPEX «Группа» 2 064 028).
                moves.append(f"{label}: {_fmt(pts[0][1])} -> {_fmt(pts[-1][1])} "
                             f"({_units_text(rec)}, лист «{rec.get('sheet')}»)")
                sheets.add(rec.get("sheet"))
                units.add(_units_text(rec))
        # Пометка - только когда масштаб листов действительно под вопросом: разные
        # листы есть почти в каждой модели, и пометка на всех была бы шумом.
        unsure = len(sheets) > 1 and (len(units) > 1 or any("не указаны" in u for u in units))
        out.append(
            _result(
                "F12",
                "Согласованность связанных показателей",
                CALC if moves else NO_DATA,
                (
                    "изменение на горизонте: "
                    + "; ".join(moves)
                    + (
                        " || показатели взяты с разных листов в разных или не указанных единицах: "
                        "их масштабы между собой не сопоставлялись"
                        if unsure
                        else ""
                    )
                )
                if moves
                else "сопоставимых рядов недостаточно",
            )
        )

    if only is None or only == "F13":
        # F13
        parts, signal, complete, lead = [], False, True, ""
        if div is not None:
            parts.append(_profile(div, "дивиденды"))
            why = _incomparable(div, fcf) if fcf is not None else ""
            if why:
                parts.append(f"дивиденды и свободный поток не сопоставлялись: {why}")
            elif fcf is not None:
                (div_a, fcf_a), common, _fold = _align(div, fcf)
                div_v, fcf_v = _scaled_vals(div_a, fcf_a)
                strain = [p for p in common if abs(div_v[p]) > max(fcf_v[p], 0.0)]
                if strain:
                    lead = (
                        f"Дивиденды больше свободного потока в {len(strain)} периодах "
                        f"({_span_text(strain)}), первый раз на "
                        f"{_amount(abs(div_v[strain[0]]) - fcf_v[strain[0]], div_a)} "
                        f"({_addr(div_a, strain[0])})."
                    )
                    signal = True
                    parts.append(f"дивиденды превышают свободный поток: {', '.join(strain[:5])}")
            else:
                complete = False
                parts.append("свободный денежный поток не определён - сопоставить не с чем")
        else:
            complete = False
            parts.append("строки дивидендов не найдены")
        if capex is not None:
            parts.append(_profile(capex, "CAPEX"))
            why = _incomparable(capex, cfo) if cfo is not None else ""
            if why:
                parts.append(f"CAPEX и операционный поток не сопоставлялись: {why}")
            elif cfo is not None:
                (capex_a, cfo_a), common, _fold = _align(capex, cfo)
                capex_v, cfo_v = _scaled_vals(capex_a, cfo_a)
                over = [p for p in common if abs(capex_v[p]) > max(cfo_v[p], 0.0)]
                if over:
                    parts.append(f"CAPEX превышает операционный поток: {', '.join(over[:5])}")
        else:
            complete = False
            parts.append("CAPEX не определён")
        out.append(
            _result(
                "F13",
                "Дивидендная и инвестиционная нагрузка",
                SIGNAL if signal else (CALC if complete else PARTIAL),
                " || ".join(parts),
                lead=lead,
            )
        )

    if only is None or only == "F14":
        # F14
        parts, leads, signal = [], [], False
        for code in ("DSCR", "ICR"):
            rec = r(code)
            short = _shortfall(rec, revenue)
            if short:
                signal = True
                leads.append(_shortfall_lead(code, short, lambda p, rec=rec: _addr(rec, p)))
        if cash is not None:
            pts = _points(cash, _horizon(cash))
            below = [x for x in pts if x[1] < -NOISE]
            if below:
                signal = True
                leads.append(_negative_lead(
                    "Остаток денежных средств", cash, below, _horizon(cash)
                ))
            if pts:
                lo = min(pts, key=lambda x: x[1])
                parts.append(f"минимальный остаток денежных средств {_fmt(lo[1])} в {lo[0]} "
                             f"({_addr(cash, lo[0])})")
        for code in ("DSCR", "ICR"):
            rec = r(code)
            if rec is None:
                continue
            pts = [(p, v) for p, v in _points(rec, _horizon(rec)) if abs(v) > EPS]
            if pts:
                lo = min(pts, key=lambda x: x[1])
                parts.append(
                    f"минимум {code} {lo[1]:.2f} в {lo[0]}; {_threshold_note(thresholds, code)}"
                )
        if base is not None:
            lev, _fold, no_ebitda, lev_key_14 = _leverage(model, idx, base, ebitda, roles)
            if lev:
                hi = max(lev.items(), key=lambda x: x[1])
                parts.append(f"максимум долг / EBITDA {hi[1]:.2f}x в {hi[0]}; "
                             f"{_threshold_note(thresholds, 'DEBT_EBITDA')}")
            if no_ebitda:
                # Худшие периоды по нагрузке - как раз эти; раньше «-20x» был меньше
                # любого положительного и в максимум не попадал.
                parts.append(f"EBITDA <= 0 в {len(no_ebitda)} периодах, начиная с {no_ebitda[0]} - "
                             f"долг / EBITDA там не считается (покрытия нет)")
        out.append(
            _result(
                "F14",
                "Запас устойчивости",
                SIGNAL if signal else (CALC if parts else NO_DATA),
                " || ".join(parts) if parts else "минимумы и максимумы посчитать не из чего",
                lead=" ".join(leads),
            )
        )
        if base is not None and lev_key_14 and lev_key_14 not in out[-1].rows:
            out[-1].rows.append(lev_key_14)
    # Долг взят итоговой строкой, а не ролью: её ряд обязан попасть в профиль
    # промпта, иначе LLM видит в F06 строку, чисел которой у неё нет.
    if tranche_note and base is not None:
        for res in out:
            if res.code in ("F06", "F12", "F14") and base_key not in res.rows:
                res.rows.append(base_key)

    return annotate_sources(out, roles, model)

# Какие роли использует каждый контроль: нужно, чтобы честно пометить, на чём
# держится статус - на детерминированном резолвере или на строках, которые
# назвала LLM.
CONTROL_ROLES = {
    "I01": ("ASSETS", "LIABILITIES", "EQUITY"),
    "I02": ("RETAINED_EARNINGS", "NET_INCOME", "DIVIDENDS"),
    "I03": ("CASH_BOP", "CASH_EOP", "CFO", "FCF"),
    "I04": ("REVENUE",),
    "I05": ("GROSS_PROFIT", "REVENUE", "COGS"),
    "I06": ("EBIT", "EBITDA", "DA"),
    "I07": ("DA",),
    "I08": ("NWC", "NWC_CHANGE", "AR", "AP", "INVENTORY"),
    "I09": ("DEBT_BOP", "DEBT_EOP", "DEBT_DRAW", "DEBT_REPAY"),
    "I10": ("INTEREST", "INTEREST_RATE", "DEBT_BOP", "DEBT_EOP"),
    "I11": ("TAX", "NET_INCOME"),
    "I12": ("DIVIDENDS", "RETAINED_EARNINGS", "NET_INCOME"),
    "I13": (),
    "I14": ("CAPEX",),
    "F01": ("REVENUE",),
    "F02": ("EBITDA", "REVENUE"),
    "F03": ("EBITDA", "NET_INCOME"),
    "F04": ("CFO", "FCF", "NET_INCOME"),
    "F05": ("NWC", "NWC_CHANGE", "AR", "AP", "INVENTORY"),
    "F06": ("NET_DEBT", "DEBT_EOP", "EBITDA"),
    "F07": ("DSCR", "ICR", "LLCR", "PLCR", "EBITDA", "INTEREST"),
    "F08": ("CASH_EOP",),
    "F09": ("DEBT_REPAY",),
    "F10": ("INTEREST", "INTEREST_RATE"),
    "F11": ("REVENUE", "EBITDA"),
    "F12": ("REVENUE", "EBITDA", "CAPEX", "NET_DEBT", "DEBT_EOP", "CFO", "FCF"),
    "F13": ("DIVIDENDS", "FCF", "CAPEX", "CFO"),
    "F14": ("CASH_EOP", "DSCR", "ICR", "NET_DEBT", "DEBT_EOP", "EBITDA"),
}
LLM_ROWS = "llm_rows"

def _broken_ref_rows(model, roles, codes):
    """Ключи строк ролей, в формулах которых есть #REF!."""
    out = []
    for c in codes:
        m = roles.get(c)
        rec = m.rec if m is not None else None
        sh = model.by_name.get(rec.get("sheet")) if (rec and model is not None) else None
        if sh is None:
            continue
        if any(
            "#REF!" in str(sh.formula(r, col) or "") for r, col in (rec.get("cells") or {}).values()
        ):
            out.append(m.key)
    return out

def annotate_sources(results, roles, model=None):
    """Статус, опирающийся на строки со слов LLM, помечается отдельно: аналитик
    должен видеть, где доказательство слабее, а не только что «ПРОВЕРЕНО».

    Заодно фиксируем, какие строки контроль использовал: по ним профиль промпта
    решает, чьи числа обязаны дойти до LLM.

    И помечаем ряды со сломанными ссылками: значение ячейки с #REF! в формуле -
    это кэш последнего удачного пересчёта (компания: CFO «максимум 2.627e+09» взят
    из строки 901ф!71 = #REF!-#REF!), контроль на нём - не факт. ПРОВЕРЕНО по
    такому ряду понижается до частичного."""
    for res in results:
        broken = _broken_ref_rows(model, roles, CONTROL_ROLES.get(res.code, ()))
        if broken:
            res.detail += (" || в формулах строк " + ", ".join(broken) + " есть #REF! - значения "
                           "взяты из сохранённого кэша сломанной формулы и могут быть неактуальны")
            res.gaps.append("в формулах строк есть #REF!")
            if res.status == OK:
                res.status = PARTIAL
        used = [roles[c].key for c in CONTROL_ROLES.get(res.code, ()) if c in roles]
        for key in used:
            if key not in res.rows:
                res.rows.append(key)
        named = sorted({roles[c].key for c in CONTROL_ROLES.get(res.code, ())
                        if c in roles and getattr(roles[c], "source", "code") == "llm"})
        if named:
            res.source = LLM_ROWS
            res.detail += " || строки локализованы LLM: " + ", ".join(named)

    return results

def coverage_counts(results):
    counts = {}
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1

    return counts

def render_matrix(results, title):
    lines = [f"### {title}", "", "| ID | Проверка | Статус | Периоды | Результат |",
             "|---|---|---|---|---|"]
    for res in results:
        detail = (res.detail or "-").replace("|", "/").replace("\n", " ")
        status = res.status + (" (строки указаны LLM)" if res.source == LLM_ROWS else "")
        lines.append(
            f"| {res.code} | {res.title} | **{status}** | {res.periods or '-'} | {detail} |"
        )
    lines.append("")
    lines.append(
        "Покрытие: " + "; ".join(f"{k} - {v}" for k, v in sorted(coverage_counts(results).items()))
    )

    return "\n".join(lines)

