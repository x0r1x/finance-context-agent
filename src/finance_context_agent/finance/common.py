import calendar as calendar_module
import datetime
import functools
import re
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager

ERROR_TOKENS = {"#REF!", "#DIV/0!", "#VALUE!", "#N/A", "#NAME?", "#NULL!", "#NUM!",
                "#SPILL!", "#CALC!", "#FIELD!", "#BLOCKED!", "#CONNECT!", "#BUSY!",
                "#UNKNOWN!", "#GETTING_DATA", "#PYTHON!"}

STR_RE = re.compile(r'"[^"]*"')

# Единый токенизатор ссылок: необязательный префикс листа ('Имя листа'! или
# Имя!) + ячейка/диапазон ячеек, диапазон столбцов (A:A) или строк (5:5).
# Имя листа входит в совпадение целиком - поэтому цифры в нём ('2024 факт'!)
# не принимаются за хардкод, а буквы+цифры (FY2024!) - за адрес ячейки.
MAX_XL_ROW, MAX_XL_COL = 1048576, 16384
REFX_RE = re.compile(
    r"(?:(?:'((?:[^']|'')+)'|([A-Za-zА-Яа-яЁё0-9_.]+(?::[A-Za-zА-Яа-яЁё0-9_.]+)?))\s*!\s*"
    r"|(?<![A-Za-zА-Яа-яЁё0-9_$.!'\]]))"
    r"(?:(\$?[A-Z]{1,3}\$?\d{1,7})(?:\s*:\s*(\$?[A-Z]{1,3}\$?\d{1,7}))?(?![A-Za-z0-9_(!])"
    r"|(\$?[A-Z]{1,3})\s*:\s*(\$?[A-Z]{1,3})(?![A-Za-z0-9_(!])"
    r"|(\$?\d{1,7})\s*:\s*(\$?\d{1,7})(?![0-9.!]))"
)
UNIT_RE = re.compile(r"\s*\[[^]]*]\s*$")


EPS = 1e-6
# Порог существенности числовых сверок: модели округляют промежуточные значения,
# и расхождение в доли процента - артефакт округления, а не ошибка модели.
CHECK_REL_TOL = 0.001

def tolerance(*values):
    return max(EPS, CHECK_REL_TOL * max((abs(v) for v in values if v is not None), default=0.0))

_BARE_CURRENCY_RE = re.compile(r"руб|rub|rur|₽|usd|\$|долл|eur|€|евро|cny|юан")
# Английские подписи масштаба: «USD million», «$m», «USD m», «RUB thousand»,
# «RUB billion» давали 1.0 (только валюта), и «USD million» против «USD mln»
# пересчитывалось в миллион раз. Одиночная «m»/«k» - только рядом с валютой.
_CUR_PREFIX = r"(?:[$€₽]|\b(?:usd|eur|rub|rur|cny))\s*"
_SCALE_BN_RE = re.compile(rf"\b(?:billions?|bln|bn)\b|(?:rur|rub|usd|eur)bn\b|{_CUR_PREFIX}b\b")
_SCALE_MN_RE = re.compile(
    rf"\b(?:millions?|mln|mio|mn|mm)\b|(?:rur|rub|usd|eur)m\b|{_CUR_PREFIX}m\b"
)
_SCALE_K_RE = re.compile(rf"\bthousands?\b|\b000s\b|(?:rur|rub|usd|eur)k\b|{_CUR_PREFIX}k\b")

def unit_scale(u):
    """Множитель единицы измерения подписи ряда; -1 для процентов (не
    масштабируется); 0 - единица не указана или не распознана.

    Общая для сверок тождеств (шаг 04) и обязательных контролей: раньше жила
    только в 04_verdict, и контроли сравнивали млн руб. с тыс. руб. как голые
    числа, выдавая ложное НАРУШЕНО.

    Пустая единица раньше давала 1.0, то есть «рубли»: строка без подписи
    рядом со строкой «тыс. руб.» пересчитывалась в 1000 раз, и верная модель
    получала НАРУШЕНО с дельтой ~1 000 000. Неизвестная единица - это 0, и
    пересчёт выполняется, только если единицы явно указаны у обеих сторон."""
    u = (u or "").lower().strip()
    if "млрд" in u or "bln" in u or _SCALE_BN_RE.search(u):
        return 1e9
    if "млн" in u or "mln" in u or "mio" in u or _SCALE_MN_RE.search(u):
        return 1e6
    if "тыс" in u or "'000" in u or u == "k" or _SCALE_K_RE.search(u):
        return 1e3
    if "%" in u:
        return -1
    if _BARE_CURRENCY_RE.search(u):
        return 1.0

    return 0

# Валюта подписи. unit_scale видит в «тыс. USD» и «тыс. руб.» одни «тысячи», и
# строки разных валют сравнивались как одна величина с пометкой «единицы
# приведены». Курса в модели сервис не знает, поэтому такие строки не сверяются.
_CURRENCY_RES = (("RUB", re.compile(r"руб|rub|rur|₽")), ("USD", re.compile(r"usd|\$|долл")),
                 ("EUR", re.compile(r"eur|€|евро")), ("CNY", re.compile(r"cny|юан")))

def currency_of(u):
    """Код валюты подписи или None (не указана; две валюты - это курс «руб/USD»)."""
    u = (u or "").lower()
    found = [code for code, rx in _CURRENCY_RES if rx.search(u)]

    return found[0] if len(found) == 1 else None

def currencies_differ(*units):
    return len({currency_of(u) for u in units} - {None}) > 1

# Метки периодов в едином формате шага 02: "2026", "2026 Q1", "2026 H1", "2026-01".
PERIOD_LABEL_FREQ = ((re.compile(r"^\d{4}-\d{2}$"), "month"),
                     (re.compile(r"^\d{4} Q[1-4]$"), "quarter"),
                     (re.compile(r"^\d{4} H[12]$"), "halfyear"),
                     (re.compile(r"^\d{4}$"), "year"))
SUBPERIODS_PER_YEAR = {"month": 12, "quarter": 4, "halfyear": 2}
_FOLD_FIRST = {"BOP"}
_FOLD_LAST = {"EOP", "BALANCE", "CUMULATIVE"}

def label_freq(labels):
    """Частота оси по меткам; None, если метки разнородны или не распознаны."""
    freqs = {next((f for rx, f in PERIOD_LABEL_FREQ if rx.match(str(p))), None) for p in labels}

    return freqs.pop() if len(freqs) == 1 else None

def fold_to_years(values, semantics):
    """{метка: значение} детальной оси -> {год: (значение, [метки-источники])}.

    Методологическое правило: поток за год = сумма ПОЛНЫХ периодов года; остаток
    на начало года = первый период; остаток на конец и накопительный итог =
    последний. Ставки, доли и цены не суммируются - для них возвращается None.
    Неполный год не сворачивается: частичная сумма сравнению не подлежит."""
    if semantics == "RATE":
        return None
    freq = label_freq(values)
    per_year = SUBPERIODS_PER_YEAR.get(freq) if freq else None
    if not per_year:
        return None
    groups = defaultdict(list)
    for p, v in values.items():
        groups[str(p)[:4]].append((str(p), v))
    out = {}
    for year, items in groups.items():
        if len(items) != per_year:
            continue
        items.sort()
        if semantics in _FOLD_FIRST:
            out[year] = (items[0][1], [items[0][0]])
        elif semantics in _FOLD_LAST:
            out[year] = (items[-1][1], [items[-1][0]])
        else:
            out[year] = (sum(v for _p, v in items), [p for p, _v in items])

    return out


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s in ("", "-", "–", "—", "n/a", "N/A") or s in ERROR_TOKENS:
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("\u00a0", "").replace(" ", "").replace(",", ".")
    try:
        x = float(s)
        return -x if neg else x
    except ValueError:
        return None

_CELL_PARTS_RE = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d{1,7})")

@functools.lru_cache(maxsize=20_000)
def _col_idx(letters):
    """Номер столбца или None, если буквы вне диапазона Excel (A..XFD)."""
    n = 0
    for ch in letters.lstrip("$"):
        n = n * 26 + (ord(ch) - 64)
    return n if 1 <= n <= MAX_XL_COL else None


@functools.lru_cache(maxsize=100_000)
def _cell_ref(text):
    """(строка, столбец) адреса с «$»; None - вне листа Excel."""
    found = _CELL_PARTS_RE.fullmatch(text)
    col, row = _col_idx(found.group(2)), int(found.group(4))
    return None if col is None or not 1 <= row <= MAX_XL_ROW else (row, col)


def ref_rect(m, cur_sheet):
    """Совпадение REFX_RE -> (sheet, r1, c1, r2, c2) или None для псевдоссылок
    (буквы вне A..XFD, строка 0)."""
    q, u = m.group(1), m.group(2)
    sheet = q.replace("''", "'") if q else (u or cur_sheet)
    if m.group(3):
        first, last = _cell_ref(m.group(3)), _cell_ref(m.group(4) or m.group(3))
        if first is None or last is None:
            return None
        (r1, c1), (r2, c2) = first, last
    elif m.group(5):
        c1, c2 = _col_idx(m.group(5)), _col_idx(m.group(6))
        if c1 is None or c2 is None:
            return None
        r1, r2 = 1, MAX_XL_ROW
    else:
        r1, r2 = int(m.group(7).lstrip("$")), int(m.group(8).lstrip("$"))
        if not (1 <= r1 <= MAX_XL_ROW and 1 <= r2 <= MAX_XL_ROW):
            return None
        c1, c2 = 1, MAX_XL_COL
    return sheet, min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)


def expand_3d(sheet, sheet_order):
    """'Лист1:Лист3' -> все листы между ними по порядку книги (3D-ссылка,
    типичная консолидация =SUM('<:>'!C5) по листам между пустыми маркерами)."""
    if ":" not in sheet or not sheet_order:
        return [sheet]
    a, _, b = sheet.partition(":")
    if a not in sheet_order or b not in sheet_order:
        return [sheet]
    i, j = sorted((sheet_order.index(a), sheet_order.index(b)))
    return list(sheet_order[i:j + 1])

def parse_ranges(formula, cur_sheet, bounds=None, sheet_order=None, names=None):
    """Все ссылки формулы прямоугольниками (sheet, r1, c1, r2, c2).
    bounds(sheet) -> (max_row, max_col) | None обрезает A:A / 5:5 до реально
    заполненной области листа; прямоугольники вне неё отбрасываются.
    sheet_order (порядок листов книги) разворачивает 3D-ссылки Лист1:Лист3!.
    names ({имя: ссылка}, см. Model.names_for) подставляет именованные диапазоны."""
    if not (isinstance(formula, str) and formula.startswith("=")):
        return []
    body = STR_RE.sub('""', formula)
    if names:
        body = expand_names(body, names)
    out = []
    for m in REFX_RE.finditer(body):
        rect = ref_rect(m, cur_sheet)
        if rect is not None:
            _add_rect(out, rect, bounds, sheet_order)

    return out

def zero_input(model, sheet, position):
    """Формула ячейки берёт нулевую ячейку (ставку, базу, признак): нулевой
    результат объяснён самой книгой."""
    for name, r1, c1, r2, c2 in parse_ranges(model.by_name[sheet].formula(*position), sheet):
        if (r1, c1) == (r2, c2) and name in model.by_name:
            value = model.by_name[name].val(r1, c1)
            if isinstance(value, (int, float)) and value == 0:
                return True
    return False


def _add_rect(out, rect, bounds, sheet_order):
    """Прямоугольник ссылки в out: 3D-ссылка - по листам, обрезка по bounds."""
    sheet, r1, c1, r2, c2 = rect
    for s in expand_3d(sheet, sheet_order):
        b = bounds(s) if bounds else None
        sr2, sc2 = (min(r2, b[0]), min(c2, b[1])) if b else (r2, c2)
        if r1 > sr2 or c1 > sc2:
            continue
        out.append((s, r1, c1, sr2, sc2))


def fmt_num(v, signed=False):
    """Число для текста, который читают LLM и аналитик: без экспоненты.

    Раньше везде стояло 4 значащие цифры (`:.4g`): 66 656 печаталось как
    6.666e+04 и в вердикте превращалось в «66.66», а 1 395 437 - в 1.395e+06
    с потерей точности. Теперь от тысячи и выше - целое с разделителями
    разрядов, меньше - 4 значащие цифры; машинный ноль - 0."""
    if v is None:
        return "н/д"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:                       # NaN
        return "н/д"
    sign = "+" if signed and v > 0 else ""
    a = abs(v)
    # Остаток денег -6.5e-09 - шум округления Excel, а не «минус»: печатается 0.
    if a < 1e-6:
        return "0"
    if a >= 1000:
        return sign + f"{v:,.0f}".replace(",", " ")
    if a >= 1e-3:
        return sign + f"{v:.4g}"
    return sign + f"{v:.8f}".rstrip("0").rstrip(".")


def _is_blank_value(v):
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True

    return False


_MONTHS_RU = {
    "янв": 1, "января": 1, "январь": 1, "jan": 1, "january": 1,
    "фев": 2, "февраля": 2, "февраль": 2, "feb": 2, "february": 2,
    "мар": 3, "марта": 3, "март": 3, "mar": 3, "march": 3,
    "апр": 4, "апреля": 4, "апрель": 4, "apr": 4, "april": 4,
    "май": 5, "мая": 5, "may": 5,
    "июн": 6, "июня": 6, "июнь": 6, "jun": 6, "june": 6,
    "июл": 7, "июля": 7, "июль": 7, "jul": 7, "july": 7,
    "авг": 8, "августа": 8, "август": 8, "aug": 8, "august": 8,
    "сен": 9, "сент": 9, "сентября": 9, "сентябрь": 9, "sep": 9, "sept": 9, "september": 9,
    "окт": 10, "октября": 10, "октябрь": 10, "oct": 10, "october": 10,
    "ноя": 11, "ноября": 11, "ноябрь": 11, "nov": 11, "november": 11,
    "дек": 12, "декабря": 12, "декабрь": 12, "dec": 12, "december": 12,
}
# Пометки факт/прогноз - целыми словами: подстрокой «факт» совпадал с
# «Факторинг», «бюджет» - с «Платежи в бюджет», «plan» - с «planned capex».
_ACTUAL_WORD_RE = re.compile(r"факт(?:ич\w*)?|истор\w*|actuals?|fact")
_FORECAST_WORD_RE = re.compile(
    r"план(?:ов\w*)?|прогноз\w*|бюджет(?:н\w*)?|forecast\w*|plan|budget(?:ed)?"
)
# Слова, которые стоят рядом с пометкой, не делая подпись названием статьи:
# «Факт 2023 г.», «Прогноз (E)», «план/факт».
_PHASE_FILLER = {"г", "гг", "год", "года", "годы", "fy", "a", "e", "f", "p", "b", "и", "vs"}
_WORD_TOKEN_RE = re.compile(r"[a-zа-яё]+")
_ACTUAL_SUFFIX = {"A", "А", "Ф"}
_FORECAST_SUFFIX = {"E", "F", "P", "П"}

_YEAR_RE = re.compile(r"^(19|20|21)\d{2}$")
_ISO_DATE_RE = re.compile(
    r"^((?:19|20|21)\d{2})-(\d{2})-(\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"
)
_YEAR_SUFFIX_RE = re.compile(r"^((?:19|20|21)\d{2})\s*([A-ZА-Я])$", re.I)
_YEAR_DOT_RE = re.compile(r"^((?:19|20|21)\d{2})\s*г\.?$", re.I)
_QUARTER_RE = re.compile(
    r"^(?:q\s*([1-4])\s*[-/. ]?\s*((?:19|20|21)?\d{2,4})"
    r"|([1-4])\s*q\s*[-/. ]?\s*((?:19|20|21)?\d{2,4})"
    r"|([1-4])\s*кв\.?\s*[-/. ]?\s*((?:19|20|21)?\d{2,4})"
    r"|((?:19|20|21)?\d{2,4})\s*[-/. ]?\s*q\s*([1-4]))$", re.I)
_HALFYEAR_RE = re.compile(
    r"^(?:h\s*([1-2])\s*[-/. ]?\s*((?:19|20|21)?\d{2,4})"
    r"|([1-2])\s*п[/.]?г?\.?\s*[-/. ]?\s*((?:19|20|21)?\d{2,4})"
    r"|((?:19|20|21)?\d{2,4})\s*[-/. ]?\s*h\s*([1-2]))$", re.I)
_MONTH_ISO_RE = re.compile(r"^((?:19|20|21)\d{2})-(\d{1,2})$")
_MONTH_DOT_RE = re.compile(r"^(\d{1,2})[./](\d{4}|\d{2})$")
_MONTH_NAME_RE = re.compile(r"^([a-zа-я]+)[\s\-./]*((?:19|20|21)?\d{2,4})$", re.I)

def _full_year(y):
    y = int(y)
    return y + 2000 if y < 100 else y

def _parse_period_cell(value):
    """Пытается распознать значение ячейки как метку периода.
    Возвращает (year, freq, sub, label, explicit_class) или None.
    freq: 'year'|'quarter'|'halfyear'|'month'; sub: номер квартала/полугодия/
    месяца внутри года (1 для year); label - в едином формате cash-flow-svc;
    explicit_class - 'ACTUAL'/'FORECAST'/None, если метка содержит суффикс."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (datetime.datetime, datetime.date)):
        y, m, d = value.year, value.month, value.day
        return (y, "date", m * 100 + d, f"{y:04d}-{m:02d}", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer() and 1990 <= int(value) <= 2100:
            y = int(value)
            return (y, "year", 1, str(y), None)
        return None
    if not isinstance(value, str):
        return None
    text = re.sub(r"\s+", " ", value).strip()
    if not text:
        return None

    # Даты: шаг 00 сохраняет их ISO-строкой ("2024-03-31T00:00:00"). Частоту
    # (месяц/квартал/год) по одной дате не понять - её выводит _scan_axes по шагу.
    m = _ISO_DATE_RE.match(text)
    if m:
        y, mo, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dd <= 31:
            return (y, "date", mo * 100 + dd, f"{y:04d}-{mo:02d}", None)

    m = _YEAR_RE.match(text)
    if m:
        y = int(text)
        return (y, "year", 1, str(y), None)
    m = _YEAR_DOT_RE.match(text)
    if m:
        y = int(m.group(1))
        return (y, "year", 1, str(y), None)
    m = _YEAR_SUFFIX_RE.match(text)
    if m:
        y = int(m.group(1))
        suf = m.group(2).upper()
        cls = (
            "ACTUAL" if suf in _ACTUAL_SUFFIX else ("FORECAST" if suf in _FORECAST_SUFFIX else None)
        )
        return (y, "year", 1, str(y), cls)
    m = _QUARTER_RE.match(text)
    if m:
        g = m.groups()
        q, y = (
            (g[0], g[1])
            if g[0]
            else (g[2], g[3])
            if g[2]
            else (g[4], g[5])
            if g[4]
            else (g[7], g[6])
        )
        y = _full_year(y)
        q = int(q)
        return (y, "quarter", q, f"{y} Q{q}", None)
    m = _HALFYEAR_RE.match(text)
    if m:
        g = m.groups()
        h, y = (g[0], g[1]) if g[0] else (g[2], g[3]) if g[2] else (g[5], g[4])
        y = _full_year(y)
        h = int(h)
        return (y, "halfyear", h, f"{y} H{h}", None)
    m = _MONTH_ISO_RE.match(text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return (y, "month", mo, f"{y:04d}-{mo:02d}", None)
    m = _MONTH_DOT_RE.match(text)
    if m:
        mo, y = int(m.group(1)), _full_year(m.group(2))
        if 1 <= mo <= 12:
            return (y, "month", mo, f"{y:04d}-{mo:02d}", None)
    m = _MONTH_NAME_RE.match(text.lower().replace("ё", "е"))
    if m and m.group(1) in _MONTHS_RU:
        mo = _MONTHS_RU[m.group(1)]
        y = _full_year(m.group(2))
        return (y, "month", mo, f"{y:04d}-{mo:02d}", None)
    return None


def _period_bounds(year, freq, sub):
    if freq == "date":
        month = sub // 100
        day = min(sub % 100, calendar_module.monthrange(year, month)[1])
        d = datetime.date(year, month, day)
        return d, d
    if freq == "year":
        return datetime.date(year, 1, 1), datetime.date(year, 12, 31)
    if freq == "halfyear":
        m = 6 if sub == 1 else 12
        return datetime.date(year, 1 if sub == 1 else 7, 1), datetime.date(
            year, m, calendar_module.monthrange(year, m)[1]
        )
    if freq == "quarter":
        m0 = (sub - 1) * 3 + 1
        return datetime.date(year, m0, 1), datetime.date(
            year, m0 + 2, calendar_module.monthrange(year, m0 + 2)[1]
        )
    return datetime.date(year, sub, 1), datetime.date(
        year, sub, calendar_module.monthrange(year, sub)[1]
    )


def _classify_word(v):
    if not isinstance(v, str):
        return None
    low = v.strip().lower()
    if not low or len(low) > 30:
        return None
    words = _WORD_TOKEN_RE.findall(low)
    if any(_ACTUAL_WORD_RE.fullmatch(w) for w in words):
        return "ACTUAL"
    if any(_FORECAST_WORD_RE.fullmatch(w) for w in words):
        return "FORECAST"
    return None


def _explicit_markers(sh, header_pos, lo, hi, orientation, band=3):
    # Только в пределах самой оси: подпись "факт" у отдельного столбца ЛЕВЕЕ
    # периодов (итог/факт на дату) не должна объявлять фактом все периоды справа.
    markers = []
    if orientation == "row":
        for r in range(max(1, header_pos - band), header_pos + band + 1):
            for c in range(lo, hi + 1):
                cls = _classify_word(sh.val(r, c))
                if cls:
                    markers.append((c, cls))
    else:
        for c in range(max(1, header_pos - band), header_pos + band + 1):
            for r in range(lo, hi + 1):
                cls = _classify_word(sh.val(r, c))
                if cls:
                    markers.append((r, cls))
    return sorted(set(markers))

def _explicit_class_for(positions, markers):
    if not markers:
        return {}
    out = {}
    for i, (mpos, mcls) in enumerate(markers):
        next_pos = markers[i + 1][0] if i + 1 < len(markers) else None
        for p in positions:
            if p >= mpos and (next_pos is None or p < next_pos):
                out[p] = mcls
    return out

def _classify_periods(sh, run, orientation, header_pos, analysis_date=None):
    """PAST/CURRENT/FUTURE по календарю, скорректировано явными суффиксами и
    метками рядом с осью. ACTUAL и FORECAST - только пометка книги; выведенное
    по календарю всегда LIKELY_* или CURRENT_ESTIMATE."""
    if analysis_date is None:
        analysis_date = getattr(sh, 'analysis_date', None) or datetime.date.today()

    positions = [item[0] for item in run]
    lo, hi = min(positions), max(positions)
    markers = _explicit_markers(sh, header_pos, lo, hi, orientation)
    explicit = _explicit_class_for(positions, markers)

    out = {}
    for pos, year, freq, sub, _label, suffix_class in run:
        start, end = _period_bounds(year, freq, sub)
        if end < analysis_date:
            calendar_role = "PAST"
        elif start > analysis_date:
            calendar_role = "FUTURE"
        else:
            calendar_role = "CURRENT"

        cls = suffix_class or explicit.get(pos)
        if cls == "ACTUAL" and calendar_role == "FUTURE":
            out[pos] = "UNKNOWN"
            continue
        if cls:
            out[pos] = cls
            continue
        if calendar_role == "PAST":
            out[pos] = "LIKELY_ACTUAL"
        elif calendar_role == "FUTURE":
            out[pos] = "LIKELY_FORECAST"
        else:
            out[pos] = "CURRENT_ESTIMATE"
    return out

_NAME_REF_RE = re.compile(r"(?:'[^']+'|[A-Za-zА-Яа-яЁё0-9_.]+)!\$?[A-Z]{1,3}\$?\d")

_NAME_TOKEN_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_.!$'\[])"
    r"([A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_.]*)"
    r"(?![A-Za-zА-Яа-яЁё0-9_.]*\s*\()")

def expand_names(body, names, depth=2):
    """Подстановка ссылок именованных диапазонов в текст формулы."""
    if not names:
        return body
    for _ in range(depth):
        changed = False

        def repl(m):
            nonlocal changed
            ref = names.get(m.group(1).lower())
            if not ref or "#REF!" in ref or not _NAME_REF_RE.search(ref):
                return m.group(0)
            changed = True
            return "(" + ref.lstrip("=") + ")"

        body = _NAME_TOKEN_RE.sub(repl, body)
        if not changed:
            break

    return body


@contextmanager
def probe(model):
    """Пробные чтения (подбор объяснения, поиск графиков) не попадают в список
    недостающих ячеек: в итог идут только ячейки принятого набора."""
    sets = {id(s.missing): s.missing for s in getattr(model, "sheets", ()) if hasattr(s, "missing")}
    saved = [(missing, set(missing)) for missing in sets.values()]
    try:
        yield
    finally:
        for missing, before in saved:
            missing.intersection_update(before)


class Sheet:
    def __init__(self, d):
        self.name = d["name"]
        self.state = d["state"]
        self.role = d["role"]
        self.max_row = d["max_row"]
        self.max_col = d["max_col"]
        self.hidden_rows = set(d["hidden_rows"])
        self.hidden_cols = set(d["hidden_cols"])
        self.hidden_rows_sorted = sorted(self.hidden_rows)
        self.hidden_cols_sorted = sorted(self.hidden_cols)
        self.merged = d["merged"]
        self.cells = d["cells"]
        self._map = {(r, c): (f, v) for r, c, f, v in self.cells}
        self.comments = {coord: (txt, auth) for coord, txt, auth in d["comments"]}
        # Ячейки с процентным форматом: Excel хранит 40% как 0.4, и без формата
        # ставка/маржа уходит в отчёт как 0.4% вместо 40%.
        self.percent = {(r, c) for r, c in d.get("percent", ())}

    def is_percent(self, r, c):
        return (r, c) in self.percent

    def _unknown(self, r, c):
        from .sheet_axes import _col_letters
        if hasattr(self, "missing"):
            self.missing.add(f"{self.name}!{_col_letters(c)}{r}")

    def formula(self, r, c):
        t = self._map.get((r, c))
        # Формулы читаются из графа целиком. По адресу дочитываем значения.
        return t[0] if t else None

    def val(self, r, c):
        t = self._map.get((r, c))
        if t is not None:
            if t[0] and t[1] is None:
                return self._unknown(r,c)
            return t[1]
        if (r,c) in getattr(self,"inputs",{}):
            return self.inputs[r,c]
        return self._unknown(r,c)

    def rows(self):
        # Лист после загрузки не меняется - группировка по строкам считается один раз.
        if getattr(self, "_rows", None) is None:
            self._rows = defaultdict(list)
            for r, c, f, v in self.cells:
                self._rows[r].append((c, f, v))
        return self._rows

class Model:
    def __init__(self, d):
        self.file = d["file"]
        self.iterative = d["iterative"]
        self.sheets = [Sheet(s) for s in d["sheets"]]
        self.by_name = {s.name: s for s in self.sheets}
        self.cache = d.get("cache") or {}
        # Имена Excel регистронезависимы; ключ листового имени - "Лист!Имя".
        self._names = {k.lower(): v for k, v in (d.get("names") or {}).items()}
        # Книжные имена общие для всех листов - собираем один раз.
        self._book_names = {k: v for k, v in self._names.items() if "!" not in k}
        self._names_cache = {}

    def names_for(self, sheet):
        """Книжные имена + имена, локальные для листа.

        Результат кэшируется: имена книги за прогон не меняются, а функция
        вызывается на КАЖДУЮ разбираемую формулу (parse_ranges в roles.py,
        controls.py, 01_formulas.py, 04_verdict.py). Пересборка словаря на
        каждом вызове давала квадратичную стоимость: на книге с 26 тыс. имён
        (в основном битые #REF! от удалённых ссылок) шаг 03 уходил в таймаут
        900 с - _roll_forward_partner перебирает строки x периоды и на каждой
        итерации заново строил словарь."""
        cached = self._names_cache.get(sheet)
        if cached is not None:
            return cached
        out = dict(self._book_names)
        prefix = f"{sheet}!".lower()
        out.update({k[len(prefix):]: v for k, v in self._names.items() if k.startswith(prefix)})
        self._names_cache[sheet] = out

        return out

    def stale_cache(self, min_share=0.5):
        """True, если у большинства формул нет сохранённого значения."""
        n = self.cache.get("formulas") or 0

        return n >= 20 and (self.cache.get("cached") or 0) < min_share * n

    @property
    def sheetnames(self):
        return [s.name for s in self.sheets]


def sheet_series(sh, blocks, tag=None):
    out = [entry for entry in sh._fcb_series if entry[2]]
    all_s = [s for _, _, series in out for s in series]

    def _dedupe(suffix, applies):
        cnt = Counter(s["name"] for s in all_s)
        tables = defaultdict(set)
        for s in all_s:
            tables[s["name"]].add(s["table_id"])
        new = [
            s["name"] + suffix(s)
            if cnt[s["name"]] > 1 and applies(tables[s["name"]])
            else s["name"]
            for s in all_s
        ]
        for s, name in zip(all_s, new, strict=False):
            s["name"] = name

    _dedupe(lambda s: f" [табл.{s['table_id']}]", lambda tabs: len(tabs) > 1)
    _dedupe(lambda s: f" [стр.{s['row']}]" if s["row"] is not None else f" [стб.{s['col']}]",
            lambda tabs: True)
    return out


_TERM = re.compile(
    r"\s*([+-])?\s*(?:SUM\(([^()]*)\)|((?:(?:'[^']+'|[\w.&]+)!)?"
    r"\$?[A-Z]{1,3}\$?\d+(?::\$?[A-Z]{1,3}\$?\d+)?))\s*",
    re.I,
)
_CELL = re.compile(r"(?:(?:'([^']+)'|([\w.&]+))!)?([A-Z]{1,3})(\d+)(?::([A-Z]{1,3})(\d+))?$")


# Одну формулу разбирают подписи периодов, графики и проверки, дважды на книгу.
# Результат общий: вызывающие его только читают.
@functools.lru_cache(maxsize=200_000)
def signed_refs(formula, sheet):
    """[(знак, лист, строка, столбец)] формулы, которая только складывает и
    вычитает ячейки; у любой другой - None."""
    text, at, found = str(formula or "").lstrip("="), 0, []
    while at < len(text):
        term = _TERM.match(text, at)
        if not term or at and not term[1]:
            return None
        sign = -1 if term[1] == "-" else 1
        for part in re.split("[,;]", term[2]) if term[2] is not None else [term[3]]:
            ref = _CELL.match(part.strip().replace("$", ""))
            if not ref:
                return None
            name = ref[1] or ref[2] or sheet
            first, last = _col_idx(ref[3]), _col_idx(ref[5] or ref[3])
            top, bottom = int(ref[4]), int(ref[6] or ref[4])
            if (bottom - top + 1) * (last - first + 1) > 500:
                return None
            found += [
                (sign, name, r, col)
                for r in range(top, bottom + 1)
                for col in range(first, last + 1)
            ]
        at = term.end()
    return found or None


def _in_period(label, period):
    """Подпись периода входит в запрошенный: он сам или его год."""
    return label == str(period) or label[:4] == str(period)


def _where(exc):
    """Функция и строка, где упало: текст исключения может нести данные книги."""
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    return f"{frame.name}:{frame.lineno}"
