"""Контрольная книга вымышленной компании: живые формулы, два оформления (ru, en).

Ячейка описана ключом строки и годом; адрес зависит только от оформления. Ошибка
(faults.py) - замена формулы или числа по тому же ключу. Свой расчёт - evaluate().
Как пересобрать - в pack.py.
"""

import re

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import column_index_from_string, get_column_letter

YEARS = list(range(2023, 2031))
HISTORY = 3  # 2023-2025 - факт
SEASON = [0.22, 0.24, 0.26, 0.28]
QKEYS = ("q_prod", "q_serv", "q_total")

# Вводы: ключ -> значения по годам.
INPUTS = {
    "vol_g": [0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    "price_g": [0, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
    "serv_g": [0, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08],
    "cogs_pct": [0.60] * 8,
    "opex_pct": [0.15] * 8,
    "nwc_pct": [0.10] * 8,
    "tax_rate": [0.20] * 8,
    "rate": [0.10] * 8,
    "capex_in": [200, 250, 150, 150, 150, 150, 150, 150],
    "draw_in": [0, 200, 0, 0, 0, 0, 0, 0],
    "repay_in": [100, 120, 120, 120, 120, 80, 80, 60],
    "payout": [0.30] * 8,
}
# Вводы: одиночные значения (колонка первого года).
SCALARS = {
    "vol0": 16000,
    "price0": 0.1,
    "serv0": 400,
    "cash0": 200,
    "ppe0": 1500,
    "nwc0": 185,
    "debt0": 600,
    "capital": 500,
    "old_dep": 100,
    "life": 10,
}

# Формулы: {ключ} - тот же год, {ключ@p} - прошлый год, {ключ@first} - первый год,
# {ключ@upto} - с первого года по текущий. Пара (формула первого года, формула остальных).
F = {
    # Вводы, расчётные
    "volume": ("={vol0@first}", "={volume@p}*(1+{vol_g})"),
    "price": ("={price0@first}", "={price@p}*(1+{price_g})"),
    "serv_drv": ("={serv0@first}", "={serv_drv@p}*(1+{serv_g})"),
    # ОПиУ
    "rev_prod": "=SUM({q_prod@q})",
    "rev_serv": "=SUM({q_serv@q})",
    "revenue": "={rev_prod}+{rev_serv}",
    "cogs": "={revenue}*{cogs_pct}",
    "gross": "={revenue}-{cogs}",
    "opex": "={revenue}*{opex_pct}",
    "ebitda": "={gross}-{opex}",
    "dep": "={cx_dep}",
    "ebit": "={ebitda}-{dep}",
    "interest": "={d_int}",
    "ebt": "={ebit}-{interest}",
    "tax": "={ebt}*{tax_rate}",
    "np": "={ebt}-{tax}",
    # Баланс
    "bs_cash": "={cf_close}",
    "bs_nwc": "={revenue}*{nwc_pct}",
    "bs_ppe": "={cx_close}",
    "assets": "={bs_cash}+{bs_nwc}+{bs_ppe}",
    "bs_debt": "={d_close}",
    "bs_capital": "={capital@first}",
    "bs_re": (
        "={cash0@first}+{ppe0@first}+{nwc0@first}-{debt0@first}-{capital@first}+{np}-{dv_div}",
        "={bs_re@p}+{np}-{dv_div}",
    ),
    "equity": "={bs_capital}+{bs_re}",
    "liab_eq": "={bs_debt}+{equity}",
    # ДДС
    "cf_np": "={np}",
    "cf_dep": "={dep}",
    "cf_nwc": ("=-({bs_nwc}-{nwc0@first})", "=-({bs_nwc}-{bs_nwc@p})"),
    "cfo": "={cf_np}+{cf_dep}+{cf_nwc}",
    "cf_capex": "=-{cx_capex}",
    "cfi": "={cf_capex}",
    "fcf": "={cfo}+{cfi}",
    "cf_draw": "={d_draw}",
    "cf_repay": "=-{d_repay}",
    "cf_div": "=-{dv_div}",
    "cff": "={cf_draw}+{cf_repay}+{cf_div}",
    "cf_net": "={cfo}+{cfi}+{cff}",
    "cf_open": ("={cash0@first}", "={cf_close@p}"),
    "cf_close": "={cf_open}+{cf_net}",
    # Долг
    "d_open": ("={debt0@first}", "={d_close@p}"),
    "d_draw": "={draw_in}",
    "d_repay": "={repay_in}",
    "d_close": "={d_open}+{d_draw}-{d_repay}",
    "d_rate": "={rate}",
    "d_int": "={d_open}*{d_rate}",
    # CAPEX
    "cx_capex": "={capex_in}",
    "cx_open": ("={ppe0@first}", "={cx_close@p}"),
    "cx_dep": "={old_dep@first}+SUM({cx_capex@upto})/{life@first}",
    "cx_close": "={cx_open}+{cx_capex}-{cx_dep}",
    # DSCR
    "s_ebitda": "={ebitda}",
    "s_tax": "=-{tax}",
    "s_nwc": "={cf_nwc}",
    "s_capex": "={cf_capex}",
    "cfads": "={s_ebitda}+{s_tax}+{s_nwc}+{s_capex}",
    "s_int": "={interest}",
    "s_repay": "={d_repay}",
    "service": "={s_int}+{s_repay}",
    "dscr": "={cfads}/{service}",
    "debt_ebitda": "={d_close}/{ebitda}",
    # Дивиденды
    "dv_np": "={np}",
    "dv_payout": "={payout}",
    "dv_div": "=MAX(0,{dv_np}*{dv_payout})",
    # Сценарии
    "sc_rev_base": "={revenue}",
    "sc_rev_up": "={sc_rev_base}*1.1",
    "sc_rev_down": "={sc_rev_base}*0.9",
    "sc_ebitda_base": "={ebitda}",
    "sc_ebitda_up": "={sc_ebitda_base}*1.15",
    "sc_ebitda_down": "={sc_ebitda_base}*0.85",
    "sc_np_base": "={np}",
    "sc_np_up": "={sc_np_base}*1.2",
    "sc_np_down": "={sc_np_base}*0.8",
}

# Подписи: ключ -> (ru, en, единица). Единица: m - деньги, % - доля, x - разы.
L = {
    "vol0": ("Объём продаж 2023, тыс. шт.", "Sales volume 2023, k units", ""),
    "price0": ("Цена 2023, за тыс. шт.", "Price 2023 per k units", "m"),
    "serv0": ("Выручка от услуг 2023 (база)", "Service revenue 2023 (base)", "m"),
    "cash0": ("Денежные средства на 31.12.2022", "Cash at 31.12.2022", "m"),
    "ppe0": ("Основные средства на 31.12.2022", "Fixed assets at 31.12.2022", "m"),
    "nwc0": ("Оборотный капитал на 31.12.2022", "Working capital at 31.12.2022", "m"),
    "debt0": ("Долг на 31.12.2022", "Debt at 31.12.2022", "m"),
    "capital": ("Взнос акционеров", "Shareholder contribution", "m"),
    "old_dep": (
        "Амортизация старых основных средств в год",
        "Depreciation of existing assets per year",
        "m",
    ),
    "life": ("Срок службы новых вложений, лет", "Useful life of new capex, years", ""),
    "vol_g": ("Рост объёма", "Volume growth", "%"),
    "price_g": ("Рост цены", "Price growth", "%"),
    "serv_g": ("Рост услуг", "Service growth", "%"),
    "cogs_pct": ("Себестоимость, % выручки", "COGS, % of revenue", "%"),
    "opex_pct": ("Операционные расходы, % выручки", "Opex, % of revenue", "%"),
    "nwc_pct": ("Оборотный капитал, % выручки", "Working capital, % of revenue", "%"),
    "tax_rate": ("Ставка налога на прибыль", "Corporate tax rate", "%"),
    "rate": ("Ставка по кредиту", "Loan interest rate", "%"),
    "capex_in": ("План капитальных вложений", "Capex plan", "m"),
    "draw_in": ("План выдачи кредита", "Loan drawdown plan", "m"),
    "repay_in": ("План погашения кредита", "Loan repayment plan", "m"),
    "payout": ("Доля прибыли на дивиденды", "Dividend payout ratio", "%"),
    "volume": ("Объём продаж, тыс. шт.", "Sales volume, k units", ""),
    "price": ("Цена за тыс. шт.", "Price per k units", "m"),
    "serv_drv": ("Объём услуг", "Service volume", "m"),
    "q_prod": ("Выручка от продажи продукции", "Product revenue", "m"),
    "q_serv": ("Выручка от услуг", "Service revenue", "m"),
    "q_total": ("Выручка итого", "Total revenue", "m"),
    "rev_prod": ("Выручка от продажи продукции", "Product revenue", "m"),
    "rev_serv": ("Выручка от услуг", "Service revenue", "m"),
    "revenue": ("Выручка", "Revenue", "m"),
    "cogs": ("Себестоимость", "Cost of goods sold", "m"),
    "gross": ("Валовая прибыль", "Gross profit", "m"),
    "opex": ("Операционные расходы", "Operating expenses", "m"),
    "ebitda": ("EBITDA", "EBITDA", "m"),
    "dep": ("Амортизация", "Depreciation", "m"),
    "ebit": ("Операционная прибыль (EBIT)", "Operating profit (EBIT)", "m"),
    "interest": ("Проценты по кредиту", "Interest expense", "m"),
    "ebt": ("Прибыль до налога", "Profit before tax", "m"),
    "tax": ("Налог на прибыль", "Income tax", "m"),
    "np": ("Чистая прибыль", "Net profit", "m"),
    "bs_cash": ("Денежные средства", "Cash and cash equivalents", "m"),
    "bs_nwc": ("Чистый оборотный капитал", "Net working capital", "m"),
    "bs_ppe": ("Основные средства", "Property, plant and equipment", "m"),
    "assets": ("Итого активы", "Total assets", "m"),
    "bs_debt": ("Кредиты банков", "Bank loans", "m"),
    "bs_capital": ("Уставный капитал", "Share capital", "m"),
    "bs_re": ("Нераспределенная прибыль", "Retained earnings", "m"),
    "equity": ("Итого капитал", "Total equity", "m"),
    "liab_eq": ("Итого обязательства и капитал", "Total liabilities and equity", "m"),
    "cf_np": ("Чистая прибыль", "Net profit", "m"),
    "cf_dep": ("Амортизация", "Depreciation", "m"),
    "cf_nwc": ("Изменение оборотного капитала", "Change in working capital", "m"),
    "cfo": (
        "Денежный поток от операционной деятельности",
        "Cash flow from operating activities",
        "m",
    ),
    "cf_capex": ("Капитальные вложения", "Capital expenditure", "m"),
    "cfi": (
        "Денежный поток от инвестиционной деятельности",
        "Cash flow from investing activities",
        "m",
    ),
    "fcf": ("Свободный денежный поток", "Free cash flow", "m"),
    "cf_draw": ("Получение кредита", "Loan proceeds", "m"),
    "cf_repay": ("Погашение кредита", "Loan repayment", "m"),
    "cf_div": ("Выплата дивидендов", "Dividends paid", "m"),
    "cff": (
        "Денежный поток от финансовой деятельности",
        "Cash flow from financing activities",
        "m",
    ),
    "cf_net": ("Чистое изменение денежных средств", "Net change in cash", "m"),
    "cf_open": ("Денежные средства на начало периода", "Cash at beginning of period", "m"),
    "cf_close": ("Денежные средства на конец периода", "Cash at end of period", "m"),
    "d_open": ("Долг на начало периода", "Opening debt balance", "m"),
    "d_draw": ("Выдача кредита", "Drawdown", "m"),
    "d_repay": ("Погашение основного долга", "Principal repayment", "m"),
    "d_close": ("Долг на конец периода", "Closing debt balance", "m"),
    "d_rate": ("Процентная ставка", "Interest rate", "%"),
    "d_int": ("Начисленные проценты", "Interest charged", "m"),
    "cx_capex": (
        "Инвестиции в основные средства (CAPEX)",
        "Investments in fixed assets (CAPEX)",
        "m",
    ),
    "cx_open": ("Основные средства на начало", "Opening net book value", "m"),
    "cx_dep": ("Амортизация начисленная", "Depreciation charge", "m"),
    "cx_close": ("Основные средства на конец", "Closing net book value", "m"),
    "s_ebitda": ("EBITDA", "EBITDA", "m"),
    "s_tax": ("Налог на прибыль уплаченный", "Tax paid", "m"),
    "s_nwc": ("Изменение оборотного капитала", "Change in working capital", "m"),
    "s_capex": ("Капитальные вложения", "Capital expenditure", "m"),
    "cfads": (
        "CFADS (поток для обслуживания долга)",
        "CFADS (cash flow available for debt service)",
        "m",
    ),
    "s_int": ("Проценты", "Interest", "m"),
    "s_repay": ("Погашение основного долга", "Principal repayment", "m"),
    "service": ("Платежи по долгу", "Debt service", "m"),
    "dscr": ("DSCR", "DSCR", "x"),
    "debt_ebitda": ("Долг / EBITDA", "Debt / EBITDA", "x"),
    "dv_np": ("Чистая прибыль", "Net profit", "m"),
    "dv_payout": ("Доля выплаты", "Payout ratio", "%"),
    "dv_div": ("Дивиденды", "Dividends", "m"),
    "sc_rev_base": ("Выручка - базовый сценарий", "Revenue - base case", "m"),
    "sc_rev_up": ("Выручка - оптимистичный", "Revenue - upside case", "m"),
    "sc_rev_down": ("Выручка - пессимистичный", "Revenue - downside case", "m"),
    "sc_ebitda_base": ("EBITDA - базовый сценарий", "EBITDA - base case", "m"),
    "sc_ebitda_up": ("EBITDA - оптимистичный", "EBITDA - upside case", "m"),
    "sc_ebitda_down": ("EBITDA - пессимистичный", "EBITDA - downside case", "m"),
    "sc_np_base": ("Чистая прибыль - базовый сценарий", "Net profit - base case", "m"),
    "sc_np_up": ("Чистая прибыль - оптимистичный", "Net profit - upside case", "m"),
    "sc_np_down": ("Чистая прибыль - пессимистичный", "Net profit - downside case", "m"),
}

# Оформление: лист -> строки; "#..." - подзаголовок раздела.
RU = [
    (
        "Вводы",
        [
            "#Начальные остатки и параметры",
            *SCALARS,
            "#Драйверы по годам",
            *INPUTS,
            "volume",
            "price",
            "serv_drv",
        ],
    ),
    ("Выручка по кварталам", [*QKEYS]),
    (
        "ОПиУ",
        [
            "rev_prod",
            "rev_serv",
            "revenue",
            "cogs",
            "gross",
            "opex",
            "ebitda",
            "dep",
            "ebit",
            "interest",
            "ebt",
            "tax",
            "np",
        ],
    ),
    (
        "Баланс",
        [
            "#Активы",
            "bs_ppe",
            "bs_nwc",
            "bs_cash",
            "assets",
            "#Обязательства и капитал",
            "bs_capital",
            "bs_re",
            "equity",
            "bs_debt",
            "liab_eq",
        ],
    ),
    (
        "Движение денег",
        [
            "cf_np",
            "cf_dep",
            "cf_nwc",
            "cfo",
            "cf_capex",
            "cfi",
            "fcf",
            "cf_draw",
            "cf_repay",
            "cf_div",
            "cff",
            "cf_net",
            "cf_open",
            "cf_close",
        ],
    ),
    ("График долга", ["d_open", "d_draw", "d_repay", "d_close", "d_rate", "d_int"]),
    ("Инвестиции", ["cx_capex", "cx_open", "cx_dep", "cx_close"]),
    (
        "Покрытие долга",
        [
            "s_ebitda",
            "s_tax",
            "s_nwc",
            "s_capex",
            "cfads",
            "s_int",
            "s_repay",
            "service",
            "dscr",
            "debt_ebitda",
        ],
    ),
    ("Дивиденды", ["dv_np", "dv_payout", "dv_div"]),
    (
        "Сценарии",
        [
            "sc_rev_base",
            "sc_rev_up",
            "sc_rev_down",
            "sc_ebitda_base",
            "sc_ebitda_up",
            "sc_ebitda_down",
            "sc_np_base",
            "sc_np_up",
            "sc_np_down",
        ],
    ),
]
EN = [
    (
        "Balance Sheet",
        [
            "#Liabilities and equity",
            "bs_debt",
            "bs_capital",
            "bs_re",
            "equity",
            "liab_eq",
            "#Assets",
            "bs_cash",
            "bs_nwc",
            "bs_ppe",
            "assets",
        ],
    ),
    (
        "Income Statement",
        [
            "rev_serv",
            "rev_prod",
            "revenue",
            "cogs",
            "gross",
            "opex",
            "ebitda",
            "dep",
            "ebit",
            "interest",
            "ebt",
            "tax",
            "np",
        ],
    ),
    (
        "Cash Flow",
        [
            "cf_open",
            "cf_np",
            "cf_dep",
            "cf_nwc",
            "cfo",
            "cf_capex",
            "cfi",
            "cf_draw",
            "cf_repay",
            "cf_div",
            "cff",
            "cf_net",
            "cf_close",
            "fcf",
        ],
    ),
    ("Debt Schedule", ["d_rate", "d_open", "d_draw", "d_repay", "d_close", "d_int"]),
    ("Capex", ["cx_open", "cx_capex", "cx_dep", "cx_close"]),
    ("Quarterly Revenue", ["q_serv", "q_prod", "q_total"]),
    (
        "Scenarios",
        [
            "sc_np_base",
            "sc_np_up",
            "sc_np_down",
            "sc_rev_base",
            "sc_rev_up",
            "sc_rev_down",
            "sc_ebitda_base",
            "sc_ebitda_up",
            "sc_ebitda_down",
        ],
    ),
    (
        "DSCR",
        [
            "cfads",
            "s_ebitda",
            "s_tax",
            "s_nwc",
            "s_capex",
            "service",
            "s_int",
            "s_repay",
            "dscr",
            "debt_ebitda",
        ],
    ),
    ("Dividends", ["dv_np", "dv_payout", "dv_div"]),
    (
        "Inputs",
        [
            "#Drivers by year",
            *reversed(list(INPUTS)),
            "volume",
            "price",
            "serv_drv",
            "#Opening balances and parameters",
            *SCALARS,
        ],
    ),
]
LAYOUTS = {"ru": RU, "en": EN}
WORDS = {
    "ru": ("Показатель", "Ед.", "Факт", "Прогноз", "млн руб.", "кв", "ООО «Северный Ветер»"),
    "en": ("Line item", "Unit", "Actual", "Forecast", "USD m", "Q", "Northwind Components Ltd"),
}
HEAD = 3  # название, факт/прогноз, годы


def positions(lang):
    pos = {}
    for sheet, rows in LAYOUTS[lang]:
        for i, key in enumerate(rows):
            if not key.startswith("#"):
                pos[key] = (sheet, HEAD + 1 + i)
    return pos


def address(lang, key, year):
    """(лист, ячейка) строки key за год year; для кварталов year = (год, квартал)."""
    sheet, row = positions(lang)[key]
    if key in QKEYS:
        y, q = year
        col = 3 + YEARS.index(y) * 4 + q - 1
    else:
        col = 3 + (0 if key in SCALARS else YEARS.index(year))
    return sheet, f"{get_column_letter(col)}{row}"


def formula(lang, key, year, template=None):
    """Формула строки за год с адресами этого оформления."""
    own = positions(lang)[key][0]
    i = YEARS.index(year)

    def ref(match):
        name, mod = match.group(1), match.group(2)
        sheet = positions(lang)[name][0]
        prefix = "" if sheet == own else f"'{sheet}'!"
        if mod == "q":
            return (
                f"{prefix}{address(lang, name, (year, 1))[1]}:{address(lang, name, (year, 4))[1]}"
            )
        if mod == "upto":
            return f"{prefix}{address(lang, name, YEARS[0])[1]}:{address(lang, name, year)[1]}"
        at = {"p": YEARS[i - 1] if i else None, "first": YEARS[0], None: year}[mod]
        return prefix + address(lang, name, at)[1]

    if template is None:
        template = F[key]
        if isinstance(template, tuple):
            template = template[0 if i == 0 else 1]
    return re.sub(r"\{(\w+)(?:@(\w+))?\}", ref, template)


def quarter_formula(lang, key, year, q):
    own = positions(lang)[key][0]

    def a(name, at):
        sheet = positions(lang)[name][0]
        return ("" if sheet == own else f"'{sheet}'!") + address(lang, name, at)[1]

    if key == "q_total":
        return f"={a('q_prod', (year, q))}+{a('q_serv', (year, q))}"
    base = f"{a('volume', year)}*{a('price', year)}" if key == "q_prod" else a("serv_drv", year)
    return f"={base}*{SEASON[q - 1]}"


def cells(lang, faults=None):
    """{(лист, ячейка): формула или число}. faults: {(ключ, год): шаблон или число}."""
    faults = faults or {}
    out = {}
    for _, rows in LAYOUTS[lang]:
        for key in rows:
            if key.startswith("#"):
                continue
            if key in SCALARS:
                out[address(lang, key, YEARS[0])] = faults.get((key, YEARS[0]), SCALARS[key])
                continue
            if key in QKEYS:
                for y in YEARS:
                    for q in range(1, 5):
                        out[address(lang, key, (y, q))] = quarter_formula(lang, key, y, q)
                continue
            for i, y in enumerate(YEARS):
                value = faults.get((key, y))
                if value is None:
                    value = INPUTS[key][i] if key in INPUTS else formula(lang, key, y)
                elif isinstance(value, str):
                    value = formula(lang, key, y, value)
                out[address(lang, key, y)] = value
    return out


def evaluate(book):
    """Свой расчёт формул книги: {(лист, ячейка): число}. Знает SUM, MAX и арифметику."""
    done = {}

    def value(sheet, ref):
        if (sheet, ref) in done:
            return done[sheet, ref]
        raw = book.get((sheet, ref), 0)
        if isinstance(raw, str):
            expr = re.sub(
                r"(?:'([^']+)'!)?([A-Z]+\d+)(?::([A-Z]+\d+))?",
                lambda m: (
                    f"R({m[1] or sheet!r},{m[2]!r},{m[3]!r})"
                    if m[3]
                    else f"V({m[1] or sheet!r},{m[2]!r})"
                ),
                raw[1:],
            )
            raw = eval(expr, {"V": value, "R": span, "SUM": sum, "MAX": max})  # свои формулы
        done[sheet, ref] = raw
        return raw

    def span(sheet, a, b):
        ca, ra = re.match(r"([A-Z]+)(\d+)", a).groups()
        cb, rb = re.match(r"([A-Z]+)(\d+)", b).groups()
        return [
            value(sheet, f"{get_column_letter(c)}{r}")
            for r in range(int(ra), int(rb) + 1)
            for c in range(column_index_from_string(ca), column_index_from_string(cb) + 1)
        ]

    for key in book:
        value(*key)
    return done


def write(lang, path, faults=None):
    head, unit, fact, plan, money, quarter, company = WORDS[lang]
    book = cells(lang, faults)
    wb = Workbook()
    wb.remove(wb.active)
    bold = Font(bold=True)
    for sheet, rows in LAYOUTS[lang]:
        ws = wb.create_sheet(sheet)
        ws["A1"] = f"{company}. {sheet}"
        ws["A1"].font = bold
        ws["A3"], ws["B3"] = head, unit
        ws.column_dimensions["A"].width = 46
        quarterly = QKEYS[0] in rows
        for i, y in enumerate(YEARS):
            for q in range(1, 5 if quarterly else 2):
                col = 3 + (i * 4 + q - 1 if quarterly else i)
                ws.cell(2, col, fact if i < HISTORY else plan)
                label = (
                    (f"{q}{quarter} {y}" if lang == "ru" else f"{quarter}{q} {y}")
                    if quarterly
                    else y
                )
                ws.cell(3, col, label).font = bold
        for n, key in enumerate(rows):
            row = HEAD + 1 + n
            if key.startswith("#"):
                ws.cell(row, 1, key[1:]).font = bold
                continue
            ru, en, u = L[key]
            ws.cell(row, 1, ru if lang == "ru" else en)
            ws.cell(row, 2, {"m": money, "%": "%", "x": "x", "": ""}[u])
            fmt = {"m": "#,##0.0", "%": "0.0%", "x": "0.00", "": "#,##0"}[u]
            for (s, ref), v in book.items():
                if s == sheet and int(re.sub(r"[A-Z]", "", ref)) == row:
                    ws[ref] = v
                    ws[ref].number_format = fmt
    wb.save(path)
