"""Роли строк модели: какая строка - выручка, EBITDA, остаток долга и т.д.

Роль определяется НЕ одним словарём. Словарь - лишь один из сигналов; решают
структурные признаки, которые не зависят от того, как аналитик назвал строку:

- временная семантика строки (остаток на начало/конец, поток, ставка);
- единицы измерения;
- формула строки (итог = сумма строк выше; остаток на конец = начало + потоки;
  проценты = ставка x база);
- связи между строками (остаток на конец периода N -> остаток на начало N+1).

У каждого кандидата остаётся список сработавших сигналов: он идёт в отчёт как
доказательство выбора и в промпт, когда выбор спорный. Роли, по которым явного
лидера нет, помечаются как неоднозначные - их подтверждает LLM, а не угадывает
код.
"""

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache, lru_cache

from .common import EPS, currency_of, parse_ranges, tolerance, unit_scale
from .model_groups import detect_groups, repeats
from .model_index import get as index_get

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Каталог ролей
# ---------------------------------------------------------------------------

MONEY, RATIO, ANY = "money", "ratio", "any"

@dataclass(frozen=True)
class RoleSpec:
    code: str
    title: str
    include: tuple                  # синонимы RU/EN
    exclude: tuple = ()             # стоп-слова: подпись с ними - не эта роль
    semantics: tuple = ()           # ожидаемая временная семантика строки
    unit_kind: str = ANY            # money | ratio | any
    aggregate: bool = False         # роль обычно является итогом раздела
    sheet_yes: tuple = ()           # слова в имени листа, поддерживающие роль
    sheet_no: tuple = ()            # слова в имени листа, противоречащие роли
    weak: tuple = ()                # короткие неоднозначные синонимы: см. _lexical_score

# «д/с», «Д.С.» - денежные средства; ОС, PP&E - основные средства (компания:
# «Стоимость ОС на конец периода PP&E» стала остатком денег по слабому «на конец»).
_CASH_ABBR = ("д/с", "д.с.", "дс на")
_FIXED_ASSETS = ("pp&e", "стоимость ос", "основных средств", "основные средства")
# Курс валют на конец периода - не деньги и не долг (компания: «USD/RUB, на конец
# периода» стала остатком денег по слабому «на конец»).
_FX = ("usd/rub", "rub/usd", "eur/rub", "долл/руб", "руб/долл", "exchange rate", "курс валют",
       "курс доллара", "курс usd", "курс евро")
# «Прочие» статьи баланса - его части, а не итог (21.10: «ПРОЧИЕ Д. ПАССИВЫ» по
# слабому «пассив» стали итогом обязательств, и I01 дал ложный «баланс не сходится»).
_BALANCE_PARTS = ("прочи", "other")
# Листы отчётов о прибылях, денежных потоках и затрат: итогов баланса там нет
# (книга: «итого пассивов» со строки листа себестоимости, указанной LLM).
_NOT_BALANCE_SHEETS = (
    "опиу",
    "п&у",
    "p&l",
    "оддс",
    "ддс",
    "cash flow",
    "cf",
    "себестоим",
    "затрат",
    "выручк",
    "расход",
    "income statement",
)
# Признаки баланса в имени сводного листа отчётности: «BS_PL_DCF», «Баланс и
# ОПиУ» - итоги баланса там есть, хотя в имени есть и слова других отчётов.
_BALANCE_SHEET_WORDS = ("баланс", "balance", "bs", "ббл")
# Листы, на которых короткая подпись вроде «Остаток на конец» означает долг.
_DEBT_SHEETS = ("долг", "debt", "кредит", "заем", "займ", "транш", "loan")
# Реальные строки отчётности короче словарных фраз: «Капитал», «Привлечение»,
# «Остаток на конец». Такие подписи вносятся в weak и сами по себе роль не
# определяют - решает контекст листа, временная семантика и формула.

ROLES = (
    RoleSpec(
        "REVENUE",
        "Выручка",
        (
            "выручка",
            "доход от реализации",
            "доходы от реализации",
            "revenue",
            "sales",
            "net sales",
            "total revenue",
        ),
        (
            "рост",
            "growth",
            "доля",
            "share",
            "на 1",
            "per ",
            "прирост",
            "маржа",
            "margin",
            # Внутригрупповая выручка - обороты между компаниями группы, а не
            # выручка (компания: «выручка внутренняя» -> маржа EBITDA 97 665%).
            "внутрен",
            "внутригруп",
            "intercompany",
            "intragroup",
        ),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "COGS",
        "Себестоимость",
        ("себестоимость", "cogs", "cost of sales", "cost of goods", "прямые затраты"),
        ("доля", "%", "margin"),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "OPEX",
        "Операционные расходы",
        (
            "операционные расходы",
            "операционные затраты",
            "opex",
            "sg&a",
            "коммерческие расходы",
            "управленческие расходы",
            "административные расходы",
        ),
        ("доля", "%", "margin"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "GROSS_PROFIT",
        "Валовая прибыль",
        ("валовая прибыль", "gross profit", "валовый доход"),
        ("маржа", "margin", "%", "доля"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "EBITDA",
        "EBITDA",
        ("ebitda", "ебитда", "прибыль до вычета процентов, налогов и амортизации"),
        (
            "маржа",
            "margin",
            "%",
            "/",
            "доля",
            "net debt",
            "чистый долг",
            # «Рентабельность по EBITDA» - доля, а не деньги: на листе долга без
            # единиц она становилась знаменателем F06 («долг / EBITDA 4000x»).
            "рентабельн",
            # «EBITDA-налог на прибыль» (компания) - EBITDA за вычетом налога.
            "-налог",
            "- налог",
            "минус налог",
            "за вычетом налог",
            "after tax",
        ),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "EBIT",
        "EBIT / операционная прибыль",
        (
            "ebit",
            "операционная прибыль",
            "прибыль от продаж",
            "прибыль от операционной деятельности",
            "operating profit",
        ),
        ("маржа", "margin", "%", "ebitda", "доля"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "DA",
        "Амортизация",
        ("амортизация", "depreciation", "amortization", "d&a", "износ"),
        ("долга", "кредита", "debt", "график погашения"),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "INTEREST",
        "Процентные расходы",
        (
            "процентные расходы",
            "проценты к уплате",
            "проценты по кредиту",
            "начисленные проценты",
            "уплаченные проценты",
            "interest expense",
            "interest paid",
            "обслуживание долга проценты",
            "проценты",
            "interest",
            # «Оплата процентов» (компания) не содержит слова «проценты»:
            # реальная строка процентов не находилась, роль уходила на
            # «Проценты по банковской гарантии».
            "оплата процентов",
            "выплата процентов",
            "уплата процентов",
            "процентов по кредит",
            "процентов к уплате",
        ),
        (
            "ставка",
            "rate",
            "покрытие",
            "coverage",
            "полученные",
            "received",
            "к получению",
            "доход",
            "гаранти",
            "guarantee",
            "аккредитив",
        ),
        ("FLOW",),
        MONEY,
    ),
    # «Налоги» без уточнения - все налоги (компания: «Движение денежных средств
    # Налоги» получало 185 баллов как налог на прибыль): слабое слово.
    RoleSpec(
        "TAX",
        "Налог на прибыль",
        ("налог на прибыль", "income tax", "налог прибыль", "profit tax"),
        # «Налоги к возмещению» (компания, баланс) - требование к бюджету.
        ("ндс", "vat", "имуществ", "ставка", "rate", "%", "ebitda", "возмещ"),
        ("FLOW",),
        MONEY,
        weak=("налоги",),
    ),
    RoleSpec(
        "NET_INCOME",
        "Чистая прибыль",
        ("чистая прибыль", "net income", "net profit", "чистый убыток", "прибыль за период"),
        # «Прибыль до налогообложения» (книга) - не чистая прибыль.
        ("маржа", "margin", "%", "нераспредел", "накоплен", "до налог", "before tax"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "CFO",
        "Операционный денежный поток",
        (
            "денежный поток от операционной",
            "операционный денежный поток",
            "cfo",
            "cash flow from operations",
            "operating cash flow",
            "net cash from operating",
            "cash flow from operating",
            "cash flows from operating",
            "cf from operations",
            "чдп от операционной",
            "поток от операционной деятельности",
        ),
        ("инвестиц", "финанс", "investing", "financing"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "FCF",
        "Свободный денежный поток",
        (
            "свободный денежный поток",
            "fcf",
            "free cash flow",
            "денежный поток до финансирования",
            "cash flow before financing",
            "чдп до финансирования",
        ),
        (),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    # Голое "остаток на начало/конец" в словарь не входит: на листе долга это
    # остаток долга. Контекст листа - отдельный сигнал (sheet_yes/sheet_no).
    RoleSpec(
        "CASH_EOP",
        "Денежные средства на конец периода",
        (
            "денежные средства на конец",
            "остаток денежных средств на конец",
            "дс на конец",
            "сальдо д.с. на конец",
            "сальдо дс на конец",
            "cash eop",
            "cash, eop",
            "cash, end",
            "cash at end",
            "closing cash",
            "ending cash",
            "денежные средства и эквиваленты",
            # «Остаток д/с на конец периода» (компания) уходил в долг.
            "д/с на конец",
            "д.с. на конец",
        ),
        # «ЗАЙМЫ НА КОНЕЦ ПЕРИОДА» (21.10, F08/F14 «минимальный остаток ДС» по
        # строке долга) проходила по слабому «на конец» и в деньги, и в долг.
        ("долг", "debt", "кредит", "займ", "заем", "эскроу", *_FIXED_ASSETS, *_FX),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        sheet_yes=("оддс", "cf", "cash", "дс", "денеж"),
        sheet_no=("debt", "долг", "кредит"),
        weak=("остаток на конец", "сальдо на конец", "на конец", "closing balance"),
    ),
    RoleSpec(
        "CASH_BOP",
        "Денежные средства на начало периода",
        (
            "денежные средства на начало",
            "остаток денежных средств на начало",
            "дс на начало",
            "сальдо д.с. на начало",
            "сальдо дс на начало",
            "cash bop",
            "cash, beginning",
            "cash, opening",
            "cash at beginning",
            "opening cash",
            "beginning cash",
            # «Д.С. на начало» (компания), «Остаток д/с на начало периода» (компания).
            "д/с на начало",
            "д.с. на начало",
        ),
        ("долг", "debt", "кредит", "займ", "заем", "эскроу", *_FIXED_ASSETS, *_FX),
        ("BOP",),
        MONEY,
        sheet_yes=("оддс", "cf", "cash", "дс", "денеж"),
        sheet_no=("debt", "долг", "кредит"),
        weak=("остаток на начало", "сальдо на начало", "на начало", "opening balance"),
    ),
    RoleSpec(
        "DEBT_EOP",
        "Долг на конец периода",
        # ОСЗ - «остаток ссудной задолженности»: так называется тело кредита в
        # графиках банков (компания: «Кредит компании ... ОСЗ на конец периода»). Без
        # этого роль доставалась нулевой строке «Долг», и весь долговой блок
        # (F06, F09, I09, I10) выходил пустым.
        (
            "долг на конец",
            "задолженность на конец",
            "остаток долга",
            "основной долг на конец",
            "debt eop",
            "debt, eop",
            "кредит на конец",
            "тело кредита на конец",
            "осз на конец",
            "ссудной задолженности на конец",
            "остаток ссудной задолженности",
            "займы на конец",
            "займ на конец",
            "заем на конец",
        ),
        (
            "чистый",
            "net",
            "дебитор",
            "кредитор",
            "ставка",
            "процент",
            "interest",
            "денежн",
            "cash",
            "эскроу",
            "налог",
            "tax",
            "актив",
            "asset",
            "оборотн",
            "working capital",
            *_CASH_ABBR,
            *_FIXED_ASSETS,
            *_FX,
        ),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        sheet_yes=_DEBT_SHEETS,
        weak=("остаток на конец", "задолженность на конец", "на конец", "осз", "closing balance"),
    ),
    RoleSpec(
        "DEBT_BOP",
        "Долг на начало периода",
        (
            "долг на начало",
            "задолженность на начало",
            "основной долг на начало",
            "debt bop",
            "кредит на начало",
            "тело кредита на начало",
            "осз на начало",
            "ссудной задолженности на начало",
            "займы на начало",
            "займ на начало",
            "заем на начало",
        ),
        # "Остаток задолженности по начисленным процентам на начало" - это
        # не тело долга: подставив его в I09, получаем ложный разрыв переноса.
        # "Отложенные налоговые активы на начало 2018" - тоже не долг.
        (
            "чистый",
            "net",
            "дебитор",
            "кредитор",
            "ставка",
            "процент",
            "interest",
            "денежн",
            "cash",
            "эскроу",
            "налог",
            "tax",
            "актив",
            "asset",
            "оборотн",
            "working capital",
            *_CASH_ABBR,
            *_FIXED_ASSETS,
            *_FX,
        ),
        ("BOP",),
        MONEY,
        sheet_yes=_DEBT_SHEETS,
        weak=("остаток на начало", "задолженность на начало", "на начало", "opening balance"),
    ),
    RoleSpec(
        "DEBT_DRAW",
        "Выборка кредита",
        (
            "выборка",
            "получение кредита",
            "привлечение долга",
            "привлечение кредита",
            "drawdown",
            "выдача кредита",
            "транш",
            "поступление кредита",
        ),
        ("погашен", "repay", "ставка"),
        ("FLOW",),
        MONEY,
        sheet_yes=_DEBT_SHEETS,
        weak=("привлечение", "выдача", "получение", "поступление"),
    ),
    RoleSpec(
        "DEBT_REPAY",
        "Погашение долга",
        (
            "погашение долга",
            "погашение кредита",
            "погашение тела",
            "гашение",
            "repayment",
            "debt repayment",
            "амортизация долга",
            "амортизация кредита",
            "возврат кредита",
        ),
        ("процент", "interest", "ставка", "rate"),
        ("FLOW",),
        MONEY,
        sheet_yes=_DEBT_SHEETS,
        weak=("погашение", "возврат", "выплата основного долга"),
    ),
    # Ставка, по которой РЕАЛЬНО начисляются проценты. В проектном финансировании
    # по 214-ФЗ базовая ставка (компания: 20.7%) снижается до долей процента на
    # покрытую эскроу часть долга, и начисление идёт по «средневзвешенной»:
    # сравнение процентов с базовой давало ложное «I10 НАРУШЕНО: занижены в 50 раз».
    # Ключевая ставка ЦБ и спред к ней - параметры формулы, а не ставка кредита.
    RoleSpec(
        "INTEREST_RATE",
        "Процентная ставка",
        (
            "процентная ставка",
            "ставка по кредит",
            "ставка привлечения",
            "interest rate",
            "ставка финансирования",
            "средневзвешенная ставка",
            "эффективная ставка",
            "ставка по долгу",
            "effective rate",
            "weighted average rate",
        ),
        ("ключев", "кс цб", "спред", "spread", "key rate", "ставка дисконт", "налог", "амортизац"),
        ("RATE",),
        RATIO,
    ),
    RoleSpec(
        "DIVIDENDS",
        "Дивиденды",
        ("дивиденд", "dividend", "распределение прибыли"),
        # Роль - выплата акционерам (I02: НП = НП пред. + ЧП - дивиденды);
        # "Дивиденды от других компаний" - доход, а не распределение.
        (
            "ставка",
            "%",
            "payout",
            "полученн",
            "к получению",
            "от других",
            "от дочерн",
            "от участия",
            "received",
        ),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "EQUITY",
        "Собственный капитал",
        ("собственный капитал", "итого капитал", "капитал и резервы", "equity"),
        # «Капитальные затраты» (компания), «Платежи по капитальным вложениям»
        # (компания), «Изменение оборотного капитала» (компания) - не капитал.
        # «Индекс инвестиций в основной капитал (накопленный)» (компания) - не капитал.
        # Уставный капитал и прочие статьи - части капитала, а не итог: I01
        # сверял активы с «УСТАВНЫЙ КАПИТАЛ» + «ПРОЧИЕ Д. ПАССИВЫ» (21.10,
        # ложный «баланс не сходится» на 98% активов).
        (
            "оборотн",
            "working capital",
            "nwc",
            "чок",
            "заемн",
            "капитальн",
            "изменение",
            "индекс",
            "инвестиц",
            "основной капитал",
            "уставн",
            "share capital",
            # «Итого капитал и долги» - итог всей правой части, а не капитал.
            "долг",
            "обязательств",
            "liabilit",
            "debt",
            *_BALANCE_PARTS,
        ),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        aggregate=True,
        sheet_yes=("баланс", "balance", "bs", "капитал"),
        sheet_no=_NOT_BALANCE_SHEETS,
        weak=("капитал",),
    ),
    RoleSpec(
        "RETAINED_EARNINGS",
        "Нераспределённая прибыль",
        (
            "нераспределенная прибыль",
            "накопленная прибыль",
            "retained earnings",
            "нераспределенный убыток",
        ),
        (),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        sheet_yes=("баланс", "balance", "bs", "капитал"),
        weak=("нераспределенная", "накопленная"),
    ),
    RoleSpec(
        "ASSETS",
        "Итого активы",
        (
            "итого активы",
            "всего активы",
            "баланс актив",
            "total assets",
            "активы итого",
            "валюта баланса",
            "итого актив",
            "всего актив",
            "актив баланса",
        ),
        # «Итого текущих активов» (книга) - не итог актива: «текущие»
        # не ловило родительный падеж, и I01 сверял оборотные активы с
        # текущими обязательствами - ложный [Критический]. «Налоговые
        # активы» (книга) проходили по голому «актив».
        (
            "оборотн",
            "внеоборотн",
            "текущ",
            "current",
            "краткосрочн",
            "долгосрочн",
            "налог",
            "отложен",
            "deferred",
            "tax",
            *_BALANCE_PARTS,
        ),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        aggregate=True,
        sheet_yes=("баланс", "balance", "bs"),
        sheet_no=_NOT_BALANCE_SHEETS,
        weak=("актив", "активы"),
    ),
    RoleSpec(
        "LIABILITIES",
        "Итого обязательства",
        (
            "итого обязательства",
            "всего обязательства",
            "total liabilities",
            "обязательства итого",
            "итого пассив",
            "баланс пассив",
            "всего пассив",
            "пассив баланса",
            # Подпись называет обе стороны - это общий итог правой части.
            "капитал и долг",
            "капитал и обязательств",
            "обязательства и капитал",
            "equity and liabilities",
            "liabilities and equity",
        ),
        (
            "долгосрочн",
            "краткосрочн",
            "текущ",
            "current",
            "налог",
            "отложен",
            "deferred",
            "tax",
            *_BALANCE_PARTS,
        ),
        ("EOP", "BALANCE", "CUMULATIVE"),
        MONEY,
        aggregate=True,
        sheet_yes=("баланс", "balance", "bs"),
        sheet_no=_NOT_BALANCE_SHEETS,
        weak=("пассив", "пассивы"),
    ),
    RoleSpec(
        "CAPEX",
        "Капитальные затраты",
        (
            "капитальные затраты",
            "капитальные вложения",
            "капвложения",
            "capex",
            "инвестиционные затраты",
            "инвестиции в основные средства",
        ),
        ("доля", "%", "per ", "амортизац"),
        ("FLOW",),
        MONEY,
        aggregate=True,
    ),
    RoleSpec(
        "AR",
        "Дебиторская задолженность",
        ("дебиторская задолженность", "дебиторка", "accounts receivable", "receivables"),
        ("получен", "received", "оборачиваем", "дней", "days"),
        ("EOP", "BALANCE"),
        MONEY,
    ),
    RoleSpec(
        "AP",
        "Кредиторская задолженность",
        ("кредиторская задолженность", "кредиторка", "accounts payable", "payables"),
        ("оборачиваем", "дней", "days"),
        ("EOP", "BALANCE"),
        MONEY,
    ),
    RoleSpec(
        "INVENTORY",
        "Запасы",
        ("запасы", "inventory", "inventories", "товарные запасы"),
        ("оборачиваем", "дней", "days"),
        ("EOP", "BALANCE"),
        MONEY,
    ),
    RoleSpec(
        "NWC",
        "Оборотный капитал",
        ("оборотный капитал", "working capital", "nwc", "чок"),
        ("изменение", "change", "дельта"),
        ("EOP", "BALANCE"),
        MONEY,
    ),
    RoleSpec(
        "NWC_CHANGE",
        "Изменение оборотного капитала",
        (
            "изменение оборотного капитала",
            "изменение чок",
            "change in working capital",
            "изменение дебиторской",
            "изменение кредиторской",
            "изменение запасов",
        ),
        (),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "NET_DEBT",
        "Чистый долг",
        ("чистый долг", "net debt"),
        ("/", "ebitda", "ratio", "коэффициент"),
        ("EOP", "BALANCE"),
        MONEY,
    ),
    RoleSpec(
        "CFADS",
        "CFADS",
        ("cfads", "cash flow available for debt service", "денежный поток для обслуживания долга"),
        (),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "DEBT_SERVICE",
        "Обслуживание долга",
        ("обслуживание долга", "debt service"),
        ("coverage", "покрыти", "cfads", "cash flow"),
        ("FLOW",),
        MONEY,
    ),
    RoleSpec(
        "DSCR",
        "DSCR",
        (
            "dscr",
            "коэффициент покрытия обслуживания долга",
            "покрытие обслуживания долга",
            "debt service coverage",
        ),
        ("мин", "min", "порог", "ковенант", "threshold"),
        ("RATE",),
        RATIO,
    ),
    # «LTM EBITDA/Interest» (компания) - ICR модели; без него сервис считал ICR
    # сам по месяцам и выдавал провал декабря за минимум покрытия.
    RoleSpec(
        "ICR",
        "ICR",
        (
            "icr",
            "iscr",
            "коэффициент покрытия процентов",
            "interest coverage",
            "interest cover",
            "ebitda/interest",
            "ebitda / interest",
            "ebitda/проценты",
            "ebitda / проценты",
            "покрытие процентов",
        ),
        ("мин", "min", "порог", "ковенант", "threshold"),
        ("RATE",),
        RATIO,
    ),
    RoleSpec(
        "LLCR",
        "LLCR",
        ("llcr", "loan life coverage"),
        ("мин", "min", "порог", "ковенант"),
        ("RATE",),
        RATIO,
    ),
    RoleSpec(
        "PLCR",
        "PLCR",
        ("plcr", "project life coverage"),
        ("мин", "min", "порог", "ковенант"),
        ("RATE",),
        RATIO,
    ),
)

ROLE_BY_CODE = {spec.code: spec for spec in ROLES}

# ---------------------------------------------------------------------------
# Сигналы
# ---------------------------------------------------------------------------

@dataclass
class RoleMatch:
    role: str
    key: str
    score: float
    confidence: str
    signals: list = field(default_factory=list)
    rec: dict = field(default=None, repr=False)   # запись индекса показателя
    source: str = "code"                          # code | llm - кто локализовал строку
    # Роль досталась одному из нескольких равных кредитов: сколько их и строка,
    # которая их складывает (если есть). Нужно долговой нагрузке F06/F14.
    tranches: int = 0
    total_key: str = ""
    total_rec: dict = field(default=None, repr=False)

    @property
    def evidence(self):
        return "; ".join(self.signals)

_MONEY_UNIT_RE = re.compile(r"руб|млн|тыс|млрд|usd|eur|\$|₽", re.I)
_RATIO_UNIT_RE = re.compile(r"^\s*(%|x|х|раз|доля)\s*$", re.I)
_SUM_RE = re.compile(r"\b(?:SUM|СУММ)\s*\(", re.I)

@lru_cache(maxsize=100_000)
def _norm(text):
    """Подписи нормализуются повторно: одна и та же строка сверяется с каждой из
    35 ролей, а имена листов - с каждым кандидатом. Кэш снимает этот повтор."""
    return re.sub(r"\s+", " ", str(text or "")).strip().lower().replace("ё", "е")

def _word_start(sheet_low, word):
    """Слово с начала слова имени листа: «cf» в «cash cf», но не в «bs_pl_dcf»."""
    return re.search(rf"(?<![a-zа-я]){re.escape(word)}", sheet_low) is not None

def _sheet_contradicts(spec, sheet_low):
    """Имя листа противоречит роли (sheet_no). Для итогов баланса слово ищется с
    начала слова, а сводный лист отчётности с признаком баланса не противоречит:
    шаблон компания «BS_PL_DCF» по «cf» внутри «dcf» терял итоги актива, пассива и
    капитала, и I01 не проверялся."""
    if not spec.sheet_no:
        return False
    if spec.sheet_no is _NOT_BALANCE_SHEETS:
        if any(_word_start(sheet_low, w) for w in _BALANCE_SHEET_WORDS):
            return False
        return any(_word_start(sheet_low, w) for w in spec.sheet_no)
    return any(w in sheet_low for w in spec.sheet_no)

@cache
def _spec_phrases(spec):
    """Нормализованный словарь роли. Слова каталога - константы, а нормализовать
    их на каждую строку модели значит гонять регулярку миллионы раз: на книге в
    1300 показателей x 35 ролей это была половина времени резолвера."""
    return (tuple(_norm(x) for x in spec.exclude),
            tuple((p, ph) for ph in spec.include for p in [_norm(ph)] if p),
            tuple((p, ph) for ph in spec.weak for p in [_norm(ph)] if p))

def _lexical_score(label, spec):
    low = _norm(label)
    if not low:
        return 0, None
    if spec.code == "REVENUE" and any(
        _norm(cost) in low for cost in ROLE_BY_CODE["COGS"].include
    ):
        return -1000, None
    exclude, include, weak = _spec_phrases(spec)
    if any(x in low for x in exclude):
        return -1000, None
    best, hit = 0, None
    for p, phrase in include:
        if low == p:
            score = 100
        elif low.startswith(p) or low.endswith(p):
            score = 60
        elif p in low:
            score = 35
        else:
            continue
        if score > best:
            best, hit = score, phrase
    if not best:
        # Короткие неоднозначные подписи («Капитал», «Привлечение», «Остаток на
        # конец»). Балла недостаточно, чтобы определить роль: он должен быть
        # поддержан семантикой, единицами, листом или формулой - иначе кандидат
        # уходит на подтверждение LLM, а не принимается молча.
        for p, phrase in weak:
            score = (
                45
                if low == p
                else 35
                if low.startswith(p) or low.endswith(p)
                else 30
                if p in low
                else 0
            )
            if score > best:
                best, hit = score, phrase
    if best:
        # Длинная описательная подпись хуже короткой отчётной строки.
        best -= min(20, max(0, len(low) - 45) // 6)

    return best, hit

def _unit_kind(unit):
    if _RATIO_UNIT_RE.match(unit or ""):
        return RATIO
    if _MONEY_UNIT_RE.search(unit or ""):
        return MONEY

    return ANY

def _row_formulas(model, rec, limit=3):
    """Примеры формул строки: (адрес_ячейки, формула, столбец)."""
    sh = model.by_name.get(rec["sheet"])
    if sh is None or rec.get("row") is None:
        return []
    out = []
    for _per, (r, col) in list(rec.get("cells", {}).items())[:limit] if rec.get("cells") else []:
        f = sh.formula(r, col)
        if f:
            out.append((r, col, f))

    return out

def _refs(model, sheet, formula):
    """Ссылки формулы прямоугольниками, с кэшем на (лист, формула).

    _roll_forward_partner перебирает строки x периоды и разбирает одни и те же
    формулы заново: на реальной книге это 800 тыс. вызовов parse_ranges и
    8 млн разборов ссылок - больше 100 с на шаге 03. Разбор зависит только от
    текста формулы и листа, поэтому результат переиспользуется."""
    cache = getattr(model, "_refs_cache", None)
    if cache is None:
        cache = model._refs_cache = {}
    key = (sheet, formula)
    hit = cache.get(key)
    if hit is None:
        hit = tuple(parse_ranges(formula, sheet, None, model.sheetnames, model.names_for(sheet)))
        if len(cache) < _REFS_CACHE_MAX:
            cache[key] = hit

    return hit

# Потолок кэша: на книге с десятками тысяч уникальных формул словарь не должен
# съедать память - после лимита работаем без кэша, как раньше.
_REFS_CACHE_MAX = 200000

def _is_block_total(model, rec, cells):
    """Строка - итог раздела: формула суммирует строки НАД собой в том же столбце."""
    for r, col, f in cells:
        if not _SUM_RE.search(f):
            continue
        for s, r1, c1, r2, c2 in _refs(model, rec["sheet"], f):
            if s == rec["sheet"] and c1 == c2 == col and r2 < r and r2 - r1 >= 1:
                return True

    return False

# Деление на ячейку: «=SUM(NH53:NH54)/NH74». Делитель в скобках или функцией
# не разбирается - такая строка отношением не считается.
_DIVISOR_RE = re.compile(
    r"/\s*(?:(?:'([^']+)'|([A-Za-zА-Яа-яЁё_][\w.]*))!)?\$?([A-Z]{1,3})\$?(\d+)(?![\w(:!])"
)
# Хвост после делителя, при котором результат - всё ещё отношение: ничего,
# закрывающие скобки, второй аргумент IFERROR/ROUND, «-1» (темп роста) и «*100»
# (процент): «=A/B*100», «=(A/B-1)*100», «=IFERROR(A/B-1,0)».
_RATIO_TAIL_RE = re.compile(r"^\s*(?:-\s*1(?![\d.]))?\s*(?:,\s*-?[\d.]+\s*)?\)*\s*"
                            r"(?:\*\s*100(?![\d.])\s*\)*)?\s*$")
_MONEY_SEMANTICS = ("FLOW", "EOP", "BOP", "BALANCE", "CUMULATIVE")
# Делитель неизвестной семантики - денежный ряд, если его типичное значение не
# меньше этого (численность, курс, индекс - меньше).
RATIO_DIVISOR_MIN = 1000.0
def _ratio_divisor(model, rec, cells, ctx):
    """Ключ ряда-делителя, если КАЖДАЯ из взятых формул строки делит на денежный
    ряд: строка - отношение (компания: «=SUM(NH53:NH54)/NH74» стала EBITDA и дала
    ложный [Критический]). Деление на константу пересчёта (/1000, /12, /1.2), на
    курс, цену или ставку - не отношение: это та же величина в других единицах."""
    if not cells or model is None:
        return None
    by_row = ctx.get("by_row") or {}
    found = None
    for _r, _c, f in cells:
        hit = None
        for m in _DIVISOR_RE.finditer(f):
            # Деление - последнее действие формулы: «=A/B», «=(A-B)/C»,
            # «=IFERROR(A/B,0)». В «=A/B*C» (распределение суммы по доле, книга:
            # амортизация) результат снова деньги, это не отношение.
            if not _RATIO_TAIL_RE.match(f[m.end():]):
                continue
            sheet = m.group(1) or m.group(2) or rec["sheet"]
            pair = by_row.get(sheet, {}).get(int(m.group(4)))
            if pair is None:
                continue
            key, drec = pair
            low = _norm(key)
            if any(w in low for w in _FX) or "курс" in low or drec.get("time_semantics") == "RATE":
                continue
            if _unit_kind(drec.get("units")) == RATIO:
                continue
            if drec.get("time_semantics") not in _MONEY_SEMANTICS:
                vals = sorted(abs(v[0]) for v in (drec.get("vals") or {}).values()
                              if isinstance(v[0], (int, float)))
                if not vals or vals[len(vals) // 2] < RATIO_DIVISOR_MIN:
                    continue
            hit = key
            break
        if hit is None:
            return None
        found = found or hit

    return found

def _rate_times_base(model, rec, cells, semantics_by_row):
    """Формула вида "ставка x остаток": признак процентных расходов."""
    if not any("*" in f for _r, _c, f in cells):
        return False
    for _r, _c, f in cells:
        if "*" not in f:
            continue
        kinds = set()
        for s, r1, _c1, r2, _c2 in _refs(model, rec["sheet"], f):
            for row in range(r1, min(r2, r1 + 50) + 1):
                kinds.add(semantics_by_row.get((s, row)))
        if "RATE" in kinds and kinds & {"EOP", "BOP", "BALANCE"}:
            return True

    return False

_BALANCE_WORD_RE = re.compile(r"остат|сальдо|на начало|на конец|осз|balance|opening|closing", re.I)

def _roll_forward_partner(model, rec, ctx):
    """(строка, это строка остатка?) - строка, формулы которой в периоде N+1
    ссылаются на значение этой строки в периоде N, или None.

    Самый надёжный признак остатка, не зависящий от подписи: остаток на начало
    N+1 = остаток на конец N. Но и без строки «на начало» (долг «лесенкой»:
    конец = прошлый конец + выборка - погашение) на прошлый остаток ссылаются
    проценты, ISCR, средний долг - это тоже признак остатка. Первой берётся
    строка остатка; другая строка - только для текста основания: «связан
    переносом остатка со строкой ISCR» вводил в заблуждение, а без этого
    признака остатки теряли роль (компания)."""
    sh = model.by_name.get(rec["sheet"])
    if sh is None or rec.get("row") is None:
        return None
    cols = sorted({col for _per, (_r, col) in (rec.get("cells") or {}).items()})
    row = rec["row"]
    rows = ctx["by_row"].get(rec["sheet"], {})
    single, multi = _sheet_refs(model, rec["sheet"], rows, ctx.setdefault("refs_by_sheet", {}))
    hits = Counter()
    for prev_col, col in zip(cols, cols[1:], strict=False):
        found = set(single.get((row, prev_col, col), ()))
        found.update(o for o, r1, c1, r2, c2 in multi.get(col, ())
                     if r1 <= row <= r2 and c1 <= prev_col <= c2)
        hits.update(found)
    linked = [
        other for other_row, other in rows.items() if other_row != row and hits[other_row] >= 2
    ]
    for other in linked:
        if (other[1].get("time_semantics") in ("BOP", "EOP")
                or _BALANCE_WORD_RE.search(_label_of(other[0]))):
            return other, True

    return (linked[0], False) if linked else None

def _sheet_refs(model, sheet, rows, cache):
    """Ссылки формул строк индекса листа, один раз на лист: single[(строка,
    столбец ссылки, столбец формулы)] -> строки, где формула ссылается на эту
    ячейку; multi[столбец формулы] -> ссылки-диапазоны.

    Раньше для каждого кандидата в остатки перебирались все строки листа и
    каждая пара столбцов с поиском формулы - на широкой помесячной оси и
    сотнях строк это была заметная часть шага 04."""
    if sheet in cache:
        return cache[sheet]
    sh = model.by_name.get(sheet)
    single, multi = defaultdict(list), defaultdict(list)
    if sh is not None:
        for r, c, f, _v in sh.cells:
            if not f or r not in rows:
                continue
            for s, r1, c1, r2, c2 in _refs(model, sheet, f):
                if s != sheet:
                    continue
                if r1 == r2 and c1 == c2:
                    single[(r1, c1, c)].append(r)
                else:
                    multi[c].append((r, r1, c1, r2, c2))
    cache[sheet] = (single, multi)

    return cache[sheet]

# ---------------------------------------------------------------------------
# Разбор
# ---------------------------------------------------------------------------

def _semantics_by_row(idx):
    out = {}
    for rec in idx.values():
        if rec.get("row") is not None:
            out[(rec["sheet"], rec["row"])] = rec.get("time_semantics")

    return out

def _index_by_row(idx):
    out = defaultdict(dict)
    for key, rec in idx.items():
        if rec.get("row") is not None:
            out[rec["sheet"]].setdefault(rec["row"], (key, rec))

    return {sheet: {row: pair for row, pair in rows.items()} for sheet, rows in out.items()}

_DEDUP_SUFFIX_RE = re.compile(r"(?:\s*\[(?:табл|стр|стб)\.\d+\])+\s*$")

def _label_of(key):
    """Подпись строки из ключа индекса - без листа и без служебных суффиксов
    " [табл.N]"/" [стр.R]", которыми индекс различает одноимённые строки.
    С суффиксом точное совпадение "EBITDA" превращалось в "начинается с"
    (100 -> 60 баллов): стоило подписи повториться на листе второй раз, роль
    терялась у обеих строк."""
    label = key.split("!", 1)[1] if "!" in key else key
    return _DEDUP_SUFFIX_RE.sub("", label)

def _names_other_role(label, spec):
    """Подпись к роли spec не подходит, но уверенно называет другую роль."""
    return _lexical_score(label, spec)[0] <= 0 and any(
        o.code != spec.code and _lexical_score(label, o)[0] >= OTHER_ROLE_SCORE for o in ROLES)

# Ставка в названии статьи («Income tax 25%») не делает строку долей.
_RATE_NOTE = re.compile(r"\s*\b\d+(?:[.,]\d+)?\s*%")
_INCLUDED = re.compile(
    r"\((?:включая|с уч[её]том|без уч[её]та|in?cl(?:\.|uding)?|excl(?:\.|uding)?)\b[^()]*\)",
    re.I,
)


def _candidate(model, key, rec, spec, ctx):
    label = _label_of(key)
    # «CFADS (включая остаток денег на начало)» - это CFADS, а не остаток денег.
    text = _INCLUDED.sub("", label)
    if not rec.get("percent"):
        text = _RATE_NOTE.sub("", text)
    lex, hit = _lexical_score(text, spec)
    if lex <= 0:
        return None
    # Роль совпала только по разделу, а сама строка - другая статья: компания,
    # «CF from Operations IaaS CAPEX» (раздел + строка) стала CFO, и вердикт
    # сравнивал «операционный поток» с CAPEX. «Операционная деятельность Итого»
    # при этом остаётся кандидатом: «Итого» другую роль не называет.
    primary = rec.get("primary")
    if primary and _norm(primary) != _norm(label) and _names_other_role(primary, spec):
        return None
    cells = _row_formulas(model, rec)
    if spec.unit_kind == MONEY and _ratio_divisor(model, rec, cells, ctx):
        return None
    signals = [f"подпись: «{hit}»"]
    score = float(lex)

    sem = rec.get("time_semantics") or "UNKNOWN"
    if spec.semantics:
        if sem in spec.semantics:
            score += 40
            signals.append(f"временная семантика {sem}")
        elif sem != "UNKNOWN":
            score -= 45
            signals.append(f"семантика {sem} не соответствует роли")

    unit_kind = _unit_kind(rec.get("units"))
    if spec.unit_kind != ANY and unit_kind != ANY:
        if unit_kind == spec.unit_kind:
            score += 15
            signals.append(f"единицы: {rec.get('units')}")
        else:
            score -= 40
            signals.append(f"единицы «{rec.get('units')}» не соответствуют роли")

    sheet_low = _norm(rec.get("sheet"))
    if spec.sheet_yes and any(w in sheet_low for w in spec.sheet_yes):
        score += 20
        signals.append(f"лист «{rec.get('sheet')}» соответствует роли")
    if _sheet_contradicts(spec, sheet_low):
        score -= 50
        signals.append(f"лист «{rec.get('sheet')}» противоречит роли")

    # «Сопр.письмо!LLCR (было)» (компания) - прежнее значение из сопроводительного
    # письма, а не расчёт модели.
    if _OLD_VALUE_RE.search(label):
        score -= 40
        signals.append("подпись - прежнее значение («было», «старый»)")
    if _NOTE_SHEET_RE.search(sheet_low):
        score -= 40
        signals.append(f"лист «{rec.get('sheet')}» - сопроводительный, не расчёт")
    if _CHART_SHEET_RE.search(sheet_low):
        score -= CHART_SHEET_PENALTY
        signals.append(f"{CHART_SHEET_SIGNAL} («{rec.get('sheet')}»)")
    # Анализ чувствительности - та же статья в стресс-сценарии (компания: ставка
    # процента с листа DSCR_Sensitivity, строка «Процентная ставка + 1%»).
    if sensitivity_row(rec.get("sheet"), label):
        score -= SENSITIVITY_PENALTY
        signals.append(SENSITIVITY_SIGNAL)

    # Скрытый лист - служебный расчёт рядом с отчётом (компания: роли уезжали
    # со «Summary» на скрытый «в компании»). Как и «Лист1», решает только ничью.
    if _hidden_sheet(model, rec.get("sheet")):
        score -= HIDDEN_SHEET_PENALTY
        signals.append(f"{HIDDEN_SHEET_SIGNAL} («{rec.get('sheet')}»)")
    if _default_sheet(model, rec.get("sheet")):
        score -= DEFAULT_SHEET_PENALTY
        signals.append(f"лист с именем по умолчанию («{rec.get('sheet')}»)")
    if spec.semantics == ("FLOW",) and _rolling_window(model, rec):
        score -= ROLLING_PENALTY
        signals.append(ROLLING_SIGNAL)

    if spec.aggregate and cells and _is_block_total(model, rec, cells):
        score += 35
        signals.append("формула суммирует строки выше (итог раздела)")
    if spec.code == "INTEREST" and cells and _rate_times_base(model, rec, cells, ctx["semantics"]):
        score += 35
        signals.append("формула вида «ставка x остаток»")
    if spec.code in ("CASH_EOP", "DEBT_EOP", "CASH_BOP", "DEBT_BOP"):
        link = _roll_forward_partner(model, rec, ctx)
        if link:
            (partner_key, _rec), balance = link
            score += 45
            signals.append(
                f"связан переносом остатка со строкой «{partner_key}»"
                if balance
                else f"на значение прошлого периода ссылается строка «{partner_key}» "
                "(признак остатка)"
            )
    if rec.get("alias_of"):
        score -= 30
        signals.append(f"строка-ссылка на строку {rec['alias_of']}")
    if spec.code == "INTEREST_RATE" and any(w in _norm(label) for w in _EFFECTIVE_RATE):
        score += 40
        signals.append("эффективная (средневзвешенная) ставка - по ней начисляются проценты")
    # Строка из одних нулей - незанятая статья или неактивный блок. Для роли
    # это худший кандидат: компания - «1!Долг» = 0 при живом «Кредит компании ... ОСЗ»,
    # компания - нулевой лизинг вместо остатка кредита; все долговые контроли
    # оказывались пустыми. Штраф не исключает строку: если других кандидатов
    # нет, нулевая роль лучше, чем никакой («дивиденды не выплачиваются»).
    vals = [v[0] for v in (rec.get("vals") or {}).values() if v[0] is not None]
    if spec.code not in ZERO_IS_FACT and vals and all(abs(v) <= EPS for v in vals):
        score -= ZERO_ROW_PENALTY
        signals.append(ZERO_ROW_SIGNAL)

    return RoleMatch(spec.code, key, score, "LOW", signals, rec)

# Формула-окно: сумма нескольких соседних периодов, кончающихся текущим
# (компания: Группа!K300 EBITDA = SUM(H282:K282, H285:K285) - сумма за 4 квартала в
# квартальной строке). Это не поток за период, и I06 сравнивал квартал с годом.
ROLLING_PENALTY = 40
ROLLING_SIGNAL = "скользящая сумма нескольких периодов, а не поток за период"
# Своё имя: одноимённый с _SUM_RE затирал шаблон итога раздела, и итоги вида
# «=B10-SUM(B14:B18)+B19» теряли 35 баллов (снимок компания: EBIT компания 135 -> 100).
_SUM_START_RE = re.compile(r"^=\s*(?:SUM|СУММ)\s*\(", re.I)

def _rolling_width(model, rec, sample=3):
    """Ширина окна скользящей суммы в столбцах или 0: последние формулы строки -
    суммы по горизонтальным диапазонам, каждый из которых кончается в столбце
    самой ячейки, и хотя бы один шире одного столбца. компания: Группа!K300 =
    SUM(H282:K282, H285:K285) - окно 4 (год по кварталам)."""
    sh = model.by_name.get(rec.get("sheet")) if getattr(model, "by_name", None) else None
    cells = list((rec.get("cells") or {}).values())[-sample:]
    if sh is None or not cells:
        return 0
    width = 0
    for r, col in cells:
        f = sh.formula(r, col)
        if not f or not _SUM_START_RE.match(f):
            return 0
        rects = _refs(model, rec["sheet"], f)
        if not rects:
            return 0
        for s, r1, c1, r2, c2 in rects:
            if s != rec["sheet"] or r1 != r2 or c2 != col:
                return 0
            width = max(width, c2 - c1 + 1)
    return width if width > 1 else 0

def _rolling_window(model, rec, sample=3):
    return _rolling_width(model, rec, sample) > 0

def rolling_widths(model, rec):
    """{период: ширина окна скользящей суммы в его ячейке}; 0 - не скользящая
    сумма. В начале ряда окно короче года (SUM(E:E), SUM(E:F)...), и долг /
    EBITDA там завышался в разы: «максимум 10x» при 2.5x в остальных периодах."""
    sh = model.by_name.get(rec.get("sheet")) if getattr(model, "by_name", None) else None
    out = {}
    for p, (r, col) in (rec.get("cells") or {}).items():
        f = sh.formula(r, col) if sh is not None else None
        width = 0
        if f and _SUM_START_RE.match(str(f)):
            rects = _refs(model, rec["sheet"], f) or []
            if rects and all(
                s == rec["sheet"] and r1 == r2 and c2 == col for s, r1, c1, r2, c2 in rects
            ):
                width = max(c2 - c1 + 1 for _s, _r1, c1, _r2, c2 in rects)
        out[p] = width
    return out

# «Лист1», «Sheet2» - черновик рядом с отчётными листами (компания: выручка
# «Лист1» и «Модель стр 1» с равными баллами, выигрывал алфавит). Штраф - только
# если в книге есть листы с осмысленными именами: в модели из одного «Лист1»
# он ничего не решает.
DEFAULT_SHEET_PENALTY = 10
_DEFAULT_SHEET_RE = re.compile(r"^(?:лист|sheet)\s*\d+$")

HIDDEN_SHEET_PENALTY = 10
HIDDEN_SHEET_SIGNAL = "скрытый лист"

def _hidden_sheet(model, sheet):
    sh = (getattr(model, "by_name", None) or {}).get(sheet)
    return getattr(sh, "state", "visible") in ("hidden", "veryHidden")

def _default_sheet(model, sheet):
    if not sheet or not _DEFAULT_SHEET_RE.match(_norm(sheet)):
        return False
    named = getattr(model, "_named_sheets", None)
    if named is None:
        named = any(not _DEFAULT_SHEET_RE.match(_norm(s)) for s in getattr(model, "sheetnames", ()))
        try:
            model._named_sheets = named
        except AttributeError:
            pass
    return named

_EFFECTIVE_RATE = ("средневзвешенн", "эффективн", "effective", "weighted")
_OLD_VALUE_RE = re.compile(r"\((?:было|старое|прежн\w*|old|prev\w*)\)|\bбыло\b|\bстар(?:ый|ое|ая)\b"
                           r"|\bпредыдущ\w*\s+верси|\bold\b", re.I)
# Слайды презентации - пересказ модели, а не расчёт (компания: налог со «Slide4_Str»).
# Лист графиков и дашборд - копии строк расчёта для диаграмм (регресс native → FCB
# 17.10: разметка FCB читает такие листы, и выручка уходила на «Charts!4», активы и
# капитал - на «Графики!145»). «График платежей» / «График погашения» - расчёт, не
# лист диаграмм: штрафуется только имя листа целиком.
_CHART_SHEET_RE = re.compile(
    r"^(?:charts?|графики|диаграммы?|dashboards?|дашборды?)(?:\s*\d*)$", re.I
)
CHART_SHEET_PENALTY = 40
CHART_SHEET_SIGNAL = "лист графиков, а не расчёт"
_NOTE_SHEET_RE = re.compile(r"письм|сопр\.|сопроводит|коммент|заметк|readme|\bnotes?\b|инструкц"
                            r"|slide|слайд|презентац", re.I)
# Лист анализа чувствительности и подпись со сдвигом сценария («+ 1%», «-10%»,
# «+2 п.п.»). Сдвиг от базовой ставки («КС + 3%») - условие кредита, а не
# сценарий: такие подписи не штрафуются.
_SENSITIVITY_SHEET_RE = re.compile(r"sensitiv|чувствит|стресс|stress", re.I)
_SHIFT_LABEL_RE = re.compile(r"[+\-−–]\s*\d+(?:[.,]\d+)?\s*(?:%|п\.\s?п|pp\b|bps?\b|б\.\s?п)", re.I)
_BASE_RATE_RE = re.compile(
    r"\bкс\b|ключев|рефинанс|\bцб\b|key\s+rate|ruonia|mosprime|libor|sofr|euribor"
    r"|\bофз\b|инфляц|\bипц\b|\bcpi\b|\bbase\s+rate",
    re.I,
)
SENSITIVITY_PENALTY = 40
SENSITIVITY_SIGNAL = "сценарий анализа чувствительности, а не базовый расчёт"

def sensitivity_row(sheet, label):
    """Строка анализа чувствительности: лист «...Sensitivity» / «Чувствительность»
    или подпись со сдвигом сценария."""
    label = str(label or "")
    return bool(_SENSITIVITY_SHEET_RE.search(str(sheet or ""))
                or (_SHIFT_LABEL_RE.search(label) and not _BASE_RATE_RE.search(label)))

ZERO_ROW_PENALTY = 60
# Роли, у которых нулевой ряд - нормальный факт модели («дивиденды не
# выплачиваются», «выборок нет»), а не признак незанятой строки.
ZERO_IS_FACT = frozenset({"DIVIDENDS", "DEBT_DRAW", "DEBT_REPAY"})
ZERO_ROW_SIGNAL = "все значения ряда нулевые"
# Сигналы-штрафы: сами по себе не подтверждают роль (см. _confidence).
_NEGATIVE_SIGNALS = ("не соответству", "противоречит", "строка-ссылка", ZERO_ROW_SIGNAL,
                     "лист отдельной компании", "прежнее значение", "сопроводительный",
                     "скользящая сумма", "анализа чувствительности", "вписанная копия")

MIN_GAP = 15
# Совпадение оценок само по себе не означает неоднозначность: в нормальной
# модели одна и та же величина присутствует и в отчёте, и в сводном листе
# (BS_PL_DCF!Выручка и Outputs!Выручка). Сильный кандидат с точной подписью и
# структурными признаками принимается, даже если у него есть такой двойник.
STRONG_SCORE = 100

def same_quantity(a, b, min_share=0.75):
    """Два кандидата - одна и та же величина модели: ряды совпадают на общих
    периодах с точностью до единиц измерения и знака. Так отличается «выручка в
    двух отчётах» (одно и то же) от «погашение по двум разным кредитам» (разные
    строки с одинаковой подписью).

    Масштаб обязателен: амортизация в ОДДС (млн руб.) и в ОПУ (тыс. руб.) -
    одна величина, 0.06 против 60.0."""
    if a is None or b is None:
        return False
    ra, rb = a.rec or {}, b.rec or {}
    va = {p: v[0] for p, v in (ra.get("vals") or {}).items() if v[0] is not None}
    vb = {p: v[0] for p, v in (rb.get("vals") or {}).items() if v[0] is not None}
    common = set(va) & set(vb)
    if not common:
        return False
    sa, sb = unit_scale(ra.get("units")), unit_scale(rb.get("units"))
    # Процент против денег - разные величины, даже если числа совпали: 0.5%
    # и 0.5 тыс. руб. неразличимы по значению.
    if (sa == -1) != (sb == -1):
        return False
    if sa <= 0 or sb <= 0:
        sa = sb = 1.0
    # Два ряда нулей совпадают тривиально, и само по себе это не доказательство
    # тождества: нулевых строк в модели много (незанятые статьи, неактивные
    # сценарии). Но когда подписи совпадают дословно, это та же строка в двух
    # отчётах, а нули - факт модели ("дивиденды не выплачиваются"), а не повод
    # не опознать роль.
    if all(abs(va[p]) <= EPS and abs(vb[p]) <= EPS for p in common):
        return _norm(_label_of(str(a.key))) == _norm(_label_of(str(b.key)))
    same = 0
    for p in common:
        x, y = va[p] * sa, vb[p] * sb
        tol = tolerance(x, y)
        if abs(x - y) <= tol or abs(abs(x) - abs(y)) <= tol:
            same += 1

    return same >= min_share * len(common)

def _confidence(top, runner_up):
    """Уверенность в лидере роли (см. _confidence_core).

    Конкурент со штрафом (строка-ссылка, нулевой ряд, сопроводительный лист) не
    довод против кандидата без штрафа (компания: дивиденды стали спорными из-за
    строки-ссылки на 5 баллов ниже). Но если его ряд совпадает с лидером, это
    по-прежнему подтверждение «та же величина» (компания: FCF и его строка-ссылка на
    скрытом листе) - без него роль снова становилась спорной."""
    twin = None
    if runner_up is not None and _penalized(runner_up) and not _penalized(top):
        # Подтверждение - только при почти ничьей, как и до этого правила: иначе
        # слабый кандидат (40) с двойником-ссылкой (10) становился бы принятым.
        if top.score - runner_up.score < MIN_GAP and same_quantity(top, runner_up):
            twin = f"та же величина, что и «{runner_up.key}» (ряды совпадают)"
        runner_up = None
    result = _confidence_core(top, runner_up)
    if twin:
        top.signals = list(top.signals) + [twin]
        if result == "LOW":
            result = "MEDIUM"
    return result

def _confidence_core(top, runner_up):
    """HIGH/MEDIUM - код решает сам; LOW - выбор подтверждает LLM.

    Близкий конкурент делает выбор спорным ("Погашение" по двум кредитам - это
    выбор по смыслу, а не по баллам), КРОМЕ двух случаев: конкурент описывает ту
    же величину, либо совпадение сильное само по себе. Раньше любая ничья давала
    LOW, и роль не использовалась ни в одном контроле - на эталонной книге
    так терялись 10 из 13 ролей, включая выручку с идеальным совпадением."""
    # Подтверждает роль только положительный признак (семантика, единицы, лист,
    # формула итога, перенос остатка). Раньше «сильным» считался любой сигнал,
    # кроме подписи, - включая «единицы не соответствуют роли»: строка с точной
    # подписью и штрафом за единицы (100 - 40 = 60) принималась без LLM.
    strong = any(not s.startswith("подпись") and not any(n in s for n in _NEGATIVE_SIGNALS)
                 for s in top.signals)
    # Штраф без единого положительного признака - выбор делает LLM, а не код:
    # без конкурента разрыв равен всей оценке, и такая строка иначе проходила
    # как MEDIUM по одному только отсутствию соперника.
    penalized = any(any(n in s for n in _NEGATIVE_SIGNALS) for s in top.signals)
    if penalized and not strong:
        return "LOW"
    gap = top.score - (runner_up.score if runner_up else 0)
    if runner_up is not None and gap < MIN_GAP:
        twin = same_quantity(top, runner_up)
        if not (twin or (strong and top.score >= STRONG_SCORE)):
            return "LOW"
        if twin:
            top.signals = list(top.signals) + [
                f"та же величина, что и «{runner_up.key}» (ряды совпадают)"]
        return "MEDIUM"
    if top.score >= 100 and strong and gap >= 25:
        return "HIGH"
    if top.score >= 60 and (strong or gap >= 40):
        return "MEDIUM"

    return "LOW"

# Листы отчётных форм: при равных оценках кандидат отсюда предпочтительнее
# строки из приложения/графика (ОПиУ против "Capex 2024", BS_PL_DCF против свода).
_REPORT_SHEETS = ("опиу", "п&у", "p&l", "pl", "опу", "оддс", "cf", "баланс", "balance", "bs",
                  "отчет", "отчёт", "income", "cash flow", "financial")

def _sheet_rank(match, spec):
    """Насколько лист кандидата подходит роли: 2 - лист прямо указан в роли,
    1 - отчётная форма, 0 - прочее."""
    sheet = _norm((match.rec or {}).get("sheet"))
    if spec.sheet_yes and any(w in sheet for w in spec.sheet_yes):
        return 2
    if any(w in sheet for w in _REPORT_SHEETS):
        return 1

    return 0

def _structural_candidates(model, idx, spec, ctx):
    """Кандидаты БЕЗ словарного совпадения - по одной структуре: итог раздела на
    подходящем листе. Так находится "Итого" на листе баланса, которое по подписи
    не опознать. Оценка низкая: такой кандидат уходит на подтверждение LLM."""
    if not (spec.aggregate and spec.sheet_yes):
        return []
    out = []
    for key, rec in idx.items():
        if not any(w in _norm(rec.get("sheet")) for w in spec.sheet_yes):
            continue
        sem = rec.get("time_semantics") or "UNKNOWN"
        if spec.semantics and sem not in spec.semantics and sem != "UNKNOWN":
            continue
        cells = _row_formulas(model, rec)
        if not cells or not _is_block_total(model, rec, cells):
            continue
        out.append(RoleMatch(spec.code, key, 45.0, "LOW",
                             [f"итог раздела на листе «{rec.get('sheet')}» (по формуле)",
                              "словарного совпадения нет"], rec))

    return out

# Роли, которые описывают ОДИН блок модели: их строки лежат на одном листе и
# на одной оси периодов.
_ROLE_GROUPS = (
    ("DEBT_EOP", "DEBT_BOP", "DEBT_DRAW", "DEBT_REPAY"),
    ("CASH_EOP", "CASH_BOP"),
    ("ASSETS", "LIABILITIES", "EQUITY", "RETAINED_EARNINGS"),
    # компания: EBIT, амортизация и налог - с листа Model, а EBITDA - ничья D&I/Model;
    # I06 сравнивал строки разных листов.
    ("REVENUE", "EBITDA", "EBIT", "DA", "TAX", "NET_INCOME"),
)

# Для P&L опорный лист - тот, где больше всего ролей группы, и роль переносится
# только при почти ничьей: самая высокобалльная роль бывает на листе расчёта
# налога (компания: EBITDA уезжала с IS на «Taxes»), а перенос при отставании
# на 40% менял итог раздела на строку без доказательств (форма 901ф -> Cash flow).
_VOTE_GROUPS = (("REVENUE", "EBITDA", "EBIT", "DA", "TAX", "NET_INCOME"),)

def _majority_sheet(tops):
    """Лист, на котором не меньше двух ролей группы (скрытые не голосуют); при
    равенстве - лист самой высокобалльной из них; None - большинства нет."""
    votes = Counter((m.rec or {}).get("sheet") for m in tops
                    if not any(HIDDEN_SHEET_SIGNAL in s for s in m.signals))
    if not votes:
        return None
    best = max(votes.values())
    if best < 2:
        return None
    tied = {s for s, n in votes.items() if n == best}
    return max((m for m in tops if (m.rec or {}).get("sheet") in tied), key=lambda m: m.score).rec[
        "sheet"
    ]


def _penalized(match):
    return any(n in s for s in match.signals for n in _NEGATIVE_SIGNALS)

def _prefer_same_sheet(out, min_share=0.6):
    """Внутри блока роли выбираются согласованно - по листу самой уверенной из них.

    По отдельности каждая роль может определиться верно, а НАБОР ролей -
    бессмысленно: остаток долга брался с квартального листа проекта, а выборка и
    погашение - с годового графика, и у контроля I09 не оставалось ни одного
    общего периода. Кандидат с «правильного» листа поднимается наверх, если его
    оценка сопоставима с лидером; оценки при этом не подделываются."""
    for group in _ROLE_GROUPS:
        tops = [(m[0].score, m[0]) for m in (out.get(role) for role in group) if m]
        if len(tops) < 2:
            continue
        vote = group in _VOTE_GROUPS
        if vote:
            sheet = _majority_sheet([m for _s, m in tops])
        else:
            anchor = max(tops, key=lambda x: x[0])[1]
            sheet = (anchor.rec or {}).get("sheet")
        if not sheet:
            continue
        for role in group:
            matches = out.get(role) or []
            if not matches:
                continue
            if (matches[0].rec or {}).get("sheet") == sheet:
                # Уже на листе большинства, но спорен из-за ничьей с чужим листом
                # (компания: «Depreciation» Model и Russia, 100:100) - конкурент для
                # уверенности тот, что на этом же листе, как и при переносе.
                if vote and matches[0].confidence == "LOW" and not _penalized(matches[0]):
                    top = matches[0]
                    top.signals = list(top.signals) + [
                        f"тот же лист «{sheet}», что и остальные строки блока"
                    ]
                    top.confidence = _confidence(
                        top,
                        next((m for m in matches[1:] if (m.rec or {}).get("sheet") == sheet), None),
                    )
                continue
            # Сравнение через долю ломается на отрицательных оценках: при лидере
            # -10 порог 0.6*-10 = -6 пропускает -5, но отклоняет -8, то есть
            # отбирает кандидатов наоборот. Отступ считаем от модуля лидера.
            cutoff = (matches[0].score - MIN_GAP if vote
                      else matches[0].score - (1.0 - min_share) * abs(matches[0].score))
            # Строка со штрафом (скользящая сумма, нулевой ряд) на лист не
            # возвращается: штраф и увёл роль с этого листа.
            same = next((m for m in matches
                         if (m.rec or {}).get("sheet") == sheet
                         and m.score >= cutoff and not _penalized(m)), None)
            if same is None:
                continue
            rest = [m for m in matches if m is not same]
            same.signals = list(same.signals) + [
                f"тот же лист «{sheet}», что и остальные строки блока"]
            # Конкурент для оценки уверенности - другой кандидат НА ЭТОМ ЖЕ листе:
            # одноимённые строки на чужих листах как раз и разводит это правило.
            same.confidence = _confidence(
                same, next((m for m in rest if (m.rec or {}).get("sheet") == sheet), None))
            for m in rest:
                m.confidence = "LOW"
            out[role] = [same] + rest

    return out

# Доля уверенных ролей, у которых период должен встречаться, чтобы считаться
# частью основного горизонта модели.
HORIZON_SHARE = 0.3
# Насколько ряд должен покрывать ядро горизонта, чтобы считаться "своим".
HORIZON_COVER = 0.5
HORIZON_BONUS = 60.0

def model_horizon(candidates, share=HORIZON_SHARE):
    """Периоды основного горизонта модели - по консенсусу уверенных ролей.

    Абсолютные признаки тут не работают: на одной модели самый частый период -
    годовые метки листа предпосылок, а расчёт идёт поквартально; на другой самый
    длинный ряд встречается всего у десятка строк. А вот строки, которые код
    уверенно опознал как выручку, долг и денежные средства, по определению лежат
    там, где живёт модель."""
    confident = [ms[0] for ms in candidates.values()
                 if ms and ms[0].confidence in ("HIGH", "MEDIUM", CONFIRMED)]
    if len(confident) < 3:
        return frozenset()
    seen = defaultdict(int)
    for m in confident:
        for p in (m.rec or {}).get("vals") or ():
            seen[p] += 1
    threshold = max(2, int(share * len(confident)))

    return frozenset(p for p, n in seen.items() if n >= threshold)

def _horizon_cover(match, horizon):
    """Доля ядра горизонта, покрытая рядом кандидата."""
    if not horizon:
        return 1.0
    periods = set((match.rec or {}).get("vals") or ())

    return len(periods & horizon) / len(horizon)

def _apply_horizon(out, horizon, min_cover=HORIZON_COVER):
    """Кандидат вне горизонта модели уступает тому, кто на горизонте.

    Реальная модель содержит и прогнозный расчёт, и исторические формы
    отчётности за прошлые годы. По подписи "Income tax" на листе МСФО за
    2009-2011 выигрывает у налога в расчёте на 2016-2036, и тогда контроль
    сверяет строки, у которых нет ни одного общего периода."""
    if not horizon:
        return out
    for role, matches in out.items():
        if len(matches) < 2:
            continue
        covers = [(_horizon_cover(m, horizon), m) for m in matches]
        if covers[0][0] >= min_cover:
            continue                       # лидер и так на горизонте
        # Горизонт - довод в пользу строки, а не индульгенция: кандидат с
        # неподтверждённой семантикой не должен обгонять опознанный ряд только
        # потому, что он длиннее. Иначе роль "остаток оборотного капитала"
        # достаётся строке "Потребность в ЧОК", которая по числам равна самому
        # потоку, и контроль сверяет поток с потоком.
        # Для ролей-потоков неопознанная семантика (UNKNOWN) противоречием не
        # считается: у строк «Чистая прибыль (убыток)» и «EBITDA» слов-признаков
        # потока нет, и без этого прогнозный ОПиУ проигрывал историческому «Net
        # income» МСФО. Для ролей-остатков - нет: «Потребность в ЧОК» тоже
        # UNKNOWN, а по сути поток.
        spec = ROLE_BY_CODE[role]
        allowed = spec.semantics + (("UNKNOWN",) if set(spec.semantics) <= {"FLOW"} else ())
        eligible = [(cov, m) for cov, m in covers
                    if not spec.semantics
                    or ((m.rec or {}).get("time_semantics") or "UNKNOWN") in allowed]
        if not eligible:
            continue
        best = max(eligible, key=lambda cm: (cm[0], cm[1].score))
        if best[0] < min_cover or best[1] is matches[0]:
            continue
        # Нулевое покрытие часто означает не "другой горизонт", а другую
        # периодичность: квартальный график долга не пересекается с годовой
        # осью по меткам, хотя описывает те же годы. Поэтому горизонт не
        # перебивает существенного превосходства по существу - иначе роль
        # "долг на конец" достаётся денежным средствам с годового листа.
        if matches[0].score - best[1].score >= HORIZON_BONUS:
            continue
        winner = best[1]
        winner.score += HORIZON_BONUS
        winner.signals = list(winner.signals) + [
            f"ряд покрывает основной горизонт модели ({int(best[0] * 100)}% периодов)"]
        rest = [m for m in matches if m is not winner]
        winner.confidence = _confidence(winner, rest[0] if rest else None)
        for m in rest:
            m.confidence = "LOW"
        out[role] = [winner] + rest

    return out

def resolve_roles(model, idx, max_candidates=4, *, pool=None):
    """{роль: [кандидаты по убыванию оценки]}. Пустой список - роль не найдена."""
    ctx = {"semantics": _semantics_by_row(idx), "by_row": _index_by_row(idx)}
    groups = detect_groups(model, idx)
    _variants, copies = repeats(model, idx)
    out, full = {}, {}
    for spec in ROLES:
        found = []
        for key, rec in idx.items():
            match = _candidate(model, key, rec, spec, ctx)
            if match:
                found.append(match)
        if not found:
            found = _structural_candidates(model, idx, spec, ctx)
        _apply_group(found, groups)
        _apply_copies(found, copies, spec.code)
        # При равных оценках опорной берётся строка отчёта, а не приложения:
        # "Амортизация" в ОПУ - тот же показатель, что в графике ОС, но именно
        # ОПУ является отчётной формой. Без этого победитель определялся
        # алфавитом имени листа.
        found.sort(key=lambda m: (-m.score, -_sheet_rank(m, spec), m.key))
        _mark_tranches(model, idx, found, spec)
        full[spec.code] = list(found)
        found = found[:max_candidates]
        for i, m in enumerate(found):
            m.confidence = (
                _confidence(m, found[1] if i == 0 and len(found) > 1 else None) if i == 0 else "LOW"
            )
        # компания: LLCR брался из «Сопр.письмо!LLCR (было)» - штраф не помогал,
        # когда другого LLCR в модели нет. Строку сопроводительного листа код не
        # принимает сам: она остаётся кандидатом на подтверждение LLM.
        if found and _NOTE_SHEET_RE.search(_norm((found[0].rec or {}).get("sheet"))):
            found[0].confidence = "LOW"
        # То же для строки чувствительности: если другой строки для роли нет,
        # код её сам не принимает - решает подтверждение LLM.
        if found and SENSITIVITY_SIGNAL in found[0].signals:
            found[0].confidence = "LOW"
        # И для строки листа графиков: она копия расчёта, сам расчёт - на другом листе.
        if found and any(s.startswith(CHART_SHEET_SIGNAL) for s in found[0].signals):
            found[0].confidence = "LOW"
        out[spec.code] = found

    # Горизонт считается по уже уверенным ролям, поэтому второй проход: сначала
    # узнаём, где живёт модель, затем подтягиваем туда остальные роли.
    out = _apply_horizon(out, model_horizon(out))

    out = _consistent(out)
    out = _revenue_of_gross_profit(model, out, full)

    out = _weak_balance_is_doubtful(_weak_tax_is_doubtful(_prefer_same_loan(out)))
    if pool is not None:
        for role, matches in full.items():
            first = out[role]
            seen = {m.key for m in first}
            pool[role] = first + [m for m in matches if m.key not in seen]
    return out

GP_REVENUE_SIGNAL = "из этой строки модель считает валовую прибыль («{gp}»)"

def _revenue_of_gross_profit(model, out, full):
    """Выручка - та строка, из которой формула валовой прибыли её вычитает.

    Книга: четыре «Выручки» по 140 баллов (листы компаний), выбрана первая -
    с НДС, а валовая прибыль считается из строки 94 (без НДС, 135 баллов, пятая
    и в список не попадала). I05 и маржа F02 считались не от той выручки. Если
    формула валовой прибыли прямо ссылается на одного из кандидатов в выручку,
    роль переходит к нему."""
    gp = (out.get("GROSS_PROFIT") or [None])[0]
    cands = full.get("REVENUE") or []
    if gp is None or not cands or model is None or gp.confidence == "LOW":
        return out
    sheet = (gp.rec or {}).get("sheet")
    refs = set()
    for _r, col, f in _row_formulas(model, gp.rec, limit=1):
        for s, r1, c1, r2, c2 in _refs(model, sheet, f):
            if s == sheet and c1 <= col <= c2 and r2 - r1 <= 50:
                refs.update(range(r1, r2 + 1))
    hit = next(
        (m for m in cands if (m.rec or {}).get("sheet") == sheet and m.rec.get("row") in refs), None
    )
    current = (out.get("REVENUE") or [None])[0]
    if hit is None or hit is current:
        return out
    # Только в пределах листа текущей выручки: валовая прибыль, которая есть
    # лишь на листе компании, не уводит выручку группы со свода.
    if current is not None and (current.rec or {}).get("sheet") != sheet:
        return out
    rest = [m for m in out.get("REVENUE") or [] if m is not hit]
    hit.signals = list(hit.signals) + [GP_REVENUE_SIGNAL.format(gp=gp.key)]
    hit.score = max(hit.score, current.score if current else 0) + 1
    hit.confidence = "MEDIUM" if gp.confidence in ("HIGH", "MEDIUM", CONFIRMED) else "LOW"
    for m in rest:
        m.confidence = "LOW"
    out = dict(out)
    out["REVENUE"] = [hit] + rest[:3]

    return out

TRANCHE_MIN = 3
TRANCHE_SIGNAL = "один из {n} равных кредитов на листе"

def _mark_tranches(model, idx, found, spec):
    """Книга: шесть строк «Кредит на конец периода» по 135-140 баллов, итоговой
    нет, ролью «долг» стал первый кредит, и F06 считал нагрузку 0.65x против 7.64x
    в строке модели. Для I09/I10 один кредит - законная пара (свой перенос
    остатка, свои проценты), а для нагрузки нужен весь долг. Помечаем лучшего
    кандидата: сколько равных кредитов и строка, которая их складывает.

    Итог ищется так: строка с той же подписью среди равных кандидатов («=C10+C20+
    C30» итогом раздела не считается и баллов не получает); строка того же листа,
    формула которой складывает кредиты; строка любого листа, ряд которой равен их
    сумме (шаблон компания: три кредита на Debt, сумма - в Outputs и в балансе). Если
    сам лидер складывает остальных, он и есть итог - не помечается."""
    if spec.code not in ("DEBT_EOP", "DEBT_BOP") or len(found) < TRANCHE_MIN or model is None:
        return
    top = found[0]
    sheet = (top.rec or {}).get("sheet")
    ties = [
        m for m in found if (m.rec or {}).get("sheet") == sheet and top.score - m.score < MIN_GAP
    ]
    distinct = [m for m in ties if m is top or not same_quantity(top, m)]
    if len(distinct) < TRANCHE_MIN:
        return
    rows = {m.rec.get("row") for m in distinct}
    if len(_rows_summed(model, sheet, top.rec, rows - {top.rec.get("row")})) >= 2:
        return
    best, best_cov = None, 1
    for m in distinct[1:]:
        cov = _rows_summed(model, sheet, m.rec, rows - {m.rec.get("row")})
        if len(cov) > best_cov:
            best, best_cov = (m.key, m.rec), len(cov)
    parts = [m for m in distinct if best is None or m.rec is not best[1]]
    if best is None:
        for key, rec in idx.items():
            if rec.get("sheet") != sheet or rec.get("row") in rows:
                continue
            cov = _rows_summed(model, sheet, rec, rows)
            if len(cov) > best_cov:
                best, best_cov = (key, rec), len(cov)
    if best is None:
        best = _sum_row_by_values(idx, parts, sheet)
    top.tranches = len(parts)
    top.signals = list(top.signals) + [TRANCHE_SIGNAL.format(n=len(parts))]
    if best is not None:
        top.total_key, top.total_rec = best

def _rows_summed(model, sheet, rec, rows):
    """Какие из строк rows (лист sheet) берёт формула строки rec."""
    cov = set()
    for _r, _c, f in _row_formulas(model, rec):
        for s, r1, _c1, r2, _c2 in _refs(model, sheet, f):
            if s == sheet:
                cov |= {r for r in rows if r1 <= r <= r2}
    return cov

TRANCHE_SUM_SHARE = 0.9
_TOTAL_SEMANTICS = ("EOP", "BOP", "BALANCE", "CUMULATIVE", "UNKNOWN")

def _sum_row_by_values(idx, parts, sheet):
    """(ключ, запись) строки индекса, ряд которой равен сумме рядов parts по
    модулю - не меньше чем в 90% из 3+ общих периодов, или None. Сумма должна
    складываться хотя бы из двух ненулевых кредитов: иначе её повторяет копия
    одного кредита. Лист кредитов и явный остаток - раньше."""
    scales = [unit_scale((m.rec or {}).get("units")) for m in parts]
    if any(s == -1 for s in scales):
        return None
    base = scales[0] if all(s == scales[0] and s > 0 for s in scales) else None
    series = [{p: v[0] for p, v in (m.rec.get("vals") or {}).items()
               if isinstance(v[0], (int, float)) and not isinstance(v[0], bool)} for m in parts]
    periods = set.intersection(*[set(s) for s in series]) if series else set()
    total = {p: sum(s[p] for s in series) for p in periods if abs(sum(s[p] for s in series)) > EPS}
    if len(total) < 3 or sum(1 for s in series if any(abs(v) > EPS for v in s.values())) < 2:
        return None
    own = {id(m.rec) for m in parts}
    best, best_rank = None, None
    for key, rec in idx.items():
        if id(rec) in own or (rec.get("time_semantics") or "UNKNOWN") not in _TOTAL_SEMANTICS:
            continue
        scale = unit_scale(rec.get("units"))
        k = scale / base if base and scale > 0 else 1.0
        pts = [(rec["vals"][p][0], t) for p, t in total.items()
               if p in (rec.get("vals") or {}) and isinstance(rec["vals"][p][0], (int, float))]
        if len(pts) < 3:
            continue
        same = sum(1 for v, t in pts if abs(abs(v * k) - abs(t)) <= tolerance(v * k, t))
        if same < TRANCHE_SUM_SHARE * len(pts):
            continue
        rank = (
            rec.get("sheet") != sheet,
            rec.get("time_semantics") not in ("EOP", "BALANCE"),
            -same,
        )
        if best_rank is None or rank < best_rank:
            best, best_rank = (key, rec), rank
    return best

def _currency(match):
    return currency_of((match.rec or {}).get("units"))

def _promote(out, role, same, note, competitor_ok):
    """Кандидат same - первым в роли role; уверенность - против ближайшего
    конкурента, для которого competitor_ok(m) истинно."""
    matches = out[role]
    rest = [m for m in matches if m is not same]
    same.signals = list(same.signals) + [note]
    same.confidence = _confidence(same, next((m for m in rest if competitor_ok(m)), None))
    for m in rest:
        m.confidence = "LOW"
    out[role] = [same] + rest

def _prefer_main_currency(out):
    """Роли - в валюте, в которой выбрано большинство ролей модели.

    компания: отчёты продублированы в USD и RUB, и роли брались вперемешку - остаток
    денег на начало в USD, на конец в RUB, EBITDA в RUB, EBIT в USD. Такие пары не
    сверяются, и I03, I06, I10 оставались непроверенными. Кандидат другой валюты
    поднимается только при почти ничьей: иначе строка в долларах со 114 баллами
    перебивала остаток долга в рублях с переносом остатка (145), и пересчёт по
    курсу давал ложный разрыв переноса."""
    tops = [ms[0] for ms in out.values() if ms and _currency(ms[0])]
    counts = Counter(_currency(m) for m in tops)
    if len(counts) < 2:
        return out
    (main, n), (_second, n2) = counts.most_common(2)
    if n == n2:
        return out
    for role, matches in out.items():
        if not matches or _currency(matches[0]) in (None, main):
            continue
        cutoff = matches[0].score - MIN_GAP
        same = next((m for m in matches if _currency(m) == main and m.score >= cutoff
                     and not _penalized(m)), None)
        if same is not None:
            _promote(out, role, same, f"в валюте большинства ролей модели ({main})",
                     lambda m: _currency(m) == main)

    return out

_CASH_DEBT = (("CASH_EOP", "DEBT_EOP"), ("CASH_BOP", "DEBT_BOP"))

# Подпись совпала со словарём роли (а не со слабым словом вроде «на конец»).
_INCLUDE_SCORE = 50

def _cash_is_not_debt(out):
    """Одна строка не бывает и деньгами, и долгом (компания: «Остаток д/с»
    выбирался в обе роли, перенос долга сверялся по деньгам). Строка остаётся у
    роли, которую подпись называет прямо, а при равных подписях - у роли с
    большей оценкой. Голая «Остаток на конец периода» с переносом остатка (компания,
    СВОД - долг) при равенстве остаётся в обеих: решить по ней нечем."""
    row = lambda m: ((m.rec or {}).get("sheet"), (m.rec or {}).get("row"))  # noqa: E731
    for cash_role, debt_role in _CASH_DEBT:
        cash, debt = out.get(cash_role) or [], out.get(debt_role) or []
        if not cash or not debt or row(debt[0]) != row(cash[0]) or row(cash[0])[1] is None:
            continue
        label = _label_of(cash[0].key)
        lex_c = _lexical_score(label, ROLE_BY_CODE[cash_role])[0] >= _INCLUDE_SCORE
        lex_d = _lexical_score(label, ROLE_BY_CODE[debt_role])[0] >= _INCLUDE_SCORE
        if lex_c != lex_d:
            loser = debt_role if lex_c else cash_role
        elif cash[0].score != debt[0].score:
            loser = debt_role if cash[0].score > debt[0].score else cash_role
        else:
            continue
        taken = row(out[loser][0])
        rest = [m for m in out[loser] if row(m) != taken]
        if rest:
            rest[0].confidence = _confidence(rest[0], rest[1] if len(rest) > 1 else None)
            for m in rest[1:]:
                m.confidence = "LOW"
        out[loser] = rest

    return out

_BALANCE_TOTALS = ("ASSETS", "LIABILITIES", "EQUITY")


def _weak_balance_is_doubtful(out):
    """Итог баланса, найденный по слову «актив», «пассив» или «капитал» внутри
    длинной подписи, - часто его часть, а не итог: I01 по такой строке давал
    «Критический» на 98% активов (21.10, «ПРОЧИЕ Д. ПАССИВЫ» с MEDIUM 75). Такую
    роль подтверждает LLM. Голая подпись «Актив», «Пассив», «Капитал» - это и есть
    итог раздела (компания, демо): она остаётся."""
    for code in _BALANCE_TOTALS:
        matches = out.get(code) or []
        if not matches or matches[0].confidence not in ("HIGH", "MEDIUM"):
            continue
        spec = ROLE_BY_CODE[code]
        label = _norm(_label_of(matches[0].key))
        bare = label.strip(" :.") in {p for p, _ph in _spec_phrases(spec)[2]}
        if not bare and _lexical_score(label, spec)[0] < _INCLUDE_SCORE:
            matches[0].confidence = "LOW"
    return out

def _weak_tax_is_doubtful(out):
    """Налог, найденный только по слову «налоги», - это все налоги, а не налог на
    прибыль (компания: «Движение денежных средств Налоги», «Итого налоги»), и
    эффективная ставка I11 по нему завышена. Такую роль подтверждает LLM."""
    matches = out.get("TAX") or []
    if (
        matches
        and _lexical_score(_label_of(matches[0].key), ROLE_BY_CODE["TAX"])[0] < _INCLUDE_SCORE
    ):
        matches[0].confidence = "LOW"
        matches[0].signals = list(matches[0].signals) + [
            "подпись называет все налоги, а не налог на прибыль - выбор подтверждает LLM"]

    return out

def _consistent(out):
    """Согласование ролей между собой. Валюта - раньше листа: правило листа
    ставит роли блока на один лист (и, значит, в одну валюту), а обратный
    порядок разводил пару «деньги на начало / на конец» по валютам (компания:
    USD и RUB, I03 не сверялся)."""
    return _cash_is_not_debt(_prefer_same_sheet(_prefer_main_currency(out)))

def _section_of(match):
    """Раздел строки из ключа: «Кредит компании (проектное финансирование)» для
    «Кредит компании (проектное финансирование) Погашение кредита». Индекс
    добавляет раздел к подписи, только если подпись на листе не уникальна."""
    rec = match.rec or {}
    label, primary = _label_of(match.key), rec.get("primary") or ""
    if primary and label.endswith(primary):
        return label[:-len(primary)].strip()
    return ""

_LOAN_FLOWS = ("DEBT_DRAW", "DEBT_REPAY", "DEBT_BOP", "INTEREST")

def _prefer_same_loan(out):
    """Выборка, погашение и начальный остаток - того же кредита, что и остаток
    на конец. компания: остаток взят по «Кредит компании (проектное
    финансирование)», а выборка и погашение - по «Бридж кредит компания» (подписи
    «... Погашение кредита» одинаковы, длинная теряла балл). Ряд бриджа нулевой,
    и F09 писал «погашений нет» при погашениях в строке 101."""
    anchor = (out.get("DEBT_EOP") or [None])[0]
    section = _section_of(anchor) if anchor else ""
    if not section:
        return out
    sheet = (anchor.rec or {}).get("sheet")
    for role in _LOAN_FLOWS:
        matches = out.get(role) or []
        if not matches or _norm(_section_of(matches[0])) == _norm(section):
            continue
        same = next((m for m in matches if (m.rec or {}).get("sheet") == sheet
                     and _norm(_section_of(m)) == _norm(section)), None)
        if same is None:
            continue
        rest = [m for m in matches if m is not same]
        same.signals = list(same.signals) + [f"тот же кредит, что и остаток долга («{section}»)"]
        same.confidence = matches[0].confidence if matches[0].confidence != "LOW" else "MEDIUM"
        for m in rest:
            m.confidence = "LOW"
        out[role] = [same] + rest

    return out

# Как штраф скрытого листа: решает только ничью с живой строкой того же блока.
COPY_PENALTY = 10
COPY_SIGNAL = "вписанная копия блока строк, формулы - в строке {row}"

def _apply_copies(found, copies, role):
    penalized = 0
    for m in found:
        if row := copies.get(((m.rec or {}).get("sheet"), (m.rec or {}).get("row"))):
            m.score -= COPY_PENALTY
            m.signals = list(m.signals) + [COPY_SIGNAL.format(row=row)]
            penalized += 1
    if penalized:
        log.info("finance role=%s step=typed_copy outcome=penalized rows=%d", role, penalized)

GROUP_ENTITY_PENALTY = 50
GROUP_CONSOLIDATED_BONUS = 25

def _apply_group(found, groups):
    """В модели группы компаний роль берётся со свода, а не с листа отдельной
    компании. компания: выручка из «Итоги», EBITDA из «Группа», DSCR из «Компания В»
    - коэффициенты между строками разных компаний («маржа 97 665%») смысла не
    имеют. Штраф не исключает компанию: если строки на своде нет, роль всё же
    найдётся, но уступит своду при сопоставимой подписи."""
    if not groups:
        return
    for m in found:
        sheet = (m.rec or {}).get("sheet")
        # Свод получает бонус, даже если сам другого шаблона: иначе «Итоги» и
        # «Группа» конкурировали на равных, и роли снова расходились по листам.
        # Нулевая строка свода бонуса не получает: компания - DSCR на Cash flow
        # не посчитан (одни нули), есть только по листам 5-8, и пустая строка
        # свода обходила настоящий ряд (F07 терялся).
        if groups.is_consolidation(sheet) and ZERO_ROW_SIGNAL in m.signals:
            continue
        if groups.is_consolidation(sheet):
            m.score += GROUP_CONSOLIDATED_BONUS
            m.signals = list(m.signals) + [f"свод группы компаний («{sheet}»)"]
        elif groups.is_entity(sheet):
            m.score -= GROUP_ENTITY_PENALTY
            m.signals = list(m.signals) + [GROUP_ENTITY_SIGNAL.format(
                sheet=sheet, cons=groups.consolidation_of(sheet))]

GROUP_ENTITY_SIGNAL = "лист отдельной компании группы («{sheet}»), свод - «{cons}»"

def accepted_roles(candidates, min_confidence=("HIGH", "MEDIUM")):
    """{роль: RoleMatch} - только те, где код уверен сам."""
    return {role: matches[0] for role, matches in candidates.items()
            if matches and matches[0].confidence in min_confidence}

def ambiguous_roles(candidates):
    """Роли, где выбор должна подтвердить LLM: несколько близких кандидатов
    или только словарное совпадение."""
    out = {}
    for role, matches in candidates.items():
        if matches and matches[0].confidence == "LOW":
            out[role] = matches

    return out

CONFIRMED = "ПОДТВЕРЖДЕНО"
REJECTED_ANSWERS = {"нет", "no", "none", "-", ""}

# Типизация ключевых строк, которую шаг 03 просит у LLM ("metrics"), - это и есть
# локализация ролей самой моделью. Раньше ответ собирался и не использовался
# нигде: роль, которую не нашёл словарь, оставалась ненайденной, хотя LLM её
# назвала.
METRIC_ROLE = {
    "revenue": "REVENUE", "ebitda": "EBITDA", "net_income": "NET_INCOME",
    "cfo": "CFO", "fcf": "FCF", "capex": "CAPEX", "debt": "DEBT_EOP",
    "net_debt": "NET_DEBT", "cash": "CASH_EOP", "interest": "INTEREST",
    "dscr": "DSCR", "icr": "ICR", "llcr": "LLCR", "equity": "EQUITY",
    "assets": "ASSETS", "liabilities": "LIABILITIES",
}
LLM_SIGNAL = "строка указана LLM (типизация показателей шага 3)"
_NAMED_RATIOS = frozenset({"DSCR", "ICR", "LLCR", "PLCR"})
# Лексическая оценка «подпись уверенно называет другую роль» (начинается или
# заканчивается её синонимом).
OTHER_ROLE_SCORE = 60

_PROFIT_ROLES = ("EBITDA", "EBIT", "NET_INCOME", "GROSS_PROFIT")
_COST_WORD_RE = re.compile(r"расход|затрат|себестоим|издерж|\bcosts?\b|expense|opex")
_PROFIT_WORD_RE = re.compile(r"прибыл|убыт|ebit|profit|income|финансов\w* результат")


def _llm_match(spec, key, rec, model=None, ctx=None):
    """Кандидат со слов LLM. Вето остаётся за кодом: стоп-слово подписи,
    несовместимые единицы (маржа вместо выручки), несовместимая временная
    семантика (поток вместо остатка) или формула-отношение для денежной роли
    отклоняются молча."""
    label = _label_of(key)
    low = _norm(label)
    if any(_norm(x) in low for x in spec.exclude):
        return None
    # Подпись, которая к этой роли не подходит ни одним синонимом, но уверенно
    # называет ДРУГУЮ роль, - ошибка LLM, а не локализация: компания, «компания!
    # Оборотный капитал компании» как долг дал отрицательный долг и «долг/EBITDA
    # = -0.02x», при том что настоящий Total Debt был в другой строке.
    if _names_other_role(label, spec):
        return None
    # Коэффициент покрытия в моделях подписан своим именем (DSCR, ICR, LLCR).
    # Строку без него LLM ставит по догадке: книга - «Total Debt / EBITDA
    # (с ПХ)» как LLCR, и вердикт писал «LLCR < 1.0» про долговую нагрузку 0.8x.
    # Роли «долг / EBITDA» в словаре нет, и вето выше такую подпись пропускало.
    if spec.code in _NAMED_RATIOS and _lexical_score(label, spec)[0] <= 0:
        return None
    # Строка затрат - не прибыль: книга (21.10), EBITDA по строке «Расходы»
    # дала «отрицательная EBITDA в 19 из 40 периодов». «Расходы» называет OPEX
    # только слабым словом, и вето «другая роль в подписи» её пропускало.
    if spec.code in _PROFIT_ROLES and _COST_WORD_RE.search(low) and not _PROFIT_WORD_RE.search(low):
        return None
    unit_kind = _unit_kind(rec.get("units"))
    if spec.unit_kind != ANY and unit_kind != ANY and unit_kind != spec.unit_kind:
        return None
    # Роль "остаток на конец" не может достаться строке-потоку: иначе контроль
    # переноса остатка сверяет поступления с задолженностью.
    sem = rec.get("time_semantics") or "UNKNOWN"
    if spec.semantics and sem != "UNKNOWN" and sem not in spec.semantics:
        return None
    # Лист, которому роль противоречит, - вето и для LLM: для кода это штраф,
    # но строку, которую код не нашёл, LLM ставит в обход баллов.
    if _sheet_contradicts(spec, _norm(rec.get("sheet"))):
        return None
    if (
        spec.unit_kind == MONEY
        and model is not None
        and _ratio_divisor(model, rec, _row_formulas(model, rec), ctx or {})
    ):
        return None
    m = RoleMatch(spec.code, key, 0.0, CONFIRMED, [LLM_SIGNAL], rec)
    m.source = "llm"

    return m

def _canonical_key(idx, rec, fallback):
    return next((k for k, v in idx.items() if v is rec), fallback)

def apply_metrics(candidates, metrics, idx, model=None):
    """{'Лист!Показатель': 'revenue'} -> роли. Код уступает LLM только там, где
    сам не уверен: HIGH/MEDIUM/ПОДТВЕРЖДЕНО не переопределяются."""
    if not isinstance(metrics, dict) or not idx:
        return candidates
    out = dict(candidates)
    ctx = {"by_row": _index_by_row(idx)} if model is not None else {}
    for key, metric in metrics.items():
        role = METRIC_ROLE.get(str(metric).strip().lower())
        if role is None or role not in out:
            continue
        current = out[role][0] if out[role] else None
        if current is not None and current.confidence in (CONFIRMED, "HIGH", "MEDIUM"):
            continue
        rec = index_get(idx, str(key))
        if rec is None:
            continue
        same = next((m for m in out[role] if m.rec is rec), None)
        if same is not None:
            same.confidence, same.source = CONFIRMED, "llm"
            same.signals = list(same.signals) + [LLM_SIGNAL]
            out[role] = [same] + [m for m in out[role] if m is not same]
            continue
        match = _llm_match(ROLE_BY_CODE[role], _canonical_key(idx, rec, str(key)), rec, model, ctx)
        if match is not None:
            out[role] = [match] + list(out[role])

    return _dedupe_confirmed(out)

def _dedupe_confirmed(out):
    """Одна строка не может быть двумя разными ролями: иначе тождество вроде
    «актив = обязательства + капитал» сравнивало бы строку саму с собой."""
    seen = {}
    for role, matches in out.items():
        if not matches or matches[0].confidence != CONFIRMED:
            continue
        first = seen.get(matches[0].key)
        if first is None:
            seen[matches[0].key] = role
            continue
        loser = role if matches[0].score <= out[first][0].score else first
        out[loser] = []
        if loser == first:
            seen[matches[0].key] = role

    return out

def apply_confirmations(candidates, answers):
    """Ответ LLM {роль: 'Лист!Показатель' | 'нет'} -> уточнённые кандидаты.

    Подтверждённый кандидат поднимается наверх с уверенностью ПОДТВЕРЖДЕНО,
    отклонённая роль очищается (её контроли получат честное "нечем проверять").
    Ответ, не совпавший ни с одним кандидатом, игнорируется: LLM не может
    назначить ролью строку, которой нет в индексе."""
    if not isinstance(answers, dict):
        return candidates
    out = dict(candidates)
    for role, answer in answers.items():
        role = str(role).strip().upper()
        if role not in out or not out[role]:
            continue
        text = str(answer).strip()
        if text.lower().strip(".") in REJECTED_ANSWERS:
            out[role] = []
            continue
        chosen = next((m for m in out[role] if m.key == text), None)
        if chosen is None:
            norm_text = _norm(text)
            chosen = next((m for m in out[role] if _norm(m.key) == norm_text), None)
        if chosen is None:
            continue
        chosen.confidence = CONFIRMED
        chosen.source = "llm"
        chosen.signals = list(chosen.signals) + ["выбор подтверждён LLM"]
        out[role] = [chosen] + [m for m in out[role] if m is not chosen]

    return _dedupe_confirmed(out)

def render_confirmation_prompt(model_file, candidates):
    """Промпт подтверждения ролей: только спорные роли, с доказательствами и
    короткой динамикой. Без него спорные роли не используются ни в одном
    контроле - данные есть, а проверка не выполняется."""
    ambiguous = ambiguous_roles(candidates)
    if not ambiguous:
        return None
    lines = [
        f"# Подтверждение ролей показателей: {model_file}",
        "",
        "Скрипт определил роли строк по подписям, единицам, временной семантике и формулам.",
        "Ниже роли, где кандидатов несколько или сигнал только словарный. Выбери ОДИН",
        "показатель для каждой роли или ответь \"нет\", если ни один не подходит.",
        "",
        "Правила:",
        "- отвечай ТОЧНОЙ строкой из списка кандидатов (вместе с именем листа);",
        "- если показателя в модели нет - \"нет\"; не выдумывай названия;",
        "- роль - это экономический смысл строки, а не похожесть слова;",
        "- строка-порог ковенанта (\"Мин DSCR\") не является самим коэффициентом.",
        "",
    ]
    for role, matches in ambiguous.items():
        spec = ROLE_BY_CODE[role]
        lines.append(f"## {role} - {spec.title}")
        for m in matches:
            rec = m.rec or {}
            vals = [f"{p}={v[0]:.4g}" for p, v in list((rec.get("vals") or {}).items())[:3]
                    if v[0] is not None]
            lines.append(f"- `{m.key}` - {m.evidence}"
                         + (f"; единицы: {rec.get('units')}" if rec.get("units") else "")
                         + (f"; значения: {', '.join(vals)}" if vals else ""))
        lines.append("")
    lines += [
        "Верни ТОЛЬКО JSON вида:",
        "{" + ", ".join(f'"{role}": "<Лист!Показатель или нет>"' for role in list(ambiguous)[:3])
        + ("," if len(ambiguous) > 3 else "") + " ...}",
    ]

    return "\n".join(lines)

