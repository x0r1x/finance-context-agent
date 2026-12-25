import re

MAX_ACC_CHECKS = 24

_BOP = ("на начало", "начальн", "входящ", "opening", "beginning", "bop")
_EOP = ("на конец", "конечн", "исходящ", "closing", "ending", "eop")
_RATE = ("ставк", "марж", "рентабельн", "доля", "коэффициент", "dscr", "icr", "llcr", "plcr",
         "rate", "ratio", "margin", "средн", "average", "цена", "тариф", "price", "%")
_FX_FLOW = (
    "exchange rate effect",
    "effect of exchange rate",
    "fx effect",
    "курсов",
    "валютн разниц",
)
_FLOW = ("поступлен", "выручк", "доход", "расход", "затрат", "погашен", "выдач", "выборк",
         "списан", "начислен", "оплат", "платеж", "поток", "привлечен", "перечислен",
         "изменен", "прирост", "налог", "процент", "амортизац", "дивиденд", "продаж",
         "capex", "revenue", "expense", "repayment", "drawdown", "payment", "flow", "change")
_BALANCE = ("остаток", "сальдо", "задолженност", "долг", "balance", "outstanding")
_CUMULATIVE = ("нараст", "накоплен", "накопительн", "cumulative", "ytd")

_ALIAS_RE = re.compile(r"^=\s*\$?([A-Z]{1,3})\$?(\d+)$")


def _norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower().replace("ё", "е")


_EXPLICIT_STOCK = (
    ("BOP", re.compile(r"на начало периода|opening balance|beginning of (?:the )?period|\bbop\b")),
    ("EOP", re.compile(r"на конец периода|closing balance|end of (?:the )?period|\beop\b")),
)


def explicit_stock(texts):
    """BOP/EOP, если одна из подписей СТРОКИ прямо называет остаток; иначе None.

    компания: «Денежные средства на конец периода» и в соседней ячейке ошибочное
    «Free Cash Flow to the Firm». Подписи проверялись по очереди от ближайшей к
    числам, и слово «flow» делало остаток потоком: строка с переносом остатка
    теряла 45 баллов, и роль «деньги на конец» оставалась без строки."""
    for text in texts:
        low = _norm(text)
        for sem, rx in _EXPLICIT_STOCK:
            if rx.search(low):
                return sem
    return None


def time_semantics(texts):
    """BOP / EOP / RATE / FLOW / BALANCE / UNKNOWN. Самая конкретная подпись
    (ближайшая к числам) проверяется первой, затем родительские."""
    for text in texts:
        low = _norm(text)
        if any(k in low for k in _BOP):
            return "BOP"
        if any(k in low for k in _EOP):
            return "EOP"
        if any(k in low for k in _CUMULATIVE):
            return "CUMULATIVE"
        # «Exchange rate effect», «курсовые разницы» - денежный поток от курса,
        # а не ставка: слово «rate» делало строку «ставкой» (компания).
        if any(k in low for k in _FX_FLOW):
            return "FLOW"
        if any(k in low for k in _RATE):
            return "RATE"
        if any(k in low for k in _FLOW):
            return "FLOW"
        if any(k in low for k in _BALANCE):
            return "BALANCE"
    return "UNKNOWN"


def self_accumulating(sh, r, positions, max_checks=MAX_ACC_CHECKS):
    """Формулы строки ссылаются на эту же строку в предыдущем периоде (=D193+E192):
    накопительный итог, а не поток за период.

    Шаблон регулярки зависит от строки и столбца, то есть компилируется заново
    на каждую ячейку - на широкой помесячной оси это сотни тысяч компиляций.
    Поэтому сначала дешёвая проверка вхождения подстроки ("E192" в тексте), и
    только при попадании - точная проверка границ. Достаточно первых
    max_checks периодов: признак накопления виден уже на них."""
    hits = 0
    for prev, c in zip(positions[:max_checks], positions[1:max_checks + 1], strict=False):
        f = sh.formula(r, c)
        if not f:
            continue
        body = str(f).replace("$", "")
        token = f"{_col_letters(prev)}{r}"
        if token not in body:
            continue
        if _additive_ref(body, token) and _adds_current_period(body, _col_letters(c), r):
            hits += 1
            if hits >= 2:
                return True

    return False


def _adds_current_period(body, col, r):
    """К прошлому периоду прибавляется что-то из ТЕКУЩЕГО периода: другая строка
    того же столбца (=D193+E192) или ячейка другого листа (=D10+Flows!E5).
    Рост =C5+C5*g ссылается только на прошлый период и параметр - это поток с
    темпом, а не накопительный итог."""
    for m in re.finditer(rf"(!)?(?<![A-Z]){col}(\d+)(?!\d)", body):
        if m.group(1) or int(m.group(2)) != r:
            return True

    return False


def _additive_ref(body, token):
    """Ссылка на прошлый период - слагаемое (=D193+E192, =SUM(D5,E4)), а не
    множитель: рост =D5*(1+g), =ROUND(D5*1.05,0) - это поток с темпом, а не
    накопительный итог."""
    for m in re.finditer(rf"(?<![A-Z]){token}(?!\d)", body):
        before = body[:m.start()].rstrip().rstrip("(").rstrip()
        after = body[m.end():].lstrip()
        if before[-1:] in ("*", "/", "^") or after[:1] in ("*", "/", "^"):
            continue
        return True

    return False


def alias_source(sh, r, positions):
    """Номер строки, если все формулы строки - ссылки на ту же колонку одной
    строки-источника этого листа (=C106, =D106...): строка-представление, а не
    самостоятельный показатель."""
    rows = set()
    n = 0
    for c in positions:
        f = sh.formula(r, c)
        if f is None:
            continue
        m = _ALIAS_RE.match(str(f).replace(" ", ""))
        if not m or m.group(1).upper() != _col_letters(c):
            return None
        rows.add(int(m.group(2)))
        n += 1
    return rows.pop() if n >= 2 and len(rows) == 1 else None


def _col_letters(c):
    s = ""
    while c:
        c, rem = divmod(c - 1, 26)
        s = chr(65 + rem) + s
    return s


def _data_cols(cells):
    """Столбцы строки с числами или формулами. Формула, вернувшая текст, -
    подпись (='Cash flow'!A67), а не значение ряда: иначе строка отчёта с
    подписями-формулами получает лишнее «значение» левее оси."""
    return {c for c, f, v in cells
            if (f is not None and not (isinstance(v, str) and v.strip()))
            or (isinstance(v, (int, float)) and not isinstance(v, bool))}

