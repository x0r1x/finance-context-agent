"""27 внесённых ошибок и их расчёт по формулам самой книги (код агента не используется).

``uv run --with openpyxl python tests/fixtures/control/faults.py РАБОТА`` пишет книги в
``РАБОТА/in`` и черновик ожиданий в ``РАБОТА/draft.json``. Все шаги пересборки - в ``pack.py``.
"""

import json
import pathlib
import statistics
import sys

from build_book import (
    HISTORY,
    INPUTS,
    LAYOUTS,
    QKEYS,
    SCALARS,
    YEARS,
    address,
    cells,
    evaluate,
    write,
)

Y = dict(enumerate(YEARS))
ALL_FC = YEARS[HISTORY:]


def repay(values):
    return {("repay_in", y): v for y, v in zip(YEARS, values, strict=True)}


# код -> (замены, ключевая строка, год ошибки, что сделано)
FAULTS = {
    "I01": (
        {("bs_ppe", 2027): "={cx_close}*1.05"},
        "assets",
        2027,
        "основные средства в балансе завышены на 5%",
    ),
    "I02": (
        {("bs_re", 2027): "={bs_re@p}+{np}"},
        "bs_re",
        2027,
        "дивиденды не вычтены из накопленной прибыли",
    ),
    "I03": (
        {("cf_open", 2028): "={cf_close@p}+50"},
        "cf_open",
        2028,
        "остаток на начало не равен концу прошлого года (+50)",
    ),
    "I04": (
        {("revenue", 2027): "={rev_prod}+{rev_serv}*0.8"},
        "revenue",
        2027,
        "в итог выручки взято 80% услуг",
    ),
    "I05": (
        {("gross", 2028): "={revenue}-{cogs}*0.98"},
        "gross",
        2028,
        "валовая прибыль вычитает 98% себестоимости",
    ),
    "I06": (
        {("ebit", 2028): "={ebitda}-{dep}*0.5"},
        "ebit",
        2028,
        "EBIT вычитает половину амортизации",
    ),
    "I07": ({("cf_dep", 2027): "={dep}*0.8"}, "cf_dep", 2027, "в ДДС амортизация 80% от ОПиУ"),
    "I08": (
        {("cf_nwc", 2027): "={bs_nwc}-{bs_nwc@p}"},
        "cf_nwc",
        2027,
        "перевёрнут знак изменения оборотного капитала",
    ),
    "I09": (
        {("d_close", 2027): "={d_open}+{d_draw}-{d_repay}+25"},
        "d_close",
        2027,
        "долг на конец завышен на 25",
    ),
    "I10": (
        {("d_int", 2028): "={d_open}*{d_rate}*2"},
        "d_int",
        2028,
        "проценты начислены по двойной ставке",
    ),
    "I11": ({("tax", 2027): "={ebt}*0.45"}, "tax", 2027, "налог 45% вместо 20%"),
    "I13": (
        {("sc_rev_base", 2028): "={revenue}*1.03"},
        "sc_rev_base",
        2028,
        "базовый сценарий выручки на 3% выше расчёта",
    ),
    "I14": (
        {("cf_capex", 2028): "=-{cx_capex}*0.8"},
        "cf_capex",
        2028,
        "в ДДС CAPEX 80% от графика инвестиций",
    ),
    "I15": (
        {("dscr", 2027): "={cfads}/{s_repay}"},
        "dscr",
        2027,
        "DSCR делит только на тело долга",
    ),
    "I16": (
        {("rev_prod", 2027): "=SUM({q_prod@q})*1.03"},
        "rev_prod",
        2027,
        "годовая выручка продукции на 3% больше суммы кварталов",
    ),
    # число равно правильному: кроме самого вписывания ничего не меняется
    "I18": ({("opex", 2027): "CLEAN"}, "opex", 2027, "формула заменена числом внутри ряда формул"),
    "I17": ({("repay_in", 2030): 40}, "d_close", 2030, "последнее погашение 40 вместо 60"),
    "F01": ({("vol_g", 2028): -0.20}, "revenue", 2028, "объём продаж в 2028 падает на 20%"),
    "F02": ({("cogs_pct", 2028): 0.64}, "ebitda", 2028, "себестоимость 64% вместо 60%"),
    "F03": ({("opex_pct", 2028): 0.38}, "np", 2028, "операционные расходы 38% - убыток"),
    "F04": (
        {("capex_in", 2027): 600},
        "fcf",
        2027,
        "CAPEX 600 вместо 150 - отрицательный свободный поток",
    ),
    "F06": (
        {("debt_ebitda", 2027): "={d_close}/({ebitda}-{dep})"},
        "debt_ebitda",
        2027,
        "строка Долг/EBITDA делит на EBIT",
    ),
    "F07": (
        repay([100, 120, 120, 390, 20, 20, 20, 10]),
        "dscr",
        2026,
        "погашение 390 в 2026 - DSCR меньше 1",
    ),
    "F08": ({("cash0", 2023): 10}, "cf_close", 2023, "начальный остаток денег 10 вместо 200"),
    "F09": (
        repay([100, 120, 450, 26, 26, 26, 26, 26]),
        "d_repay",
        2025,
        "450 из 800 погашаются в 2025",
    ),
    "F11": (
        {**{(k, y): 0.20 for k in ("vol_g", "serv_g") for y in ALL_FC}},
        "revenue",
        2026,
        "прогнозный рост около 23% против 8% в истории",
    ),
    "F13": ({("payout", 2027): 1.60}, "dv_div", 2027, "дивиденды 160% прибыли"),
}


def series(lang, values, key):
    if key in SCALARS:
        return values[address(lang, key, YEARS[0])]
    return [values[address(lang, key, y)] for y in YEARS]


def oracle(lang, faults):
    """{код: [(год, ключ, левая часть, правая часть, пояснение)]} по значениям книги."""
    book = cells(lang, faults)
    v = evaluate(book)
    s = {
        k: series(lang, v, k)
        for _, rows in LAYOUTS[lang]
        for k in rows
        if not k.startswith("#") and k not in QKEYS
    }
    q = {k: [sum(v[address(lang, k, (y, i))] for i in range(1, 5)) for y in YEARS] for k in QKEYS}
    out = {}

    def add(code, i, key, left, right, why):
        out.setdefault(code, []).append((Y[i], key, round(left, 4), round(right, 4), why))

    def same(code, i, key, left, right, why):
        if abs(left - right) > max(abs(right) * 0.001, 1e-6):
            add(code, i, key, left, right, why)

    for i in range(len(YEARS)):
        g = {k: (x[i] if isinstance(x, list) else x) for k, x in s.items()}
        same("I01", i, "assets", g["assets"], g["liab_eq"], "активы != обязательства и капитал")
        if i:
            same(
                "I02",
                i,
                "bs_re",
                g["bs_re"] - s["bs_re"][i - 1],
                g["np"] - g["dv_div"],
                "изменение накопленной прибыли != прибыль - дивиденды",
            )
            same(
                "I03",
                i,
                "cf_open",
                g["cf_open"],
                s["cf_close"][i - 1],
                "начало != конец прошлого периода",
            )
        same(
            "I04", i, "revenue", g["revenue"], g["rev_prod"] + g["rev_serv"], "итог != сумма частей"
        )
        same(
            "I05",
            i,
            "gross",
            g["gross"],
            g["revenue"] - g["cogs"],
            "валовая != выручка - себестоимость",
        )
        same("I06", i, "ebit", g["ebit"], g["ebitda"] - g["dep"], "EBIT != EBITDA - амортизация")
        for other in ("cf_dep", "cx_dep"):
            same("I07", i, other, g[other], g["dep"], "амортизация в двух местах разная")
        same(
            "I08",
            i,
            "cf_nwc",
            g["cf_nwc"],
            -(g["bs_nwc"] - (s["bs_nwc"][i - 1] if i else s["nwc0"])),
            "строка потока != изменение остатка",
        )
        same(
            "I09",
            i,
            "d_close",
            g["d_close"],
            g["d_open"] + g["d_draw"] - g["d_repay"],
            "начало + выдача - погашение != конец",
        )
        ratio = g["interest"] / g["d_open"]
        if abs(ratio - g["d_rate"]) > max(0.2 * g["d_rate"], 0.005):
            add("I10", i, "d_int", ratio, g["d_rate"], "проценты / долг != ставка")
        if not 0 <= g["tax"] / g["ebt"] <= 1:
            add("I11", i, "tax", g["tax"] / g["ebt"], 0.2, "ставка налога вне 0-100%")
        for sc, main in (
            ("sc_rev_base", "revenue"),
            ("sc_ebitda_base", "ebitda"),
            ("sc_np_base", "np"),
        ):
            same("I13", i, sc, g[sc], g[main], "базовый сценарий != основной расчёт")
        same(
            "I14",
            i,
            "cf_capex",
            -g["cf_capex"],
            g["cx_capex"],
            "CAPEX в потоке != график инвестиций",
        )
        same(
            "I15",
            i,
            "dscr",
            g["dscr"],
            g["cfads"] / (g["s_int"] + g["s_repay"]),
            "DSCR книги != пересчёт",
        )
        for year_key, q_key in (
            ("rev_prod", "q_prod"),
            ("rev_serv", "q_serv"),
            ("revenue", "q_total"),
        ):
            same("I16", i, year_key, g[year_key], q[q_key][i], "год != сумма кварталов")
        if i:
            drop = g["revenue"] / s["revenue"][i - 1] - 1
            if drop < -0.10:
                add("F01", i, "revenue", drop, -0.10, "падение выручки больше 10%")
            m, pm = g["ebitda"] / g["revenue"], s["ebitda"][i - 1] / s["revenue"][i - 1]
            if m - pm < -0.02:
                add("F02", i, "ebitda", m, pm, "маржа EBITDA снизилась больше чем на 2 п.п.")
        for k in ("ebitda", "np"):
            if g[k] < 0:
                add("F03", i, k, g[k], 0, "убыток")
        for k in ("cfo", "fcf"):
            if g[k] < 0:
                add("F04", i, k, g[k], 0, "отрицательный поток")
        same(
            "F06",
            i,
            "debt_ebitda",
            g["debt_ebitda"],
            g["d_close"] / g["ebitda"],
            "Долг/EBITDA книги != пересчёт",
        )
        dscr = g["cfads"] / (g["s_int"] + g["s_repay"])
        if dscr < 1:
            add("F07", i, "dscr", dscr, 1, "DSCR меньше 1")
        if g["interest"] and g["ebit"] / g["interest"] < 1:
            add("F07", i, "ebit", g["ebit"] / g["interest"], 1, "ICR меньше 1")
        if g["cf_close"] < 0:
            add("F08", i, "cf_close", g["cf_close"], 0, "остаток денег меньше нуля")
        if g["dv_div"] > g["fcf"] + 1e-6:
            add("F13", i, "dv_div", g["dv_div"], g["fcf"], "дивиденды больше свободного потока")

    rates = [s["tax"][i] / s["ebt"][i] for i in range(len(YEARS))]
    if max(rates) - min(rates) > 0.20:
        i = rates.index(max(rates))
        add("I11", i, "tax", max(rates), min(rates), "разброс ставки налога больше 20 п.п.")
    share = max(s["d_repay"]) / sum(s["d_repay"])
    if share >= 0.5:
        add(
            "F09",
            s["d_repay"].index(max(s["d_repay"])),
            "d_repay",
            share,
            0.5,
            "половина погашений в одном периоде",
        )
    for k in ("revenue", "ebitda"):
        growth = [s[k][i] / s[k][i - 1] - 1 for i in range(1, len(YEARS))]
        usual = statistics.median(growth[: HISTORY - 1])
        forecast = (s[k][-1] / s[k][HISTORY - 1]) ** (
            1 / (len(YEARS) - HISTORY)
        ) - 1  # среднегодовой темп прогноза
        if forecast > 1.5 * usual + 0.05:
            add("F11", HISTORY, k, forecast, usual, "темп прогноза против истории")
    if abs(s["d_close"][-1]) > 1e-6:
        add("I17", len(YEARS) - 1, "d_close", s["d_close"][-1], 0, "долг в конце не ноль")
    for _, rows in LAYOUTS[lang]:
        for k in rows:
            if k.startswith("#") or k in SCALARS or k in INPUTS or k in QKEYS:
                continue
            for i, y in enumerate(YEARS):
                if not isinstance(book[address(lang, k, y)], str):
                    add(
                        "I18",
                        i,
                        k,
                        v[address(lang, k, y)],
                        v[address(lang, k, y)],
                        "число внутри ряда формул",
                    )
    return out, book, v


def resolve(lang, changes):
    clean = evaluate(cells(lang))
    return {
        kk: (clean[address(lang, *kk)] if val == "CLEAN" else val) for kk, val in changes.items()
    }


def record(case):
    """Запись ``expected.json`` из расчёта: где и какие числа должна назвать проверка."""
    left, right = case["identity"]["left"], case["identity"]["right"]
    faulty, correct = round(case["faulty"], 4), round(case["correct"], 4)
    numbers = [faulty, correct, left, right, left - right]
    # Доли и ставки в тексте проверки бывают в процентах.
    numbers += [x * 100 for x in numbers if abs(x) <= 2]
    return {
        "book": case["book"],
        "code": case["code"],
        "what": case["what"],
        "place": [str(case["period"])],
        "numbers": list(dict.fromkeys(round(x, 4) for x in numbers if x)),
        "cells": sorted(
            {f"{case['sheet']}!{case['cell']}"}
            | {f"{x['sheet']}!{x['cell']}" for x in case["changed"]}
        ),
        "also": sorted(case["also_must_fire"]),  # что ещё должно измениться в status
    }


def main(work):
    (work / "in").mkdir(parents=True, exist_ok=True)
    draft = []
    for lang in LAYOUTS:
        found, clean_book, clean = oracle(lang, {})
        assert not found, f"чистая книга {lang} не сходится: {found}"
        write(lang, work / "in" / f"{lang}_clean.xlsx")
        for code, (changes, key, year, what) in FAULTS.items():
            name = f"{lang}_{code}"
            faults = resolve(lang, changes)
            found, book, values = oracle(lang, faults)
            assert code in found, f"{name}: своя проверка не видит внесённую ошибку {found}"
            write(lang, work / "in" / f"{name}.xlsx", faults)
            sheet, ref = address(lang, key, year)
            mine = [f for f in found[code] if f[0] == year] or found[code]
            case = {
                "book": name,
                "code": code,
                "what": what,
                "sheet": sheet,
                "cell": ref,
                "period": year,
                "correct": clean[sheet, ref],
                "faulty": values[sheet, ref],
                "identity": {"left": mine[0][2], "right": mine[0][3]},
                "changed": [
                    {"sheet": a, "cell": b} for a, b in book if book[a, b] != clean_book[a, b]
                ],
                "also_must_fire": [c for c in found if c != code],
            }
            draft.append(record(case))
    (work / "draft.json").write_text(json.dumps(draft, ensure_ascii=False, indent=1), "utf-8")
    print("cases", len(draft))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
