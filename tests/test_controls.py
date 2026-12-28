"""Каталог обязательных проверок: статус есть всегда, ложных нарушений нет."""
import pytest

from finance_context_agent.finance import audit, controls


def _rec(sheet="S", row=1, sem="FLOW", units="тыс. руб.", classes=None, **vals):
    return {"sheet": sheet, "table_id": 1, "row": row, "units": units, "time_semantics": sem,
            "period_class": classes or {}, "cells": {},
            "vals": {p: (v, f"C{i}", v) for i, (p, v) in enumerate(vals.items(), 3)}}


def _roles(**kw):
    class _M:
        def __init__(self, rec):
            self.rec = rec
            self.key = "S!x"
    return {code: _M(rec) for code, rec in kw.items()}


class _Model:
    sheets = []
    sheetnames = []
    by_name = {}

    def names_for(self, sheet):
        return {}


def test_every_control_has_a_status():
    results = controls.integrity_controls(_Model(), {}, {})
    assert [r.code for r in results] == [f"I{i:02d}" for i in range(1, 15)]
    assert all(r.status for r in results)
    assert all(r.status != controls.OK for r in results)  # без данных ничего не "проверено"


def test_every_signal_has_a_status():
    results = controls.risk_signals(_Model(), {}, {})
    assert [r.code for r in results] == [f"F{i:02d}" for i in range(1, 15)]
    assert all(r.status for r in results)


def test_gross_profit_identity_accepts_negative_cost_convention():
    """Себестоимость может храниться со знаком минус - это не нарушение."""
    roles = _roles(GROSS_PROFIT=_rec(y2025=400.0), REVENUE=_rec(y2025=1000.0),
                   COGS=_rec(y2025=-600.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I05"][0]
    assert res.status == controls.OK and "выручка + себестоимость" in res.detail


def test_identity_violation_is_reported_with_numbers():
    roles = _roles(GROSS_PROFIT=_rec(y2025=500.0), REVENUE=_rec(y2025=1000.0),
                   COGS=_rec(y2025=600.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I05"][0]
    assert res.status == controls.BROKEN and "500" in res.detail


def test_debt_rollforward_without_drawdown_is_partial_not_broken():
    """Неполный состав потоков не должен давать ложное «НАРУШЕНО»."""
    roles = _roles(DEBT_BOP=_rec(sem="BOP", y2025=1000.0, y2026=800.0),
                   DEBT_EOP=_rec(sem="EOP", y2025=800.0, y2026=600.0),
                   DEBT_REPAY=_rec(y2025=200.0, y2026=200.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I09"][0]
    assert res.status == controls.PARTIAL
    assert "перенос остатка сходится" in res.detail and "выборка" in res.detail


def test_broken_rollforward_is_reported():
    roles = _roles(DEBT_BOP=_rec(sem="BOP", y2025=1000.0, y2026=900.0),
                   DEBT_EOP=_rec(sem="EOP", y2025=800.0, y2026=600.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I09"][0]
    assert res.status == controls.BROKEN and "разрыв переноса остатка" in res.detail


def test_rounding_difference_is_not_a_violation():
    roles = _roles(GROSS_PROFIT=_rec(y2025=400.001), REVENUE=_rec(y2025=1000.0),
                   COGS=_rec(y2025=600.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I05"][0]
    assert res.status == controls.OK


@pytest.mark.parametrize("thresholds, expected", [
    ({}, controls.CALC),
    ({"DSCR": 1.5}, controls.SIGNAL),
])
def test_threshold_comes_from_outside(thresholds, expected):
    """Без заданного порога - только числа; с порогом - факт его нарушения."""
    roles = _roles(DSCR=_rec(sem="RATE", units="x", y2025=1.3, y2026=1.4))
    res = [r for r in controls.risk_signals(_Model(), {}, roles, thresholds) if r.code == "F07"][0]
    assert res.status == expected
    assert ("порог не задан" in res.detail) == (not thresholds)


def test_percent_change_is_skipped_across_zero():
    roles = _roles(REVENUE=_rec(y2025=-100.0, y2026=50.0))
    res = [r for r in controls.risk_signals(_Model(), {}, roles) if r.code == "F01"][0]
    assert "переход через ноль" in res.detail and "%" not in res.detail.split("изменения:")[1]


def test_horizon_is_current_and_forecast_when_classified():
    classes = {"2024": "LIKELY_ACTUAL", "2025": "LIKELY_ACTUAL", "2026": "LIKELY_FORECAST"}
    roles = _roles(REVENUE=_rec(classes=classes, y2024=100.0, y2025=200.0, y2026=150.0))
    # Ключи vals в _rec именуются y2024... - приводим к меткам периодов.
    rec = roles["REVENUE"].rec
    rec["vals"] = {"2024": (100.0, "C3", 100.0), "2025": (200.0, "C4", 200.0),
                   "2026": (150.0, "C5", 150.0)}
    res = [r for r in controls.risk_signals(_Model(), {}, roles) if r.code == "F01"][0]
    assert "последний прошедший период 2025 (в книге фактом не помечен)" in res.detail
    assert "конец горизонта 2026" in res.detail


def test_cross_report_control_uses_the_role_row_as_anchor():
    """Пара для сверки выбирается по роли, а не по порядку строк в индексе."""
    pl = _rec(sheet="P&L", row=15, y2024=130.0)
    cf = _rec(sheet="CF", row=5, y2024=130.0)
    capex_sheet = _rec(sheet="Capex", row=5, y2024=0.0)
    idx = {"Capex!Амортизация": capex_sheet, "P&L!Амортизация": pl, "CF!Амортизация": cf}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(DA=pl))
           if r.code == "I07"][0]
    # Опора - строка роли (P&L), сравнение со ВСЕМИ одноимёнными строками.
    assert res.status == controls.BROKEN
    assert "«P&L!Амортизация» против «Capex!Амортизация»" in res.detail
    assert "CF!Амортизация" in "; ".join(res.evidence)


def test_cross_report_control_passes_with_sign_convention():
    pl = _rec(sheet="P&L", row=15, y2024=130.0)
    cf = _rec(sheet="CF", row=5, y2024=-130.0)   # в ОДДС расход со знаком минус
    idx = {"P&L!Амортизация": pl, "CF!Амортизация": cf}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(DA=pl))
           if r.code == "I07"][0]
    assert res.status == controls.OK


def test_effective_tax_rate_spread_is_reported_not_passed():
    tax = _rec(y2024=100.0, y2025=1.0)
    ni = _rec(y2024=1.0, y2025=100.0)
    res = [r for r in controls.integrity_controls(_Model(), {}, _roles(TAX=tax, NET_INCOME=ni))
           if r.code == "I11"][0]
    assert res.status == controls.PARTIAL and "разброс ставки" in res.detail


def test_cross_report_control_respects_units():
    """Амортизация в ОДДС (млн руб.) и в ОПУ (тыс. руб.) - одна величина."""
    pl = _rec(sheet="P&L", row=15, units="тыс. руб.", y2024=130.0)
    cf = _rec(sheet="CF", row=5, units="млн руб.", y2024=0.13)
    idx = {"P&L!Амортизация": pl, "CF!Амортизация": cf}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(DA=pl))
           if r.code == "I07"][0]
    assert res.status == controls.OK
    assert "единицы приведены млн руб. -> тыс. руб." in res.detail


def test_cross_report_control_skips_percent_against_money():
    pl = _rec(sheet="P&L", row=15, units="тыс. руб.", y2024=130.0)
    share = _rec(sheet="P&L", row=16, units="%", y2024=0.13)
    idx = {"P&L!Амортизация": pl, "P&L!Амортизация к выручке": share}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(DA=pl))
           if r.code == "I07"][0]
    assert res.status == controls.PARTIAL and "в других единицах" in res.detail


class _SheetB:
    def __init__(self, formulas):
        self._f = formulas

    def formula(self, r, c):
        return self._f.get((r, c))


class _ModelB:
    sheets = []
    sheetnames = ["B"]

    def __init__(self, formulas):
        self.by_name = {"B": _SheetB(formulas)}

    def names_for(self, sheet):
        return {}


def _balance_row(row, val):
    return {"sheet": "B", "table_id": 1, "row": row, "units": "тыс. руб.",
            "time_semantics": "BALANCE", "period_class": {}, "percent": False,
            "cells": {"2024": (row, 3)}, "vals": {"2024": (val, f"C{row}", val)}}


def test_balance_is_checked_as_two_totals_when_liabilities_include_equity():
    """Типовая форма: итог пассива уже включает капитал - тождество из трёх
    членов дало бы ложное нарушение."""
    assets, liab, equity = (
        _balance_row(6, 1000.0),
        _balance_row(12, 1000.0),
        _balance_row(11, 400.0),
    )
    model = _ModelB({(12, 3): "=SUM(C10:C11)"})
    roles = _roles(ASSETS=assets, LIABILITIES=liab, EQUITY=equity)
    res = [r for r in controls.integrity_controls(model, {}, roles) if r.code == "I01"][0]
    assert res.status == controls.OK and "уже включает капитал" in res.detail


def test_balance_is_decomposed_when_equity_is_outside_the_total():
    assets, liab, equity = _balance_row(6, 1000.0), _balance_row(12, 600.0), _balance_row(11, 400.0)
    model = _ModelB({(12, 3): "=SUM(C13:C14)"})
    roles = _roles(ASSETS=assets, LIABILITIES=liab, EQUITY=equity)
    res = [r for r in controls.integrity_controls(model, {}, roles) if r.code == "I01"][0]
    assert res.status == controls.OK and "обязательства + капитал" in res.detail


def test_balance_without_equity_compares_totals():
    assets, liab = _balance_row(6, 1000.0), _balance_row(12, 900.0)
    res = [
        r
        for r in controls.integrity_controls(
            _ModelB({}), {}, _roles(ASSETS=assets, LIABILITIES=liab)
        )
        if r.code == "I01"
    ][0]
    assert res.status == controls.BROKEN and "сверены итоги актива и пассива" in res.detail


def test_control_is_marked_when_rows_come_from_the_llm():
    """Статус, опирающийся на строки со слов LLM, помечается отдельно."""
    assets, liab = _balance_row(6, 1000.0), _balance_row(12, 900.0)
    roles = _roles(ASSETS=assets, LIABILITIES=liab)
    roles["ASSETS"].source = "llm"
    res = [r for r in controls.integrity_controls(_ModelB({}), {}, roles) if r.code == "I01"][0]
    assert res.source == controls.LLM_ROWS and "строки локализованы LLM" in res.detail
    text = controls.render_matrix([res], "M")
    assert "(строки указаны LLM)" in text


def test_control_from_code_roles_is_not_marked():
    assets, liab = _balance_row(6, 1000.0), _balance_row(12, 1000.0)
    res = [
        r
        for r in controls.integrity_controls(
            _ModelB({}), {}, _roles(ASSETS=assets, LIABILITIES=liab)
        )
        if r.code == "I01"
    ][0]
    assert res.source == "" and "локализованы LLM" not in res.detail


def _series(sheet, sem, vals, units="тыс. руб."):
    return {"sheet": sheet, "table_id": 1, "row": 1, "units": units, "time_semantics": sem,
            "period_class": {}, "percent": False, "cells": {},
            "vals": {p: (v, "C1", v) for p, v in vals.items()}}


def test_fold_to_years_follows_time_semantics():
    """Методологическое правило: поток за год = сумма периодов, остаток на
    начало = первый период года, на конец = последний, ставки не суммируются."""
    from finance_context_agent.finance.common import fold_to_years

    q = {"2026 Q1": 10.0, "2026 Q2": 20.0, "2026 Q3": 30.0, "2026 Q4": 40.0}
    assert fold_to_years(q, "FLOW")["2026"][0] == 100.0
    assert fold_to_years(q, "BOP")["2026"][0] == 10.0
    assert fold_to_years(q, "EOP")["2026"][0] == 40.0
    assert fold_to_years(q, "CUMULATIVE")["2026"][0] == 40.0
    assert fold_to_years(q, "RATE") is None
    assert fold_to_years({"2026": 1.0}, "FLOW") is None
    # Неполный год сворачивать нельзя: частичная сумма сравнению не подлежит.
    assert fold_to_years({"2026 Q1": 1.0, "2026 Q2": 2.0}, "FLOW") == {}


def test_annual_interest_is_checked_against_quarterly_debt():
    """Разная периодичность рядов - не повод отказаться от проверки."""
    quarters = {f"2026 Q{i}": 1000.0 for i in range(1, 5)}
    roles = _roles(INTEREST=_series("S", "FLOW", {"2026": 120.0}),
                   DEBT_BOP=_series("S", "BOP", quarters),
                   INTEREST_RATE=_series("S", "RATE", {"2026": 0.12}, "%"))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I10"][0]
    assert res.status == controls.OK
    assert "12.0%" in res.detail and controls.FOLD_NOTE in res.detail


def test_interest_and_debt_from_different_blocks_is_not_a_violation():
    """Проценты одного кредита против остатка другого - неверно составленная
    пара, а не расхождение модели."""
    roles = _roles(INTEREST=_series("P&L", "FLOW", {"2026": 155.0}),
                   DEBT_BOP=_series("ProjCF", "BOP", {"2026": 400.0}),
                   INTEREST_RATE=_series("Inputs", "RATE", {"2026": 0.12}, "%"))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I10"][0]
    assert res.status == controls.PARTIAL and "разным блокам модели" in res.detail


def test_identity_is_checked_across_different_frequencies():
    """Валовая прибыль по годам против выручки и себестоимости по кварталам."""
    quarters = {f"2026 Q{i}": q for i, q in enumerate([250.0, 250.0, 250.0, 250.0], 1)}
    cogs = {f"2026 Q{i}": -150.0 for i in range(1, 5)}
    roles = _roles(GROSS_PROFIT=_series("S", "FLOW", {"2026": 400.0}),
                   REVENUE=_series("S", "FLOW", quarters),
                   COGS=_series("S", "FLOW", cogs))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I05"][0]
    assert res.status == controls.OK and controls.FOLD_NOTE in res.detail


# ---------------------------------------------------------------------------
# Ложные "НАРУШЕНО", найденные на реальных моделях (компания, эталон компания):
# сравнивались строки, которые заведомо не являются одной величиной.
# ---------------------------------------------------------------------------

def test_rate_row_is_not_compared_with_a_money_row():
    """«Ставка амортизации» (доля) против «Амортизация» (поток): реальный случай
    ложного НАРУШЕНО - у обеих строк подписи без единиц измерения."""
    pl = _rec(sheet="ОПиУ", row=15, units="", y2024=3_525_000.0)
    rate = _rec(sheet="Предпосылки", row=7, sem="RATE", units="", y2024=0.09)
    idx = {"ОПиУ!Амортизация": pl, "Предпосылки!Ставка амортизации": rate}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(DA=pl))
           if r.code == "I07"][0]
    assert res.status != controls.BROKEN
    assert "не сверялась" in res.detail


def test_coefficient_row_is_not_compared_with_money_by_scale():
    """Строка-коэффициент (4e-06) против денежной суммы (10 460): по подписи
    обе похожи на CAPEX, единиц нет, семантика у обеих FLOW - спасает масштаб."""
    capex = _rec(sheet="Стратегия", row=5, units="", y2017=10_460.0, y2018=10_440.0)
    coeff = _rec(sheet="Предпосылки", row=9, units="", y2017=4.18e-06, y2018=4.17e-06)
    idx = {"Стратегия!CAPEX": capex, "Предпосылки!Рост CAPEX на рост ИЦП": coeff}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=capex))
           if r.code == "I14"][0]
    assert res.status != controls.BROKEN
    assert "масштабу" in res.detail


def test_breakdown_components_are_not_compared_with_each_other():
    """Составляющие одной разбивки обязаны различаться: «CAPEX (фин. кредитом
    компания)» против «CAPEX (фин. операционной деятельностью)» и против «CAPEX всего»."""
    company = _rec(sheet="Outputs", row=92, y2018=-61_000.0)
    opex_funded = _rec(sheet="Outputs", row=94, y2018=-3_560.0)
    total = _rec(sheet="Outputs", row=95, y2018=-64_490.0)
    idx = {"Outputs!Капитальные затраты (фин. кредитом компании)": company,
           "Outputs!Капитальные затраты (фин. операционной деятельностью)": opex_funded,
           "Outputs!Капитальные затраты всего": total}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=company))
           if r.code == "I14"][0]
    assert res.status != controls.BROKEN
    assert "разбивки" in res.detail


def test_total_is_not_compared_with_parts_of_another_breakdown():
    """Эталон компания: опора I14 - «Капитальные вложения» (итог), а в Outputs есть
    разбивка «Капитальные затраты (фин. ...)». Основа подписи другая, поэтому
    попарная проверка составляющих не видела, и итог сверялся с частью -
    ложное НАРУШЕНО. Итог «Капитальные затраты всего» при этом сверяется."""
    anchor = _rec(sheet="BS", row=85, y2018=-64_490.0)
    idx = {
        "BS!Капитальные вложения [табл.5]": anchor,
        "Outputs!Капитальные затраты (фин. кредитом компании)": _rec(
            sheet="Outputs", row=92, y2018=-61_000.0
        ),
        "Outputs!Капитальные затраты (фин. прочими кредиторами)": _rec(
            sheet="Outputs", row=93, y2018=0.0
        ),
        "Outputs!Капитальные затраты (фин. операционной деятельностью)": _rec(
            sheet="Outputs", row=94, y2018=-3_490.0
        ),
        "BS!Капитальные затраты всего": _rec(sheet="BS", row=90, y2018=-64_490.0),
    }
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=anchor))
           if r.code == "I14"][0]
    assert res.status == controls.OK
    assert res.rows[1:] == ["BS!Капитальные затраты всего"]   # сверен только итог
    assert res.detail.count("составляющая разбивки") == 3


def test_sensitivity_rows_are_not_the_same_quantity():
    """«CAPEX + 10%» - та же статья в стресс-сценарии, расхождение с базой
    заложено по построению."""
    base = _rec(sheet="BS", row=85, y2018=-64_490.0)
    idx = {"BS!Капитальные вложения": base,
           "Debt_Sensitivity!CAPEX + 10%": _rec(sheet="Debt_Sensitivity", row=7, y2018=57_600.0),
           "Debt_Sensitivity!CAPEX -5%": _rec(sheet="Debt_Sensitivity", row=8, y2018=57_360.0)}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=base))
           if r.code == "I14"][0]
    assert res.status != controls.BROKEN
    assert res.detail.count("сценарий чувствительности") == 2


class _SheetPL:
    """Лист с формулами и значениями: {(r, c): "=формула" | число}."""
    def __init__(self, cells):
        self._c = cells

    def formula(self, r, c):
        v = self._c.get((r, c))
        return v if isinstance(v, str) and v.startswith("=") else None

    def val(self, r, c):
        v = self._c.get((r, c))
        return None if isinstance(v, str) else v


class _ModelPL:
    sheets = []
    sheetnames = ["P"]

    def __init__(self, cells):
        self.by_name = {"P": _SheetPL(cells)}

    def names_for(self, sheet):
        return {}


def _pl(row, vals):
    return {
        "sheet": "P",
        "table_id": 1,
        "row": row,
        "units": "млн руб.",
        "time_semantics": "FLOW",
        "period_class": {},
        "percent": False,
        "cells": {p: (row, c) for c, p in zip((3, 4), vals, strict=False)},
        "vals": {p: (v, f"R{row}C{c}", v) for c, (p, v) in zip((3, 4), vals.items(), strict=False)},
    }


def _ebit_case(ebit_2025):
    """Эталон компания: EBIT = «EBITDA после субсидий» + амортизация, а ролью EBITDA
    выбрана строка ДО субсидий."""
    ebitda, subs, da = (
        {"2024": 25_000.0, "2025": 28_000.0},
        4_000.0,
        {"2024": -9_000.0, "2025": -9_500.0},
    )
    ebit = {"2024": 20_000.0, "2025": ebit_2025}
    cells = {}
    for c, p in zip((3, 4), ("2024", "2025"), strict=False):
        col = "CD"[c - 3]
        cells.update({(33, c): ebitda[p], (34, c): subs, (35, c): f"={col}33+{col}34",
                      (36, c): da[p], (37, c): f"={col}35+{col}36"})
    idx = {"P!EBITDA": _pl(33, ebitda), "P!Субсидии на операционную деятельность":
           _pl(34, {"2024": subs, "2025": subs}), "P!Амортизация": _pl(36, da),
           "P!Операционная прибыль (EBIT)": _pl(37, ebit)}
    return controls._identity_control(
        "I06", "EBIT = EBITDA - амортизация", idx["P!Операционная прибыль (EBIT)"],
        [("EBITDA", idx["P!EBITDA"], 1.0), ("амортизация", idx["P!Амортизация"], None)], "EBIT",
        model=_ModelPL(cells), idx=idx)


def test_identity_gap_explained_by_items_inside_the_formula_is_not_a_violation():
    res = _ebit_case(22_500.0)
    # Разница целиком равна строке из формулы - это пояснение, а не сигнал.
    assert res.status == controls.CALC and res.explained
    assert "Субсидии на операционную деятельность" in res.detail


def test_identity_gap_larger_than_formula_items_stays_a_violation():
    # Субсидии объясняют 4 000, а в 2025 году разница 4 100: ошибка остаётся ошибкой.
    res = _ebit_case(22_600.0)
    assert res.status == controls.BROKEN


def test_equity_subrow_inside_the_liabilities_total_is_not_double_counted():
    """Эталон компания: Пассив = SUM(Обязательства, Капитал), а ролью EQUITY выбрана
    ПОДСТРОКА капитала. Проверка на один шаг её не видела и добавляла капитал
    вторым слагаемым - баланс "не сходился" ровно на эту строку."""
    assets = _balance_row(3, 320_875.0)
    liab = _balance_row(12, 320_875.0)
    share_capital = _balance_row(20, 215_000.0)
    model = _ModelB({(12, 3): "=SUM(C13,C19)", (19, 3): "=SUM(C20:C21)"})
    roles = _roles(ASSETS=assets, LIABILITIES=liab, EQUITY=share_capital)
    res = [r for r in controls.integrity_controls(model, {}, roles) if r.code == "I01"][0]
    assert res.status == controls.OK and "уже включает капитал" in res.detail


def test_rollforward_with_flows_from_another_sheet_checks_only_continuity():
    """Остатки из графика долга, а движение - из ОДДС: состав разложить нельзя,
    но перенос остатка проверить можно."""
    roles = _roles(DEBT_BOP=_series("Debt", "BOP", {"2018": 61_000.0, "2019": 57_500.0}),
                   DEBT_EOP=_series("Debt", "EOP", {"2018": 57_500.0, "2019": 53_181.0}),
                   DEBT_DRAW=_series("CF", "FLOW", {"2018": 61_000.0, "2019": 0.0}),
                   DEBT_REPAY=_series("CF", "FLOW", {"2018": -4_375.0, "2019": -5_399.0}))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I09"][0]
    assert res.status != controls.BROKEN
    assert "перенос остатка сходится" in res.detail and "другого листа" in res.detail


def test_identity_across_sheets_is_not_declared_a_violation():
    """EBIT из одного отчёта против EBITDA и амортизации из другого: постоянная
    дельта - это разный состав показателя, а не ошибка модели."""
    roles = _roles(EBIT=_series("BS_PL", "FLOW", {"2018": 19_510.0}),
                   EBITDA=_series("Outputs", "FLOW", {"2018": 15_510.0}),
                   DA=_series("Outputs", "FLOW", {"2018": 0.0}))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I06"][0]
    assert res.status == controls.PARTIAL and "с разных листов" in res.detail


def test_balance_violation_is_not_softened_by_sheet_split():
    """Актив и пассив на разных листах - обычная компоновка модели. Баланс
    обязан сходиться всегда, поэтому I01 не смягчается до ЧАСТИЧНЫХ ДАННЫХ."""
    assets = _balance_row(6, 1000.0)
    liab = _balance_row(12, 900.0)
    liab["sheet"] = "Свод"
    res = [
        r
        for r in controls.integrity_controls(
            _ModelB({}), {}, _roles(ASSETS=assets, LIABILITIES=liab)
        )
        if r.code == "I01"
    ][0]
    assert res.status == controls.BROKEN


def test_effective_tax_rate_is_undefined_in_a_loss_period():
    """Убыток и возврат налога: ebt = прибыль + |налог| даёт малый
    знаменатель и ставку в сотни процентов. Экономически ставка не
    определена - сервис не должен сообщать несуществующее число как
    нарушение (реальный случай: убыток -1.017e6, налог 1.577e6 -> 281.6%)."""
    tax = _rec(sheet="P&L", **{"2029": 1.577e6})
    ni = _rec(sheet="P&L", **{"2029": -1.017e6})
    res = [r for r in controls.integrity_controls(_Model(), {}, _roles(TAX=tax, NET_INCOME=ni))
           if r.code == "I11"][0]
    assert res.status != controls.BROKEN
    assert "281" not in res.detail
    assert "не определена" in res.detail


def test_effective_tax_rate_still_computed_for_profitable_periods():
    """Прибыльные периоды считаются как раньше."""
    tax = _rec(sheet="P&L", **{"2024": 200.0, "2025": 200.0})
    ni = _rec(sheet="P&L", **{"2024": 800.0, "2025": 800.0})
    res = [r for r in controls.integrity_controls(_Model(), {}, _roles(TAX=tax, NET_INCOME=ni))
           if r.code == "I11"][0]
    assert res.status == controls.OK
    assert "20.0%" in res.detail


def _months(n, value, sheet="Output", row=1, sem="FLOW"):
    return _rec(sheet=sheet, row=row, sem=sem, **{f"2024-{m:02d}": value for m in range(1, n + 1)})


def _signal(code, roles):
    return [r for r in controls.risk_signals(_Model(), {}, roles) if r.code == code][0]


def test_debt_to_ebitda_uses_annual_ebitda_on_a_monthly_model():
    """компания: долг делился на EBITDA ОДНОГО месяца - «17.6x ... 80x» вместо ~1.5x."""
    debt = _months(12, 1800.0, row=171, sem="EOP")
    ebitda = _months(12, 100.0, row=97)
    res = _signal("F06", _roles(DEBT_EOP=debt, EBITDA=ebitda))
    assert "2024-12: 1.50x" in res.detail and "LTM" in res.detail
    assert "18.00x" not in res.detail


def test_debt_to_ebitda_is_not_run_rated_before_the_first_full_year():
    """Разгон проекта: EBITDA первого месяца x 12 давала «долг / EBITDA 833x».
    Пока полного года нет, отношение не считается; если полного года нет во
    всём ряду - оценка по периоду с пометкой."""
    debt = _rec(
        sheet="Output",
        row=171,
        sem="EOP",
        **{f"2024-{m:02d}": 1000.0 for m in range(1, 13)},
        **{f"2025-{m:02d}": 1000.0 for m in range(1, 13)},
    )
    ebitda = _rec(
        sheet="Output",
        row=97,
        **{f"2024-{m:02d}": 0.1 if m == 1 else 100.0 for m in range(1, 13)},
        **{f"2025-{m:02d}": 100.0 for m in range(1, 13)},
    )
    res = _signal("F06", _roles(DEBT_EOP=debt, EBITDA=ebitda))
    ratios = res.detail.split("долг / EBITDA:", 1)[1]
    assert "2024-01" not in ratios and "833" not in res.detail
    assert "первые 11 периодов без полного года не считались" in res.detail
    short = _signal(
        "F06",
        _roles(DEBT_EOP=_months(6, 600.0, row=171, sem="EOP"), EBITDA=_months(6, 100.0, row=97)),
    )
    assert "полного года в ряду нет" in short.detail and "0.50x" in short.detail


def test_interest_rate_is_annualized_and_absurd_rate_is_a_base_mismatch():
    # Проценты за месяц 20 при долге 1200: 1.67% в месяц = 20% годовых, как заявлено.
    base = _months(3, 1200.0, sheet="Debt", row=5, sem="EOP")
    interest = _months(3, 20.0, sheet="Debt", row=6)
    rate = _rec(
        sheet="Debt", row=7, sem="RATE", units="%", **{f"2024-0{m}": 0.2 for m in (1, 2, 3)}
    )
    res = controls._interest_control("I10", "t", _Model(), _roles(INTEREST=interest, DEBT_BOP=base,
                                                                  INTEREST_RATE=rate))
    assert res.status == controls.OK and "20.0%" in res.detail
    # Проценты за год больше остатка (компания «141-449%»): не завышенная ставка, а не та база.
    tiny = _months(3, 50.0, sheet="Debt", row=5, sem="EOP")
    res = controls._interest_control("I10", "t", _Model(), _roles(INTEREST=interest, DEBT_BOP=tiny,
                                                                  INTEREST_RATE=rate))
    assert res.status == controls.PARTIAL and "не та" in res.detail
    assert "%" not in res.detail          # абсурдная «ставка» не печатается как факт


def test_impossible_ebitda_margin_is_not_published():
    """компания: «маржа 97 665%» - выручка и EBITDA с разных листов и масштабов."""
    revenue = _rec(sheet="Итоги", row=60, **{"2024": 87.8, "2025": 91.3})
    ebitda = _rec(sheet="Группа", row=300, **{"2024": 20_810.0, "2025": 20_900.0})
    res = _signal("F02", _roles(REVENUE=revenue, EBITDA=ebitda))
    assert "не рассчитана" in res.detail and "%" not in res.detail.split("не рассчитана")[0][-30:]
    assert res.status == controls.CALC


class _SheetF:
    def __init__(self, cells):
        self._c = cells
        self.max_row = max(r for r, _c in cells)
        self.max_col = max(c for _r, c in cells)

    def formula(self, r, c):
        v = self._c.get((r, c))
        return v if isinstance(v, str) else None

    def val(self, r, c):
        v = self._c.get((r, c))
        return None if isinstance(v, str) else v


class _ModelF:
    sheets = []

    def __init__(self, sheets):
        self.by_name = {k: _SheetF(v) for k, v in sheets.items()}
        self.sheetnames = list(sheets)

    def names_for(self, sheet):
        return {}


def test_total_is_not_compared_with_its_own_formula_parts():
    """компания: CAPEX = IaaS CAPEX + DC CAPEX, а I14 сверял итог с каждым слагаемым."""
    model = _ModelF({"Output": {(116, 3): "=C117+C118", (117, 3): -49.74, (118, 3): -16.08}})
    capex = {**_rec(sheet="Output", row=116, y2020=-65.82), "cells": {"y2020": (116, 3)}}
    iaas = _rec(sheet="Output", row=117, y2020=-49.74)
    dc = _rec(sheet="Output", row=118, y2020=-16.08)
    idx = {"Output!CAPEX": capex, "Output!IaaS CAPEX": iaas, "Output!DC CAPEX": dc}
    res = [r for r in controls.integrity_controls(model, idx, _roles(CAPEX=capex))
           if r.code == "I14"][0]
    assert res.status != controls.BROKEN
    assert res.detail.count("входит в формулу") == 2


def test_row_of_a_very_different_size_is_not_the_same_quantity():
    """компания: CAPEX -809 против «Maintenance DC CAPEX» 45.2 - НАРУШЕНО."""
    capex = _rec(sheet="Output", row=116, y2026=-809.2, y2027=-780.0)
    maint = _rec(sheet="Assumptions", row=70, y2026=45.2, y2027=46.0)
    idx = {"Output!CAPEX": capex, "Assumptions!Maintenance DC CAPEX": maint}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=capex))
           if r.code == "I14"][0]
    assert res.status != controls.BROKEN and "по величине отличается" in res.detail


def test_carry_over_between_balances_of_different_sheets_is_not_checked():
    """компания I09: «Лизинг!Долг» против «Итоги!Долг», 1 395 000 против 0.4193."""
    eop = _rec(sheet="Лизинг", row=10, sem="EOP", **{"2023": 1_395_000.0, "2024": 1_200_000.0})
    bop = _rec(sheet="Итоги", row=20, sem="BOP", **{"2023": 0.3, "2024": 0.4193})
    res = [r for r in controls.integrity_controls(_Model(), {}, _roles(DEBT_BOP=bop, DEBT_EOP=eop))
           if r.code == "I09"][0]
    assert res.status == controls.PARTIAL and "разных листов" in res.detail


def test_sum_check_only_for_pure_sums_and_over_the_whole_range():
    # =SUM(C5:C6)-C3 при верном значении 25 давало «сумма диапазона 45 - НАРУШЕНО».
    model = _ModelF({"S": {(3, 3): 10.0, (5, 3): 15.0, (6, 3): 20.0, (7, 3): "=SUM(C5:C6)-C3"}})
    rec = {"sheet": "S", "row": 7, "units": "", "cells": {"2024": (7, 3)},
           "vals": {"2024": (25.0, "C7", 25.0)}}
    assert controls._sum_formula_control("I04", "t", model, rec).status == controls.NO_DATA
    # Диапазон длиннее 500 строк складывается целиком.
    cells = {(r, 3): 1.0 for r in range(1, 801)}
    cells[(801, 3)] = "=SUM(C1:C800)"
    model = _ModelF({"S": cells})
    rec = {"sheet": "S", "row": 801, "units": "", "cells": {"2024": (801, 3)},
           "vals": {"2024": (800.0, "C801", 800.0)}}
    res = controls._sum_formula_control("I04", "t", model, rec)
    # Совпадение суммы с её же диапазоном - не проверка состава: частичный результат.
    assert res.status == controls.PARTIAL and res.periods and "состав" in res.detail
    rec["vals"]["2024"] = (790.0, "C801", 790.0)
    assert controls._sum_formula_control("I04", "t", model, rec).status == controls.BROKEN


def test_series_with_ref_errors_is_marked_and_not_verified():
    """компания: CFO взят из строки 901ф!71 = #REF!-#REF! - это кэш, а не факт."""
    model = _ModelF(
        {"S": {(5, 3): "=#REF!-#REF!", (5, 4): "=#REF!-#REF!", (6, 3): 1.0, (6, 4): 1.0}}
    )
    cfo = {
        **_rec(sheet="S", row=5, y2024=100.0, y2025=110.0),
        "cells": {"y2024": (5, 3), "y2025": (5, 4)},
    }
    res = [r for r in controls.risk_signals(model, {}, _roles(CFO=cfo)) if r.code == "F04"][0]
    assert "#REF!" in res.detail


def test_cash_noise_is_not_a_negative_balance():
    """компания: «остаток» -9e-08 - шум округления, а не отрицательные деньги."""
    cash = _rec(sheet="CF", row=130, sem="EOP", **{"2024": -9.22e-08, "2025": 0.0})
    res = _signal("F08", _roles(CASH_EOP=cash))
    assert res.status == controls.CALC and "отрицательный" not in res.detail


def test_interest_on_average_debt_is_not_a_rate_violation():
    """Кредит выдан в течение года: проценты 150 на средний остаток 1500 = 10%,
    как заявлено. От начального остатка 1000 выходило 15% и ложное НАРУШЕНО."""
    bop = _rec(sheet="Debt", row=5, sem="BOP", y2026=1000.0, y2027=2000.0)
    eop = _rec(sheet="Debt", row=9, sem="EOP", y2026=2000.0, y2027=2000.0)
    interest = _rec(sheet="Debt", row=10, y2026=150.0, y2027=200.0)
    rate = _rec(sheet="Debt", row=11, sem="RATE", units="%", y2026=0.1, y2027=0.1)
    res = controls._interest_control("I10", "t", _Model(), _roles(
        INTEREST=interest, DEBT_BOP=bop, DEBT_EOP=eop, INTEREST_RATE=rate))
    assert res.status == controls.OK and "средний остаток" in res.detail
    # Ни одна база не даёт заявленную ставку - нарушение остаётся.
    wrong = _rec(sheet="Debt", row=10, y2026=400.0, y2027=500.0)
    res = controls._interest_control("I10", "t", _Model(), _roles(
        INTEREST=wrong, DEBT_BOP=bop, DEBT_EOP=eop, INTEREST_RATE=rate))
    assert res.status == controls.BROKEN and "ни с одной базой" in res.detail


def test_change_between_two_negatives_keeps_its_direction():
    """Убыток -10 -> -30 - ухудшение на 200%, а не «+200%»."""
    rec = _rec(y2025=-10.0, y2026=-30.0, y2027=-15.0)
    assert [round(c[1]) for c in controls._changes(rec, ["y2025", "y2026", "y2027"])] == [-200, 50]


def test_debt_to_negative_ebitda_is_not_printed_as_a_ratio():
    """Долг 1000 / EBITDA -50 = «-20.00x»: не нагрузка, а отсутствие покрытия.
    В максимуме F14 такие периоды пропадали - а они худшие."""
    debt = _rec(row=5, sem="EOP", y2026=1000.0, y2027=1000.0)
    ebitda = _rec(row=6, y2026=100.0, y2027=-50.0)
    f06 = _signal("F06", _roles(DEBT_EOP=debt, EBITDA=ebitda))
    assert "-20.00x" not in f06.detail and "EBITDA <= 0 в 1 периодах (y2027)" in f06.detail
    f14 = _signal("F14", _roles(DEBT_EOP=debt, EBITDA=ebitda))
    assert "максимум долг / EBITDA 10.00x" in f14.detail and "начиная с y2027" in f14.detail


def test_same_value_in_unlabeled_thousands_is_compared_not_dropped():
    """Та же строка CAPEX на двух листах, единицы не подписаны ни там, ни там, а
    числа отличаются ровно в 1000 раз - это не «составляющая или другая статья»."""
    capex = _rec(sheet="Output", row=116, units="", y2026=-809.2, y2027=-780.0)
    same = _rec(sheet="CF", row=40, units="", y2026=-809200.0, y2027=-780000.0)
    idx = {"Output!CAPEX": capex, "CF!CAPEX": same}
    res = [r for r in controls.integrity_controls(_Model(), idx, _roles(CAPEX=capex))
           if r.code == "I14"][0]
    assert "при пересчёте в 1000 раз" in res.detail
    assert "составляющая или другая статья" not in res.detail


def test_row_without_units_is_not_rubles():
    """Единица указана только у выручки («тыс. руб.»): раньше пустая единица
    считалась рублями, выручка умножалась на 1000, и верная модель получала
    I05 НАРУШЕНО с дельтой -999 000."""
    roles = _roles(REVENUE=_rec(row=1, units="тыс. руб.", y2025=1000.0),
                   COGS=_rec(row=2, units="", y2025=-600.0),
                   GROSS_PROFIT=_rec(row=3, units="", y2025=400.0))
    res = [r for r in controls.integrity_controls(_Model(), {}, roles) if r.code == "I05"][0]
    assert res.status == controls.OK


def test_retained_earnings_and_f13_rescale_explicit_units():
    """I02 и F13 сравнивали числа как есть: нераспределённая прибыль в тыс. руб.
    против прибыли в млн руб. давала НАРУШЕНО, CAPEX в тыс. против CFO в млн -
    «CAPEX превышает поток»."""
    re_rec = _rec(row=1, sem="EOP", y2025=1000.0, y2026=1500.0)
    ni = _rec(row=2, units="млн руб.", y2025=0.4, y2026=0.5)
    res = [
        r
        for r in controls.integrity_controls(
            _Model(), {}, _roles(RETAINED_EARNINGS=re_rec, NET_INCOME=ni)
        )
        if r.code == "I02"
    ][0]
    assert res.status == controls.OK
    capex = _rec(row=3, y2025=-150.0, y2026=-150.0)
    cfo = _rec(row=4, units="млн руб.", y2025=0.2, y2026=0.2)
    f13 = _signal("F13", _roles(CAPEX=capex, CFO=cfo))
    assert "CAPEX превышает" not in f13.detail


def test_icr_with_negative_ebitda_is_not_coverage():
    """EBITDA -200 при процентах -100: раньше «минимум ICR 2.00» (модуль отношения)."""
    ebitda = _rec(row=1, y2025=-200.0, y2026=300.0)
    interest = _rec(row=2, y2025=-100.0, y2026=-100.0)
    f07 = _signal("F07", _roles(EBITDA=ebitda, INTEREST=interest))
    assert "минимум -2.00 в y2025" in f07.detail and "не покрываются: y2025" in f07.detail


def test_debt_to_ebitda_threshold_is_checked_without_negative_ebitda():
    """Порог проверялся только внутри ветки EBITDA <= 0 (регресс dc38033)."""
    debt = _rec(row=5, sem="EOP", y2026=1000.0, y2027=1000.0)
    ebitda = _rec(row=6, y2026=100.0, y2027=500.0)
    res = [r for r in controls.risk_signals(_Model(), {}, _roles(DEBT_EOP=debt, EBITDA=ebitda),
                                            {"DEBT_EBITDA": 3.0}) if r.code == "F06"][0]
    assert res.status == controls.SIGNAL and "выше порога: y2026" in res.detail


def test_average_of_two_different_debts_is_not_a_base():
    """Начальный остаток одного кредита и конечный остаток всего портфеля на одном
    листе (компания): их среднее - не база. Среднее - только при переносе остатка."""
    bop = _rec(sheet="Debt", row=5, sem="BOP", y2026=0.0, y2027=0.0, y2028=0.0)
    eop = _rec(sheet="Debt", row=9, sem="EOP", y2026=5000.0, y2027=6000.0, y2028=7000.0)
    assert controls._average_rec(bop, eop) is None
    linked = _rec(sheet="Debt", row=5, sem="BOP", y2026=4000.0, y2027=5000.0, y2028=6000.0)
    assert controls._average_rec(linked, eop) is not None


def test_periods_without_interest_are_not_a_zero_rate():
    """компания 2024: кредит ещё не выдан, проценты 0 - было «расчётная 0.0% против
    заявленных 4-7.5%» и I10 НАРУШЕНО."""
    bop = _rec(sheet="Debt", row=5, sem="BOP", y2024=1000.0, y2025=1000.0, y2026=1000.0)
    interest = _rec(sheet="Debt", row=10, y2024=0.0, y2025=100.0, y2026=100.0)
    rate = _rec(sheet="Debt", row=11, sem="RATE", units="%", y2024=0.05, y2025=0.1, y2026=0.1)
    res = controls._interest_control("I10", "t", _Model(), _roles(
        INTEREST=interest, DEBT_BOP=bop, INTEREST_RATE=rate))
    # Ноль, не объяснённый книгой, назван пропуском: аудит по нему снижает статус.
    assert res.status == controls.OK and "y2024: 0.0%" not in res.detail
    assert any("проценты нулевые" in gap for gap in res.gaps)
    assert "в 1 периодах проценты нулевые (y2024)" in res.detail
    zero = _rec(sheet="Debt", row=10, y2024=0.0, y2025=0.0, y2026=0.0)
    res = controls._interest_control("I10", "t", _Model(), _roles(
        INTEREST=zero, DEBT_BOP=bop, INTEREST_RATE=rate))
    assert res.status == controls.PARTIAL and "нулевые во всех" in res.detail


def test_f11_median_of_two_growths_is_their_mean():
    """компания: история из двух ростов (+10% и +20%) - медиана 15%, не больший из них."""
    classes = {"y2022": "ACTUAL", "y2023": "ACTUAL", "y2024": "ACTUAL",
               "y2025": "FORECAST", "y2026": "FORECAST"}
    rev = _rec(classes=classes, y2022=100.0, y2023=110.0, y2024=132.0, y2025=140.0, y2026=150.0)
    f11 = [r for r in controls.risk_signals(_Model(), {}, _roles(REVENUE=rev)) if r.code == "F11"][
        0
    ]
    assert "медиана исторического роста +15.0%" in f11.detail


def test_interest_paid_at_repayment_uses_previous_balance():
    """компания: проценты платятся только в квартале полного погашения, остаток на
    конец там 0. Без строки «на начало» база - остаток на конец прошлого периода."""
    eop = _rec(sheet="Debt", row=9, sem="EOP", q1=1000.0, q2=1000.0, q3=0.0)
    interest = _rec(sheet="Debt", row=10, q1=0.0, q2=0.0, q3=100.0)
    res = controls._interest_control("I10", "t", _Model(), _roles(INTEREST=interest, DEBT_EOP=eop))
    assert res.status != controls.NO_DATA
    assert "остаток на конец прошлого периода" in res.detail and "q3: 10.0%" in res.detail


def test_single_matching_period_is_not_a_rate_violation():
    """компания: проценты и база совпадают в одном квартале (разовая выплата при
    погашении) - НАРУШЕНО по одной точке не ставится."""
    eop = _rec(sheet="Debt", row=9, sem="EOP", q1=1000.0, q2=1000.0, q3=0.0)
    interest = _rec(sheet="Debt", row=10, q1=0.0, q2=0.0, q3=100.0)
    rate = _rec(sheet="Debt", row=11, sem="RATE", units="%", q1=0.03, q2=0.03, q3=0.03)
    res = controls._interest_control("I10", "t", _Model(), _roles(
        INTEREST=interest, DEBT_EOP=eop, INTEREST_RATE=rate))
    assert res.status == controls.PARTIAL and "только в 1 пер." in res.detail


def test_window_is_named_and_fact_losses_are_counted_separately():
    """компания/компания: «отрицательных периодов 0» по прогнозу при убытках в
    факте читалось как противоречие с I11. Окно называется, факт считается отдельно."""
    classes = {"y2023": "ACTUAL", "y2024": "ACTUAL", "y2025": "FORECAST", "y2026": "FORECAST"}
    ni = _rec(classes=classes, y2023=-5.0, y2024=10.0, y2025=12.0, y2026=14.0)
    f03 = [
        r for r in controls.risk_signals(_Model(), {}, _roles(NET_INCOME=ni)) if r.code == "F03"
    ][0]
    assert "на горизонте прогноза y2025 - y2026: отрицательных периодов 0" in f03.detail
    assert "в факте: 1 (y2023)" in f03.detail


def test_single_nonzero_coverage_is_not_called_a_minimum_and_icr_fallback_uses_the_horizon():
    classes = {"y2023": "ACTUAL", "y2024": "ACTUAL", "y2025": "FORECAST", "y2026": "FORECAST"}
    dscr = _rec(classes=classes, sem="RATE", units="x", y2023=0.0, y2024=0.0, y2025=1.4, y2026=0.0)
    f07 = [r for r in controls.risk_signals(_Model(), {}, _roles(DSCR=dscr)) if r.code == "F07"][0]
    assert "единственное ненулевое значение 1.40 в y2025" in f07.detail
    # Свой ICR - только по прогнозу: провал истории (y2023) минимумом не становится.
    ebitda = _rec(classes=classes, y2023=10.0, y2024=100.0, y2025=100.0, y2026=120.0)
    interest = _rec(classes=classes, y2023=-10.0, y2024=-10.0, y2025=-10.0, y2026=-10.0)
    f07 = [r for r in controls.risk_signals(_Model(), {}, _roles(EBITDA=ebitda, INTEREST=interest))
           if r.code == "F07"][0]
    assert (
        "на горизонте прогноза: минимум 10.00 в y2025" in f07.detail and "y2023" not in f07.detail
    )


def test_tax_rate_list_says_how_much_is_shown():
    tax = _rec(**{f"y{y}": 20.0 + (y - 2020) * 5 for y in range(2020, 2029)})
    ni = _rec(**{f"y{y}": 80.0 for y in range(2020, 2029)})
    res = controls._tax_control("I11", "t", _roles(TAX=tax, NET_INCOME=ni))
    assert (
        "(показаны 6 из 9)" in res.detail and "по 9 периодам (минимум 20.0% в y2020" in res.detail
    )


def test_rows_in_different_currencies_are_not_compared():
    """«тыс. USD» и «тыс. руб.» для unit_scale одни «тысячи»: баланс получал
    НАРУШЕНО с пометкой «единицы приведены», хотя пересчёта не было."""
    from finance_context_agent.finance.common import currency_of
    assert [currency_of(u) for u in ("тыс. USD", "млн руб.", "EURm", "руб/USD", "")] == \
        ["USD", "RUB", "EUR", None, None]
    assets = _rec(sem="EOP", units="тыс. USD", y2025=100.0, y2026=110.0)
    liab = _rec(sem="EOP", units="тыс. руб.", y2025=9000.0, y2026=9900.0)
    bad, detail, *_ = controls.identity_check(assets, [("пассивы", liab, 1.0)], "активы")
    assert bad is None and detail.startswith("разные валюты (тыс. USD, тыс. руб.)")
    res = controls._identity_control("I01", "Баланс", assets, [("пассивы", liab, 1.0)], "активы")
    assert res.status == controls.PARTIAL and "не сверялось" in res.detail
    # Долг в долларах на EBITDA в рублях - не коэффициент.
    debt = _rec(sem="EOP", units="млн USD", y2025=10.0, y2026=12.0)
    ebitda = _rec(units="млн руб.", y2025=900.0, y2026=950.0)
    f06 = _signal("F06", _roles(DEBT_EOP=debt, EBITDA=ebitda))
    assert (
        "долг / EBITDA не рассчитан: разные валюты" in f06.detail
        and "x" not in f06.detail.split("||")[-1]
    )
    # Одна валюта в разных масштабах по-прежнему приводится.
    liab_rub = _rec(sem="EOP", units="млн руб.", y2025=0.1, y2026=0.11)
    assets_rub = _rec(sem="EOP", units="тыс. руб.", y2025=100.0, y2026=110.0)
    bad, _d, *_rest, note = controls.identity_check(
        assets_rub, [("пассивы", liab_rub, 1.0)], "активы"
    )
    assert bad == [] and "единицы приведены" in note


def test_f11_needs_at_least_two_historical_changes():
    """Медиана одного исторического изменения - не история: сигнал был у любой
    модели с двумя фактическими годами."""
    classes = {"y2023": "ACTUAL", "y2024": "ACTUAL", "y2025": "FORECAST", "y2026": "FORECAST"}
    rev = _rec(classes=classes, y2023=100.0, y2024=103.0, y2025=130.0, y2026=160.0)
    f11 = _signal("F11", _roles(REVENUE=rev))
    assert f11.status == controls.CALC and "в факте 1 изменение" in f11.detail


def test_f12_shows_units_and_f13_skips_rows_of_unknown_scale():
    """компания: CAPEX «тыс. руб.» против CFO без подписи - ложное «CAPEX
    превышает операционный поток»; в F12 единиц не было вовсе."""
    capex = _rec(units="тыс. руб.", y2025=-400000.0, y2026=-400000.0)
    cfo = _rec(units="", y2025=900.0, y2026=900.0)
    roles = _roles(CAPEX=capex, CFO=cfo)
    f12, f13 = _signal("F12", roles), _signal("F13", roles)
    assert "CAPEX: -400 000 -> -400 000 (тыс. руб., лист «S»)" in f12.detail
    assert "CFO: 900 -> 900 (единицы не указаны, лист «S»)" in f12.detail
    assert "с разных листов" not in f12.detail
    assert (
        "превышает" not in f13.detail
        and "не сопоставлялись: единицы указаны только у одной" in f13.detail
    )
    # В одних единицах сравнение остаётся.
    cfo_k = _rec(units="тыс. руб.", y2025=300000.0, y2026=300000.0)
    assert (
        "CAPEX превышает операционный поток"
        in _signal("F13", _roles(CAPEX=capex, CFO=cfo_k)).detail
    )


def test_f06_names_its_debt_row_and_f02_absurd_margin_is_not_a_model_error():
    debt = _rec(sem="EOP", y2025=500.0, y2026=400.0)
    roles = _roles(NET_DEBT=debt)
    roles["NET_DEBT"].key = "Output!Net Debt"
    assert "чистый долг «Output!Net Debt»" in _signal("F06", roles).detail
    rev = _rec(y2025=10.0, y2026=12.0)
    ebitda = _rec(y2025=900.0, y2026=950.0)
    f02 = _signal("F02", _roles(REVENUE=rev, EBITDA=ebitda))
    assert "маржа EBITDA не рассчитана" in f02.detail and "не ошибка модели" in f02.detail


def test_interest_rate_and_icr_are_not_computed_across_currencies():
    eop = _rec(
        sheet="Debt", row=9, sem="EOP", units="млн USD", y2024=100.0, y2025=100.0, y2026=100.0
    )
    interest = _rec(sheet="Debt", row=10, units="млн руб.", y2024=700.0, y2025=700.0, y2026=700.0)
    res = controls._interest_control("I10", "t", _Model(), _roles(INTEREST=interest, DEBT_EOP=eop))
    assert res.status == controls.PARTIAL and "разные валюты" in res.detail
    ebitda = _rec(units="млн USD", y2024=50.0, y2025=60.0, y2026=70.0)
    f07 = _signal("F07", _roles(EBITDA=ebitda, INTEREST=interest))
    assert "ICR не рассчитан: разные валюты" in f07.detail and "минимум" not in f07.detail


def test_f06_label_follows_the_row_actually_used():
    debt = _rec(sem="EOP", y2025=500.0, y2026=400.0)
    roles = _roles(DEBT_EOP=debt, NET_DEBT=None)
    roles["DEBT_EOP"].key = "Кредиты!Остаток долга"
    assert "долг на конец периода «Кредиты!Остаток долга»" in _signal("F06", roles).detail



def test_rows_of_different_companies_are_not_the_same_quantity():
    """компания I07/I14: «Компания В» против другой компании - не НАРУШЕНО."""
    from finance_context_agent.finance import roles
    from tests.test_model_groups import _group_model
    model, idx = _group_model()
    da = roles.RoleMatch(
        "DA", "Компания А!Амортизация", 100.0, "HIGH", [], idx["Компания А!Амортизация"]
    )
    res = [r for r in controls.integrity_controls(model, idx, {"DA": da}) if r.code == "I07"][0]
    assert res.status != controls.BROKEN
    assert "другой компании или сценария" in res.detail




def test_wider_window_does_not_hide_what_was_visible_after_today():
    """Прошедшие без пометки периоды входят в расчёт, но не разбавляют сигнал."""
    classes = {"y1": "LIKELY_ACTUAL", "y2": "LIKELY_ACTUAL", "y3": "LIKELY_ACTUAL",
               "y4": "LIKELY_FORECAST", "y5": "LIKELY_FORECAST"}
    repay = _rec(classes=classes, y1=-100.0, y2=-100.0, y3=-100.0, y4=-90.0, y5=-10.0)
    f09 = _signal("F09", _roles(DEBT_REPAY=repay))
    assert f09.status == controls.SIGNAL and "y4" in f09.lead
    revenue = _rec(classes=classes, y1=100.0, y2=100.0, y3=100.0, y4=100.0, y5=100.0)
    ebitda = _rec(classes=classes, y1=10.0, y2=10.0, y3=10.0, y4=14.0, y5=10.5)
    f02 = _signal("F02", _roles(REVENUE=revenue, EBITDA=ebitda))
    assert f02.status == controls.SIGNAL


def _integrity(code, idx, roles, model=None):
    return next(r for r in controls.integrity_controls(model or _Model(), idx, roles)
                if r.code == code)


@pytest.mark.parametrize(("dividends", "status"), [
    ({"2023": 0.0, "2024": 0.0, "2025": 0.0}, "NOT_APPLICABLE"),
    ({"2023": 0.0, "2024": None, "2025": 0.0}, "CALC"),
    ({"2023": 0.0, "2024": 0.0, "2025": 40.0}, "OK"),
    (None, "NOT_APPLICABLE"),
])
def test_zero_dividends_are_nothing_to_check_only_when_every_value_is_known(dividends, status):
    retained = _rec(sem="EOP", **{"2023": 100.0, "2024": 150.0, "2025": 180.0})
    profit = _rec(**{"2023": 40.0, "2024": 50.0, "2025": 70.0})
    roles = _roles(RETAINED_EARNINGS=retained, NET_INCOME=profit)
    if dividends is not None:
        roles |= _roles(DIVIDENDS=_rec(row=4, **dividends))
    result = _integrity("I12", {}, roles)
    assert result.status == getattr(controls, status)


@pytest.mark.parametrize("live", [0, 2])
def test_typed_scenario_blocks_do_not_take_the_role_or_argue_with_the_live_one(live):
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _blocks, _rows

    kinds = ["copy"] * 3
    kinds[live] = "live"
    model, idx = _blocks(kinds, start=60)
    best = R.resolve_roles(model, idx)["CAPEX"][0]
    assert best.rec["row"] == _rows(60, live)[3]
    result = _integrity("I14", idx, {"CAPEX": best}, model)
    assert result.status != controls.BROKEN
    assert " ".join([result.detail, *result.gaps]).count("вписанный вариант") == 2
    # Настоящее расхождение с другим листом при сценариях остаётся.
    idx["Отчёт!Capex"] = _rec(sheet="Отчёт", row=4, **{"2024": 90.0, "2025": 95.0})
    result = _integrity("I14", idx, {"CAPEX": best}, model)
    assert result.status == controls.BROKEN and "Отчёт!Capex" in result.rows


def test_one_label_repeated_without_its_block_is_compared_as_before():
    first = _rec(row=3, **{"2025": 500.0})
    second = _rec(row=40, **{"2025": 620.0})
    idx = {"S!Capex [стр.3]": first, "S!Capex [стр.40]": second}
    assert _integrity("I14", idx, _roles(CAPEX=first)).status == controls.BROKEN


def test_equal_credit_blocks_stay_tranches():
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _blocks

    model, idx = _blocks(["live", "other", "other"])
    for rec in idx.values():
        rec["time_semantics"] = "EOP" if "на конец" in rec["primary"] else "FLOW"
    assert R.resolve_roles(model, idx)["DEBT_EOP"][0].tranches == 3


@pytest.mark.parametrize(("other", "gap", "status"), [
    ({"2024": -10.0, "2025": -20.0}, [0.0, 0.0], "OK"),
    ({"2024": -10.0, "2025": -23.0}, [0.0, -3.0], "BROKEN"),
])
def test_gap_of_reports_with_mirrored_signs_is_not_doubled(other, gap, status):
    anchor = _rec(sheet="A", **{"2024": 10.0, "2025": 20.0})
    idx = {"A!Capex": anchor, "B!Capex": _rec(sheet="B", **other)}
    trace = {}
    token = controls.calculation.set(trace)
    try:
        result = _integrity("I14", idx, _roles(CAPEX=anchor))
    finally:
        controls.calculation.reset(token)
    series = {side: {} for side in ("left", "right", "gap")}
    for key, args in trace.items():
        audit._compare(series, key, *args)
    assert result.status == getattr(controls, status)
    assert [p["value"] for p in series["gap"].values()] == gap
    assert [p["value"] for p in series["right"].values()] == list(other.values())


def test_credits_that_start_alike_in_every_row_stay_tranches():
    """Терять транш опаснее, чем сложить сценарии одного долга."""
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _blocks

    model, idx = _blocks(["live", "copy", "copy"])
    for rec in idx.values():
        rec["time_semantics"] = "EOP" if "на конец" in rec["primary"] else "FLOW"
    assert R.resolve_roles(model, idx)["DEBT_EOP"][0].tranches == 3


def test_credits_with_one_equal_drawdown_stay_tranches():
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _credits

    model, idx = _credits()
    for rec in idx.values():
        rec["time_semantics"] = "EOP" if "на конец" in rec["primary"] else "FLOW"
    assert R.resolve_roles(model, idx)["DEBT_EOP"][0].tranches == 3


@pytest.mark.parametrize(("kinds", "status", "said"), [
    (("copy", "copy"), "PARTIAL", "расходится в 1 из 2"),
    (("live", "live"), "BROKEN", None),
    (("live", "other"), "BROKEN", None),
    (("copy", "other"), "BROKEN", None),
])
def test_only_typed_variants_with_shared_history_are_not_compared(kinds, status, said):
    from tests.test_model_groups import _blocks, _rows, _set

    model, idx = _blocks(list(kinds))
    first, second = (idx[f"Расчёт!Capex [стр.{_rows(10, n)[3]}]"] for n in (0, 1))
    if second["vals"]["2025"][0] == first["vals"]["2025"][0]:
        _set(second, "2025", 99.0)
    if "other" in kinds:  # та же величина по порядку, но история другая
        _set(second, "2024", 60.0)
        _set(second, "2025", 99.0)
    result = _integrity("I14", idx, _roles(CAPEX=first), model)
    assert result.status == getattr(controls, status)
    text = " ".join([result.detail, *result.gaps])
    assert ("вписанный вариант" in text) == bool(said)
    assert (said or "") in text


@pytest.mark.parametrize(("values", "status", "said"), [
    ({"2023": 40.0, "2024": 0.0, "2025": 0.0}, "CALC", "сверять не с чем: 2023"),
    ({"2023": "#REF!", "2024": 0.0, "2025": 0.0}, "CALC", "известны не за все периоды"),
    ({"2023": "", "2024": 0.0, "2025": 0.0}, "NOT_APPLICABLE", "за 2024–2025 только нули"),
    ({"2023": 0.0, "2024": 0.0, "2025": 0.0}, "NOT_APPLICABLE", "за 2023–2025 только нули"),
])
def test_the_whole_dividend_row_decides_that_nothing_was_paid(values, status, said):
    retained = _rec(sem="EOP", **{"2023": 100.0, "2024": 150.0, "2025": 220.0})
    profit = _rec(**{"2023": 40.0, "2024": 50.0, "2025": 70.0})
    dividends = _rec(row=4, **values)
    for period, (value, cell, raw) in dividends["vals"].items():
        if isinstance(value, str):
            dividends["vals"][period] = (None, cell, raw)
    roles = _roles(RETAINED_EARNINGS=retained, NET_INCOME=profit, DIVIDENDS=dividends)
    result = _integrity("I12", {}, roles)
    assert result.status == getattr(controls, status) and said in result.detail


def test_a_penalised_copy_is_logged_once_per_role(caplog):
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _blocks

    model, idx = _blocks(["live", "copy", "copy"])
    with caplog.at_level("INFO", logger="finance_context_agent"):
        R.resolve_roles(model, idx)
    lines = [m for m in caplog.messages if "step=typed_copy" in m and "role=CAPEX " in m]
    assert len(lines) == 1


def test_a_typed_block_right_under_the_live_one_is_named_not_broken():
    from finance_context_agent.finance import roles as R
    from tests.test_model_groups import _packed, _packed_block, _stray

    model, idx = _packed([_packed_block(True), _packed_block(False), _stray("Монтаж")])
    best = R.resolve_roles(model, idx)["CAPEX"][0]
    result = _integrity("I14", idx, {"CAPEX": best}, model)
    assert result.status != controls.BROKEN
    assert "вписанный вариант" in " ".join([result.detail, *result.gaps])
