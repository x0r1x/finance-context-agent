"""Определение ролей строк: словарь - только один из сигналов."""
from finance_context_agent.finance import common, model_index, roles


def test_roles_found_on_demo_model():
    model, idx = _idx()
    found = roles.accepted_roles(roles.resolve_roles(model, idx))
    assert found["REVENUE"].key == "P&L!Выручка"
    assert found["EBITDA"].key == "P&L!EBITDA"
    assert found["DEBT_EOP"].key == "ProjCF!Долг на конец"
    assert found["DEBT_BOP"].key == "ProjCF!Долг на начало"
    assert found["DSCR"].key == "Covenants!DSCR"


def test_roll_forward_link_is_used_as_evidence():
    """Пара «остаток на начало / на конец» опознаётся по переносу остатка,
    а не только по подписи."""
    model, idx = _idx()
    match = roles.accepted_roles(roles.resolve_roles(model, idx))["DEBT_EOP"]
    assert any("переносом остатка" in s for s in match.signals)
    assert match.confidence == "HIGH"


def test_threshold_row_is_not_the_metric():
    """«Мин DSCR» - порог ковенанта, а не сам коэффициент."""
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)["DSCR"]
    assert all("Мин" not in m.key for m in candidates)


def test_unit_and_semantics_veto_wrong_candidate():
    """Строка «Выручка, %» в процентах и со семантикой ставки не может быть выручкой."""
    idx = {
        "S!Выручка": {"sheet": "S", "row": 5, "units": "тыс. руб.", "time_semantics": "FLOW",
                      "cells": {}, "vals": {}, "alias_of": None},
        "S!Выручка, доля рынка": {"sheet": "S", "row": 6, "units": "%", "time_semantics": "RATE",
                                  "cells": {}, "vals": {}, "alias_of": None},
    }

    class _Model:
        sheetnames = ["S"]
        by_name = {}

        def names_for(self, sheet):
            return {}

    best = roles.resolve_roles(_Model(), idx)["REVENUE"]
    assert best[0].key == "S!Выручка"
    assert all("доля" not in m.key for m in best)


def test_ambiguous_roles_are_reported_for_llm():
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)
    ambiguous = roles.ambiguous_roles(candidates)
    accepted = roles.accepted_roles(candidates)
    # Роль либо принята кодом, либо вынесена на подтверждение - молча не теряется.
    for role, matches in candidates.items():
        if matches:
            assert role in accepted or role in ambiguous


def test_confirmation_prompt_lists_only_ambiguous_roles():
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)
    prompt = roles.render_confirmation_prompt("книга", candidates)
    ambiguous = roles.ambiguous_roles(candidates)
    assert prompt and all(f"## {code} " in prompt for code in ambiguous)
    # Уверенные роли переспрашивать не нужно.
    assert "## REVENUE " not in prompt
    # У каждого кандидата есть адресуемое имя (в обратных кавычках) и основание:
    # конкретная строка не фиксируется - состав спорных ролей зависит от модели.
    for _code, matches in ambiguous.items():
        for m in matches:
            assert f"`{m.key}`" in prompt
    assert "подпись" in prompt


def test_confirmation_is_applied_and_rejection_clears_role():
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)
    updated = roles.apply_confirmations(candidates, {"DA": "P&L!Амортизация", "CAPEX": "нет"})
    accepted = roles.accepted_roles(updated, ("HIGH", "MEDIUM", roles.CONFIRMED))
    assert accepted["DA"].key == "P&L!Амортизация"
    assert accepted["DA"].confidence == roles.CONFIRMED
    assert "подтверждён LLM" in accepted["DA"].evidence
    assert "CAPEX" not in accepted and not updated["CAPEX"]


def test_answer_outside_candidates_is_ignored():
    """LLM не может назначить ролью строку, которой нет в индексе."""
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)
    updated = roles.apply_confirmations(candidates, {"DA": "Выдуманный!Показатель"})
    assert all(m.confidence != roles.CONFIRMED for m in updated["DA"])


def test_debt_roles_are_taken_from_one_sheet():
    """Остаток, выборка и погашение должны описывать ОДИН график долга: иначе у
    контроля I09 не останется общих периодов (годовой лист против квартального)."""
    model, idx = _idx()
    found = roles.accepted_roles(roles.resolve_roles(model, idx))
    group = [found[c].rec["sheet"] for c in ("DEBT_BOP", "DEBT_EOP", "DEBT_DRAW", "DEBT_REPAY")
             if c in found]
    assert len(group) == 4 and len(set(group)) == 1


def test_short_labels_are_matched_as_weak_synonyms():
    """«Капитал», «Привлечение», «Остаток на конец» - реальные подписи моделей;
    они короче словарных фраз и раньше не находились вовсе."""
    model, idx = _idx()
    candidates = roles.resolve_roles(model, idx)
    assert any(m.key == "Balance!Капитал" for m in candidates["EQUITY"])
    assert any(m.key.startswith("Debt!Остаток на конец") for m in candidates["DEBT_EOP"])
    assert any(m.key.endswith("Привлечение") or m.key.endswith("Выдача")
               for m in candidates["DEBT_DRAW"])


def test_llm_metrics_localize_roles_the_dictionary_missed():
    """Типизация строк из шага 03 - это локализация ролей самой LLM. Без неё
    «Итого» на листе баланса ролью не становится, и баланс не проверяется."""
    model, idx = _idx()
    metrics = {"Balance!Итого [табл.1]": "assets", "Balance!Итого [табл.2]": "liabilities"}
    candidates = roles.apply_metrics(roles.resolve_roles(model, idx), metrics, idx)
    accepted = roles.accepted_roles(candidates, ("HIGH", "MEDIUM", roles.CONFIRMED))
    assert accepted["ASSETS"].key == "Balance!Итого [табл.1]"
    assert accepted["ASSETS"].source == "llm"
    assert roles.LLM_SIGNAL in accepted["ASSETS"].evidence


def test_llm_cannot_name_a_ratio_row_as_a_money_metric():
    """Вето остаётся за кодом: несовместимые единицы отклоняются молча."""
    idx = {"S!Доходность": {"sheet": "S", "row": 6, "units": "%", "time_semantics": "RATE",
                            "cells": {}, "vals": {}, "alias_of": None}}

    class _M:
        sheetnames = ["S"]
        by_name = {}

        def names_for(self, sheet):
            return {}

    candidates = roles.apply_metrics(roles.resolve_roles(_M(), idx), {"S!Доходность": "cfo"}, idx)
    assert not candidates["CFO"]


def test_code_confidence_is_not_overridden_by_llm():
    """Там, где резолвер уверен, мнение LLM не переопределяет выбор."""
    model, idx = _idx()
    candidates = roles.apply_metrics(roles.resolve_roles(model, idx),
                                     {"P&L!Объём продаж": "revenue"}, idx)
    assert candidates["REVENUE"][0].key == "P&L!Выручка"
    assert candidates["REVENUE"][0].source == "code"


# ---------------------------------------------------------------------------
# Ничья кандидатов (найдено на эталонной книге): одна и та же величина
# присутствует и в отчёте, и в сводном листе, поэтому совпадение оценок -
# норма, а не признак неоднозначности. Раньше любая ничья давала LOW, и роль
# не использовалась ни в одном обязательном контроле.
# ---------------------------------------------------------------------------

def _match(key, sheet, score, signals, vals, units="млн руб."):
    rec = {"sheet": sheet, "table_id": 1, "row": 1, "units": units,
           "time_semantics": "FLOW", "period_class": {}, "cells": {}, "percent": False,
           "vals": {p: (v, "C1", v) for p, v in vals.items()}}
    return roles.RoleMatch("REVENUE", key, score, "LOW", list(signals), rec)


def test_twin_rows_in_two_statements_do_not_block_the_role():
    """Выручка в ОПиУ и в сводном Outputs - одна величина: роль принимается."""
    vals = {"2018": 100.0, "2019": 120.0}
    top = _match("Outputs!Выручка", "Outputs", 155.0,
                 ["подпись: «выручка»", "временная семантика FLOW"], vals)
    other = _match("BS_PL!Выручка", "BS_PL", 155.0,
                   ["подпись: «выручка»", "временная семантика FLOW"], vals)
    assert roles.same_quantity(top, other)
    assert roles._confidence(top, other) != "LOW"
    assert any("та же величина" in s for s in top.signals)


def test_twin_detection_accounts_for_units():
    """Амортизация в ОДДС (млн руб.) и в ОПУ (тыс. руб.) - одна величина."""
    a = _match("CF!Амортизация", "CF", 155.0, ["подпись"], {"2024": 0.06}, units="млн руб.")
    b = _match("P&L!Амортизация", "P&L", 155.0, ["подпись"], {"2024": 60.0}, units="тыс. руб.")
    assert roles.same_quantity(a, b)


def test_different_rows_with_the_same_label_stay_ambiguous():
    """Погашение по двум РАЗНЫМ кредитам - выбор по смыслу, роль остаётся спорной."""
    a = _match("Debt!Погашение банк 1", "Debt", 60.0, ["подпись: «погашение»"],
               {"2018": 100.0, "2019": 100.0})
    b = _match("Debt!Погашение банк 2", "Debt", 60.0, ["подпись: «погашение»"],
               {"2018": 7.0, "2019": 9.0})
    assert not roles.same_quantity(a, b)
    assert roles._confidence(a, b) == "LOW"


def test_llm_cannot_assign_a_flow_row_to_a_balance_role():
    """Вето кода: строка-поток не может стать «остатком на конец»."""
    spec = roles.ROLE_BY_CODE["CASH_EOP"]
    flow = {"sheet": "CF", "units": "млн руб.", "time_semantics": "FLOW",
            "vals": {}, "percent": False}
    assert roles._llm_match(spec, "CF!Поступления", flow) is None
    balance = dict(flow, time_semantics="EOP")
    assert roles._llm_match(spec, "CF!Остаток на конец", balance) is not None


def test_debt_balance_role_rejects_interest_and_cash_rows():
    """«Остаток задолженности по начисленным процентам» и «Баланс денежных
    средств» - не тело долга: подстановка любой из них ломает I09/I10."""
    for label in ("Остаток задолженности по начисленным процентам на начало периода",
                  "Баланс денежных средств на НАЧАЛО ПЕРИОДА"):
        score, _hit = roles._lexical_score(label, roles.ROLE_BY_CODE["DEBT_BOP"])
        assert score <= 0, label


# ---------------------------------------------------------------------------
# Горизонт модели (найдено на компания): реальная модель содержит и прогнозный
# расчёт, и исторические формы отчётности за прошлые годы. Роль, доставшаяся
# историческому листу, не имеет с моделью общих периодов - контроль по ней
# нечем выполнить.
# ---------------------------------------------------------------------------

def _mk(key, sheet, score, periods, sem="FLOW", units="тыс. руб.", conf="LOW"):
    rec = {"sheet": sheet, "table_id": 1, "row": 1, "units": units,
           "time_semantics": sem, "period_class": {}, "percent": False, "cells": {},
           "vals": {p: (1.0, "C1", 1.0) for p in periods}, "alias_of": None}
    return roles.RoleMatch("REVENUE", key, score, conf, ["подпись: «выручка»"], rec)


def test_horizon_is_taken_from_confident_roles():
    """Ядро горизонта - периоды, общие для уверенно опознанных ролей."""
    model_periods = [f"20{y} Q{q}" for y in range(18, 24) for q in range(1, 5)]
    cand = {code: [_mk(f"CF!{code}", "CF", 150.0, model_periods, conf="HIGH")]
            for code in ("REVENUE", "EBITDA", "CASH_EOP", "DEBT_EOP")}
    horizon = roles.model_horizon(cand)
    assert set(model_periods) <= horizon


def test_role_on_a_historical_sheet_yields_to_the_model_horizon():
    """«Income tax» за 2009-2011 уступает налогу в расчёте на 2018-2023."""
    model_periods = [f"20{y}" for y in range(18, 24)]
    old_periods = ["2009", "2010", "2011"]
    cand = {code: [_mk(f"CF!{code}", "CF", 150.0, model_periods, conf="HIGH")]
            for code in ("EBITDA", "CASH_EOP", "DEBT_EOP")}
    cand["TAX"] = [_mk("МСФО!Income tax", "МСФО", 140.0, old_periods),
                   _mk("CF!Налог на прибыль", "CF", 110.0, model_periods)]
    out = roles._apply_horizon(cand, roles.model_horizon(cand))
    assert out["TAX"][0].key == "CF!Налог на прибыль"
    assert any("горизонт" in s for s in out["TAX"][0].signals)


def test_horizon_does_not_override_a_clearly_better_candidate():
    """Квартальный график долга не пересекается с годовой осью по меткам, но
    остаётся правильным выбором: иначе роль достаётся денежным средствам."""
    years = [f"20{y}" for y in range(22, 28)]
    quarters = [f"20{y} Q{q}" for y in (25, 26) for q in range(1, 5)]
    cand = {code: [_mk(f"P&L!{code}", "P&L", 150.0, years, conf="HIGH")]
            for code in ("REVENUE", "EBITDA", "NET_INCOME")}
    # Разрыв как на демо-модели: у строки долга есть и подпись, и перенос
    # остатка, у денежных средств - только подпись.
    cand["DEBT_EOP"] = [_mk("ProjCF!Долг на конец", "ProjCF", 185.0, quarters, sem="EOP"),
                        _mk("CF!ДС на конец", "CF", 90.0, years, sem="EOP")]
    out = roles._apply_horizon(cand, roles.model_horizon(cand))
    assert out["DEBT_EOP"][0].key == "ProjCF!Долг на конец"


def test_horizon_does_not_promote_a_row_with_wrong_semantics():
    """«Потребность в ЧОК» покрывает горизонт, но это поток, а не остаток:
    роль остатка оборотного капитала ей доставаться не должна."""
    years = [f"20{y}" for y in range(18, 24)]
    cand = {code: [_mk(f"CF!{code}", "CF", 150.0, years, conf="HIGH")]
            for code in ("REVENUE", "EBITDA", "CASH_EOP")}
    cand["NWC"] = [_mk("Предпосылки_!Оборотный капитал", "Предпосылки_", 120.0,
                       ["2014", "2015"], sem="BALANCE"),
                   _mk("Предпосылки!Потребность в ЧОК", "Предпосылки", 110.0,
                       years, sem="UNKNOWN")]
    out = roles._apply_horizon(cand, roles.model_horizon(cand))
    assert out["NWC"][0].key == "Предпосылки_!Оборотный капитал"


def test_horizon_promotes_flow_row_with_unrecognised_semantics():
    """У «Чистая прибыль (убыток)» нет слов-признаков потока (семантика
    UNKNOWN). Для роли-потока это не противоречие: иначе прогнозный ОПиУ
    проигрывал историческому «Net income» МСФО (модель компания)."""
    quarters = [f"20{y} Q{q}" for y in range(17, 23) for q in range(1, 5)]
    cand = {code: [_mk(f"CF!{code}", "CF", 150.0, quarters, conf="HIGH")]
            for code in ("REVENUE", "EBITDA", "CASH_EOP")}
    cand["NET_INCOME"] = [
        _mk("МСФО!Net income", "МСФО", 100.0, ["2009", "2010", "2011"], sem="UNKNOWN"),
        _mk("CF!Чистая прибыль (убыток) за кв.", "CF", 75.0, quarters, sem="UNKNOWN"),
    ]
    out = roles._apply_horizon(cand, roles.model_horizon(cand))
    assert out["NET_INCOME"][0].key == "CF!Чистая прибыль (убыток) за кв."


def test_dedup_suffix_does_not_spoil_exact_label_match():
    """Индекс различает одноимённые строки суффиксом « [табл.N]». С ним точное
    «EBITDA» оценивалось как «начинается с» (60 вместо 100): стоило подписи
    повториться на листе, роль терялась."""
    spec = roles.ROLE_BY_CODE["EBITDA"]
    plain = roles._lexical_score(roles._label_of("S!EBITDA"), spec)[0]
    assert roles._lexical_score(roles._label_of("S!EBITDA [табл.2]"), spec)[0] == plain
    assert roles._lexical_score(roles._label_of("S!EBITDA [табл.2] [стр.72]"), spec)[0] == plain


def test_received_dividends_and_tax_balances_are_not_payout_or_debt():
    """«Дивиденды от других компаний» - доход, а не выплата акционерам (I02);
    «Отложенные налоговые активы на начало 2018» - не долг на начало (I09/I10)."""
    lex = roles._lexical_score
    assert lex("Дивиденды от других компаний (сумма)", roles.ROLE_BY_CODE["DIVIDENDS"])[0] < 0
    assert lex("Дивиденды полученные", roles.ROLE_BY_CODE["DIVIDENDS"])[0] < 0
    assert lex("Выплата дивидендов", roles.ROLE_BY_CODE["DIVIDENDS"])[0] > 0
    assert lex("Отложенные налоговые активы на начало 2018", roles.ROLE_BY_CODE["DEBT_BOP"])[0] < 0
    assert lex("Остаток долга на начало периода", roles.ROLE_BY_CODE["DEBT_BOP"])[0] > 0


def test_two_all_zero_rows_are_not_merged_by_values_alone():
    """Совпадение нулей - не доказательство тождества: нулевых строк в модели
    много (незанятые статьи, неактивные сценарии)."""
    a = _mk("S!Резерв А", "S", 90.0, ["2024", "2025"])
    b = _mk("S!Прочее Б", "S", 90.0, ["2024", "2025"])
    for m in (a, b):
        m.rec["vals"] = {p: (0.0, "C1", 0.0) for p in ("2024", "2025")}
    assert not roles.same_quantity(a, b)


def test_identical_labels_stay_one_quantity_even_when_all_zero():
    """«Выплата дивидендов» в двух отчётах - одна строка, а нули это факт
    модели (дивиденды не выплачиваются), а не повод потерять роль."""
    a = _mk("BS!Выплата дивидендов", "BS", 90.0, ["2024", "2025"])
    b = _mk("Outputs!Выплата дивидендов", "Outputs", 90.0, ["2024", "2025"])
    for m in (a, b):
        m.rec["vals"] = {p: (0.0, "C1", 0.0) for p in ("2024", "2025")}
    assert roles.same_quantity(a, b)


def test_percent_row_is_never_the_same_quantity_as_money():
    """0.5% и 0.5 тыс. руб. неразличимы по значению, но это разные величины."""
    a = _mk("S!Маржа", "S", 90.0, ["2024"], units="%")
    b = _mk("S!Прибыль", "S", 90.0, ["2024"], units="тыс. руб.")
    assert not roles.same_quantity(a, b)


def test_bank_loan_balance_named_osz_is_debt():
    """компания: тело кредита - «Кредит компании ... ОСЗ на конец периода»."""
    lex = roles._lexical_score
    assert lex("Кредит компании (проектное финансирование) ОСЗ на конец периода",
               roles.ROLE_BY_CODE["DEBT_EOP"])[0] > 0
    assert (
        lex("Остаток ссудной задолженности на начало периода", roles.ROLE_BY_CODE["DEBT_BOP"])[0]
        > 0
    )


class _NoModel:
    by_name = {}
    sheetnames = []

    def names_for(self, sheet):
        return {}


def _cand(label, values, spec="DEBT_EOP", sem="EOP"):
    rec = {"sheet": "1", "row": 1, "units": "тыс. руб.", "time_semantics": sem, "period_class": {},
           "percent": False, "cells": {}, "alias_of": None,
           "vals": {p: (v, "C1", v) for p, v in values.items()}}
    return roles._candidate(_NoModel(), f"1!{label}", rec, roles.ROLE_BY_CODE[spec],
                            {"semantics": {}, "by_row": {}})


def test_zero_row_loses_to_a_live_row_but_zero_dividends_are_a_fact():
    """компания: роль долга доставалась нулевой строке «Долг» при живом кредите компания."""
    zero = _cand("Долг на конец периода", {"2026": 0.0, "2027": 0.0})
    live = _cand("Кредит компании ОСЗ на конец периода", {"2026": 5.0e6, "2027": 7.0e6})
    assert live.score > zero.score and roles.ZERO_ROW_SIGNAL in zero.signals
    div = _cand("Выплата дивидендов", {"2026": 0.0}, spec="DIVIDENDS", sem="FLOW")
    assert roles.ZERO_ROW_SIGNAL not in div.signals


def test_penalty_signals_do_not_confirm_a_role():
    """Точная подпись и штраф за единицы (100 - 40 = 60) принимались без LLM."""
    m = _mk("S!Выручка", "S", 60.0, ["2024"])
    m.signals = ["подпись: «выручка»", "единицы «%» не соответствуют роли"]
    assert roles._confidence(m, None) == "LOW"
    m.signals = ["подпись: «выручка»", "временная семантика FLOW"]
    assert roles._confidence(m, None) == "MEDIUM"


def test_interest_rate_role_prefers_the_effective_rate_and_rejects_key_rate():
    """компания: проценты сравнивались с базовой ставкой 20.7%, а начисление идёт по
    средневзвешенной (~0.5% при покрытии эскроу) - «занижены в 50 раз» было ложным."""
    base = _cand("Базовая процентная ставка", {"2026": 0.207}, spec="INTEREST_RATE", sem="RATE")
    eff = _cand("Средневзвешенная ставка", {"2026": 0.005}, spec="INTEREST_RATE", sem="RATE")
    assert eff is not None and base is not None and eff.score > base.score
    assert _cand("Ключевая ставка ЦБ РФ", {"2026": 0.16}, spec="INTEREST_RATE", sem="RATE") is None
    assert (
        _cand("Базовая ставка - Спред к КС ЦБ РФ", {"2026": 0.03}, spec="INTEREST_RATE", sem="RATE")
        is None
    )


def test_role_matched_only_by_section_prefix_is_rejected():
    """компания: «CF from Operations IaaS CAPEX» (раздел + строка) стала CFO."""
    capex_row = _cand("CF from Operations IaaS CAPEX", {"2024": -49.7}, spec="CFO", sem="FLOW")
    assert capex_row is not None          # без подписи самой строки - как раньше
    rec = {"sheet": "A", "row": 60, "units": "", "time_semantics": "FLOW", "period_class": {},
           "percent": False, "cells": {}, "alias_of": None, "primary": "IaaS CAPEX",
           "vals": {"2024": (-49.7, "C60", -49.7)}}
    ctx = {"semantics": {}, "by_row": {}}
    cfo = roles.ROLE_BY_CODE["CFO"]
    assert roles._candidate(_NoModel(), "A!CF from Operations IaaS CAPEX", rec, cfo, ctx) is None
    # «Итого» в разделе операционного потока - законный CFO.
    rec = {**rec, "primary": "Итого"}
    assert (
        roles._candidate(_NoModel(), "A!Cash flow from operations Итого", rec, cfo, ctx) is not None
    )


def test_llm_row_naming_another_role_is_rejected():
    """компания: «компания!Оборотный капитал компании» принят за долг -> долг/EBITDA -0.02x."""
    rec = {"sheet": "компания", "units": "тыс. руб.", "time_semantics": "UNKNOWN", "vals": {}}
    debt = roles.ROLE_BY_CODE["DEBT_EOP"]
    assert roles._llm_match(debt, "компания!Оборотный капитал компании", rec) is None
    assert roles._llm_match(debt, "компания!Выручка от реализации", rec) is None
    assert roles._llm_match(debt, "компания!Total Debt", rec) is not None


class _StubModel:
    sheetnames = ["Cash flow"]
    sheets = []
    by_name = {}

    def names_for(self, sheet):
        return {}


def _row(sheet, row, primary, sem, value):
    return {
        "sheet": sheet,
        "row": row,
        "units": "руб.",
        "time_semantics": sem,
        "primary": primary,
        "cells": {"2029": (row, 5)},
        "vals": {"2029": (value, f"E{row}", value)},
        "alias_of": None,
    }


def test_debt_flows_come_from_the_same_loan_as_the_balance():
    """компания: остаток - «Кредит компании (проектное финансирование)», а
    выборка и погашение - «Бридж кредит компания» (нулевые): F09 «погашений нет»."""
    pf, br = "Кредит компании (проектное финансирование)", "Бридж кредит компания"
    idx = {}
    for sec, base, v in ((pf, 99, 1e6), (br, 105, 0.0)):
        idx[f"Cash flow!{sec} Привлечение кредита"] = _row(
            "Cash flow", base + 1, "Привлечение кредита", "FLOW", v
        )
        idx[f"Cash flow!{sec} Погашение кредита"] = _row(
            "Cash flow", base + 2, "Погашение кредита", "FLOW", -v
        )
        idx[f"Cash flow!{sec} ОСЗ на конец периода"] = _row(
            "Cash flow", base + 3, "ОСЗ на конец периода", "EOP", v
        )
    found = roles.resolve_roles(_StubModel(), idx)
    assert found["DEBT_EOP"][0].key.startswith(f"Cash flow!{pf}")
    assert found["DEBT_REPAY"][0].key == f"Cash flow!{pf} Погашение кредита"
    assert found["DEBT_DRAW"][0].key == f"Cash flow!{pf} Привлечение кредита"
    assert any("тот же кредит" in s for s in found["DEBT_REPAY"][0].signals)


def test_old_value_on_a_cover_letter_is_not_the_metric():
    """компания: LLCR взят из «Сопр.письмо!LLCR (было)» при расчётном LLCR на листе."""
    idx = {"Сопр.письмо!LLCR (было)": _row("Сопр.письмо", 5, "LLCR (было)", "RATE", 1.4),
           "Финмодель!LLCR проекта": _row("Финмодель", 190, "LLCR проекта", "RATE", 1.3)}
    for rec in idx.values():
        rec["units"] = "x"
    found = roles.resolve_roles(_StubModel(), idx)
    assert found["LLCR"][0].key == "Финмодель!LLCR проекта"


def test_corkscrew_balance_keeps_its_roll_forward_evidence():
    """компания: долг «лесенкой» без строки «на
    начало» - на прошлый остаток ссылаются только проценты. Ссылка из следующего
    периода остаётся признаком остатка (без неё роль остатка пропадала), но не
    называется «переносом остатка»."""
    cells = [[2, c, None, str(2020 + c)] for c in range(3, 9)]
    cells += [[5, 1, None, "Долг на конец периода"], [6, 1, None, "Выборка кредита"],
              [7, 1, None, "Погашение кредита"], [8, 1, None, "Проценты по кредиту"]]
    for c in range(3, 9):
        col, prev = "ABCDEFGH"[c - 1], "ABCDEFGH"[c - 2]
        cells += [[6, c, None, 100.0], [7, c, None, -50.0],
                  [5, c, f"={prev}5+{col}6+{col}7" if c > 3 else f"={col}6+{col}7", 50.0 * (c - 2)],
                  [8, c, f"={prev}5*0.1" if c > 3 else None, 5.0 * (c - 2)]]
    model = common.Model(
        {
            "file": "x",
            "iterative": False,
            "sheets": [
                {
                    "name": "Debt",
                    "state": "visible",
                    "role": "calc",
                    "max_row": 8,
                    "max_col": 8,
                    "hidden_rows": [],
                    "hidden_cols": [],
                    "merged": [],
                    "comments": [],
                    "cells": cells,
                }
            ],
        }
    )
    _attach(model)
    top = roles.resolve_roles(model, model_index.build_index(model, {}))["DEBT_EOP"][0]
    assert top.key == "Debt!Долг на конец периода"
    assert any("на значение прошлого периода ссылается строка" in s for s in top.signals)
    assert not any("переносом остатка" in s for s in top.signals)


def test_role_on_a_cover_letter_is_left_for_confirmation():
    """компания: другого LLCR нет - строка сопроводительного письма остаётся
    кандидатом, но код её сам не принимает."""
    idx = {"Сопр.письмо!LLCR": _row("Сопр.письмо", 39, "LLCR", "RATE", 1.4)}
    idx["Сопр.письмо!LLCR"]["units"] = "x"
    found = roles.resolve_roles(_StubModel(), idx)
    assert found["LLCR"] and found["LLCR"][0].confidence == "LOW"
    assert "LLCR" not in roles.accepted_roles(found)


# ---------------------------------------------------------------------------
# Пакет R (05.10): роли по снимку контура new5 - ложные «Критические» шли от
# неверно выбранных строк, а не от формул.
# ---------------------------------------------------------------------------

def _lex(label, code):
    return roles._lexical_score(label, roles.ROLE_BY_CODE[code])[0]


def test_wrong_rows_from_the_contour_are_not_role_candidates():
    # Выручка группы - не внутригрупповые обороты; EBITDA и налог - не «EBITDA-налог».
    assert _lex("выручка внутренняя", "REVENUE") < 0
    assert _lex("Выручка", "REVENUE") > 0
    assert _lex("EBITDA-налог на прибыль", "EBITDA") < 0
    assert _lex("EBITDA Группы", "EBITDA") > 0
    assert _lex("EBITDA-налог на прибыль", "TAX") < 0
    # «Капитал» внутри «капитальные затраты/вложения» и «оборотного капитала».
    for label in ("Капитальные затраты в т.ч. НДС", "Платежи по капитальным вложениям (-)",
                  "Изменение оборотного капитала, прочее"):
        assert _lex(label, "EQUITY") < 0, label
    assert _lex("Капитал и резервы", "EQUITY") > 0
    # «д/с», «Д.С.» - деньги, а не долг; основные средства - ни то, ни другое.
    for label, cash in (
        ("Остаток д/с на начало периода", "CASH_BOP"),
        ("Д.С. на начало", "CASH_BOP"),
        ("Остаток д/с на конец периода", "CASH_EOP"),
    ):
        assert _lex(label, cash) > 0, label
        assert _lex(label, cash.replace("CASH", "DEBT")) < 0, label
    pp = "Стоимость ОС на конец периода PP&E, eop"
    assert _lex(pp, "CASH_EOP") < 0 and _lex(pp, "DEBT_EOP") < 0
    assert _lex("Долг на конец периода Debt, eop", "DEBT_EOP") > 0


def test_bare_taxes_label_is_only_a_weak_tax_synonym():
    """«Движение денежных средств Налоги» (185 баллов) обходило «Налог на прибыль»."""
    assert _lex("Налог на прибыль", "TAX") >= 100
    assert 0 < _lex("Движение денежных средств Налоги", "TAX") < 60


def _rmatch(
    role, key, score, units="млн руб.", row=1, signals=("подпись: «x»", "временная семантика FLOW")
):
    sheet = key.split("!", 1)[0]
    rec = {"sheet": sheet, "table_id": 1, "row": row, "units": units, "time_semantics": "FLOW",
           "period_class": {}, "percent": False, "cells": {}, "vals": {}, "alias_of": None}
    return roles.RoleMatch(role, key, score, "MEDIUM", list(signals), rec)


def test_one_row_is_never_both_cash_and_debt():
    out = {"CASH_BOP": [_rmatch("CASH_BOP", "М!Остаток д/с на начало", 85, row=40)],
           "DEBT_BOP": [_rmatch("DEBT_BOP", "М!Остаток д/с на начало", 85, row=40),
                        _rmatch("DEBT_BOP", "Кредит!Долг на начало", 70, row=7)],
           "CASH_EOP": [_rmatch("CASH_EOP", "М!Остаток д/с на конец", 130, row=41)],
           "DEBT_EOP": [_rmatch("DEBT_EOP", "М!Остаток д/с на конец", 130, row=41)]}
    out = roles._cash_is_not_debt(out)
    assert [m.key for m in out["DEBT_BOP"]] == ["Кредит!Долг на начало"]
    assert out["DEBT_EOP"] == [] and out["CASH_EOP"][0].key == "М!Остаток д/с на конец"


def test_roles_follow_the_currency_of_most_roles():
    """компания: отчёты в USD и RUB; деньги на начало в USD, на конец в RUB - не сверялись."""
    out = {"EBITDA": [_rmatch("EBITDA", "RUR!EBITDA", 175, "RUBmn")],
           "DEBT_EOP": [_rmatch("DEBT_EOP", "RUR!Долг на конец", 145, "RUBmn")],
           "EBIT": [_rmatch("EBIT", "RUR!Операционная прибыль", 120, "RUBmn")],
           "CASH_BOP": [_rmatch("CASH_BOP", "USD!Денежные средства на начало", 107, "USDmn"),
                        _rmatch("CASH_BOP", "RUR!Денежные средства на начало", 93, "RUBmn")],
           "DA": [_rmatch("DA", "USD!Амортизация", 112, "USDmn")]}
    out = roles._prefer_main_currency(out)
    assert out["CASH_BOP"][0].key == "RUR!Денежные средства на начало"
    assert out["CASH_BOP"][0].confidence != "LOW"
    assert out["DA"][0].key == "USD!Амортизация"           # другой валюты среди кандидатов нет
    # Поровну валют - большинства нет, ничего не меняется.
    tie = {
        "A": [
            _rmatch("REVENUE", "U!Выручка", 100, "USDmn"),
            _rmatch("REVENUE", "R!Выручка", 90, "RUBmn"),
        ],
        "B": [_rmatch("EBITDA", "R!EBITDA", 100, "RUBmn")],
    }
    tie["A"][0].role = tie["A"][1].role = "REVENUE"
    assert (
        roles._prefer_main_currency({**tie, "C": [_rmatch("DA", "U!DA", 100, "USDmn")]})["A"][0].key
        == "U!Выручка"
    )


def test_profit_and_loss_roles_come_from_one_sheet():
    """компания: EBIT, амортизация, налог - Model; EBITDA - ничья D&I и Model."""
    out = {"EBIT": [_rmatch("EBIT", "Model!Operating profit", 135)],
           "DA": [_rmatch("DA", "Model!Depreciation", 100)],
           "EBITDA": [_rmatch("EBITDA", "D&I!EBITDA", 100), _rmatch("EBITDA", "Model!EBITDA", 100)]}
    assert roles._prefer_same_sheet(out)["EBITDA"][0].key == "Model!EBITDA"
    # Строка со штрафом (скользящая сумма) на лист группы не возвращается.
    out = {
        "EBIT": [_rmatch("EBIT", "Группа!Прибыль от продаж", 165)],
        "EBITDA": [
            _rmatch("EBITDA", "Итоги!EBITDA", 100),
            _rmatch(
                "EBITDA", "Группа!EBITDA", 85, signals=("подпись: «ebitda»", roles.ROLLING_SIGNAL)
            ),
        ],
    }
    assert roles._prefer_same_sheet(out)["EBITDA"][0].key == "Итоги!EBITDA"


def _formula_model(sheets):
    data = [{"name": n, "state": "visible", "role": "calc", "max_row": 400, "max_col": 40,
             "hidden_rows": [], "hidden_cols": [], "merged": [], "comments": [], "percent": [],
             "cells": cells} for n, cells in sheets.items()]
    return common.Model({"file": "книга", "iterative": False, "names": {}, "sheets": data})


def test_rolling_window_sum_is_not_a_flow_for_the_period():
    """компания: Группа!K300 = SUM(H282:K282, H285:K285) - сумма 4 кварталов."""
    from finance_context_agent.finance.sheet_axes import _col_letters as L
    cells = []
    for c in range(8, 16):
        cells += [[282, c, None, 10.0], [285, c, None, 20.0]]
        cells.append(
            [300, c, f"=SUM({L(max(8, c - 3))}282:{L(c)}282,{L(max(8, c - 3))}285:{L(c)}285)", 1.0]
        )
        cells.append([301, c, f"={L(c)}282+{L(c)}285", 30.0])
        cells.append([302, c, f"=SUM({L(c)}282,{L(c)}285)", 30.0])
    # Годовой столбец справа суммирует месяцы той же строки - это не окно.
    cells += [[310, c, None, 1.0] for c in range(20, 32)] + [[310, 3, "=SUM(T310:AE310)", 12.0]]
    model = _formula_model({"Группа": cells})
    def rec(row, cols):
        return {
            "sheet": "Группа",
            "row": row,
            "cells": {f"p{c}": (row, c) for c in cols},
        }  # noqa: E731
    assert roles._rolling_window(model, rec(300, range(8, 16)))
    assert not roles._rolling_window(model, rec(301, range(8, 16)))
    assert not roles._rolling_window(model, rec(302, range(8, 16)))
    assert not roles._rolling_window(model, rec(310, [3]))


def test_default_sheet_name_loses_a_tie_only_next_to_named_sheets():
    """компания: «Лист1!Выручка» и «Модель стр 1!Выручка» - 155:155, выигрывал алфавит."""
    named = _formula_model({"Лист1": [[1, 1, None, "x"]], "Модель стр 1": [[1, 1, None, "x"]]})
    alone = _formula_model({"Лист1": [[1, 1, None, "x"]]})
    assert roles._default_sheet(named, "Лист1") and not roles._default_sheet(named, "Модель стр 1")
    assert not roles._default_sheet(alone, "Лист1")


# ---------------------------------------------------------------------------
# Поправки пакета R по снимку компания (05.10).
# ---------------------------------------------------------------------------

def test_block_total_with_sum_inside_the_formula_is_still_a_total():
    """компания: шаблон скользящей суммы затёр шаблон итога раздела, и итог вида
    «=B10-SUM(B14:B18)+B19» (компания Operating profit) терял 35 баллов."""
    cells = [[r, 2, None, 1.0] for r in range(10, 20)] + [[20, 2, "=B10-SUM(B14:B18)+B19", 5.0]]
    model = _formula_model({"Model": cells})
    rec = {"sheet": "Model", "row": 20, "cells": {"2025": (20, 2)}}
    assert roles._is_block_total(model, rec, roles._row_formulas(model, rec))
    assert not roles._rolling_window(model, rec)


def test_profit_and_loss_sheet_is_chosen_by_majority_and_only_for_near_ties():
    # компания: налог на листе расчёта налога - самый высокий балл, но
    # большинство ролей P&L на IS; EBITDA туда не уезжает.
    out = {"TAX": [_rmatch("TAX", "Taxes!Налог на прибыль", 200)],
           "REVENUE": [_rmatch("REVENUE", "IS!Выручка", 155)],
           "EBIT": [_rmatch("EBIT", "IS!EBIT", 140)],
           "EBITDA": [_rmatch("EBITDA", "IS!EBITDA", 155), _rmatch("EBITDA", "Taxes!EBITDA", 155)]}
    assert roles._prefer_same_sheet(out)["EBITDA"][0].key == "IS!EBITDA"
    # компания: итог раздела формы 901ф (132) не меняется на Cash flow (100) ради листа.
    out = {
        "TAX": [_rmatch("TAX", "Cash flow!Налог на прибыль", 140)],
        "NET_INCOME": [_rmatch("NET_INCOME", "Cash flow!Чистая прибыль", 120)],
        "REVENUE": [
            _rmatch("REVENUE", "901ф!Выручка", 132),
            _rmatch("REVENUE", "Cash flow!Выручка", 100),
        ],
    }
    assert roles._prefer_same_sheet(out)["REVENUE"][0].key == "901ф!Выручка"
    # Скрытый лист не голосует (компания: «в компании» скрыт, отчёт - Summary).
    hidden = ("подпись: «x»", f"{roles.HIDDEN_SHEET_SIGNAL} («в компании»)")
    out = {"TAX": [_rmatch("TAX", "в компании!Налог на прибыль", 200, signals=hidden)],
           "EBIT": [_rmatch("EBIT", "в компании!Прибыль от продаж", 150, signals=hidden)],
           "DA": [_rmatch("DA", "Summary!Амортизация", 120)],
           "NET_INCOME": [_rmatch("NET_INCOME", "Summary!Чистая прибыль", 120)],
           "REVENUE": [_rmatch("REVENUE", "в компании!Выручка", 140, signals=hidden),
                       _rmatch("REVENUE", "Summary!Выручка", 140)]}
    assert roles._prefer_same_sheet(out)["REVENUE"][0].key == "Summary!Выручка"


def test_currency_does_not_override_clearly_better_evidence():
    """компания: долг в RUB с переносом остатка (145) не меняется на USD (114)."""
    out = {"EBIT": [_rmatch("EBIT", "U!EBIT", 113, "USDmn")],
           "DA": [_rmatch("DA", "U!Амортизация", 112, "USDmn")],
           "DEBT_EOP": [_rmatch("DEBT_EOP", "R!Долг на конец", 145, "RUBmn"),
                        _rmatch("DEBT_EOP", "U!Долг на конец", 114, "USDmn")]}
    assert roles._prefer_main_currency(out)["DEBT_EOP"][0].key == "R!Долг на конец"


def test_shared_row_stays_with_the_role_its_label_names():
    # Голая подпись с равными оценками (компания, СВОД) остаётся в обеих ролях.
    out = {"CASH_EOP": [_rmatch("CASH_EOP", "СВОД!Остаток на конец периода", 120, row=23)],
           "DEBT_EOP": [_rmatch("DEBT_EOP", "СВОД!Остаток на конец периода", 120, row=23)]}
    out = roles._cash_is_not_debt(out)
    assert out["DEBT_EOP"][0].key == out["CASH_EOP"][0].key == "СВОД!Остаток на конец периода"
    # При разных оценках строка остаётся у роли с большей.
    out = {"CASH_EOP": [_rmatch("CASH_EOP", "СВОД!Остаток на конец периода", 80, row=23),
                        _rmatch("CASH_EOP", "ОДДС!Денежные средства на конец", 70, row=50)],
           "DEBT_EOP": [_rmatch("DEBT_EOP", "СВОД!Остаток на конец периода", 120, row=23)]}
    out = roles._cash_is_not_debt(out)
    assert out["DEBT_EOP"][0].key == "СВОД!Остаток на конец периода"
    assert out["CASH_EOP"][0].key == "ОДДС!Денежные средства на конец"


def test_more_wrong_rows_from_book_are_not_candidates():
    for code in ("CASH_EOP", "DEBT_EOP"):
        assert _lex("USD/RUB, на конец периода USD/RUB, eop долл/руб USD/RUB", code) < 0, code
    assert _lex("Индекс инвестиций в основной капитал (накопленный) ед.", "EQUITY") < 0
    assert _lex("Итого собственный капитал", "EQUITY") > 0
    assert _lex("Налоги к возмещению", "TAX") < 0
    assert roles._NOTE_SHEET_RE.search("slide4_str") and roles._NOTE_SHEET_RE.search("слайды")


def test_hidden_sheet_loses_a_tie():
    model = _formula_model({"Summary": [[1, 1, None, "x"]], "в компании": [[1, 1, None, "x"]]})
    model.by_name["в компании"].state = "hidden"
    assert roles._hidden_sheet(model, "в компании") and not roles._hidden_sheet(model, "Summary")


def test_tax_found_only_by_the_word_taxes_is_left_for_confirmation():
    out = {"TAX": [_rmatch("TAX", "Группа!Движение денежных средств Налоги", 100)]}
    assert roles._weak_tax_is_doubtful(out)["TAX"][0].confidence == "LOW"
    out = {"TAX": [_rmatch("TAX", "P&L!Налог на прибыль", 155)]}
    assert roles._weak_tax_is_doubtful(out)["TAX"][0].confidence == "MEDIUM"


def test_role_already_on_the_majority_sheet_is_not_ambiguous_because_of_another_sheet():
    """компания: «Depreciation» Model и Russia 100:100 - амортизация терялась (LOW),
    хотя EBIT, EBITDA и налог взяты с Model."""
    da_model = _rmatch("DA", "Model!Depreciation", 100, signals=("подпись: «depreciation»",))
    da_model.confidence = "LOW"
    out = {"EBIT": [_rmatch("EBIT", "Model!Operating profit", 135)],
           "TAX": [_rmatch("TAX", "Model!Income tax", 100)],
           "DA": [da_model, _rmatch("DA", "Russia!D&A", 100)]}
    out = roles._prefer_same_sheet(out)
    assert out["DA"][0].key == "Model!Depreciation" and out["DA"][0].confidence != "LOW"


def test_penalized_runner_up_does_not_make_the_role_ambiguous():
    """компания: дивиденды (90) стали спорными из-за строки-ссылки (85)."""
    top = _rmatch("DIVIDENDS", "М!Дивиденды", 90,
                  signals=("подпись: «дивиденд»", "временная семантика FLOW"))
    alias = _rmatch("DIVIDENDS", "М!Дивиденды к выплате", 85,
                    signals=("подпись: «дивиденд»", "строка-ссылка на строку 30"))
    assert roles._confidence(top, alias) != "LOW"
    # Конкурент без штрафа по-прежнему делает близкий выбор спорным.
    rival = _rmatch(
        "DIVIDENDS", "М2!Дивиденды", 85, signals=("подпись: «дивиденд»", "временная семантика FLOW")
    )
    rival.rec["vals"] = {"2025": (1.0, "C1", 1.0)}
    top.rec["vals"] = {"2025": (2.0, "C1", 2.0)}
    assert roles._confidence(top, rival) == "LOW"


def test_cash_pair_ends_up_in_one_currency():
    """компания: правило листа ставило деньги на начало к деньгам на конец (RUB),
    правило валюты возвращало их в USD - пара в разных валютах, I03 не сверялся."""
    out = {"CASH_EOP": [_rmatch("CASH_EOP", "RUR!Денежные средства на конец", 140, "RUBmn"),
                        _rmatch("CASH_EOP", "USD!Денежные средства на конец", 109, "USDmn")],
           "CASH_BOP": [_rmatch("CASH_BOP", "USD!Денежные средства на начало", 107, "USDmn"),
                        _rmatch("CASH_BOP", "RUR!Денежные средства на начало", 93, "RUBmn")],
           "EBIT": [_rmatch("EBIT", "USD!Операционная прибыль", 113, "USDmn")],
           "DA": [_rmatch("DA", "USD!Амортизация", 112, "USDmn")],
           "NET_INCOME": [_rmatch("NET_INCOME", "USD!Чистая прибыль", 115, "USDmn")],
           "REVENUE": [_rmatch("REVENUE", "USD!Выручка", 113, "USDmn")],
           "TAX": [_rmatch("TAX", "USD!Налог на прибыль", 115, "USDmn")],
           "EBITDA": [_rmatch("EBITDA", "RUR!EBITDA", 175, "RUBmn")]}
    out = roles._consistent(out)
    assert out["CASH_EOP"][0].key == "RUR!Денежные средства на конец"
    assert out["CASH_BOP"][0].key == "RUR!Денежные средства на начало"


def test_same_values_as_a_penalized_alias_still_confirm_the_role():
    """компания: FCF (50 баллов) подтверждался двойником - строкой-ссылкой на
    скрытом листе; правило «конкурент со штрафом не учитывается» выкинуло и
    подтверждение, роль стала спорной."""
    vals = {"2025": (5.0, "C1", 5.0), "2026": (7.0, "D1", 7.0)}
    top = _rmatch(
        "FCF", "ДП!Свободный денежный поток", 50, signals=("подпись: «fcf»", "единицы: млн руб.")
    )
    alias = _rmatch("FCF", "Коэф!FCF", 50, signals=("подпись: «fcf»", "строка-ссылка на строку 37"))
    top.rec["vals"], alias.rec["vals"] = dict(vals), dict(vals)
    assert roles._confidence(top, alias) == "MEDIUM"
    assert any("та же величина" in s for s in top.signals)
    # компания: EBITDA (100, только подпись) и её строка-ссылка - как в компании, MEDIUM.
    top = _rmatch("EBITDA", "Output!EBITDA", 100, signals=("подпись: «ebitda»",))
    alias = _rmatch(
        "EBITDA",
        "Output!EBITDA [стр.166]",
        70,
        signals=("подпись: «ebitda»", "строка-ссылка на строку 97"),
    )
    top.rec["vals"], alias.rec["vals"] = dict(vals), dict(vals)
    assert roles._confidence(top, alias) == "MEDIUM"
    # Слабый кандидат с далеко отставшим двойником-ссылкой подтверждением не становится.
    weak = _rmatch("FCF", "ДП!FCF", 40, signals=("подпись: «fcf»",))
    far = _rmatch("FCF", "Коэф!FCF", 10, signals=("подпись: «fcf»", "строка-ссылка на строку 37"))
    weak.rec["vals"], far.rec["vals"] = dict(vals), dict(vals)
    assert roles._confidence(weak, far) == "LOW"


def _attach(model):
    from finance_context_agent.finance import book
    axes, rows = [], []
    for sh in model.sheets:
        axes.append({"sheet": sh.name, "id": sh.name, "header_row": 2,
                     "periods": [{"col": c, "text": str(2020+c)} for c in range(3, 9)]})
        for r, c, _, label in sh.cells:
            if c == 1:
                rows.append({"sheet": sh.name, "row": r, "label": label,
                             "series": [{"axis_id": sh.name, "values": [sh.val(r, 3)]}]})
    book.attach(model, {"axes": axes, "blocks": [{"rows": rows}]})


def _idx():
    sheets = []
    for sheet, labels in {
        "P&L": ["Выручка", "EBITDA", "Объём продаж", "Амортизация"],
        "Covenants": ["Мин DSCR", "DSCR", "Налоги"],
        "Balance": ["Капитал", "Итого"],
        "Debt": ["Остаток на конец", "Привлечение"],
        "ProjCF": ["Долг на начало", "Долг на конец", "Выборка кредита", "Погашение кредита"],
    }.items():
        cells = []
        for r, label in enumerate(labels, 5):
            cells.append([r, 1, None, label])
            for c in range(3, 9):
                f = f"={chr(63+c)}6" if sheet == "ProjCF" and r == 5 and c > 3 else None
                cells.append([r, c, f, r+c])
        sheets.append(dict(name=sheet, state="visible", role="calc", max_row=10, max_col=8,
                           hidden_rows=[], hidden_cols=[], merged=[], comments=[], cells=cells))
    model = common.Model({"file": "книга", "iterative": False, "sheets": sheets})
    _attach(model)
    idx = model_index.build_index(model, {})
    total = idx.pop("Balance!Итого")
    for n in (1, 2):
        idx[f"Balance!Итого [табл.{n}]"] = dict(total, table_id=n, row=n+5)
    return model, idx


def test_revenue_and_cost_have_distinct_roles():
    revenue = roles.ROLE_BY_CODE["REVENUE"]
    for label in ("Cost of sales", "Total cost of sales", "Cost of sales, net"):
        assert roles._lexical_score(label, revenue)[0] < 0
    assert roles._lexical_score("Net sales", revenue)[0] == 100

