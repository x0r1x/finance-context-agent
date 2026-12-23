"""Доказательство чисел: масштаб без единицы, арифметика в предложении, год по соседству."""

import random
from decimal import Decimal

import pytest

from finance_context_agent.analyst import proof
from finance_context_agent.analyst.series import Point, Series

D = Decimal


MLN = D(1_000_000)


def item(value, key="", scale=MLN, kind="money", percent=False):
    return {
        "value": D(str(value)), "key": key, "scale": scale, "kind": kind, "percent": percent,
        "cell": "", "ref": "r1",
    }  # fmt: skip


def facts(*items, question=""):
    years = {i["key"][:4] for i in items if i["key"][:1] in "12"}
    return proof.Facts(list(items), question, years, set(), set())


def bad(found, text, **kwargs):
    return found.support(text, **kwargs)[0]


# --- 1. масштаб строки без единицы --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["Расхождение 17 869 004,51 тыс. руб.", "Расхождение 17,87 млрд руб.",
     "Расхождение 17 869 004,51.", "Расхождение 18,50 млрд руб."],
)  # fmt: skip
def test_unlabelled_scale(text):
    found = facts(item("17869004.51", "2021", scale=None))
    assert bool(bad(found, text)) == ("18,50" in text)


def test_known_scale_is_not_relaxed():
    found = facts(item("36871", "2021"))
    assert bad(found, "Выручка 36 871 тыс. руб.")
    assert bad(found, "Ставка 36 871 %.")
    assert bad(facts(item("0.12", scale=None, kind="rate")), "Ставка 120 тыс. руб.")


def test_one_multiplier_for_the_whole_answer():
    found = facts(item("17869004.51", scale=None), item("5000", scale=None),
                  item("7000", scale=None))  # fmt: skip
    text = "Долг 17,87 млрд руб. Залог 5 млн руб. Прочее 7 тыс. руб."
    scale = found.scale(text)
    assert scale == D(1000)
    assert not bad(found, "Долг 17,87 млрд руб.", scale=scale)
    assert not bad(found, "Залог 5 млн руб.", scale=scale)
    assert bad(found, "Прочее 7 тыс. руб.", scale=scale)
    assert found.mixed_scale(text) == ["7 тыс."]
    assert found.mixed_scale("Долг 17,87 млрд руб. и 5 млн руб.") == []


# --- 2. арифметика ------------------------------------------------------------------------------

PAID = (
    item("8002.5", "2021"), item("4375", "2021"),
    item("0.352", "2020", kind="rate"), item("0.430", "2021", kind="rate"),
    item("88129", "2020"), item("131656", "2021"),
)  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "Проценты 8 002,5 и тело 4 375, всего 12 377,5.",
        "Проценты 8 002,5 млн и тело 4 375 млн, всего 12 377,5 млн.",
        "Проценты 8 002,5 и тело 4 375, разница 3 627,5.",
        "Доля выросла с 35,2% до 43,0%, то есть +7,8 п.п.",
        "Выручка 131 656 против 88 129: это 149,4% от прежней.",
        "Выручка 131 656 против 88 129, в 1,49 раза больше.",
        "Выручка 131 656 против 88 129, прирост 43 527.",
    ],
)
def test_simple_arithmetic_of_proven_numbers(text):
    found, used = facts(*PAID).support(text)
    assert not found and used


def test_arithmetic_uses_neighbour_only_for_three_digits():
    found = facts(*PAID)
    near = "Проценты 8 002,5 и тело 4 375."
    assert not bad(found, "Всего 12 377,5.", near=[near])
    assert bad(found, "Всего 12 377,5.")
    near = "Доля 35,2% и 43,0%."
    assert bad(found, "Прирост 8 п.п.", near=[near])
    assert not bad(found, "Прирост 8 п.п., с 35,2% до 43,0%.")


def test_random_numbers_rarely_pass_as_arithmetic():
    found = facts(*PAID)
    rng = random.Random(7)

    def money():
        return f"{rng.uniform(1000, 150000):,.1f}".replace(",", " ").replace(".", ",")

    def share():
        return f"{rng.uniform(1, 200):.1f}%".replace(".", ",")

    near = "Выручка 88 129 и 131 656, доли 35,2% и 43,0%."
    for base, make in (("Проценты 8 002,5 и тело 4 375, всего {}.", money),
                       ("Доля 35,2% и 43,0%, выходит {}.", share)):  # fmt: skip
        passed = sum(not bad(found, base.format(make()), near=[near]) for _ in range(200))
        assert passed <= 2, (base, passed)

    def whole():
        return f"{rng.randint(1, 200)}%"

    # Целый процент совпадает и напрямую (35% - это 0,352): считаем только долю арифметики.
    base = "Проценты 8 002,5 и тело 4 375, это {}."
    texts = [base.format(whole()) for _ in range(2000)]
    passed = sum(bool(found._direct(t, None)[0]) and not bad(found, t, near=[near])
                 for t in texts)  # fmt: skip
    assert passed <= 20, passed


# --- 3. год по соседству ------------------------------------------------------------------------

YEARLY = (item("88129", "2025"), item("131656", "2026"), item("71875", "2018"),
          item("5", "2020Q4"), item("9", "2020Q3"), item("71", "2020-12-31"))  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "Выручка выросла с 88 129 до 131 656 в 2026.",
        "2018 - 71 875; 2025 - 88 129; 2026 - 131 656.",
        "В 2018 году 71 875, в 2026 году 131 656.",
        "71 875 (2018) и 131 656 (2026).",
        "С 2018 по 2026 значения менялись: 88 129.",
        "В 2020Q4 - 5, в 4 кв. 2020 было 5,0.",
        "На 31.12.2020 - 71.",
    ],
)
def test_year_binds_only_the_neighbour(text):
    assert not bad(facts(*YEARLY), text), text


@pytest.mark.parametrize(
    "text",
    [
        "2018 - 88 129; 2025 - 88 129.",
        "2025 - 88 129; 2026 - 88 129.",
        "Выручка 71 875 в 2026.",
        "Выручка 131 656 (2025).",
        "В 2018 году 131 656, а в 2026 году 71 875.",
        "В 2020Q4 - 9.",
        "За 3 кв. 2020 - 5,0.",
    ],
)
def test_year_of_neighbour_number_is_checked(text):
    assert bad(facts(*YEARLY), text), text


# --- разности и проценты из прогона -------------------------------------------------------------


def test_percent_points_from_calc_are_proven():
    found = facts(item("7.8", scale=None, kind="percent"))
    assert not bad(found, "Маржа прибавила 7,8 п.п.")
    assert bad(found, "Маржа прибавила 7,9 п.п.")


def test_difference_is_accepted_by_magnitude():
    gap = {**item("4319.9", "2018"), "difference": True}
    assert not bad(facts(gap), "Расхождение −4 319,9 млн.")
    assert bad(facts(gap), "Расхождение −4 319,9 тыс.")
    assert bad(facts(item("4319.9", "2018")), "Прибыль −4 319,9 млн.")


def series(*values, first=2023, kind="money"):
    points = tuple(
        Point(str(first + i), str(first + i), D(str(v)), f"S!A{i}") for i, v in enumerate(values)
    )
    return Series("r1", "Деньги", "S", (), "year", kind, "RUB", D(1_000_000), None, points)


def test_change_between_neighbour_periods_of_a_read_row():
    found = facts(item("85764.3", "2025"), item("60975.0", "2024"))
    found.series = [series("41328.5", "60975.0", "85764.3")]
    assert not bad(found, "Прирост 24 789,3 млн.")
    assert not bad(found, "В 2025 прирост составил 24 789,3 млн.")
    assert bad(found, "Прирост 24 789,3 тыс.")
    assert bad(found, "Прирост 24 788,3 млн.")
    assert bad(found, "2023 - 24 789,3 млн.")
    found.series = [series("10", "22", "31")]
    assert bad(found, "Прирост 9 млн.")


# --- период предложения ------------------------------------------------------------------------

TWO = (item(500, "2019"), item(900, "2021"))
STEP = {**item(400, "2021"), "difference": True}


@pytest.mark.parametrize(
    "text",
    ["В 2021 году выручка составила 500 млн.", "Выручка за 2021 год: 500 млн.",
     "Выручка 2021 года равна 500 млн.", "Выручка в 2021: 500 млн.",
     "С 2020 года выручка составляет 500 млн.", "В 2019 и 2021 выручка составила 900 и 500 млн."],
)  # fmt: skip
def test_value_of_another_year_is_not_proven(text):
    assert bad(facts(*TWO), text)


@pytest.mark.parametrize(
    "text",
    ["Выручка выросла с 500 млн в 2019 до 900 млн в 2021.",
     "В 2019 и 2021 выручка составила 500 и 900 млн.",
     "Пик 900 млн приходится на 2021, а в 2019 было 500 млн.",
     "За 2019–2021 выручка не опускалась ниже 500 млн.",
     "В период с 2019 по 2021 было и 500, и 900 млн.",
     "До 2021 года включительно меньше всего было 500 млн.",
     "В 2021 году выручка 900 млн, это на 400 млн больше, чем в 2019.",
     "Сравнивая 2019 и 2021: выручка выросла до 900 млн.",
     "В 2019 выручка была 500 млн, а к 2021 году достигла 900 млн."],
)  # fmt: skip
def test_value_of_the_named_year_is_proven(text):
    assert not bad(facts(*TWO, STEP), text)


def test_change_over_two_years_is_not_tied_to_the_nearest_one():
    change = {**item(80, "2021", scale=None, kind=None, percent=True), "field": "change_pct"}
    assert not bad(facts(*TWO, change), "В 2021 выручка выросла на 80% к 2019.")


def test_period_is_inherited_from_the_previous_sentence():
    found = facts(*TWO)
    assert bad(found, "Выручка составила 500 млн.", before="В 2021 году всё иначе.")
    assert not bad(found, "Выручка составила 500 млн.", before="В 2019 году всё иначе.")
    assert not bad(found, "Выручка составила 500 млн.", before="Всё иначе.")
    assert not bad(found, "Выручка составила 500 млн.", before="Сравним 2019 и 2021.")
    assert not bad(found, "Выручка составила 500 млн.")
    assert not bad(found, "Максимум за модель - 900 млн.", before="В 2019 выручка 500 млн.")


# --- число из вопроса --------------------------------------------------------------------------


def test_number_of_the_question_does_not_prove_itself():
    found = facts(*TWO, question="Правда, что выручка 2021 года 750?")
    assert bad(found, "Да, выручка в 2021 году составила 750.") == ["750"]
    assert not bad(found, "Нет, в 2021 не 750, а 900 млн.")


@pytest.mark.parametrize(
    ("question", "used"),
    [("DSCR ниже 1,2?", "1.2"), ("а если выручка вырастет на 10%?", "1.1")],
)
def test_number_of_the_question_that_took_part_in_a_calculation(question, used):
    found = facts(*TWO, question=question)
    threshold = "1,2" in question
    text = "Порог 1,2 ни разу не нарушен." if threshold else "При росте на 10% всё сходится."
    assert bad(found, text)
    found.premises = {D(used)}
    assert not bad(found, text)


# --- случайный процент -------------------------------------------------------------------------


def test_random_percent_rarely_passes_among_many_numbers():
    rng = random.Random(1)
    passed = 0
    for _ in range(300):
        items = [item(rng.randint(100, 99999), "2019", scale=D(1000)) for _ in range(8)]
        sentence = "Значения: " + ", ".join(str(i["value"]) for i in items)
        passed += not bad(facts(*items), f"{sentence}; доля составила {rng.uniform(1, 99):.1f}%.")
    assert passed <= 6, passed


def test_share_of_the_two_neighbour_numbers_is_proven():
    found = facts(item(200, "2019"), item(50, "2019"), item(7777, "2019"))
    assert not bad(found, "Всего 7 777 млн; из 200 млн выбрано 50 млн, это 25%.")
    assert not bad(found, "Это 25% от 200 млн: 50 млн.")


@pytest.mark.parametrize(
    "text",
    ["Средний чек 285 → 573 руб., причём пик был в 2025-м, а с 2026 по 2028-й спад.",
     "Гостей 210 → 227, пик 238 был в 2025-м, в 2029–2030 подрос.",
     "Чек 285 -> 573, скачок в 2027."],
)  # fmt: skip
def test_ends_of_an_arrow_chain_are_not_tied_to_a_year_named_elsewhere(text):
    values = {"2022": (285, 210), "2025": (359, 238), "2026": (388, 233), "2027": (455, 226),
              "2028": (491, 224), "2029": (531, 225), "2030": (573, 227)}
    found = facts(*[item(v, key, scale=None, kind=None) for key, pair in values.items()
                    for v in pair])  # fmt: skip
    assert not bad(found, text)


# --- живые случаи: верные числа, которые вырезались ---------------------------------------------


def yearly(**values):
    return facts(*[item(v, key[1:].replace("q", "Q"), scale=None, kind=None)
                   for key, many in values.items() for v in many])  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "Худший год - 2019: без поддержки 1,04 против 1,24 в 2018, дальше 1,67 в 2020.",
        "Платежи - 12 377,5 в 2018 (проценты 8 002,5 + тело 4 375,0) и 13 068,0 в 2019.",
        "CFADS растёт (13 551,5 в 2019 → 22 485,2 в 2020), платежи 13 068,0 и 13 453,3.",
        "Дальше доля падает: 2019 - 20,0% и 2020 - 16,4% (долг 12 377,5 и 8 002,5).",
    ],
)
def test_a_number_among_several_periods_takes_any_of_them(text):
    found = yearly(y2018=("1.24", "12377.5", "8002.5", "4375"),
                   y2019=("1.04", "13068", "13551.5", "12377.5", "0.2"),
                   y2020=("1.67", "13453.3", "22485.2", "8002.5", "0.164"))  # fmt: skip
    assert not bad(found, text)


def test_a_quarter_without_a_year_belongs_to_the_year_named_before():
    found = yearly(y2016q1=("11371168.5",), y2016q2=("2687011",), y2016q3=("-4731689",))
    text = "Разница 11371168.5 за 2016 Q1, 2687011 за Q2, -4731689 за Q3."
    assert not bad(found, text)


def test_a_span_includes_the_balance_it_starts_from():
    found = yearly(y2018=("71875",), y2019=("67500",), y2026=("0",))
    assert not bad(found, "Всего погашено 71875, весь объём приходится на 2019–2026 годы.")
    assert bad(yearly(y2015=("71875",), y2019=("1",)), "За 2019–2026 погашено 71875.")


# --- три исхода: доказано, ошибка, неясно ------------------------------------------------------


def cell_item(ref, value, key, **kwargs):
    return {**item(value, key, **kwargs), "ref": ref}


def judged(found, text):
    doubts = []
    wrong = found.support(text, doubts=doubts)[0]
    return wrong, [d["number"] for d in doubts]


def with_rows(*rows, question=""):
    """``(ref, подпись, {период: значение}, масштаб, вид)`` - прочитанные ряды и их числа."""
    items, series = [], []
    for ref, label, values, scale, kind in rows:
        items += [cell_item(ref, v, k, scale=scale, kind=kind) for k, v in values.items()]
        points = tuple(Point(k, k, D(str(v)), f"Л!{ref}{k}", None) for k, v in values.items())
        series.append(Series(ref, label, "Л", (), "year", kind, None, scale, None, points))
    found = facts(*items, question=question)
    found.series = series
    return found


CASH = with_rows(
    ("r1", "Деньги в кассе на конец срока", {"2015Q4": 9451331, "2016Q1": 4761476}, 1000, "money"),
    ("r2", "Деньги в кассе на начало срока", {"2016Q1": 7000000}, 1000, "money"),
)


def test_a_number_of_another_period_without_a_clear_row_is_unclear():
    wrong, doubts = judged(CASH, "Верное начало - итог прошлого квартала: 2016Q1 - 9 451 331.")
    assert not wrong and doubts == ["9 451 331"]


def test_a_number_of_another_period_in_the_named_row_is_wrong():
    wrong, doubts = judged(CASH, "Деньги в кассе на конец срока в 2016Q1 - 9 451 331.")
    assert wrong == ["9 451 331"] and not doubts


def test_a_number_that_is_nowhere_is_wrong():
    assert judged(CASH, "В 2016Q1 ушло 123 456.")[0] == ["123 456"]


@pytest.mark.parametrize(
    "text",
    ["Свободный поток 15 346,1 - самый низкий в ряду (к 2026 он растёт до 46 264).",
     "Маржа 30% в 2016 замедляет темп.",
     "Долг 22 518 на эту дату."],
)  # fmt: skip
def test_live_cases_are_not_wrong(text):
    found = with_rows(
        ("r1", "Свободный денежный поток", {"2018": "15346.1", "2026": 46264}, MLN, "money"),
        ("r2", "Маржа по прибыли", {"2015": "0.30", "2016": "0.25"}, None, "rate"),
        ("r3", "Все займы", {"2035": 20000, "2036": 22518}, MLN, "money"),
    )
    assert not judged(found, text)[0]


def test_a_rate_written_in_the_row_label_is_not_wrong():
    found = with_rows(("r1", "Сбор с прибыли (25%)", {"2028": 2700}, 1000, "money"))
    assert judged(found, "По ставке 25% сбор меньше на 2 700 тыс.")[0] == []


def test_difference_of_two_ratios_of_one_period_is_unclear():
    found = with_rows(
        ("r1", "Покрытие", {"2028": "3.44"}, None, "ratio"),
        ("t2.result", "Покрытие после правки", {"2028": "2.95"}, None, "ratio"),
    )
    assert judged(found, "Снижение примерно на 0,49 пункта.") == ([], ["0,49"])


# --- названная проверка и общий аудит ----------------------------------------------------------


class Rec:
    def __init__(self, tool, **payload):
        self.tool, self.args, self.payload = tool, {}, payload


def closed(need, records, **extra):
    plan = proof.Plan()
    plan.add("сходится ли баланс", [{"quote": "сходится ли баланс", "need": need, **extra}])
    return not proof.close(plan, records, set(), [{"part": 1, "results": list(records)}])


CHECKED = {"t1": Rec("check", checks=[{"code": "I01"}])}
AUDITED = {"t1": Rec("audit", checks=[{"code": "I03"}], passed=["I01"])}


@pytest.mark.parametrize("records", [CHECKED, AUDITED])
def test_a_named_check_is_closed_by_a_result_that_has_its_code(records):
    assert closed("reconcile", records, code="I01")
    assert closed("reconcile", records)
    assert not closed("reconcile", records, code="I10")


def test_a_general_audit_is_closed_only_by_an_audit():
    assert closed("audit", AUDITED) and not closed("audit", CHECKED)
