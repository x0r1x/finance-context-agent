"""Доказательство чисел: масштаб без единицы, арифметика в предложении, год по соседству."""

import random
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from finance_context_agent.analyst import loop, proof
from finance_context_agent.analyst.series import Point, Series
from tests.test_analyst_periods import years

D = Decimal


MLN = D(1_000_000)


def item(value, key="", scale=MLN, kind="money", percent=False):
    return {
        "value": D(str(value)), "key": key, "scale": scale, "kind": kind, "percent": percent,
        "cell": "", "ref": "r1",
    }  # fmt: skip


def facts(*items, question=""):
    years = {i["key"][:4] for i in items if i["key"][:1] in "12"}
    # Как в ходе: за значениями стоит прочитанная строка с подписью.
    points = tuple(Point(i["key"], "", i["value"], "") for i in items if i["key"])
    read = Series("r1", "Выручка", "S", "", None, "money", None, MLN, None, points)
    return proof.Facts(list(items), question, years, set(), set(), [read])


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


# --- числа словами -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "said"),
    [("Запас меньше одного процента.", ["одного процента"]),
     ("Выручка выросла вдвое.", ["вдвое"]), ("Долг вырос в три раза.", ["в три раза"]),
     ("Расходы выросли на треть.", ["на треть"]), ("Это половина выручки.", ["половина"]),
     ("Две трети долга погашено.", ["Две трети"]), ("За пять лет долг погашен.", ["пять лет"]),
     ("Это один из рисков, одна и та же строка.", []), ("В первую очередь чек.", []),
     ("Оба года убыточны, в один год не уложиться.", []),
     ("Во второй половине года и в первой четверти 2027.", []),
     ("Во-первых, два фактора: чек и гости.", []), ("Платят два раза в год.", [])],
)  # fmt: skip
def test_numbers_written_as_words_are_found(sentence, said):
    assert [w.text for w in proof.word_numbers(sentence)] == said


@pytest.mark.parametrize(
    ("sentence", "unclear"),
    [("Выручка выросла вдвое.", False), ("Выручка выросла почти вдвое.", False),
     ("Выручка выросла втрое.", True), ("Прирост меньше одного процента.", True),
     ("Затраты - около половины выручки.", False), ("Затраты - две трети выручки.", True),
     ("Маржа больше одного процента.", True)],
)  # fmt: skip
def test_an_unproven_word_number_is_unclear_not_wrong(sentence, unclear):
    evidence = [
        {"value": Decimal(v), "kind": "money", "scale": Decimal(1), "key": k, "ref": ref,
         "percent": False, "cell": "S!A1", "result": "t1"}
        for ref, k, v in (("r0", "2020", 1000), ("r0", "2025", 2040), ("r1", "2020", 480))
    ]  # fmt: skip
    facts = proof.Facts(evidence, "", {"2020", "2025"}, set(), set())
    doubts: list = []
    bad, _ = facts.support(sentence, doubts=doubts)
    assert not bad and bool(doubts) is unclear


# --- «почти не растёт» -----------------------------------------------------------


def revenue(*values):
    return replace(years(2026, 2025 + len(values), values), label="Выручка на точку")


@pytest.mark.parametrize(
    ("sentence", "values", "wrong"),
    [("С 2027 года выручка на точку почти не растёт.", (30000, 34543, 39000, 43707), True),
     ("Рост есть: выручка на точку с 2027 года почти не растёт.", (30, 34, 39, 43), True),
     ("Выручка на точку 2027-2029 не меняется.", (30, 34, 39, 43), True),
     ("Выручка на точку с 2027 года стабильна.", (30, 34, 34.2, 34.3), False),
     ("Выручка на точку с 2027 года почти не растёт.", (30, 34, 30, 20), False),
     ("Выручка на точку с 2027 года стабильно растёт.", (30, 34, 39, 43), False),
     ("Выручка на точку с 2027 года не растёт так быстро, как чек.", (30, 34, 39, 43), False),
     ("Выручка на точку почти не растёт.", (30, 34, 39, 43), False)],
)  # fmt: skip
def test_a_flat_claim_against_the_series(sentence, values, wrong):
    assert proof.wrong_direction(sentence, [revenue(*values)]) is wrong


@pytest.mark.parametrize(
    ("sentence", "wrong"),
    [("Выручка на точку 2027 — 34 543 тыс. руб. вместо 37 533, 2030 — 43 707 вместо 47 490, "
      "и с 2027 года показатель почти не растёт.", True),
     ("Долг 2027 — 34 543 тыс. руб., 2030 — 34 700, с 2027 года показатель почти не растёт.",
      False),
     ("Чек: 2027 — 455, 2030 — 573, а гости с 2027 года почти не растут.", False)],
)  # fmt: skip
def test_a_flat_claim_against_the_numbers_of_its_own_sentence(sentence, wrong):
    assert proof.wrong_direction(sentence, []) is wrong


@pytest.mark.parametrize(("sentence", "unclear"), [("Долг гасится пять лет.", False),
                                                    ("Долг гасится семь лет.", True)])  # fmt: skip
def test_a_period_count_is_proven_by_the_years_of_the_results(sentence, unclear):
    evidence = [{"value": Decimal(1), "kind": "money", "key": str(y), "ref": "r0"}
                for y in range(2021, 2026)]  # fmt: skip
    doubts: list = []
    proof.Facts(evidence, "", set(), set(), set()).support(sentence, doubts=doubts)
    assert bool(doubts) is unclear


@pytest.mark.parametrize("label", ["тыс. руб.", "млн руб", "USD thousand", "руб./шт."])
def test_a_row_labelled_with_a_unit_is_not_named_by_a_sentence(label):
    unit = replace(years(2027, 2030, [1, 1, 1, 1]), label=label)
    assert proof._named_series(proof.fold(f"Выручка 34 {label}"), [unit]) is None


# --- утверждения о ряде, выписанные взглядом со стороны ----------------------------------------


def paid_row(label: str, values: list, ref: str = "r7"):
    points = tuple(
        Point(f"{2025 + i // 4}Q{i % 4 + 1}", "", None if v is None else D(str(v)), f"S!A{i}")
        for i, v in enumerate(values)
    )
    return Series(ref, label, "S", "", "quarter", "money", None, MLN, None, points)


PAYS = [0, 0, 0, 0, 500, -500, 700, 0]  # платежи только в первые три квартала 2026


def said(kind, low="", high="", value="", claim="Погашение займа", row="Погашение займа"):
    return {"claim": claim, "row": row, "kind": kind, "from": low, "to": high, "value": value}


def verdict(statement, *rows, unread=()):
    return proof.check_statement(statement, rows or [paid_row("Погашение займа", PAYS)], unread)


@pytest.mark.parametrize(
    ("statement", "key"),
    [(said("zero"), "2026Q1"),
     (said("zero", "2026", "2026"), "2026Q1"),
     (said("zero", "2026Q2", ""), "2026Q2"),
     (said("only", "2026Q2", "2026Q3"), "2026Q1"),
     (said("only", "2025", "2025"), "2026Q1"),
     (said("max", value="500"), "2026Q3"),
     (said("min", value="700"), "2026Q2"),
     (said("max", "2026Q1", "2026Q2", value="-500"), "2026Q1")],
)  # fmt: skip
def test_a_statement_the_books_values_refute(statement, key):
    series_, point, sure = verdict(statement)
    assert (series_.label, point.key, sure) == ("Погашение займа", key, True)


@pytest.mark.parametrize(
    "statement",
    [said("zero", "2025", "2025"),
     said("zero", "2026Q4", "2026Q4"),
     said("zero", row="Нет такой"),  # чужая подпись
     said("zero", "2027", "2027"),  # за отрезок в ряду нет точек
     said("only", "2026", "2026"),
     said("only", "2020", "2030"),  # отрезок шире ряда
     said("only", "2026Q1", "2026Q3"),
     said("only"),  # без отрезка проверять нечего
     said("max", value="700"),
     said("min", value="-500"),
     said("max", value="999"),  # такого числа в ряду нет: это не про эту строку
     said("max"),
     said("none", "2026", "2026"),
     said("zero", "прошлый год", ""),
     said("growth")],
)  # fmt: skip
def test_a_true_or_unclear_statement_is_not_refuted(statement):
    assert isinstance(verdict(statement), str)


@pytest.mark.parametrize(
    "claim", ["Выплат в 2026 году 0,0 трлн руб.", "Выплат в 2026 году практически 0,0 трлн."]
)
def test_a_value_that_rounds_to_the_stated_zero_is_not_refuted(claim):
    assert isinstance(verdict(said("zero", "2026", "2026", claim=claim)), str)


def test_blank_and_unread_rows_are_not_proof():
    blank = paid_row("Погашение займа", [None] * 8)
    assert isinstance(verdict(said("zero"), blank), str)
    assert verdict(said("zero"), unread={"r7"}) == "unread"


def test_a_quarter_statement_is_not_judged_on_a_yearly_row():
    yearly = replace(series(100, 200), label="Погашение займа", grain="year")
    assert isinstance(verdict(said("zero", "2023Q1", "2023Q4"), yearly), str)


@pytest.mark.parametrize(
    "other",
    [paid_row("Погашение займа", [0] * 8, ref="r8"),
     paid_row("Погашение займа (без перекредитования)", [0] * 8, ref="r8")],
)  # fmt: skip
def test_a_namesake_or_variant_that_holds_makes_the_verdict_unsure(other):
    found = verdict(said("zero"), paid_row("Погашение займа", PAYS), other)
    assert found[2] is False


@pytest.mark.parametrize("value", ["0", "500"])
def test_the_minimum_may_count_the_empty_quarters_or_skip_them(value):
    row_ = paid_row("Погашение займа", [0, 0, 500, 700])
    assert isinstance(verdict(said("min", value=value), row_), str)


@pytest.mark.parametrize("when", ["в 3 кв. 2023", "в 2023Q3", "на 30.09.2023"])
def test_a_claim_naming_a_quarter_is_not_judged_on_a_yearly_row(when):
    yearly = replace(series(100, 200), label="Погашение займа", grain="year")
    claim = f"Максимум выплат {when} - 100"
    assert isinstance(verdict(said("max", value="100", claim=claim), yearly), str)


# --- строку называем, только когда она - подлежащее фразы ----------------------------------------


@pytest.mark.parametrize(
    "sentence",
    ["Аренда растёт, платёж не меняется с 2025 по 2028 год.",
     "Ставка сбора не меняется, а аренда к 2028 году достигает 200.",
     "Тариф в аренде не меняется с 2025 по 2028 год.",
     "Аренда даёт стабильный приток в 2025–2028 годах.",
     "Аренда от склада стабильна в 2025–2028 годах.",
    ],
)  # fmt: skip
def test_a_change_said_about_another_subject_is_not_judged_on_the_row(sentence):
    rent = replace(years(2025, 2028, [200, 150, 120, 100]), label="Аренда")
    flat = replace(rent, points=years(2025, 2028, [100, 120, 150, 200]).points)
    still = "меняет" in sentence or "стабил" in sentence
    assert not proof.wrong_direction(sentence, [flat if still else rent])


@pytest.mark.parametrize(
    "sentence",
    ["Аренда с 2025 по 2028 год почти не меняется.", "В 2025–2028 годах аренда стабильна.",
     "Расчёт сошёлся: аренда не растёт с 2025."],
)  # fmt: skip
def test_a_flat_claim_about_the_row_itself_is_still_judged(sentence):
    rent = replace(years(2025, 2028, [100, 120, 150, 200]), label="Аренда")
    assert proof.wrong_direction(sentence, [rent])


def test_a_single_read_row_is_not_blamed_for_a_number_the_sentence_gives_another():
    evidence = [item(v, k, scale=D(1)) for k, v in (("2025", 100), ("2028", 200))]
    rent = replace(years(2025, 2028, [100, 120, 150, 200]), label="Аренда", ref="r1")
    found = proof.Facts(evidence, "", {"2025", "2028"}, set(), set(), [rent], rows=[rent])
    assert bad(found, "Вложения в 2025 году составят 200.") == [] and found.differs == {}
    assert bad(found, "Аренда в 2025 году составит 200.") == ["200"] and found.differs


def test_a_namesake_with_the_stated_value_keeps_the_claim_unproven():
    base = replace(years(2025, 2028, [100, 120, 150, 200]), label="Аренда", ref="r1")
    stress = replace(years(2025, 2028, [500, 550, 600, 700]), label="Аренда", ref="r2")
    found = proof.Facts([], "", {"2025", "2026"}, set(), set(), [base], rows=[base, stress])
    assert not found.contradicts("В стрессе аренда 2026 года равна 550.", "Аренда", "2026")
    assert found.contradicts("Аренда 2026 года равна 999.", "Аренда", "2026")


def test_a_row_without_periods_is_not_judged():
    lone = replace(paid_row("Погашение займа", []), singles=(Point("Итого", "", D(500), "S!B1"),))
    assert verdict(said("max", value="500"), lone) == "no_periods"


@pytest.mark.parametrize("statement", [said("zero", "2025", "2025"), said("max", value="900")])
def test_a_side_total_is_not_a_point_of_the_series(statement):
    total = (Point("Итого", "", D(900), "S!B1"),)
    row_ = replace(paid_row("Погашение займа", [0, 0, 0, 0, 500]), singles=total)
    assert isinstance(verdict(statement, row_), str)


def test_a_constant_proves_only_under_its_own_full_label():
    const = Series(
        "r7", "Ставка дисконтирования", "In", (), None, "rate", None, None, None, (),
        singles=(Point("Значение", "0.12", D("0.12"), "In!C7", None),),
    )  # fmt: skip
    tax = replace(paid_row("Ставка налога", [0.2] * 5), ref="r8", kind="rate")
    item = {"ref": "r7", "key": "Значение", "value": D("0.12"), "kind": "rate", "scale": None,
            "cell": "In!C7", "constant": True, "percent": False}  # fmt: skip
    facts = proof.Facts(
        evidence=[item], question="", years={"2027"}, counts=set(), names=(), series=[const, tax],
        premises=set(), rows=[],
    )  # fmt: skip
    for text in ("Ставка налога в 2027 году равна 12%.", "В 2027 году маржа равна 12%."):
        doubts = []
        wrong, used = facts.support(text, doubts=doubts)
        assert not used and (wrong or doubts)
    assert facts.support("Ставка дисконтирования в 2027 году равна 12%.")[1]


def test_a_number_of_another_row_under_a_named_row_goes_to_the_review():
    invest = replace(
        years(2025, 2029, [1, 2, 150, 4, 5]), ref="r1", label="Инвестиции"
    )
    sales = replace(years(2025, 2029, [1, 2, 200, 4, 5]), ref="r2", label="Выручка")
    items = [
        {"ref": s.ref, "key": "2027", "value": D(v), "kind": "money", "scale": D(1),
         "cell": "CF!C1", "percent": False}
        for s, v in ((invest, 150), (sales, 200))
    ]  # fmt: skip
    facts = proof.Facts(
        evidence=items, question="", years={"2027"}, counts=set(), names=(),
        series=[invest, sales], premises=set(), rows=[],
    )  # fmt: skip
    for text, doubted in (("Инвестиции в 2027 году составят 200.", 1),
                          ("Инвестиции в 2027 году составят 150.", 0),
                          ("Выручка в 2027 году составит 200.", 0)):  # fmt: skip
        doubts = []
        assert not facts.support(text, doubts=doubts)[0] and len(doubts) == doubted, text


@pytest.mark.parametrize(
    ("claim", "sure"),
    [("Погашения в 2025 году нет", None),  # 2025 - ноль: чужой год не опровергает
     ("С 2028 года погашения займа нет", True),
     ("После 2028 года погашения займа нет", False)],
)  # fmt: skip
def test_empty_bounds_are_taken_from_the_claim(claim, sure):
    paid = years(2025, 2029, [0, 3, 10, 12, 0]).points
    row_ = replace(paid_row("Погашение займа", []), points=paid)
    got = verdict({**said("zero"), "claim": claim}, row_)
    assert got == "holds" if sure is None else got[2] is sure


@pytest.mark.parametrize(
    ("claim", "sure"),
    [("Минимальное погашение займа - 3 млн руб.", True),
     ("Минимальное положительное погашение займа - 3", False),
     ("Минимальное погашение займа на этапе эксплуатации - 3", False)],
)  # fmt: skip
def test_a_qualified_extreme_is_only_redone(claim, sure):
    row_ = replace(
        paid_row("Погашение займа", []), points=years(2025, 2029, [-5, 3, 10, 12, 20]).points
    )
    assert verdict({**said("min", value="3"), "claim": claim}, row_)[2] is sure


def test_a_statement_about_a_row_the_sentence_does_not_name_is_not_judged():
    other = {**said("zero"), "claim": "Расхождение равно нулю во всех кварталах"}
    assert verdict(other) == "row_not_named"
    named = {**said("zero"), "claim": "Погашения займа за весь прогноз - ноль"}
    assert verdict(named)[2] is True


def test_the_abbreviation_in_brackets_names_the_row():
    row_ = replace(paid_row("Коэффициент покрытия (DSCR)", PAYS), ref="r1")
    claim = {**said("zero", row="Коэффициент покрытия (DSCR)"), "claim": "DSCR везде ноль"}
    assert verdict(claim, row_)[2] is True
    total = paid_row("Остаток займа (всего)", PAYS)
    other = {**said("zero", row="Остаток займа (всего)"), "claim": "Всего расхождение - ноль"}
    assert verdict(other, total) == "row_not_named"


@pytest.mark.parametrize("kind", ["zero", "absent"])
def test_a_value_beside_the_periods_refutes_empty_and_missing(kind):
    def lone(value, role):
        row_ = paid_row("Приведенный доход", [])
        return replace(row_, singles=(Point("Всего", "", value, "S!B1", "=SUM(C1:D1)", role),))

    claim = {**said(kind, row="Приведенный доход"), "claim": "Приведенный доход не посчитан"}
    _, point, sure = verdict(claim, lone(None, "unread"))
    assert point.value is None and not sure
    assert verdict(claim, lone(D(7), "value"))[2] is (kind == "zero")
    assert verdict(claim, lone(D(0), "value")) == "no_periods"


def test_absent_is_not_judged_on_a_row_with_periods():
    assert verdict({**said("absent"), "claim": "Погашение займа не расшифровано"}) == "holds"


def test_an_unread_total_is_not_missing_from_the_book():
    total = Point("Всего", "", None, "S!B1", "=SUM(C1:D1)", "unread")
    rows = [replace(paid_row("Приведенный доход", []), singles=(total,))]
    turn = SimpleNamespace(book=SimpleNamespace(rows=rows))
    text = "Приведенный доход в книге отсутствует."
    assert loop._Turn.refuted_absence(turn, text, [text]) is rows[0]


@pytest.mark.parametrize(
    ("claim", "label", "sure"),
    [("Погашения по кредиту в 2025 году нет", "Выборка по кредиту", False),
     ("Выборки по кредиту в 2025 году нет", "Выборка по кредиту", True),
     ("DSCR в 2025 году нет", "Коэффициент покрытия (DSCR)", True)],
)  # fmt: skip
def test_only_a_fully_named_row_is_cut(claim, label, sure):
    row_ = replace(paid_row(label, []), points=years(2025, 2027, [500, 0, 0]).points)
    got = verdict({**said("zero", "2025", "2025", row=label), "claim": claim}, row_)
    assert got[2] is sure


@pytest.mark.parametrize(("word", "bounds"), [("До", ("", "2027")), ("После", ("2027", ""))])
def test_an_open_side_is_never_cut(word, bounds):
    row_ = replace(paid_row("Погашение займа", []),
                   points=years(2025, 2028, [0, 0, 10, 0]).points)  # fmt: skip
    claim = {**said("zero", *bounds), "claim": f"{word} 2027 года погашения займа нет"}
    assert verdict(claim, row_)[2] is False


def test_a_period_said_about_a_row_without_periods_is_only_redone():
    total = Point("B", "300", D(300), "In!B3", None, "value")
    row_ = replace(paid_row("Погашение займа", []), singles=(total,))
    claim = {**said("zero"), "claim": "В 2025 году погашения займа нет"}
    assert verdict(claim, row_)[2] is False
    assert verdict({**said("zero"), "claim": "Погашения займа нет"}, row_)[2] is True
    assert loop._where("B") == "в колонке «B»" and loop._where("2025") == "за 2025"


def test_a_constant_under_another_label_goes_to_the_review():
    const = Series(
        "r7", "Ставка дисконтирования", "In", (), None, "rate", None, None, None, (),
        singles=(Point("Значение", "0.12", D("0.12"), "In!C7", None),),
    )  # fmt: skip
    item = {"ref": "r7", "key": "Значение", "value": D("0.12"), "kind": "rate", "scale": None,
            "cell": "In!C7", "constant": True, "percent": False}  # fmt: skip
    facts = proof.Facts(
        evidence=[item], question="", years=set(), counts=set(), names=(), series=[const],
        premises=set(), rows=[],
    )  # fmt: skip
    for text, doubted in (("Маржа равна 12%.", 1), ("Ставка дисконтирования равна 12%.", 0)):
        doubts = []
        assert not facts.support(text, doubts=doubts)[0] and len(doubts) == doubted, text


@pytest.mark.parametrize("need", ["conclusion", "agenda"])
def test_a_list_of_sheets_does_not_prove_a_conclusion(need):
    sheets = SimpleNamespace(tool="book_overview", args={}, payload={"sheets": ["Свод"]})
    read = SimpleNamespace(tool="read_rows", args={}, payload={"rows": [{"ref": "Свод!2"}]})
    assert proof.fitting(need, {"t1": sheets}) == []
    assert proof.fitting(need, {"t1": sheets, "t2": read}) == ["t2"]
    assert proof.fitting("value", {"t1": sheets}) == ["t1"]  # «какие листы есть»


@pytest.mark.parametrize("text", [
    "остаток порядка 10⁻⁸", "остаток порядка 10^-8", "около −7,45·10⁻⁸ тыс. руб.",
    "это 2,1 × 10^6 руб.", "ровно −7,45e-08", "или 1.2E-9",
    "около 7 450·10⁻⁸", "около −12 345,6 × 10^-8",
])
def test_a_power_of_ten_is_not_the_number_ten(text):
    assert proof.numbers(text) == []
    assert [n.text for n in proof.numbers(f"{text}, а долг 125")] == ["125"]


def test_squares_and_plain_tens_stay_numbers():
    assert [n.text for n in proof.numbers("5 м² по 10 тыс., рост 10%, 10 - 8, 10 000")] == [
        "5", "10 тыс.", "10%", "10", "8", "10 000"]
