import pytest

from finance_context_agent.citations import ground_reply, verify_answer
from finance_context_agent.text_numbers import scale_display
from tests.fakes import observation


def _check(
    text: str, citations: list[dict], observations: list[dict], **kwargs: object
) -> list[str]:
    return verify_answer(
        question=str(kwargs.get("question") or "Какой DSCR?"),
        question_type=str(kwargs.get("question_type") or "lookup"),
        trace=str(kwargs.get("trace") or "none"),
        text=text,
        citations=citations,
        observations=observations,
    )


def test_matching_number_and_period_pass() -> None:
    obs = observation("row", "2030", "1.50", "C10")
    gaps = _check(
        "В 2030 значение 1.5.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.50"}],
        [obs],
    )
    assert gaps == []


def test_the_same_address_in_two_books_is_not_mixed_up() -> None:
    mine = {**observation("row", "2030", "1.5", "C10"), "job_id": "job-1"}
    theirs = {**observation("row", "2030", "9.5", "C10"), "job_id": "job-2"}
    cited = {"row_key": "row", "period_id": "2030", "cell": "C10", "value": "9.5"}
    # Без книги в цитате первой по адресу берётся ячейка job-1: значение не сходится.
    text = "В 2030 значение 9.5."
    assert "cell:C10" in _check(text, [cited], [mine, theirs])
    assert _check(text, [{**cited, "job_id": "job-2"}], [mine, theirs]) == []
    assert "cell:C10" in _check(text, [{**cited, "job_id": "job-3"}], [mine, theirs])


def test_a_citation_carries_the_job_of_its_observation() -> None:
    theirs = {**observation("row", "2030", "9.5", "C10"), "job_id": "job-2"}
    grounded = ground_reply(
        question="Какой DSCR?", text="В 2030 значение 9.5.", observations=[theirs],
        calculations=[], brief_values=[],
    )
    assert grounded["citations"][0]["job_id"] == "job-2"
    plain = ground_reply(
        question="Какой DSCR?", text="В 2030 значение 1.5.",
        observations=[observation("row", "2030", "1.5", "C10")], calculations=[], brief_values=[],
    )
    assert "job_id" not in plain["citations"][0]


def test_number_outside_citation_and_period_fails() -> None:
    obs = observation("row", "2030", "1.5", "C10")
    gaps = _check(
        "В 2030 значение 1.5, а запас 7.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.5"}],
        [obs],
    )
    assert "number:7" in gaps


def test_digit_inside_a_period_id_is_cited() -> None:
    obs = observation("row", "scenario-4", "300000000", "C10")
    citation = {
        "row_key": "row",
        "period_id": "scenario-4",
        "cell": "C10",
        "value": "300000000",
    }
    gaps = _check("CAPEX в scenario-4: 300000000", [citation], [obs])
    assert gaps == []
    stray = _check("CAPEX в scenario-4: 300000000 и ещё 7", [citation], [obs])
    assert "number:7" in stray


def test_period_token_that_is_not_numeric_is_not_a_number() -> None:
    obs = observation("row", "Y5", "1.5", "C10")
    gaps = _check(
        "В Y5 значение 1.5.",
        [{"row_key": "row", "period_id": "Y5", "cell": "C10", "value": "1.5"}],
        [obs],
    )
    assert gaps == []


def test_empty_cache_passes_without_a_number() -> None:
    obs = observation("row", "2030", "", "C10", status="empty")
    gaps = _check(
        "Ячейка empty.",
        [
            {
                "row_key": "row",
                "period_id": "2030",
                "cell": "C10",
                "value": None,
                "value_status": "empty",
            }
        ],
        [obs],
    )
    assert gaps == []


def test_not_applicable_passes_without_zero() -> None:
    obs = observation("row", "2030", "", "C10", status="not_applicable")
    gaps = _check(
        "Ячейка not_applicable.",
        [
            {
                "row_key": "row",
                "period_id": "2030",
                "cell": "C10",
                "value": None,
                "value_status": "not_applicable",
            }
        ],
        [obs],
    )
    assert gaps == []


def test_empty_cited_as_zero_fails() -> None:
    obs = observation("row", "2030", "", "C10", status="empty")
    gaps = _check(
        "Значение 0.",
        [
            {
                "row_key": "row",
                "period_id": "2030",
                "cell": "C10",
                "value": "0",
                "value_status": "empty",
            }
        ],
        [obs],
    )
    assert any(item.startswith("cell:") for item in gaps)
    assert "number:0" in gaps


def test_wrong_cell_fails() -> None:
    obs = observation("row", "2030", "1.5", "C10")
    gaps = _check(
        "1.5",
        [{"row_key": "row", "period_id": "2030", "cell": "Z9", "value": "1.5"}],
        [obs],
    )
    assert "cell:Z9" in gaps


def test_scale_word_required_for_display_value() -> None:
    obs = observation(
        "row", "2030", "1.2", "C10", scale_factor=1_000_000, scale="m", normalized="1200000"
    )
    missing = _check(
        "Значение 1.2.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.2"}],
        [obs],
    )
    assert "scale:row" in missing
    present = _check(
        "Значение 1.2 млн.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.2"}],
        [obs],
    )
    assert present == []
    assert scale_display("k") == "тыс."
    assert scale_display("m") == "млн."
    assert scale_display("bn") == "млрд."


def test_explicit_zero_does_not_need_a_scale_word() -> None:
    obs = observation("row", "Y1", "0", "C10", status="zero_explicit", scale_factor=1000, scale="k")
    gaps = _check(
        "EBITDA 0.",
        [{"row_key": "row", "period_id": "Y1", "cell": "C10", "value": "0"}],
        [obs],
        question="Какой EBITDA в Y1?",
    )
    assert "scale:row" not in gaps


def test_normalized_value_does_not_need_a_scale_word() -> None:
    obs = observation("row", "2030", "1.2", "C10", scale_factor=1000, scale="k", normalized="1200")
    gaps = _check(
        "В шкале книги 1200.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1200"}],
        [obs],
    )
    assert gaps == []


def test_scale_token_is_not_a_substring_of_another_word() -> None:
    obs = observation("row", "2030", "1.2", "C10", scale_factor=1000, scale="m", normalized="1200")
    gaps = _check(
        "The amount is 1.2.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.2"}],
        [obs],
    )
    assert "scale:row" in gaps


def test_compare_needs_two_sides() -> None:
    obs = observation("row", "2030", "1.5", "C10")
    gaps = _check(
        "1.5",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.5"}],
        [obs],
        question_type="compare",
    )
    assert gaps == ["compare_sides"]


def test_the_same_row_and_period_in_two_books_are_two_sides() -> None:
    mine = {**observation("row", "2030", "1.5", "C10"), "job_id": "job-1"}
    theirs = {**observation("row", "2030", "1.5", "C10"), "job_id": "job-2"}
    cited = {"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1.5"}
    gaps = _check(
        "1.5 и 1.5",
        [{**cited, "job_id": "job-1"}, {**cited, "job_id": "job-2"}],
        [mine, theirs],
        question_type="compare",
    )
    assert "compare_sides" not in gaps


def test_explain_label_without_a_why_question_does_not_need_a_precedent() -> None:
    obs = observation("row", "Y1", "0", "C10", status="zero_explicit")
    citation = [{"row_key": "row", "period_id": "Y1", "cell": "C10", "value": "0"}]
    gaps = _check(
        "EBITDA 0.",
        citation,
        [obs],
        question="Какой EBITDA в Y1?",
        question_type="explain",
        trace="none",
    )
    assert "precedent" not in gaps


@pytest.mark.parametrize(
    (
        "question",
        "question_type",
        "trace",
        "period",
        "value",
        "status",
        "precedents",
        "formula",
        "draft",
        "gap",
        "exact",
    ),
    [
        pytest.param(
            "Почему EBITDA равен 0?",
            "lookup",
            "none",
            "Y1",
            "0",
            "zero_explicit",
            None,
            None,
            "Почему EBITDA равен 0?",
            False,
            None,
            id="why-bare",
        ),
        pytest.param(
            "Почему EBITDA равен 0?",
            "lookup",
            "none",
            "Y1",
            "0",
            "zero_explicit",
            [{"cell": "A1", "value": "0"}],
            "=A1",
            "Почему EBITDA равен 0?",
            True,
            None,
            id="why-formula-omitted",
        ),
        pytest.param(
            "Почему EBITDA равен 0?",
            "lookup",
            "none",
            "Y1",
            "0",
            "zero_explicit",
            [{"cell": "A1", "value": "0"}],
            "=A1",
            "Почему EBITDA равен 0? Формула C10: =A1. Входы: A1 = 0",
            False,
            None,
            id="why-formula-quoted",
        ),
        pytest.param(
            "Какой EBITDA в Y1?",
            "lookup",
            "precedents",
            "Y1",
            "0",
            "zero_explicit",
            None,
            None,
            "EBITDA 0.",
            False,
            None,
            id="trace-bare",
        ),
        pytest.param(
            "Какой EBITDA в Y1?",
            "lookup",
            "precedents",
            "Y1",
            "0",
            "zero_explicit",
            [{"cell": "A1"}],
            None,
            "EBITDA 0.",
            True,
            None,
            id="trace-linked",
        ),
        pytest.param(
            "Почему 1.5?",
            "lookup",
            "none",
            "2030",
            "1.5",
            "cached",
            None,
            None,
            "Почему 1.5?",
            False,
            None,
            id="why-number-bare",
        ),
        pytest.param(
            "Почему 1.5?",
            "lookup",
            "none",
            "2030",
            "1.5",
            "cached",
            [{"cell": "A1"}],
            None,
            "Почему 1.5?",
            True,
            None,
            id="why-number-linked",
        ),
        pytest.param(
            "Почему 1.5?",
            "lookup",
            "none",
            "2030",
            "1.5",
            "cached",
            [{"cell": "A1"}],
            None,
            "Почему 1.5? Вход A1.",
            False,
            [],
            id="why-number-cited",
        ),
    ],
)
def test_precedent_gap_follows_formula_or_direct_input(
    question: str,
    question_type: str,
    trace: str,
    period: str,
    value: str,
    status: str,
    precedents: list[dict] | None,
    formula: str | None,
    draft: str,
    gap: bool,
    exact: list[str] | None,
) -> None:
    cited = [{"row_key": "row", "period_id": period, "cell": "C10", "value": value}]
    observed = observation("row", period, value, "C10", status=status, precedents=precedents)
    if formula is not None:
        observed["formula"]["text"] = formula
    gaps = _check(
        draft,
        cited,
        [observed],
        question=question,
        question_type=question_type,
        trace=trace,
    )
    assert ("precedent" in gaps) is gap
    if exact is not None:
        assert gaps == exact


def test_a_calculator_result_is_allowed() -> None:
    obs = observation("row", "Y5", "10", "C5")
    other = observation("row", "Y10", "20", "C10")
    grounded = ground_reply(
        question="Посчитай отношение.",
        text="В Y5 значение 10, в Y10 значение 20, отношение 2.",
        observations=[obs, other],
        calculations=[{"ok": True, "result": "2", "literals": []}],
        brief_values=[],
    )
    assert grounded["satisfactory"] is True
    assert {item["period_id"] for item in grounded["citations"]} == {"Y5", "Y10"}


def test_a_foreign_number_replaces_the_sentence() -> None:
    grounded = ground_reply(
        question="Какой EBITDA?",
        text="EBITDA равен 7.",
        observations=[],
        calculations=[],
        brief_values=[],
    )
    assert grounded["draft"] == "Подтверждённого числа в срезе нет."
    assert grounded["satisfactory"] is False


def test_a_missing_scale_word_is_appended() -> None:
    obs = observation("row", "Y5", "10", "C5", scale="k", scale_factor=1000)
    grounded = ground_reply(
        question="Какой EBITDA в Y5?",
        text="EBITDA равен 10.",
        observations=[obs],
        calculations=[],
        brief_values=[],
    )
    assert "тыс." in grounded["draft"]
    assert grounded["satisfactory"] is True


def test_a_brief_number_without_a_citation_is_not_satisfactory() -> None:
    grounded = ground_reply(
        question="Обзор",
        text="Долг 2.",
        observations=[],
        calculations=[],
        brief_values=["2"],
    )
    assert grounded["draft"] == "Долг 2."
    assert grounded["citations"] == []
    assert grounded["gaps"] == ["citation:none"]
    assert grounded["satisfactory"] is False


def test_a_declared_label_is_not_a_number_without_a_source() -> None:
    declared = ground_reply(
        question="DSCR за Q1 2024",
        text="dscr за Q1 2024 не рассчитан.",
        observations=[],
        calculations=[],
        brief_values=[],
        enforce_numbers=False,
        shown_labels=["Q1 2024"],
    )
    assert declared["gaps"] == []


@pytest.mark.parametrize(
    "text",
    [
        "Q1 2024: рост 12.",
        "Q1 2024 не рассчитан, выручка 2024 тыс.",
        "Q1 2024 не рассчитан, а в Q1 вырос на 1.",
    ],
)
def test_a_digit_beside_a_declared_label_is_still_a_number_without_a_source(text: str) -> None:
    # Цифра, совпавшая с куском подписи, но стоящая вне подписи, источника не имеет.
    grounded = ground_reply(
        question="DSCR",
        text=text,
        observations=[],
        calculations=[],
        brief_values=["12", "2024", "1"],
        shown_labels=["Q1 2024"],
    )
    assert grounded["gaps"] == ["citation:none"]


def _grounded(text: str, labels: list[str]) -> dict:
    return ground_reply(
        question="DSCR",
        text=text,
        observations=[],
        calculations=[],
        brief_values=[],
        enforce_numbers=False,
        shown_labels=labels,
    )


def test_a_label_hides_only_as_many_occurrences_as_were_declared() -> None:
    # Подписи объявлены по разу, а «2029» в «Итого: 2029» вписано не как подпись: источника нет.
    grounded = _grounded("Есть значения за: 2028, 2029. Итого: 2029", ["2028", "2029"])
    assert grounded["gaps"] == ["citation:none"]


def test_a_label_written_twice_is_declared_twice_and_hides_both() -> None:
    # Две строки с одним периодом: код вписал подпись дважды и объявил дважды.
    grounded = _grounded(
        "Строка А за 2028. Строка Б за 2028.",
        ["Строка А", "Строка Б", "2028", "2028"],
    )
    assert grounded["gaps"] == []


def test_a_counter_equal_to_a_label_is_checked_like_any_other_number() -> None:
    # Вердикт не зависит от того, совпала ли подпись по тексту с числом в соседней фразе.
    same = _grounded("1 и 2. Показаны 1 из 2", ["1", "2"])
    named = _grounded(
        "Резерв 1 и Отложенный резерв 2. Показаны 1 из 2",
        ["Резерв 1", "Отложенный резерв 2"],
    )
    assert same["gaps"] == named["gaps"] == ["citation:none"]


def test_a_label_inside_another_number_is_not_cut() -> None:
    # Граница слова: подпись «2028» не режет кусок числа 12028 или 2028.5.
    grounded = _grounded("Значения: 12028 и 2028.5", ["2028"])
    assert grounded["gaps"] == ["citation:none"]


def test_labels_declared_in_text_counts_occurrences_longest_first() -> None:
    from finance_context_agent.citations import declared_in

    found = declared_in("Резерв 1. Резерв 1. Строка 1", ["1", "Резерв 1"])
    assert sorted(found) == ["1", "Резерв 1", "Резерв 1"]


def test_a_calculation_without_a_result_does_not_declare_labels() -> None:
    # Подписи объявляет код отдельным полем, а не пустой результат калькуляции.
    grounded = ground_reply(
        question="DSCR",
        text="dscr за 2015 не рассчитан.",
        observations=[],
        calculations=[{"ok": True, "result": "", "literals": ["2015"]}],
        brief_values=[],
    )
    assert grounded["gaps"] == ["citation:none"]


def test_a_number_with_a_citation_has_no_gap() -> None:
    row = observation("debt", "Y1", "2", "C10", label="Долг")
    grounded = ground_reply(
        question="Какой долг?",
        text="Долг: 2.",
        observations=[row],
        calculations=[],
        brief_values=[],
    )
    assert grounded["citations"]
    assert grounded["gaps"] == []
    assert grounded["satisfactory"] is True


def test_a_text_without_numbers_and_citations_has_no_gap() -> None:
    grounded = ground_reply(
        question="Привет",
        text="Здравствуйте.",
        observations=[],
        calculations=[],
        brief_values=[],
    )
    assert grounded["gaps"] == []
    assert grounded["satisfactory"] is True


def test_an_unenforced_number_without_a_citation_has_a_reason() -> None:
    grounded = ground_reply(
        question="Что там?",
        text="Там 7.",
        observations=[],
        calculations=[],
        brief_values=[],
        enforce_numbers=False,
    )
    assert grounded["gaps"] == ["citation:none"]
    assert grounded["satisfactory"] is False


def test_satisfactory_always_follows_gaps() -> None:
    cases = [
        ("Долг 2.", ["2"], True),
        ("Долг 9.", ["2"], True),
        ("Долг 9.", ["2"], False),
        ("Без чисел.", [], True),
    ]
    for text, brief, enforce in cases:
        grounded = ground_reply(
            question="Обзор",
            text=text,
            observations=[],
            calculations=[],
            brief_values=brief,
            enforce_numbers=enforce,
        )
        assert grounded["satisfactory"] is (not grounded["gaps"])


def test_thousands_separator_matches() -> None:
    obs = observation("row", "2030", "1200", "C10")
    gaps = _check(
        "Сумма 1 200.",
        [{"row_key": "row", "period_id": "2030", "cell": "C10", "value": "1200"}],
        [obs],
    )
    assert gaps == []


def _ground(text: str, obs: dict) -> dict:
    return ground_reply(
        question="Покажи значение.",
        text=text,
        observations=[obs],
        calculations=[],
        brief_values=[],
    )


@pytest.mark.parametrize("value", ["7.5091174244880696E-2", "-7.58E-2", "2.1191226551309228E-10"])
def test_an_exponent_value_is_not_split_into_foreign_numbers(value: str) -> None:
    obs = observation("row", "Y5", value, "C5", normalized="0.075")
    grounded = _ground(f"В Y5 значение {value}.", obs)
    assert grounded["draft"] != "Подтверждённого числа в срезе нет."
    assert grounded["satisfactory"] is True
    assert [item["period_id"] for item in grounded["citations"]] == ["Y5"]


def test_a_date_value_is_not_split_into_foreign_numbers() -> None:
    obs = observation("row", "Y5", "15.02.2026", "C5", normalized="15.02.2026")
    grounded = _ground("Дата в Y5: 15.02.2026.", obs)
    assert grounded["draft"] != "Подтверждённого числа в срезе нет."
    assert grounded["satisfactory"] is True


def test_a_foreign_number_next_to_an_exponent_value_still_refuses() -> None:
    obs = observation("row", "Y5", "7.5091174244880696E-2", "C5", normalized="0.075")
    grounded = _ground("В Y5 значение 7.5091174244880696E-2, а запас 42.", obs)
    assert grounded["draft"] == "Подтверждённого числа в срезе нет."
    assert grounded["gaps"] == ["number:42"]


def test_a_piece_of_an_exponent_value_standing_alone_is_foreign() -> None:
    obs = observation("row", "Y5", "7.5091174244880696E-2", "C5", normalized="0.075")
    grounded = _ground("В Y5 значение 2.", obs)
    assert grounded["draft"] == "Подтверждённого числа в срезе нет."
    assert grounded["gaps"] == ["number:2"]


def test_verify_answer_accepts_an_exponent_and_a_date_whole() -> None:
    exp = observation("row", "Y5", "7.5091174244880696E-2", "C5", normalized="0.075")
    date = observation("when", "Y5", "15.02.2026", "C6", normalized="15.02.2026")
    gaps = _check(
        "В Y5 значение 7.5091174244880696E-2, дата 15.02.2026.",
        [
            {"row_key": "row", "period_id": "Y5", "cell": "C5", "value": "7.5091174244880696E-2"},
            {"row_key": "when", "period_id": "Y5", "cell": "C6", "value": "15.02.2026"},
        ],
        [exp, date],
    )
    assert gaps == []


def test_verify_answer_still_flags_a_foreign_number_near_an_exponent() -> None:
    exp = observation("row", "Y5", "7.5091174244880696E-2", "C5", normalized="0.075")
    gaps = _check(
        "В Y5 значение 7.5091174244880696E-2 и 42.",
        [{"row_key": "row", "period_id": "Y5", "cell": "C5", "value": "7.5091174244880696E-2"}],
        [exp],
    )
    assert gaps == ["number:42"]
