from finance_context_agent.calculate import calculate


def _cell(value: str, status: str = "cached") -> dict:
    return {
        "row_key": "row",
        "period_id": "Y1",
        "value": value,
        "value_status": status,
    }


def test_ratio_of_two_cells() -> None:
    done = calculate(
        "(b-a)/a",
        {"a": _cell("10"), "b": {**_cell("15"), "period_id": "Y5"}},
    )
    assert done["ok"] is True
    assert done["result"] == "0.5"
    assert [item["name"] for item in done["inputs"]] == ["a", "b"]


def test_mean_uses_an_integer_count() -> None:
    done = calculate("(a+b+c)/3", {"a": _cell("1"), "b": _cell("2"), "c": _cell("3")})
    assert done["ok"] is True
    assert done["result"] == "2"
    assert done["literals"] == [3]


def test_explicit_zero_is_zero() -> None:
    done = calculate("a+b", {"a": _cell("0", "zero_explicit"), "b": _cell("4")})
    assert done["ok"] is True
    assert done["result"] == "4"


def test_empty_input_is_not_zero() -> None:
    done = calculate("a+b", {"a": _cell("", "empty"), "b": _cell("4")})
    assert done["ok"] is False
    assert done["reason"] == "пустой вход"


def test_division_by_zero_is_refused() -> None:
    done = calculate("a/b", {"a": _cell("4"), "b": _cell("0", "zero_explicit")})
    assert done["ok"] is False
    assert done["reason"] == "деление на ноль"


def test_expression_without_a_cell_is_refused() -> None:
    done = calculate("1+2", {})
    assert done["ok"] is False
    assert done["reason"] == "в выражении нет ячейки"


def test_float_literal_is_refused() -> None:
    done = calculate("a+1.5", {"a": _cell("1")})
    assert done["ok"] is False


def test_unknown_name_is_refused() -> None:
    done = calculate("a+b", {"a": _cell("1")})
    assert done["ok"] is False
    assert done["reason"] == "неизвестное имя"
