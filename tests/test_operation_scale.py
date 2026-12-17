"""Изменение строки считается в одной шкале на все периоды."""

import pytest

from tests.fakes import observation
from tests.test_operations import _ask, _book, _row

LABEL = "Маржа по сегменту B"


def _mixed(first, second):
    """Ячейка без единицы рядом с ячейкой «тыс.»: парсер умножил на тысячу только вторую."""
    return _book([_row("m", LABEL)], {"m": [
        observation("m", "2022", "100", "B5", scale_factor=first,
                    scale="thousand" if first else "unit",
                    normalized="100000" if first else "100"),
        observation("m", "2023", "125", "C5", scale_factor=second,
                    scale="thousand" if second else "unit",
                    normalized="125000" if second else "125"),
    ]})


@pytest.mark.parametrize(("first", "second", "noted"), [
    (None, 1000, "2022"), (1000, None, "2023"), (1000, 1000, None), (None, None, None),
])
async def test_growth_uses_one_scale_and_names_the_assumed_unit(first, second, noted):
    snap, _ = await _ask(
        _mixed(first, second), f"На сколько процентов выросла {LABEL} с 2022 по 2023?",
    )
    text = snap.values["draft"]
    assert "+25.00%" in text, text
    assert (f"за {noted} единица в книге не указана" in text) if noted else (
        "единица в книге не указана" not in text
    )
    assert not snap.values["gaps"]
