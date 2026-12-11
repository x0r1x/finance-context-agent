"""Вопрос из N частей: каждая часть отвечена или названа с gap (N от 1 до 6).

Подписи синтетические. Класс: потолок «два-три предмета» в разбиении вопроса на части и в проверке
полноты (docs/architecture.md §8, «Часть вопроса и её слоты», «Покрытие плана»).
"""

from __future__ import annotations

import pytest

from tests.fakes import observation
from tests.test_operations import _ask, _book, _obs, _row

LABELS = ["Статья Альфа", "Статья Бета", "Статья Гамма", "Статья Дельта", "Статья Эпсилон",
          "Статья Зета"]
YEARS = ["2022", "2023", "2024"]


def _parser(count, *, empty=()):
    rows = [_row(f"r{i}", LABELS[i]) for i in range(count)]
    seen = {
        f"r{i}": _obs(f"r{i}", [(y, str(100 * (i + 1) + n)) for n, y in enumerate(YEARS)])
        for i in range(count)
        if i not in empty
    }
    for i in empty:
        # Строка есть, ячейки пусты: парсер отдаёт наблюдения со статусом ``empty``.
        seen[f"r{i}"] = [
            observation(f"r{i}", y, "", f"{'BCD'[n]}5", status="empty") for n, y in enumerate(YEARS)
        ]
    return _book(rows, seen)


def _listed(parts):
    return ", ".join(parts[:-1]) + " и " + parts[-1] if len(parts) > 1 else parts[0]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6])
async def test_every_part_with_its_own_period_is_answered(count):
    parts = [f"{LABELS[i]} за {YEARS[i % 3]}" for i in range(count)]
    snap, _ = await _ask(_parser(count), "Покажи " + _listed(parts))
    text = snap.values["draft"]
    for i in range(count):
        assert str(100 * (i + 1) + i % 3) in text, (i, text)
    assert not [g for g in snap.values["gaps"] if g.startswith("plan_unmet")]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6])
async def test_every_part_with_a_shared_period_is_answered(count):
    snap, _ = await _ask(_parser(count), f"Покажи {_listed(LABELS[:count])} за 2023")
    text = snap.values["draft"]
    for i in range(count):
        assert str(100 * (i + 1) + 1) in text, (i, text)
    assert not [g for g in snap.values["gaps"] if g.startswith("plan_unmet")]


@pytest.mark.parametrize("count", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("missing", [0, 1, 2, 3, 4, 5])
async def test_a_part_without_data_is_named_never_dropped(count, missing):
    if missing >= count:
        pytest.skip("номер вне вопроса")
    snap, _ = await _ask(
        _parser(count, empty=(missing,)), f"Покажи {_listed(LABELS[:count])} за 2023"
    )
    text = snap.values["draft"]
    gaps = " ".join(snap.values["gaps"])
    for i in range(count):
        if i != missing:
            assert str(100 * (i + 1) + 1) in text, (i, text)
    assert LABELS[missing] in text or str(missing + 1) in gaps or "не нашёл" in text, (
        text,
        snap.values["gaps"],
    )
    assert snap.values["satisfactory"] is False or snap.values["gaps"], text


@pytest.mark.parametrize("count", [1, 2, 3, 5])
async def test_a_row_without_a_period_axis_is_named_when_a_period_is_asked(count):
    parser = _parser(count)
    scalar = _row("z", "Статья Йота")
    scalar["axis_ids"] = []
    parser.rows["job-1"] = [*parser.rows["job-1"], scalar]
    snap, _ = await _ask(parser, f"Покажи {_listed([*LABELS[:count], 'Статья Йота'])} за 2023")
    text = snap.values["draft"]
    for i in range(count):
        assert str(100 * (i + 1) + 1) in text, text
    assert "Статья Йота" in text
    assert "row_period_miss:Статья Йота" in snap.values["gaps"]


async def test_a_part_without_values_is_named_with_row_empty_among_answered_ones():
    snap, _ = await _ask(_parser(3, empty=(1,)), f"Покажи {_listed(LABELS[:3])} за 2023")
    assert "Нет значений в ячейках строк: Статья Бета." in snap.values["draft"]
    assert "row_empty:Статья Бета" in snap.values["gaps"]
