"""Модели групп компаний: листы одного шаблона и свод (pipeline/model_groups.py)."""
import time

import pytest

from finance_context_agent.finance import common, roles
from finance_context_agent.finance.model_groups import detect_groups, repeats

ENTITIES = ("Компания А", "Компания Б", "Компания В")
LABELS = ["Выручка", "Себестоимость", "Амортизация", "EBITDA", "Капитальные затраты"] + \
         [f"Статья {i}" for i in range(1, 21)]
YEARS = ("2024", "2025")


def _group_model():
    """Три компании одного шаблона и свод «Группа», который их складывает;
    «Итоги» - другой лист, своего шаблона."""
    sheets, idx = [], {}
    scale = {"Компания А": 1.0, "Компания Б": 2.0, "Компания В": 3.0}
    for name in ENTITIES + ("Группа",):
        cells = []
        for r, label in enumerate(LABELS, start=5):
            cells.append([r, 1, None, label])
            for c, y in enumerate(YEARS, start=3):
                if name == "Группа":
                    col = "CD"[c - 3]
                    f = "=" + "+".join(f"'{e}'!{col}{r}" for e in ENTITIES)
                    v = sum(100.0 * r * scale[e] for e in ENTITIES)
                    cells.append([r, c, f, v])
                else:
                    v = 100.0 * r * scale[name]
                    cells.append([r, c, None, v])
                idx.setdefault(
                    f"{name}!{label}",
                    {
                        "sheet": name,
                        "row": r,
                        "units": "тыс. руб.",
                        "time_semantics": "FLOW",
                        "period_class": {},
                        "percent": False,
                        "alias_of": None,
                        "cells": {},
                        "vals": {},
                    },
                )
                rec = idx[f"{name}!{label}"]
                rec["cells"][y] = (r, c)
                rec["vals"][y] = (v, f"{'CD'[c - 3]}{r}", v)
        sheets.append(
            {
                "name": name,
                "state": "visible",
                "role": "calc",
                "max_row": 40,
                "max_col": 4,
                "hidden_rows": [],
                "hidden_cols": [],
                "merged": [],
                "cells": cells,
                "comments": [],
            }
        )
    sheets.append({"name": "Итоги", "state": "visible", "role": "calc", "max_row": 5, "max_col": 4,
                   "hidden_rows": [], "hidden_cols": [], "merged": [],
                   "cells": [[5, 1, None, "Выручка группы"], [5, 3, None, 1.0]], "comments": []})
    return common.Model({"file": "книга", "iterative": False, "sheets": sheets}), idx


def test_companies_of_one_template_and_their_consolidation_are_detected():
    model, idx = _group_model()
    g = detect_groups(model, idx)
    assert len(g.families) == 1 and set(g.families[0]) == set(ENTITIES) | {"Группа"}
    assert g.consolidation_of("Компания А") == "Группа"
    assert g.is_entity("Компания В") and not g.is_entity("Группа") and not g.is_entity("Итоги")
    assert g.same_template("Компания А", "Компания В") and not g.same_template(
        "Компания А", "Итоги"
    )


def test_group_roles_come_from_the_consolidation():
    """компания: выручка из «Итоги», EBITDA из «Группа», DSCR из «Компания В»."""
    model, idx = _group_model()
    cand = roles.resolve_roles(model, idx)
    for code in ("REVENUE", "EBITDA", "DA"):
        assert cand[code][0].rec["sheet"] == "Группа", code


def _with_extra_sheet(formula_of):
    """Группа + лист «Свод» ДРУГОГО шаблона, формулы которого строит formula_of(r, col)."""
    model, idx = _group_model()
    data = [
        {
            "name": s.name,
            "state": "visible",
            "role": "calc",
            "max_row": 40,
            "max_col": 4,
            "hidden_rows": [],
            "hidden_cols": [],
            "merged": [],
            "comments": [],
            "cells": [[r, c, f, v] for r, c, f, v in s.cells],
        }
        for s in model.sheets
        if s.name != "Группа"
    ]
    cells = [[r, 3, formula_of(r, "C"), 600.0 * r] for r in range(5, 12)]
    data.append(
        {
            "name": "Свод",
            "state": "visible",
            "role": "calc",
            "max_row": 12,
            "max_col": 3,
            "hidden_rows": [],
            "hidden_cols": [],
            "merged": [],
            "comments": [],
            "cells": cells,
        }
    )
    idx = {k: v for k, v in idx.items() if not k.startswith("Группа!")}
    return common.Model({"file": "книга", "iterative": False, "sheets": data}), idx


def test_consolidation_of_another_template_is_found_but_a_scenario_switch_is_not():
    model, idx = _with_extra_sheet(
        lambda r, col: "=" + "+".join(f"'{e}'!{col}{r}" for e in ENTITIES)
    )
    g = detect_groups(model, idx)
    assert g.is_consolidation("Свод") and g.is_entity("Компания А")
    # CHOOSE по номеру сценария - переключатель (компания: листы Inputs БАЗ/КОН/ОПТ), не свод.
    model, idx = _with_extra_sheet(
        lambda r, col: "=CHOOSE($A$1," + ",".join(f"'{e}'!{col}{r}" for e in ENTITIES) + ")")
    g = detect_groups(model, idx)
    assert not g.is_consolidation("Свод") and not g.is_entity("Компания А")
    assert g.same_template("Компания А", "Компания Б")


def test_model_without_clone_sheets_has_no_groups():
    model, idx = _group_model()
    solo = {k: v for k, v in idx.items() if k.startswith("Компания А!")}
    model._groups = None
    assert not detect_groups(model, solo)


def test_consolidation_by_3d_reference_is_found():
    """компания: свод =SUM('<:>'!C5) по листам между пустыми маркерами
    «<» и «>» - без раскрытия 3D-ссылки свод не находился."""
    model, idx = _with_extra_sheet(lambda r, col: f"=SUM('<:>'!{col}{r})")
    marker = {"state": "visible", "role": "calc", "max_row": 1, "max_col": 1, "hidden_rows": [],
              "hidden_cols": [], "merged": [], "comments": [], "cells": []}
    data = [{"name": s.name, "state": "visible", "role": "calc", "max_row": 40, "max_col": 4,
             "hidden_rows": [], "hidden_cols": [], "merged": [], "comments": [],
             "cells": [[r, c, f, v] for r, c, f, v in s.cells]} for s in model.sheets]
    names = [d["name"] for d in data]
    first, last = names.index(ENTITIES[0]), names.index(ENTITIES[-1])
    data = (
        data[:first]
        + [dict(marker, name="<")]
        + data[first : last + 1]
        + [dict(marker, name=">")]
        + data[last + 1 :]
    )
    model = common.Model({"file": "книга", "iterative": False, "sheets": data})
    g = detect_groups(model, idx)
    assert g.is_consolidation("Свод") and g.is_entity("Компания В")


def test_zero_row_on_the_consolidation_does_not_win():
    """компания: DSCR на своде - одни нули (по проекту не посчитан), на листах
    частей - настоящие значения. Нулевая строка свода бонуса не получает."""
    model, idx = _group_model()
    for name in ENTITIES + ("Группа",):
        idx[f"{name}!DSCR"] = {
            "sheet": name,
            "row": 40,
            "units": "x",
            "time_semantics": "RATE",
            "period_class": {},
            "percent": False,
            "alias_of": None,
            "cells": {},
            "vals": {y: ((0.0 if name == "Группа" else 1.3), "C40", 0) for y in YEARS},
        }
    model._groups = None
    top = roles.resolve_roles(model, idx)["DSCR"][0]
    assert top.rec["sheet"] != "Группа"



BLOCK = ["Поставки", "Монтаж", "Прочие вложения", "Capex", "Займ на конец периода"]


def _blocks(kinds, labels=BLOCK, start=10, sheet="Расчёт"):
    """Блоки строк друг под другом. kind: live - на формулах, copy - числа с той же
    историей, other - числа без единого общего значения."""
    idx, formulas, row = {}, {}, start
    for n, kind in enumerate(kinds):
        for i, label in enumerate(labels):
            history = 10.0 * (i + 1) + (n * 1000 if kind == "other" else 0)
            forecast = history + 7.0 * n + (3 if kind == "other" else 0)
            rec = {"sheet": sheet, "row": row, "units": "тыс. руб.", "time_semantics": "FLOW",
                   "period_class": {}, "percent": False, "primary": label,
                   "cells": {"2024": (row, 3), "2025": (row, 4)},
                   "vals": {"2024": (history, f"C{row}", history),
                            "2025": (forecast, f"D{row}", forecast)}}
            idx[f"{sheet}!{label} [стр.{row}]"] = rec
            if kind == "live":
                formulas[row, 4] = "=A1"
            row += 1
        row += 2
    cells = [[r, c, f, 0] for (r, c), f in formulas.items()]
    data = {"name": sheet, "state": "visible", "role": "calc", "max_row": row, "max_col": 4,
            "hidden_rows": [], "hidden_cols": [], "merged": [], "comments": [], "cells": cells}
    model = common.Model({"file": "книга", "iterative": False, "sheets": [data]})
    return model, idx


def _rows(start, block):
    return [start + block * (len(BLOCK) + 2) + i for i in range(len(BLOCK))]


@pytest.mark.parametrize(("kinds", "live"), [
    (("live", "copy"), 0),
    (("copy", "live", "copy", "copy"), 1),
    (("live", "other"), None),
    (("copy", "copy"), None),
    (("live", "live", "copy"), None),
])
def test_typed_copies_of_a_repeated_block(kinds, live):
    model, idx = _blocks(kinds)
    variants, copies = repeats(model, idx)
    first, second = (("Расчёт", _rows(10, n)[3]) for n in (0, 1))
    assert (frozenset((first, second)) in variants) == (kinds[:2] not in (
        ("live", "live"), ("live", "other")))
    expected = {} if live is None else {
        ("Расчёт", copy): original
        for n in range(len(kinds)) if n != live
        for copy, original in zip(_rows(10, n), _rows(10, live), strict=True)}
    assert copies == expected


@pytest.mark.parametrize("labels", [
    ["Capex", "Монтаж", "Capex", "Прочие", "Аренда", "Capex"],
    ["Capex", "Монтаж", "Поставки"] * 2,
])
def test_a_repeated_label_without_a_repeated_block_is_not_one_place(labels):
    idx = {f"С!{label} [стр.{r}]": {"sheet": "С", "row": r, "cells": {}, "vals": {}}
           for r, label in enumerate(labels, 1)}
    assert repeats(None, idx) == (set(), {})


def _set(rec, period, value):
    rec["vals"][period] = (value, rec["vals"][period][1], value)


def _credits():
    """Три кредита одной формы с одинаковой первой выборкой; формулы только в первом."""
    model, idx = _blocks(["live", "copy", "copy"])
    for n in (1, 2):
        for row in _rows(10, n)[1:]:
            rec = idx[f"Расчёт!{BLOCK[(row - 10) % (len(BLOCK) + 2)]} [стр.{row}]"]
            _set(rec, "2024", rec["vals"]["2024"][0] + 100.0 * n)
    return model, idx


def test_one_equal_number_does_not_make_another_credit_a_copy():
    model, idx = _credits()
    assert repeats(model, idx) == (set(), {})


def test_a_register_of_one_label_is_not_parsed_and_is_fast(caplog):
    idx = {f"С!Итого [стр.{r}]": {"sheet": "С", "row": r, "cells": {}, "vals": {}}
           for r in range(1, 1001)}
    started = time.perf_counter()
    with caplog.at_level("INFO"):
        assert repeats(None, idx) == (set(), {})
    assert time.perf_counter() - started < 0.5
    assert "reason=register" in caplog.text


def test_copies_found_on_the_whole_book_survive_a_narrowed_index():
    model, idx = _blocks(["live", "copy"])
    found = repeats(model, idx)
    assert found[1]
    narrowed = {k: dict(r, vals={"2025": r["vals"]["2025"]}) for k, r in idx.items()}
    assert repeats(model, narrowed) == found


def test_many_big_repeated_blocks_are_parsed_quickly():
    idx, row = {}, 1
    for _ in range(10):
        for n in range(200):
            idx[f"С!Статья {n} [стр.{row}]"] = {
                "sheet": "С", "row": row, "cells": {}, "vals": {"2024": (1.0 + n, "A1", 1.0)}}
            row += 1
    started = time.perf_counter()
    variants, _copies = repeats(None, idx)
    assert time.perf_counter() - started < 2
    assert len(variants) == 200 * 45


def _packed(blocks, sheet="Расчёт"):
    """Блоки строк вплотную, без пустых строк. Строка: (подпись, история, прогноз,
    на формуле)."""
    idx, formulas = {}, []
    for row, (label, history, forecast, live) in enumerate(
            (line for block in blocks for line in block), 10):
        idx[f"{sheet}!{label} [стр.{row}]"] = {
            "sheet": sheet, "row": row, "units": "тыс. руб.", "time_semantics": "FLOW",
            "period_class": {}, "percent": False, "primary": label,
            "cells": {"2024": (row, 3), "2025": (row, 4)},
            "vals": {"2024": (history, f"C{row}", history),
                     "2025": (forecast, f"D{row}", forecast)}}
        if live:
            formulas.append([row, 4, "=A1", 0])
    data = {"name": sheet, "state": "visible", "role": "calc", "max_row": 100, "max_col": 4,
            "hidden_rows": [], "hidden_cols": [], "merged": [], "comments": [], "cells": formulas}
    return common.Model({"file": "книга", "iterative": False, "sheets": [data]}), idx


PACKED = ["Монтаж", "Поставки", "Прочие", "Capex"]


def _packed_block(live, changed=()):
    """changed - номера строк с другой историей."""
    return [(label, 10.0 * (i + 1) + (500 if i in changed else 0),
             (20.0 if live else 40.0) if label == "Capex" else 7.0, live)
            for i, label in enumerate(PACKED)]


def _stray(label):
    return [(label, 999.0, 999.0, False)]


@pytest.mark.parametrize(("before", "typed", "after"), [
    ([], 1, _stray("Монтаж")),
    (_stray("Capex"), 1, []),
    (_stray("Capex"), 1, _stray("Монтаж")),
    ([], 2, []),
    ([], 2, _stray("Монтаж")),
    (_stray("Capex"), 2, _stray("Монтаж")),
])
def test_copies_of_blocks_without_gaps_do_not_depend_on_the_extra_rows(before, typed, after):
    blocks = [_packed_block(True), *[_packed_block(False)] * typed]
    model, idx = _packed([before, *blocks, after])
    first = 10 + len(before)
    assert repeats(model, idx)[1] == {
        ("Расчёт", first + 4 * n + i): first + i
        for n in range(1, typed + 1) for i in range(4)}


@pytest.mark.parametrize("odd", [0, 1, 2])
def test_a_packed_block_with_another_history_is_not_a_variant(odd):
    blocks = [_packed_block(n == 0) for n in range(3)]
    blocks[odd] = _packed_block(odd == 0, changed=(1, 2))
    model, idx = _packed(blocks)
    variants, _copies = repeats(model, idx)
    rows = {row for pair in variants for _, row in pair}
    assert rows == {10 + 4 * n + i for n in range(3) if n != odd for i in range(4)}


def test_a_chain_does_not_join_rows_that_start_differently():
    """Средний блок без первого года совпадает с обоими соседями, а они между собой - нет."""
    model, idx = _packed([_packed_block(True), _packed_block(False),
                          _packed_block(False, changed=range(4))])
    for rec in idx.values():
        _set(rec, "2025", 7.0)
        if rec["row"] in range(14, 18):
            _set(rec, "2024", None)
    variants, _copies = repeats(model, idx)
    pairs = {tuple(sorted(row for _, row in pair)) for pair in variants}
    assert pairs == {(r, r + 4) for r in range(10, 18)}


@pytest.mark.parametrize(("before", "after"), [
    (_stray("Capex"), []), ([], _stray("Монтаж")), (_stray("Capex"), _stray("Монтаж"))])
@pytest.mark.parametrize("changed", [0, 1, 2, 3])
def test_extra_rows_do_not_hide_a_block_with_another_history(before, after, changed):
    typed = _packed_block(False, changed=(changed,))
    model, idx = _packed([before, _packed_block(True), typed, typed, after])
    variants, copies = repeats(model, idx)
    first = 10 + len(before)
    live = {("Расчёт", first + i) for i in range(4)}
    assert variants and not any(pair & live for pair in variants) and copies == {}


def test_a_blank_extra_row_does_not_cut_the_block():
    labels = [*PACKED, "Аренда"]
    block = [(label, 10.0 * (i + 1), 7.0, False) for i, label in enumerate(labels)]
    live = [(*line[:3], True) for line in block]
    model, idx = _packed([live, block, [("Монтаж", None, None, False)]])
    copies = repeats(model, idx)[1]
    assert copies.items() >= {("Расчёт", 15 + i): 10 + i for i in range(5)}.items()
