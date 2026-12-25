"""Модели групп компаний: листы одного шаблона и свод (pipeline/model_groups.py)."""
from finance_context_agent.finance import common, roles
from finance_context_agent.finance.model_groups import detect_groups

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

