from finance_context_agent.finance import book as fcb_reader
from finance_context_agent.finance import common, roles


def _sheet(cells, name="Л"):
    """Лист для адаптера: {(строка, столбец): значение}; формулы - строкой с «=»."""
    rows = [
        [
            r,
            c,
            v if isinstance(v, str) and v.startswith("=") else None,
            None if isinstance(v, str) and v.startswith("=") else v,
        ]
        for (r, c), v in cells.items()
    ]
    return common.Model(
        {
            "file": "книга",
            "iterative": False,
            "sheets": [
                {
                    "name": name,
                    "state": "visible",
                    "role": "calc",
                    "max_row": 60,
                    "max_col": 30,
                    "hidden_rows": [],
                    "hidden_cols": [],
                    "merged": [],
                    "comments": [],
                    "cells": rows,
                }
            ],
        }
    )


def _axis(aid, header_row, cols, sheet="Л"):
    return {"id": aid, "sheet": sheet, "header_row": header_row, "grain": "year",
            "periods": [{"col": c, "text": str(2025 + i)} for i, c in enumerate(cols)]}


def _row(r, label, axes, unit=None):
    return {"row": r, "label": label, "label_path": [], "unit": None,
            "hints": {"scale": unit} if unit else {},
            "series": [{"axis_id": a, "values": ["1", "2", "3"]} for a in axes]}


def test_row_in_two_fcb_axes_becomes_one_series():
    """Строка под двумя осями FCB давала два ряда - в кандидатах роли она
    конкурировала сама с собой (регресс 17.10). Остаётся ось, покрывающая её данные."""
    cells = {(3, 3): 2025, (3, 4): 2026, (3, 5): 2027, (6, 7): 2025, (6, 8): 2026,
             (10, 2): "Выручка", (10, 3): 1, (10, 4): 2, (10, 5): 3}
    m = _sheet(cells)
    ctx = {"axes": [_axis("a1", 3, [3, 4, 5]), _axis("a2", 6, [7, 8])],
           "blocks": [{"rows": [_row(10, "Выручка", ["a1", "a2"])]}]}
    fcb_reader.attach(m, ctx, guard=False)
    series = [s for _sp, _p, ss in m.sheets[0]._fcb_series for s in ss]
    assert [(s["row"], sorted(s["cells"])) for s in series] == [(10, ["2025", "2026", "2027"])]
    assert m.fcb_stats["dup_rows"] == 1


def _qaxis(aid, header_row, year, first_col, sheet="Л"):
    return {"id": aid, "sheet": sheet, "header_row": header_row, "grain": "quarter",
            "periods": [{"col": first_col + q, "text": f"{year} Q{q + 1}"} for q in range(4)]}


def test_timeline_split_into_axes_by_year_is_one_series_again():
    """компания (регресс 19.10): FCB делит шкалу из 84 кварталов на оси по году,
    и «одна строка - один ряд» оставляла строке 4 квартала из 84. Оси одной
    частоты без общих столбцов и периодов, но с общими строками - одна ось."""
    cells = {(10, 2): "Выручка", **{(10, c): float(c) for c in range(3, 15)}}
    m = _sheet(cells)
    axes = [_qaxis("y25", 3, 2025, 3), _qaxis("y26", 3, 2026, 7), _qaxis("y27", 3, 2027, 11)]
    ctx = {
        "axes": axes,
        "blocks": [
            {
                "rows": [
                    {
                        "row": 10,
                        "label": "Выручка",
                        "label_path": [],
                        "unit": None,
                        "hints": {},
                        "series": [{"axis_id": a["id"], "values": ["1"] * 4} for a in axes],
                    }
                ]
            }
        ],
    }
    fcb_reader.attach(m, ctx, guard=False)
    series = [s for _sp, _p, ss in m.sheets[0]._fcb_series for s in ss]
    assert len(series) == 1 and len(series[0]["cells"]) == 12
    assert list(series[0]["cells"])[0] == "2025 Q1" and list(series[0]["cells"])[-1] == "2027 Q4"
    assert m.fcb_stats["merged_axes"] == 2 and m.fcb_stats["dup_rows"] == 0


def test_years_and_quarters_over_one_table_are_not_merged():
    """Годы и кварталы - разная частота: склейки нет, строка выбирает ось сама."""
    cells = {(10, 2): "Выручка", **{(10, c): float(c) for c in range(3, 7)}}
    m = _sheet(cells)
    axes = [_qaxis("q", 4, 2025, 3), _axis("y", 3, [3, 4, 5, 6])]
    ctx = {"axes": axes, "blocks": [{"rows": [_row(10, "Выручка", ["q", "y"])]}]}
    fcb_reader.attach(m, ctx, guard=False)
    assert m.fcb_stats["merged_axes"] == 0 and m.fcb_stats["dup_rows"] == 1


def _r(r, label, path=(), kind="fact", values=("1", "2", "3")):
    return {
        "row": r,
        "label": label,
        "label_path": list(path),
        "kind": kind,
        "sheet": "Л",
        "unit": None,
        "hints": {},
        "series": [{"axis_id": "a", "values": list(values)}],
    }


def _series(rows_by_block, cells):
    m = _sheet(cells)
    ctx = {"axes": [_axis("a", 3, [3, 4, 5])],
           "blocks": [{"sheet": "Л", "rows": rows} for rows in rows_by_block]}
    fcb_reader.attach(m, ctx, guard=False)
    return {s["row"]: s for _sp, _p, ss in m.sheets[0]._fcb_series for s in ss}, m.fcb_stats


def _cells(rows):
    out = {}
    for r, label in rows:
        out[(r, 2)] = label
        for c in (3, 4, 5):
            out[(r, c)] = float(r + c)
    return out


def test_parent_that_is_a_data_row_is_not_a_section():
    """FCB вешает «Привлечение» на строку «Остаток … на начало периода» выше по
    отступу. Родитель-строка с числами - не раздел: ни в подписи, ни в смысле."""
    rows = [_r(5, "Остаток на начало периода"),
            _r(6, "Привлечение", path=["Остаток на начало периода"])]
    series, stats = _series([rows], _cells([(5, "Остаток на начало периода"), (6, "Привлечение")]))
    assert series[6]["labels"] == ("Привлечение",)
    assert series[6]["time_semantics"] != "BOP"
    assert stats["parents_dropped"] == 1


def test_same_label_in_two_tables_keeps_its_short_name():
    """компания: «Капитальные вложения» в расчётах FCFF и FCFE (разные таблицы FCB) -
    имя без заголовка раздела; индекс различит их суффиксом [стр.R], и роль не
    теряет балл (FCF: «Расчет FCFE … FCFE с учетом проекта» давал 85 вместо 110)."""
    fcff = [_r(10, "Расчет FCFF", kind="abstract", values=("", "", "")),
            _r(12, "Капитальные вложения", path=["Расчет FCFF"])]
    fcfe = [_r(20, "Расчет FCFE", kind="abstract", values=("", "", "")),
            _r(22, "Капитальные вложения", path=["Расчет FCFE"])]
    series, _ = _series(
        [fcff, fcfe], _cells([(12, "Капитальные вложения"), (22, "Капитальные вложения")])
    )
    assert series[12]["name"] == series[22]["name"] == "Капитальные вложения"
    assert series[12]["section"] == "Расчет FCFF"


def test_same_label_in_one_table_gets_the_section_inside_the_table():
    """Кредиты одной таблицы: «Банк №1 Остаток …» и «Банк №2 Остаток …» - раздел
    без чисел внутри таблицы, как у собственного разбора. Название над осью
    (строка 1, выше строки периодов) - не раздел."""
    rows = [_r(1, "Выплата кредитов", kind="abstract", values=("", "", "")),
            _r(8, "Остаток на конец", path=["Выплата кредитов"]),
            _r(15, "Банк №1", kind="abstract", values=("", "", "")),
            _r(19, "Остаток на конец", path=["Банк №1"])]
    series, _ = _series([rows], _cells([(8, "Остаток на конец"), (19, "Остаток на конец")]))
    assert series[8]["name"] == "Остаток на конец"
    assert series[19]["name"] == "Банк №1 Остаток на конец"


def test_section_does_not_give_semantics_to_the_row():
    """компания: «EBIT после субсидий» получала FLOW от заголовка раздела и
    перебивала EBIT с семантикой UNKNOWN - смысл строки только по её подписи."""
    rows = [_r(30, "Денежный поток за период", kind="abstract", values=("", "", "")),
            _r(31, "Операционная прибыль после субсидий", path=["Денежный поток за период"])]
    series, _ = _series([rows], _cells([(31, "Операционная прибыль после субсидий")]))
    assert series[31]["time_semantics"] == "UNKNOWN"
    assert series[31]["labels"] == (
        "Денежный поток за период",
        "Операционная прибыль после субсидий",
    )


def _chart_sheet(name, cells, max_row=None):
    rows = [
        [
            r,
            c,
            v if isinstance(v, str) and v.startswith("=") else None,
            None if isinstance(v, str) and v.startswith("=") else v,
        ]
        for (r, c), v in cells.items()
    ]
    return {"name": name, "state": "visible", "role": "calc",
            "max_row": max_row or max(r for r, _ in cells), "max_col": max(c for _, c in cells),
            "hidden_rows": [], "hidden_cols": [], "merged": [], "cells": rows, "comments": []}


def _model(*sheets):
    return common.Model({"file": "книга", "iterative": False, "sheets": list(sheets)})
def _revenue_model(rows):
    sheets = {}
    for sheet, r, value in rows:
        sheets.setdefault(sheet, {})[(r, 1)] = "Выручка"
        sheets[sheet][(r, 3)] = value
    model = _model(*[_chart_sheet(name, cells) for name, cells in sheets.items()])
    idx = {
        f"{sheet}!Выручка": {
            "sheet": sheet,
            "table_id": 1,
            "row": r,
            "units": "млн руб.",
            "time_semantics": "FLOW",
            "period_class": {},
            "percent": False,
            "cells": {"2026": (r, 3)},
            "vals": {"2026": (value, f"C{r}", value)},
            "alias_of": None,
            "primary": "Выручка",
        }
        for sheet, r, value in rows
    }
    return model, idx


def test_chart_sheet_row_does_not_take_the_role():
    """Регресс native → FCB 17.10: разметка FCB читает листы диаграмм, и выручка
    уходила на «Charts!4» (книга), активы и капитал - на «Графики» (книга)."""
    model, idx = _revenue_model([("Charts", 4, 100.0), ("P&L", 5, 100.0)])
    found = roles.resolve_roles(model, idx)["REVENUE"]
    assert found[0].key == "P&L!Выручка"
    chart = next(m for m in found if m.key == "Charts!Выручка")
    assert any(s.startswith(roles.CHART_SHEET_SIGNAL) for s in chart.signals)


def test_chart_sheet_alone_is_left_to_llm_confirmation():
    model, idx = _revenue_model([("Графики", 4, 100.0)])
    found = roles.resolve_roles(model, idx)["REVENUE"]
    assert found and found[0].confidence == "LOW"


def test_schedule_sheet_is_not_a_chart_sheet():
    """«График платежей» - расчёт, а не лист диаграмм."""
    assert not roles._CHART_SHEET_RE.search("график платежей")
    assert roles._CHART_SHEET_RE.search("charts") and roles._CHART_SHEET_RE.search("графики")


