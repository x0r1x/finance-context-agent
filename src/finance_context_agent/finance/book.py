import asyncio
import copy
import functools
import logging
import re
from collections import defaultdict
from datetime import date

import httpx

from ..clients.parser import ParserError
from .common import Model, _col_idx, norm
from .model_index import build_index
from .roles import resolve_roles
from .sheet_axes import _col_letters

log = logging.getLogger(__name__)
# Единицы FCB -> подпись, которую понимают common.unit_scale и currency_of.
_SCALE_WORD = {
    "k": "тыс.",
    "thousand": "тыс.",
    "m": "млн",
    "mn": "млн",
    "million": "млн",
    "bn": "млрд",
    "billion": "млрд",
}
_CURRENCY_WORD = {
    "RUB": "руб.",
    "RUR": "руб.",
    "USD": "USD",
    "EUR": "EUR",
    "GBP": "GBP",
    "CNY": "CNY",
}


def attach(model, ctx, guard=False):
    axes_by_sheet, rows_by_axis, kinds = {}, {}, {}
    for a in ctx.get("axes") or []:
        axes_by_sheet.setdefault(a.get("sheet"), []).append(a)
    for nb, b in enumerate(ctx.get("blocks") or []):
        for row in b.get("rows") or []:
            row.setdefault("_block", nb)
            label = _fold(row.get("label"))
            if label:
                info = kinds.setdefault(row.get("sheet") or b.get("sheet"), {}).setdefault(
                    label, {"kinds": set(), "headers": []}
                )
                info["kinds"].add(row.get("kind"))
                if row.get("kind") == "abstract" and row.get("row") is not None:
                    empty = not any(
                        _has_values(row, s.get("axis_id")) for s in row.get("series") or []
                    )
                    info["headers"].append((int(row["row"]), empty))
            for s in row.get("series") or []:
                rows_by_axis.setdefault(s.get("axis_id"), []).append(row)
    stats = {
        "guard": guard,
        "rows_fcb": 0,
        "dup_rows": 0,
        "merged_axes": 0,
        "rows_native": 0,
        "sheets_native": [],
        "units_native": 0,
        "semantics_native": 0,
        "labels_native": 0,
        "parents_dropped": 0,
    }
    for sh in model.sheets:
        axes = _merge_split_axes(axes_by_sheet.get(sh.name, []), rows_by_axis, stats)
        sh.bare = set()
        sh.all_axes = _sheet_series(sh, axes, rows_by_axis, kinds.get(sh.name, {}), stats)
        entries = _one_axis_per_row(sh, sh.all_axes, stats)
        stats["rows_fcb"] += sum(len(series) for _sp, _p, series in entries)
        sh._fcb_series = entries
    model.fcb_stats = stats

    return model


def _axis_shape(axis):
    """(частота, столбцы, метки) оси FCB; частота - по первому разобранному периоду."""
    freq, cols, labels = None, set(), set()
    for p in axis.get("periods") or []:
        if p.get("col") is None:
            continue
        cols.add(int(p["col"]))
        parsed = _period(p)
        if parsed:
            freq = freq or parsed[1]
            labels.add(parsed[3])
    return freq or axis.get("grain"), cols, labels


def _merge_split_axes(axes, rows_by_axis, stats):
    """Одна шкала периодов, которую FCB разбил на несколько осей подряд (компания:
    84 квартала - отдельной осью на каждый год), - снова одна ось. Иначе строка
    получала ряд только по одной из них: регресс 19.10 - I05 по 4 кварталам из 84.
    Склеиваются оси одной частоты, у которых не пересекаются ни столбцы, ни
    периоды, а строки общие. Годы и кварталы над одной таблицей не склеиваются:
    там строка выбирает ось сама (_one_axis_per_row)."""
    if len(axes) < 2:
        return axes
    shapes = [_axis_shape(a) for a in axes]
    rows = [{id(r) for r in rows_by_axis.get(a.get("id"), [])} for a in axes]
    parent = list(range(len(axes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            (fi, ci, li), (fj, cj, lj) = shapes[i], shapes[j]
            if fi and fi == fj and not (ci & cj) and not (li & lj) and rows[i] & rows[j]:
                parent[find(j)] = find(i)
    groups = {}
    for i in range(len(axes)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append(axes[members[0]])
            continue
        members.sort(key=lambda i: min(shapes[i][1] or {0}))
        ids = [axes[i].get("id") for i in members]
        mid = "+".join(str(x) for x in ids)
        seen, merged_rows = set(), []
        for x in ids:
            for row in rows_by_axis.get(x, []):
                if id(row) not in seen:
                    seen.add(id(row))
                    merged_rows.append(row)
        rows_by_axis[mid] = merged_rows
        first = axes[members[0]]
        out.append(
            {
                **first,
                "id": mid,
                "members": ids,
                "periods": sorted(
                    (
                        p
                        for i in members
                        for p in axes[i].get("periods") or []
                        if p.get("col") is not None
                    ),
                    key=lambda p: int(p["col"]),
                ),
            }
        )
        stats["merged_axes"] += len(members) - 1
    return out


def _row_key(sh, r, series, header_row):
    """Ключ выбора оси для строки - как sheet_axes.row_axes: ось, покрывающая все
    данные строки, затем больше покрытых и меньше непокрытых столбцов, затем
    ближайшая шапка выше, затем более узкая ось."""
    from .sheet_axes import _data_cols

    cols = _data_cols(sh.rows().get(r, ()))
    ps = {c for _r, c in series["cells"].values()}
    outside = len(cols - ps)
    above = header_row < r
    return (
        outside == 0,
        len(cols & ps) - outside,
        above,
        header_row if above else -header_row,
        -(max(ps) - min(ps)) if ps else 0,
    )


def _one_axis_per_row(sh, entries, stats):
    """Строка в нескольких осях FCB (годы и кварталы над одной таблицей) давала
    два ряда: в кандидатах роли строка конкурировала сама с собой («Output!116
    MEDIUM | Output!116 LOW»), роль становилась спорной (регресс 17.10: компания,
    компания), а кварталы подменялись годами (компания 37 → 10)."""
    owners = {}
    for spec, _p, series in entries:
        for s in series:
            owners.setdefault(s["row"], []).append((s, spec.get("header_row") or 0))
    drop = set()
    for r, items in owners.items():
        if len(items) < 2:
            continue
        best = max(items, key=lambda x: _row_key(sh, r, x[0], x[1]))[0]
        drop.update(id(s) for s, _h in items if s is not best)
    if not drop:
        return entries
    stats["dup_rows"] += len(drop)
    out = []
    for spec, periods, series in entries:
        kept = [s for s in series if id(s) not in drop]
        if kept:
            out.append((spec, periods, kept))
    return out


def _plain_formula(text):
    """Формула с одним «=» и без пробелов по краям и у первого знака: «= - Долг!C5» -
    та же ссылка, что «=-Долг!C5»."""
    return "=" + re.sub(r"^[=\s]*([-+]?)\s*", r"\1", text).rstrip()


def _period(p):
    """(год, частота, номер, метка, класс) по подписи периода FCB или его ключу."""
    from .common import _parse_period_cell

    for raw in (p.get("text"), _key_label(p.get("period_key"))):
        if raw is None or str(raw).strip() == "":
            continue
        parsed = _parse_period_cell(raw)
        if parsed:
            return parsed

    return None


def _key_label(key):
    """«2025Q1» -> «2025 Q1», «2025H2» -> «2025 H2»: ключ FCB в формат меток cfs."""
    k = str(key or "").strip()
    if len(k) == 6 and k[:4].isdigit() and k[4] in "QH" and k[5].isdigit():
        return f"{k[:4]} {k[4]}{k[5]}"

    return k


def _unit(row):
    hints = row.get("hints") or {}
    scale = str(hints.get("scale") or "").lower()
    currency = str(hints.get("currency") or "").upper()
    kind = str(row.get("unit") or hints.get("unit") or "").lower()
    factor = norm(row.get("scale_factor"))
    prefix = _SCALE_WORD.get(scale) or {1e3: "тыс.", 1e6: "млн", 1e9: "млрд"}.get(factor)
    parts = [w for w in (prefix, _CURRENCY_WORD.get(currency)) if w]
    if not parts and kind == "rate":
        return "%"

    return " ".join(parts)


def is_money(rec):
    """Единица строки по данным парсера - деньги (масштаб или валюта)."""
    return (rec.get("units") or "%") != "%"


def _has_values(row, axis_id):
    s = next((x for x in row.get("series") or [] if x.get("axis_id") == axis_id), None)
    return bool(s) and any(v not in (None, "") for v in s.get("values") or [])


def _fold(text):
    return " ".join(str(text or "").casefold().replace("ё", "е").split())


def _section_path(row, kinds, stats):
    """Родители строки, которые и правда разделы. FCB (с 4b269ce) вешает строку на
    строку выше с меньшим отступом, даже если та - обычная строка с числами: компания -
    «Капитальные вложения» под «NOPAT», «Привлечение» под «Остаток … на начало
    периода». Такие родители портят подпись и смысл строки (остаток вместо потока).
    Оставляем родителя, если на листе он заголовок (kind=abstract) или не строка
    вовсе (баннер над таблицей); повтор самой подписи - не родитель."""
    primary = _fold(row.get("label"))
    out = []
    for p in row.get("label_path") or []:
        text = str(p).strip()
        key = _fold(text)
        if not key or key == primary:
            continue
        found = (kinds.get(key) or {}).get("kinds")
        if found and "abstract" not in found:
            stats["parents_dropped"] = stats.get("parents_dropped", 0) + 1
            continue
        out.append(text)
    return tuple(out)


def _table_section(row, parents, kinds, header_row):
    """Раздел для имени строки - как у собственного разбора (common.axis_labels):
    ближайший заголовок без чисел ВНУТРИ таблицы, ниже строки периодов. «Банк №1»
    над остатком кредита - раздел; название листа над осью («Выплата кредитов по
    кредиторам») и заголовок с числами («Расчет FCFF с учетом проекта») - нет:
    подпись с ними длиннее, и роль теряет балл (компания: FCF 110 -> 85)."""
    r = int(row["row"])
    for p in reversed(parents):
        heads = [
            h
            for h, empty in (kinds.get(_fold(p)) or {}).get("headers", [])
            if header_row < h < r and empty
        ]
        if heads:
            return p
    return None


def _unique_names(series):
    """Одинаковые подписи в одной таблице FCB различаются разделом (_table_section);
    в разных таблицах или без раздела имя остаётся как есть, и индекс различит
    строки суффиксом « [стр.R]» (common.sheet_series), который роли отбрасывают.
    Так же поступает собственный разбор: раздел - только для повтора внутри таблицы."""
    groups = {}
    for s in series:
        groups.setdefault((s["name"], s.get("block")), []).append(s)
    for (name, _block), same in groups.items():
        if len(same) < 2:
            continue
        for s in same:
            if s.get("table_section"):
                s["name"] = f"{s['table_section']} {name}"


def _sheet_series(sh, axes, rows_by_axis, kinds=None, stats=None):
    from .common import _classify_periods
    from .sheet_axes import alias_source, explicit_stock, self_accumulating, time_semantics

    out = []
    sh.axis_ids = {}
    for n, axis in enumerate(
        sorted(axes, key=lambda a: (a.get("header_row") or 0, str(a.get("id") or ""))), 1
    ):
        sh.axis_ids[n] = axis.get("members") or [axis["id"]]
        run, labels = [], {}
        for p in axis.get("periods") or []:
            col = p.get("col")
            if col is None:
                continue
            parsed = _period(p)
            label = parsed[3] if parsed else str(p.get("text") or p.get("period_key") or col)
            if label in labels.values():
                label = f"{label} [стб.{col}]"
            labels[int(col)] = label
            if parsed:
                run.append((int(col),) + tuple(parsed))
        if not labels:
            continue
        positions = list(labels)
        header_row = int(axis.get("header_row") or 0)
        classes = _classify_periods(sh, run, "row", header_row) if run else {}
        series = []
        for row in rows_by_axis.get(axis.get("id"), []):
            if not any(_has_values(row, x) for x in axis.get("members") or [axis.get("id")]):
                # Строка с формулами без сохранённых значений рядом не станет, но
                # одноимённой ролевой строке её нельзя считать отсутствующей.
                cells = [(int(row["row"]), col) for col in positions]
                if label := str(row.get("label") or "").strip():
                    if any(sh.formula(*x) and sh.val(*x) is None for x in cells):
                        sh.bare.add((int(row["row"]), label, tuple(cells)))
                continue
            r = int(row["row"])
            primary = str(row.get("label") or "").strip()
            if not primary:
                continue
            parents = _section_path(row, kinds or {}, stats if stats is not None else {})
            # Смысл - по подписи строки, как у собственного разбора. Заголовок раздела
            # его не задаёт: компания, «EBIT после субсидий» получала FLOW от раздела над
            # ней, перебивала EBIT, и I06 ложно давал НАРУШЕНО.
            sem = explicit_stock((primary,)) or time_semantics((primary,))
            if sem not in ("BOP", "EOP", "RATE") and self_accumulating(sh, r, positions):
                sem = "CUMULATIVE"
            series.append(
                {
                    "name": primary,
                    "row": r,
                    "col": None,
                    "unit": _unit(row),
                    "table_id": n,
                    "cells": {labels[c]: (r, c) for c in positions},
                    "time_semantics": sem,
                    "labels": parents + (primary,),
                    "section": parents[0] if parents else None,
                    "table_section": _table_section(row, parents, kinds or {}, header_row),
                    "block": row.get("_block"),
                    # Заголовки блока как в книге, без отсева: по ним подтверждается роль.
                    "path": tuple(str(p).strip() for p in row.get("label_path") or []),
                    "alias_of": alias_source(sh, r, positions),
                }
            )
        _unique_names(series)
        for s in series:
            s.pop("table_section", None)

        spec = {
            "table_id": n,
            "orientation": "param_in_rows",
            "source": "sheet_axis",
            "reader": "fcb",
            "header_row": header_row,
            "period_kind": run[0][2] if run else axis.get("grain"),
            "value_cols": {str(c): labels[c] for c in positions},
            "period_classification": {str(c): classes[c] for c in positions if c in classes},
        }
        out.append((spec, [labels[c] for c in positions], series))

    return out


# Разбор адреса зовётся миллионы раз на большой книге.
@functools.lru_cache(maxsize=200_000)
def _coords(cell):
    col, row = re.fullmatch(r"([A-Z]+)([1-9]\d*)", cell.replace("$", "")).groups()
    return int(row), _col_idx(col)


def _typed(value):
    number = norm(value)
    return number if number is not None else value


# Метка периода: год, год с кварталом или полугодием, год с месяцем.
_SPAN_KEY = re.compile(r"((?:19|20|21)\d\d)(?: ?([QH])(\d)|-(\d\d))?")
_SPANS = {"Q": 3, "H": 6}


@functools.lru_cache(maxsize=20_000)
def span(key):
    """(первый месяц, длина в месяцах) метки периода; None - метка не распознана."""
    found = _SPAN_KEY.match(str(key))
    if not found or str(key)[found.end() :].strip().startswith(("-", "Q", "H")):
        return None
    year, grain, number, month = found.groups()
    if grain:
        size = _SPANS[grain]
        return int(year) * 12 + (int(number) - 1) * size, size
    if month:
        return int(year) * 12 + int(month) - 1, 1
    return int(year) * 12, 12


def column_spans(periods):
    """{столбец: (первый месяц, длина)} оси. Берётся из period_key парсера, а не из
    вида подписи; даты («2025-03») получают длину из шага самой оси."""
    found = {}
    for period in periods:
        if col := period.get("col"):
            key = str(period.get("period_key") or "")
            parsed = _period(period)
            if known := span(key) or (parsed and span(parsed[3])):
                found[int(col)] = known
    dated = sorted((start, col) for col, (start, size) in found.items() if size == 1)
    steps = {b[0] - a[0] for a, b in zip(dated, dated[1:], strict=False) if b[0] != a[0]}
    if len(steps) == 1 and (step := steps.pop()) > 1:
        for start, col in dated:
            found[col] = start - step + 1, step
    return found


def series_length(spans):
    """Длина периода основного ряда: самая мелкая, пока крупные периоды без своих
    частей не многочисленнее её (годовая модель с кварталами текущего года)."""
    spans = [s for s in spans if s]
    lengths = sorted({size for _, size in spans})
    if not lengths:
        return None
    main = lengths[0]
    for size in lengths[1:]:
        alone = sum(
            1
            for start, length in spans
            if length == size
            and not any(start <= at < start + size and n == main for at, n in spans)
        )
        if alone > sum(1 for _, n in spans if n == main):
            main = size
    return main


def _split_periods(idx, columns):
    """Ряд - периоды одной длины. Итог (длиннее ряда, со своими частями) уходит в
    rec["totals"] для I16. Период другой длины без частей - в rec["apart"]: соседом
    он не является; идущие после ряда названы в rec["tail"] - это продолжение
    горизонта. Полный набор более коротких периодов сверяется с периодом ряда."""
    for rec in idx.values():
        spans = {
            p: columns.get((rec["sheet"], at[1])) or span(p) for p, at in rec["cells"].items()
        }
        main = series_length(spans.values())
        other = [p for p, s in spans.items() if s and s[1] != main]
        if not other:
            continue
        series = {p: s for p, s in spans.items() if s and s[1] == main}
        totals, parts, apart = {}, {}, {}
        for p in other:
            start, length = spans[p]
            inside = [
                q
                for at, q in sorted((s[0], q) for q, s in series.items())
                if start <= at < start + length and length > main
            ]
            where = rec["cells"][p], rec["vals"].get(p)
            if inside:
                totals[p] = (*where, inside, length // main)
            else:
                apart[p] = where
        for p, (start, length) in series.items():
            inside = sorted(
                (spans[q][0], q)
                for q in apart
                if spans[q][1] < length and start <= spans[q][0] < start + length
            )
            sizes = {spans[q][1] for _, q in inside}
            if len(sizes) == 1 and len(inside) * sizes.pop() == length:
                for _, q in inside:
                    parts[q] = apart.pop(q)
                totals[p] = (
                    rec["cells"][p],
                    rec["vals"].get(p),
                    [q for _, q in inside],
                    len(inside),
                )
        end = max((start + length for start, length in series.values()), default=0)
        rec["totals"], rec["parts"], rec["apart"] = totals, parts, apart
        rec["tail"] = sorted((p for p in apart if spans[p][0] >= end), key=lambda p: spans[p][0])
        rec["cells"] = {p: v for p, v in rec["cells"].items() if p not in other}
        rec["vals"] = {p: v for p, v in rec["vals"].items() if p not in other}


def _year_to_date(model, idx):
    # Вложенные IF выбирают сумму кварталов с начала года. Подтверждаем
    # и ссылку на исходный поток, и все промежуточные итоги полного года.
    from .common import label_freq

    by_row = {(r["sheet"], r["row"]): r for r in idx.values()}
    for rec in idx.values():
        if rec["time_semantics"] != "FLOW" or label_freq(rec["vals"]) != "quarter":
            continue
        sh = model.by_name[rec["sheet"]]
        for p, (value, _, _) in rec["vals"].items():
            if value is None or not p.endswith("Q4"):
                continue
            formula = sh.formula(*rec["cells"][p]) or ""
            if formula.count("+") < 3:
                continue
            links = re.findall(r"(?:'([^']+)'|([\w.]+))!([A-Z]+)([0-9]+)", formula.replace("$", ""))
            for name, other, _, row in links[:3]:
                src = by_row.get((name or other, int(row)))
                if not src or src is rec:
                    continue
                total = 0
                for q in range(1, 5):
                    period = f"{p[:4]} Q{q}"
                    part, addr, _ = src["vals"].get(period, (None, None, None))
                    actual = rec["vals"].get(period, (None,))[0]
                    if part is None or actual is None or addr not in formula.replace("$", ""):
                        break
                    total += part
                    if abs(total - actual) > 1e-6:
                        break
                else:
                    if total and total != part:
                        rec["time_semantics"] = "CUMULATIVE"
                        break
            if rec["time_semantics"] == "CUMULATIVE":
                break


class Book:
    def __init__(self, context, graph, analysis_date):
        self.lock = asyncio.Lock()
        self.analysis_date = analysis_date or date.today()
        self.observations = {}
        self.cells = defaultdict(dict)
        self.hidden = defaultdict(set)
        self.percent = defaultdict(set)
        self.keys = {}
        self.missing = set()
        self.unrecorded = set()
        # Графы формул: общие для запросов, сбрасываются при дочитывании ячеек.
        self.graphs = {}
        # Роли, у которых строка отклонена: {роль: причина}.
        self.rejected = {}
        # Строки-проверки самой книги (признак парсера): называем их при расхождении.
        self.check_rows = set()
        axes = {a["id"]: a["periods"] for a in context["axes"]}
        for name in context.get("workbook", {}).get("sheets", []):
            self.cells[name]
        for block in context["blocks"]:
            for row in block["rows"]:
                sheet = row.get("sheet") or block["sheet"]
                r = row["row"]
                if row.get("hidden"):
                    self.hidden[sheet].add(r)
                if row.get("check_row"):
                    self.check_rows.add((sheet, r))
                key = row.get("row_key")
                for cell in row.get("cells") or []:
                    if cell.get("cached_value") is not None:
                        self.put(sheet, cell["addr"], None, cell["cached_value"], key)
                for series in row.get("series") or []:
                    aid = series["axis_id"]
                    self.keys[sheet, r, aid] = key
                    statuses = series.get("value_statuses") or []
                    for i, (period, v) in enumerate(
                        zip(axes.get(aid, ()), series["values"], strict=False)
                    ):
                        col = period.get("col")
                        if not col:
                            continue
                        if _unit(row) == "%":
                            self.percent[sheet].add((r, col))
                        if v is not None or (i < len(statuses) and statuses[i] == "empty"):
                            self.put(
                                sheet,
                                f"{_col_letters(col)}{r}",
                                None,
                                v,
                                key,
                                period.get("period_key"),
                            )
        for link in graph["links"]:
            sheet, addr = link["cell"].rsplit("!", 1)
            pos = _coords(addr)
            value = self.cells[sheet].get(pos, (None, None))[1]
            self.put(
                sheet, addr, link["formula"], value, link.get("row_key"), link.get("period_id")
            )
        sheets = []
        for name, cells in self.cells.items():
            sheets.append(
                dict(
                    name=name,
                    role="calc",
                    state="visible",
                    max_row=max((r for r, c in cells), default=0),
                    max_col=max((c for r, c in cells), default=0),
                    hidden_rows=self.hidden[name],
                    hidden_cols=[],
                    merged=[],
                    comments=[],
                    cells=[(*pos, *pair) for pos, pair in cells.items()],
                    percent=self.percent[name],
                )
            )
        self.model = Model(dict(file="", iterative=False, sheets=sheets))
        for sh in self.model.sheets:
            sh.analysis_date = self.analysis_date
        attach(self.model, context)
        # Подпись столбца оси: {лист: {столбец: (год, номер периода, период)}}.
        self.axis_cols, self.header_rows, self.label_cols = {}, defaultdict(set), {}
        self.spans = {
            (axis["sheet"], col): found
            for axis in context["axes"]
            for col, found in column_spans(axis["periods"]).items()
        }
        for axis in context.get("axes") or []:
            self.header_rows[axis["sheet"]].add(axis.get("header_row"))
            for number, period in enumerate(axis.get("periods") or [], 1):
                key = str(period.get("period_key") or "")
                if col := period.get("col"):
                    year = int(key[:4]) if re.match(r"(19|20)\d\d", key) else None
                    self.axis_cols.setdefault(axis["sheet"], {})[col] = (year, number, key)
        for block in context["blocks"]:
            if block.get("label_col"):
                self.label_cols.setdefault(block["sheet"], block["label_col"])
        self.rebuild()

    def put(self, sheet, cell, formula, value, key=None, period=None):
        pos = _coords(cell)
        text = _plain_formula(formula) if formula else None
        self.cells[sheet][pos] = text, _typed(value)
        self.observations[f"{sheet}!{cell}"] = dict(
            source=dict(sheet=sheet, cell=cell),
            value=value,
            formula={"text": formula} if formula else {},
            period_id=period,
            row_key=key,
        )

    def rebuild(self):
        for sh in self.model.sheets:
            sh._map = self.cells[sh.name]
            sh.__dict__.pop("missing", None)
        self.idx = build_index(self.model, {})
        # Для роли нужна одна ось, для сверки года нужны обе.
        discarded = {}
        for sh in self.model.sheets:
            kept = {id(s) for _, _, series in sh._fcb_series for s in series}
            discarded[sh.name] = [
                (
                    sp,
                    periods,
                    [
                        dict(s, name=f"{s['row']}@{s['table_id']}")
                        for s in series
                        if id(s) not in kept
                    ],
                )
                for sp, periods, series in sh.all_axes
            ]
        self.alternatives = build_index(self.model, {}, series_by_sheet=discarded)
        _split_periods(self.idx, self.spans)
        _split_periods(self.alternatives, self.spans)
        for rec in (*self.idx.values(), *self.alternatives.values()):
            rec["unknown"] = self._unknown(rec)
            # Периоды вне ряда, где может лежать то, чего в ряду не видно: другой длины и
            # итоги с неполными частями. Продолжение горизонта сверяет audit._with_tail.
            # Отдельно от unknown: тот читают как периоды самого ряда.
            beside = {p: v for p, v in (rec.get("apart") or {}).items() if p not in rec["tail"]}
            beside |= {p: t[:2] for p, t in (rec.get("totals") or {}).items() if len(t[2]) < t[3]}
            rec["beside"] = {p: v for p, (_, v) in beside.items() if v}
            rec["beside_unknown"] = self._unknown(
                {"sheet": rec["sheet"], "cells": {p: at for p, (at, _) in beside.items()}}
            )
        for rec in self.idx.values():
            sh = self.model.by_name[rec["sheet"]]
            for aid in sh.axis_ids[rec["table_id"]]:
                if key := self.keys.get((sh.name, rec["row"], aid)):
                    rec["row_key"] = key
                    break
        self.pool = {}
        self.model._repeats = None  # значения дочитаны - варианты блоков считаются заново
        self.candidates = resolve_roles(self.model, self.idx, pool=self.pool)
        _year_to_date(self.model, self.idx)
        for sh in self.model.sheets:
            sh.missing = self.missing

    def _unknown(self, rec):
        """Периоды строки, где есть формула, а значения нет. Пустая ячейка без
        формулы - это пусто, сюда не входит."""
        sh = self.model.by_name[rec["sheet"]]
        found = {}
        for period, (row, col) in rec["cells"].items():
            stored = sh._map.get((row, col))
            if stored and stored[0] and stored[1] is None:
                found[period] = f"{rec['sheet']}!{_col_letters(col)}{row}"
        return found

    def view(self):
        """Книга для одного запроса: строки общие и только читаются, список
        недостающих ячеек свой. Расчёт в потоке не видит соседних запросов."""
        view = copy.copy(self)
        view.missing = set()
        view.model = self._copy_model(self.cells, view.missing)
        return view

    def _copy_model(self, cells, missing):
        model = copy.copy(self.model)
        model.sheets = [copy.copy(sh) for sh in self.model.sheets]
        model.by_name = {sh.name: sh for sh in model.sheets}
        for sh in model.sheets:
            sh._map = cells[sh.name]
            sh.missing = missing
        return model

    def _rebuilt(self, traces, after):
        """(новое состояние книги в стороне, перестроен ли индекс): пока поток
        считает, общая не меняется."""
        new = copy.copy(self)
        new.cells = defaultdict(dict, {name: dict(cells) for name, cells in self.cells.items()})
        new.observations = dict(self.observations)
        new.unrecorded = set(self.unrecorded)
        new.missing = set()
        new.model = self._copy_model(new.cells, new.missing)
        dropped, touched, rewritten = 0, set(), False
        for address, trace, status in traces:
            if status == 501:
                new.unrecorded.add(address)
            if trace is None:
                continue
            for node in trace.get("nodes", []):
                if (
                    not isinstance(node, dict)
                    or node.get("node_type") in (None, "unknown", "unresolved")
                    or not re.fullmatch(r"[A-Z]{1,3}\d+", str(node.get("addr")))
                    or not node.get("sheet")
                    or "cached_value" not in node
                    or node["cached_value"] is None
                    and node.get("formula")
                ):
                    dropped += 1
                    continue
                new.unrecorded.discard(f"{node['sheet']}!{node['addr']}")
                position = _coords(node["addr"])
                before = self.cells.get(node["sheet"], {}).get(position, (None,))[0]
                formula = node.get("formula")
                if formula and before != _plain_formula(formula):
                    rewritten = True
                touched.add((node["sheet"], position[0]))
                new.put(
                    node["sheet"],
                    node["addr"],
                    node.get("formula"),
                    node["cached_value"],
                    node.get("row_key"),
                    node.get("period_id"),
                )
        if dropped:
            log.info(
                "finance check=- step=trace outcome=skipped reason=unresolved_nodes count=%d",
                dropped,
            )
        # Связи по формулам переживают дочитывание, пока формулы те же: значения
        # ячеек в них не входят.
        new.graphs = (
            {}
            if rewritten
            else {k: v for k, v in self.graphs.items() if k == "carries" or k[0] == "products"}
        )
        # Ячейки вне рядов и шапок индекса не меняют: перестраивать нечего.
        series = {(r["sheet"], r["row"]) for r in (*self.idx.values(), *self.alternatives.values())}
        series |= {(sheet, row) for sheet, rows in self.header_rows.items() for row in rows}
        if not rewritten and not touched & series:
            log.info("finance check=- step=trace outcome=kept_index reason=outside_series")
            return new, False
        new.rebuild()
        if after:
            after(new)
        return new, True

    async def complete(self, parser, job, addresses, after=None):
        async def read(address):
            try:
                trace = await parser.trace(
                    job, address, direction="precedents", depth=1, keep=False
                )
            except (ParserError, httpx.HTTPError, ValueError, TimeoutError) as exc:
                # Сбой одной трассы не роняет аудит: ячейка остаётся неизвестной.
                status = getattr(exc, "status", None)
                log.warning(
                    "finance check=- step=trace outcome=unknown_cell reason=%s status=%s",
                    type(exc).__name__,
                    status,
                )
                return address, None, status
            if not isinstance(trace, dict) or not isinstance(trace.get("nodes", []), list):
                log.warning("finance check=- step=trace outcome=unknown_cell reason=bad_trace")
                return address, None, None
            return address, trace, None

        # По одной: пачка не быстрее, а второе место в очереди к парсеру нужно чужим вопросам.
        traces = [await read(address) for address in addresses]
        building = asyncio.create_task(asyncio.to_thread(self._rebuilt, traces, after))
        fresh, rebuilt = await asyncio.shield(building)
        # Один оператор в цикле событий: новое состояние видно всем целиком.
        self.__dict__.update(fresh.__dict__)
        return rebuilt


async def read_book(parser, job, analysis_date=None):
    context, graph = await asyncio.gather(parser.get_context(job), parser.get_graph(job))
    return await asyncio.to_thread(Book, context, graph, analysis_date)
