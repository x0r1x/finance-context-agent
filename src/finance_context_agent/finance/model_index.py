import re

from .common import UNIT_RE as _UNIT_SUFFIX
from .common import norm, sheet_series
from .sheet_axes import _col_letters as get_column_letter


def _period_classes(sp):
    """{метка периода: ACTUAL|LIKELY_FORECAST|...} из спеки оси. Классификация
    факт/прогноз считается на шаге 2, но до вердикта раньше не доходила."""
    cls = sp.get("period_classification") or {}
    cols = sp.get("value_cols") or {}
    if cols:
        return {label: cls[col] for col, label in cols.items() if col in cls}
    # Транспонированная таблица (param_in_cols): периоды - строки, value_cols
    # нет, и ключи классификации сразу являются метками периодов.
    return dict(cls)


def _norm_key(key):
    """Регистр, ё/е, повторные пробелы, двоеточие в конце подписи ("...ПЕРИОДА:")."""
    s = re.sub(r"\s+", " ", str(key).replace("`", "")).strip().lower().replace("ё", "е")
    s = re.sub(r"\s*!\s*", "!", s, count=1)

    return re.sub(r"\s*:\s*$", "", s)


class Index(dict):
    """Индекс показателей; нормализованные ключи для get() строятся один раз
    (раньше словарь в нижнем регистре пересобирался на каждый промах поиска)."""

    def norm_map(self):
        if getattr(self, "_norm_size", None) != len(self):
            self._norm = {}
            for k, v in self.items():
                self._norm.setdefault(_norm_key(k), v)
            self._norm_size = len(self)

        return self._norm


def get(idx, key):
    if key in idx:
        return idx[key]
    nm = idx.norm_map() if isinstance(idx, Index) else {_norm_key(k): v for k, v in idx.items()}
    rec = nm.get(_norm_key(key))
    if rec is None:
        stripped = _UNIT_SUFFIX.sub("", str(key)).strip()
        if stripped != key:
            rec = idx.get(stripped) or nm.get(_norm_key(stripped))

    return rec


def build_index(model, spec, tag="[idx]", series_by_sheet=None):
    """Идём по листам КНИГИ, а не по ключам спеки: ряды под осями периодов
    строятся детерминированно, и падение LLM на разборе структуры листа больше
    не стирает лист целиком из индекса, проверок и вердикта.
    series_by_sheet - уже собранные ряды листов ({лист: sheet_series(...)}):
    шаг 03 строит их для промптов и не повторяет сборку для индекса."""
    idx = Index()
    for sh in model.sheets:
        sheet = sh.name
        built = (series_by_sheet or {}).get(sheet)
        if built is None:
            built = sheet_series(sh, spec.get(sheet) or [], tag=tag)
        for sp, _periods, series in built:
            pclass = _period_classes(sp)
            for s in series:
                vals = {}
                for per, (r, col) in s["cells"].items():
                    raw = sh.val(r, col)
                    vals[per] = (norm(raw), f"{get_column_letter(col)}{r}", raw)
                # Excel хранит 12% как 0.12: без формата ставка уходила в отчёт
                # как "0.12", и её приходилось угадывать по величине.
                first = next(iter(s["cells"].values()), None)
                percent = bool(first and sh.is_percent(*first))
                idx[f"{sheet}!{s['name']}"] = {"sheet": sheet, "block": s.get("block"),
                                               "table_id": s["table_id"],
                                               "path": s.get("path") or (),
                                               "row": s["row"], "units": s["unit"], "vals": vals,
                                               "time_semantics": s.get("time_semantics", "UNKNOWN"),
                                               "period_class": pclass, "percent": percent,
                                               # Карта период -> (строка, столбец): нужна для
                                               # структурных признаков роли строки (roles.py).
                                               "cells": s["cells"],
                                               "alias_of": s.get("alias_of"),
                                               # Подпись самой строки без раздела: ключ
                                               # одноимённых строк получает префикс раздела
                                               # («CF from Operations IaaS CAPEX»).
                                               "primary": (s.get("labels") or (s["name"],))[-1],
                                               "labels": tuple(s.get("labels") or (s["name"],))}

    return idx
