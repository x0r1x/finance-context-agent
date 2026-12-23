"""Листы одного шаблона: компании группы и сценарии.

Модель группы компаний устроена так: у каждой компании свой лист с
одним и тем же набором строк (Компания А, Компания Б, компания, Компания В ...), а свод
группы складывает их формулами. Сервис этого не знал и:
- собирал роли с разных компаний (выручка из «Итоги», EBITDA из «Группа», DSCR
  из «Компания В») - коэффициенты между ними не имеют смысла;
- сверял «Амортизацию» одной компании с «Амортизацией» другой или со сводом как
  «одну величину в разных отчётах» (I07, I14) - и выдавал НАРУШЕНО.

Тот же признак - почти одинаковый набор строк - у листов сценариев (базовый /
консервативный / оптимистичный): их строки между собой тоже не «одна величина».

Семейство - листы, у которых совпадает не меньше SIMILARITY подписей строк.
Свод - лист, формулы которого складывают несколько листов семейства сразу.
"""
import re
from itertools import combinations

SIMILARITY = 0.6          # доля общих подписей (Жаккар), чтобы считать листы одним шаблоном
MIN_LABELS = 20           # меньше строк - совпадение подписей случайно («Итого», «Всего»)
MIN_CONSOLIDATING = 5     # формул, складывающих несколько листов семейства, у свода

_SUFFIX_RE = re.compile(r"(?:\s*\[(?:табл|стр|стб)\.\d+\])+\s*$")
_NAME = r"[^\s'!(),;=+\-*/<>&^:{}\[\]\"]+"
# 'Лист' | Лист1:Лист3 (3D без кавычек) | Лист. 3D в кавычках - 'Лист1:Лист3'.
_SHEET_REF_RE = re.compile(rf"'((?:[^']|'')+)'!|({_NAME}:{_NAME})!|({_NAME})!")


class Groups:
    def __init__(self, families=(), consolidated=None):
        self.families = [frozenset(f) for f in families]
        self.family_of = {s: i for i, f in enumerate(self.families) for s in f}
        self.consolidated = dict(consolidated or {})     # {номер семейства: лист свода}

    def __bool__(self):
        return bool(self.families)

    def same_template(self, a, b):
        """Разные листы одного шаблона (две компании, компания и свод, два сценария)."""
        fa, fb = self.family_of.get(a), self.family_of.get(b)
        return a != b and fa is not None and fa == fb

    def consolidation_of(self, sheet):
        """Лист свода группы, к которой относится sheet, или None."""
        fam = self.family_of.get(sheet)
        return self.consolidated.get(fam) if fam is not None else None

    def is_consolidation(self, sheet):
        """Лист - свод какой-либо группы (сам может быть и другого шаблона)."""
        return sheet in self.consolidated.values()

    def is_entity(self, sheet):
        """Лист отдельной компании при известном своде группы."""
        cons = self.consolidation_of(sheet)
        return cons is not None and cons != sheet

    def describe(self):
        """Строки для отчёта: состав семейств и своды."""
        out = []
        for i, fam in enumerate(self.families):
            cons = self.consolidated.get(i)
            members = sorted(fam - {cons}) if cons else sorted(fam)
            out.append((cons, members))
        return out


def _labels_by_sheet(idx):
    out = {}
    for key in idx:
        if "!" not in key:
            continue
        sheet, label = key.split("!", 1)
        label = _SUFFIX_RE.sub("", label).strip().lower().replace("ё", "е")
        if label:
            out.setdefault(sheet, set()).add(label)
    return out


def _families(labels):
    sheets = [s for s, ls in labels.items() if len(ls) >= MIN_LABELS]
    parent = {s: s for s in sheets}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for a, b in combinations(sheets, 2):
        la, lb = labels[a], labels[b]
        if len(la & lb) >= SIMILARITY * len(la | lb):
            parent[find(a)] = find(b)
    groups = {}
    for s in sheets:
        groups.setdefault(find(s), set()).add(s)
    return [g for g in groups.values() if len(g) >= 2]


def _refs(formula, order=()):
    """Листы, на которые ссылается формула. 3D-ссылка раскрывается в листы
    между крайними по порядку книги: свод компания - =SUM('<:>'!H10) по листам
    между пустыми маркерами «<» и «>», и без раскрытия «листом» считалось
    имя «<:>» - свод не находился в книге (Cash flow =
    SUM('<:>'!...) по листам 5-8)."""
    out = set()
    for m in _SHEET_REF_RE.finditer(formula):
        name = (m.group(1) or "").replace("''", "'") or m.group(2) or m.group(3)
        out.update(_expand_3d(name, order))
    return out


def _expand_3d(name, order):
    a, sep, b = name.partition(":")
    if sep and a in order and b in order:
        i, j = sorted((order.index(a), order.index(b)))
        return order[i:j + 1]
    return [name]


_SWITCH_RE = re.compile(
    r"\b(?:CHOOSE|ВЫБОР|INDEX|ИНДЕКС|OFFSET|СМЕЩ|IF|ЕСЛИ|IFS|SWITCH)\s*\(", re.I
)
_ADD_RE = re.compile(r"\+|\b(?:SUM|СУММ)\s*\(", re.I)

def _consolidated(model, family):
    """Лист, формулы которого чаще всего СКЛАДЫВАЮТ несколько листов семейства.
    Выбор между листами (CHOOSE/INDEX/IF по номеру сценария) - переключатель
    сценариев, а не свод: такие формулы не считаются."""
    best, best_n = None, 0
    order = [sh.name for sh in model.sheets]
    for sh in model.sheets:
        others = family - {sh.name}
        n, touched = 0, set()
        for _r, _c, f, _v in sh.cells:
            if not f or "!" not in str(f):
                continue
            f = str(f)
            if _SWITCH_RE.search(f) or not _ADD_RE.search(f):
                continue
            hit = _refs(f, order) & others
            if len(hit) >= 2:
                n += 1
                touched |= hit
        # Свод трогает хотя бы половину компаний, а не пару соседних листов.
        if n > best_n and len(touched) * 2 >= len(others):
            best, best_n = sh.name, n
    return best if best_n >= MIN_CONSOLIDATING else None


def detect_groups(model, idx):
    """Groups модели; считается один раз и кэшируется на объекте модели."""
    cached = getattr(model, "_groups", None)
    if cached is not None:
        return cached
    labels = _labels_by_sheet(idx or {})
    families = _families(labels)
    consolidated = {}
    if model is not None and getattr(model, "sheets", None):
        for i, fam in enumerate(families):
            cons = _consolidated(model, fam)
            if cons is not None:
                consolidated[i] = cons
    groups = Groups(families, consolidated)
    try:
        model._groups = groups
    except AttributeError:
        pass
    return groups

