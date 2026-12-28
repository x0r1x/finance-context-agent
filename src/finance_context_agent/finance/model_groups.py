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
Сценарии бывают и блоками строк на одном листе - см. repeats().

Семейство - листы, у которых совпадает не меньше SIMILARITY подписей строк.
Свод - лист, формулы которого складывают несколько листов семейства сразу.
"""
import logging
import re
from itertools import accumulate, combinations

from .common import EPS, tolerance

log = logging.getLogger(__name__)

SIMILARITY = 0.6          # доля общих подписей (Жаккар), чтобы считать листы одним шаблоном
MIN_LABELS = 20           # меньше строк - совпадение подписей случайно («Итого», «Всего»)
MIN_CONSOLIDATING = 5     # формул, складывающих несколько листов семейства, у свода
MIN_BLOCK = 4             # разных подписей подряд, чтобы счесть участок повторённым блоком
# shortcut: подпись чаще на листе - реестр, а не варианты (пары растут квадратично);
# поднять, когда встретится книга с большим числом сценариев на одном листе.
MAX_REPEATS = 20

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


def _same_start(a, b):
    """Совпадают ли ряды в первом общем периоде, где хотя бы у одного не ноль;
    None - такого периода нет."""
    for p in sorted(a.keys() & b.keys()):
        if abs(a[p]) > EPS or abs(b[p]) > EPS:
            return abs(a[p] - b[p]) <= tolerance(a[p], b[p])
    return None


def _same_block(labels, values, i, d, seen):
    """Строка i - вариант строки i+d; None - повторённого блока здесь нет.

    Берётся весь отрезок, где подписи повторяются со сдвигом d, а не окно вокруг
    строки: иначе ответ зависел бы от того, с какой строки начали. Отрезок
    замощается блоками по size строк; где первый блок, известно с точностью до
    остатка. Берётся начало, при котором общую историю имеет больше строк, а при
    равенстве - только то, что верно при каждом из них: иначе сдвинутый блок обошёл
    бы расхождение на своём краю. История общая, когда совпала каждая строка блока:
    одного числа мало, у разных кредитов часто равна первая выборка, но не проценты
    и остаток. Ответ запоминается на весь отрезок."""
    known = seen.setdefault(d, {})
    if i in known:
        return known[i]
    lo = hi = i
    while lo > 0 and labels[lo - 1] == labels[lo - 1 + d]:
        lo -= 1
    while hi + d + 1 < len(labels) and labels[hi + 1] == labels[hi + d + 1]:
        hi += 1
    n = hi - lo + 1
    size = min(d, n)
    if len(set(labels[lo:lo + size])) < MIN_BLOCK:
        known.update(dict.fromkeys(range(lo, hi + 1)))
        return None
    found = [_same_start(values[k], values[k + d]) for k in range(lo, hi + 1)]
    differ = [0, *accumulate(x is False for x in found)]
    equal = [0, *accumulate(x is True for x in found)]
    if not differ[-1] and equal[-1] >= MIN_BLOCK:
        known.update(dict.fromkeys(range(lo, hi + 1), True))  # граница не важна
        return True
    tilings = [
        [a for a in range(start, n - size + 1, size)
         if differ[a + size] == differ[a] and equal[a + size] - equal[a] >= MIN_BLOCK]
        for start in range(n % size + 1)
    ]
    scores = [sum(equal[a + size] - equal[a] for a in tiles) for tiles in tilings]
    alike = set.intersection(*(
        {lo + a + k for a in tiles for k in range(size)}
        for tiles, score in zip(tilings, scores, strict=True) if score == max(scores)
    ))
    known.update((k, k in alike) for k in range(lo, hi + 1))
    return known[i]


def repeats(model, idx):
    """(пары строк-вариантов одного повторённого блока,
    {(лист, строка) вписанной копии: строка живой}).

    Словам («базовый», «стресс») не верим, признак - устройство листа: блок
    повторён, участки начинаются одинаково (общая история), и хотя бы одна строка
    пары вписана числами. Копия - вписанный вариант единственной живой строки.

    Считается один раз по полной книге и кэшируется на модели: в суженном по
    периоду индексе общей истории уже не видно."""
    cached = getattr(model, "_repeats", None)
    if cached is not None:
        return cached
    sheets = {}
    for key, rec in idx.items():
        label = rec.get("primary") or key.split("!", 1)[-1]
        label = _SUFFIX_RE.sub("", label).strip().lower().replace("ё", "е")
        if label and rec.get("row") is not None:
            sheets.setdefault(rec.get("sheet"), {}).setdefault(rec["row"], (label, []))[1].append(
                rec
            )
    variants, copies, different = set(), {}, 0
    for sheet, rows in sheets.items():
        sh = (getattr(model, "by_name", None) or {}).get(sheet)
        order = sorted(rows)
        labels = [rows[r][0] for r in order]
        values = [
            {p: v[0] for rec in rows[r][1] for p, v in rec["vals"].items() if v[0] is not None}
            for r in order
        ]
        live = {
            i for i, r in enumerate(order)
            if sh and any(sh.formula(*cell) for rec in rows[r][1] for cell in rec["cells"].values())
        }
        positions = {}
        for i, label in enumerate(labels):
            positions.setdefault(label, []).append(i)
        seen = {}
        for found in positions.values():
            if len(found) > MAX_REPEATS:
                log.info(
                    "finance step=repeated_blocks outcome=skipped reason=register rows=%d",
                    len(found),
                )
                continue
            group, alike = {i: {i} for i in found}, {i: {i} for i in found}
            for i, j in combinations(found, 2):
                shared = _same_block(labels, values, i, j - i, seen)
                if shared is None:
                    continue
                different += not shared
                for sets in (group, alike) if shared else (group,):
                    if sets[i] is not sets[j]:
                        merged = sets[i] | sets[j]
                        sets.update(dict.fromkeys(merged, merged))
            # Вариант варианта - вариант: через два блока отрезок короче сдвига и
            # может захватить постороннюю строку. Сами строки при этом не расходятся.
            pairs = [(i, j) for i, j in combinations(found, 2)
                     if alike[i] is alike[j] and not (i in live and j in live)
                     and _same_start(values[i], values[j]) is not False]
            variants.update(frozenset((sheet, order[i]) for i in pair) for pair in pairs)
            for i, j in pairs:
                alive = group[i] & live
                if len(alive) == 1 and alive <= {i, j}:
                    (original,), (copy,) = alive, {i, j} - alive
                    copies[sheet, order[copy]] = order[original]
    if variants or different:
        log.info(
            "finance step=repeated_blocks outcome=parsed variants=%d copies=%d other_history=%d",
            len(variants), len(copies), different,
        )
    try:
        model._repeats = variants, copies
    except AttributeError:
        pass
    return variants, copies
