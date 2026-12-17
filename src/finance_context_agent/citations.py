"""Check an answer against the observation slice that produced it."""

from __future__ import annotations

import logging
import re
from collections import Counter
from decimal import Decimal
from typing import Any

from finance_context_agent.calculate import calculate
from finance_context_agent.text_numbers import (
    NUMBER,
    SCALE_WORDS,
    fold_decimal,
    scale_display,
    scale_factor_is_unit,
    without_binary_tail,
)

logger = logging.getLogger(__name__)

_HOW_PHRASES = (
    "по какой формуле",
    "какая формула",
    "как считается",
    "как считаются",
    "как посчитаны",
    "как посчитана",
    "как посчитано",
    "как посчитан",
    "как рассчитаны",
    "как рассчитана",
    "как рассчитано",
    "как рассчитан",
    "из чего",
    "почему",
    "why",
)
_REFUSAL = "Подтверждённого числа в срезе нет."

_INFLUENCE = ("на что влия", "what does it affect")


def verify_answer(
    *,
    question: str,
    question_type: str,
    trace: str,
    text: str,
    citations: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> list[str]:
    gaps: list[str] = []
    matched = _matched_citations(citations, observations, gaps)
    _numbers(text, matched, gaps)
    _scale(text, matched, gaps)
    if question_type == "compare" and _sides(matched) < 2:
        gaps.append("compare_sides")
    if _wants_precedent(question, question_type, trace) and _explanation_missing(text, matched):
        gaps.append("precedent")
    return gaps


def satisfactory_of(gaps: list[str]) -> bool:
    """Вердикт ответа: false всегда с причиной в ``gaps``. Единственное место правила."""
    return not gaps


def gap_kinds(gaps: list[str]) -> str:
    """Виды причин для лога без имён и периодов: ``missing_input:cfads`` -> ``missing_input``."""
    return ",".join(sorted({str(gap).split(":", 1)[0] for gap in gaps}))


def asks_how(question: str) -> bool:
    """True when the sentence asks how a row is calculated."""
    folded = question.casefold()
    return any(phrase in folded for phrase in _HOW_PHRASES)


def ground_reply(
    *,
    question: str,
    text: str,
    observations: list[dict[str, Any]],
    calculations: list[dict[str, Any]],
    brief_values: list[str],
    enforce_numbers: bool = True,
    shown_labels: list[str] | None = None,
    supporting_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Keep numbers that this turn proved. A foreign number replaces the sentence."""
    allowed: set[str] = set()
    for observation in observations:
        _allow_observation(allowed, observation)
    for calculation in calculations:
        if not calculation.get("ok"):
            continue
        _allow(allowed, calculation.get("result"))
        for literal in calculation.get("literals") or []:
            _allow(allowed, literal)
    for value in brief_values:
        _allow(allowed, value)
    stray = [
        token.strip()
        for token in NUMBER.findall(_without_whole_values(text, allowed))
        if fold_decimal(token) not in allowed and token.strip() not in allowed
    ]
    if stray and enforce_numbers:
        return {
            "draft": _REFUSAL,
            "gaps": [f"number:{token}" for token in stray],
            "citations": [],
            "satisfactory": False,
        }
    cited = [
        (observation, _citation_from(observation))
        for observation in observations
        if _named(text, observation)
    ]
    draft = text
    for observation, citation in cited:
        if not scale_is_required(citation, observation):
            continue
        words = scale_words(observation)
        if words and not text_has_scale(draft, words):
            shown = scale_display(str((observation.get("unit") or {}).get("scale") or ""))
            word = shown or words[0]
            if word:
                draft = f"{draft.rstrip()} {word}"
    gaps: list[str] = []
    explained = [(citation, observation) for observation, citation in cited]
    if asks_how(question) and _explanation_missing(draft, explained):
        gaps.append("precedent")
    citations = [citation for _observation, citation in cited]
    # Опоры уже проверенного расчёта не разрешают новые числа в тексте.
    if citations and not gaps and supporting_observations:
        citations.extend(_citation_from(item) for item in supporting_observations)
    # Подписи, которые код вписал в текст сам, числами без источника не считаются: вырезаем целиком.
    unsourced = NUMBER.findall(_without_labels(draft, shown_labels or []))
    if unsourced and not citations and not stray:
        # Ответ о формуле значения не показывает: источник - ячейка, чья формула в тексте.
        citations = [
            _citation_from(item) for item in observations
            if (formula := formula_text_of(item))
            and re.search(rf"(?<![\w.]){re.escape(formula)}(?![\w.])", text)
        ]
        logger.info("citation from shown formulas cells=%d", len(citations))
    if unsourced and not citations:
        gaps.append("citation:none")
    return {
        "draft": draft,
        "gaps": gaps,
        "citations": citations,
        "satisfactory": satisfactory_of(gaps),
    }


def wants_influence(question: str, trace: str) -> bool:
    if trace == "dependents":
        return True
    folded = question.casefold()
    return any(phrase in folded for phrase in _INFLUENCE)


def _matched_citations(
    citations: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    gaps: list[str],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for citation in citations:
        observation = _find(citation, observations)
        if observation is None or not _citation_ok(citation, observation):
            cell = citation.get("cell") or citation.get("row_key") or "?"
            gaps.append(f"cell:{cell}")
            continue
        matched.append((citation, observation))
    return matched


def _find(citation: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any] | None:
    for observation in observations:
        if observation.get("row_key") != citation.get("row_key"):
            continue
        if observation.get("period_id") != citation.get("period_id"):
            continue
        # Одинаковый адрес в двух книгах: ячейка книги B не подменяется ячейкой книги A.
        if (observation.get("job_id") or citation.get("job_id")) and observation.get(
            "job_id"
        ) != citation.get("job_id"):
            continue
        return observation
    return None


def _citation_ok(citation: dict[str, Any], observation: dict[str, Any]) -> bool:
    source = observation.get("source") or {}
    cell = citation.get("cell")
    if cell and cell != source.get("cell"):
        return False
    status = observation.get("value_status")
    if status in ("empty", "not_applicable"):
        return citation.get("value") in (None, "") and citation.get("value_status") == status
    cited = citation.get("value")
    if cited in (None, ""):
        return False
    return _same(cited, observation.get("value")) or _same(
        cited, observation.get("normalized_value")
    )


def direct_precedents(precedents: list[Any]) -> list[dict[str, Any]]:
    """Inputs of the formula itself. A missing depth is that same first hop.

    Глубина — целое не меньше 1: ``2`` и больше — вход глубже первого шага (не прямой, не сбой);
    нецелое, ``0``, отрицательное, ``True`` и нечисловое — битая глубина, такой вход прямым не
    считается, а число их в WARNING без подписей (``bad_depth``)."""
    found: list[dict[str, Any]] = []
    bad = 0
    for item in precedents:
        if not isinstance(item, dict):
            continue
        depth = item.get("depth")
        if depth in (None, ""):
            found.append(item)
            continue
        level = _depth_of(depth)
        if level is None:
            bad += 1
        elif level == 1:
            found.append(item)
    if bad:
        # Подписи входов в лог не идут: это текст книги.
        logger.warning("direct precedents skipped reason=bad_depth count=%d", bad)
    return found


def _depth_of(value: Any) -> int | None:
    """Глубина входа как целое не меньше 1; иначе ``None``."""
    if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
        return None
    try:
        level = int(str(value).strip()) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return None
    return level if level >= 1 else None


# Имя листа в апострофах: апостроф внутри имени удваивается (``'O''Brien'!B5``).
_CELL = r"(?:(?:'(?:[^']|'')+'|[\w.]+)!)?\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?"
_CELL_REF = re.compile(_CELL)
_SUM_CALL = re.compile(r"\bSUM\s*\(", re.IGNORECASE)


def formula_body(text: object) -> str:
    """Тело для грамматики: FCB может передать формулу без знака Excel в начале.

    Не меняет оригинал и пробелы, операторы или строки внутри формулы.
    Пустой и двойной префикс не дают синтаксического доказательства.
    """
    if not isinstance(text, str):
        return ""
    body = text.strip().removeprefix("=").lstrip()
    return "" if body.startswith("=") else body


def additive_formula(text: Any) -> bool:
    """Формула складывает свои входы: только ссылки на ячейки, ``+`` и ``SUM(...)``.

    Вычитание, среднее, произведение, константа или другая функция сумму не доказывают: совпадение
    входов с названными строками тогда не делает результат целым для их долей. Пустой текст
    (парсер формулу не назвал) — не доказательство."""
    body = formula_body(text)
    if not body:
        return False
    body = _SUM_CALL.sub("(", _CELL_REF.sub("R", body))
    if not re.fullmatch(r"[R+(),\s]+", body) or "R" not in body:
        return False
    # Две ссылки через пробел — оператор пересечения диапазонов (``SUM(B5:B7 B6:B8)``), а не
    # сложение входов: сумму всех ссылок он не доказывает.
    if re.search(r"R\s+R", body):
        return False
    # Запятая допустима только внутри скобок (аргументы ``SUM``), скобки сбалансированы.
    depth = 0
    for char in body:
        depth += (char == "(") - (char == ")")
        if depth < 0 or (char == "," and depth == 0):
            return False
    return depth == 0


def formula_text_of(item: Any) -> str:
    """Формула самой ячейки. Пустой ``class`` без входов — шаблон строки у введённого числа."""
    formula = item.get("formula") if isinstance(item, dict) else None
    if not isinstance(formula, dict):
        return ""
    if "class" in formula and not formula["class"] and not formula.get("precedents"):
        return ""
    text = formula.get("text")
    return text if isinstance(text, str) else ""


_QUOTED_SHEET = r"'(?:[^']|'')+'!|[^\W\d][\w.]*!"
_FORMULA_REF = re.compile(
    rf"(?P<sheet>{_QUOTED_SHEET})?(?P<c1>\$?[A-Z]{{1,3}})(?P<r1>\$?\d+)"
    r"(?::(?P<c2>\$?[A-Z]{1,3})(?P<r2>\$?\d+))?(?![\w(])"
)
_TYPED = "typed"


def _column(name: str) -> int:
    number = 0
    for letter in name.lstrip("$"):
        number = number * 26 + ord(letter) - ord("A") + 1
    return number


def _formula_shape(text: str, cell: str) -> str:
    """Формула без сдвига вдоль строки: у протянутой формулы вид один во всех столбцах.

    shortcut: на чужом листе столбец не сверяется (год там бывает четырьмя кварталами), только
    строка и ширина диапазона; сверять, когда парсер отдаст период каждой ссылки.
    """
    own = _FORMULA_REF.fullmatch(cell.rpartition("!")[2].replace("$", ""))
    at = _column(own["c1"]) if own else 0

    def ref(match: re.Match[str]) -> str:
        first, last = match["c1"], match["c2"] or match["c1"]
        width = _column(last) - _column(first)
        if first.startswith("$"):
            place = first
        else:
            place = "" if match["sheet"] else f"[{_column(first) - at}]"
        return f"{match['sheet'] or ''}{place}R{match['r1']}:{match['r2'] or match['r1']}+{width}"

    return _FORMULA_REF.sub(ref, re.sub(r"\s+", "", text)).replace("++", "+")


_SUMMED = re.compile(r"\bSUM\(([\ue000-\uf8ff])\)", re.IGNORECASE)
_WRITTEN = re.compile(r"(?<![\w.$])\d+(?:\.\d+)?%?(?![\w.])")
# Слагаемое целиком: множитель, степень и процент вкладом в сумму не измеряются.
_ADDED_INTEGER = r"(?:(?<=[+\-(])|^){}(?=[+\-)]|$)"
_RANGE_LABELS = 6
_INPUT_MARK = rf"{_SUMMED.pattern}|[\ue000-\uf8ff]"
# До стольких ссылок формула в числах показывает адреса и все периоды, длиннее - один период.
_SHORT_FORMULA = 2


def _references(item: dict[str, Any]) -> tuple[str, list[tuple[str, list[dict[str, Any]]]]]:
    """Формула, где каждая ссылка - один знак, и для каждого знака её адрес и входы из парсера."""
    home = str((item.get("source") or {}).get("sheet") or "")
    inputs: list[tuple[str, int, int, dict[str, Any]]] = []
    for node in direct_precedents((item.get("formula") or {}).get("precedents") or []):
        at = _FORMULA_REF.fullmatch(str(node.get("cell") or "").rpartition("!")[2])
        if at is None or at["c2"] or not node.get("label"):
            continue
        row = int(at["r1"].lstrip("$"))
        sheet = str(node.get("row_key") or "").partition(f"|{row}|")[0] or home
        inputs.append((sheet, row, _column(at["c1"]), {**node, "sheet": sheet, "row": row}))
    found: list[tuple[str, list[dict[str, Any]]]] = []

    def mark(match: re.Match[str]) -> str:
        sheet = (match["sheet"] or "").removesuffix("!").strip("'").replace("''", "'") or home
        rows = [int(match[name].lstrip("$")) for name in ("r1", "r2") if match[name]]
        columns = [_column(match[name]) for name in ("c1", "c2") if match[name]]
        found.append((match[0], [
            node for place, row, column, node in inputs
            if place == sheet and rows[0] <= row <= rows[-1]
            and columns[0] <= column <= columns[-1]
        ]))
        return chr(0xE000 + len(found) - 1)

    return re.sub(r"\s+", "", _FORMULA_REF.sub(mark, formula_body(formula_text_of(item)))), found


def _formula_words(item: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """Формула с подписями строк вместо адресов, сами подписи и числа, вписанные в неё.

    Ссылка, вход которой парсер не назвал, остаётся адресом; не названа ни одна - слов нет.
    """
    body, found = _references(item)
    nodes = [node for _, inputs in found for node in inputs]
    if not nodes or '"' in body:
        logger.info("formula words skipped reason=%s", "has_text" if nodes else "no_labels")
        return "", [], []
    places: dict[str, set[tuple[str, int]]] = {}

    def name(node: dict[str, Any]) -> str:
        return " ".join(str(node["label"]).split()).lstrip("-–— ").rstrip(": ")

    for node in nodes:
        places.setdefault(name(node), set()).add((node["sheet"], node["row"]))
    labels = list(places)
    # Одноимённая строка другого листа: без места вышло бы «Амортизация» = «Амортизация».
    source = item.get("source") or {}
    own = _FORMULA_REF.fullmatch(str(source.get("cell") or "").rpartition("!")[2])
    if own is not None and item.get("label") and name(item) in places:
        places[name(item)].add((str(source.get("sheet") or ""), int(own["r1"].lstrip("$"))))

    def label(node: dict[str, Any]) -> str:
        same = len(places[name(node)]) > 1
        return f"«{name(node)}»" + (f" ({node['sheet']}, строка {node['row']})" if same else "")

    words = []
    for address, inputs in found:
        rows = list(dict.fromkeys(label(node) for node in inputs))
        if not rows:
            words.append(address)
        elif len(rows) > _RANGE_LABELS:
            words.append(f"{len(rows)} строк от {rows[0]} до {rows[-1]}")
        else:
            period = str(inputs[0].get("period_id") or "")
            other = ":" not in address and period not in ("", str(item.get("period_id")))
            words.append(", ".join(rows) + (f" за {period}" if other else ""))
    text = _SUMMED.sub(r"сумма \1", body.replace("++", "+"))
    text = re.sub(r"([+\-*/])", r" \1 ", text).replace("( - ", "(-").replace("*", "×").strip()
    for number, word in enumerate(words):
        text = text.replace(chr(0xE000 + number), word)
    # Единица в «1 + рост» - часть действия, а не вписанная сумма.
    return text, labels, [number for number in _WRITTEN.findall(body) if number != "1"]


def _expression(item: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]], str]:
    """Формула для счёта: имена вместо ссылок, входы по именам и исходная запись со знаками."""
    body, found = _references(item)
    cells: dict[str, dict[str, Any]] = {}

    def value(match: re.Match[str]) -> str:
        address, inputs = found[ord(match[0][-1 if len(match[0]) == 1 else -2]) - 0xE000]
        if len(match[0]) == 1 and ":" in address:
            return match[0]
        names = [f"c{len(cells) + at}" for at in range(len(inputs))]
        cells.update(zip(names, inputs, strict=True))
        # Пустую ячейку парсер среди входов не отдаёт; ошибку поймает сверка со значением книги.
        return f"({'+'.join(names) or '0'})"

    return re.sub(_INPUT_MARK, value, body, flags=re.IGNORECASE), cells, body


def _reproduces(text: str, cells: dict[str, dict[str, Any]], item: dict[str, Any]) -> bool:
    """Счёт по входам дал то же число, что лежит в книге."""
    own, book = calculate(text, cells), fold_decimal(item.get("value"))
    return own["ok"] and book is not None and abs(
        Decimal(own["result"]) - Decimal(book)
    ) <= abs(Decimal(book)) * Decimal("1e-6")


def _in_numbers(item: dict[str, Any]) -> str:
    """Та же формула со значениями входов: «Y5 (19.5%) - 1% = 18.5%». Пусто, если не сошлась."""
    text, cells, body = _expression(item)
    _, found = _references(item)
    # «Ячейка - 1%»: сама ячейка тоже доля, её показываем в процентах.
    share = bool(re.search(r"[+\-]\d+(?:\.\d+)?%", body))
    counted = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", text)
    if not cells or not _reproduces(counted, cells, item):
        logger.info(
            "formula in numbers skipped reason=%s period=%s",
            "not_reproduced" if cells else "no_inputs", item.get("period_id"),
        )
        return ""

    def face(number: Any) -> str:
        value = Decimal(str(number))
        return f"{plain_number(value * 100)}%" if share else plain_number(value)

    def shown(match: re.Match[str]) -> str:
        address, inputs = found[ord(match[0][-1 if len(match[0]) == 1 else -2]) - 0xE000]
        total = sum(
            (Decimal(fold_decimal(node.get("value")) or 0) for node in inputs), Decimal(0)
        )
        number = face(total)
        if len(found) <= _SHORT_FORMULA and ":" not in address:
            return f"{address} ({number})"
        return f"({number})" if total < 0 else number

    typed = re.sub(r"(?<![\w.$])\d{5,}(?![\w.])", lambda m: plain_number(m[0]), body)
    line = re.sub(_INPUT_MARK, shown, typed.replace("++", "+"), flags=re.IGNORECASE)
    line = re.sub(r"(?<=[\w)%])([+\-*/])(?=[\w($'])", r" \1 ", line).replace("*", "×")
    return f"{line} = {face(fold_decimal(item.get('value')))}"


def _without_number(item: dict[str, Any], number: str) -> str:
    """Значение ячейки без вписанного слагаемого; пусто, если формула не воспроизвела книгу."""
    text, cells, _ = _expression(item)
    less, count = re.subn(_ADDED_INTEGER.format(re.escape(number)), "0", text)
    if not count or not _reproduces(text, cells, item):
        logger.info(
            "typed number effect skipped reason=%s period=%s",
            "not_a_term" if not count else "not_reproduced", item.get("period_id"),
        )
        return ""
    result = calculate(less, cells)
    if not result["ok"]:
        logger.info("typed number effect skipped reason=without_number")
        return ""
    book = str(fold_decimal(item.get("value")))
    return f"{item['period_id']} - {_brief(result['result'])} вместо {_brief(book)}"


def _brief(number: str) -> str:
    """Целое как есть, дробное - два знака, малое - с тремя значащими цифрами."""
    value = Decimal(number)
    if value == value.to_integral_value():
        return f"{value:.0f}"
    return f"{value:.{max(2, 2 - value.adjusted())}f}"


def plain_number(number: Any) -> str:
    """Число для чтения: разряды через пробел, без хвоста двоичной дроби."""
    text = f"{Decimal(_brief(str(number))):,f}".replace(",", " ")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _way_notes(
    run: list[dict[str, Any]], previous: list[dict[str, Any]] | None
) -> list[str]:
    """Пояснения к одному способу расчёта: словами, чем отличается, что даёт вписанное число."""
    words, labels, numbers = _formula_words(run[0])
    if not words:
        return []
    when = f" (за {run[0]['period_id']})" if len(run) > 1 else ""
    notes = [f"Словами{when}: {words}"]
    short = len(_references(run[0])[1]) <= _SHORT_FORMULA
    sums = [
        f"{item['period_id']}: {line}" for item in (run if short else run[:1])
        if (line := _in_numbers(item))
    ]
    if sums:
        notes.append(f"Числами: {'; '.join(sums)}")
    _, old_labels, old_numbers = _formula_words(previous[0]) if previous else ("", [], [])
    if not old_labels:
        return notes
    typed = list(dict.fromkeys(n for n in numbers if n not in old_numbers))
    added = [f"«{name}»" for name in labels if name not in old_labels]
    added += [f"вписанное число {n}" for n in typed]
    gone = [f"«{name}»" for name in old_labels if name not in labels]
    gone += [f"число {n}" for n in dict.fromkeys(old_numbers) if n not in numbers]
    changed = [
        f"{verb} {', '.join(names)}"
        for verb, names in (("убрано", gone), ("добавлено", added)) if names
    ]
    notes.append(
        "Отличие от предыдущей: "
        + ("; ".join(changed) or "строки те же, другие ячейки или действия")
    )
    for number in typed:
        effects = [effect for item in run if (effect := _without_number(item, number))]
        if effects:
            notes.append(f"Без вписанного {number} было бы: {'; '.join(effects)}")
    return notes


def formula_regimes(observations: list[dict[str, Any]]) -> str:
    """Где вдоль строки меняется способ расчёта: введённые числа, затем одна формула, затем другая.

    Одна строка на непрерывный участок. Пустые ячейки не участвуют, один период сравнивать не с чем.
    """
    rows: dict[str, list[dict[str, Any]]] = {}
    for item in observations:
        if item.get("value") not in (None, "") and item.get("period_id") and item.get("row_key"):
            rows.setdefault(str(item["row_key"]), []).append(item)
    blocks = []
    for items in rows.values():
        items = sorted(
            {str(i["period_id"]): i for i in items}.values(), key=lambda i: str(i["period_id"])
        )
        runs: list[tuple[str, list[dict[str, Any]]]] = []
        for item in items:
            text = formula_text_of(item)
            cell = str((item.get("source") or {}).get("cell") or "")
            shape = _formula_shape(text, cell) if text else _TYPED
            if runs and runs[-1][0] == shape:
                runs[-1][1].append(item)
            else:
                runs.append((shape, [item]))
        if len(items) < 2 or all(shape == _TYPED for shape, _ in runs):
            continue
        label = " ".join(str(items[0].get("label") or "").split())
        if len(runs) == 1:
            blocks.append("\n".join([
                f"«{label}»: формула одна за весь ряд, сдвигаются только столбцы.",
                *_way_notes(items, None),
            ]))
            continue
        lines = []
        for number, (shape, run) in enumerate(runs):
            first, last = str(run[0]["period_id"]), str(run[-1]["period_id"])
            span = first if first == last else f"{first}-{last}"
            same = " (одна на все эти периоды)" if len(run) > 1 else ""
            lines.append(
                # Парсер помечает введённое число сам; без пометки говорим только, что формулы нет.
                (f"- {span}: введённые числа, формулы нет" if all(
                    isinstance(item.get("formula"), dict) for item in run
                ) else f"- {span}: формулы нет") if shape == _TYPED
                else f"- {span}: формула {formula_text_of(run[0])}{same}"
            )
            if shape != _TYPED:
                before = runs[number - 1][1] if number and runs[number - 1][0] != _TYPED else None
                lines += [f"  - {note}" for note in _way_notes(run, before)]
        blocks.append(f"Способ расчёта «{label}» меняется по периодам:\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def _numbers(
    text: str,
    matched: list[tuple[dict[str, Any], dict[str, Any]]],
    gaps: list[str],
) -> None:
    allowed: set[str] = set()
    for citation, observation in matched:
        _allow(allowed, citation.get("value"))
        _allow(allowed, citation.get("normalized_value"))
        _allow_period(allowed, citation.get("period_id"))
        formula_text, precedents = _formula_parts(observation)
        for token in NUMBER.findall(formula_text):
            _allow(allowed, token)
        for precedent in precedents:
            _allow(allowed, precedent.get("value"))
            _allow(allowed, precedent.get("normalized_value"))
            _allow_period(allowed, precedent.get("period_id"))
    for token in NUMBER.findall(_without_whole_values(text, allowed)):
        normalized = fold_decimal(token)
        if normalized is not None and normalized in allowed:
            continue
        if token.strip() in allowed:
            continue
        gaps.append(f"number:{token.strip()}")


def scale_words(observation: dict[str, Any]) -> tuple[str, ...]:
    unit = observation.get("unit") or {}
    scale = ""
    if isinstance(unit, dict):
        scale = str(unit.get("scale") or "").casefold()
    if scale in SCALE_WORDS:
        return SCALE_WORDS[scale]
    return (scale,) if scale else ()


def text_has_scale(text: str, words: tuple[str, ...]) -> bool:
    folded = text.casefold()
    for word in words:
        if not word:
            continue
        if re.search(rf"(?<![^\W\d_]){re.escape(word)}(?!\w)", folded):
            return True
        if len(word) >= 3 and re.search(rf"(?<![^\W\d_]){re.escape(word)}", folded):
            return True
    return False


def scale_is_required(citation: dict[str, Any], observation: dict[str, Any]) -> bool:
    if scale_factor_is_unit(observation.get("scale_factor")):
        return False
    if _explicit_zero(citation, observation):
        return False
    if _same(citation.get("value"), observation.get("normalized_value")) and not _same(
        citation.get("value"), observation.get("value")
    ):
        return False
    return bool(scale_words(observation))


def _scale(
    text: str,
    matched: list[tuple[dict[str, Any], dict[str, Any]]],
    gaps: list[str],
) -> None:
    for citation, observation in matched:
        if not scale_is_required(citation, observation):
            continue
        words = scale_words(observation)
        if words and not text_has_scale(text, words):
            gaps.append(f"scale:{observation.get('row_key')}")


def _explicit_zero(citation: dict[str, Any], observation: dict[str, Any]) -> bool:
    """A stored zero does not need a scale word. The magnitude is still zero."""
    status = citation.get("value_status") or observation.get("value_status")
    return status == "zero_explicit" and str(citation.get("value")).strip() == "0"


def _sides(matched: list[tuple[dict[str, Any], dict[str, Any]]]) -> int:
    identities = {
        (citation.get("job_id"), citation.get("row_key"), citation.get("period_id"))
        for citation, _observation in matched
    }
    return len(identities)


def _formula_parts(observation: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    formula = observation.get("formula") or {}
    if not isinstance(formula, dict):
        return "", []
    text = formula_text_of(observation).strip()
    precedents = [item for item in (formula.get("precedents") or []) if isinstance(item, dict)]
    return text, precedents


def _explanation_missing(text: str, matched: list[tuple[dict[str, Any], dict[str, Any]]]) -> bool:
    folded = text.casefold()
    for _citation, observation in matched:
        formula_text, precedents = _formula_parts(observation)
        if formula_text and formula_text.casefold() not in folded:
            return True
        directs = direct_precedents(precedents)
        cells = [str(item.get("cell") or "").strip() for item in directs]
        cells = [cell for cell in cells if cell]
        if cells and not any(_mentions(folded, cell) for cell in cells):
            return True
        if not cells:
            labels = [str(item.get("label") or "").strip() for item in directs if item.get("label")]
            if labels and not any(_mentions(folded, label) for label in labels):
                return True
    return False


def _mentions(text: str, token: str) -> bool:
    return (
        re.search(rf"(?<![\w]){re.escape(token.casefold())}(?!\w)", text, flags=re.IGNORECASE)
        is not None
    )


def _allow_observation(allowed: set[str], observation: dict[str, Any]) -> None:
    _allow(allowed, observation.get("value"))
    _allow(allowed, observation.get("normalized_value"))
    _allow_period(allowed, observation.get("period_id"))
    for key in ("label", "sheet", "section"):
        raw = observation.get(key)
        if isinstance(raw, str):
            for token in NUMBER.findall(raw):
                _allow(allowed, token)
    formula_text, precedents = _formula_parts(observation)
    for token in NUMBER.findall(formula_text):
        _allow(allowed, token)
    for precedent in precedents:
        _allow(allowed, precedent.get("value"))
        _allow(allowed, precedent.get("normalized_value"))
        _allow_period(allowed, precedent.get("period_id"))
        label = precedent.get("label")
        if isinstance(label, str):
            for token in NUMBER.findall(label):
                _allow(allowed, token)


def _named(text: str, observation: dict[str, Any]) -> bool:
    status = str(observation.get("value_status") or "")
    if status in ("empty", "not_applicable"):
        return status.casefold() in text.casefold()
    allowed: set[str] = set()
    _allow(allowed, observation.get("value"))
    _allow(allowed, observation.get("normalized_value"))
    if _without_whole_values(text, allowed) != text:
        return True
    for token in NUMBER.findall(text):
        if fold_decimal(token) in allowed or token.strip() in allowed:
            return True
    return False


def _citation_from(observation: dict[str, Any]) -> dict[str, Any]:
    status = str(observation.get("value_status") or "")
    citation: dict[str, Any] = {
        "row_key": observation.get("row_key"),
        "period_id": observation.get("period_id") or "",
        "cell": (observation.get("source") or {}).get("cell") or "",
        "value_status": status,
    }
    if status in ("empty", "not_applicable"):
        citation["value"] = ""
    else:
        raw = observation.get("value")
        citation["value"] = "" if raw is None else str(raw)
    normalized = observation.get("normalized_value")
    if normalized not in (None, ""):
        citation["normalized_value"] = normalized
    if observation.get("job_id"):
        citation["job_id"] = observation["job_id"]
    return citation


def _label_pattern(label: str) -> re.Pattern[str]:
    """Целое вхождение подписи: внутри слова или другого числа оно не в счёт."""
    return re.compile(rf"(?<![\w.]){re.escape(label)}(?!\w|[.,]\d)")


def _longest_first(labels: Any) -> list[str]:
    return sorted((item.strip() for item in labels if item.strip()), key=len, reverse=True)


def declared_in(text: str, candidates: list[str]) -> list[str]:
    """Объявление для текста, где код не может посчитать вписывания сам (каталог, таблицы).

    Каждое целое вхождение подписи в тексте, который целиком собрал код, — одно объявление
    (длинные подписи первыми, найденное вычитается). Текст с чужими числами сюда не передаём.
    """
    found: list[str] = []
    for label in _longest_first(set(candidates)):
        pattern = _label_pattern(label)
        found.extend([label] * len(pattern.findall(text)))
        text = pattern.sub(" ", text)
    return found


def _without_labels(text: str, labels: list[str]) -> str:
    """Убирает столько вхождений каждой подписи, сколько их объявлено (длинные первыми).

    Объявление подписи — это объявление одного вхождения: остальные совпадения с тем же текстом
    сверка проверяет как обычные числа.
    """
    declared = Counter(item.strip() for item in labels if item.strip())
    for label in _longest_first(declared):
        text, cut = _label_pattern(label).subn(" ", text, count=declared[label])
        if cut < declared[label]:
            # Код объявил подпись, которой в тексте нет: расхождение объявления и текста.
            logger.warning(
                "declared label not found in reply declared=%d cut=%d", declared[label], cut
            )
    return text


def _without_whole_values(text: str, allowed: set[str]) -> str:
    """Убирает из текста разрешённые значения, которые NUMBER режет на куски.

    Экспонента (`7.5E-2`) и дата (`15.02.2026`) разрешены целой строкой, а NUMBER
    нашёл бы в них «чужие» `7` и `2`. Самые длинные значения убираются первыми;
    вхождение считается только целым, внутри слова или другого числа оно не в счёт.
    """
    wholes = sorted(
        (
            item
            for item in allowed
            if any(char.isdigit() for char in item) and NUMBER.fullmatch(item) is None
        ),
        key=len,
        reverse=True,
    )
    for item in wholes:
        text = _label_pattern(item).sub(" ", text)
    return text


def _allow(allowed: set[str], raw: Any) -> None:
    normalized = fold_decimal(raw)
    if normalized is not None:
        allowed.add(normalized)
        # В таблице то же число стоит без хвоста двоичной дроби.
        allowed.add(str(fold_decimal(without_binary_tail(raw))))
    if isinstance(raw, str) and raw.strip():
        allowed.add(raw.strip())


def _allow_period(allowed: set[str], raw: Any) -> None:
    """A period id may contain a digit, as in scenario-4. That digit is cited."""
    _allow(allowed, raw)
    if isinstance(raw, str):
        for token in NUMBER.findall(raw):
            _allow(allowed, token)


def _wants_precedent(question: str, question_type: str, trace: str) -> bool:
    del question_type
    if trace == "precedents":
        return True
    return asks_how(question)


def _same(left: Any, right: Any) -> bool:
    if left in (None, "") or right in (None, ""):
        return False
    normalized_left = fold_decimal(left)
    normalized_right = fold_decimal(right)
    if normalized_left is not None and normalized_left == normalized_right:
        return True
    return str(left).strip() == str(right).strip()
