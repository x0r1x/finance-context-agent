"""Языковые операторы вопросов о трассе и гипотезах (фаза 6в, шаги 8 и 11).

Два закрытых списка в одном месте (docs/architecture.md §8):
- «откуда / до вводных / из каких допущений» просит цепочку входов до введённых значений
  (``wants_source_chain``): глубину обхода решают слова-операторы, а что в цепочке — данные трассы;
- «если / при» с новым значением входа («если ставка 12%», «при WACC 9%», «capex +10%», «если
  вырастет») — гипотеза (``split_what_if``). Пересчёта модели с другими входами нет ни в сервисе
  анализа, ни в парсере, поэтому гипотеза из вопроса вырезается, а ответ говорит об этом.

Период («при погашении», «при выходе 2030») и вежливость («если можно») значения входа не
называют: это не гипотеза. Негативные тесты — ``tests/test_trace_words.py``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from finance_context_agent.aggregates import THRESHOLD_WORDS
from finance_context_agent.parts import blank_spans
from finance_context_agent.parts import operator_text as parts_operator_text
from finance_context_agent.periods import period_spans
from finance_context_agent.routing import _words, label_spans, verbatim_hits

logger = logging.getLogger(__name__)

# Строка ответа о гипотезе и gap: один текст на все места (граф, паузы, ``check``).
WHAT_IF_NOTE = "Пересчёт модели с другими входами не поддержан: показываю текущие значения."
WHAT_IF_GAP = "what_if_unsupported"
# Уточнение без предмета или без входов: что менять, и честно, что пересчёта нет.
WHAT_IF_ASK = (
    "Какие входы менять и на сколько? Пересчёт модели с другими входами не поддержан: "
    "могу показать текущие значения. Назовите показатель или строку."
)
# Гипотеза названа, а спрошенного после вырезания не осталось.
WHAT_IF_NOTHING = (
    "Пересчёт модели с другими входами не поддержан, ничего не пересчитано. "
    "Назовите показатель или строку, текущее значение которых показать."
)


def _fold(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def _lower(text: str) -> str:
    """Регистр и «ё» меняют букву на букву: смещения те же, что в исходной строке."""
    return text.casefold().replace("ё", "е")


def operator_text(question: str, labels: Iterable[str] = ()) -> str:
    """Текст для поиска операторов: ``parts.operator_text`` (подписи и имена файлов закрыты) и
    сверх него закрыты периоды, в том числе диапазоны «2028 - 2030». Правило закрытия одно, в
    ``parts``: здесь только добавка периодов (класс «оператор из чужого текста»)."""
    text = parts_operator_text(question, labels)
    return blank_spans(text, [(start, end) for _text, start, end in period_spans(text)])


def metric_labels(question: str, criteria: dict[str, str] | None = None) -> list[str]:
    """Показатели каталога сервиса анализа, названные в вопросе целым словом (как написаны)."""
    haystack = _words(question)
    return list(
        dict.fromkeys(
            haystack[start:end] for start, end, _key in verbatim_hits(criteria or {}, question)
        )
    )


def subject_labels(
    question: str,
    criteria: dict[str, str] | None = None,
    catalog: Iterable[dict[str, object]] | None = None,
) -> list[str]:
    """Предметы вопроса, внутри которых слово-оператор оператором не бывает.

    Одно место для всего графа: показатели каталога сервиса анализа (``criteria``), названные
    в вопросе целым словом, и подписи строк книги (``catalog``), стоящие в вопросе целым словом
    (те же правила, что у частей вопроса: ``verbatim_hits``, ``label_spans``). Возвращает
    отрезки вопроса в нижнем регистре, как они в нём написаны; результат идёт в ``operator_text``.
    """
    haystack = _words(question)
    found: list[str] = metric_labels(question, criteria)
    for row in catalog or ():
        label = str(row.get("label") or "").strip() if isinstance(row, dict) else ""
        if len(label) < 3:
            continue
        found.extend(haystack[start:end] for start, end in label_spans(question, label))
    return list(dict.fromkeys(found))


# --- «откуда / до вводных» --------------------------------------------------------------------

_SOURCE = (
    # «откуда-нибудь», «откуда-то» — не вопрос о происхождении цифры.
    re.compile(r"(?<!\w)откуда(?![\w-])"),
    re.compile(
        r"(?<!\w)до\s+(?:(?:исходных|первичных|самых)\s+)*"
        r"(?:вводных|вводов|допущений|входных\s+данных|исходных|первичных)(?!\w)"
    ),
    re.compile(r"(?<!\w)из\s+каких\s+(?:(?:исходных|первичных)\s+)*(?:допущени\w+|вводн\w+)"),
    re.compile(
        r"(?<!\w)из\s+(?:каких\s+(?:(?:исходных|первичных)\s+)?ячеек"
        r"|какой\s+(?:(?:исходной|первичной)\s+)?ячейки)(?!\w)"
    ),
)


def wants_source_chain(question: str, labels: Iterable[str] = ()) -> bool:
    """Вопрос просит цепочку входов до введённых значений («откуда», «до вводных»)."""
    text = " ".join(operator_text(question, labels).split())
    return any(pattern.search(text) for pattern in _SOURCE)


# «Покажи значение и формулу» запрашивает два поля той же строки книги.
PRESENTATION_VERB = r"(?:покажи(?:те)?|назови(?:те)?|выведи(?:те)?|дай(?:те)?)"
VALUE_FIELD = r"значени[ея]"
_VALUE_AND_FORMULA = re.compile(
    rf"(?<!\w){PRESENTATION_VERB}\s+"
    rf"{VALUE_FIELD}(?!\w)[^.!?;]{{0,160}}?(?:\bи\s+|,\s*)"
    r"(?:(?:покажи(?:те)?|укажи(?:те)?|приведи(?:те)?)\s+)?"
    r"(?:(?:его|её|ее|саму)\s+)?(?:excel[-\s]+)?формул[уы](?!\w)"
)


_VALUE_AND_CELLS = re.compile(
    rf"(?<!\w){PRESENTATION_VERB}\s+"
    rf"{VALUE_FIELD}(?!\w)[^.!?;]{{0,160}}?\bи\b[^.!?;]{{0,45}}?"
    r"\bиз\s+(?:каких\s+ячеек|какой\s+ячейки)(?!\w)"
)


def wants_value_and_cells(question: str, labels: Iterable[str] = ()) -> bool:
    """Value plus direct cells, not a request for the entire dependency chain."""
    text = " ".join(operator_text(question, labels).split())
    return bool(_VALUE_AND_CELLS.search(text)) and not any(
        operator.search(text) for operator in _SOURCE[:-1]
    )


def wants_value_and_formula(question: str, labels: Iterable[str] = ()) -> bool:
    """Both the value and the Excel formula, explicitly requested in one row lookup."""
    return bool(_VALUE_AND_FORMULA.search(" ".join(operator_text(question, labels).split())))


# --- шаг 9: «как связан», «что сильнее всего повлияло», «почему A меньше B», без предмета -----

_LINK = re.compile(r"(?<!\w)(?:связан(?:а|о|ы)?|связь)(?!\w)")
_RANKING = re.compile(
    r"(?<!\w)(?:сильнее\s+всего|больше\s+всего|(?:главн|основн)\w+\s+(?:фактор|причин)\w*)(?!\w)"
)
# Ранжирование — вместе со словом о причине: «в каком году DSCR больше всего» его не просит.
_CAUSE = re.compile(
    r"(?<!\w)(?:почему|отчего|из-за\s+чего|что\s+повлиял\w*|повлиял\w*|фактор\w*|причин\w*)(?!\w)"
)
_WHY_WORD = re.compile(r"(?<!\w)(?:почему|отчего|из-за\s+чего)(?!\w)")
_LESS = re.compile(r"(?<!\w)(?:меньше|ниже)(?!\w)")
_MORE = re.compile(r"(?<!\w)(?:больше|выше)(?!\w)")
# Слова, которые предмета не называют: вопросное слово, «эта цифра», глагол изменения, местоимение.
_NO_SUBJECT = frozenset(
    "откуда почему зачем как что это эта этот эти цифра цифры число числа значение значения "
    "взялась взялся взялось взялись берется берутся получилась получился получилось получилась "
    "изменилось изменился изменилась изменились поменялось упал упала упало упали выросло "
    "выросла вырос выросли снизилось снизился снизилась снизились она он оно они так такая "
    "такой такое такие вообще же ли и а в с по на у сейчас там здесь столько много мало "
    "высокая высокий низкая низкий".split()
)
_CHANGE_WORDS = frozenset(
    "изменилось изменился изменилась изменились поменялось упал упала упало упали выросло "
    "выросла вырос выросли снизилось снизился снизилась снизились".split()
)


def wants_link(question: str, labels: Iterable[str] = ()) -> bool:
    """Вопрос о связи строки с другими («как X связан с Y и Z»)."""
    return bool(_LINK.search(operator_text(question, labels)))


_LINK_STOP = frozenset({"с", "со", "и", "а", "или", "между", "and", "with", "же", "ещё", "еще"})
_LINK_CUT = re.compile(r"\s*(?:[,;?!]|\s(?:и|или|and)\s)\s*")


def link_leftovers(
    question: str, rows: Iterable[str], metrics: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Названо после «связан с», но не стало строкой: ``(не найдено, показатели)``.

    Подписи строк (``rows``) вырезаются из хвоста вопроса, остаток режется по запятым и союзам.
    Кусок с показателем (``metrics``) идёт во второй список: связь показателя со строкой трасса
    не проверяет. Слова-связки названием не бывают. Названия — как написаны в вопросе.
    """
    text = operator_text(question, rows)
    found = _LINK.search(text)
    if found is None:
        return [], []
    base = found.end()
    tail = text[base:]
    named_metrics = [_words(item) for item in metrics if item]
    unresolved: list[str] = []
    as_metrics: list[str] = []
    start = 0
    for cut in [*_LINK_CUT.finditer(tail), None]:
        end = cut.start() if cut else len(tail)
        piece_start, start = start, (cut.end() if cut else len(tail))
        words = re.findall(r"[^\W_][\w-]*", tail[piece_start:end])
        while words and words[0] in _LINK_STOP:
            words.pop(0)
        if not words:
            continue
        written = question[base + piece_start : base + end].strip(" «»\"'.")
        name = re.sub(r"^(?:с|со|между)\s+", "", written, flags=re.IGNORECASE).strip(" «»\"'.")
        if any(label in _words(name) for label in named_metrics):
            as_metrics.append(name)
        else:
            unresolved.append(name)
    return list(dict.fromkeys(unresolved)), list(dict.fromkeys(as_metrics))


def wants_ranking(question: str, labels: Iterable[str] = ()) -> bool:
    """Вопрос, что повлияло сильнее всего: ранжирование вкладов, данных для него нет.

    Нужны оба: слова «сильнее / больше всего» или «главный фактор» и слово о причине.
    """
    text = " ".join(operator_text(question, labels).split())
    return bool(_RANKING.search(text) and _CAUSE.search(text))


def wants_compare_rows(question: str, labels: Iterable[str] = ()) -> int:
    """«Почему A меньше / больше B»: ``-1`` (меньше, ниже), ``1`` (больше, выше), иначе ``0``."""
    text = " ".join(operator_text(question, labels).split())
    if not _WHY_WORD.search(text):
        return 0
    less, more = _LESS.search(text), _MORE.search(text)
    if less and not more:
        return -1
    if more and not less:
        return 1
    return 0


def subjectless(question: str) -> str:
    """Вопрос без предмета («откуда эта цифра», «почему изменилось»): ``source``, ``change``.

    Предмет не назван, если в вопросе остались только слова закрытого списка. Пусто — предмет
    есть (или вопрос пуст). ``change`` — в вопросе глагол изменения: уточнять нужно ещё и базу
    сравнения.
    """
    tokens = re.findall(r"\w+", _fold(question))
    if not tokens or any(token not in _NO_SUBJECT for token in tokens):
        return ""
    return "change" if any(token in _CHANGE_WORDS for token in tokens) else "source"


# Уточнения без предмета.
SUBJECT_ASK = "О какой цифре вопрос? Назовите показатель или строку и, если нужно, период."
CHANGE_ASK = (
    "Что изменилось и с чем сравнить? Назовите показатель или строку и два периода "
    "(например, «Почему упал DSCR в 2029 по сравнению с 2028»)."
)
# Ранжирования вкладов факторов в данных нет (ни в сервисе анализа, ни в трассе парсера).
RANKING_NOTE = (
    "Ранжирования вкладов факторов в данных нет: показываю входы без оценки, "
    "какой из них повлиял сильнее."
)
RANKING_GAP = "no_contribution_ranking"


# --- «что если» -------------------------------------------------------------------------------

_MARKER = (
    r"(?:а\s+)?(?:что\s+(?:будет|получится|станет)[,\s]+)?(?:что\s+)?если"
    r"|при(?!\s+том\b)|предположим|допустим|what\s+if|if"
)
_CHANGE = (
    r"(?:вырастет|вырастут|упадет|упадут|снизится|снизятся|увеличится|увеличатся|"
    r"уменьшится|уменьшатся|повысится|повысятся|понизится|понизятся|изменится|изменятся|"
    r"удвоится)"
)
_SCENARIO = r"(?:пессимистичн|оптимистичн|базов|консервативн|негативн|стрессов)\w*\s+сценари\w*"
_UNIT = (
    r"(?:%|x(?!\w)|х(?!\w)|пп(?!\w)|bps(?!\w)|процент\w*|раз(?!\w)|руб\w*|₽|\$|usd(?!\w)|eur(?!\w)"
    r"|млн(?!\w)|млрд(?!\w)|тыс\w*)"
)
_NUM = r"[-+]?\s*\d+(?:[.,]\d+)?"
# Значение входа — число с единицей (%, x, пп, валюта) или глагол изменения; голое число
# («за 2030», «+- 2 года») значением не считается. За значением съедаются «на 10%», «до 9%».
_TAIL = rf"(?:\s+(?:на|до|с|в)\s+{_NUM}\s*{_UNIT})*"
_VALUE = rf"(?:{_NUM}\s*{_UNIT}|{_CHANGE}(?!\w)|{_SCENARIO}){_TAIL}"
_WORD = r"[^\W\d_]+"
_HYPOTHESIS = re.compile(
    rf"(?<!\w)(?P<marker>{_MARKER})(?!\w)(?P<mid>[^.?!;\n]{{0,60}}?)"
    rf"(?P<value>{_VALUE})"
    rf"(?P<more>(?:[\s,]+(?:и|а|да)?\s*{_WORD}(?:\s+{_WORD}){{0,3}}?\s+{_VALUE})*)"
)
_BARE_MARKERS = {"что если", "а если", "что будет если", "а что если", "а что будет если", "если"}
_BUILD = re.compile(
    r"(?<!\w)(?:сделай|построй|составь|смоделируй|создай|посчитай|рассчитай|прогони)\s+"
    r"(?:(?:мне|нам|новый|другой)\s+)*"
    rf"(?:{_SCENARIO}"
    r"|сценари\w*\s+(?:downside|upside|stress|pessimistic|optimistic|base)"
    r"|(?:downside|upside|stress|pessimistic|optimistic)\s+сценари\w*)"
)
_PUNCT = " ,;:-"


@dataclass(frozen=True)
class WhatIf:
    """Гипотезы в вопросе: ``kind`` — ``hypothesis`` (вход назван) или ``scenario`` (входов нет);
    ``rest`` — вопрос без гипотез (для ``scenario`` пусто); ``clauses`` — вырезанные обороты
    («ставка вырастет на 10%»): ответ называет их все."""

    kind: str
    rest: str
    clauses: tuple[str, ...] = field(default=())


def split_what_if(question: str, labels: Iterable[str] = ()) -> WhatIf | None:
    """Гипотезы в вопросе или ``None``. Текст вопроса в лог не идёт.

    Оборот — маркер («если», «при», `what if`), вход и новое значение: он съедается целиком до
    разделителя частей. Несколько оборотов вырезаются все. Периоды, файлы и ``labels`` в
    поиске не участвуют (``operator_text``).
    """
    text = operator_text(question, labels)
    bare = re.sub(r"[?!.,\s]+", " ", text).strip()
    if bare in _BARE_MARKERS:
        logger.info("what if detected kind=scenario via=bare")
        return WhatIf("scenario", "")
    if _BUILD.search(" ".join(text.split())):
        logger.info("what if detected kind=scenario via=build")
        return WhatIf("scenario", "")
    cuts: list[tuple[int, int]] = []
    clauses: list[str] = []
    position = 0
    while True:
        found = _HYPOTHESIS.search(text, position)
        if found is None:
            break
        position = found.end()
        # Вход назван: между маркером и значением есть слово, а не одно число.
        if not re.search(r"[^\W\d_]{2,}", found.group("mid")) and not found.group("more"):
            position = found.end("marker")
            continue
        # «если порог 5x» — граница условия (``aggregates``), а не изменённый вход гипотезы.
        mid, value = found.group("mid").strip(), found.group("value").strip()
        if THRESHOLD_WORDS.fullmatch(mid) and value[:1].isdigit():
            logger.info("what if skipped reason=condition_threshold")
            position = found.end("marker")
            continue
        cuts.append((found.start("marker"), found.end()))
        clause = question[found.end("marker") : found.end()]
        clauses.append(" ".join(clause.split()).strip(" ,"))
    if not cuts:
        return None
    pieces: list[str] = []
    last = 0
    for start, end in cuts:
        pieces.append(question[last:start])
        last = end
    pieces.append(question[last:])
    rest = _tidy(" ".join(pieces))
    logger.info(
        "what if detected kind=hypothesis rest=%s clauses=%d", "yes" if rest else "no", len(cuts)
    )
    return WhatIf("hypothesis", rest, tuple(clauses))


def _tidy(text: str) -> str:
    """Вопрос после вырезания: пробелы и знаки на стыках убраны; одни знаки — пусто."""
    text = " ".join(text.split())
    text = re.sub(r"\s+([?!.,;:])", r"\1", text)
    text = re.sub(r"[,;]\s*([?!.])", r"\1", text)
    text = re.sub(r"([,;])(\s*[,;])+", r"\1", text)
    text = text.strip(_PUNCT) if not text.endswith(("?", "!", ".")) else text.strip(" ,;:-")
    return text if re.search(r"\w", text) else ""


def what_if_note(clauses: Iterable[str]) -> str:
    """Строка ответа о гипотезе: что не пересчитано, по обороту на каждую."""
    named = [clause for clause in clauses if clause]
    if not named:
        return WHAT_IF_NOTE
    return f"{WHAT_IF_NOTE} Не пересчитано: {'; '.join(named)}."


# Клауза-заглушка, когда входы пришли отдельным сообщением после «Что если?».
WHAT_IF_ANSWER = "входы из вашего ответа"


def what_if_clauses_line(clauses: Iterable[str]) -> str:
    """«Не пересчитано: …» по оборотам; пусто, если оборотов нет."""
    named = [clause for clause in clauses if clause]
    return f"Не пересчитано: {'; '.join(named)}." if named else ""


def answers_what_if(question: str, labels: Iterable[str] = ()) -> bool:
    """Сообщение после «Что если?» похоже на входы гипотезы: число или слово изменения."""
    text = operator_text(question, labels)
    return bool(
        re.search(r"\d", text)
        or re.search(rf"(?<!\w){_CHANGE}(?!\w)", text)
        or re.search(_SCENARIO, text)
    )


def has_operator_candidate(question: str, *, opened: bool = False) -> bool:
    """В тексте вопроса мог быть оператор этого модуля: подписи предметов стоит искать.

    Без подписей: сначала дешёвая проверка, и только когда она сработала, граф читает каталоги
    (``subject_labels``). ``opened`` — прошлый ход спросил входы гипотезы, любой ответ
    с числом — кандидат. Ни одной строки лога: проверка идёт на каждый ход.
    """
    text = " ".join(operator_text(question).split())
    if opened or _BUILD.search(text):
        return True
    return bool(
        any(pattern.search(text) for pattern in _SOURCE)
        or _VALUE_AND_FORMULA.search(text)
        or _LINK.search(text)
        or _RANKING.search(text)
        or (_WHY_WORD.search(text) and (_LESS.search(text) or _MORE.search(text)))
        or _HYPOTHESIS.search(text)
        or re.sub(r"[?!.,\s]+", " ", text).strip() in _BARE_MARKERS
    )
