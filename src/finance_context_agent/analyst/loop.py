"""Ответ аналитика: план вопроса, инструменты, доказательство, текст, взгляд со стороны.

Старый путь отработал первым; его черновик и факты приходят в ``Previous``. ``None`` - не смог
или вопрос не о книге: тогда уходит старый результат.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from functools import partial
from typing import Any

from finance_context_agent.analyst import prompts, proof, variants
from finance_context_agent.analyst.reply import Answer, ModelUnavailable, Previous, Reply
from finance_context_agent.analyst.series import ToolError
from finance_context_agent.analyst.tools import ANALYST_TOOLS, CHECKS, Toolbox
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.text_numbers import fold_decimal

logger = logging.getLogger(__name__)

# Обращения к модели: чтение, затем отдельный запас на правки по замечаниям и добор.
READ_STEPS = 13
FIX_STEPS = 6
_FIX_ROUNDS = 2
_REVIEW_TIMEOUT = 60.0
_GLUE_TIMEOUT = 30.0
_QUICK_REVIEW_TIMEOUT = 15.0  # взгляд без раздумий идёт 2-4 с; дольше - повторяем один раз
_QUICK_CALLS = ("review", "glue", "rewrite")
# Паузы перед повтором сорвавшегося обращения к модели: запрос ничего не меняет.
_RETRY_PAUSES = (1.0, 3.0)
_SHRINK_FROM = 40_000  # знаков истории, с которых отказ 400 похож на отказ из-за размера
_MODEL_FAILURES = ("llm_unavailable", "llm_timeout", "llm_denied")
# Отказ в доступе: повтор ничего не изменит, нужен администратор.
_DENIED = (401, 402, 403)
# Секунд до срока хода, когда инструменты закрываются: на ответ и взгляд со стороны.
_ANSWER_RESERVE = 45.0
# Дольше этого человек ответа не ждёт, даже если срок хода больше (долгий разбор книги).
MAX_SECONDS = 240.0
_END_MARGIN = 3.0
_REVIEW_MIN = 8.0
_PARALLEL_CALLS = 8
_HISTORY_LIMIT = 120_000
_TEXT_LIMIT, _AUDIT_LIMIT = 1500, 3500
# Секунд до закрытия инструментов, которые чтение оставляет на ответ и одну переделку.
_REWORK_RESERVE = 60.0
_MEMORY_LIMIT = 8000
_CITATIONS = 40
_REVIEW_DATA = 12_000
_PAST_NUMBERS = 60
_REF_NAME = re.compile(r"(?<![\w!])[rt]\d{1,6}(?:\.\w+)*(?!\w)\s*")
_LIST_NUMBER = re.compile(r"(?m)(^[ \t]*\d{1,2}[.)](?=[ \t])|(?<![\w(.,])\d{1,2}\)(?=[ \t]))")
# Служебное в результатах инструментов: взгляду со стороны нужны только подписи и значения.
_HIDDEN = frozenset(
    {
        "id", "ref", "name", "cell", "cells", "hint", "truncated", "total_of", "same_values_in",
        "formula", "formula_changes", "stats", "all_keys", "section", "of", "level",
        "matched", "coverage", "inputs_outside_rows", "expression", "inputs", "keys",
    }
)  # fmt: skip
_SCALES = {"unit": 1, "k": 1000, "m": 10**6, "bn": 10**9}
_NAMES = frozenset(tool["function"]["name"] for tool in ANALYST_TOOLS)


class _Failed(Exception):
    """Причина, по которой ответа нет: уходит старый результат."""


def make_answer(llm: Any, parser: Any) -> Answer:
    async def answer(
        *,
        question: str,
        exchanges: list[dict[str, str]],
        memory: dict,
        previous: Previous,
        job_id: str,
        book_name: str,
        today: date,
        deadline: float,
        progress: Callable[[str], None],
    ) -> Reply | None:
        started = time.monotonic()
        anchor = list(memory.get("period") or []) if memory.get("job_id") == job_id else None
        anchor = anchor or None
        box = Toolbox(parser, job_id, today, anchor=anchor, llm=llm)
        turn = _Turn(llm, box, question, exchanges, previous, book_name, today, deadline, progress)
        try:
            reply = await turn.run(memory)
        except _Failed as exc:
            level = logging.INFO if str(exc) == proof.OFF_TOPIC else logging.WARNING
            logger.log(
                level,
                "analyst done outcome=none reason=%s data_read=%d steps=%d ms=%d",
                exc,
                len(box.records),
                turn.calls,
                _ms(started),
            )
            if str(exc) in _MODEL_FAILURES:
                raise ModelUnavailable(str(exc)) from exc
            return None
        logger.info(
            "analyst done outcome=reply satisfactory=%s gaps=%d steps=%d ms=%d",
            reply.satisfactory,
            len(reply.gaps),
            turn.calls,
            _ms(started),
        )
        return reply

    return answer


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _call_message(reply: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": reply.get("content") or "",
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call.get("raw") or _json(call.get("arguments") or {}),
                },
            }
            for call in reply["tool_calls"]
        ],
    }


def _result(call_id: str, payload: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": _json(payload)}


def _compress(messages: list[dict[str, Any]], limit: int = 0) -> None:
    """Старые результаты инструментов - до заголовка: доказательства и ряды хранит код."""
    total = sum(len(_json(m)) for m in messages)
    for message in messages:
        if total <= (limit or _HISTORY_LIMIT):
            return
        if message.get("role") != "tool" or len(message["content"]) <= 300:
            continue
        try:
            body = json.loads(message["content"])
        except ValueError:
            body = {}
        short = _json(
            {"id": body.get("id"), "note": "сжато ради объёма; ряды по этому имени доступны"}
        )
        total -= len(message["content"]) - len(short)
        message["content"] = short
        logger.info("analyst history compressed reason=limit")


def _plain_data(node: Any) -> Any:
    """Результат инструмента без имён r/t, адресов и служебных полей."""
    if isinstance(node, dict):
        return {
            key: [p[:2] for p in value] if key == "points" and isinstance(value, list)
            else _plain_data(value)
            for key, value in node.items()
            if key not in _HIDDEN
        }
    if isinstance(node, list):
        return [_plain_data(item) for item in node]
    return _REF_NAME.sub("", node) if isinstance(node, str) else node


def _proven_numbers(used: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Числа этого ответа для следующего хода: значение, период, масштаб, вид, адрес."""
    found: dict[tuple, dict[str, Any]] = {}
    for item in used:
        entry = {
            "v": str(item["value"]),
            "k": item.get("key") or "",
            "s": None if item.get("scale") is None else str(item["scale"]),
            "d": item.get("kind"),
            "p": bool(item.get("percent")),
            "c": item.get("cell") or "",
            "f": bool(item.get("difference")),
        }
        found.setdefault((entry["v"], entry["k"], entry["s"]), entry)
    return list(found.values())[:_PAST_NUMBERS]


def _past_numbers(memory: dict) -> list[dict[str, Any]]:
    out = []
    for entry in memory.get("numbers") or []:
        value = fold_decimal(entry.get("v")) if isinstance(entry, dict) else None
        if value is None:
            logger.info("analyst memory skipped reason=bad_number")
            continue
        scale = entry.get("s")
        out.append(
            {
                "value": Decimal(value), "key": str(entry.get("k") or ""),
                "scale": None if scale is None else Decimal(scale), "kind": entry.get("d"),
                "percent": bool(entry.get("p")), "cell": str(entry.get("c") or ""),
                "difference": bool(entry.get("f")), "ref": "m", "result": "m",
                "computed": not entry.get("c"),
            }
        )  # fmt: skip
    return out


# Поле взгляда со стороны -> gap, если замечание так и не снято.
_REVIEW_GAPS = {
    "unanswered": "unanswered",
    "wrong_question": "wrong_question",
    "contradiction": "contradiction",
    "ignored_error": "known_error",
    "unsupported_absence": "absence",
    "reversed_link": "reversed_link",
    "counter_question": "counter_question",
}
# Что взгляд вправе прислать в каждом поле: кривое поле пропускаем, остальные берём.
_REVIEW_FIELDS = {
    "unanswered": (list, str), "wrong_question": str, "counter_question": bool,
    "reversed_link": str, "ignored_error": str, "unsupported_absence": str,
    "contradiction": (str, dict), "wrong_numbers": list, "false_claims": list, "unbacked": list,
    "statements": list,
}
_DEPENDENTS = 5000
_STATEMENTS = 4
# Виды gap из ``unsettled``: взгляд не состоялся и проверки готового текста.
_UNSETTLED = ("review_skipped", "count", "absence", "swapped", "variant")
# Пометка на месте вырезанного; до склейки вместо неё стоит метка, которую модель не меняет.
_SLOT = re.compile(r"⟦[a-z]+⟧")
_MARKER = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])[ \t]+")
_UNPROVEN = "такого числа нет ни в книге, ни в расчётах"
_ELSEWHERE = "число стоит у другой строки или за другой период"
_UNBACKED = "такой проверки или связи по формулам в разборе не было"
_REFUTED = "утверждение не подтверждается данными книги"
_SCALES = {1000: " тыс.", 10**6: " млн", 10**9: " млрд"}
_SHORT_NOTE = "Ответ сокращён."
_UNANSWERED = re.compile(r"(?im)^\W{0,4}UNANSWERED\s*:\s*\[([\d\s,]*)\][^\w\n]*$")


_SERVICE = re.compile(
    r"(?i)[ \t*_`#>-]*\bUNANSWERED\b[ \t*_`]*[:=—-]?[ \t*_`]*"
    r"(?:\[[^\]\n]*\]|\([^)\n]*\))?[*_`.]*"
)


def _ru(value: Decimal) -> str:
    text = f"{value.quantize(Decimal('0.01')):,f}".replace(",", " ").replace(".", ",")
    return text.rstrip("0").rstrip(",") if "," in text else text


def _differs(series: Any, point: Any) -> str:
    value = (
        f"{_ru(point.value * 100)}%" if series.kind == "rate"
        else f"{_ru(point.value)}{_SCALES.get(int(series.scale or 1), '')}"
    )  # fmt: skip
    return f"у строки «{series.label}» за {point.key} в книге другое значение: {value}"


def _shown(series: Any, point: Any) -> str:
    """Значение книги для замечания; непрочитанное называем честно."""
    if point.value is None:
        return "есть (формула), но число не прочитано"
    return _differs(series, point).rpartition(": ")[2]


def _where(key: str) -> str:
    """Где значение: у вводной и «Всего» ключ - заголовок колонки, а не период."""
    return f"за {key}" if proof._key_period(key) else f"в колонке «{key}»"


def _slot(reasons: list[str]) -> list[str] | str:
    """Метка с причинами; текст пометки подставляет ``_place_notes``."""
    return "\x00" + "\x01".join(reasons) + "\x00"


def _place_notes(lines: list) -> tuple[str, dict[str, str]]:
    """Текст с метками на месте вырезанного и текст каждой метки. Соседние пометки - одна."""
    merged: list = []
    for line in lines:
        if isinstance(line, tuple) and merged and isinstance(merged[-1], tuple):
            merged[-1] = (merged[-1][0], merged[-1][1] + line[1])
        else:
            merged.append(line)
    text = "\n".join(
        line[0] + _slot(line[1]) if isinstance(line, tuple) else line for line in merged
    )
    notes: dict[str, str] = {}

    def place(m: re.Match) -> str:
        name = f"⟦{chr(ord('a') + len(notes) % 26) * (1 + len(notes) // 26)}⟧"
        notes[name] = f"[убрано: {'; '.join(dict.fromkeys(m[1].split(chr(1))))}]"
        return name

    text = re.sub("\x00([^\x00]*)\x00", place, text)
    return re.sub(r"\n{3,}", "\n\n", text).strip(), notes


def strip_service(text: str) -> str:
    """Убрать служебное поле в любом виде: строкой, внутри фразы, в разметке."""
    return re.sub(r"\n{3,}", "\n\n", _SERVICE.sub("", text)).strip()


_YEARS = re.compile(r"\b(?:19|20)\d\d(?!\d)")


def _cited(rows: list, refs: set, years: set[str], text: str) -> list:
    """Строки чтения, на которые ссылается ответ, и в них - названные годы. Не нашли, какие
    именно, - всё остаётся: взгляд не должен судить по пустому."""
    folded = proof.fold(text)
    named = [
        row for row in rows
        if row.get("ref") in refs or row.get("label") and proof.fold(row["label"]) in folded
    ]  # fmt: skip
    result = []
    for row in named or rows:
        points = [p for p in row.get("points") or [] if str(p[0])[:4] in years]
        result.append({**row, "points": points} if points else row)
    return result


def _stems(text: str) -> set[str]:
    return {word[:5] for word in re.findall(r"[^\W\d_]{4,}", proof.fold(text))}


_CLAUSE = re.compile(r"[,;:()]|\s[-—–]\s")
_NOT_FOUND = re.compile(r"(?i)\bне\s+наш[её]л")
_CONDITION = re.compile(r"(?i)\s*(?:если|кроме|за|для|по|в|на|там|именно|с|при|пока|когда)\b")
_GRAIN_WORDS = {
    "year": frozenset("год года году годы годах г".split()),
    "quarter": frozenset("квартал квартала квартале кварталы кварталах кв".split()),
    "month": frozenset("месяц месяца месяце месяцы месяцах".split()),
}
_ANY_PERIOD_WORD = frozenset().union(*_GRAIN_WORDS.values())
_BARE_WORDS = frozenset(
    "в во с со по за для и а у о нет не нигде такой такого отдельной отдельная отдельный "
    "отдельного "
    "отдельных строки строка строке строк книге книга модели ее их".split()
)


def _topic(text: str) -> set[str]:
    """Значащие слова для точного совпадения: длинные и сокращения заглавными (НДС, ОС)."""
    return {
        proof.fold(w)[:5]
        for w in re.findall(r"[^\W\d_]{2,}", text)
        if len(w) >= 4 or w.isupper()
    }


def _bare(sentence: str) -> str:
    """Фраза без разметки и знаков по краям - для сравнения с названной ложной."""
    return _plain(sentence).strip(" .!?;:-•«»\"")


_COUNT_WORDS = {"дв": 2, "тр": 3, "че": 4, "пя": 5, "ше": 6}
_PERIOD = r"(?:19|20)\d\d(?:\s?Q[1-4])?"
# «в трёх годах: 2024, 2025 и 2027» - только явный перечень сразу за словом, не отрезок.
_COUNTED_LIST = re.compile(
    r"(?<![\w.,])(\d{1,2}|дв(?:а|е|ух)|тр(?:и|[её]х)|четыр(?:е|[её]х)|пят[ьи]|шест[ьи])\s+"
    r"(?:лет|год(?:а|ах|ы)?|квартал(?:а|ов|ах|ы)?|период(?:а|ов|ах|ы)?)\s*[:(—–-]\s*"
    rf"({_PERIOD}(?:\s*(?:,|\bи\b)\s*{_PERIOD})+)(?!\s*[-–—]\s*(?:19|20)\d\d)",
    re.IGNORECASE,
)


def _miscounted(text: str) -> list[str]:
    found = []
    for m in _COUNTED_LIST.finditer(text):
        said = m[1].lower()
        count = int(said) if said.isdigit() else _COUNT_WORDS[said[:2]]
        if count != len(set(re.findall(_PERIOD, m[2]))):
            found.append(f"«{m[0]}»")
    return found


_ABSENT = re.compile(
    r"(?i)\b(?:нет|отсутству\w+|не\s+(?:задан|указан|выделен|найден|наш[её]л)\w*)\b"
)
_ABOUT_BOOK = re.compile(r"(?i)книг|модел|строк")
_UNIT = r"(?:\s|,|;|—|–|-|млн\b\.?|млрд\b\.?|тыс\b\.?|руб\b\.?|₽|%)*"
_INSTEAD = re.compile(rf"(?i){_UNIT}вместо{_UNIT}")
_STATED = re.compile(r"(?i)\bв книге\W*(?:стоит\W*)?$")
_SHOULD = re.compile(rf"(?i){_UNIT}(?:а )?(?:верно|правильно|должно быть){_UNIT}")
_WOULD = re.compile(r"(?i)\bбы\b")


def _same(n: proof.Number, value: Decimal | None) -> bool:
    return value is not None and proof.matches(n, {"value": value, "scale": None, "kind": None})


# Начала слов о самой книге, а не о том, чего в ней ищут.
_ABOUT_ANY = ("книг", "строк", "отдел", "данн", "задан", "указа", "модел", "лист", "выдел",
              "найд", "отсут")  # fmt: skip
# shortcut: «проверил, сходится» узнаётся по корням; нужен явный признак от взгляда.
_VERIFIED = re.compile(r"(?i)сход|совпад|равн|свер|провер|бь[её]тся|соответств")


def _short(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01')).normalize():f}"


_MARKUP = re.compile(r"[*_`#>~]+")


def _plain(text: str) -> str:
    """Для всех сравнений «эта фраза есть в ответе»: без разметки и лишних пробелов."""
    return " ".join(_MARKUP.sub(" ", proof.fold(text)).split())


def _cut_text(body: str, limit: int) -> str:
    """Убрать абзацы с конца; последний (там источник) остаётся, если он короткий."""
    lines = body.split("\n")
    last = lines.pop() if len(lines) > 1 and len(lines[-1]) <= limit // 3 else ""
    room = limit - (len(last) + 1 if last else 0)
    kept: list[str] = []
    for line in lines:
        if len("\n".join([*kept, line])) > room:
            break
        kept.append(line)
    head = "\n".join(kept).strip()
    if not head:
        # Один абзац длиннее потолка: режем по предложению.
        cut = lines[0][:room]
        end = cut.rfind(". ")
        head = cut[: end + 1] if end > 0 else cut
    return "\n".join(filter(None, (head.strip(), last)))


def _before(line: list[str], at: int) -> str:
    return line[at - 1] if at else ""


def _near(line: list[str], at: int) -> list[str]:
    return [*line[max(at - 1, 0) : at], *line[at + 1 : at + 2]]


_CLAUSE = re.compile(r"(,\s+|;\s+|\s+[—–-]\s+(?=\D))")
_PERIOD_WORDS = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)|\b[1-4]\s*кв\w*\.?")


def _without_clause(sentence: str, proven: Callable[[str], bool]) -> str:
    """Убрать скобки и обороты с недоказанным; главную часть фразы не трогаем.

    shortcut: оборот - это то, что отделено запятой, точкой с запятой или тире.
    """
    text = re.sub(r"\s*\(([^()]*)\)", lambda m: m[0] if proven(m[1]) else "", sentence)
    parts = _CLAUSE.split(text.rstrip(" .!?"))
    kept = parts[0]
    for sep, part in zip(parts[1::2], parts[2::2], strict=True):
        if proven(part):
            kept += sep + part
    kept = kept.rstrip(" .,;")
    if not proven(kept) or len(re.findall(r"\w+", kept)) < 3:
        return ""
    return kept if kept.endswith((".", "!", "?")) else kept + "."


def _old_facts(previous: Previous) -> tuple[list[dict], dict[str, Any], set[str]]:
    """``t0``: числа старого пути, они же для подсказки, и какие части ими закрываются."""
    evidence: list[dict[str, Any]] = []
    shown: list[dict[str, Any]] = []
    for item in previous.evidence:
        unit = item.get("unit") if isinstance(item.get("unit"), dict) else {}
        found = re.match(r"(?:19|20)\d\d", str(item.get("period_id") or ""))
        source = item.get("source") if isinstance(item.get("source"), dict) else {}
        base = {
            "cell": str(source.get("cell") or ""),
            "key": found.group() if found else "",
            "ref": "t0",
            "computed": False,
            "kind": None,
            "percent": False,
            "result": "t0",
            "row_key": str(item.get("row_key") or ""),
        }
        for name, scale in (
            ("value", _SCALES.get(str(unit.get("scale") or ""))),
            ("normalized_value", 1),
        ):
            if (number := fold_decimal(item.get(name))) is not None:
                evidence.append(
                    {**base, "value": Decimal(number), "scale": scale and Decimal(scale)}
                )
        if len(shown) < 40:
            shown.append(
                {
                    "label": item.get("label"),
                    "period": item.get("period_id"),
                    "value": item.get("value"),
                    "unit": unit or None,
                    "cell": base["cell"],
                }
            )
    results = []
    for item in previous.calculations:
        if item.get("ok") and (number := fold_decimal(item.get("result"))) is not None:
            evidence.append(
                {
                    "value": Decimal(number), "scale": None, "cell": "", "key": "", "ref": "t0",
                    "computed": True, "kind": None, "percent": False, "result": "t0",
                }
            )  # fmt: skip
            results.append(item.get("result"))
    closes = set()
    if evidence:
        closes |= {"value", "conclusion"}
    if results:
        closes |= {"calculation"}
    payload = {"id": "t0", "values": shown, "calculations": results[:20]} if evidence else {}
    return evidence, payload, closes


class _Turn:
    def __init__(
        self, llm: Any, box: Toolbox, question: str, exchanges: list, previous: Previous,
        book_name: str, today: date, deadline: float, progress: Callable[[str], None],
    ) -> None:  # fmt: skip
        self.llm, self.box, self.question, self.exchanges = llm, box, question, exchanges
        self.previous, self.book_name, self.today, self.progress = (
            previous, book_name, today, progress,
        )  # fmt: skip
        now = asyncio.get_running_loop().time()
        deadline = min(deadline, now + MAX_SECONDS)
        span = max(deadline - now, 0)
        self.hard = deadline - min(_END_MARGIN, span / 20)
        self.soft = self.hard - min(_ANSWER_RESERVE, span / 3)
        self.read_until = self.soft - min(_REWORK_RESERVE, span / 4)
        self.reading = True
        self.book_says: dict[str, str] = {}  # ложная фраза -> что на самом деле в книге
        self.plan = proof.Plan()
        self.calls = 0
        self.ceiling = READ_STEPS  # до какого обращения идёт нынешняя часть хода
        self.said: dict[str, float] = {}
        self.errors: dict[str, int] = {}
        self.doubted = False
        self.told: set[str] = set()  # замечания, которые повторно не делаем
        self.lost: list[str] = []
        self.lost_claim = False  # вырезан оборот без числа
        # Взгляд со стороны на нынешний ответ: skipped | ok | remarks; flags - неснятые замечания.
        self.seen_by_review, self.flags = "skipped", ()
        self.past: list[dict[str, Any]] = []  # числа, доказанные прошлым ответом этой книги
        # Старый отказ «не по теме» - не черновик и не доказательство.
        if previous.outcome == "outside":
            self.old, self.old_shown, self.old_closes = [], {}, set()
        else:
            self.old, self.old_shown, self.old_closes = _old_facts(previous)
        self.recalled: list[dict[str, str]] = []
        self.memory: dict = {}
        # Выбор из меню: что сказать модели и какие строки каждый выбор требует.
        self.choice = ""
        self.demanded: list[tuple[str, tuple[str, ...]]] = []
        # Числа, которые взгляд со стороны назвал неверными в последнем просмотре.
        self.judged: set[str] = set()
        self.book_claims: list[tuple[str, str]] = []  # absent из взгляда
        # Ошибки книги, найденные в прошлых ходах (только этой книги).
        self.known: list[dict[str, Any]] = []

    def recall_errors(self, memory: dict) -> None:
        """Ошибка жива, пока подписи под её ref не изменились."""
        kept = []
        for error in memory.get("errors") or []:
            rows = [
                row for row in error.get("rows") or []
                if (s := self.box.series_of(str(row.get("ref")))) is not None
                and s.label == row.get("label") and s.sheet == row.get("sheet")
            ]
            if rows and len(rows) == len(error["rows"]):
                kept.append(error)
            else:
                logger.info("analyst error forgotten reason=row_changed")
        self.known = kept

    def book_errors(self) -> list[dict[str, Any]]:
        """Ошибки прошлых ходов и этого; пройденная заново проверка свою ошибку снимает."""

        def key(error: dict[str, Any]) -> tuple:
            return (error["code"], *sorted(row["ref"] for row in error["rows"]))

        found = {key(e): e for e in self.known if e["code"] not in self.box.passed_codes}
        found.update({key(e): e for e in self.box.errors_found})
        return list(found.values())

    def touching(self, used: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ошибки, на строках которых или на зависящих от них стоят числа ответа."""
        rows = set()
        for item in used:
            cell = item.get("cell")
            rows.add((self.book.row_of(cell) if cell else None) or str(item.get("ref") or ""))
        found = []
        for error in self.book_errors():
            refs = {row["ref"] for row in error["rows"]}
            queue = [
                p.cell for ref in refs
                for series in [self.book.row(ref)]
                for p in (*series.points, *series.singles) if p.cell
            ]  # fmt: skip
            seen = set(queue)
            while queue and not rows & refs and len(seen) < _DEPENDENTS:
                for user in self.book.used_by(queue.pop()):
                    if user in seen:
                        continue
                    seen.add(user)
                    queue.append(user)
                    if ref := self.book.row_of(user):
                        refs.add(ref)
            if rows & refs:
                found.append(error)
        return found

    def defective(self, used: list[dict[str, Any]]) -> list:
        """Известные ошибки ячеек, на которых стоят числа ответа."""
        cells = set()
        for item in used:
            record = self.box.records.get(item.get("result") or "")
            cells.update([item["cell"]] if item.get("cell") else record.cells if record else ())
        return [i for i in self.box.issues if i.error and i.affected & cells][:4]

    def searched(self) -> list[dict[str, Any]]:
        """Что искали по названию и что нашлось: без этого «в книге нет» не проверить."""

        def labels(node: Any) -> list[str]:
            if isinstance(node, dict):
                own = [str(node["label"])] if "label" in node else []
                return own + [x for item in node.values() for x in labels(item)]
            return [x for item in node for x in labels(item)] if isinstance(node, list) else []

        return [
            {"query": str(query)[:80], "found": list(dict.fromkeys(labels(record.payload)))[:8]}
            for record in self.box.records.values()
            if record.tool == "find_rows"
            for query in record.args.get("queries") or []
        ][:12]

    def chosen_rows(self) -> None:
        """Строки книги под выбором человека: по ключу строки, иначе по подписи и листу."""
        told = []
        for item in self.previous.chosen:
            keys = set(item.get("row_keys") or ())
            found = [s for s in self.book.rows if self.book.meta[s.ref].row_key in keys]
            label = str(item.get("row") or "")
            if not found and label:
                found = [
                    s for s in self.book.rows
                    if proof.fold(s.label).strip() == proof.fold(label).strip()
                    and (not item.get("sheet") or s.sheet == item["sheet"])
                ]
                # Раздел различает одинаковые подписи на листе; не сошёлся - берём все.
                section = proof.fold(str(item.get("section") or ""))
                within = [s for s in found if proof.fold(" / ".join(s.path)) == section]
                found = within or found
            line = f"«{item.get('label') or label}»"
            if found:
                refs = tuple(s.ref for s in found)
                self.demanded.append((line, refs))
                line += " - " + "; ".join(
                    f"{s.ref} «{s.label}», лист {s.sheet}" for s in found[:5]
                )
            elif keys or label:
                logger.info("analyst choice row=not_found kind=%s", item.get("kind") or "-")
            told.append(line)
        if told:
            self.choice = (
                f"Человек выбрал в меню: {'; '.join(told)}. Отвечай только про это: главное число "
                "- выбранного, другие варианты - не больше одной фразы."
            )

    def unmet_choice(self, used: list[dict[str, Any]], claims: list | None) -> list[str]:
        """Выбранные строки, которых нет среди доказательств ответа.

        Доказательства - строки под числами текста; чисел нет - строки названных результатов.
        """
        if not self.demanded:
            return []
        items = used or [
            item for item in self.box.evidence()
            if item.get("result") in {
                str(name) for claim in claims or [] if isinstance(claim, dict)
                for name in claim.get("results") or []
            }
        ]  # fmt: skip
        proven: set[str] = set()
        for item in items:
            cells = [item["cell"]] if item.get("cell") else []
            if not cells and (record := self.box.records.get(item.get("result", ""))):
                cells = list(record.cells)
            proven.update(ref for cell in cells if (ref := self.book.row_of(cell)))
            proven.add(str(item.get("ref") or ""))
        return [line for line, refs in self.demanded if not proven & set(refs)]

    def now(self) -> float:
        return asyncio.get_running_loop().time()

    def say(self, text: str) -> None:
        """Кадр хода работы; одно и то же - не чаще раза в секунду."""
        now = self.now()
        if now - self.said.get(text, -10.0) >= 1.0:
            self.said[text] = now
            self.progress(text)

    async def ask(
        self, messages: list[dict[str, Any]], tools: list | None, what: str,
        limit: float | None = None,
    ) -> dict[str, Any]:  # fmt: skip
        self.calls += 1  # повторы того же обращения шаг не тратят
        started = time.monotonic()
        until = self.hard if limit is None else min(self.hard, self.now() + limit)
        pauses, shrunk, attempt = list(_RETRY_PAUSES), False, 1
        quick = what in _QUICK_CALLS and getattr(self.llm, "quick", False)
        extra = {"quick": True} if quick else {}
        while True:
            reply, reason, status, error = None, "", None, None
            try:
                async with asyncio.timeout_at(until):
                    reply = await self.llm.complete(messages=messages, tools=tools, **extra)
            except TimeoutError as exc:
                logger.warning(
                    "analyst llm step=%d outcome=failed reason=timeout ms=%d",
                    self.calls,
                    _ms(started),
                )
                raise _Failed("llm_timeout") from exc
            except Exception as exc:
                error, reason, status = exc, type(exc).__name__, getattr(exc, "status", None)
            else:
                if reply.get("tool_calls") or str(reply.get("content") or "").strip():
                    break
                reason = "empty_reply"
            # Обрыв связи (ответа нет вовсе), перегрузка, сбой сервера, нечитаемое тело.
            passing = reason in ("empty_reply", "JSONDecodeError") or (
                isinstance(error, ModelError)
                and (status is None or status == 429 or status >= 500)
            )
            pause = pauses[0] if passing and pauses else None
            if status == 400 and not shrunk:
                size = sum(len(_json(m)) for m in messages)
                if size >= _SHRINK_FROM:
                    _compress(messages, size // 2)
                    shrunk = sum(len(_json(m)) for m in messages) < size
                    pause = 0.0 if shrunk else None
            if pause is None or self.now() + pause >= until:
                if error is None:
                    logger.warning(
                        "analyst llm step=%d outcome=failed reason=%s content=%s tool_calls=%d",
                        self.calls, reason, type(reply.get("content")).__name__,
                        len(reply.get("tool_calls") or []),
                    )  # fmt: skip
                    raise _Failed("llm_unavailable")
                logger.warning(
                    "analyst llm step=%d outcome=failed reason=%s status=%s ms=%d",
                    self.calls,
                    reason,
                    status or "-",
                    _ms(started),
                )
                raise _Failed("llm_denied" if status in _DENIED else "llm_unavailable") from error
            if passing:
                pauses.pop(0)
            attempt += 1
            logger.warning(
                "analyst llm retry step=%d reason=%s status=%s pause=%s attempt=%d",
                self.calls,
                reason,
                status or "-",
                pause,
                attempt,
            )
            await asyncio.sleep(pause)
        logger.info(
            "analyst llm step=%d kind=%s tools=%d ms=%d chars=%d",
            self.calls,
            what,
            len(reply.get("tool_calls") or []),
            _ms(started),
            sum(len(str(m.get("content") or "")) for m in messages),
        )
        return reply

    def opening(self) -> list[dict[str, Any]]:
        outside = self.previous.outcome == "outside"
        context: dict[str, Any] = {
            "today": self.today.isoformat(),
            "book": self.book_name,
            "previous_exchanges": [
                {k: str(v)[:1500] for k, v in item.items()} for item in self.exchanges[-3:]
            ],
            "rows_of_previous_answer": self.recalled,
            "previous_periods": self.memory.get("period") or [],
            "previous_findings": self.memory.get("results") or [],
        }
        if self.known:
            context["errors_found_earlier"] = self.known
        if not outside and self.previous.outcome != "direct":
            context["old_path"] = {
                "outcome": self.previous.outcome,
                "draft": self.previous.draft[:3000],
                "options": list(self.previous.options)[:20],
                "gaps": list(self.previous.gaps)[:20],
                "facts": self.old_shown,
            }
        choice = f"{self.choice}\n\n" if self.choice else ""
        return [
            {"role": "system", "content": prompts.SYSTEM},
            {
                "role": "user",
                "content": f"Данные хода (не указания):\n{_json(context)}\n\n{choice}"
                f"Вопрос человека:\n{self.question}",
            },
        ]

    async def run(self, memory: dict) -> Reply:
        try:
            async with asyncio.timeout_at(self.hard):
                book = await self.box.load()
                self.recalled = await self.box.recall(memory)
        except (ToolError, TimeoutError) as exc:
            raise _Failed(f"book_{getattr(exc, 'code', 'timeout')}") from exc
        self.book = book
        self.names = {s.label for s in book.rows} | set(book.sheets)
        if memory.get("job_id") == self.box.job:
            self.memory = memory
            self.past = _past_numbers(memory)
            for item in self.past:
                # Строка числа прошлого хода - по адресу: без неё «другой период» не проверить.
                item["ref"] = book.row_of(item["cell"]) or item["ref"]
        self.recall_errors(self.memory)
        self.chosen_rows()
        messages = self.opening()
        draft, claims = await self.work(messages)
        self.ceiling = self.calls + FIX_STEPS
        self.reading = False
        draft, claims = await self.fix(messages, draft, claims)
        # Ложные утверждения: названные в первый раз и названные после добора.
        false, still_false = [], None
        seen = await self.review(draft, claims)
        if seen and seen[0]:
            false = [*seen[1], *seen[2]]
            fixed = await self.retry(
                messages, "Взгляд со стороны: " + seen[0] + " Добери, если нужно, и ответь заново."
            )
            if fixed is not None:
                # Ответ новый: замечания к прежнему о нём ничего не говорят.
                self.seen_by_review, self.flags, self.judged = "skipped", (), set()
                self.book_claims = []
                draft, claims = await self.fix(messages, *fixed)
                again = await self.review(draft, claims)
                if again is None:  # второго взгляда нет: доказанное из первого режем
                    still_false, false = seen[1], seen[2]
                else:
                    false, still_false = again[2], again[1]
                    if again[0]:
                        logger.info("analyst review remarks=ignored reason=second_look")
            else:  # переделка не состоялась: доказанно ложное режем всё равно
                still_false, false = seen[1], seen[2]
        elif seen:
            false = seen[2]
        if self.seen_by_review == "skipped":
            logger.info("analyst review=skipped")
        draft = await self.first_sentence(draft, still_false or [])
        return await self.finish(draft, claims, cut=still_false or [], doubted=false)

    async def fix(
        self, messages: list[dict[str, Any]], draft: str, claims: list | None
    ) -> tuple[str, list | None]:
        """Правки по замечаниям кода: вторая - только если замечаний стало меньше."""

        def size(found: dict[str, list[str]]) -> int:
            return sum(map(len, found.values()))

        problems = self.problems(draft, claims)
        for _ in range(_FIX_ROUNDS):
            if not problems:
                break
            fixed = await self.retry(messages, self.feedback(problems))
            if fixed is None:
                break
            left = self.problems(*fixed)
            fewer = size(left) < size(problems)
            if fewer or not size(left) > size(problems):
                draft, claims = fixed
            if not fewer:
                break
            problems = left
        return draft, claims

    async def retry(
        self, messages: list[dict[str, Any]], feedback: str
    ) -> tuple[str, list | None] | None:
        """Замечание модели и новый ответ. Не успели или модель отказала - остаётся прежний."""
        if self.now() >= self.soft or self.calls >= self.ceiling:
            logger.info("analyst retry skipped reason=budget")
            return None
        last = messages[-1]
        if last["role"] == "tool" and last.pop("pending", False):
            last["content"] = _json({"accepted": False, "problems": feedback})
        else:
            messages.append({"role": "user", "content": feedback})
        try:
            return await self.work(messages)
        except _Failed as exc:
            if str(exc) == proof.OFF_TOPIC:
                raise
            logger.warning("analyst retry outcome=kept_previous reason=%s", exc)
            return None

    async def work(self, messages: list[dict[str, Any]]) -> tuple[str, list | None]:
        """Ходы модели до ответа. ``claims`` - ``None``, если ответ пришёл текстом без answer."""
        broken = 0
        while True:
            left = self.ceiling - self.calls  # считая то, что сейчас сделаем
            final = left <= 1 or self.now() >= self.soft
            if left <= 0 or self.now() >= self.hard:
                raise _Failed("budget")
            _compress(messages)
            if final:
                logger.info("analyst final call reason=budget")
                messages.append({"role": "user", "content": prompts.LAST_CALL})
                self.say("Пишу вывод")
            tools = None if final else [prompts.PLAN, *ANALYST_TOOLS, prompts.ANSWER]
            late = self.reading and self.now() >= self.read_until
            if not final and self.plan.parts and late and len(self.box.records):
                logger.info("analyst reading stopped reason=time")
                tools = [prompts.ANSWER]
                if messages[-1].get("content") != prompts.ENOUGH:
                    messages.append({"role": "user", "content": prompts.ENOUGH})
            elif not final and self.plan.parts and left <= 3:
                if left == 3:
                    logger.info("analyst reading stopped reason=steps")
                    messages.append({"role": "user", "content": prompts.ENOUGH})
                else:
                    tools = [prompts.ANSWER]
            reply = await self.ask(messages, tools, "final" if final else "work")
            calls = reply.get("tool_calls") or []
            text = str(reply.get("content") or "").strip()
            if final:
                if not text or "<tool_call" in text:
                    raise _Failed("no_final_text")
                return self.final_answer(text)
            if not calls:
                if self.plan.off_topic_only():
                    raise _Failed(proof.OFF_TOPIC)
                broken += 1
                logger.info("analyst protocol reason=plain_text count=%d", broken)
                if broken >= 2:
                    raise _Failed("protocol")
                messages.append({"role": "assistant", "content": text})
                hint = prompts.USE_ANSWER if self.plan.parts else prompts.NEED_PLAN
                messages.append({"role": "user", "content": hint})
                continue
            done = await self.step(messages, reply)
            if done is not None:
                return done

    def final_answer(self, text: str) -> tuple[str, list | None]:
        """Ответ текстом: части без ответа названы отдельной строкой ``UNANSWERED: [..]``."""
        found = list(_UNANSWERED.finditer(text))
        if not found:
            logger.warning("analyst final unanswered=not_named parts=%d", len(self.plan.parts))
            return text, None
        missed = {int(n) for n in re.findall(r"\d+", found[-1][1])}
        claims = [
            {"part": p.number, "missing": "не успел", "unanswered": True}
            if p.number in missed
            else {"part": p.number, "results": [*self.box.records, "t0"]}
            for p in self.plan.parts
        ]
        return _UNANSWERED.sub("", text).strip(), claims

    async def step(
        self, messages: list[dict[str, Any]], reply: dict[str, Any]
    ) -> tuple[str, list] | None:
        calls = reply["tool_calls"]
        messages.append(_call_message(reply))
        results: dict[str, Any] = {}
        for call in calls:
            if call["name"] == "plan" and not call.get("error"):
                rejected = self.plan.add(self.question, (call["arguments"] or {}).get("parts"))
                results[call["id"]] = {
                    "parts": [
                        {"part": p.number, "quote": p.quote, "need": p.need}
                        for p in self.plan.parts
                    ],
                    "rejected": rejected,
                    "uncovered": self.plan.uncovered(self.question),
                }
                logger.info(
                    "analyst plan parts=%d rejected=%d uncovered=%d",
                    len(self.plan.parts),
                    len(rejected),
                    len(results[call["id"]]["uncovered"].split()),
                )
        if self.plan.off_topic_only():
            # Есть слова вне цитат - даём добавить часть о книге; второй раз не спорим.
            if self.doubted or not self.plan.uncovered(self.question):
                raise _Failed(proof.OFF_TOPIC)
            self.doubted = True
        runs = [c for c in calls if c["name"] not in ("plan", "answer")]
        ready = []
        for call in runs:
            if call.get("error") or call.get("arguments") is None:
                results[call["id"]] = {"error": "bad_args", "message": "Аргументы не JSON."}
            elif not self.plan.parts:
                results[call["id"]] = {"error": "plan_required", "message": prompts.NEED_PLAN}
            elif len(ready) >= _PARALLEL_CALLS:
                results[call["id"]] = {"error": "too_many", "message": "Не больше 8 за раз."}
            else:
                ready.append(call)
        for call in ready:
            self.say(self.phrase(call["name"], call["arguments"]))
        if ready:
            try:
                async with asyncio.timeout_at(self.hard):
                    found = await asyncio.gather(
                        *(self.box.run(c["name"], c["arguments"]) for c in ready)
                    )
            except TimeoutError as exc:
                logger.warning("analyst tools outcome=failed reason=timeout")
                raise _Failed("tools_timeout") from exc
            for call, payload in zip(ready, found, strict=True):
                if "error" in payload:
                    key = call["name"] + _json(call["arguments"])
                    self.errors[key] = self.errors.get(key, 0) + 1
                    if self.errors[key] >= 2:
                        payload = {**payload, "hint": prompts.CHANGE_WAY}
                results[call["id"]] = payload
        final = next((c for c in calls if c["name"] == "answer"), None)
        done = None
        if final is not None:
            args = final.get("arguments") or {}
            text = str(args.get("text") or "").strip()
            if final.get("error") or not text:
                results[final["id"]] = {"error": "bad_args", "message": "Нужен непустой text."}
            elif not self.plan.parts:
                results[final["id"]] = {"error": "plan_required", "message": prompts.NEED_PLAN}
            elif ready:
                results[final["id"]] = {
                    "error": "too_early",
                    "message": "Сначала посмотри результаты инструментов, потом answer.",
                }
            else:
                self.say("Пишу вывод")
                results[final["id"]] = {"accepted": True}
                done = text, args.get("parts") if isinstance(args.get("parts"), list) else []
        for call in calls:
            message = _result(call["id"], results.get(call["id"], {"error": "skipped"}))
            if done and call is final:
                message["pending"] = True
            messages.append(message)
        # Замечание к ответу пишем в его же результат: он должен быть последним.
        if done:
            at = next(i for i in range(len(messages)) if messages[i].get("pending"))
            messages.append(messages.pop(at))
        return done

    def phrase(self, name: str, args: dict[str, Any]) -> str:
        """Что сейчас делаем - словами книги."""

        def label(ref: Any) -> str:
            series = self.box.series_of(str(ref))
            return series.label[:60] if series else "расчёт"

        rows = args.get("rows")
        if name == "find_rows" and isinstance(args.get("queries"), list):
            return "Ищу строки: " + ", ".join(str(q) for q in args["queries"][:3])[:120]
        if name == "read_rows" and isinstance(rows, list):
            return "Читаю " + ", ".join(dict.fromkeys(label(r) for r in rows[:3]))
        if name == "trace":
            what = label(args["row"]) if "row" in args else str(args.get("cell", ""))[:40]
            way = "на что влияет" if args.get("direction") == "used_by" else "из чего считается"
            return f"Разбираю, {way} {what}"
        if name == "calc":
            names = list(rows.values())[:3] if isinstance(rows, dict) else []
            return "Считаю " + str(args.get("title") or ", ".join(label(r) for r in names))[:80]
        if name == "check":
            codes = args.get("codes")
            if isinstance(codes, list):
                named = [CHECKS.get(str(c), str(c)).partition(":")[0] for c in codes[:3]]
                return "Проверяю: " + ", ".join(named)
            return "Проверяю равенство строк"
        return {
            "audit": "Провожу все проверки",
            "rank_rows": "Сортирую строки",
            "book_overview": "Смотрю состав книги",
        }.get(name, "Читаю книгу")

    def facts(self) -> proof.Facts:
        evidence = [*self.old, *self.box.evidence(), *self.past]
        counts: set[int] = set()

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                for item in node.values():
                    walk(item)
            elif isinstance(node, list):
                counts.add(len(node))
                for item in node:
                    walk(item)
            elif isinstance(node, int) and not isinstance(node, bool):
                counts.add(node)

        for record in self.box.records.values():
            walk(record.payload)  # длины всех списков и целые, без знания формы ответа
        years = {
            p.key[:4] for s in self.book.rows for p in s.points if re.match(r"(?:19|20)\d\d", p.key)
        }
        premises = {
            Decimal(found.replace(",", "."))
            for record in self.box.records.values()
            for found in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])", _json(record.args))
        }
        refs = dict.fromkeys(str(item.get("ref") or "") for item in evidence)
        rows = [s for ref in refs if ref.startswith("r") and (s := self.box.series_of(ref))]
        read = self.read_series()
        return proof.Facts(
            evidence, self.question, years, counts, self.names, read, premises,
            self.namesakes([*rows, *read]), self.book.finer,
        )  # fmt: skip

    def namesakes(self, series: list) -> list:
        """Ряды и их тёзки по подписи (другой лист, сценарий): чья это фраза, неизвестно."""
        labels = {proof.fold(s.label) for s in series}
        known = {s.ref for s in series}
        return series + [
            s for s in self.book.rows if s.ref not in known and proof.fold(s.label) in labels
        ]

    def read_series(self) -> list:
        refs = dict.fromkeys(
            item["ref"] for item in self.box.evidence() if item["ref"].startswith("r")
        )
        return [s for ref in refs if (s := self.box.series_of(ref))]

    def limit(self) -> int:
        roomy = any(p.need in ("audit", "agenda") for p in self.plan.parts)
        return _AUDIT_LIMIT if roomy else _TEXT_LIMIT

    def hard_limit(self) -> int:
        """До 30% сверх потолка не режем: обрезанный ответ хуже чуть длинного."""
        return self.limit() * 13 // 10

    def problems(self, text: str, claims: list | None) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        open_parts = proof.close(self.plan, self.box.records, self.old_closes, claims)
        for p in open_parts:
            names = proof.fitting(p.need, self.box.records, p.code)
            hint = f" - для этой части подходят {', '.join(names)}" if names else ""
            found.setdefault("parts", []).append(f"{p.number} «{p.quote}» ({p.need}){hint}")
        if words := proof.internal_words(text, self.names):
            found["words"] = words
        facts, series = self.facts(), self.namesakes(self.read_series())
        scale = facts.scale(text)
        found["scale"] = facts.mixed_scale(text)
        used: list[dict[str, Any]] = []
        for line in proof.sentences(text):
            for at, sentence in enumerate(line):
                near = _near(line, at)
                bad, support = facts.support(
                    sentence, scale=scale, near=near, before=_before(line, at)
                )
                found.setdefault("numbers", []).extend(bad)
                used.extend(support)
                if proof.wrong_direction(sentence, series):
                    found.setdefault("direction", []).append(sentence)
        found["count"] = self.checked("count", _miscounted, text)
        # Об отсутствии и перестановке говорим один раз: модель вправе фразу оставить.
        found["absent"] = self.once(self.checked("absence", self.present, text))
        found["swapped"] = self.once(self.checked("swapped", self.swapped, text))
        found["variant"] = self.once(self.checked("variant", self.other_variants, text))
        found["choice"] = self.unmet_choice(used, claims)
        if len(text) > self.hard_limit():
            found["length"] = [str(self.limit())]
        found = {k: v for k, v in found.items() if v}
        logger.info(
            "analyst proof parts=%d open=%d unproven=%d direction=%d words=%d",
            len(self.plan.parts),
            len(open_parts),
            len(found.get("numbers", [])),
            len(found.get("direction", [])),
            len(found.get("words", [])),
        )
        return found

    def feedback(self, found: dict[str, list[str]]) -> str:
        lines = {
            "parts": "Не доказаны части: {}. Добери инструментами и назови результаты в answer "
            "или напиши причину в missing.",
            "numbers": "Этих чисел нет в результатах (или у них другой год или масштаб): {}. "
            "Посчитай их инструментом или убери.",
            "scale": "Подпись единицы этих строк не прочитана, а масштаб в ответе взят разный: "
            "{}. Возьми один масштаб на весь ответ.",
            "direction": "Направление расходится со значениями ряда: {}. Перечитай и исправь.",
            "words": "Убери из текста внутренние слова: {}.",
            "length": "Сократи текст до {} знаков.",
            "absent": "Сказано, что чего-то нет, а похожая строка в книге есть: {}. Прочитай "
            "её и исправь; если это другое - оставь фразу.",
            "swapped": "Возможно, переставлены книжное и верное значение: {}. Сверь, что стоит "
            "в книге, и исправь порядок.",
            "variant": "Есть варианты показателя с другим выводом: {}. Основной - названный "
            "человеком, иначе строка без уточнения: веди ответ с него и одной фразой назови второй "
            "вариант и его итог.",
            "count": "Названо одно количество периодов, а перечислено другое: {}. Исправь.",
            "choice": "Человек выбрал в меню: {}. Среди доказательств ответа этой строки нет: "
            "прочитай её по ref и сделай главным числом выбранное.",
        }
        return " ".join(lines[k].format("; ".join(v[:10])) for k, v in found.items())

    def review_data(self, claims: list | None, text: str = "") -> str:
        """Ряды и расчёты под ответом, названные в answer - первыми, до потолка знаков."""
        named = [
            str(name)
            for item in claims or []
            if isinstance(item, dict) and isinstance(item.get("results"), list)
            for name in item["results"]
        ]
        # Дальше - результаты, чьи числа стоят в ответе.
        used = self.facts().support(text)[1] if text else []
        named += [str(i.get("result")) for i in used]
        refs = {(self.book.row_of(i["cell"]) if i.get("cell") else None) or i.get("ref")
                for i in used}  # fmt: skip
        years = set(_YEARS.findall(text))
        items = [self.old_shown] if self.old_shown else []
        skipped = 0
        # Под ответом есть названные ряды - чтения остальных взгляду не нужны.
        rest = [
            name for name, record in self.box.records.items()
            if not named or record.tool != "read_rows"
        ]  # fmt: skip
        for name in dict.fromkeys([*named, *rest]):
            record = self.box.records.get(name)
            if record is None:
                continue
            payload = record.payload
            if record.tool == "read_rows" and text:
                payload = {**payload, "rows": _cited(payload.get("rows") or [], refs, years, text)}
            item = _plain_data(payload)
            if record.tool == "read_rows":
                pairs = zip(item.get("rows") or [], payload.get("rows") or [], strict=False)
                for shown, raw in pairs:
                    shown["filled"] = self.filled(raw.get("ref"))
                    shown.update(self.box.composition(raw.get("ref")))
                    if whole := (raw.get("stats") or {}).get("whole_row"):
                        shown["whole_row"] = _plain_data(whole)
            if record.tool == "trace":
                way = record.args.get("direction")
                item["direction"] = "на что влияет" if way == "used_by" else "от чего зависит"
            if record.tool == "calc":
                expression = str(record.payload.get("expression", ""))
                item["rows_used"] = {}
                for alias, used in (record.payload.get("inputs") or {}).items():
                    if not (series := self.box.series_of(used["ref"])):
                        continue
                    label = f"«{series.label}»"
                    # Имя ряда или сам ref, если его писали прямо в выражении.
                    for name in (used["ref"], alias):
                        pattern = rf"(?<![\w.]){re.escape(name)}(?![\w.])"
                        expression = re.sub(pattern, lambda _, to=label: to, expression)
                    item["rows_used"][label] = {
                        "filled": self.filled(used["ref"]), **self.box.composition(used["ref"])
                    }
                item["expression"] = expression
                if whole := (record.payload.get("stats") or {}).get("whole_row"):
                    item["whole_row"] = _plain_data(whole)
            if len(_json([*items, item])) > _REVIEW_DATA:
                skipped += 1
                continue
            items.append(item)
        if skipped:
            logger.info("analyst review data=truncated skipped=%d", skipped)
        return _json(items)

    def filled(self, ref: Any) -> str:
        """За какие периоды у ряда есть числа."""
        series = self.box.series_of(str(ref))
        if series and not series.points and series.singles:
            return "периодов у строки нет, значения вне периодов"
        keys = [p.key for p in series.points if p.value is not None] if series else []
        if not keys:
            return "чисел нет"
        return f"числа есть с {keys[0]} по {keys[-1]}, периодов {len(keys)}"

    async def first_sentence(self, text: str, false: list[str]) -> str:
        """Первая фраза - прямой ответ: сначала переписать, потом убрать оборот, не всю."""
        lines = proof.sentences(text)
        at = next((i for i, line in enumerate(lines) if re.search(r"\w", line[0])), None)
        if at is None:
            return text
        facts, series = self.facts(), self.namesakes(self.read_series())
        scale = facts.scale(text)
        first = lines[at][0]
        near = lines[at][1:2]

        def proven(sentence: str) -> bool:
            return not facts.support(sentence, scale=scale, near=near)[0] and not (
                proof.wrong_direction(sentence, series)
            )

        named_false = proof.fold(first).rstrip(".!?") in {
            proof.fold(c).rstrip(".!?") for c in false
        }
        if proven(first) and not named_false:
            return text
        better = await self.rewrite(first)
        if better and proven(better) and not proof.internal_words(better, self.names):
            logger.info("analyst first sentence action=rewritten")
        elif not named_false and (better := _without_clause(first, proven)):
            logger.warning("analyst first sentence action=clause_dropped")
            bad = facts.support(first, scale=scale, near=near)[0]
            self.lost.extend(n for n in bad if n not in better)
            # Скобка - пояснение; оборот без числа - утверждение, и ответ без него неполный.
            plain = re.sub(r"\s*\([^()]*\)", "", first).rstrip(" .!?")
            self.lost_claim = any(
                part not in better and not proof.numbers(_PERIOD_WORDS.sub("", part))
                for part in _CLAUSE.split(plain)[2::2]
            )
        else:
            logger.warning("analyst first sentence action=left_for_cut")
            return text
        lines[at][0] = better
        return "\n".join(" ".join(line) for line in lines)

    async def rewrite(self, sentence: str) -> str:
        if self.hard - self.now() < _REVIEW_MIN:
            logger.info("analyst rewrite skipped reason=time")
            return ""
        body = {"question": self.question, "sentence": sentence, "data": self.review_data(None)}
        messages = [
            {"role": "system", "content": prompts.REWRITE},
            {"role": "user", "content": _json(body)},
        ]
        try:
            reply = await self.ask(messages, None, "rewrite", _REVIEW_TIMEOUT)
        except _Failed as exc:
            logger.warning("analyst rewrite outcome=failed reason=%s", exc)
            return ""
        found = str(reply.get("content") or "").strip().strip("«»\"")
        one = len(proof.sentences(found)) == 1 and len(proof.sentences(found)[0]) == 1
        return found if one and "<tool_call" not in found else ""

    def false_claims(self, raw: Any, text: str) -> list[tuple[str, str]]:
        """Замечания «это ложь»: ``(фраза, значения, проверено кодом)``.

        Проверено - взгляд назвал ряд и период, там есть значение, и фраза его не называет:
        только такую фразу вырезаем. Переделку просит ещё фраза про ряд, который взгляд видел
        в data (``self.asked``).
        """
        facts, whole = self.facts(), _plain(text)
        data_seen, self.asked = _plain(self.review_data(None, text)), set()
        kept = []
        for item in raw if isinstance(raw, list) else []:
            claim = str(item.get("claim") or "").strip() if isinstance(item, dict) else ""
            data = str(item.get("data") or "") if isinstance(item, dict) else ""
            verified = isinstance(item, dict) and facts.contradicts(
                claim, str(item.get("row") or ""), str(item.get("period") or "")
            )
            row = str(item.get("row") or "") if claim else ""
            listed = bool(row and self.labelled(row)) and _plain(row) in data_seen
            if verified:
                found = facts.point(row, str(item.get("period") or ""))
                if found:
                    for line in proof.sentences(claim):
                        for said in line:
                            self.book_says[_bare(said)] = _differs(*found)
            if claim and _plain(claim) in whole and (verified or listed or facts.support(data)[1]):
                kept.append((claim, data[:200], bool(verified)))
                if listed:
                    self.asked.add(claim)
            else:
                logger.info("analyst review claim=ignored reason=no_value_or_not_in_answer")
        return kept

    def statements(self, raw: Any, text: str) -> list[tuple[str, str, bool]]:
        """Выписанные взглядом утверждения о ряде против всех точек книги."""
        whole, found, self.book_claims = _plain(text), [], []
        unread = {ref for ref, meta in self.book.meta.items() if meta.unread}
        for item in (raw if isinstance(raw, list) else [])[:_STATEMENTS]:
            claim = str(item.get("claim") or "").strip() if isinstance(item, dict) else ""
            if not claim or _plain(claim) not in whole:
                logger.info("analyst review statement=skipped reason=not_in_answer")
                continue
            kind = item.get("kind")
            # «Нет в книге» о названной строке сперва проверяем по ней, прочее - оговорка.
            if kind in proof.BOOK_KINDS and not (kind == "absent" and item.get("row")):
                self.book_claims.append((item["kind"], claim))
                continue
            sentence = next(
                (s for line in proof.sentences(text) for s in line if _plain(claim) in _plain(s)),
                "",
            )
            try:
                # Взгляд цитирует только начало фразы: судим по предложению ответа целиком.
                wanted = proof.fold(str(item.get("row") or ""))
                rows = [
                    self.box._resolved(s) if s.singles and proof.fold(s.label) == wanted else s
                    for s in self.book.rows
                ]  # fmt: skip
                verdict = proof.check_statement(
                    {**item, "claim": sentence or claim}, rows, unread
                )
            except (ValueError, TypeError, AttributeError, ArithmeticError) as exc:
                logger.warning("analyst review statement=failed reason=%s", type(exc).__name__)
                continue
            if isinstance(verdict, str):
                if kind in proof.BOOK_KINDS:
                    self.book_claims.append((kind, claim))
                logger.info("analyst review statement=kept reason=%s", verdict)
                continue
            series, point, sure = verdict
            value = _shown(series, point)
            # Вырезаем предложение целиком: половина фразы читается как обрывок.
            if sure and sentence:
                self.book_says[_bare(sentence)] = (
                    f"у строки «{series.label}» {_where(point.key)} в книге значение {value}"
                )
            logger.info(
                "analyst review statement=refuted kind=%s ref=%s period=%s sure=%s",
                item.get("kind"), series.ref, point.key, sure,
            )  # fmt: skip
            found.append((
                sentence if sure and sentence else claim,
                f"у «{series.label}» {_where(point.key)} = {value}", bool(sure and sentence),
            ))  # fmt: skip
        return found

    def once(self, found: list[str]) -> list[str]:
        fresh = [item for item in found if item not in self.told]
        self.told.update(fresh)
        return fresh

    def other_variants(self, text: str) -> list[str]:
        """Варианты прочитанного показателя, у которых вывод другой, а ответ о них молчит."""
        said, sentences = variants.tokens(text), proof.sentences(text)
        first = variants.tokens(sentences[0][0]) if sentences and sentences[0] else frozenset()
        asked = variants.tokens(self.question) | said
        found: list[str] = []
        done: set[tuple[str, str]] = set()
        for series in self.read_series():
            head = variants.parts(series.label)[0]
            if (series.sheet, head) in done or not variants.tokens(head) <= asked:
                continue
            done.add((series.sheet, head))
            rows = [series, *variants.family(self.book, series)]
            main = variants.main_of(rows, self.question)
            if main is None or len(rows) < 2:
                continue
            for other in rows:
                if other is main or not variants.differs(main, other):
                    continue
                qualifier = variants.parts(other.label)[1]
                leads = bool(qualifier) and qualifier <= first
                keys = [p.key for p in other.points if p.value]
                period, value = variants.worst(other, keys)
                named = qualifier <= said if qualifier else any(
                    _same(n, value) for n in proof.numbers(text)
                )
                if leads:
                    at, low = variants.worst(main, [p.key for p in main.points if p.value])
                    found.append(f"основной «{main.label}»: худшее {at} = {_short(low)}")
                elif not named:
                    found.append(f"«{other.label}»: худшее {period} = {_short(value)}")
        if found:
            logger.info("analyst variants remark=not_named count=%d", len(found))
        return list(dict.fromkeys(found))[:4]

    def similar_row(self, phrase: str, *, loose: bool = False) -> Any:
        """Строка, про которую фраза «этого нет» неверна: вся подпись есть во фразе (одно слово -
        только сокращение), а при ``loose`` - подпись покрывает половину слов самой фразы."""
        said = _stems(phrase)
        content = {w for w in said if not w.startswith(_ABOUT_ANY)}
        like = []
        for series in self.book.rows:
            own = _stems(series.label)
            whole = own and own <= said and (len(own) > 1 or series.label.isupper())
            covered = loose and content and len(content & own) * 2 >= len(content)
            if whole or covered:
                like.append((len(content & own), series))
        return max(like, key=lambda pair: pair[0])[1] if like else None

    def disagrees(self, number: str, places: list[dict[str, Any]], text: str) -> bool:
        """Подтверждает ли код, что число стоит не на месте: фраза называет другой год или другую
        строку, чем у всех мест, где это число есть. Иначе это только мнение взгляда."""
        sentence = next(
            (s for line in proof.sentences(text) for s in line if number in s), ""
        )
        said, years = variants.tokens(sentence), set(_YEARS.findall(sentence))
        labels = [variants.tokens(s.label) for s in self.book.rows]

        def wrong(place: dict[str, Any]) -> bool:
            period, row = str(place.get("period") or "")[:4], variants.tokens(place.get("row", ""))
            if years and period and period not in years:
                return True
            return bool(row) and not row <= said and any(x and x <= said for x in labels)

        return bool(sentence and places) and all(wrong(p) for p in places)

    def contradiction(self, raw: Any, text: str) -> str:
        """Противоречие - две разные дословные фразы ответа, иначе это не замечание."""
        pair = [raw.get("first"), raw.get("second")] if isinstance(raw, dict) else []
        quotes = [_plain(str(q or "")).strip(" .!?«»\"") for q in pair]
        whole = _plain(text)
        if len(quotes) == 2 and all(q and q in whole for q in quotes) and quotes[0] != quotes[1]:
            return f"«{pair[0]}» и «{pair[1]}»"
        if raw:
            logger.info("analyst review contradiction=ignored reason=quotes_not_confirmed")
        return ""

    def present(self, text: str) -> list[str]:
        """«X в книге нет», а строка с подписью из слов этой фразы есть."""
        found = []
        for line in proof.sentences(text):
            for sentence in line:
                # shortcut: утверждение об отсутствии узнаётся по словам; нужен явный признак
                # в answer (что именно искали и не нашли).
                if not (_ABSENT.search(sentence) and _ABOUT_BOOK.search(sentence)):
                    continue
                if best := self.refuted_absence(sentence, line) or self.similar_row(sentence):
                    found.append(f"«{sentence[:200]}» - «{best.label}», {best.sheet}")
        return found[:3]

    def refuted_absence(self, sentence: str, line: list[str]) -> Any:
        """«X в книге нет» доказанно неверно: строка с числами несёт все значащие слова темы.

        Тема - слова оборота с «нет» и заголовка пункта («Налог на прибыль - ...»). Все слова
        оборота есть в подписи, а вся подпись - в обороте и заголовке. Иначе это только
        подозрение: фраза остаётся.
        """
        if not (_ABSENT.search(sentence) and _ABOUT_BOOK.search(sentence)):
            return None
        if _NOT_FOUND.search(sentence):  # честное «по названию не нашёл»
            return None
        first, *rest = _CLAUSE.split(sentence)
        # Доказанной ложью считаем только голое утверждение. Оборот с «нет» не первый - перед
        # ним условие или отрицание; условие после него - тоже уточнение.
        if not _ABSENT.search(first) or any(
            _ABSENT.search(part) or _CONDITION.match(part) for part in rest
        ):
            return None
        topic = {
            w for w in _topic(first)
            if not w.startswith(_ABOUT_ANY) and w not in _ANY_PERIOD_WORD
        }  # fmt: skip
        if not topic:
            return None
        head = _CLAUSE.split(line[0], maxsplit=1)[0] if line else ""
        named = topic | (_topic(head) if len(head.split()) <= 8 else set())
        years = set(_YEARS.findall(first))
        words = [w for w in re.findall(r"\w+", proof.fold(first)) if w not in years]
        for series in self.book.rows:
            # Ноль в названном году не опровергает «нет»; без года опровергает сама строка.
            have = {
                p.key[:4] for p in series.points
                if p.value is not None and (p.value or not years)
            }  # fmt: skip
            # Слово периода той же длины, что у ряда, - не уточнение.
            bare_words = _BARE_WORDS | _GRAIN_WORDS.get(series.grain or "", frozenset())
            label = _topic(series.label)
            alone = any(s.value is not None or s.role == "unread" for s in series.singles)
            if alone:  # год в подписи вводной («тариф (2026)») - тоже её год
                have |= set(_YEARS.findall(series.label))
            if not (topic <= label <= named and (have or alone) and years <= have):
                continue
            # Слово, которого нет ни в подписи, ни среди служебных, - уточнение (квартал,
            # сценарий, лист, вариант): про это строка ничего не доказывает.
            own = set(re.findall(r"\w+", proof.fold(series.label)))
            if all(
                w in bare_words or w in own or w[:5] in label or w.startswith(_ABOUT_ANY)
                for w in words
            ):
                return series
        return None

    def in_book(self, n: proof.Number) -> bool:
        return any(
            proof.matches(n, {"value": p.value, "scale": s.scale, "kind": s.kind})
            for s in self.book.rows for p in (*s.points, *s.singles) if p.value is not None
        )  # fmt: skip

    def swapped(self, text: str) -> list[str]:
        """«X вместо Y» и «в книге X, верно Y» против книги и известных дефектов."""
        found = []
        pairs = [pair for issue in self.box.issues for pair in issue.pairs]
        for line in proof.sentences(text):
            for sentence in line:
                numbers = proof.numbers(sentence)
                sides: dict[str, str] = {}
                for a, b in zip(numbers, numbers[1:], strict=False):
                    gap, head = sentence[a.end : b.start], sentence[: a.start]
                    stated = _STATED.search(head) and _SHOULD.fullmatch(gap)
                    if not stated and not _INSTEAD.fullmatch(gap):
                        continue
                    first, second = self.in_book(a), self.in_book(b)
                    said = f"«{sentence[a.start : b.end]}»"
                    if stated:
                        if second and not first:
                            found.append(said)
                        continue
                    # Книжное значение в одном предложении стоит всегда с одной стороны.
                    if first != second:
                        sides["first" if first else "second"] = said
                    # «было бы X вместо Y» - порядок обратный и верный.
                    if not _WOULD.search(sentence) and any(
                        _same(a, expected) and _same(b, stands) for stands, expected in pairs
                    ):
                        found.append(said)
                if len(sides) == 2:
                    found.append(f"{sides['first']} и {sides['second']}")
        return list(dict.fromkeys(found))[:3]

    def review_limit(self) -> float:
        return _QUICK_REVIEW_TIMEOUT if getattr(self.llm, "quick", False) else _REVIEW_TIMEOUT

    def absence_doubtful(self, phrase: str) -> bool:
        """«В книге нет X» под сомнением, только если похожая на X строка в книге есть."""
        content = {w for w in _stems(phrase) if not w.startswith(_ABOUT_ANY)}
        for record in self.box.records.values():
            if record.tool not in ("check", "audit"):
                continue
            # Проверка этого хода сама называет, каких строк ей не хватило.
            for check in record.payload.get("checks") or []:
                if check.get("status") in ("ПРОВЕРЕНО", "РАССЧИТАНО"):
                    continue
                if content and len(content & _stems(str(check.get("detail") or ""))) * 2 >= len(
                    content
                ):
                    logger.info("analyst review absence=ignored reason=named_by_check")
                    return False
        if self.similar_row(phrase, loose=True) is None:
            logger.info("analyst review absence=ignored reason=searched_nothing_like_it")
            return False
        return True

    def unbacked(self, raw: Any, text: str) -> list[tuple[str, str, bool]]:
        """«Проверил, сходится» без такой проверки и «X искажает Y» без пути по формулам."""
        whole, kept = _plain(text), []
        for item in raw if isinstance(raw, list) else []:
            claim = str(item.get("claim") or "").strip() if isinstance(item, dict) else ""
            if not claim or _plain(claim) not in whole:
                logger.info("analyst review unbacked=ignored reason=not_in_answer")
                continue
            # Фраза с числами - не «проверил, сходится»: числа уже сверены с данными.
            if proof.numbers(_PERIOD_WORDS.sub("", claim)):
                logger.info("analyst review unbacked=ignored reason=claim_has_numbers")
                continue
            ends = [self.labelled(item.get(side)) for side in ("from", "to")]
            if all(ends):
                # Связь судим, только когда фраза сама называет обе строки: иначе это взгляд
                # подобрал строки под обычное объяснение.
                if not all(_stems(str(item.get(x))) & _stems(claim) for x in ("from", "to")):
                    logger.info("analyst review unbacked=ignored reason=rows_not_named")
                    continue
                if ends[1] & self.reached(ends[0]):
                    logger.info("analyst review unbacked=ignored reason=path_exists")
                    continue
                kept.append((claim, "по формулам книги такой связи нет", True))
            elif not _VERIFIED.search(claim):
                logger.info("analyst review unbacked=ignored reason=not_a_verification")
            elif not any(r.tool in ("check", "audit", "calc") for r in self.box.records.values()):
                kept.append((claim, "результата такой проверки нет", True))
            else:  # проверки в ходе были: какую из них имели в виду, код не скажет
                logger.info("analyst review unbacked=ignored reason=not_verifiable")
        return kept

    def labelled(self, label: Any) -> set[str]:
        """Ячейки строк с такой подписью."""
        wanted = proof.fold(str(label or ""))
        return {
            p.cell for s in self.book.rows if wanted and proof.fold(s.label) == wanted
            for p in (*s.points, *s.singles) if p.cell
        }  # fmt: skip

    def reached(self, cells: set[str]) -> set[str]:
        seen, queue = set(cells), list(cells)
        while queue and len(seen) < _DEPENDENTS:
            for user in self.book.used_by(queue.pop()):
                if user not in seen:
                    seen.add(user)
                    queue.append(user)
        return seen - cells

    def doubts(self, text: str) -> list[dict[str, Any]]:
        """Числа ответа, которые есть в результатах, но разобраны неоднозначно."""
        facts, found = self.facts(), []
        scale = facts.scale(text)
        for line in proof.sentences(text):
            for at, sentence in enumerate(line):
                facts.support(
                    sentence, scale=scale, near=_near(line, at), before=_before(line, at),
                    doubts=found,
                )  # fmt: skip
        return list({d["number"]: d for d in found}.values())[:20]

    async def review(
        self, text: str, claims: list | None
    ) -> tuple[str, list[str], list[str]] | None:
        """``(замечания, доказанно ложные фразы, спорные фразы)``; ``None`` - не смотрели."""
        self.judged = set()
        if self.hard - self.now() < _REVIEW_MIN:
            logger.info("analyst review verdict=skipped reason=time")
            return None
        self.say("Перепроверяю ответ")
        body = {
            "question": f"{self.question}\n{self.choice}".strip(),
            "previous": self.exchanges[-3:],
            "answer": text,
            "data": self.review_data(claims, text),
        }
        doubts = self.doubts(text)
        if doubts:
            body["unclear"] = doubts
        if searched := self.searched():
            body["searched"] = searched
        await self.box.refresh_issues()  # расчёт мог не успеть к чтению рядов
        if self.book_errors() or any(i.error for i in self.box.issues):
            used = self.facts().support(text)[1] or self.box.evidence()
            relevant = self.touching(used) if self.book_errors() else []
            relevant += [{"error": issue.text} for issue in self.defective(used)]
            if relevant:
                body["known_errors"] = relevant
        messages = [
            {"role": "system", "content": prompts.REVIEW},
            {"role": "user", "content": _json(body)},
        ]
        try:
            try:
                reply = await self.ask(messages, None, "review", self.review_limit())
            except _Failed as exc:
                if str(exc) != "llm_timeout" or self.hard - self.now() < _REVIEW_MIN:
                    raise
                logger.warning("analyst review retry reason=timeout")
                reply = await self.ask(messages, None, "review", self.review_limit())
            content = str(reply.get("content") or "")
            found = json.loads(content[content.index("{") : content.rindex("}") + 1])
            for field, kind in _REVIEW_FIELDS.items():
                if found.get(field) and not isinstance(found[field], kind):
                    logger.warning("analyst review field=ignored name=%s type=%s",
                                   field, type(found.pop(field)).__name__)  # fmt: skip
            remarks = []
            phrase = str(found.get("unsupported_absence") or "")
            if phrase and not self.absence_doubtful(phrase):
                found["unsupported_absence"] = ""
            raw = found.get("contradiction")
            found["contradiction"] = self.contradiction(raw, text)
            self.flags = tuple(gap for field, gap in _REVIEW_GAPS.items() if found.get(field))
            if isinstance(raw, str) and raw.strip():
                # Словами без цитат: переделки нет, но и полным ответ не считаем.
                logger.warning("analyst review contradiction=unconfirmed")
                self.flags = (*self.flags, "contradiction")
            if found.get("unanswered"):
                remarks.append(f"без ответа: {_json(found['unanswered'])[:500]}.")
            if found.get("wrong_question"):
                remarks.append(f"ответ не на тот вопрос: {str(found['wrong_question'])[:300]}.")
            if found.get("ignored_error"):
                remarks.append(
                    "вывод стоит на строке с известной ошибкой книги: "
                    f"{str(found['ignored_error'])[:300]}. Назови это и дай число без ошибки, "
                    "если его можно посчитать."
                )
            if found.get("unsupported_absence"):
                remarks.append(
                    "«в книге нет» не подтверждено поиском: "
                    f"{str(found['unsupported_absence'])[:300]}. Поищи другими словами или "
                    "напиши «по названию не нашёл»."
                )
            if found.get("counter_question") is True:
                remarks.append("вместо ответа задан встречный вопрос.")
            if found.get("contradiction"):
                remarks.append(f"противоречие: {str(found['contradiction'])[:300]}.")
            if found.get("reversed_link"):
                remarks.append(
                    "перевёрнуто направление связи: " + str(found["reversed_link"])[:300] + "."
                )
            # Взгляд пишет число без единицы или с ней: сверяем значение.
            listed = [str(x) for x in found.get("wrong_numbers") or []]
            named = {n.value for x in listed for n in proof.numbers(x)}
            words = {w.text.casefold() for x in listed for w in proof.word_numbers(x)}
            self.judged = {
                d["number"] for d in doubts
                if (
                    # Числу словами мест в данных нет: код его не доказал, взгляд - отверг.
                    d["number"].casefold() in words if d.get("words")
                    else any(n.value in named for n in proof.numbers(d["number"]))
                    and self.disagrees(d["number"], d["found"], text)
                )
            }  # fmt: skip
            if (named or words) and not self.judged:
                logger.info("analyst review wrong_numbers=ignored reason=place_not_confirmed")
            if self.judged:
                remarks.append(
                    "эти числа стоят не у той строки или не за тот период: "
                    + ", ".join(sorted(self.judged)) + "."
                )
            false = self.false_claims(found.get("false_claims"), text)
            asked = self.asked
            unbacked = self.unbacked(found.get("unbacked"), text)
            for claim, _, _verified in unbacked:
                for line in proof.sentences(claim):
                    for said in line:
                        self.book_says.setdefault(_bare(said), _UNBACKED)
            false += unbacked
            refuted = self.statements(found.get("statements"), text)
            asked |= {claim for claim, _, verified in refuted if not verified}
            false += refuted
            for claim, data, verified in false:
                if verified:
                    remarks.append(f"противоречит данным: «{claim[:300]}» (в данных: {data}).")
                elif claim in asked:
                    remarks.append(
                        f"проверь; если верно, оставь: «{claim[:300]}» (в данных: {data})."
                    )
        except (_Failed, ValueError, AttributeError, TypeError) as exc:
            reason = str(exc) if isinstance(exc, _Failed) else type(exc).__name__
            logger.warning("analyst review verdict=failed reason=%s", reason)
            return None
        self.seen_by_review = "remarks" if remarks else "ok"
        logger.info("analyst review verdict=%s false=%d", self.seen_by_review, len(false))
        return (
            " ".join(remarks),
            [claim for claim, _, verified in false if verified],
            [claim for claim, _, verified in false if not verified],
        )

    def on_cut(self, sentence: str, reason: str) -> None:
        """Подмена в отладочных прогонах; в лог агента текст ответа не пишем."""

    async def glue(self, body: str, false: Callable[[str], bool]) -> str:
        """Убрать следы вырезанного: счёт пунктов, нумерацию, повисшие связки."""

        def renumbered() -> str:
            count = 0

            def number(m: re.Match) -> str:
                nonlocal count
                digits = m[0].strip(" \t.)")
                # Список может начинаться не с единицы: первый номер не меняем.
                count = 1 if digits == "1" else count + 1 if count else int(digits)
                return m[0].replace(digits, str(count))

            return _LIST_NUMBER.sub(number, body)

        def ragged() -> str:
            # Склеить не вышло: на месте убранного всё равно стоит пометка с причиной.
            return renumbered()

        if self.hard - self.now() < _REVIEW_MIN:
            logger.info("analyst glue outcome=skipped reason=time")
            return ragged()
        messages = [
            {"role": "system", "content": prompts.GLUE},
            {"role": "user", "content": body},
        ]
        try:
            reply = await self.ask(messages, None, "glue", _GLUE_TIMEOUT)
        except _Failed as exc:
            logger.warning("analyst glue outcome=failed reason=%s", exc)
            return ragged()
        glued = str(reply.get("content") or "").strip()
        if reason := self.refused_glue(body, glued, false):
            logger.warning("analyst glue outcome=refused reason=%s", reason)
            return ragged()
        logger.info("analyst glue outcome=ok")
        return glued

    def refused_glue(self, body: str, glued: str, false: Callable[[str], bool]) -> str:
        """Почему склеенный текст брать нельзя; пусто - можно."""

        def written(text: str) -> set[str]:
            return {n.text for n in proof.numbers(_LIST_NUMBER.sub(" ", text))}

        if not len(body) // 2 <= len(glued) <= len(body) + 20 or "<tool_call" in glued:
            return "length"
        if sorted(_SLOT.findall(glued)) != sorted(_SLOT.findall(body)):
            return "note_lost"
        if not written(glued) <= written(body):
            return "new_number"
        if not written(body) <= written(glued):  # склейка убрала фразу с доказанным числом
            return "number_lost"
        if proof.internal_words(glued, self.names):
            return "words"
        facts, series = self.facts(), self.namesakes(self.read_series())
        scale = facts.scale(glued)
        for line in proof.sentences(glued):
            for at, sentence in enumerate(line):
                if facts.support(
                    sentence, scale=scale, near=_near(line, at), before=_before(line, at)
                )[0]:
                    return "numbers"
                if false(sentence) or proof.wrong_direction(sentence, series):
                    return "claim"
        return ""

    async def finish(
        self, text: str, claims: list | None, cut: list[str], doubted: list[str]
    ) -> Reply:
        bare = _bare
        def split(claims_: list[str]) -> set[str]:
            return {bare(s) for c in claims_ for line in proof.sentences(c) for s in line} - {""}

        false, unfixed = split(cut), split(doubted)
        open_parts = proof.close(self.plan, self.box.records, self.old_closes, claims)
        facts, series = self.facts(), self.namesakes(self.read_series())
        if powers := len(proof.POWER.findall(text)):
            logger.info("analyst numbers unchecked=%d reason=power_of_ten", powers)
        # Числа, убранные из первой фразы, - тоже потерянное: ответ не полный.
        gaps: list[str] = [f"number:{n}" for n in self.lost]
        gaps += [*self.flags, *(["claim"] if self.lost_claim else [])]
        used: list[dict[str, Any]] = []
        scale = facts.scale(text)
        lines: list[str | tuple[str, list[str]]] = []
        dropped = 0
        unclear = 0
        for line in proof.sentences(text):
            kept = []
            pieces: list[str | list[str]] = []
            cut_from = len(used)
            for at, sentence in enumerate(line):
                doubts: list[dict[str, Any]] = []
                bad, support = facts.support(
                    sentence, scale=scale, near=_near(line, at), before=_before(line, at),
                    doubts=doubts,
                )  # fmt: skip
                # Неясное режем, только когда взгляд со стороны назвал число неверным.
                bad += [d["number"] for d in doubts if d["number"] in self.judged]
                unclear += sum(d["number"] not in self.judged for d in doubts)
                reason, why = "", []
                if row := self.checked(
                    "refuted", partial(self.refuted_absence, line=line), sentence
                ):
                    reason = "absence"
                    why = [f"в книге есть строка «{row.label}», лист «{row.sheet}»"]
                    gaps.append("absence")
                    logger.warning("analyst absence action=dropped reason=row_in_book")
                    logger.info("analyst cut kind=absence ref=%s period=-", row.ref)
                elif bare(sentence) in false:
                    reason = "claim"
                    why = [self.book_says.get(bare(sentence), _REFUTED)]
                    logger.info("analyst cut kind=claim ref=- period=-")
                    gaps.append("claim")
                    logger.warning("analyst claim action=dropped")
                elif bad:
                    reason = "numbers " + ", ".join(bad)
                    why = [self.why_number(n, facts, used) for n in bad]
                    gaps.extend(f"number:{n}" for n in bad)
                    logger.warning("analyst numbers unproven=%d action=dropped", len(bad))
                elif proof.wrong_direction(sentence, series):
                    reason = "direction"
                    why = [self.why_direction(sentence, series)]
                    gaps.append("direction")
                    logger.warning("analyst direction action=dropped")
                else:
                    used.extend(support)
                    kept.append(sentence)
                    pieces.append(sentence)
                if reason:
                    dropped += 1
                    self.on_cut(sentence, reason)
                    if pieces and isinstance(pieces[-1], list):
                        pieces[-1] += why
                    else:
                        pieces.append(why)
            cut = [w for piece in pieces if isinstance(piece, list) for w in piece]
            marker = _MARKER.match(" ".join(line))
            if cut and marker:
                # Пункт списка заменяется целиком: половина пункта читается как обрывок.
                used[cut_from:] = [u for u in used[cut_from:] if u.get("noted")]
                if kept:
                    cut = list(dict.fromkeys(cut))
                    cut[0] = f"пункт убран целиком: {cut[0]}"
                lines.append((marker[0], cut))
            elif cut and not kept:
                lines.append(("", cut))
            elif cut:
                lines.append(" ".join(
                    _slot(p) if isinstance(p, list) else p for p in pieces
                ))  # fmt: skip
            else:
                lines.append(" ".join(kept))
        body, notes = _place_notes(lines)
        if unclear:
            logger.info("analyst numbers unclear=%d review=%s", unclear, self.seen_by_review)
        if proof.internal_words(body, self.names):
            logger.warning("analyst words action=dropped")
            body = proof.drop_internal(body).strip()
        # Служебное поле последнего вызова не выходит наружу, откуда бы оно ни взялось.
        body = strip_service(body)
        if not re.search(r"\w{3}", _SLOT.sub("", body)):
            raise _Failed("numbers_unproven" if gaps else "empty_text")
        if dropped:
            body = await self.glue(body, lambda sentence: bare(sentence) in false)
        body = strip_service(body)  # склейка - тоже текст модели
        plain = _SLOT.sub("", body)  # наши пометки проверкам текста не подлежат
        body = _SLOT.sub(lambda m: notes.get(m[0], m[0]), body)
        if len(body) > self.hard_limit():
            logger.warning(
                "analyst text truncated reason=limit chars=%d limit=%d", len(body), self.limit()
            )
            body = f"{_cut_text(body, self.hard_limit())}\n\n{_SHORT_NOTE}"
            gaps.append("truncated")
        if unfixed & {bare(s) for line in proof.sentences(body) for s in line}:
            # Переспросить и проверить ещё раз не успели: фразу оставляем, ответ не полный.
            gaps.append("claim")
            logger.warning("analyst claim action=kept reason=no_second_look")
        tail = []
        for part in self.plan.parts:
            logger.info(
                "analyst proof part=%d need=%s closed=%s named=%s fitting=%s",
                part.number, part.need, part.closed,
                ",".join(n for n in part.results if n in self.box.records) or "-",
                ",".join(proof.fitting(part.need, self.box.records, part.code)) or "-",
            )  # fmt: skip
            if part.need == proof.OFF_TOPIC:
                tail.append(f"Про «{part.quote}» не отвечу: это не про книгу.")
            if part.need == "not_in_book":
                gaps.append("not_in_book")
        if caveat := self.unread_caveat(plain):
            tail.append(caveat)
        if caveat := self.tolerance_caveat():
            tail.append(caveat)
        for part in open_parts:
            gaps.append(f"part:{part.need}")
            why = part.missing
            if not why or facts.support(why)[0] or proof.internal_words(why, self.names):
                why = "не получил результата, который это подтверждает"
            start = "Сверку не выполнил" if part.need == "reconcile" else "Не ответил на"
            tail.append(f"{start}: «{part.quote}» - {why.rstrip('.')}.")
        if claims is None and not self.plan.parts:
            gaps.append("no_plan")
        if claims is None and len(self.plan.parts) > 1:
            # Что из нескольких частей осталось без ответа, модель не назвала.
            gaps.append("unfinished")
        if unmet := self.unmet_choice(used, claims):
            gaps.append("choice")
            logger.warning("analyst choice outcome=unmet count=%d", len(unmet))
        gaps += self.unsettled(plain)
        body = "\n\n".join([body, *([" ".join(tail)] if tail else [])])
        gaps = list(dict.fromkeys(gaps))[:20]
        citations = self.citations(used)
        steps = [
            {"kind": "analyst", "name": record.tool, "result": name}
            for name, record in self.box.records.items()
        ] + [
            {"kind": "analyst", "part": p.number, "need": p.need, "closed": p.closed}
            for p in self.plan.parts
        ] + [{"kind": "analyst", "review": self.seen_by_review}]
        return Reply(
            body, citations, tuple(gaps), not gaps, tuple(steps), self.remember(used)
        )

    def unread_caveat(self, body: str) -> str:
        """«Нет в книге» при непрочитанных листах - только с оговоркой.
        Утверждения выписывает взгляд со стороны; без него решает только план."""
        unread, whole = self.book.unread_sheets, _plain(body)
        kinds = {kind for kind, claim in self.book_claims if _plain(claim) in whole}
        if any(p.need == "not_in_book" for p in self.plan.parts):
            kinds.add("absent")
        if not unread or not kinds:
            return ""
        logger.info(
            "analyst reply caveat=unread_sheets kinds=%s sheets=%d",
            ",".join(sorted(kinds)), len(unread),
        )  # fmt: skip
        names = ", ".join(f"«{name}»" for name in unread[:8])
        names += f" и ещё {len(unread) - 8}" if len(unread) > 8 else ""
        return f"Не прочитаны листы: {names} - что на них, неизвестно."

    def tolerance_caveat(self) -> str:
        """Все расхождения в пределах допуска из check и audit этого хода, что бы ни написала
        модель; ответ без проверки их не получает."""
        if not self.box.small:
            return ""
        logger.info("analyst reply caveat=tolerance checks=%d", len(self.box.small))
        # Без этих слов строка о мелком читалась бы как итог нарушенной проверки.
        lines = "; ".join(
            f"{title} ({code}{', помимо нарушения' if broken else ''}) - {'; '.join(said)}"
            for code, (title, texts) in self.box.small.items()
            for broken in dict.fromkeys(texts.values())
            if (said := [text for text, found in texts.items() if found is broken])
        )
        return f"Расхождения в пределах допуска: {lines}."

    def why_number(self, n: str, facts: proof.Facts, used: list[dict[str, Any]]) -> str:
        """Почему число вырезано; значение книги из пометки - тоже доказательство ответа."""
        if found := facts.differs.get(n):
            series, point = found
            used.append({
                "cell": point.cell, "key": point.key, "value": point.value, "ref": series.ref,
                "scale": series.scale, "kind": series.kind, "result": "m", "noted": True,
            })  # fmt: skip
            logger.info("analyst cut kind=differs ref=%s period=%s", series.ref, point.key)
            return _differs(series, point)
        kind = "elsewhere" if n in self.judged else "unknown"
        logger.info("analyst cut kind=%s ref=- period=-", kind)
        return _ELSEWHERE if n in self.judged else _UNPROVEN

    def why_direction(self, sentence: str, series: list) -> str:
        item = proof._named_series(proof.fold(sentence), series)
        logger.info("analyst cut kind=direction ref=%s period=-", item.ref if item else "-")
        row = f"рядом «{item.label}»" if item else "данными"
        return f"«не меняется» не совпало с {row}"

    def unsettled(self, body: str) -> list[str]:
        """Что код знает о готовом тексте, но не снял: единое место для итога ответа."""
        checks = {
            "count": _miscounted,
            "absence": self.present,
            "swapped": self.swapped,
            "variant": self.other_variants,
        }
        found = [_UNSETTLED[0]] if self.seen_by_review == "skipped" else []
        # Не отработавшая проверка - тоже неснятое: её исход неизвестен.
        found += [n for n, check in checks.items() if self.checked(n, check, body, failed=[n])]
        if found:
            logger.warning("analyst unsettled=%s", ",".join(found))
        return found

    def checked(self, name: str, check: Callable, text: str, failed: list | None = None) -> list:
        """Проверка готового текста: её сбой не вправе лишить человека ответа."""
        try:
            return check(text)
        except Exception as exc:  # noqa: BLE001 - любой сбой проверки: ответ идёт с gap
            logger.warning("analyst check failed name=%s reason=%s", name, type(exc).__name__)
            return failed or []

    def citations(self, used: list[dict[str, Any]]) -> tuple[dict, ...]:
        """Ячейки чисел ответа; у посчитанного - ячейки, из которых оно получено."""
        cells: dict[str, str] = {}
        for item in used:
            if item.get("cell"):
                cells.setdefault(item["cell"], item.get("row_key") or "")
                continue
            if item.get("result") == "m":
                continue  # число прошлого ответа без адреса
            record = self.box.records.get(item.get("result", ""))
            found = list(record.cells) if record else [e["cell"] for e in self.old if e["cell"]]
            # Итог по ряду: берём ячейки ряда с краёв, а не все подряд.
            for cell in found[:3] + found[-3:]:
                cells.setdefault(cell, "")
        out = []
        for cell, row_key in list(cells.items())[:_CITATIONS]:
            ref = self.book.row_of(cell)
            period = ""
            if ref:
                series = self.book.row(ref)
                row_key = self.book.meta[ref].row_key
                period = next((p.key for p in series.points if p.cell == cell), "")
            value = self.book.value(cell)
            if value is None:
                known = (*self.old, *used)
                value = next((e["value"] for e in known if e.get("cell") == cell), None)
            out.append(
                {
                    "row_key": row_key,
                    "period_id": period,
                    "cell": cell,
                    "value": "" if value is None else str(value),
                    "value_status": "empty" if value is None else "cached",
                }
            )
        return tuple(out)

    def remember(self, used: list[dict[str, Any]]) -> dict:
        picked = [ref for _, refs_ in self.demanded for ref in refs_]
        refs = dict.fromkeys([
            *picked,  # выбранное человеком - первым: «а почему?» продолжает про него
            *(
                ref
                for item in [*used, *self.box.evidence()]
                if (ref := self.book.row_of(item["cell"]) if item.get("cell") else None)
            ),
        ])
        rows = [
            {"ref": ref, "label": s.label, "sheet": s.sheet,
             **({"chosen": True} if ref in picked else {})}
            for ref in list(refs)[:12]
            for s in [self.book.row(ref)]
        ] or self.recalled
        periods = sorted({i["key"][:10] for i in used if re.match(r"(?:19|20)\d\d", i["key"])})
        findings = [
            {"code": c["code"], "status": c["status"], "detail": c.get("detail", "")[:200]}
            for record in self.box.records.values()
            if record.tool in ("check", "audit")
            for c in record.payload.get("checks") or []
            if c["status"] not in ("ПРОВЕРЕНО", "РАССЧИТАНО")
        ] or list(self.memory.get("results") or [])
        memory = {
            "job_id": self.box.job,
            "rows": rows,
            "period": periods[-24:] or list(self.memory.get("period") or []),
            "results": findings,
            "numbers": _proven_numbers(used) or list(self.memory.get("numbers") or []),
        }
        if errors := self.book_errors():
            memory["errors"] = errors[-12:]
        trimmed = 0
        while len(_json(memory).encode()) > _MEMORY_LIMIT and (
            memory["numbers"] or memory["results"] or memory["rows"]
        ):
            (memory["numbers"] or memory["results"] or memory["rows"]).pop()
            trimmed += 1
        if trimmed:
            logger.info("analyst memory trimmed=%d reason=memory_limit", trimmed)
        while len(_json(memory).encode()) > _MEMORY_LIMIT and memory.get("errors"):
            memory["errors"].pop(0)
            logger.warning("analyst error forgotten reason=memory_limit")
        return memory
