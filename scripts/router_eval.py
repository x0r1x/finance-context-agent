#!/usr/bin/env python3
"""Оценка роутера на наборе вопросов: ``route_question`` из графа, без чата и без графа.

Вход: JSONL (по умолчанию ``tests/router_eval/questions.jsonl``), строка — один вопрос с
ожидаемым ответом. Часть ``tune`` — для настройки, ``control`` — только явным ``--part control``
и один раз перед мержем (docs/roadmap.md, фаза 5, шаг 6). Неверная строка набора — код выхода 2,
в сообщении номер строки и поле, но не текст вопроса.

Настройки: один ``Settings()``, как у агента. Он читает окружение и файл ``.env`` из текущего
каталога, окружение важнее файла, поэтому скрипт запускают из корня репозитория (там же, где
``.env`` агента). Отсюда RANKER_BASE_URL, RANKER_API_KEY, RANKER_MODEL, RANKER_TIMEOUT_SEC,
FAS_BASE_URL (пусто — без метрик) и пороги RANKER_PICK_FLOOR, RANKER_PICK_GAP,
RANKER_MENU_FLOOR, RANKER_MENU_CAP; пороги печатаются в начале прогона и пишутся в файл как
``margins``. Неверная настройка — код выхода 2. Ещё: EVAL_USER_ID (по умолчанию ``router-eval``,
уходит в сервис анализа как ``X-User-Id``), OUT_DIR (по умолчанию ``out`` в корне репозитория).

Выход: markdown в stdout (только id, без текстов вопросов) и
``OUT_DIR/router-eval-<часть>-<время>.json`` с ответами роутера по id.
Исход вопроса: ``routed`` (роутер ответил), ``clm_error`` (``ModelError``) или ``crash`` (любое
другое исключение вокруг одного вопроса). Доли качества роутера считаются только по ``routed``;
ожидание метрики, которое выполнить нельзя (нет книги, метрики не загружены, id нет в каталоге),
в знаменатели метрик не входит и считается отдельно: «метрика не оценена».

Разметка набора (одно правило для всех строк):
* ``kind`` определяет предмет вопроса: показатель каталога — ``metric``, строка или допущение
  модели без показателя — ``row``. Один предмет в разных формулировках — один ``kind``.
* ``clarify: true`` — только когда без уточнения человека верного ответа нет: либо в каталоге
  не меньше двух равно подходящих показателей и вопрос не выбирает между ними («долг к EBITDA»:
  общий и чистый), либо не ясно, о чём просят (группа ``clarify``). Слово-уточнение («общий»,
  «чистый», «с учётом внебаланса», «минимальный») или точное имя показателя выбирает один.
  «Долг» без уточнения — ``total_debt``: у остальных сумм долга в каталоге своё слово.
* ``needs_prior: true`` — ожидаемые ``kind`` и ключ (показатель) нельзя определить по одной
  текущей реплике. У каждой строки с непустым ``prior`` обязателен либо ``needs_prior: true``,
  либо ``prior_needed: false`` (загрузчик иначе отклоняет набор). ``prior_needed: false`` —
  текущая реплика сама называет предмет: «А NPV?», «А как насчёт NPV?» (показатель назван),
  «ну и аренда за кв. фут в первый год?» и «А что с Exit value?» (строка названа).
  Роутер получает прошлый ход, как у агента (PR #34): сначала вопрос «продолжает ли»
  (``prior_follows``), и только при ``prior`` реплика ``prior`` уходит роутеру. Поэтому
  продолжение входит в доли, только если она реально ушла (``is_continuation``). При ``alone``
  и при сбое «продолжает ли» роутер видел одну реплику: вопрос вне долей и вне пар устойчивости
  (пары — отдельной строкой отчёта), его ``metric_unscored`` не меняет код выхода. Ошибка CLM
  или сбой на продолжении — как у любого вопроса (1 и 3); сбой «продолжает ли» — 1.

Код выхода: 0 — всё прогнано и оценено; 1 — были ``clm_error``, неоценённые метрики или метрики
не загружены при вопросах с книгой; 2 — набор или аргументы неверны; 3 — был ``crash`` или не
записался JSON (отчёт при этом уже напечатан). Нет исхода вопроса — тоже 3: неполный прогон
никогда не даёт 0.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

# Пакет агента читает Settings() при импорте (finance_context_agent/__init__.py), поэтому
# неверный порог или другая ошибка настроек всплывает здесь, раньше main(): ловим её тут,
# чтобы был код выхода 2 и одна строка, а не traceback. Импорты ниже идут после этой защиты.
# ruff: noqa: E402


def _settings_error(exc: ValidationError) -> str:
    """Строка ошибки настроек: имена полей и причины, значения из окружения не печатаем."""
    problems = "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'settings'}: {item['msg']}"
        for item in exc.errors()
    )
    scope = "ranker margins" if "ranker_" in problems else "settings"
    return f"error: {scope}: {problems}"


try:
    import finance_context_agent  # noqa: F401
except ValidationError as _exc:
    print(_settings_error(_exc), file=sys.stderr)
    raise SystemExit(2) from _exc

from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.gateway import model_tls_context
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, RankerClient
from finance_context_agent.graph import load_metrics, metrics_limit, prior_follows, route_question
from finance_context_agent.routing import (
    KIND_CRITERIA,
    OPERATION_CRITERIA,
    THEN_CRITERIA,
    RouteChoice,
    effective_act,
)
from finance_context_agent.settings import Settings, field_default

logger = logging.getLogger("router_eval")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "tests" / "router_eval" / "questions.jsonl"

PARTS = ("tune", "control")
GROUPS = (
    "kind",
    "ambiguous",
    "two_intents",
    "followup",
    "off_topic",
    "no_data",
    "clarify",
    "paraphrase",
    # Фаза 6б: строка по смыслу, строки нет, показатель против строки.
    "row_meaning",
    "row_absent",
    "metric_vs_row",
    # Набор-ловушка tune4: посторонний прошлый ход и строка, почти названная в вопросе.
    "unrelated_prior",
    "row_near_miss",
)
_TEXT_FIELDS = ("id", "part", "question", "book", "kind", "then", "metric", "metric2")
_TEXT_FIELDS += ("paraphrase_of", "period", "prior", "group")
# Ожидаемая операция (``routing.OPERATION_CRITERIA``); пусто — не размечена, в оценку не входит.
_TEXT_FIELDS += ("operation",)
# Фаза 6б: ожидаемая строка и прошлый ход (прошлый ход уходит роутеру, строку оценивает
# сквозной прогон).
_TEXT_FIELDS += ("row", "prior_kind", "prior_metric", "prior_row")
_FLAGS = ("clarify", "absent")
_KNOWN = set(_TEXT_FIELDS) | set(_FLAGS) | {"needs_prior", "prior_needed"}
_REQUIRED = ("id", "part", "question", "kind", "group")
# Разница точности ``kind`` на перефразировках и исходных, после которой пишем предупреждение.
ROBUST_GAP_POINTS = 10
_CONTROL_WARNING = (
    "Контроль прогоняется один раз перед мержем (docs/roadmap.md, фаза 5, шаг 6): "
    "не подбирайте роутер под него."
)


class EvalInputError(ValueError):
    """Набор вопросов неверен. В тексте номер строки и поле, но не текст вопроса."""


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Читает набор, проверяет каждую строку. Любая ошибка — ``EvalInputError`` с номером строки."""
    records: list[dict[str, Any]] = []
    lines: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = _parse_line(number, line)
            if record["id"] in lines:
                raise EvalInputError(f"line {number}: duplicate id {record['id']}")
            lines[record["id"]] = number
            records.append(record)
    for record in records:
        # Исходный вопрос может лежать в другой части, но во всём файле он должен быть.
        if record["paraphrase_of"] and record["paraphrase_of"] not in lines:
            raise EvalInputError(
                f"line {lines[record['id']]}: paraphrase_of {record['paraphrase_of']!r} "
                "is not an id in the file"
            )
    return records


def _parse_line(number: int, line: str) -> dict[str, Any]:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise EvalInputError(f"line {number}: invalid JSON ({exc.msg})") from exc
    if not isinstance(raw, dict):
        raise EvalInputError(f"line {number}: the line is not an object")
    unknown = sorted(set(raw) - _KNOWN)
    if unknown:
        raise EvalInputError(f"line {number}: unknown key {', '.join(unknown)}")
    record: dict[str, Any] = {}
    for key in _TEXT_FIELDS:
        value = raw.get(key)
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise EvalInputError(f"line {number}: {key} must be a string")
        record[key] = value
    for flag in _FLAGS:
        value = raw.get(flag, False)
        if not isinstance(value, bool):
            raise EvalInputError(f"line {number}: {flag} must be true or false")
        record[flag] = value
    needs_prior = raw.get("needs_prior", False)
    if not isinstance(needs_prior, bool):
        raise EvalInputError(f"line {number}: needs_prior must be true or false")
    record["needs_prior"] = needs_prior
    # Явное «прошлый ход не нужен»: только false, с причиной в правиле разметки (docstring).
    prior_needed = raw.get("prior_needed")
    if prior_needed is not None and prior_needed is not False:
        raise EvalInputError(f"line {number}: prior_needed may only be false")
    if prior_needed is False and needs_prior:
        raise EvalInputError(f"line {number}: needs_prior and prior_needed=false together")
    record["prior_checked"] = prior_needed is False
    record["then"] = record["then"] or "none"
    for key in _REQUIRED:
        if not record[key].strip():
            raise EvalInputError(f"line {number}: {key} is required")
    if needs_prior and not record["prior"].strip():
        raise EvalInputError(f"line {number}: needs_prior requires prior")
    if record["prior"].strip() and not needs_prior and not record["prior_checked"]:
        raise EvalInputError(f"line {number}: prior needs needs_prior or prior_needed=false")
    _check_choice(number, record, "part", PARTS)
    _check_choice(number, record, "kind", tuple(KIND_CRITERIA))
    _check_choice(number, record, "then", tuple(THEN_CRITERIA))
    if record["operation"]:
        _check_choice(number, record, "operation", tuple(OPERATION_CRITERIA))
    _check_choice(number, record, "group", GROUPS)
    return record


def _check_choice(number: int, record: dict[str, Any], key: str, allowed: tuple[str, ...]) -> None:
    if record[key] not in allowed:
        raise EvalInputError(f"line {number}: unknown {key} {record[key]!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка роутера на наборе вопросов.")
    parser.add_argument("questions", nargs="?", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument(
        "--part",
        choices=PARTS,
        default="tune",
        help="tune по умолчанию; control — один раз перед мержем",
    )
    return parser.parse_args(argv)


def select_part(records: list[dict[str, Any]], part: str) -> list[dict[str, Any]]:
    return [item for item in records if item["part"] == part]


ROUTED = "routed"
CLM_ERROR = "clm_error"
CRASH = "crash"
# Исходы вопроса «продолжает ли» (``prior_follows``): прошлый ход ушёл роутеру только при ``prior``.
FOLLOW_PRIOR = "prior"
FOLLOW_FAILED = "failed"
# Причины, по которым метрики не загружены (``Run.metrics_failed``).
_METRICS_FAILED = ("no_fas", "catalog_unavailable", "catalog_error", "empty_catalog")


@dataclass(frozen=True)
class Answer:
    """Исход одного вопроса: ``route`` есть только при ``routed``.

    ``unscored`` — ожидания метрики, которые выполнить нельзя: ``metric``/``metric2`` → причина
    (``metric2`` — второй ожидаемый показатель набора; роутер ищет их списком ``rest.more``).
    """

    route: RouteChoice | None
    status: str = ROUTED
    unscored: dict[str, str] = field(default_factory=dict)
    # Исход вопроса «продолжает ли»: prior / alone / failed; пусто — прошлого хода у вопроса нет.
    follow: str = ""


def is_continuation(record: dict[str, Any], answer: Answer) -> bool:
    """Продолжение вне долей: ответ зависит от прошлого хода, а роутеру он не ушёл.

    ``needs_prior`` — свойство разметки; оценивается вопрос только при ``follow == prior``:
    тогда реплика ``prior`` реально ушла роутеру, как у агента. «alone» (ниже порога), сбой
    «продолжает ли» или отсутствие ответа — роутер видел одну реплику, ожидание по ней
    нельзя проверить.
    """
    return bool(record["needs_prior"]) and answer.follow != FOLLOW_PRIOR


@dataclass
class Run:
    """Итог прогона: исходы по id и причина, по которой метрики не загружены (или пусто)."""

    answers: dict[str, Answer]
    metrics_failed: str = ""


def _as_answer(value: Answer | RouteChoice | None) -> Answer:
    """Ответ или голый ``RouteChoice`` (``None`` — ошибка CLM): так удобно строить тесты."""
    if isinstance(value, Answer):
        if value.status == ROUTED and value.route is None:
            # «Ответил» без ответа — сбой самой оценки, не ответ роутера.
            logger.warning("router_eval routed without route")
            return Answer(None, CRASH, value.unscored)
        return value
    return Answer(value, ROUTED if value is not None else CLM_ERROR)


def _outcome(route: RouteChoice, rid: str | None = None) -> str:
    """``take`` (лидер принят, в том числе единственный пункт меню), ``menu`` или ``miss``.

    С ``rid`` неизвестное значение ``act`` пишется в лог (один раз на вопрос — в ``score``).
    """
    # Меню из одного пункта агент принимает без вопроса: это ``take`` (``effective_act``).
    act, _key = effective_act(route.kind_decision)
    if act in ("take", "menu", "miss"):
        return act
    if rid is not None:
        logger.warning("router_eval unknown act=%s id=%s", act, rid)
    return "miss"


@dataclass(frozen=True)
class _View:
    """Вопрос глазами оценки: исход, принятый ``kind`` и ответ."""

    answer: Answer
    outcome: str = ""
    taken: str = ""

    @property
    def routed(self) -> bool:
        return self.answer.status == ROUTED and self.answer.route is not None


def _views(
    records: list[dict[str, Any]], answers: dict[str, Any]
) -> dict[str, _View]:
    views: dict[str, _View] = {}
    for record in records:
        rid = record["id"]
        found = answers.get(rid)
        if found is None and rid not in answers:
            # Вопрос без исхода — сбой самой оценки, а не ответ роутера.
            logger.warning("router_eval no answer id=%s", rid)
            found = Answer(None, CRASH)
        answer = _as_answer(found)
        if answer.status == ROUTED and answer.route is not None:
            outcome = _outcome(answer.route, rid)
            taken = effective_act(answer.route.kind_decision)[1] if outcome == "take" else ""
            views[rid] = _View(answer, outcome, taken)
        else:
            views[rid] = _View(answer)
    return views


def _metric_taken(route: RouteChoice, expected: str) -> bool:
    return (
        route.metric_decision.get("act") == "take"
        and str(route.metric_decision.get("key") or "") == expected
    )


# Режимы, в которых путь вида ``kind`` и путь «показатель + then» — один и тот же код.
EQUIVALENT_MODES = ("why", "compare")


def _taken_metric(route: RouteChoice) -> str:
    """Показатель, который роутер уверенно взял (``take``); иначе пусто."""
    if route.metric_decision.get("act") != "take":
        return ""
    return str(route.metric_decision.get("key") or "")


def equivalent_route(record: dict[str, Any], route: RouteChoice, taken: str) -> bool:
    """Верен ли ``taken`` (принятый ``kind``), хотя не равен ожидаемому: маршруты равнозначны.

    ``kind=why`` с показателем X и ``kind=metric, then=why`` с X идут в один
    ``_metric_path(..., why=True)`` и дают один ответ; так же ``compare``. Это доказывают тесты
    графа (``test_the_why_kind_and_the_metric_with_then_why_answer_the_same``,
    ``test_the_compare_kind_and_the_metric_with_then_compare_answer_the_same``), поэтому оценка не
    наказывает роутер за выбор любого из двух. Меню «показатель или строка» агент строит для
    обоих маршрутов одинаково (``test_the_kind_and_the_metric_with_then_give_one_menu``).
    Условия: показатель X назван в ожидании, роутер принял тот же X (``take``), а режим один и
    тот же. ``why`` без показателя идёт ходом зависимостей, это другой маршрут. ``then`` здесь
    не сверяется: его считает ``_count`` отдельно (остаток после режима).
    """
    expected = str(record["kind"])
    metric = str(record["metric"])
    if not taken or taken == expected or not metric or _taken_metric(route) != metric:
        return False
    if expected == "metric":
        return taken in EQUIVALENT_MODES and record["then"] == taken
    return expected in EQUIVALENT_MODES and taken == "metric" and route.then == expected


def effective_then(kind: str, then: str) -> str:
    """``then`` для столбца оценки: режим, равный самому ``kind``, второй просьбы не добавляет."""
    return "none" if kind in EQUIVALENT_MODES and then == kind else then


def _count(records: list[dict[str, Any]], views: dict[str, _View]) -> dict[str, int]:
    """Счётчики. Доли качества — только по ``routed``; ошибки и сбои считаются отдельно."""
    row = dict.fromkeys(
        (
            "n",
            "routed",
            "clm_errors",
            "crashes",
            "kind_ok",
            "wrong",
            "menu",
            "miss",
            "clarify_false",
            "menu_extra",
            "clarify_true",
            "menu_right",
            "metric_n",
            "metric_ok",
            "more_n",
            "more_ok",
            "metric_unscored",
            "then_ok",
            "operation_n",
            "operation_ok",
            "continuations",
        ),
        0,
    )
    for record in records:
        view = views[record["id"]]
        answer = view.answer
        row["n"] += 1
        row["clm_errors"] += answer.status == CLM_ERROR
        row["crashes"] += answer.status == CRASH
        continuation = is_continuation(record, answer)
        row["metric_unscored"] += bool(answer.unscored) and not continuation
        route = answer.route
        row["continuations"] += continuation
        if not view.routed or route is None:
            continue
        if continuation:
            # Роутер не получил прошлый ход: ответ зависит от него, в доли не входит.
            continue
        row["routed"] += 1
        row["menu"] += view.outcome == "menu"
        row["miss"] += view.outcome == "miss"
        same = equivalent_route(record, route, view.taken)
        row["kind_ok"] += bool(view.taken) and (view.taken == record["kind"] or same)
        row["wrong"] += bool(view.taken) and view.taken != record["kind"] and not same
        if record["clarify"]:
            row["clarify_true"] += 1
            row["menu_right"] += view.outcome == "menu"
        else:
            row["clarify_false"] += 1
            row["menu_extra"] += view.outcome == "menu"
        if record["kind"] == "metric" and record["metric"] and "metric" not in answer.unscored:
            row["metric_n"] += 1
            row["metric_ok"] += _metric_taken(route, record["metric"])
        if record["then"] == "metric" and record["metric2"] and "metric2" not in answer.unscored:
            # Ожидаемый второй показатель — среди названных, взятых циклом «какой ещё».
            row["more_n"] += 1
            row["more_ok"] += record["metric2"] in route.rest.more
        if same and record["kind"] == "metric":
            # Ждали «показатель + then», получили вид-режим (``why``): режим уже в самом виде, а
            # остаток ``then`` (``compare``, ``metric``) он не выполнит. ``route.then`` здесь —
            # решение по порогу (``build_route``): ``none`` или принятое значение.
            row["then_ok"] += route.then in ("none", record["then"])
        elif same:
            # Ждали вид-режим, получили «показатель + then=режим» (``equivalent_route`` уже проверил
            # решение ``route.then``): верно, если у ожидаемого нет остатка сверх режима.
            row["then_ok"] += effective_then(record["kind"], record["then"]) == "none"
        else:
            row["then_ok"] += effective_then(view.taken, route.then) == effective_then(
                record["kind"], record["then"]
            )
        if record.get("operation"):
            # Операция верна, если CLM взял именно её; «не уверен» (меню) верной не считается.
            row["operation_n"] += 1
            row["operation_ok"] += route.operation == record.get("operation") and (
                route.operation_act == "take"
            )
    return row


def extra_originals(
    everything: list[dict[str, Any]], chosen: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Исходные вопросы других частей, на которые ссылаются перефразировки выбранной части."""
    have = {item["id"] for item in chosen}
    by_id = {item["id"]: item for item in everything}
    wanted = dict.fromkeys(item["paraphrase_of"] for item in chosen if item["paraphrase_of"])
    return [by_id[key] for key in wanted if key not in have and key in by_id]


def score(
    records: list[dict[str, Any]],
    answers: dict[str, Any],
    extra: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Метрики по ``records``; ``answers`` — id → ``Answer`` (или ``RouteChoice``). Без сети.

    ``extra`` — исходные вопросы из других частей: их ответы идут только в устойчивость.
    """
    views = _views([*records, *(extra or [])], answers)
    by_kind = {
        kind: _count([item for item in records if item["kind"] == kind], views)
        for kind in KIND_CRITERIA
        if any(item["kind"] == kind for item in records)
    }
    by_group = {
        group: _count([item for item in records if item["group"] == group], views)
        for group in GROUPS
        if any(item["group"] == group for item in records)
    }
    return {
        "total": _count(records, views),
        "by_kind": by_kind,
        "by_group": by_group,
        "robustness": _robustness(records, views, extra or []),
    }


def _robustness(
    records: list[dict[str, Any]],
    views: dict[str, _View],
    extra: list[dict[str, Any]],
) -> dict[str, Any]:
    """Точность ``kind`` на парах «перефразировка и исходный»; упавшая пара не в счёте."""
    by_id = {item["id"]: item for item in [*records, *extra]}
    in_file = [
        item for item in records if item["paraphrase_of"] and item["paraphrase_of"] in by_id
    ]
    # Пара с продолжением выпадает не молча: её id попадает в отчёт.
    continuation_pairs = [
        item["id"]
        for item in in_file
        if is_continuation(item, views[item["id"]].answer)
        or is_continuation(by_id[item["paraphrase_of"]], views[item["paraphrase_of"]].answer)
    ]
    linked = [item for item in in_file if item["id"] not in continuation_pairs]
    unpaired = sum(
        1 for item in records if item["paraphrase_of"] and item["paraphrase_of"] not in by_id
    )
    paraphrases = [
        item
        for item in linked
        if views[item["id"]].routed and views[item["paraphrase_of"]].routed
    ]
    originals = [by_id[key] for key in dict.fromkeys(item["paraphrase_of"] for item in paraphrases)]
    para_ok = _count(paraphrases, views)["kind_ok"]
    orig_ok = _count(originals, views)["kind_ok"]
    result: dict[str, Any] = {
        "pairs": len(paraphrases),
        "failed_pairs": len(linked) - len(paraphrases),
        "unpaired": unpaired,
        "continuation_pairs": continuation_pairs,
        "extra_originals": len(extra),
        "extra_failed": sum(1 for item in extra if not views[item["id"]].routed),
        "paraphrase_ok": para_ok,
        "original_ok": orig_ok,
        "originals": len(originals),
        "paraphrase_acc": None,
        "original_acc": None,
        "gap_points": 0.0,
        "warning": False,
    }
    if paraphrases:
        para_acc = para_ok / len(paraphrases)
        orig_acc = orig_ok / len(originals)
        gap = round(abs(orig_acc - para_acc) * 100, 1)
        result.update(
            paraphrase_acc=para_acc,
            original_acc=orig_acc,
            gap_points=gap,
            warning=gap > ROBUST_GAP_POINTS,
        )
    return result


def answers_by_id(
    records: list[dict[str, Any]], answers: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Исходы по id для JSON: статус, причины неоценённых метрик и, если роутер ответил,
    выбор, вероятности лидера и второго, действие. Без текстов вопросов."""
    saved: dict[str, dict[str, Any]] = {}
    for record in records:
        found = answers.get(record["id"])
        answer = Answer(None, CRASH) if found is None and record["id"] not in answers else (
            _as_answer(found)
        )
        route = answer.route
        if answer.status != ROUTED or route is None:
            saved[record["id"]] = {"status": answer.status, "unscored": dict(answer.unscored)}
            if answer.follow:
                saved[record["id"]]["follow"] = answer.follow
            continue
        saved[record["id"]] = {
            "status": answer.status,
            "unscored": dict(answer.unscored),
            "kind": route.kind,
            "act": _outcome(route),
            "menu": list(route.kind_decision.get("keys") or []),
            "kind_top": route.kind_top,
            "kind_second": route.kind_second,
            "then": route.then,
            "operation": route.operation,
            "operation_act": route.operation_act,
            "metric": route.metric,
            "metric_act": route.metric_decision.get("act"),
            "metric_top": route.metric_top,
            "metrics_more": list(route.rest.more),
            "metrics_unshown": list(route.rest.unshown),
            "metrics_stop": route.rest.stop or "none_left",
        }
        if answer.follow:
            saved[record["id"]]["follow"] = answer.follow
    return saved


def _ratio(done: int, total: int) -> str:
    return f"{done}/{total} ({done / total:.0%})" if total else "-"


_COLUMNS = (
    "N",
    "kind верен",
    "ошибочный маршрут",
    "лишнее меню",
    "верное меню",
    "нет лидера",
    "метрика",
    "остальные показатели",
    "метрика не оценена",
    "then",
    "операция",
    "ошибки CLM",
    "сбои",
)


def _table(title: str, rows: dict[str, dict[str, int]], total: dict[str, int]) -> list[str]:
    lines = [
        f"| {title} | " + " | ".join(_COLUMNS) + " |",
        "|---|" + "---|" * len(_COLUMNS),
    ]
    for name, row in [*rows.items(), ("всего", total)]:
        cells = (
            str(row["n"]),
            _ratio(row["kind_ok"], row["routed"]),
            _ratio(row["wrong"], row["routed"]),
            _ratio(row["menu_extra"], row["clarify_false"]),
            _ratio(row["menu_right"], row["clarify_true"]),
            str(row["miss"]),
            _ratio(row["metric_ok"], row["metric_n"]),
            _ratio(row["more_ok"], row["more_n"]),
            str(row["metric_unscored"]),
            _ratio(row["then_ok"], row["routed"]),
            _ratio(row["operation_ok"], row["operation_n"]),
            str(row["clm_errors"]),
            str(row["crashes"]),
        )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def format_report(
    result: dict[str, Any],
    part: str,
    answers: dict[str, dict[str, Any]] | None = None,
    records: list[dict[str, Any]] | None = None,
    metrics_failed: str = "",
) -> str:
    """Markdown: таблицы по ``kind`` и по ``group``, устойчивость, при ``answers`` — по id."""
    total = result["total"]
    lines = [
        f"# Оценка роутера, часть {part}",
        "",
        f"Вопросов: {total['n']}, оценено и ответил роутер: {total['routed']}. "
        "Доли считаются по ответившим; ошибки CLM и сбои — отдельные столбцы.",
        f"Вопросы-продолжения — {total['continuations']}, не оцениваются: прошлый ход не дошёл "
        "до роутера (ответ «продолжает ли» не prior). Дошедшие считаются в долях.",
        "Знаменатели: «kind верен», «ошибочный маршрут» и «then» — ответившие; «лишнее меню» — "
        "ответившие без уточнения; «верное меню» — ответившие с уточнением; «метрика» — "
        "ответившие с ожидаемой метрикой (без неоценённых).",
        "",
    ]
    if metrics_failed:
        lines += [f"ВНИМАНИЕ: метрики не загружены: {metrics_failed}.", ""]
    lines += _table("kind", result["by_kind"], total)
    lines += ["", *_table("group", result["by_group"], total), ""]
    robust = result["robustness"]
    if robust["pairs"]:
        lines.append(
            f"Устойчивость: исходных {robust['originals']}, перефразировок {robust['pairs']}; "
            f"kind верен на исходных {_ratio(robust['original_ok'], robust['originals'])}, "
            f"на перефразировках {_ratio(robust['paraphrase_ok'], robust['pairs'])}."
        )
    else:
        lines.append("Устойчивость: пар «перефразировка и исходный» нет.")
    if robust["failed_pairs"]:
        lines.append(f"Пар без ответа CLM (не считаются): {robust['failed_pairs']}.")
    if robust["extra_originals"]:
        lines.append(
            f"Дополнительно прогнано исходных: {robust['extra_originals']}, "
            f"с ошибками: {robust['extra_failed']} "
            "(только для устойчивости, в таблицах их нет)."
        )
    if robust["continuation_pairs"]:
        lines.append(
            f"Устойчивость: пар с продолжением: {len(robust['continuation_pairs'])} "
            f"({', '.join(robust['continuation_pairs'])}), не считаются."
        )
    if robust["unpaired"]:
        lines.append(f"Перефразировок без исходного в этой части: {robust['unpaired']}.")
    if robust["warning"]:
        lines.append(
            f"ВНИМАНИЕ: Разница точности kind {robust['gap_points']} пунктов, "
            f"больше {ROBUST_GAP_POINTS}."
        )
    if answers is not None:
        counts = Counter(found.get("follow") for found in answers.values() if found.get("follow"))
        if counts:
            lines.append(
                f"продолжает ли: prior {counts['prior']}, alone {counts['alone']}, "
                f"failed {counts['failed']}."
            )
    if answers is not None and records is not None:
        lines += [
            "",
            "| id | группа | ждали | получили | действие | метрика |",
            "|---|---|---|---|---|---|",
        ]
        for record in records:
            found = answers[record["id"]]
            head = f"| {record['id']} | {record['group']} | {record['kind']} |"
            if found["status"] != ROUTED:
                lines.append(f"{head} - | {found['status']} | - |")
                continue
            lines.append(f"{head} {found['kind']} | {found['act']} | {found['metric'] or '-'} |")
    return "\n".join(lines) + "\n"


def load_settings() -> Settings:
    """Настройки так же, как у агента: окружение и ``.env`` из текущего каталога, те же проверки.

    Пороги и адрес CLM прогона берутся отсюда же, поэтому оценка видит то, что агент.
    """
    return Settings()


async def run_routes(
    records: list[dict[str, Any]],
    *,
    ranker: Any,
    fas: Any,
    user: str,
    margins: Margins,
    extra: list[dict[str, Any]] | None = None,
    follow_floor: float | None = None,
    named_floor: float | None = None,
    ask_floor: float | None = None,
    settings: Settings | None = None,
) -> Run:
    """Роутер по каждому вопросу из ``records`` и ``extra`` (исходные для устойчивости).

    ``settings``: из них потолок показателей в вопросе (``metrics_limit``); нет — умолчания.

    Вопрос с прошлым ходом (``prior``, ``prior_kind``, ``prior_metric``, ``prior_row``) идёт как у
    агента: сначала «продолжает ли» (``prior_follows``, порог ``follow_floor``), потом роутер.

    Исход вопроса — ``routed`` / ``clm_error`` / ``crash``; прогон идёт дальше при любом.
    Неисполнимые ожидания метрик (``Answer.unscored``) считаются только по ``records``.
    """
    everything = [*records, *(extra or [])]
    if follow_floor is None:
        follow_floor = field_default("follow_floor")
    # Пороги проверки «показатель назван в вопросе»: оценка мерит то же, что агент.
    if named_floor is None:
        named_floor = field_default("metric_named_floor")
    if ask_floor is None:
        ask_floor = field_default("metric_ask_floor")
    criteria: dict[str, str] = {}
    definitions: dict[str, str] = {}
    state = ""
    if any(item["book"] for item in everything):
        state, criteria, definitions = await _load_catalog(fas, user)
    unscored = {item["id"]: _unscored(item, state, definitions) for item in records}
    reasons = Counter(
        reason for found in unscored.values() for reason in set(found.values())
    )
    for reason, questions in reasons.items():
        logger.warning("router_eval metric unscored reason=%s questions=%d", reason, questions)
    answers: dict[str, Answer] = {}
    for record in everything:
        # Как у агента: без книги вопросов про метрики нет.
        with_metrics = bool(record["book"])
        found = unscored.get(record["id"], {})
        follow = ""
        try:
            shown = criteria if with_metrics else {}
            prior = ""
            if record.get("prior"):
                prior, follow = await prior_follows(
                    ranker,
                    record["question"],
                    [
                        {
                            "question": record["prior"],
                            "kind": record.get("prior_kind", ""),
                            "metric": record.get("prior_metric", ""),
                            "row": record.get("prior_row", ""),
                        }
                    ],
                    shown,
                    follow_floor,
                )
            route = await route_question(
                ranker,
                record["question"],
                shown,
                definitions if with_metrics else {},
                margins,
                prior=prior,
                named_floor=named_floor,
                ask_floor=ask_floor,
                metrics_limit=metrics_limit(settings or Settings.model_construct(), len(shown)),
            )
            answers[record["id"]] = Answer(route, ROUTED, found, follow)
        except ModelError as exc:
            # Текст ошибки может нести тело ответа CLM, но не вопрос.
            logger.warning(
                "router_eval clm failed id=%s error=%s:%s",
                record["id"],
                type(exc).__name__,
                str(exc)[:120],
            )
            answers[record["id"]] = Answer(None, CLM_ERROR, found, follow)
        except Exception as exc:  # noqa: BLE001 - один вопрос не должен ронять весь прогон
            logger.warning("router_eval crashed id=%s error=%s", record["id"], type(exc).__name__)
            answers[record["id"]] = Answer(None, CRASH, found, follow)
    failed = state if state in _METRICS_FAILED else ""
    return Run(answers, failed)


async def _load_catalog(fas: Any, user: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """``(причина, варианты, определения)``; причина пуста, если метрики загружены."""
    if fas is None:
        logger.warning("router_eval metrics not loaded reason=no_fas")
        return "no_fas", {}, {}
    try:
        loaded = await load_metrics(fas, user)
    except Exception as exc:  # noqa: BLE001 - сбой каталога не должен ронять прогон
        logger.warning(
            "router_eval metrics not loaded reason=catalog_error error=%s", type(exc).__name__
        )
        return "catalog_error", {}, {}
    if loaded is None:
        logger.warning("router_eval metrics not loaded reason=catalog_unavailable")
        return "catalog_unavailable", {}, {}
    criteria, definitions = loaded
    if not criteria:
        logger.warning("router_eval metrics not loaded reason=empty_catalog")
        return "empty_catalog", {}, {}
    return "", criteria, definitions


def _unscored(record: dict[str, Any], state: str, definitions: dict[str, str]) -> dict[str, str]:
    """Ожидания метрики, которые выполнить нельзя: ``metric``/``metric2`` → причина."""
    wanted: dict[str, str] = {}
    if record["kind"] == "metric" and record["metric"]:
        wanted["metric"] = record["metric"]
    if record["then"] == "metric" and record["metric2"]:
        wanted["metric2"] = record["metric2"]
    found: dict[str, str] = {}
    for key, metric in wanted.items():
        if not record["book"]:
            found[key] = "no_book"
        elif state:
            found[key] = state
        elif metric not in definitions:
            found[key] = "not_in_catalog"
    return found


async def evaluate(
    records: list[dict[str, Any]],
    extra: list[dict[str, Any]] | None = None,
    *,
    settings: Settings,
) -> Run:
    """Клиенты из настроек, прогон, закрытие клиентов."""
    margins = Margins.from_settings(settings)
    ranker = RankerClient(
        settings.resolved_ranker_base_url(),
        settings.ranker_api_key,
        settings.ranker_model,
        margins=margins,
        timeout=settings.ranker_timeout_sec,
        tls_context=model_tls_context(settings.tls_cert_path),
    )
    fas = (
        FasClient(settings.resolved_fas_base_url(), api_key=settings.fas_api_key)
        if settings.fas_base_url else None
    )
    try:
        return await run_routes(
            records,
            ranker=ranker,
            fas=fas,
            user=os.environ.get("EVAL_USER_ID") or "router-eval",
            margins=margins,
            extra=extra,
            follow_floor=settings.follow_floor,
            named_floor=settings.metric_named_floor,
            ask_floor=settings.metric_ask_floor,
            settings=settings,
        )
    finally:
        await ranker.aclose()
        if fas is not None:
            await fas.aclose()


def write_json(
    out_dir: Path,
    part: str,
    answers: dict[str, dict[str, Any]],
    result: dict[str, Any],
    extra_answers: dict[str, dict[str, Any]] | None = None,
    metrics_failed: str = "",
    *,
    margins: Margins,
    follow_floor: float | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"router-eval-{part}-{stamp}.json"
    document = {
        "part": part,
        # Пороги, на которых считали: по файлу видно, с чем сравнивать следующий прогон.
        "margins": asdict(margins),
        "follow_floor": follow_floor,
        "metrics_failed": metrics_failed,
        "score": result,
        "answers": answers,
        # Исходные вопросы других частей: прогнаны только для устойчивости.
        "extra_originals": extra_answers or {},
    }
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        records = load_questions(args.questions)
    except (EvalInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    chosen = select_part(records, args.part)
    if not chosen:
        print(f"error: no questions in part {args.part}", file=sys.stderr)
        return 2
    try:
        settings = load_settings()
    except ValidationError as exc:
        print(_settings_error(exc), file=sys.stderr)
        return 2
    margins = Margins.from_settings(settings)
    logger.info(
        "router_eval margins pick=%g gap=%g menu_floor=%g menu_cap=%d",
        margins.pick_floor,
        margins.pick_gap,
        margins.menu_floor,
        margins.menu_cap,
    )
    logger.info("router_eval follow_floor=%g", settings.follow_floor)
    logger.info(
        "router_eval metric_named_floor=%g metric_ask_floor=%g",
        settings.metric_named_floor,
        settings.metric_ask_floor,
    )
    if args.part == "control":
        print(_CONTROL_WARNING, file=sys.stderr)
    extra = extra_originals(records, chosen)
    if extra:
        logger.info("router_eval extra originals count=%d part=%s", len(extra), args.part)
    run = asyncio.run(evaluate(chosen, extra, settings=settings))
    result = score(chosen, run.answers, extra)
    answers = answers_by_id(chosen, run.answers)
    print(format_report(result, args.part, answers, chosen, run.metrics_failed))
    out_dir = Path(os.environ["OUT_DIR"]) if os.environ.get("OUT_DIR") else ROOT / "out"
    saved = True
    try:
        path = write_json(
            out_dir,
            args.part,
            answers,
            result,
            answers_by_id(extra, run.answers),
            run.metrics_failed,
            margins=margins,
            follow_floor=settings.follow_floor,
        )
        print(str(path), file=sys.stderr)
    except OSError as exc:
        # Отчёт уже напечатан; без файла прогон нельзя считать полным.
        logger.error("router_eval json write failed error=%s", type(exc).__name__)
        saved = False
    return _exit_code(run, [*chosen, *extra], saved)


def _exit_code(run: Run, records: list[dict[str, Any]], saved: bool) -> int:
    """3 — сбой или не записан JSON; 1 — ошибки CLM (в том числе «продолжает ли»), неоценённые
    метрики, метрики не загружены."""
    given = [run.answers.get(item["id"]) for item in records]
    # Нет исхода вопроса или «ответил» без ответа — прогон неполный, как сбой.
    broken = any(
        answer is None
        or answer.status == CRASH
        or (answer.status == ROUTED and answer.route is None)
        for answer in given
    )
    statuses = [answer.status for answer in given if answer is not None]
    if broken or not saved:
        return 3
    # Неоценённые метрики продолжения (оно не оценивается) на код выхода не влияют.
    unscored = any(
        answer is not None and answer.unscored and not is_continuation(item, answer)
        for item, answer in zip(records, given, strict=True)
    )
    follow_failed = any(found.follow == FOLLOW_FAILED for found in run.answers.values())
    if CLM_ERROR in statuses or unscored or run.metrics_failed or follow_failed:
        return 1
    return 0


if __name__ == "__main__":
    # Отчёт на русском: без этого в консоли и в канале Windows он уходит в локальной кодировке.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
