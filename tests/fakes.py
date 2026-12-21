"""Stand-ins for the parser and the model. No network."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from finance_context_agent.clients.fas import (
    DecisionOutcome,
    FasError,
    FasOperationHeld,
    FasPending,
)
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.ranker import MAX_OPTIONS, Choice, TooManyOptionsError
from finance_context_agent.routing import MORE_NONE


def catalog_row(
    key: str,
    label: str,
    *,
    sheet: str = "Model",
    concept: str | None = "concept.dscr",
    axis: list[str] | None = None,
    decoy: str = "999",
    label_path: list[str] | None = None,
    kind: str | None = None,
) -> dict[str, Any]:
    return {
        "row_key": key,
        "label": label,
        "sheet": sheet,
        "label_path": list(label_path or []),
        "concept_id": concept,
        "axis_ids": axis or ["forecast"],
        "disposition": "mapped",
        "kind": kind,
        "value": decoy,
        "page_marker": "CATALOG_PAGE",
    }


def page(rows: list[dict[str, Any]], total: int | None = None) -> dict[str, Any]:
    return {
        "schema_version": "catalog-1",
        "page_marker": "CATALOG_PAGE",
        "total": len(rows) if total is None else total,
        "rows": rows,
    }


def observation(
    row_key: str,
    period_id: str,
    value: str,
    cell: str,
    *,
    status: str = "cached",
    precedents: list[dict[str, Any]] | None = None,
    scale_factor: int | None = None,
    scale: str = "unit",
    normalized: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    return {
        "row_key": row_key,
        "period_id": period_id,
        "label": label or row_key,
        "value": value,
        "normalized_value": value if normalized is None else normalized,
        "value_status": status,
        "scale_factor": scale_factor,
        "unit": {"scale": scale},
        "source": {"cell": cell},
        "formula": {"precedents": precedents or []},
    }


def plan(
    needles: list[str],
    periods: list[Any] | None = None,
    question_type: str = "lookup",
    trace: str = "none",
) -> dict[str, Any]:
    return {
        "question_type": question_type,
        "needles": needles,
        "periods": periods or [],
        "trace": trace,
    }


def answer(text: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
    return {"text": text, "citations": citations}


def cite(
    row_key: str,
    period_id: str,
    value: str | None,
    cell: str,
    *,
    status: str = "cached",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "row_key": row_key,
        "period_id": period_id,
        "cell": cell,
        "value_status": status,
    }
    if status in ("empty", "not_applicable"):
        body["value"] = None
    else:
        body["value"] = value
    return body


def year_axes() -> list[dict[str, Any]]:
    return [
        {
            "id": "forecast",
            "periods": [
                {
                    "period_key": "2030",
                    "start_date": "2030-01-01",
                },
                {
                    "period_key": "Y1",
                    "start_date": "2025-01-01",
                },
                {
                    "period_key": "R1",
                    "flags": {"repayment": True},
                },
            ],
        }
    ]


class FakeParser:
    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = []
        self.list_calls: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {"marker": "passport", "coverage": {"mapped": 1}}
        self.axes: list[dict[str, Any]] = []
        # Сбой чтения осей (только они) и число чтений: проверка «оси читаются раз за ход».
        self.axes_error: Exception | None = None
        self.axes_calls = 0
        self.book_etag = "etag-1"
        self.summary_etag = "sum-1"
        self.pages: dict[tuple[str, str], dict[str, Any]] = {}
        self.observations: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.traces: dict[tuple[str, str], dict[str, Any]] = {}
        self.direction_traces: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.observation_calls: list[dict[str, Any]] = []
        self.observation_errors: dict[tuple[str, str], ParserError] = {}
        self.trace_calls: list[dict[str, Any]] = []
        self.trace_error: ParserError | dict[tuple[str, str], ParserError] | None = None
        self.catalog_calls: list[dict[str, Any]] = []
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self.list_row_calls: list[str] = []
        self.head_calls: list[str] = []
        self.head_etag: str | None = None
        self.context: dict[str, Any] | None = None
        self.context_calls: list[str] = []
        self.error: ParserError | None = None
        self.force_truncated = False
        self.ready_ok = True
        # Загрузка книги: что пришло в create_job и что парсер отвечает.
        self.uploads: list[tuple[str, bytes]] = []
        self.upload_ids: dict[str, str] = {}
        self.upload_status = "succeeded"
        self.upload_error: ParserError | None = None
        # Статусы, которые get_job отдаёт по очереди; последний повторяется.
        self.status_script: list[str] = ["succeeded"]
        # Сценарии по job_id: счёт по вызовам этой джобы; без записи действует status_script.
        self.status_scripts: dict[str, list[str]] = {}
        self.status_calls: list[str] = []
        # Стадия джобы для текста «ещё считаю». Пусто — берётся status.
        self.stages: dict[str, str] = {}
        # Пока событие не установлено, get_job ждёт: стрим успевает отдать прогресс.
        self.gate: asyncio.Event | None = None

    async def list_jobs(
        self, *, status: str | None = None, q: str | None = None
    ) -> list[dict[str, Any]]:
        self._raise()
        self.list_calls.append({"status": status, "q": q})
        if status is None:
            return list(self.jobs)
        # Джоба без поля status считается готовой.
        return [job for job in self.jobs if job.get("status", "succeeded") == status]

    async def create_job(self, filename: str, data: bytes) -> dict[str, Any]:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append((filename, data))
        job_id = self.upload_ids.get(filename) or f"job-{len(self.uploads)}-{filename}"
        return {"job_id": job_id, "status": self.upload_status}

    async def get_job(self, job_id: str) -> dict[str, Any]:
        self._raise()
        if self.gate is not None:
            await self.gate.wait()
        self.status_calls.append(job_id)
        script = self.status_scripts.get(job_id)
        if script is None:
            step = min(len(self.status_calls), len(self.status_script)) - 1
            status = self.status_script[step]
        else:
            step = min(self.status_calls.count(job_id), len(script)) - 1
            status = script[step]
        body: dict[str, Any] = {"job_id": job_id, "status": status}
        if job_id in self.stages:
            body["stage"] = self.stages[job_id]
        elif self.stages.get("") :
            body["stage"] = self.stages[""]
        return body

    async def get_summary(self, job_id: str) -> tuple[dict[str, Any], str]:
        self._raise()
        return self.summary, self.summary_etag

    async def get_context(self, job_id: str) -> dict[str, Any]:
        self._raise()
        self.context_calls.append(job_id)
        if self.context is None:
            raise ParserError(404, "not_found")
        return self.context

    async def head_catalog_etag(self, job_id: str) -> str:
        self._raise()
        self.head_calls.append(job_id)
        return self.head_etag or self.book_etag

    async def get_axes(self, job_id: str) -> tuple[dict[str, Any], str]:
        self._raise()
        self.axes_calls += 1
        if self.axes_error is not None:
            raise self.axes_error
        return {
            "schema_version": "catalog-1",
            "page_marker": "CATALOG_PAGE",
            "total": 99,
            "axes": self.axes,
            "rows": [{"row_key": "DISCARD_ROW", "label": "discard"}],
        }, self.book_etag

    async def list_rows(self, job_id: str) -> list[dict[str, Any]]:
        self._raise()
        self.list_row_calls.append(job_id)
        if job_id in self.rows:
            return [dict(row) for row in self.rows[job_id]]
        seen: set[str] = set()
        ordered: list[dict[str, Any]] = []
        for (found_id, _query), page in self.pages.items():
            if found_id != job_id:
                continue
            for row in page.get("rows") or []:
                key = str(row.get("row_key"))
                if key in seen:
                    continue
                seen.add(key)
                ordered.append(row)
        return ordered

    async def search_rows(self, job_id: str, q: str, *, limit: int = 8) -> dict[str, Any]:
        self._raise()
        self.catalog_calls.append({"job_id": job_id, "q": q, "limit": limit})
        found = self.pages.get((job_id, q.casefold()))
        if found is None:
            return {
                "schema_version": "catalog-1",
                "page_marker": "CATALOG_PAGE",
                "total": 0,
                "rows": [],
            }
        return found

    async def get_observations(
        self,
        job_id: str,
        *,
        row_key: str,
        period_ids: list[str] | None = None,
        precedent_depth: int = 0,
        limit: int = 24,
    ) -> dict[str, Any]:
        error = self.observation_errors.get((job_id, row_key))
        if error is not None:
            self.observation_calls.append(
                {
                    "job_id": job_id,
                    "row_key": row_key,
                    "period_ids": list(period_ids or []),
                    "precedent_depth": precedent_depth,
                    "limit": limit,
                }
            )
            raise error
        self._raise()
        self.observation_calls.append(
            {
                "job_id": job_id,
                "row_key": row_key,
                "period_ids": list(period_ids or []),
                "precedent_depth": precedent_depth,
                "limit": limit,
            }
        )
        rows = [dict(item) for item in self.observations.get((job_id, row_key), [])]
        if period_ids:
            rows = [item for item in rows if item.get("period_id") in period_ids]
        if precedent_depth:
            for item in rows:
                formula = dict(item.get("formula") or {})
                fingerprint = "class" in formula and not formula.get("class")
                if not formula.get("precedents") and not fingerprint:
                    formula["precedents"] = [{"cell": "A1", "row_key": "prec"}]
                item["formula"] = formula
        truncated = self.force_truncated or len(rows) > limit
        return {"observations": rows[:limit], "truncated": truncated}

    async def trace(
        self, job_id: str, origin: str, *, direction: str, depth: int = 2
    ) -> dict[str, Any]:
        self.trace_calls.append(
            {"job_id": job_id, "origin": origin, "direction": direction, "depth": depth}
        )
        error = self.trace_error
        if isinstance(error, dict):
            found = error.get((job_id, origin))
            if found is not None:
                raise found
        elif error is not None:
            raise error
        self._raise()
        # Трассы по направлениям: ключ с третьим элементом; без него — трасса зависимых (как было).
        found = self.direction_traces.get((job_id, origin, direction))
        if found is not None:
            return found
        return self.traces.get((job_id, origin), {"nodes": []})

    async def ready(self) -> bool:
        if self.error:
            raise self.error
        return self.ready_ok

    def _raise(self) -> None:
        if self.error is not None:
            raise self.error


def _spread(leader: str, keys: list[str], top: float) -> dict[str, float]:
    """Вероятности: у лидера ``top``, остаток поровну между остальными."""
    rest = (1.0 - top) / max(len(keys) - 1, 1)
    return {key: (top if key == leader else rest) for key in keys}


def _is_row_meaning(questions: dict[str, tuple[str, dict[str, str]]]) -> bool:
    # ``words`` — ответ на меню словами (``pick_by_words``): тот же порядок, что у строки по смыслу.
    return bool(questions) and all(
        name in ("row", "verify", "words") or name.startswith("row_") for name in questions
    )


def _scripted_for_rows(queue: list[Any], questions: dict[str, Any]) -> bool:
    head = queue[0] if queue else None
    return isinstance(head, dict) and set(questions) <= set(head)


class _More:
    """Запланированный шаг цикла «какой ещё показатель» в очереди ``FakeRanker``."""

    def __init__(self, key: str, probabilities: dict[str, float], *, fail: bool = False) -> None:
        self.key = key
        self.probabilities = probabilities
        self.fail = fail


class _Plan:
    """Запланированный верный план ролей по подписям строк (не по их порядку в запросе)."""

    def __init__(self, roles: dict[str, str], together: str, top: float) -> None:
        self.roles = roles
        self.together = together
        self.top = top


class FakeRanker:
    # Все ``FakeRanker`` текущего теста: ``conftest`` проверяет в конце, что цикл «какой ещё»
    # спросил ровно столько, сколько тест запланировал.
    instances: list[FakeRanker] = []

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        # Проверки «тот же предмет» (``same_subject_checks``), которые тест не задал.
        self.subject_checks: list[str] = []
        self._queue: list[Any] = []
        # «Больше нет» после шагов ``push_route``: цикл мог его не спросить, очередь он не занимает.
        self._auto_none = 0
        self._where: dict[int, str] = {}
        FakeRanker.instances.append(self)

    def _put(self, item: Any) -> None:
        """В очередь; откуда запланировано (файл:строка теста) — для сообщения об остатке."""
        frame = sys._getframe(1)
        while frame.f_code.co_filename == __file__:
            frame = frame.f_back
        name = os.path.basename(frame.f_code.co_filename)
        self._where[id(item)] = f"{name}:{frame.f_lineno}"
        self._queue.append(item)

    def unused(self) -> list[str]:
        """Запланированные ответы, которых код не спросил: ключи вопросов или тип записи."""
        return [
            f"{self._where.get(id(item), '?')} "
            + (",".join(sorted(item)) if isinstance(item, dict) else type(item).__name__)
            for item in self._queue
        ]

    def push(
        self,
        key: str,
        probabilities: dict[str, float],
        sheets: float = 0.0,
        hold: float = 0.0,
    ) -> FakeRanker:
        self._put((key, probabilities, sheets, hold))
        return self

    def fail(self) -> FakeRanker:
        self._put("boom")
        return self

    def push_metric(
        self,
        metric: str,
        probabilities: dict[str, float],
        *,
        kind: str = "metric",
        kind_probabilities: dict[str, float] | None = None,
    ) -> FakeRanker:
        """Ответ на два вопроса хода метрики: ``kind`` (metric/other) и ``metric``."""
        kind_probabilities = kind_probabilities or (
            {"metric": 0.90, "other": 0.05} if kind == "metric" else {"metric": 0.05, "other": 0.90}
        )
        self._put({"kind": (kind, kind_probabilities), "metric": (metric, probabilities)})
        return self

    def push_metric_parts(
        self,
        parts: list[tuple[str, dict[str, float]]],
        winner: tuple[str, dict[str, float]] | None,
        *,
        kind: str = "metric",
    ) -> FakeRanker:
        """Два запроса хода метрики больше 26 вариантов: ``kind`` + части, затем ``metric``."""
        first: dict[str, Any] = {"kind": (kind, {"metric": 0.90, "other": 0.05})}
        for number, part in enumerate(parts, start=1):
            first[f"metric_{number}"] = part
        self._put(first)
        if winner is not None:
            # ``None``: второй вопрос не уместится в протокол и не будет задан.
            self._put({"metric": winner})
        return self

    def push_answers(self, answers: dict[str, tuple[str, dict[str, float]]]) -> FakeRanker:
        """Сырой ответ на один запрос ``choose_many``: ``{имя вопроса: (выбор, вероятности)}``."""
        self._put(answers)
        return self

    def push_route(
        self,
        kind: str,
        *,
        kind_top: float = 0.90,
        kind_probabilities: dict[str, float] | None = None,
        then: str = "none",
        operation: str = "none",
        operation_probabilities: dict[str, float] | None = None,
        metric: str | None = None,
        metric_probabilities: dict[str, float] | None = None,
        metric2: str | None = None,
        metric2_probabilities: dict[str, float] | None = None,
        more: list[str] | None = None,
        loop: bool | None = None,
    ) -> FakeRanker:
        """Ответ роутера (один запрос ``kind`` + ``then`` + ``operation`` + ``metric``) и цикла.

        ``operation``: вид операции (по умолчанию ``none``, как у обычного чтения значений).

        ``loop``: может ли быть цикл. По умолчанию — когда вид показательный, меню видов или
        заданы шаги. После шагов ставится «больше нет» (``auto``): цикл, который спросил больше,
        роняет тест (пустая очередь — ошибка, не молчаливое «больше нет»); заданный шаг, которого
        код не спросил, — ошибка в конце теста. Цикла точно нет — ``loop=False``.

        Вероятности ``kind`` и ``then``: лидер получает ``kind_top``, остаток делится поровну.
        ``metric`` не задан: этого вопроса в ответе нет (нет сервиса анализа).
        ``metric2`` и ``more``: что ответит цикл «какой ещё показатель» по шагам (``push_more``),
        после них — «больше нет». ``metric2_probabilities`` — вероятности первого шага цикла.
        """
        kinds = ["metric", "why", "compare", "row", "overview", "books", "other"]
        thens = ["none", "metric", "why", "compare"]
        operations = ["none", "change", "change_percent", "ratio", "share", "first", "sum"]
        answers: dict[str, tuple[str, dict[str, float]]] = {
            "kind": (kind, kind_probabilities or _spread(kind, kinds, kind_top)),
            "then": (then, _spread(then, thens, 0.90)),
            "operation": (
                operation,
                operation_probabilities or _spread(operation, operations, 0.90),
            ),
        }
        if metric is not None:
            answers["metric"] = (metric, metric_probabilities or {metric: 0.90})
        self._put(answers)
        steps = [metric2] if metric2 else []
        steps += list(more or [])
        if loop is None:
            loop = (
                bool(steps)
                or kind in ("metric", "why", "compare")
                or kind_probabilities is not None
            )
        if loop:
            for number, key in enumerate(steps):
                self.push_more(key, metric2_probabilities if number == 0 and metric2 else None)
            self._auto_none += 1
        return self

    def push_plan(
        self, roles: dict[str, str], *, together: str = "separate", top: float = 0.90
    ) -> FakeRanker:
        """План ролей от CLM по подписям: ``{"Аренда": "compared", "Итого": "base"}``.

        Ключ — подпись строки из состояния запроса (``routing.roles_state``), при одинаковых
        подписях ``"подпись|лист"``; строка, которой нет в плане, получает ``mention``."""
        self._put(_Plan(dict(roles), together, top))
        return self

    def _answer_plan(
        self, state: str, questions: dict[str, tuple[str, dict[str, str]]]
    ) -> dict[str, Choice]:
        item = self._queue.pop(0)
        assert isinstance(item, _Plan)
        rows: list[tuple[str, str]] = []
        for line in state.split("Строки:\n", 1)[1].splitlines():
            label = line.split("«", 1)[1].split("»", 1)[0]
            sheet = line.split("лист «", 1)[1].split("»", 1)[0] if "лист «" in line else ""
            rows.append((label, sheet))
        answers: dict[str, Choice] = {}
        for number, (label, sheet) in enumerate(rows, start=1):
            role = item.roles.get(f"{label}|{sheet}") or item.roles.get(label) or "mention"
            answers[f"role_{number}"] = Choice(
                role, _spread(role, ["base", "compared", "mention"], item.top)
            )
        if "together" in questions:
            answers["together"] = Choice(
                item.together, _spread(item.together, ["separate", "together"], item.top)
            )
        return answers

    def push_roles(
        self, roles: list[str], *, together: str = "separate", top: float = 0.90
    ) -> FakeRanker:
        """Ответ на запрос плана ролей: роль каждой строки в порядке кандидатов
        (``base``, ``compared``, ``mention``) и, от трёх строк, «вместе или по отдельности».

        ``top`` — вероятность лидера: ниже порога (0.4) план неуверен, и код уточняет."""
        answers: dict[str, tuple[str, dict[str, float]]] = {
            f"role_{number}": (role, _spread(role, ["base", "compared", "mention"], top))
            for number, role in enumerate(roles, start=1)
        }
        if len(roles) >= 3:
            answers["together"] = (together, _spread(together, ["separate", "together"], top))
        self._put(answers)
        return self

    def push_more(
        self, key: str | None = None, probabilities: dict[str, float] | None = None
    ) -> FakeRanker:
        """Следующий шаг цикла «какой ещё»: показатель ``key``; без ``key`` — «больше нет»."""
        if key is None:
            self._put(_More(MORE_NONE, {MORE_NONE: 0.90}))
        else:
            self._put(_More(key, probabilities or {key: 0.90}))
        return self

    def fail_more(self) -> FakeRanker:
        """Следующий шаг цикла «какой ещё» — сбой CLM."""
        self._put(_More("", {}, fail=True))
        return self

    def _answer_more(self, questions: dict[str, tuple[str, dict[str, str]]]) -> dict[str, Choice]:
        """Ответ на шаг цикла: показатель из начала очереди или «больше нет»."""
        if self._queue and isinstance(self._queue[0], _More):
            item = self._queue.pop(0)
        else:
            assert self._auto_none > 0, (
                "цикл «какой ещё показатель» спросил, а ответ в очереди не задан "
                "(``push_more()`` — «больше нет»)"
            )
            self._auto_none -= 1
            item = _More(MORE_NONE, {MORE_NONE: 0.90})
        if item.fail:
            raise ModelError("boom")
        key, probabilities = item.key, item.probabilities
        answers: dict[str, Choice] = {}
        for name, (_text, criteria) in questions.items():
            # Часть списка без этого показателя отвечает «больше нет» (как лидер своей части).
            if key in criteria:
                answers[name] = Choice(key, dict(probabilities))
            else:
                answers[name] = Choice(MORE_NONE, {MORE_NONE: 0.90})
        return answers

    async def choose_many(
        self, state: str, questions: dict[str, tuple[str, dict[str, str]]]
    ) -> dict[str, Choice]:
        for _text, criteria in questions.values():
            if len(criteria) > MAX_OPTIONS:
                # Как настоящий клиент: больше вариантов в вопросе протокол не принимает.
                raise TooManyOptionsError("too_many_options")
        if (
            questions
            and all(name.startswith("role_") or name == "together" for name in questions)
            and self._queue
            and isinstance(self._queue[0], _Plan)
        ):
            self.calls.append(
                {
                    "state": state,
                    "questions": {name: dict(item[1]) for name, item in questions.items()},
                    "criteria": {},
                }
            )
            return self._answer_plan(state, questions)
        if (
            questions and set(questions) <= {"different_period", "outside_pair"}
            and not (
                self._queue and isinstance(self._queue[0], dict)
                and set(questions) & self._queue[0].keys()
            )
        ):
            # Existing scripted routing tests model a confirmed continuation with no explicit
            # change. Dedicated reference tests supply yes/no/unclear/transport explicitly.
            return {name: Choice("no", {"no": 0.99, "yes": 0.01}) for name in questions}
        quiet = {
            "book_formula": "value", "prior_subject": "own", "named_row": "unclear",
            "book_open": "data", "row_wanted": getattr(self, "row_wanted", "show"),
            "own_limit": getattr(self, "own_limit", "none"), "limit_change": "limit",
            "limit_named": "limit",
            "check_asked": "check" if hasattr(self, "reconcile") else "other",
            "reconcile": getattr(self, "reconcile", "other"),
            "enough": getattr(self, "enough", "other"),
            "extremum_kind": "unclear",
        }
        if len(questions) == 1 and (slot := next(iter(questions))) in quiet and not (
            self._queue and isinstance(self._queue[0], dict) and slot in self._queue[0]
        ):
            # Тест эти вопросы не задал: спрашивают число, предмет свой. Очередь не тронута.
            return {slot: Choice(quiet[slot], {quiet[slot]: 0.99})}
        if (
            questions and all(name.isdigit() for name in questions)
            and "нужны те же, что в прошлом запросе" in questions["0"][0]
            and not (self._queue and isinstance(self._queue[0], dict)
                     and set(questions) <= self._queue[0].keys())
        ):
            # Как у проверок выше: тест, не знающий о реплике, получает «нет» — новый предмет
            # (так ход шёл до проверки). Вызов записан: тест видит, что он был.
            self.subject_checks.append(state)
            return {name: Choice("no", {"no": 0.99, "yes": 0.01}) for name in questions}
        if _is_row_meaning(questions) and not _scripted_for_rows(self._queue, questions):
            # Строка по смыслу (фаза 6б): ответ на неё тест задаёт явно (``push_answers``).
            # Не задал — CLM «недоступна», и ход идёт прежним путём перевода. Очередь не тронута:
            # в ней ответы на другие вопросы хода; в ``calls`` такой запрос не попадает.
            raise ModelError("row meaning not scripted")
        if questions and all(name.split("_")[0] == "more" for name in questions):
            self.calls.append(
                {
                    "state": state,
                    "questions": {name: dict(item[1]) for name, item in questions.items()},
                    "criteria": {},
                }
            )
            return self._answer_more(questions)
        self.calls.append(
            {
                "state": state,
                "questions": {name: dict(item[1]) for name, item in questions.items()},
                # Варианты метрик: так же, как у обычного вызова, их читают тесты.
                "criteria": dict(questions.get("metric", ("", {}))[1]),
            }
        )
        if not self._queue or isinstance(self._queue[0], _Plan):
            return {
                name: Choice(next(iter(criteria), ""), {key: 0.01 for key in criteria})
                for name, (_text, criteria) in questions.items()
            }
        item = self._queue.pop(0)
        if item == "boom":
            raise ModelError("boom")
        assert isinstance(item, dict), "в очереди ответ на choose, а вызван choose_many"
        if "operation" in questions and "operation" not in item and {"kind", "then"} <= set(item):
            # Тест, не знающий про операцию, отвечает на неё «нет»: старые тесты правки не просят.
            keys = list(questions["operation"][1])
            item = {**item, "operation": ("none", _spread("none", keys, 0.90))}
        assert "operation" in questions or "operation" not in item, (
            "в очереди ответ на вопрос ``operation``, которого код не задал"
        )
        return {name: Choice(key, dict(probs)) for name, (key, probs) in item.items()}

    async def choose(
        self,
        state: str,
        criteria: dict[str, str],
        *,
        ask_act: bool = False,
        ask_hold: bool = False,
    ) -> Choice:
        self.calls.append(
            {
                "state": state,
                "criteria": dict(criteria),
                "ask_act": ask_act,
                "ask_hold": ask_hold,
            }
        )
        if not self._queue or isinstance(self._queue[0], _Plan):
            probs = {name: 0.01 for name in criteria}
            first = next(iter(criteria), "intro")
            return Choice(
                first,
                probs,
                sheets=0.0 if ask_act else None,
                hold=0.0 if ask_hold else None,
            )
        item = self._queue.pop(0)
        if item == "boom":
            raise ModelError("boom")
        key, probabilities, sheets, hold = item
        return Choice(
            key,
            probabilities,
            sheets=sheets if ask_act else None,
            hold=hold if ask_hold else None,
        )


def cells_from_citations(parser: FakeParser, fas: FakeFas, job_ids: list[str]) -> None:
    """Ячейки книги, на которые ссылается сервис анализа, - в книге подделки парсера.

    Агент доказывает единицы показателя по самим ячейкам; книга без процитированных ячеек
    нереальна. Ячейки, уже записанные тестом, не трогаем.
    """
    scales = {None: "", 1: "unit", 1000: "k", 1000000: "m"}
    # Ответ после решения человека (``after_decision``) цитирует те же ячейки книги.
    sources = [(job, analysis) for job in job_ids
               for analysis in [*fas.analyses.values(), *fas.after_decision.values()]]
    sources += [(job, analysis) for (job, _name), analysis in fas.job_analyses.items()]
    added: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for job, analysis in sources:
        for item in (analysis or {}).get("citations") or []:
            key = (job, str(item.get("row_key") or ""))
            if not key[1] or key in parser.observations:
                continue
            factor = item.get("scale_factor")
            added.setdefault(key, {})[str(item.get("period_id"))] = observation(
                key[1], str(item.get("period_id")), str(item.get("value")),
                str(item.get("cell") or ""), scale_factor=factor,
                scale=scales.get(factor, ""), normalized=item.get("normalized_value"),
            )
    for key, items in added.items():
        parser.observations[key] = list(items.values())


class FakeFas:
    """Сервис анализа: заданные ответы и запись вызовов.

    ``pending`` — сколько первых вызовов ``ratios``/``questions`` ответят ``FasPending``.
    ``error`` — исключение для всех вызовов (например, ``FasError(409, "...")``).
    ``decision_outcome`` — исход, который вернёт ``submit_decisions`` вместо ``accepted``;
    ``decision_error`` — исключение вместо исхода. Любое отправленное решение попадает
    в ``decisions`` (а ключ — в ``decision_keys``), но сервис «принимает» его
    (``after_decision`` вступает в силу) только при ``accepted``.
    ``ratio_error_after_decision`` — ошибка пересчёта, которая начинается после принятого решения.
    """

    def __init__(self) -> None:
        self.metrics: dict[str, dict[str, Any]] = {}
        self.analyses: dict[str, dict[str, Any]] = {}
        # Ответы и сбои ``ratios`` по книге: сравнение книг считает каждую отдельно.
        self.job_analyses: dict[tuple[str, str], dict[str, Any]] = {}
        self.job_errors: dict[str, FasError] = {}
        self.question_list: list[dict[str, Any]] = []
        self.pending = 0
        # 202, который не успевает за OP_WAIT: ratios поднимает FasOperationHeld, не считая.
        self.hold_op = False
        self.op_id = "op-1"
        self.op_status = "running"
        self.op_body: dict[str, Any] = {}
        self.operation_gets: list[str] = []
        self.cancel_calls: list[str] = []
        self.missing_operation = False
        self.error: FasError | None = None
        self.decision_error: FasError | None = None
        self.decision_outcome: DecisionOutcome | None = None
        # Очередь исходов на следующие вызовы. ``None`` в очереди — обычное ``accepted``.
        self.decision_script: list[DecisionOutcome | None] = []
        self.ratio_error_after_decision: FasError | None = None
        self.decision_keys: list[str] = []
        self.metric_ids_calls: list[str] = []
        self.metric_calls: list[str] = []
        self.catalog_calls: list[str] = []
        # Сбой только каталога определений (``GET /v1/metrics``), остальные вызовы живы.
        self.catalog_error: Exception | None = None
        # Сколько первых вызовов каталога проходят до сбоя ``catalog_error``.
        self.catalog_ok_calls = 0
        self.ratio_calls: list[dict[str, Any]] = []
        self.question_calls: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        # Ход «почему»: трасса по метрике, замечания книги, названия правил и их сбои.
        self.traces: dict[str, dict[str, Any]] = {}
        self.trace_error: FasError | None = None
        self.findings_body: dict[str, Any] = {"items": []}
        self.findings_error: FasError | None = None
        self.titles: dict[str, str] = {}
        self.titles_error: FasError | None = None
        self.trace_calls: list[dict[str, Any]] = []
        self.findings_calls: list[str] = []
        self.title_calls: list[str] = []
        # Анализы, которые появляются после принятого решения (по метрике).
        self.after_decision: dict[str, dict[str, Any]] = {}
        self._decided = False

    def add_metric(self, metric_id: str, definition: str = "", unit: str | None = None) -> FakeFas:
        card: dict[str, Any] = {"id": metric_id, "definition": definition or metric_id}
        if unit is not None:
            card["unit"] = unit
        self.metrics[metric_id] = card
        return self

    def _check(self) -> None:
        if self.error is not None:
            raise self.error
        if self.pending > 0:
            self.pending -= 1
            raise FasPending(504, "deadline_exceeded")

    async def metric_ids(self, user: str) -> list[str]:
        self.metric_ids_calls.append(user)
        if self.error is not None:
            raise self.error
        return list(self.metrics)

    async def metric_registry(self, user: str) -> tuple[list[str], dict[str, str]]:
        return await self.metric_ids(user), await self.metric_catalog(user)

    async def metric_catalog(self, user: str) -> dict[str, str]:
        """Определения активных метрик одним вызовом, как ``GET /v1/metrics``."""
        self.catalog_calls.append(user)
        if self.catalog_error is not None and len(self.catalog_calls) > self.catalog_ok_calls:
            raise self.catalog_error
        if self.error is not None:
            raise self.error
        return {
            metric_id: card["definition"]
            for metric_id, card in self.metrics.items()
            if str(card.get("definition") or "").strip()
        }

    async def get_operation(self, user: str, operation_id: str) -> dict[str, Any]:
        self.operation_gets.append(operation_id)
        if self.missing_operation:
            raise FasError(404, "not_found")
        body = {"id": operation_id, "status": self.op_status}
        if self.op_body:
            body["result"] = dict(self.op_body)
        return body

    async def get_analysis(self, user: str, job_id: str, analysis_id: str) -> dict[str, Any]:
        self._check()
        return dict(self.analyses["dscr"])

    async def cancel_operation(self, user: str, operation_id: str) -> dict[str, Any]:
        self.cancel_calls.append(operation_id)
        self.op_status = "cancelled"
        return {"id": operation_id, "status": "cancelled"}

    async def metric(self, user: str, metric_id: str) -> dict[str, Any]:
        self.metric_calls.append(metric_id)
        if self.error is not None:
            raise self.error
        return dict(self.metrics[metric_id])

    async def ratios(
        self, user: str, job_id: str, metrics: list[str], *, key: str
    ) -> dict[str, Any]:
        self.ratio_calls.append(
            {"user": user, "job_id": job_id, "metrics": list(metrics), "key": key}
        )
        if self.hold_op:
            raise FasOperationHeld(self.op_id, time.time(), self.op_status)
        self._check()
        if job_id in self.job_errors:
            raise self.job_errors[job_id]
        if self._decided and self.ratio_error_after_decision is not None:
            raise self.ratio_error_after_decision
        if len(metrics) > 1:
            # Список: как сервис, один ответ со строками всех показателей, ``needs_input`` общий.
            parts = [
                self.job_analyses.get((job_id, name)) or self.analyses.get(name) for name in metrics
            ]
            merged: dict[str, Any] = {
                "analysis_id": "a-list",
                "result_data": {"ratios": []},
                "citations": [],
                "needs_input": [],
                "warnings": [],
            }
            for part in parts:
                if part is None:
                    continue
                merged["result_data"]["ratios"] += list(part["result_data"]["ratios"])
                merged["citations"] += list(part.get("citations") or [])
                merged["needs_input"] += list(part.get("needs_input") or [])
                merged["warnings"] += list(part.get("warnings") or [])
            return merged
        analysis = self.job_analyses.get((job_id, metrics[0])) if metrics else None
        if analysis is None:
            analysis = self.analyses.get(metrics[0]) if metrics else None
        if analysis is None:
            return {
                "analysis_id": "a-empty",
                "result_data": {"ratios": []},
                "citations": [],
                "needs_input": [],
            }
        return analysis

    async def questions(self, user: str, job_id: str) -> list[dict[str, Any]]:
        self.question_calls.append({"user": user, "job_id": job_id})
        self._check()
        return list(self.question_list)

    async def metric_trace(
        self, user: str, job_id: str, metric: str, *, variant: str | None = None
    ) -> dict[str, Any]:
        self.trace_calls.append(
            {"user": user, "job_id": job_id, "metric": metric, "variant": variant}
        )
        if self.trace_error is not None:
            raise self.trace_error
        return self.traces[metric]

    async def findings(self, user: str, job_id: str) -> dict[str, Any]:
        self.findings_calls.append(job_id)
        if self.findings_error is not None:
            raise self.findings_error
        return self.findings_body

    async def rule_titles(self, user: str) -> dict[str, str]:
        self.title_calls.append(user)
        if self.titles_error is not None:
            raise self.titles_error
        return dict(self.titles)

    async def review_expired_decision(self, user, job_id, body, *, started_at, after_seq):
        return False

    async def submit_decisions(
        self, user: str, job_id: str, decisions: list[dict[str, Any]], *,
        key: str, retain_snapshot=None,
    ) -> DecisionOutcome:
        if retain_snapshot is not None:
            await retain_snapshot(0)
        if self.decision_error is not None:
            raise self.decision_error
        self.decisions.append({"user": user, "job_id": job_id, "decisions": list(decisions)})
        self.decision_keys.append(key)
        if self.decision_script:
            scripted = self.decision_script.pop(0)
            if scripted is not None:
                return scripted
        elif self.decision_outcome is not None:
            return self.decision_outcome
        self._decided = True
        self.analyses.update(self.after_decision)
        return DecisionOutcome(
            status="accepted",
            results=tuple({"index": i, "status": "accepted"} for i, _ in enumerate(decisions)),
        )


class ScriptedModel:
    def __init__(self) -> None:
        self.queue: list[Any] = []
        self.seen: list[dict[str, Any]] = []

    def push_text(self, text: str) -> ScriptedModel:
        self.queue.append({"content": text, "tool_calls": []})
        return self

    def push_tools(self, calls: list[dict[str, Any]]) -> ScriptedModel:
        prepared = []
        for index, call in enumerate(calls):
            arguments = call.get("arguments") or {}
            prepared.append(
                {
                    "id": call.get("id") or f"call-{index}",
                    "name": call["name"],
                    "arguments": arguments,
                    "raw": json.dumps(arguments, ensure_ascii=False),
                    "error": call.get("error"),
                }
            )
        self.queue.append({"content": "", "tool_calls": prepared})
        return self

    def fail(self) -> ScriptedModel:
        self.queue.append("boom")
        return self

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.seen.append({"messages": messages, "tools": tools or []})
        if not self.queue:
            raise AssertionError("no script")
        item = self.queue.pop(0)
        if item == "boom":
            raise ModelError("boom")
        if not isinstance(item, dict):
            raise AssertionError(item)
        return item
