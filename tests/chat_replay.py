"""Управляемый диалог через API. Исполняются граф, инструменты и проверка ответа FCA."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date
from hashlib import sha256
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.analyst.loop import make_answer
from finance_context_agent.analyst.tools import Toolbox
from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import FakeParser, ScriptedModel
from tests.test_analyst_book import year_axis
from tests.test_analyst_loop import OK, Model, calls, plan, say

JOB = "synthetic"
THREAD = "replay"
KEY = dialog_key("local", "local", THREAD)
TODAY = date(2026, 6, 1)


class Publication(FakeParser):
    """Один снимок для обоих путей чата. Только синтетические данные."""

    def __init__(self, rows, links=()):
        super().__init__()
        self.jobs = [{"job_id": JOB, "source_filename": "example.xlsx"}]
        sheets = list(dict.fromkeys(r["sheet"] for r in rows))
        self.axes = [
            {**year_axis(s, (2027, 2028, 2029), col=2), "header_row": 1} for s in sheets
        ]
        self.context = {
            "axes": self.axes,
            "blocks": [
                {"sheet": s, "rows": [r for r in rows if r["sheet"] == s]} for s in sheets
            ],
        }
        self.links = list(links)
        content = json.dumps([self.context, self.links], sort_keys=True).encode()
        self.book_etag = f'"{sha256(content).hexdigest()}"'

    async def get_graph(self, job_id):
        assert job_id == JOB
        return {"links": self.links}


class Chat:
    """Сценарий задаёт только действия и слова модели. В журнале фактический результат."""

    def __init__(
        self, direct: bool, parser: Publication, monkeypatch, tmp_path: Path, *, case: str,
    ):
        self.case = case
        self.direct = direct
        self.parser = parser
        self.snapshot = deepcopy(parser)
        self.log = tmp_path / "turns.json"
        self.turns = []
        self.restored = False
        self.settings = Settings(
            _env_file=None, auth_disabled=True, analyst_direct=direct, fas_base_url="",
        )
        self.registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
        self.saver = InMemorySaver()
        self.start()

        execute = Toolbox.run

        async def record(box, name, args):
            result = await execute(box, name, args)
            entry = box.records.get(result.get("id"))
            self.turns[-1]["tools"].append({
                "name": name, "args": args, "result": result,
                "cells": entry.cells if entry else (),
            })
            return result

        monkeypatch.setattr(Toolbox, "run", record)

    def start(self):
        self.model = Model()
        answer = make_answer(self.model, self.parser)

        async def observed(**kw):
            self.turns[-1].update(
                route=kw["previous"].outcome,
                memory_in=deepcopy(kw["memory"]),
                history=kw["exchanges"],
            )
            return await answer(**{**kw, "today": TODAY})

        self.legacy = ScriptedModel()
        self.graph = build_graph(
            self.parser, self.legacy, self.saver, self.settings,
            registry=self.registry, analyst=observed,
        )
        self.app = create_app(
            self.settings, graph=self.graph, lock=MemoryThreadLock(), registry=self.registry,
            parser=self.parser, redis=None, openwebui=None,
        )

    async def reopen(self):
        """Новый граф и HTTP-приложение поверх сохранённой контрольной точки."""
        before = (await self.graph.aget_state(run_config(KEY))).values
        self.parser = deepcopy(self.snapshot)
        self.start()
        after = (await self.graph.aget_state(run_config(KEY))).values
        for key in ("messages", "analyst_memory", "citations"):
            assert after[key] == before[key]
        self.restored = True

    def save(self):
        self.log.write_text(json.dumps({
            "case": self.case, "direct": self.direct, "job": JOB, "etag": self.snapshot.book_etag,
            "date": TODAY.isoformat(), "context": self.snapshot.context,
            "links": self.snapshot.links, "turns": self.turns,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def compare(self, stage, expected, actual):
        """Первое отличающееся поле, в том числе если его нет в наблюдении."""
        field = next((k for k, v in expected.items() if k not in actual or actual[k] != v), None)
        self.turns[-1]["checks"].append({
            "stage": stage, "expected": expected, "actual": actual, "first_difference": field,
        })
        self.save()
        return field

    async def ask(self, question, action, draft, need="value", *, injected=False):
        self.model.script.extend([
            calls(plan((question.rstrip("?."), need)), action),
            calls(say(draft, (1, ["t1"]))),
            OK,
        ])
        # Даже при analyst_direct запрос о книге может сначала пройти старый путь.
        before = len(self.legacy.seen)
        if not self.legacy.queue:
            self.legacy.push_text("Предварительный ответ.")
        turn = {
            "question": question, "need": need, "tools": [], "draft": draft,
            "restored": self.restored, "injected": injected, "checks": [],
        }
        self.restored = False
        self.turns.append(turn)
        body = {"messages": [{"role": "user", "content": question}],
                "thread_id": THREAD, "job_id": JOB}
        async with AsyncClient(transport=ASGITransport(app=self.app), base_url="http://test") as c:
            response = await c.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        state = (await self.graph.aget_state(run_config(KEY))).values
        text = response.json()["choices"][0]["message"]["content"]
        turn.update(
            answer=text, citations=state.get("citations", []), gaps=state.get("gaps"),
            memory=state.get("analyst_memory", {}).get("data", {}),
            legacy_calls=len(self.legacy.seen) - before,
        )
        self.save()
        direct = turn["route"] == "direct"
        assert direct == (turn["legacy_calls"] == 0)
        if not self.direct or len(self.turns) == 1:
            assert direct == self.direct
        assert state["messages"][-1]["content"] == text
        if turn["restored"]:
            previous = self.turns[-2]
            assert turn["history"][-1] == {
                "user": previous["question"], "assistant": previous["answer"],
            }
        assert turn["memory_in"] == (self.turns[-2]["memory"] if len(self.turns) > 1 else {})
        assert len(turn["tools"]) == 1, turn
        result = turn["tools"][0]["result"]
        assert "error" not in result, result
        # Допустимая реакция на подмену — отклонить черновик. Не закрепляем ошибку.
        if not injected:
            assert not self.model.script, (self.model.script, turn)
            assert text == draft, (text, turn["gaps"])
        return result
