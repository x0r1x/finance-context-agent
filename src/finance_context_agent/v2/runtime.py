"""Typed boundary between the model's proposed action and a server-issued tool context."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from finance_context_agent.v2.admission import Interpreted
from finance_context_agent.v2.tools.data_contract import TaskInput

BoundedText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)
]
Reference = Annotated[str, StringConstraints(min_length=1, max_length=160)]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Empty(Arguments):
    pass


class Open(Arguments):
    book_ref: Reference


class Clarify(TaskInput):
    question: BoundedText
    slot: Literal[
        "book",
        "sheet",
        "row",
        "period",
        "scenario",
        "method",
        "other",
        "phase",
        "perimeter",
        "report",
        "basis",
    ] = "other"


class ScopedClarify(Clarify, Interpreted):
    pass


class Part(Arguments):
    quote: BoundedText
    refs: list[Reference] = Field(default_factory=list, max_length=32)
    missing: bool = False


class Finish(Arguments):
    parts: list[Part] = Field(min_length=1, max_length=16)


@dataclass
class ToolContext:
    parser: Any
    registry: Any
    fas: Any
    settings: Any
    client: str
    user_id: str
    thread_id: str
    job_id: str
    state: dict[str, Any]
    question: str
    turn_id: str
    call_id: str
    action_key: str
    task: dict = field(default_factory=dict)


Executor = Callable[[str, dict, ToolContext], Awaitable[dict]]
Definition = tuple[type[BaseModel], str]


def canonical(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def token(prefix: str, *material: Any) -> str:
    return prefix + hashlib.sha256(canonical(material).encode()).hexdigest()[:24]


class ToolRegistry:
    def __init__(self):
        self.specs: dict[str, Definition] = {
            "list_books": (Empty, "List books available to this user; returns book references."),
            "open_book": (Open, "Open the selected book_ref from list_books."),
            "clarify": (
                Clarify,
                "Укажи slot: что именно должен выбрать пользователь. "
                "Уточняй только после проверки доступного контекста; не утверждай ответ.",
            ),
            "finish": (
                Finish,
                "Return ordered answer parts. Copy exact contiguous quotes of the "
                "user question that jointly cover it. Use server-issued fact refs from this "
                "turn. Mark an unproven part missing; never supply answer text.",
            ),
        }
        self.handlers: dict[str, Executor] = {}
        self.pin_findings = None
        self.resume: Callable[[ToolContext], Awaitable[dict | None]] | None = None

    def register(self, specs: dict[str, Definition], executor: Executor):
        if self.specs.keys() & specs.keys():
            raise ValueError("Duplicate v2 tool")
        self.specs.update(specs)
        self.handlers.update(dict.fromkeys(specs, executor))

    def schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": model.model_json_schema(),
                },
            }
            for name, (model, description) in self.specs.items()
        ]


def configured_tools(*, scoped: bool = False) -> ToolRegistry:
    from finance_context_agent.v2.tools.analysis import (
        analysis_specs,
        execute_analysis,
        pin_rendered_findings,
        resume_analysis,
    )
    from finance_context_agent.v2.tools.data import data_specs, execute_data

    result = ToolRegistry()
    if scoped:
        result.specs["clarify"] = (ScopedClarify, result.specs["clarify"][1])
    result.register(data_specs(scoped=scoped), partial(execute_data, scoped=scoped))
    result.register(analysis_specs(), execute_analysis)
    result.pin_findings = pin_rendered_findings
    result.resume = resume_analysis
    return result
