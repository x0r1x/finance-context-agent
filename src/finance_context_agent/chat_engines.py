"""Выбор владельца диалога под общей блокировкой клиента, пользователя и потока."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from finance_context_agent.session import interrupts_of, next_nodes

Engine = Literal["legacy", "v2"]
_SCHEMAS = {"legacy": "1", "v2": "1"}


def _binding(engine: Engine) -> dict[str, str]:
    return {"engine": engine, "schema": _SCHEMAS[engine]}


def _exists(snapshot: Any) -> bool:
    # У паузы, незавершённого хода или приёма файла может ещё не быть сообщений.
    return bool(
        snapshot.values or next_nodes(snapshot) or interrupts_of(snapshot)
        or getattr(snapshot, "created_at", None)
    )


@dataclass(frozen=True)
class Session:
    engine: Engine
    graph: Any
    config: dict[str, Any]
    snapshot: Any

    async def pin(self) -> None:
        if not _exists(self.snapshot):
            # Оба графа завершаются в check. Запись не запускает ни один из них.
            await self.graph.aupdate_state(
                self.config, {"session_binding": _binding(self.engine)}, as_node="check",
            )


async def select_session(
    legacy: Any, v2: Any, config: dict[str, Any], default: Engine,
) -> Session | None:
    """Один срок жизни у назначения и данных. Несовместимую сессию не перезаписываем."""
    options = config["configurable"]
    v2_config = {
        **config,
        "configurable": {**options, "thread_id": "v2_" + options["thread_id"]},
    }
    old = Session("legacy", legacy, config, await legacy.aget_state(config))
    new = Session("v2", v2, v2_config, await v2.aget_state(v2_config))
    saved = [s for s in (old, new) if _exists(s.snapshot)]
    if not saved:
        return new if default == "v2" else old
    if len(saved) != 1:
        return None
    session = saved[0]
    values = session.snapshot.values
    if session.engine == "legacy" and "session_binding" not in values:
        return session
    if values.get("session_binding") != _binding(session.engine):
        return None
    return session
