"""One fenced update of the v2 journal on an existing LangGraph checkpoint."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph._internal._constants import CONFIG_KEY_CHECKPOINTER
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.checkpoint.redis.util import to_storage_safe_str

from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.clients.lock import MemoryThreadLock, RedisThreadLock

# The active checkpoint ID is the generation of the entire journal, including
# previews, analyses and acknowledgements that leave the scenario ID unchanged.
# Check it and the lease on the same server that publishes the new checkpoint.
_PUBLISH = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('PTTL', KEYS[1]) <= 0 then
    return 0
end
if redis.call('GET', KEYS[2]) ~= KEYS[3] or redis.call('EXISTS', KEYS[3]) == 0 then
    return 0
end
if not redis.call('JSON.SET', KEYS[4], '$', ARGV[2], 'NX') then
    return 0
end
if tonumber(ARGV[3]) > 0 then
    redis.call('EXPIRE', KEYS[4], ARGV[3])
    redis.call('SET', KEYS[2], KEYS[4], 'EX', ARGV[3])
else
    redis.call('SET', KEYS[2], KEYS[4])
end
return 1
"""


class JournalWrite(BaseCheckpointSaver):
    """Per-call saver for a single check-node update, never shared with another turn."""

    def __init__(
        self, saver: BaseCheckpointSaver, lock: RedisThreadLock | MemoryThreadLock,
        key: str, token: str, parent: str, authorize: Callable[[], Awaitable[None]],
    ) -> None:
        super().__init__(serde=saver.serde)
        self.saver = saver
        self.lock = lock
        self.key = key
        self.token = token
        self.parent = parent
        self.authorize = authorize

    def config(self, config: RunnableConfig) -> RunnableConfig:
        # LangGraph supports a per-update saver. Never replace the shared graph's
        # checkpointer or serialize lease tokens into a checkpoint.
        return {
            **config,
            "configurable": {**config["configurable"], CONFIG_KEY_CHECKPOINTER: self},
        }

    def get_next_version(self, current, channel):
        return self.saver.get_next_version(current, channel)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple:
        saved = await self.saver.aget_tuple(config)
        if not saved or get_checkpoint_id(saved.config) != self.parent:
            raise Conflict("stale checkpoint")
        return saved

    async def aput_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
        task_id: str, task_path: str = "",
    ) -> None:
        # aupdate_state normally writes to the *parent* before calling aput.
        # The complete journal travels in the child. Never attach an uncommitted
        # journal (or a cancelled operation) to the visible parent as a pending write.
        if any(channel != "journal" for channel, _ in writes):
            raise Conflict("unexpected journal update")

    async def aput(
        self, config: RunnableConfig, checkpoint: Checkpoint,
        metadata: CheckpointMetadata, new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread = "v2_" + self.key
        if (
            config["configurable"]["thread_id"] != thread
            or config["configurable"].get("checkpoint_ns", "")
            or get_checkpoint_id(config) != self.parent
            or checkpoint["id"] == self.parent
        ):
            raise Conflict("wrong checkpoint parent")
        saver, lock = self.saver, self.lock
        if isinstance(saver, InMemorySaver) and isinstance(lock, MemoryThreadLock):
            await self.authorize()
            with lock.guarded(self.key, self.token) as held:
                if not held:
                    raise Conflict("lost lease")
                saved = saver.get_tuple({"configurable": {"thread_id": thread}})
                if not saved or get_checkpoint_id(saved.config) != self.parent:
                    raise Conflict("stale checkpoint")
                return saver.put(config, checkpoint, metadata, new_versions)
        if not isinstance(saver, AsyncRedisSaver) or not isinstance(lock, RedisThreadLock):
            raise Conflict("checkpoint and lease require matching storage")

        # Match the inline RedisJSON format of AsyncRedisSaver 0.5. Its normal
        # aput publishes checkpoint_latest unconditionally, even after a long delay.
        child = checkpoint["id"]
        document = json.dumps({
            "thread_id": thread,
            "run_id": "",
            "checkpoint_ns": to_storage_safe_str(""),
            "checkpoint_id": child,
            "parent_checkpoint_id": self.parent,
            "checkpoint_ts": time.time() * 1000,
            "checkpoint": saver._dump_checkpoint(checkpoint),
            "metadata": saver._dump_metadata(metadata),
            "has_writes": False,
            "source": metadata["source"],
            "step": metadata["step"],
        }, ensure_ascii=False, allow_nan=False)
        ttl = int((saver.ttl_config or {}).get("default_ttl", 0) * 60)
        await self.authorize()
        published = await saver._redis.eval(
            _PUBLISH, 4, lock.key(self.key),
            saver._make_redis_checkpoint_latest_key(thread, ""),
            saver._make_redis_checkpoint_key(thread, "", self.parent),
            saver._make_redis_checkpoint_key(thread, "", child),
            self.token, document, ttl,
        )
        if not published:
            raise Conflict("lost lease or stale checkpoint")
        return {"configurable": {
            "thread_id": thread, "checkpoint_ns": "", "checkpoint_id": child,
        }}
