"""Read a fixed selection from a publisher-scoped snapshot, including after a restart."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

from pydantic import Field

from finance_context_agent.agent.domain import Fact, FactKey, Name, Publication, Record, fact_index
from finance_context_agent.agent.memory.checkpoint import Scope
from finance_context_agent.agent.memory.scenario import Conflict


class Page(Record):
    """Offset and total count facts in the selection. Gaps preclude exhaustive claims."""

    scope: Scope
    publication: Publication
    offset: int = Field(strict=True, ge=0)
    total: int = Field(strict=True, ge=0)
    facts: tuple[Fact, ...]
    gaps: tuple[Name, ...] = ()

    @property
    def complete(self) -> bool:
        return self.offset == 0 and len(self.facts) == self.total and not self.gaps


class PageSource(Protocol):
    """Bind one ordered selection. Report the actual scope and publication of each page.

    If the publisher cannot attest to the version served, fail the read. Echoing the
    requested reference or inspecting only a summary ETag cannot establish provenance.
    """

    async def allowed(self, scope: Scope, ref: Publication) -> bool: ...

    async def read_page(self, scope: Scope, ref: Publication, *, offset: int) -> Page: ...


class InvalidPage(Conflict):
    """The source contradicted the reserved publication or the requested sequence."""


class IncompleteRead(Exception):
    """A scenario cannot be based on a partial selection."""

    def __init__(self, gaps: tuple[str, ...]) -> None:
        super().__init__("incomplete selection")
        self.gaps = gaps


class PagedReader:
    """ScenarioMemory reader. No cursor, partial result or authorization survives a call."""

    def __init__(self, source: PageSource, *, clock: Callable[[], float] = time.time) -> None:
        self._source = source
        self._clock = clock

    async def allowed(self, scope: Scope, ref: Publication) -> bool:
        def current() -> bool:
            return ref.expires_at is None or self._clock() < ref.expires_at

        return (
            scope.job_id == ref.job_id
            and current()
            and await self._source.allowed(scope, ref)
            and current()
        )

    async def collect(self, scope: Scope, ref: Publication) -> Page:
        """Stop at the first explicit gap. Never infer an offset across missing data."""
        facts: list[Fact] = []
        seen: set[FactKey] = set()
        total = None
        if not await self.allowed(scope, ref):
            raise PermissionError("publication unavailable")
        while True:
            offset = len(facts)
            page = await self._source.read_page(scope, ref, offset=offset)
            if page.scope != scope or not await self.allowed(scope, ref):
                raise PermissionError("publication unavailable")
            if page.publication != ref:
                raise InvalidPage("publication changed")
            if total is None:
                total = page.total
            if page.total != total or page.offset != offset or offset + len(page.facts) > total:
                raise InvalidPage("inconsistent pagination")
            for fact in page.facts:
                if fact.source.key in seen:
                    raise InvalidPage("duplicate point")
                seen.add(fact.source.key)
                facts.append(fact)
            if page.gaps or len(facts) == total:
                try:
                    fact_index(ref, facts)
                except ValueError as exc:
                    raise InvalidPage(str(exc)) from exc
                return Page(
                    scope=page.scope, publication=page.publication, offset=0,
                    total=total, facts=tuple(facts), gaps=page.gaps,
                )
            if not page.facts:
                raise InvalidPage("page did not advance")

    async def read(
        self, scope: Scope, ref: Publication,
    ) -> tuple[Publication, tuple[Fact, ...]]:
        result = await self.collect(scope, ref)
        if not result.complete:
            raise IncompleteRead(result.gaps)
        return result.publication, result.facts
