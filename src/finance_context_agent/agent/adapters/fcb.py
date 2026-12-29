"""Preview the current FCB job. Its HTTP API cannot attest to a pinned publication.

Each method consumes one response. Never assemble pages from this route, create
scenario evidence from its hints or use it to recover an older publication.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, StrictBool, StrictInt

from finance_context_agent.agent.domain import Name
from finance_context_agent.agent.memory.checkpoint import Scope
from finance_context_agent.agent.tools.book import Book, Hit, Row
from finance_context_agent.agent.tools.range import Cell, Slice
from finance_context_agent.agent.tools.trace import Trace, trace
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.clients.registry import MemoryBookRegistry, RedisBookRegistry, owner_key

_UNBOUND = "unbound publication"


class _Period(BaseModel):
    period_key: Name


class _Axis(BaseModel):
    id: Name
    sheet: Name
    periods: list[_Period]


class _Label(BaseModel):
    row_key: Name
    sheet: Name
    label: str
    label_path: list[Name]
    axis_ids: list[Name]


class _Catalog(BaseModel):
    schema_version: Literal["catalog-2"]
    total: StrictInt = Field(ge=0)
    offset: StrictInt
    axes: list[_Axis]
    rows: list[_Label]


class _Unit(BaseModel):
    kind: str | None = None
    currency: str | None = None
    scale: str | None = None


class _Timeline(BaseModel):
    axis_id: Name


class _Observation(BaseModel):
    row_key: Name
    label: str
    period_id: Name
    value: str | None = None
    value_status: Literal["cached", "empty", "zero_explicit", "not_applicable"]
    scale_factor: StrictInt | None = None
    unit: _Unit
    formula: dict
    source: dict[str, str]
    timeline: _Timeline | None = None
    scenario: str | None = None


class _Observations(BaseModel):
    schema_version: Literal["observation-2"]
    truncated: StrictBool
    observations: list[_Observation]


class CurrentWorkbook:
    def __init__(
        self, parser: ParserClient, registry: MemoryBookRegistry | RedisBookRegistry, scope: Scope,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scope.job_id):
            raise ValueError("invalid job id")
        self._parser = parser
        self._registry = registry
        self._scope = scope

    async def _authorize(self) -> None:
        owner = owner_key(self._scope.client, self._scope.user_id)
        if self._scope.job_id not in await self._registry.jobs(owner):
            raise PermissionError("book unavailable")

    async def catalog(self, query: str = "", *, limit: int = 1000) -> Book:
        if not 1 <= limit <= 10_000:
            raise ValueError("invalid catalog limit")
        await self._authorize()
        raw = await self._parser.search_rows(self._scope.job_id, query, limit=limit)
        await self._authorize()
        doc = _Catalog.model_validate(raw)
        if doc.offset or len(doc.rows) > min(doc.total, limit):
            raise ValueError("unexpected catalog window")
        gaps = [_UNBOUND]
        if query.strip():
            gaps.append("filtered catalog")
        if len(doc.rows) != doc.total:
            gaps.append("catalog truncated")
        axes = {(axis.sheet, axis.id): axis.periods for axis in doc.axes}
        if len(axes) != len(doc.axes):
            raise ValueError("duplicate axis")
        rows = []
        for item in doc.rows:
            keys = [(item.sheet, axis) for axis in item.axis_ids]
            periods = [p.period_key for k in keys for p in axes.get(k, ())]
            issues = []
            if not periods or any(k not in axes for k in keys):
                issues.append("incomplete axis")
            if len(set(periods)) != len(periods):
                issues.append("ambiguous period")
            rows.append(Row(
                sheet=item.sheet, row_key=item.row_key, label=item.label,
                path=tuple(item.label_path), periods=tuple(dict.fromkeys(periods)),
                gaps=tuple(issues),
            ))
        return Book(publication=None, rows=tuple(rows), gaps=tuple(gaps))

    async def observations(
        self, row: Row | Hit, *, periods: tuple[str, ...] | None = None,
    ) -> Slice:
        if periods is not None and (
            not periods or isinstance(periods, str) or len(set(periods)) != len(periods)
            or any(not key.strip() for key in periods)
        ):
            raise ValueError("empty or duplicate period filter")
        await self._authorize()
        raw = await self._parser.get_observations(
            self._scope.job_id, row_key=row.row_key,
            period_ids=list(periods) if periods else None, limit=48,
        )
        await self._authorize()
        doc = _Observations.model_validate(raw)
        gaps = [_UNBOUND, *row.gaps]
        if doc.truncated:
            gaps.append("observations truncated")
        seen = set()
        cells = []
        for point in doc.observations:
            if (
                (point.row_key, point.source.get("sheet"), point.label)
                != (row.row_key, row.sheet, row.label)
                or (periods is not None and point.period_id not in periods)
            ):
                raise ValueError("unexpected observation")
            if point.period_id in seen:
                gaps.append("ambiguous period")
            seen.add(point.period_id)
            if point.timeline is None:
                gaps.append("missing timeline")
            if row.periods and point.period_id not in row.periods:
                gaps.append("period outside catalog")
            if not point.unit.kind or point.scale_factor is None:
                gaps.append("measure unresolved")
            if point.formula.get("text") and point.value is None:
                gaps.append("missing formula cache")
            cells.append(Cell(
                address=point.source.get("cell"), row_key=point.row_key,
                period_id=point.period_id,
                axis_id=point.timeline.axis_id if point.timeline else None,
                scenario=point.scenario, status=point.value_status, value=point.value,
                formula=point.formula.get("text"), kind=point.unit.kind,
                currency=point.unit.currency, scale=point.unit.scale,
                scale_factor=point.scale_factor,
            ))
        if not cells or set(periods or row.periods) - seen:
            gaps.append("missing observations")
        return Slice(sheet=row.sheet, cells=tuple(cells), gaps=tuple(dict.fromkeys(gaps)))

    async def trace(self, origin: str, *, direction: str = "precedents", depth: int = 2) -> Trace:
        if not 1 <= depth <= 32 or direction not in {"precedents", "dependents"}:
            raise ValueError("invalid trace options")
        await self._authorize()
        raw = await self._parser.trace(
            self._scope.job_id, origin, direction=direction, depth=depth, keep=False,
        )
        await self._authorize()
        return trace(raw, origin=origin, direction=direction, depth=depth, gaps=(_UNBOUND,))
