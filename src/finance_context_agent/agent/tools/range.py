"""Project one physical slice. Absence in observations is not evidence of a blank."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, field_validator

from finance_context_agent.agent.domain import Name, Record

_MAX_CELLS = 4096


def _coordinates(address: str) -> tuple[int, int]:
    match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", address)
    if not match:
        raise ValueError("expected one A1 address")
    col = 0
    for ch in match[1]:
        col = col * 26 + ord(ch) - 64
    row = int(match[2])
    if col > 16384 or row > 1048576:
        raise ValueError("address outside Excel worksheet")
    return row, col


def _column(col: int) -> str:
    label = ""
    while col:
        col, current = divmod(col - 1, 26)
        label = chr(65 + current) + label
    return label


class Cell(Record):
    address: Name
    status: Literal["cached", "empty", "zero_explicit", "not_applicable", "text", "error",
                    "unknown"]
    value: str | None = None
    formula: str | None = None
    row_key: Name | None = None
    period_id: Name | None = None
    axis_id: Name | None = None
    scenario: str | None = None
    kind: str | None = None
    currency: str | None = None
    scale: str | None = None
    scale_factor: int | None = Field(default=None, strict=True, gt=0)

    @field_validator("address")
    @classmethod
    def valid_address(cls, address: str) -> str:
        _coordinates(address)
        return address


class Slice(Record):
    sheet: Name
    cells: tuple[Cell, ...]
    gaps: tuple[Name, ...]


def read_range(page: Slice, area: str) -> Slice:
    """Return a bounded rectangle in row order, including explicit unknown positions."""
    first, colon, last = area.upper().partition(":")
    top, left = _coordinates(first)
    bottom, right = _coordinates(last) if colon else (top, left)
    if top > bottom or left > right or (bottom - top + 1) * (right - left + 1) > _MAX_CELLS:
        raise ValueError("reversed or excessive range")
    by_address = {cell.address: cell for cell in page.cells}
    if len(by_address) != len(page.cells):
        raise ValueError("ambiguous physical position")
    columns = [_column(col) for col in range(left, right + 1)]
    cells = []
    for row in range(top, bottom + 1):
        for col in columns:
            address = f"{col}{row}"
            cells.append(by_address.get(address) or Cell(address=address, status="unknown"))
    gaps = list(page.gaps)
    if any(cell.status == "unknown" for cell in cells):
        gaps.append("unobserved cells")
    return Slice(sheet=page.sheet, cells=tuple(cells), gaps=tuple(dict.fromkeys(gaps)))
