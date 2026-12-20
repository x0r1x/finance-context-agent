"""Bounded FCA v2 inputs. Publication and book are injected by the server."""

from __future__ import annotations

import calendar
import hashlib
import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]
Basis = Literal["standalone_quarter", "year_to_date", "full_year"]
Operation = Literal[
    "sum",
    "difference",
    "ratio",
    "share_pct",
    "change_pct",
    "percentage_points",
    "absolute",
    "median",
    "minimum",
    "maximum",
    "filter",
    "exclude_periods",
]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Interval(Args):
    start_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @model_validator(mode="after")
    def ordered(self):
        if date.fromisoformat(self.start_date) > date.fromisoformat(self.end_date):
            raise ValueError("invalid_interval")
        return self


class Dimensions(Args):
    phase: Literal["actual", "forecast"] | None = None
    scenario: Text | None = None
    report: Text | None = None
    perimeter: Text | None = None
    basis: Basis | None = None
    interval: Interval | None = None


class Subject(Dimensions):
    quote: str = Field(min_length=1, max_length=2048)
    label: Text | None = None
    sheet: Text | None = None
    periods: list[Text] = Field(default_factory=list, max_length=32)
    forbidden_inputs: list[Text] = Field(default_factory=list, max_length=32)
    excluded_outputs: list[Text] = Field(default_factory=list, max_length=32)


class TaskInput(Args):
    task: list[Subject] | None = Field(default=None, min_length=1, max_length=8)


class Overview(TaskInput):
    sheet: Text | None = None


class Find(TaskInput):
    query: Text
    alternatives: list[Text] = Field(default_factory=list, max_length=4)
    sheet: Text | None = None
    section: Text | None = None
    limit: int = Field(8, ge=1, le=12)


class Selection(Dimensions):
    part: int | None = Field(default=None, ge=1, le=8)
    axis_id: Text | None = None
    currency: Text | None = None


class Read(Selection, TaskInput):
    row_ref: Text
    periods: list[Text] = Field(min_length=1, max_length=32)


class TableRow(Selection):
    sheet: Text
    label: Text
    section: Text | None = None


class ReadTable(TaskInput):
    rows: list[TableRow] = Field(min_length=1, max_length=6)
    periods: list[Text] = Field(min_length=1, max_length=12)


class CellKind(Args):
    observation_ref: Text


class Formula(Args):
    observation_ref: Text
    view: Literal["formula", "precedents", "dependents"] = "formula"


class Compute(Args):
    operation: Operation
    refs: list[Text] = Field(min_length=1, max_length=32)
    excluded_periods: list[Text] = Field(default_factory=list, max_length=32)
    comparison: Literal["lt", "le", "eq", "ge", "gt"] | None = None
    threshold_ref: Text | None = None
    threshold_quote: Text | None = None


class ComputeBatch(Args):
    calculations: list[Compute] = Field(min_length=1, max_length=12)


class Gap(ValueError):
    def __init__(self, reason: str, status: str = "invalid"):
        super().__init__(reason)
        self.reason = reason
        self.status = status


def reply(
    status: str, data: dict | None = None, *, facts: list | None = None, missing: list | None = None
) -> dict:
    return {"status": status, "data": data or {}, "facts": facts or [], "missing": missing or []}


def norm(raw: Any) -> str:
    return " ".join(str(raw or "").casefold().replace("ё", "е").split())


def source_label(citation: dict) -> str:
    """Render the published path, not the query terms used to find this row."""
    leaf = citation["label"]
    path = list(citation.get("label_path") or [])
    if path and norm(path[-1]) == norm(leaf):
        path.pop()
    return " / ".join([*path, leaf])


def dec(raw: Any) -> Decimal:
    # Reject oversized scientific exponents BEFORE rendering a decimal as a string.
    t = str(raw).strip().replace("\xa0", "").replace(" ", "").removesuffix("%")
    if len(t) > 100 or not re.fullmatch(
        r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[Ee][+-]?\d{1,3})?", t
    ):
        raise Gap("Нет однозначного числа в ячейке", "missing")
    try:
        n = Decimal(t.replace(",", "."))
    except InvalidOperation:
        raise Gap("Не числовое значение", "missing") from None
    if not n.is_finite() or abs(n.adjusted()) > 100:
        raise Gap("Значение вне допустимого диапазона")
    return n


def show(num: Decimal) -> str:
    return format(num, "f").rstrip("0").rstrip(".") if "." in format(num, "f") else format(num, "f")


def make_ref(prefix: str, book: str, snap: str, value: dict) -> str:
    payload = json.dumps([book, snap, value], ensure_ascii=False, sort_keys=True, allow_nan=False)
    return prefix + "_" + hashlib.sha256(payload.encode()).hexdigest()[:24]


def by_period(timeline: dict, basis: Basis) -> bool:
    try:
        start, end = (date.fromisoformat(timeline[k]) for k in ("start_date", "end_date"))
    except (KeyError, TypeError, ValueError):
        return False
    if (
        start.year != end.year
        or start.day != 1
        or end < start
        or end.day != calendar.monthrange(end.year, end.month)[1]
    ):
        return False
    if basis == "standalone_quarter":
        return start.month in (1, 4, 7, 10) and end.month == start.month + 2
    if basis == "full_year":
        return start.month == 1 and end.month == 12
    return start.month == 1


def portion(period: str, timeline: dict) -> tuple:
    return (period, timeline.get("start_date"), timeline.get("end_date"))


def phase_and_scenario(observation: dict) -> tuple[str | None, str | None]:
    aliases = {
        "факт": "actual",
        "fact": "actual",
        "фактический": "actual",
        "прогноз": "forecast",
        "план": "plan",
        "бюджет": "budget",
        "стресс": "stress",
        "база": "base",
    }
    flags = (observation.get("timeline") or {}).get("flags") or {}
    values = {aliases.get(norm(k), norm(k)) for k, v in flags.items() if v is True}
    values &= {"actual", "forecast", "plan", "budget", "base", "stress"}
    for field in ("phase", "scenario"):
        explicit = norm(observation.get(field))
        if explicit:
            values.add(aliases.get(explicit, explicit))
    phases = values & {"actual", "forecast"}
    scenarios = values - phases
    return (
        "conflicting" if len(phases) > 1 else next(iter(phases), None),
        "conflicting" if len(scenarios) > 1 else next(iter(scenarios), None),
    )


def scene(observation: dict) -> str | None:
    """Preserve the legacy scenario field when a publication only specifies phase."""
    phase, scenario = phase_and_scenario(observation)
    return "conflicting" if "conflicting" in (phase, scenario) else scenario or phase


ScopeRef = Annotated[str, StringConstraints(pattern=r"^s_[a-f0-9]{24}$")]
SeriesRef = Annotated[str, StringConstraints(pattern=r"^r_[a-f0-9]{24}$")]
PointRef = Annotated[str, StringConstraints(pattern=r"^obs_[a-f0-9]{24}$")]
ParameterRef = Annotated[str, StringConstraints(pattern=r"^p_[a-f0-9]{24}$")]


class Phase(Args):
    phase: Literal["actual", "forecast"]


class Periods(Args):
    periods: ParameterRef


class Edge(Args):
    by: Literal["year", "quarter", "month"]
    origin: Literal["calendar", "selection"] = Field(alias="from")
    where: Phase | None = None


class First(Edge):
    first: ParameterRef


class Last(Edge):
    last: ParameterRef


class Keep(Args):
    keep: First | Last | Phase | Periods


class Exclude(Args):
    exclude: First | Last | Phase | Periods


class Minimum(Args):
    min: SeriesRef


class Maximum(Args):
    max: SeriesRef


class Subtract(Args):
    sub: list[PointRef] = Field(min_length=2, max_length=2)


class PercentChange(Args):
    pct_change: list[PointRef] = Field(min_length=2, max_length=2)


class ScopedCompute(Args):
    """One result, with ordered narrowing of an already-issued series."""

    scope: ScopeRef
    select: list[Keep | Exclude] = Field(default_factory=list, max_length=8)
    expr: Minimum | Maximum | Subtract | PercentChange
