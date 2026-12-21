"""Accept a scope proposal against an entire part, before choosing any workbook data."""

import re
from typing import Literal

from pydantic import Field

from .tools import period_scope as periods
from .tools import question_scope as question
from .tools import scope_request as request
from .tools import scope_select as selection
from .tools.data_contract import Args, Gap, ScopeRef, norm
from .tools.selection import _CHANGE_VERB


class Ground(Args):
    role: Literal["keep", "exclude", "forbid", "hide", "precision", "operation", "open"]
    quote: str = Field(min_length=1, max_length=256)
    occurrence: int = Field(default=1, ge=1, le=2048)


class Interpretation(Args):
    part: int = Field(default=1, ge=1, le=8)
    operation: Literal["min", "max", "sub", "pct_change", "read", "open"]
    grounds: list[Ground] = Field(max_length=32)
    base_scope: ScopeRef | None = None


# Recognising a request for an unsupported calculation does not enable it.
_OPEN = re.compile(
    r"\b(?:средн(?:ее|его|ему|юю|яя|ей|ий)|average|mean|медиан\w*|median|"
    r"сумм(?:у|а|иру\w*)|sum|summation)\b"
)
_BINARY = {"sub", "pct_change"}


def _requested_operations(visible):
    ops = request.operations(visible)
    implied = []
    for m in re.finditer(r"\b(?:экстремум(?:ы|ов|ам|ами|ах)|extrema)\b", visible):
        implied.extend((("min", m), ("max", m)))
    if not ops and not implied:
        # The subject parser also consumes the auxiliary "did". It is not a
        # request for a difference, even next to a named currency and two dates.
        if (
            question.money_request(visible, scoped=True)
            and len(re.findall(question._PERIOD, visible)) == 2
        ):
            implied.extend(
                ("sub", m) for m in _CHANGE_VERB.finditer(visible) if m[0] not in {"did", "how did"}
            )
        left = re.search(r"\b(?:уменьшаем\w*|minuend)\b", visible)
        right = re.search(r"\b(?:вычитаем\w*|subtrahend)\b", visible)
        if left and right:
            implied.extend((("sub", left), ("sub", right)))
    ops.update(request.signed_operations(visible, implied))
    if ops & _BINARY and any(
        re.search(rf"(?<!\w)(?:{pattern})(?!\w)", visible) for pattern in question._OP.values()
    ):
        raise Gap("Одной разности или темпа недостаточно для проверки условия", "ambiguous")
    return ops


def _mask(pattern, text):
    return pattern.sub(lambda m: " " * len(m[0]), text)


def _execution_fields(raw, visible, required, conditions, count, horizon):
    """Compile lexical constraints while their roles and original offsets are known."""
    source, positive = norm(raw), visible
    for role, start, end in required:
        if role in {"exclude", "forbid", "hide"}:
            blank = " " * (end - start)
            source = source[:start] + blank + source[end:]
            positive = positive[:start] + blank + positive[end:]
    spans, dates = periods.date_constraints(positive)
    years = sorted(set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", positive)))
    annual = request.annual_values(visible)
    undated = request.undated_annual_series(visible)
    basis = periods.requested_basis(visible)
    display = question.money_request(visible, scoped=True)
    try:
        request.check_distinct_requests(visible)
        distinct = True
    except Gap:
        distinct = False
    # Negative parts are checked together with the complete operation request.
    # A second deliverable needs independent evidence of a series.
    try:
        series = request.requests_series(visible, duration=count is not None)
    except Gap:
        series = True
    return {
        "source": selection.selection_source(source),
        "subject": selection.selection_subject(raw),
        "explicit": {
            "years": years,
            "quarters": sorted(periods.quarter_keys(positive)),
            "spans": [list(span) for span in sorted(spans)],
            "dates": sorted(dates),
        },
        "params": selection.condition_parameters(conditions),
        "all_years": request.all_years(visible),
        "annual_values": annual,
        "year_horizon": request.year_horizon(visible),
        "phase": request.horizon_phase(visible),
        "undated_annual_series": undated,
        "basis": basis,
        "money": list(display) if display else display,
        "frequency_only": annual and not basis,
        "plain_calendar": bool(horizon or undated or count)
        and not re.search(r"\d{4}", visible)
        and not selection.unresolved_window(visible),
        "series": series,
        "matches": request.requests_matches(visible),
        "distinct": distinct,
        "date_count": len(re.findall(r"\b\d{4}\b", visible)),
        "mentions_window": bool(re.search(rf"\b(?:{selection._UNIT})\b", visible)),
    }


def names_published_measure(text, label):
    """A term like 'average' must be in the requested, published title itself."""

    def title(value):
        # Permit a case change in the title of a direct read only. This comparison
        # cannot select a row, assign an operation, or waive any source checks.
        return re.sub(r"(?<=[а-я]{4})(?:яя|юю|ая|ую|а|у)\b", "", norm(value))

    return bool(_OPEN.search(norm(label))) and request.named_subject(title(text), title(label))


def _grounds(raw, text, proposal, required):
    """Find literal occurrences before projecting their endpoints onto normalized text."""
    result = []
    offset = 0
    for item in proposal.grounds:
        q = item.quote
        hits = enumerate(re.finditer(re.escape(q), raw), 1)
        hit = next((m for i, m in hits if i == item.occurrence), None)
        if (
            not hit
            or hit.start() < offset
            or not q.strip()
            or re.search(r"\w$", raw[: hit.start()])
            and re.match(r"\w", q)
            or re.search(r"\w$", q)
            and re.match(r"\w", raw[hit.end() :])
        ):
            raise Gap("Укажите точные непересекающиеся цитаты в порядке вопроса")
        offset = hit.end()
        end = len(norm(raw[:offset]))
        start = end - len(norm(q))
        fragment = text[start:end]
        covered = {r for r in required if r[0] == item.role and start <= r[1] and r[2] <= end}
        if item.role == "operation":
            if request.operations(fragment) != {proposal.operation}:
                raise Gap("Цитата не подтверждает операцию")
        elif not covered and not (
            item.role == "open" and proposal.operation == "open" and fragment.strip()
        ):
            raise Gap("Цитата не подтверждает роль условия целиком")
        required -= covered
        result.append({"role": item.role, "quote": q, "start": hit.start(), "end": offset})
    if required:
        raise Gap("Пропущены условия вопроса: " + ", ".join(sorted({r[0] for r in required})))
    return result


def interpret(text: str, proposal: Interpretation | None, *, partitioned=False) -> dict:
    """Retain compatible hints for old calls. Never let a proposal erase a requirement."""
    visible = norm(text)
    for title in (question._PAIR, question._SHEET):
        visible = _mask(title, visible)
    # A literal measure is masked for calendar parsing only. Preserve the
    # requirement so a different label cannot consume the masked number.
    titles = list(dict.fromkeys(m[1].strip() for m in selection._ROW_TITLE.finditer(visible)))
    visible = _mask(selection._ROW_TITLE, visible)
    required = set()
    unresolved = []
    _, limits = periods.split_restrictions(visible)
    for key, prefix in periods._RESTRICTIONS.items():
        role = "forbid" if key == "forbidden_inputs" else "hide"
        restriction = re.compile(prefix + periods._PERIOD_TOKEN)
        for m in restriction.finditer(visible):
            # split_restrictions currently proves a single key per prohibition.
            more = selection._RANGE.match(visible, m.start(1)) or selection._LIST.match(
                visible, m.start(1)
            )
            if more:
                if proposal:
                    raise Gap("Уточните запрет для каждого периода", "ambiguous")
                unresolved.append("selection")
            end = more.end() if more else m.end()
            required.add((role, m.start(), end))
            visible = visible[: m.start()] + " " * (end - m.start()) + visible[end:]

    try:
        ops = _requested_operations(visible)
    except Gap:
        if proposal:
            raise
        ops = set()
        unresolved.append("operation")
    unknown = [
        m
        for m in _OPEN.finditer(_mask(request._TIE_CONDITION, visible))
        if not re.search(r"\b(?:не|not|вместо|rather than)\s+$", visible[: m.start()])
    ]
    # A direct request may refer to a published measure ("Average debt").
    # Keep that interpretation provisional until its full title is verified.
    measure = bool(
        len(unknown) == 1
        and not ops
        and request._DISPLAY.search(visible)
        and (not proposal or proposal.operation == "read")
    )
    if not measure:
        required.update(("open", *m.span()) for m in unknown)
    if proposal:
        op = proposal.operation
        if (
            op == "read"
            and (ops or unknown and not measure)
            or op == "open"
            and ops
            and not unknown
        ):
            raise Gap("Сохраните запрошенную операцию")
        if op not in {"read", "open"} and ops != {op}:
            raise Gap("Операция не соответствует вопросу")
    if (unknown and not measure) or (proposal and proposal.operation == "open"):
        unresolved.append("operation")
    operands = []
    binary = ops & _BINARY
    if len(binary) == 1:
        try:
            operands = request.operand_periods(visible, next(iter(binary)))
        except Gap:
            if proposal:
                raise

    horizon = request.requests_horizon(visible)
    count = selection.requested_year_count(visible)
    if horizon:
        pattern = request._ALL if request._ALL.search(visible) else request._ANNUAL_SERIES
        required.update(("keep", *m.span()) for m in pattern.finditer(visible))
    required.update(("keep", *m.span()) for m in selection._YEARS.finditer(visible))
    for pattern in (question._PRECISION, question._EN_PRECISION):
        required.update(("precision", *m.span()) for m in pattern.finditer(visible))

    precision, conditions = None, []
    try:
        precision, _ = question.display_precision(visible)
        selection.check_selection_intent(visible, binary=bool(binary))
        spans, missed = selection.selection_evidence(visible)
        mentioned = set()
        for start, end, condition in spans:
            # A repeated endpoint inside a reduction is a second instruction.
            # Inclusion in the range cannot explain its role in that instruction.
            # Each independently verified part may legitimately use the same window.
            if not partitioned and ops & {"min", "max"} and condition.get("implicit"):
                keys = condition["value"]
                if mentioned.intersection(keys):
                    raise Gap("Уточните роль повторно указанного периода", "ambiguous")
                mentioned.update(keys)
            conditions.append(condition)
            if start >= 0:
                required.add((condition["action"], start, end))
        remaining = visible
        for _, start, end in required:
            remaining = remaining[:start] + " " * (end - start) + remaining[end:]
        if not ops and not proposal:
            # A label or a threshold may contain a percentage. Discovery
            # is safe, but only an already grounded title can discharge it.
            remaining, unbound = re.subn(r"\b\d+(?:[.,]\d+)?\s*%", " ", remaining)
            if unbound:
                unresolved.append("quantity")
        if (
            re.search(question._PERIOD, visible)
            and selection._WINDOW_EDIT.search(remaining)
            or selection._UNBOUND_COUNT.search(remaining)
        ):
            raise Gap("Уточните оставшиеся условия отбора", "ambiguous")
        if missed and not proposal:
            unresolved.append("selection")
    except Gap:
        if proposal:
            raise
        unresolved.append("selection")
    return {
        **_execution_fields(text, visible, required, conditions, count, horizon),
        "titles": titles,
        "measure_pending": measure,
        "operations": sorted(ops),
        "operands": operands,
        "conditions": conditions,
        "grounds": _grounds(text, visible, proposal, required) if proposal else [],
        "forbidden_inputs": limits.get("forbidden_inputs", []),
        "excluded_outputs": limits.get("excluded_outputs", []),
        "precision": precision,
        "year_count": count,
        "horizon": horizon,
        "unresolved": sorted(set(unresolved)),
    }


def check_partition(question: str, requirements: list[dict]) -> None:
    """A part boundary must not change a mention's role or detach a filter."""
    whole = interpret(question, None, partitioned=True)

    def joined(key):
        return [value for req in requirements for value in req[key]]

    def edits(conditions):
        # A phase of a horizon is local to its part. Several independent
        # horizons need not have one shared phase in the unsplit request.
        return [c for c in conditions if "quote" in c or c["action"] == "exclude"]

    if (
        edits(whole["conditions"]) != edits(joined("conditions"))
        or set(whole["operations"]) != set(joined("operations"))
        or set(whole["unresolved"]) - set(joined("unresolved"))
        or any(whole[k] != joined(k) for k in ("forbidden_inputs", "excluded_outputs"))
        or any(
            whole[k] is not None and not any(r[k] == whole[k] for r in requirements)
            for k in ("year_count", "precision")
        )
        or whole["operands"]
        and not any(r["operands"] == whole["operands"] for r in requirements)
        or whole["horizon"]
        and not any(r["horizon"] for r in requirements)
        or any(
            not r["operations"]
            and any(c["action"] == "exclude" for c in r["conditions"])
            and not request._DISPLAY.search(norm(r["quote"]))
            for r in requirements
        )
    ):
        raise Gap("Сохраните действие и его условия в одной части поручения", "ambiguous")
