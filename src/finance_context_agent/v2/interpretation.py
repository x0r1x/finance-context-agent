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
_LEFT = re.compile(r"\b(?:уменьшаем\w*|minuend)\b")
_RIGHT = re.compile(r"\b(?:вычитаем\w*|subtrahend)\b")
_INPUTS = re.compile(r"\b(?:операнд(?:ы|ов|ами)|вход(?:ы|ов|ами)|operands|inputs)\b")
_EXCHANGE = re.compile(
    r"\b(?:swap|exchange|interchange|reverse|switch|переставь(?:те)?|разверни(?:те)?|"
    r"(?:по|об)?меняй(?:те)?|измени(?:те)?)\b"
)
_ORDER = re.compile(r"\b(?:местами|порядок|роли|order|roles)\b")
_CARRY = re.compile(
    r"\b(?:(?:теперь|то же|аналогично|а) (?:по|для)|"
    r"(?:now|and|(?:do )?the same) for|how about|what about)\b"
)
_REPEAT = re.compile(r"\b(?:так же|аналогично|как прежде|как раньше|as before|likewise|again)\b")
_SHORT_EDGE = re.compile(
    rf"{selection._PREFIX}(?P<edge>{selection._EDGE}) (?P<n>{selection._COUNT})"
    r"\b(?=\s*(?:$|[,.!?;]))"
)


def window_request(text):
    """A new subject can leave the preceding operation and period unit implicit."""
    visible = question.without_titles(text)
    return bool(
        _CARRY.search(visible) or _REPEAT.search(visible) and selection._POSITION.search(visible)
    )


def _repeated_edge(visible, prior):
    """Only an exact action, position and count can inherit an omitted unit or phase."""
    if not prior or not _REPEAT.search(visible) or not (edge := _SHORT_EDGE.search(visible)):
        return None
    token = edge["n"]
    count = int(token) if token.isdecimal() and len(token) <= 2 else selection._COUNTS.get(token)
    action = "exclude" if edge["exclude"] else "keep"
    position = "first" if edge["edge"].startswith(("перв", "first")) else "last"
    rules = prior["rules"]
    if (
        len(rules) != 1
        or rules[0].get("position") != position
        or rules[0].get("action") != action
        or rules[0].get("value") != count
        or request.NEGATION.search(visible)
    ):
        raise Gap("Уточните единицу и область повторного отбора", "ambiguous")
    return edge.start(), edge.end(), {**rules[0], "quote": visible[edge.start("edge") : edge.end()]}


def _exchanges_inputs(text):
    """An affirmative action must govern both roles, with no other target or condition."""
    verbs = list(_EXCHANGE.finditer(text))
    if not verbs:
        return False
    left, right, both = (list(p.finditer(text)) for p in (_LEFT, _RIGHT, _INPUTS))
    if not (left or right or both):
        return False
    [verb, *_] = verbs
    if (
        len(verbs) != 1
        or (len(left), len(right), len(both)) not in {(1, 1, 0), (0, 0, 1)}
        or verb[0].startswith(("поменя", "меня", "измени"))
        and not _ORDER.search(text)
        or request.signed_operations(text, [("sub", verb)]) != {"sub"}
    ):
        raise Gap("Уточните изменение порядка двух входов", "ambiguous")
    # Allow either role order and either placement of the imperative. A
    # different operation, qualifier or a named source needs its own request.
    rest = text
    for marker in (_LEFT, _RIGHT, _INPUTS, _EXCHANGE, _ORDER):
        rest = marker.sub(" ", rest)
    if not re.fullmatch(
        r"(?:[\s,.!?—-]|\b(?:а|и|с|теперь|снова|пожалуйста|в|у|для|предыдущ\w*|"
        r"последн\w*|разност\w*|вычитани\w*|and|now|please|the|of|in|with|again|"
        r"previous|last|difference|subtraction)\b)*",
        rest,
    ):
        raise Gap("Уточните, какие входы поменять местами", "ambiguous")
    return True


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
        left = _LEFT.search(visible)
        right = _RIGHT.search(visible)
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
            if request.operations(fragment) != {proposal.operation} and not (
                proposal.operation == "sub" and _exchanges_inputs(fragment)
            ):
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


def interpret(text: str, proposal: Interpretation | None, *, partitioned=False, prior=None) -> dict:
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

    swap = _exchanges_inputs(norm(text))
    try:
        ops = {"sub"} if swap else _requested_operations(visible)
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
    # signed_operations has already separated a rejected proposal from
    # a positive replacement. An unresolved negation cannot inherit one.
    if prior and not ops and request.NEGATION.search(visible):
        raise Gap("Уточните, какие условия сохранить", "ambiguous")
    if prior and not (ops or unresolved or unknown or request._DISPLAY.search(visible)):
        previous = prior.get("operation")
        if previous in {"min", "max"}:
            ops.add(previous)
        elif previous:
            raise Gap("Уточните операцию и входы нового показателя", "ambiguous")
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
    if len(binary) == 1 and not swap:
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
        repeated = _repeated_edge(visible, prior)
        if repeated:
            start, end, _ = repeated
            visible = visible[:start] + " " * (end - start) + visible[end:]
        precision, _ = question.display_precision(visible)
        selection.check_selection_intent(visible, binary=bool(binary))
        spans, missed = selection.selection_evidence(visible)
        if repeated:
            spans.append(repeated)
            spans.sort(key=lambda item: item[0])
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
    repeated_rule = prior and _REPEAT.search(visible) and any(c.get("position") for c in conditions)
    if repeated_rule and request.SAME_WINDOW.search(visible):
        raise Gap("Уточните, повторить правило на новом ряду или взять прежние годы", "ambiguous")
    change = {}
    if link := request.linked_dimension(visible):
        change["link"] = link
    if prior:
        mode = "points"
        if repeated_rule:
            mode = "rule"
        elif not request.SAME_WINDOW.search(visible) and (
            horizon or re.search(question._PERIOD, visible)
        ):
            mode = "new_periods"
        change.update(window_change=mode, named_measure=bool(_CARRY.search(visible)))
    return {
        **_execution_fields(text, visible, required, conditions, count, horizon),
        "titles": titles,
        "measure_pending": measure,
        "operations": sorted(ops),
        **({"swap": True} if swap else {}),
        **change,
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
