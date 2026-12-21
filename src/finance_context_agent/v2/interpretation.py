"""Accept a scope proposal against an entire part, before choosing any workbook data."""

import re
from itertools import pairwise
from typing import Literal

from pydantic import Field

from .tools import period_scope as periods
from .tools import question_scope as question
from .tools import scope_request as request
from .tools import scope_select as selection
from .tools.data_contract import Args, Gap, ScopeRef, norm
from .tools.scope_request import _LEFT, _PERIOD_CHOICE, _RIGHT, Mention
from .tools.selection import _QUESTION, SOURCE_SLOTS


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
_ELLIPSIS = re.compile(r"\b(?:а|и) (?:в каком|где|(?:на|в) (?=[^\W\d_]))\b")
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
        or not request.signed_mentions(text, [Mention("sub", *verb.span())])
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


def _operation_mentions(visible, mentions, partitioned):
    """Collect explicit and implied actions before assigning scope and polarity."""
    if mentions is None:
        mentions = request.signed_mentions(visible, request.operation_spans(visible))
    # A verified extremum in another part is not a threshold on the change.
    # The same check still applies to each individual part without masking.
    if partitioned:
        for m in mentions:
            if m.subject_start is not None and not m.negation:
                visible = visible[: m.start] + " " * (m.end - m.start) + visible[m.end :]
    if any(m.operation in _BINARY and not m.negation for m in mentions) and any(
        re.search(rf"(?<!\w)(?:{pattern})(?!\w)", visible) for pattern in question._OP.values()
    ):
        raise Gap("Одной разности или темпа недостаточно для проверки условия", "ambiguous")
    return mentions


def _open_criteria(visible, mentions):
    """Each independent request to select a period needs its own criterion."""
    choices = []
    for marker in _PERIOD_CHOICE.finditer(visible):
        if marker[0] == "где" and not choices:
            # A workbook location is not a request for a winning period.
            local = re.split(r"[.!?;]", visible[marker.end() :], maxsplit=1)[0]
            if not (
                re.search(r"\bбыл[аои]?\b", local)
                or request._WHOLE_SET.search(local)
                or selection._RANGE.search(local)
                or request._ALL.search(local)
            ):
                continue
        choices.append(marker)
    if not choices:
        return []
    if (
        len(choices) == 1
        and choices[0][0] in {"когда", "when"}
        and visible[: choices[0].start()].rstrip().endswith(",")
        and len(re.findall(question._PERIOD, visible)) == 1
        and re.search(question._PERIOD, visible[: choices[0].start()])
        and (_QUESTION.search(visible) or request._DISPLAY.search(visible))
        and not request.requests_horizon(visible)
    ):
        return []
    for m in _ELLIPSIS.finditer(visible, choices[0].end()):
        if not any(m.start() <= c.start() < m.end() for c in choices):
            choices.append(m)
    choices.sort(key=lambda m: m.start())
    missing = []
    for i, marker in enumerate(choices):
        start = marker.start()
        end = choices[i + 1].start() if i + 1 < len(choices) else len(visible)
        # A criterion can precede the question word in the same clause.
        # A question referring back to that result can also follow a full stop.
        tail = visible[marker.end() : end]
        linked = not i and re.fullmatch(r"(?:\s+(?:он[аои]?|it)(?:\s+\w+)?)?[\s?.!]*", tail)
        if not any(
            not m.negation
            and (
                start <= m.start < end
                and not re.search(r"[.!?;]", visible[start : m.start])
                or m.end <= start
                and (
                    linked
                    and not re.search(r"[.!?;]\s*\w", visible[m.end : start])
                    or not i
                    and not request._CLAUSE_BREAK.search(visible, m.end, start)
                )
            )
            for m in mentions
        ):
            missing.append([start, end])
    return missing


def _level_subjects(raw, mentions):
    """Preserve the full subject of a comparison for the published-title check."""
    subjects = []
    text = norm(raw)
    for index, m in enumerate(mentions):
        if m.subject_start is None or m.negation:
            continue
        start = m.subject_start
        if index and mentions[index - 1].end >= start:
            start = mentions[index - 1].end
            if sep := request._SERIES_BREAK.search(text, start, m.start):
                start = sep.end()
        head = question.without_titles(text[start : m.start])
        head = re.sub(r"^(?:и|а|and|but)\b", "", head)
        head = _PERIOD_CHOICE.sub(" ", request._LEVEL.sub("", head))
        head = norm(selection._ROW_TITLE.sub(r"\1", head)).strip(" ,–—-")
        # A pronoun may refer to the measure in an introductory statement.
        if not index and start and (not head or request._LEVEL.fullmatch(head)):
            head = question.without_titles(text[:start]).strip(" ,;.!?")
        if head and not request._LEVEL.fullmatch(head):
            subjects.append(head)
    return subjects


def _shared_calendar(text, extrema, conditions):
    """One part has one calendar. A range local to a different request cannot supply it."""
    if not conditions or all(
        not request._JOIN.sub("", text[a.end : b.start]).strip(" ,") for a, b in pairwise(extrema)
    ):
        return True
    # A repeated question word can coordinate the two extrema of one series
    # ("когда … меньше всего, а когда больше всего за …").
    if len(conditions) != 1 or not conditions[0].get("implicit") or len(extrema) != 2:
        return False
    first, second = extrema
    bridge = text[first.end : second.start]
    if not _PERIOD_CHOICE.search(text, 0, first.start) or re.search(r"[.!?;]", bridge):
        return False
    return any(
        not bridge[m.end() :].strip()
        for marker in (_PERIOD_CHOICE, _ELLIPSIS)
        for m in marker.finditer(bridge)
    )


def _mask(pattern, text):
    return pattern.sub(lambda m: " " * len(m[0]), text)


def _execution_fields(raw, visible, required, conditions, count, horizon, mentions):
    """Compile lexical constraints while their roles and original offsets are known."""
    source, positive = norm(raw), visible
    # A directly bound negation cannot also veto a nearby sheet. Keep other
    # negations, including prohibitions on sources, in the source checks.
    for m in mentions:
        if m.negation and not source[m.negation[1] : m.start].strip() and m.negation[1] <= m.start:
            start, end = m.negation
            source = source[:start] + " " * (end - start) + source[end:]
    subject = source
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
    return {
        "source": selection.selection_source(source),
        "subject": selection.selection_subject(subject),
        **({"sheet_question": subject} if subject != norm(raw) else {}),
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
        "series": request.requests_series(visible, duration=count is not None, mentions=mentions),
        "matches": request.requests_matches(visible),
        "distinct": request.distinct_requests(visible, mentions),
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


def _grounds(raw, text, proposal, required, mentions, *, hypothesis, source_open):
    """Find literal occurrences before projecting their endpoints onto normalized text."""
    result = []
    offset = envelope = 0
    cited = set()
    for item in proposal.grounds:
        q = item.quote
        hits = enumerate(re.finditer(re.escape(q), raw), 1)
        hit = next((m for i, m in hits if i == item.occurrence), None)
        if (
            not hit
            or hit.start() < offset
            or hit.start() < envelope
            and (item.role == "operation" or hit.end() > envelope)
            or not q.strip()
            or re.search(r"\w$", raw[: hit.start()])
            and re.match(r"\w", q)
            or re.search(r"\w$", q)
            and re.match(r"\w", raw[hit.end() :])
        ):
            raise Gap("Укажите точные цитаты в порядке вопроса")
        offset = hit.end()
        end = len(norm(raw[: hit.end()]))
        start = end - len(norm(q))
        fragment = text[start:end]
        covered = {r for r in required if r[0] == item.role and start <= r[1] and r[2] <= end}
        if item.role == "operation":
            # An action can enclose its own date or precision. These still
            # need their separate grounds and must appear in order.
            envelope, offset = hit.end(), hit.start()
            actions = {
                m.operation
                for m in mentions
                if not m.negation and start <= m.start and m.end <= end
            }
            if not actions and not (
                (hypothesis or proposal.operation == "read")
                and re.search(r"[^\W\d_]", fragment)
                and not request.NEGATION.search(fragment)
                and not any(start < m.end and m.start < end for m in mentions)
            ):
                raise Gap("Цитата не подтверждает операцию")
            cited.update(actions)
        elif not covered and not (
            item.role == "open"
            and (source_open or proposal.operation == "open")
            and fragment.strip()
        ):
            raise Gap("Цитата не подтверждает роль условия целиком")
        required -= covered
        result.append({"role": item.role, "quote": q, "start": hit.start(), "end": hit.end()})
    if cited and proposal.operation not in cited and proposal.operation != "open":
        raise Gap("Цитата не подтверждает предложенную операцию")
    if required:
        raise Gap("Пропущены условия вопроса: " + ", ".join(sorted({r[0] for r in required})))
    return result


_RESTORE_CONTEXT = re.compile(
    r"\b(?:год|в (?:выборку|расчет)|где|какой|теперь|и|сейчас|"
    r"back|into the selection|where|what|is|the|now|and)\b"
)


def _restored_year(text, conditions, operations):
    year = re.search(r"\b\d{4}\b", text)
    if not year or not request.RESTORE_POINT.search(text):
        return None
    # This bounded undo can inherit only an unchanged subject. Unaccounted
    # modifiers, another metric or a bare point display require clarification.
    residue = request.RESTORE_POINT.sub(
        " ", text[: year.start()] + " " + text[year.end() :], count=1
    )
    for op in ("min", "max"):
        residue = request._OP[op].sub(" ", residue)
    if (
        not operations
        or not operations <= {"min", "max"}
        or _RESTORE_CONTEXT.sub(" ", residue).strip(" .,!?")
        or len(conditions) != 1
        or not conditions[0].get("implicit")
        or conditions[0]["value"] != [year[0]]
        or conditions[0]["action"] != "keep"
    ):
        raise Gap("Уточните, какой год вернуть в выборку и что пересчитать", "ambiguous")
    return year


def interpret(
    text: str,
    proposal: Interpretation | None,
    *,
    partitioned=False,
    prior=None,
    slot=None,
    mentions=None,
) -> dict:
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
    blocked_input = periods.unresolved_input(visible)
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
    if blocked_input:
        unresolved.append("selection")

    swap = _exchanges_inputs(norm(text))
    if swap:
        markers = [m for p in (_LEFT, _RIGHT, _INPUTS, _EXCHANGE) for m in p.finditer(norm(text))]
        mentions = [Mention("sub", min(m.start() for m in markers), max(m.end() for m in markers))]
    else:
        try:
            mentions = _operation_mentions(visible, mentions, partitioned)
        except Gap:
            if proposal:
                raise
            mentions = []
            unresolved.append("operation")
    ops = {m.operation for m in mentions if not m.negation}
    criteria = _open_criteria(visible, mentions)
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
    # signed_mentions has already separated a rejected proposal from
    # a positive replacement. An unresolved negation cannot inherit one.
    if prior and not ops and request.NEGATION.search(visible):
        raise Gap("Уточните, какие условия сохранить", "ambiguous")
    if prior and not (ops or unresolved or unknown or criteria or request._DISPLAY.search(visible)):
        previous = prior.get("operation")
        if previous in {"min", "max"}:
            ops.add(previous)
        elif previous:
            raise Gap("Уточните операцию и входы нового показателя", "ambiguous")
    source_open = slot in SOURCE_SLOTS | {"sheet", "row", "period"}
    hypothesis = False
    if proposal:
        op = proposal.operation
        if (
            op == "read"
            and (ops or unknown and not measure)
            or op == "open"
            and ops
            and not (unknown or criteria or source_open)
        ):
            raise Gap("Сохраните запрошенную операцию")
        if op not in {"read", "open"} and op not in ops:
            # A proposal with no independent support may guide discovery.
            # It is not added to the set of executable operations.
            if (
                ops
                or unknown
                or request.NEGATION.search(visible)
                or not criteria
                and (
                    request._DISPLAY.search(visible)
                    or not any(g.role == "operation" for g in proposal.grounds)
                )
            ):
                raise Gap("Операция не соответствует вопросу")
            hypothesis = True
    if (
        (unknown and not measure)
        or criteria
        or hypothesis
        or proposal
        and proposal.operation == "open"
        and not (
            source_open and (ops or _QUESTION.search(visible) or request._DISPLAY.search(visible))
        )
    ):
        unresolved.append("operation")
    operands = []
    binary = ops & _BINARY
    if len(binary) == 1 and not swap:
        try:
            operands = request.operand_periods(visible, next(iter(binary)), explicit=True)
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
        extrema = [m for m in mentions if not m.negation and m.operation in {"min", "max"}]
        # Repeated operations on unedited horizons still go through the
        # independent proof check for each occurrence at completion.
        if not partitioned and len(extrema) > 1 and (conditions or {"min", "max"} <= ops):
            # An admitted part has one calendar. Do not apply the second
            # reduction's filter to the first or let it redefine the window.
            windows = {
                (role, sum(m.start < start for m in extrema))
                for role, start, _ in required
                if role in {"keep", "exclude"}
            }
            common = {("keep", 0), ("exclude", len(extrema))}
            if (
                len({pos for _, pos in windows}) > 1
                and windows != common
                or not _shared_calendar(visible, extrema, conditions)
            ):
                raise Gap("Для разных условий отбора нужны отдельные части", "ambiguous")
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
    # Restoring a point is a change to the previous set, never a keep(year).
    # Consume it once, preserving the original evidence offsets for the proposal.
    if year := _restored_year(norm(text), conditions, ops):
        if horizon or count or prior or titles:
            raise Gap("Уточните исходную выборку для возврата года", "ambiguous")
        change["restore_year"] = year[0]
        conditions = []
        visible = visible[: year.start()] + "    " + visible[year.end() :]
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
        **_execution_fields(text, visible, required, conditions, count, horizon, mentions),
        "titles": titles,
        "measure_pending": measure,
        "operations": sorted(ops),
        "operation_evidence": [m._asdict() for m in mentions],
        "level_subjects": _level_subjects(text, mentions),
        **({"open_criteria": criteria} if criteria else {}),
        "blocked_input": blocked_input,
        **({"swap": True} if swap else {}),
        **change,
        "operands": operands,
        "conditions": conditions,
        "grounds": _grounds(
            text,
            visible,
            proposal,
            required,
            mentions,
            hypothesis=hypothesis,
            source_open=source_open,
        )
        if proposal
        else [],
        "forbidden_inputs": limits.get("forbidden_inputs", []),
        "excluded_outputs": limits.get("excluded_outputs", []),
        "precision": precision,
        "year_count": count,
        "horizon": horizon,
        "unresolved": sorted(set(unresolved)),
    }


def partition_operations(question, parts):
    """Project whole-question offsets. Splitting must not flip or detach an action."""
    whole = interpret(question, None, partitioned=True)
    text = norm(question)
    mentions = [Mention(**item) for item in whole["operation_evidence"]]
    result = []
    offset = 0
    for part in parts:
        fragment = norm(part["quote"])
        start = text.find(fragment, offset)
        if start < 0:
            raise Gap("task_quotes_do_not_cover_question")
        offset = start + len(fragment)
        local = []
        for m in mentions:
            if not start <= m.start < offset:
                continue
            sign = m.negation
            if m.end > offset or sign and not (start <= sign[0] and sign[1] <= offset):
                raise Gap("Сохраните действие и его отрицание в одной части", "ambiguous")
            local.append(
                Mention(
                    m.operation,
                    m.start - start,
                    m.end - start,
                    (sign[0] - start, sign[1] - start) if sign else None,
                    max(0, m.subject_start - start) if m.subject_start is not None else None,
                )
            )
        result.append(local)
    return whole, result


def check_partition(question: str, requirements: list[dict], *, whole=None) -> None:
    """A part boundary must not change a mention's role or detach a filter."""
    whole = whole or interpret(question, None, partitioned=True)

    def joined(key):
        return [value for req in requirements for value in req[key]]

    def edits(conditions):
        # A phase of a horizon is local to its part. Several independent
        # horizons need not have one shared phase in the unsplit request.
        return [c for c in conditions if "quote" in c or c["action"] == "exclude"]

    if (
        edits(whole["conditions"]) != edits(joined("conditions"))
        or set(whole["operations"]) != set(joined("operations"))
        or whole["level_subjects"] != joined("level_subjects")
        or [(m["operation"], bool(m["negation"])) for m in whole["operation_evidence"]]
        != [(m["operation"], bool(m["negation"])) for m in joined("operation_evidence")]
        or len(whole.get("open_criteria", []))
        > sum(len(r.get("open_criteria", [])) for r in requirements)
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
