"""Literal constraints that can be checked independently of the question interpreter."""

import ast
import re
from dataclasses import replace

from finance_context_agent.agent.domain import Position, Request, Requirement
from finance_context_agent.agent.memory.scenario import State
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.arithmetic import _parse
from finance_context_agent.agent.verify.claims import Execution, Plan, Source
from finance_context_agent.agent.verify.locators import Locators, ordinal

_SYMBOL = re.compile(r"<=|>=|[+−<>=≤≥-]|\b(?:минус|плюс|minus|plus)\b", re.I)
_HYPHENATED = re.compile(r"\w+(?:-\w+)+")
_DATE = re.compile(r"(?:\d{4}-\d{2}(?:-\d{2})?|\d{2}-\d{2}-\d{4})")
_VARIANCE = re.compile(r"\b(?:отклонени[ея]|variance)\b", re.I)
_MULTIPLY = re.compile(
    r"\b(?:(?P<twice>удво(?:й(?:те)?|ить)|double)|утро(?:й(?:те)?|ить)|triple)\b", re.I,
)
_ADD = re.compile(r"\b(?:сложи(?:те|ть)?|суммиру\w*|add|sum|total\s+of)\b", re.I)
_SUM_NOUN = re.compile(r"\b(?:сумм[ау]|total)\b", re.I)
_SHARED = re.compile(
    r"(?:both|об[ае])\s+(?:(?:only|только)\s+)?(?:for|in|за|в)\s+"
    r"(?:\d{4}|[A-Z]{3})(?:\s+год)?(?:\s+(?:only|только))?", re.I,
)
_PREDICATE = {"<": "lt", "<=": "le", "≤": "le", "=": "eq", ">": "gt", ">=": "ge", "≥": "ge"}

# Only the semantic roles defined by the publisher. Labels and row keys are not
# evidence of a role, even if they happen to contain the requested word.
_ROLE = re.compile(
    r"\b(?:(?P<actual>actuals?|факт(?:а|у|ом|е|ическ[а-яё]*)?)"
    r"|(?P<plan>plan(?:s|ned)?|budget(?:s|ed)?|(?:план|бюджет)(?:а|у|ом|е|ов[а-яё]*|н[а-яё]*)?)"
    r"|(?P<forecast>forecasts?|прогноз(?:а|у|ом|е|н[а-яё]*)?))\b", re.I,
)
_EXCLUSION = r"без|кроме|исключ(?:и|ите|ить|ая)|without|except|exclud(?:e|ing)|ignore"
_NEGATION = re.compile(
    rf"\b(?:{_EXCLUSION}|excluded|не(?!\s+только)|not(?!\s+only)|no|don['’]t)\b", re.I,
)
_COMMA = r"(?:(?<!\d),|,(?!\d))"
_BREAK = r"(?:[;.?\n]+|!(?!\$?[a-z]{1,3}\$?[1-9]\d*\b))"
_CLAUSE = re.compile(
    rf"{_COMMA}|{_BREAK}|\b(?:но|but)\b|(?=\b(?:{_EXCLUSION})\b)"
    r"|\b(?:и|and)\s+(?=не\b|(?:do\s+)?not\b|don['’]t\b)", re.I,
)
_SENTENCE = re.compile(_BREAK, re.I)
_LIST = re.compile(rf"{_COMMA}|\s+\b(?:и|and|а также)\b\s+", re.I)
_LIST_REFERENCE = re.compile(
    r"(?:\w+\s+)?(?:этот|эту|том же|this|that|the same)\s+(?:\w+\s+)?"
    r"(?:список|порядок|порядке|последовательность|list|order|sequence)", re.I,
)


def _roles(text: str) -> tuple[tuple[str, ...], set[str]]:
    """Polarity belongs to the clause, irrespective of the verb or word order."""
    required, excluded = [], set()
    for part in _CLAUSE.split(text):
        negative = _NEGATION.search(part)
        for match in _ROLE.finditer(part):
            if negative:
                excluded.add(match.lastgroup)
            else:
                required.append(match.lastgroup)
    return tuple(required), excluded


def _check_role(source: Source, required: tuple[str, ...], excluded: set[str]) -> None:
    point = source.position
    role = getattr(point, "role", None)
    if (getattr(point, "role_state", None) != "confirmed" or role in (None, "other")
            or role in excluded or (required and set(required) != {role})):
        raise ValueError("unconfirmed or prohibited question role")


def validate_prior_roles(question: str, plan: Plan) -> None:
    """Reproduce v1 selection only for retirement of a saved direct quote.

    The earlier check inspected the words immediately beside a role. Keep
    that exact rule out of planning, publication and ordinary replay.
    """
    if _SYMBOL.search(question):
        raise ValueError("cannot migrate an incompatible operation")
    before = re.compile(
        r"\b(?:без(?: уч[её]та)?|кроме|исключ(?:и|ите|ить|ая)"
        r"|не(?: включ\w*| учитыв\w*| использ\w*| бери)?"
        r"|without|except|exclud\w*|ignore|no|not(?: include| use)?)\s+(?:the\s+)?$", re.I,
    )
    after = re.compile(
        r"\s+(?:не (?:включ\w*|учитыв\w*|использ\w*|бери)|исключ\w*|excluded)\b", re.I,
    )
    text = " ".join(question.split())
    required, excluded = [], set()
    start = 0
    for match in _ROLE.finditer(text):
        if before.search(text, start, match.start()) or after.match(text, match.end()):
            excluded.add(match.lastgroup)
        else:
            required.append(match.lastgroup)
        start = match.end()
    sources = {s.key: s for s in plan.sources}
    if required == ["actual", "plan"] and _VARIANCE.search(text):
        raise ValueError("not a prior role selection")
    for i, claim in enumerate(plan.claims):
        if claim.operation != "value" or claim.left not in sources:
            raise ValueError("not a prior direct source")
        roles = tuple(required)
        if len(set(roles)) > 1:
            if len(roles) != len(plan.claims):
                raise ValueError("invalid prior role selection")
            roles = (roles[i],)
        # v1 had no exclusion check for ordinary row names. The structural
        # excluded_rows constraint is still checked before reaching here.
        if required or excluded:
            _check_role(sources[claim.left], roles, excluded)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def _anchors(source: Source) -> set[str]:
    point = source.position
    return _words(f"{source.label} {point.row_key} {point.cell}")


def _normal(value: str) -> str:
    return " ".join(value.casefold().replace("ё", "е").replace("-", " ").split())


def _first_mention(text: str, source: Source) -> int | None:
    names = (source.label, source.position.row_key, source.position.cell)
    return min((m.start() for name in map(_normal, names)
                if name and (m := re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text))),
               default=None)


def _mentions(text: str, source: Source) -> bool:
    """A shared adjective alone cannot establish an independent quote."""
    return _first_mention(_normal(text), source) is not None


def named_row(question: str, catalogue: tuple[Source, ...]) -> tuple[str, str] | None:
    """Return an unambiguous affirmative row mention, never an inferred synonym."""
    positive = [p for p in _CLAUSE.split(question) if not _NEGATION.search(p)]
    rows = {(s.position.sheet, s.position.row_key) for s in catalogue
            if any(_mentions(part, s) for part in positive)}
    return next(iter(rows)) if len(rows) == 1 else None


def _caption_matches(part: str, sources: tuple[Source, ...] | list[Source]) -> list[Source]:
    """Use the same evidence for a list item on selection and on coverage."""
    matches = [s for s in sources if _mentions(part, s)]
    if matches:
        return matches
    # A short caption is allowed only with every modifier in the same label.
    words = _words(part)
    return [s for s in sources if words and words <= _words(s.label)]


def check_named_list(
    question: str, catalogue: tuple[Source, ...], selected: tuple[Source, ...],
) -> None:
    """A fully named list constrains every point, including later extensions."""
    if len(selected) < 2:
        return
    parts = [p for p in _parts(question) if not _NEGATION.search(p)]
    if not parts:
        return
    # A detached qualification or guess does not authorize an extra row.
    # Preserve all independently grounded members, including short captions.
    rows = {(s.position.sheet, s.position.row_key)
            for part in parts for s in _caption_matches(part, catalogue)}
    if not rows:
        return
    if any((s.position.sheet, s.position.row_key) not in rows for s in selected):
        raise ValueError("unexpected source outside requested list")
    if len({s.position for s in selected}) != len(selected):
        raise ValueError("repeated source in requested list")


def _check_excluded_list(
    question: str, inputs: tuple[Source, ...], catalogue: tuple[Source, ...],
) -> None:
    """A comma does not end a prohibition when only row names follow it."""
    for sentence in _SENTENCE.split(question):
        excluding = False
        for part in re.split(_COMMA, sentence):
            if _NEGATION.search(part):
                excluding = True
            elif excluding:
                lead = _normal(_LIST.split(part.strip(), maxsplit=1)[0])
                first = min((at for src in catalogue
                             if (at := _first_mention(lead, src)) is not None), default=None)
                if first and _words(_ROLE.sub("", lead[:first])) - {"the"}:
                    excluding = False
                elif any(_mentions(part, source) for source in inputs):
                    raise ValueError("source inside a prohibited list")


def _check_prohibitions(question: str, inputs: tuple[Source, ...], *, bound: bool) -> None:
    parts = [p for p in _CLAUSE.split(question) if _words(p)]
    positive = [p for p in parts if not _NEGATION.search(p)]
    for part in parts:
        if not _NEGATION.search(part):
            continue
        # A ban on a role is checked against the publisher, not a label.
        # A negative instruction alone never requests its complement.
        if not positive or _SYMBOL.search(part):
            raise ValueError("prohibited action")
        # The role only qualifies its own item. A coordinated exclusion
        # may name another row irrespective of that row's role.
        names = [term for term in _LIST.split(part) if not _ROLE.search(term)]
        for source in inputs:
            # A supplied structural contract may translate the positive term.
            # A new free-text binding has no such independent support.
            if any(_mentions(term, source) for term in names) or (
                names and not bound and not (
                    any(_mentions(p, source) or Locators.read(p).matches(source.position)
                        for p in positive)
                    or _mentions(question, source)
                    and re.match(r"^(?:без|without)\b", part.strip(), re.I)
                )
            ):
                raise ValueError("prohibited or ambiguous source")


def _parts(question: str, operands: tuple[Source, ...] = ()) -> list[str]:
    """Split coordinated requests, keeping an expression's operand list intact."""
    parts = []
    for sentence in _SENTENCE.split(question):
        sign = _SYMBOL.search(sentence)
        if sign and len(operands) == 2:
            # Join an operand definition ('a-b on rent and tax') only if
            # both operands are named after the formula. Variable names in
            # an analyst's execution cannot consume the next request.
            items = _LIST.split(sentence)
            for i, item in enumerate(items[:-1]):
                if op := _SYMBOL.search(item):
                    tail = re.sub(r"^\s*\w+", "", item[op.end():], count=1)
                    if any(_mentions(tail, source) and _mentions(items[i + 1], other)
                           for source, other in (operands, operands[::-1])):
                        items[i:i + 2] = [f"{item} {items[i + 1]}"]
                    break
            parts.extend(items)
        elif _NEGATION.search(sentence) and not sign:
            # Separate the excluded clause before counting the affirmative
            # list. An exclusion qualifies a single item, not a second quote.
            positive = [item for clause in _CLAUSE.split(sentence)
                        if not _NEGATION.search(clause)
                        for item in _LIST.split(clause) if _words(item)]
            parts.extend(positive if len(positive) > 1 else [sentence])
        else:
            parts.extend(_LIST.split(sentence))
    return [p.strip() for p in parts if _words(p) or _SYMBOL.search(p)]


def _locator_clauses(question: str) -> list[str]:
    """A nominal modifier ('without discounts') need not govern a following year."""
    parts = []
    for clause in _CLAUSE.split(question):
        if re.match(r"^\s*(?:без|without)\s+", clause, re.I):
            suffix = re.search(r"\s+(?:за|из|в|на|for|from|in|at)\s+", clause, re.I)
            if suffix:
                prefix = clause[:suffix.start()]
                scope = Locators.read(prefix)
                if not (scope.years or scope.cells or scope.units or _ROLE.search(prefix)):
                    parts.append(prefix)
                    clause = clause[suffix.end():]
        parts.append(clause)
    return parts


def literal_scope(question: str) -> Locators:
    return Locators.read(", ".join(
        p for p in _locator_clauses(question) if not _NEGATION.search(p)
    ))


def displayed(question: str, state: State | None) -> Position | None:
    which = ordinal(question, presentation=bool(state and state.display))
    if not which:
        return None
    if state is None or state.displayed_at != state.viewed:
        raise ValueError("no presentation in the viewed version")
    return state.shown_point(which).source


def direct_positions(plan: Plan) -> tuple[Position, ...]:
    by_key = {s.key: s.position for s in plan.sources}
    return tuple(by_key[c.left] for c in plan.claims
                 if c.operation == "value" and c.left in by_key)


class LocatorMismatch(ValueError):
    """The input set does not support the literal selection for this result."""


def _addressed_sum(terms: list[str]) -> bool:
    """A cell serving as an addend is not a second request for a quote."""
    return (len(terms) > 1 and bool(_ADD.search(terms[0]) or _SUM_NOUN.search(terms[0]))
            and all(len(Locators.read(p).cells) == 1 for p in terms)
            and all(re.fullmatch(
                r"(?:(?:из|from)\s+)?(?:(?:'[^']+'|[\w.]+)!)?\$?[a-z]{1,3}\$?\d+"
                r"(?:\s+(?:за|for|в|in)\s+(?:\d{4}|[a-z]{3})(?:\s+год)?)?",
                p.strip(), re.I,
            ) for p in terms[1:]))


def _sum_terms(question: str) -> tuple[str, ...]:
    """Only the arguments of a single additive instruction, with no trailing request."""
    clauses = [s.strip() for s in _SENTENCE.split(question) if _words(s)]
    if len(clauses) != 1 or not (verb := _ADD.search(clauses[0])):
        return ()
    terms = _LIST.split(clauses[0][verb.end():].strip())
    if len(terms) < 2:
        return ()
    # Period membership is checked independently, against each operand.
    return tuple(_normal(re.sub(r"\s+(?:за|for|in)\s+\d{4}(?:\s+год)?$", "", t, flags=re.I))
                 for t in terms)


def _names_addend(term: str, source: Source) -> bool:
    label = _normal(source.label)
    if term in {label, _normal(source.position.row_key)}:
        return True
    # A multi-word caption can have an accusative head. Require the entire
    # remaining phrase verbatim, not merely a shared word or prefix.
    head, _, tail = label.partition(" ")
    ending = {"а": "у", "я": "ю"}.get(head[-1:])
    return bool(ending and tail and term == head[:-1] + ending + " " + tail)


def separate_scopes(question: str, kinds: tuple[str, ...]) -> tuple[Locators, ...]:
    """Only split a mixed answer if every clause independently locates its own input."""
    if "source" not in kinds or "calculation" not in kinds or _SYMBOL.search(question):
        return ()
    clauses = [s for s in _SENTENCE.split(question) if _words(s)]
    if any(len(terms := _LIST.split(s)) != 1 and not _addressed_sum(terms) for s in clauses):
        return ()
    scopes = tuple(literal_scope(s) for s in clauses)
    if len(scopes) != len(kinds) or not all(s.cells or s.years or s.units for s in scopes):
        return ()
    return scopes


def _same_target(
    old: Requirement, item: Requirement, text: str, catalogue: tuple[Source, ...], book: Book,
) -> bool:
    if item.model_copy(update={"key": old.key}) == old:
        return True
    # positions-1 may tighten a whole-question quote to the single clause
    # for this point. Preserve all other fields, especially the exact ref.
    previous, current = getattr(old, "source_quote", None), getattr(item, "source_quote", None)
    if (old.kind != "source" or not previous or not current or len(old.references) != 1
            or item.model_copy(update={"key": old.key, "source_quote": previous}) != old):
        return False
    from finance_context_agent.agent.verify.selection import named_in_request

    source = next((s for s in catalogue if s.position.reference == old.references[0]), None)
    return source is not None and all(
        named_in_request(text, source, quote=q, book=book) for q in (previous, current)
    )


def retained_keys(
    before: Request, after: Request, catalogue: tuple[Source, ...], book: Book,
) -> dict[str, str]:
    """Match each old obligation at most once, independently of its display ordinal."""
    moved = {}
    remaining = list(after.requirements)
    for old in before.requirements:
        for item in remaining:
            if _same_target(old, item, before.question, catalogue, book):
                moved[old.key] = item.key
                remaining.remove(item)
                break
    return moved


def _factor(task: str, inputs: tuple[Source, ...] = ()) -> int | None:
    if not _MULTIPLY.search(task):
        return None
    # An operation word inside a literal caption can name the requested
    # metric. A separate command outside the caption must still be checked.
    for source in inputs:
        label = source.label.strip()
        if _MULTIPLY.search(label):
            task = re.sub(rf"(?<!\w){re.escape(label)}(?!\w)", "_", task, flags=re.I)
    matches = [m for clause in _CLAUSE.split(task) if not _NEGATION.search(clause)
               for m in _MULTIPLY.finditer(clause)]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("ambiguous multiplication")
    return 2 if matches[0]["twice"] else 3


def _check_product(factor: int, run: Execution) -> None:
    """Require the requested operation, independently of the numerical result."""
    names, program = _parse(run.expression)
    if len(names) == 1:
        name, = names
        if (len(program) == 3 and isinstance(program[-1], ast.Mult)
                and program[:2] in ([factor, name], [name, factor])):
            return
        if (program.count(name) == factor and len(program) == 2 * factor - 1
                and all(t == name or isinstance(t, ast.Add) for t in program)):
            return
    raise ValueError("wrong multiplier for question")


def check_result_kinds(
    question: str, kinds: tuple[str, ...], inputs: tuple[tuple[Source, ...], ...],
    *, previous: tuple[str, ...] = (), named: bool = False,
) -> None:
    """A source inside a calculation does not answer a request for that source.

    Apply this to interpreted questions, never infer a new method for a caller-
    supplied contract. Symbols, sums and role deltas have separate operand checks.
    """
    scopes = separate_scopes(question, kinds)
    clauses = [s.strip() for s in _SENTENCE.split(question) if _words(s)]
    for index, kind in enumerate(kinds):
        task = clauses[index] if scopes else question.strip()
        if kind == "source":
            continue
        positive = [p for p in _CLAUSE.split(task) if not _NEGATION.search(p)]
        if (_factor(task, inputs[index])
                or any(_SYMBOL.search(p) or _ADD.search(p) for p in positive)
                or _addressed_sum(_LIST.split(task.rstrip(".!?")))
                or _roles(task)[0] == ("actual", "plan") and _VARIANCE.search(task)):
            continue
        # The first interpretation may propose an implicit method for an open
        # analytical question. It cannot turn a literal lookup into arithmetic,
        # or add a method to an existing selection without independent support.
        additional = previous and kinds.count(kind) > previous.count(kind)
        if named or literal_scope(task).cells or additional:
            raise ValueError("the requested operation is not established by the question")


def _series_identity(point: Position) -> tuple[str, ...]:
    return point.sheet, point.row_key, point.owner, point.axis, point.basis, point.unit


def check_inputs(
    scope: Locators, inputs: tuple[Source, ...], index: int, count: int, *, whole: bool = True,
) -> None:
    """Require coverage of the targets AND adherence of every operand to shared filters."""
    points = tuple(s.position for s in inputs)
    try:
        if whole and len(scope.cells) > 1 and len(scope.cells) != len(points):
            raise ValueError("wrong operand count for the addressed list")
        if len(points) == 1:
            scope.check(points[0], index, count)
            return
        if replace(scope, count=None).incomplete(points):
            raise ValueError("missing requested operand")
        # One address names one operand. Years and denominations constrain all
        # inputs unless distinct locators were given for individual operands.
        if len(scope.cells) == 1 and len(scope.years) <= 1 and len(scope.units) <= 1:
            if not any(scope.matches(point) for point in points):
                raise ValueError("wrong qualifiers for the addressed operand")
        shared = replace(scope, cells=scope.cells if len(scope.cells) > 1 else (), order_field=None)
        for i, point in enumerate(points):
            # An explicitly temporal comparison can read the immediately
            # preceding year of the same series, never an arbitrary neighbour.
            if (scope.prior_period and len(scope.years) == 1
                    and point.period == str(int(scope.years[0]) - 1)
                    and any(
                        other.period == scope.years[0]
                        and _series_identity(other) == _series_identity(point) for other in points
                    )):
                replace(shared, years=()).check(point, i, len(points))
            else:
                shared.check(point, i, len(points))
    except ValueError as exc:
        raise LocatorMismatch(str(exc)) from exc


def missing_quotes(question: str, plan: Plan) -> bool:
    """Check separate requests against direct claims, never against input operands.

    A whole-question quote and the number of proposed targets are not evidence
    that independent parts of the request were addressed.
    """
    sources = {s.key: s for s in plan.sources}
    direct = [sources[c.left] for c in plan.claims
              if c.operation == "value" and c.left in sources]
    kinds = tuple("source" if c.left in sources else "calculation" for c in plan.claims)
    if (plan.selection_check and all(c.operation == "value" for c in plan.claims)
            and separate_scopes(question, kinds)):
        return bool(plan.selection_check.blocked)
    if plan.selection_check is not None and len(direct) == len(plan.claims):
        scope = literal_scope(question)
        if scope.incomplete(tuple(s.position for s in direct)):
            return True
        # Address and currency describe one point. Neither qualifier requests
        # another amount. Likewise an ordering modifier qualifies the list.
        if plan.selection_check.prior is not None:
            question = re.sub(
                r"\b(?:адрес\w*|валют\w*|address|currency)\s+(?:и|and)\s+"
                r"(?:адрес\w*|валют\w*|address|currency)\b", "metadata", question, flags=re.I,
            )
        if scope.order_field:
            # A list ordered by literal locators has already been checked
            # in claim order. An additional subject is still independent.
            question = re.sub(
                r"(?:,\s*|\s+(?:и|and)\s+)(?=[^,;.?!]*\b"
                r"(?:сначала|сперва|начни(?:те)? с|начиная с|затем|потом|first|then|"
                r"start(?:ing)? with)\b)", " ", question, flags=re.I,
            )
    operands = tuple(sources[b.source] for e in plan.executions for b in e.inputs)
    parts = _parts(question, operands)
    if len(parts) <= 1:
        return False
    operation = _SYMBOL.search(question)
    if plan.selection_check and not direct and len(plan.claims) == 1 and not operation:
        # A single sum of explicitly identified terms is one answer. Never
        # consume a separate request just because it mentions an operand.
        terms = [p for p in parts if not _NEGATION.search(p)]
        names = _sum_terms(question)
        addressed = _addressed_sum(terms)
        if addressed or names:
            run = next((e for e in plan.executions if e.execution_id == plan.claims[0].left), None)
            if not run:
                return True
            positions = tuple(sources[b.source].position for b in run.inputs)
            scope = literal_scope(question)
            if len(set(positions)) != len(terms) or scope.incomplete(positions):
                return True
            if addressed:
                return False
            # Match the actual expression order, not sorted binding names.
            variables, _ = _parse(run.expression)
            by_name = {b.name: sources[b.source] for b in run.inputs}
            return len(variables) != len(names) or any(
                not _names_addend(term, by_name[var])
                for term, var in zip(names, variables, strict=True)
            )
    requests = []
    fixed = False
    for part in parts:
        if _SYMBOL.search(part):
            continue
        if operation and plan.selection_check and _SHARED.fullmatch(part):
            continue
        if _NEGATION.search(part):
            if operation:
                requests.extend(p for p in _CLAUSE.split(part)
                                if _words(p) and not _NEGATION.search(p))
            continue
        # A stand-alone role qualifies a selection. A proposed numerical
        # answer to the operation is not a second request for a source.
        if role := _ROLE.search(part):
            prefix = _words(part[:role.start()]) - {"the"}
            if role.end() == len(part) and (not prefix or (
                len(prefix) == 1 and any(part == s.strip() for s in _SENTENCE.split(question))
            )):
                continue
        if (re.match(r"^(?:is (?:that|it|this)|это|верно)\b", part, re.I)
                and re.search(r"\d", part)):
            continue
        # A reference back to the list constrains its membership and order.
        # It cannot prove a new fact or excuse a missing member.
        if len(requests) >= 2 and _LIST_REFERENCE.fullmatch(part):
            fixed = True
            continue
        requests.append(part)
    if not operation and len(requests) <= 1:
        return False
    remaining = list(direct)
    if fixed and len(remaining) != len(requests):
        return True
    for part in requests:
        matches = ([s for s in remaining if _mentions(part, s)]
                   if operation else _caption_matches(part, remaining))
        if not matches or (fixed and remaining[0] not in matches):
            return True
        remaining.remove(matches[0])
    return False


def _ordered(text: str, source: Source, other: Source, *, alias: bool) -> bool:
    """Only distinctive source evidence establishes an operand's side of the sign."""
    words = _words(text)
    own, alternate = _anchors(source), _anchors(other)
    if words & (alternate - own):
        return False
    if words & (own - alternate):
        return True
    a, b = source.position, other.position
    if a.row_key == b.row_key and a.period != b.period:
        return a.period.casefold() in words and b.period.casefold() not in words
    return alias or bool(_roles(text)[0] and getattr(a, "role", None) != getattr(b, "role", None))


def _binary_inputs(run: Execution, sign: str, sources: dict[str, Source]) -> tuple[Source, ...]:
    # First-use order alone would also accept a-b, a+b+b, or an added constant.
    # Replay the same bounded grammar as verification, without evaluating the expression.
    _, program = _parse(run.expression)
    op = ast.Add if sign == "+" else ast.Sub
    by_name = {b.name: b.source for b in run.inputs}
    if (len(program) != 3 or not isinstance(program[-1], op)
            or len(by_name) != 2 or set(program[:2]) != by_name.keys()):
        raise ValueError("wrong calculation for question operator")
    return tuple(sources[by_name[name]] for name in program[:2])


def check_selection(
    question: str, kinds: tuple[str, ...], item: Requirement, inputs: tuple[Source, ...],
    *, index: int, execution: Execution | None = None, bound: bool = False,
    catalogue: tuple[Source, ...] = (), literals: bool = True, free: bool = False,
) -> None:
    """Fail closed for a compound expression whose scope cannot be established."""
    count = len(kinds)
    if "-" in question:
        # Preserve hyphens inside catalogued identifiers and periods.
        names = {name.casefold() for s in inputs
                 for field in (s.label, s.position.row_key, s.position.period, s.position.sheet)
                 for name in _HYPHENATED.findall(field)}
        question = _HYPHENATED.sub(
            lambda m: m[0].replace("-", " ")
            if m[0].casefold() in names or _DATE.fullmatch(m[0]) else m[0], question,
        )
    signs = list(_SYMBOL.finditer(question))
    _check_excluded_list(question, inputs, catalogue or inputs)
    _check_prohibitions(question, inputs, bound=bound)
    if literals:
        for clause in _locator_clauses(question):
            if _NEGATION.search(clause):
                forbidden = Locators.read(clause)
                if any(forbidden.matches(s.position) for s in inputs):
                    raise ValueError("excluded position")
        scope = literal_scope(question)
        if not signs or count == 1 or free:
            if item.kind == "source" and scope.count and kinds.count("source") > scope.count:
                raise ValueError("too many requested results")
            scopes = separate_scopes(question, kinds)
            scope = scopes[index] if scopes else scope
            task = question
            if scopes:
                task = [s for s in _SENTENCE.split(question) if _words(s)][index]
            if factor := _factor(task, inputs):
                if item.kind != "calculation" or len(inputs) != 1:
                    raise ValueError("the requested multiple needs a single operand")
                if execution is not None:
                    _check_product(factor, execution)
            if not signs and (_ADD.search(task) or _addressed_sum(_LIST.split(task.rstrip(".!?")))):
                if item.kind != "calculation":
                    raise ValueError("the requested sum needs a calculation")
                scope = replace(scope, prior_period=False)
                distinct = len({s.position for s in inputs})
                if distinct < 2 or distinct != len(inputs) or (scope.count == 2 and distinct != 2):
                    raise LocatorMismatch("wrong number of addends")
                parts = [p for p in _LIST.split(task) if not _NEGATION.search(p)]
                # A second sentence cannot add a hidden operand. Coverage
                # separately checks whether it needs a result of its own.
                additions = [s for s in _SENTENCE.split(task) if _ADD.search(s)]
                names = _sum_terms(additions[0]) if len(additions) == 1 else ()
                if names and len(names) != len(inputs):
                    raise LocatorMismatch("wrong number of named addends")
                if names and not bound:
                    for term, source in zip(names, inputs, strict=True):
                        if (not _names_addend(term, source)
                                and any(_names_addend(term, other) for other in catalogue)):
                            raise LocatorMismatch("wrong named addend")
                if len(parts) == len(inputs) and all(Locators.read(p).years for p in parts):
                    for part, source in zip(parts, inputs, strict=True):
                        if (not _mentions(part, source)
                                and any(_mentions(part, other) for other in inputs)):
                            raise LocatorMismatch("wrong operand for the specified period")
                if execution is not None:
                    names, program = _parse(execution.expression)
                    if (len(names) < 2 or len(program) != 2 * len(names) - 1
                            or not all(isinstance(p, str | ast.Add) for p in program)):
                        raise ValueError("wrong addition")
            if (free and not signs and execution and len(inputs) == 2 and not scope.count
                    and not _ADD.search(question)
                    and not re.search(r"\b(?:только|исключительно|only|exclusively)\b", question,
                                      re.I)):
                # Unassessed period deltas have two roles, even if only the
                # target year was named. This is not a licence to add years.
                _, program = _parse(execution.expression)
                if len(program) == 3 and isinstance(program[-1], ast.Sub):
                    scope = replace(scope, prior_period=True)
            check_inputs(scope, inputs, index, count, whole=item.kind != "source")
    required, excluded = _roles(question)
    if not signs and required == ("actual", "plan") and _VARIANCE.search(question):
        if count != 1 or item.kind != "calculation" or len(inputs) != 2:
            raise ValueError("variance requires a calculation with both roles")
        if execution is not None:
            inputs = _binary_inputs(execution, "-", {s.key: s for s in inputs})
        for role, source in zip(required, inputs, strict=True):
            _check_role(source, (role,), excluded)
        return
    if not signs:
        if len(set(required)) > 1:
            if len(required) != count or item.kind != "source":
                raise ValueError("a separate result is required for each question role")
            required = (required[index],)
        if required or excluded:
            for source in inputs:
                _check_role(source, required, excluded)
        return
    if len(signs) != 1 or kinds.count("source") != count - 1:
        raise ValueError("explicit operator needs one ordered pair of operands")
    # Isolate the operation even if the interpreter supplied just one target.
    parts = _parts(question, inputs)
    if item.kind == "source":
        separate = (p for p in parts if not _SYMBOL.search(p) and not _NEGATION.search(p))
        if len(inputs) != 1 or not any(_mentions(s, inputs[0]) for s in separate):
            raise ValueError("no independent request for this source")
        if required or excluded:
            _check_role(inputs[0], required, excluded)
        return
    question = next(part for part in parts if _SYMBOL.search(part))
    if literals and count > 1:
        check_inputs(literal_scope(question), inputs, 0, 1)
    signs = list(_SYMBOL.finditer(question))
    if len(inputs) != 2:
        raise ValueError("explicit operator needs one ordered pair of operands")
    token, = signs
    sign = token.group().casefold()
    verbal = sign.isalpha()
    if verbal:
        sign = "+" if sign in {"plus", "плюс"} else "-"
    if sign in _PREDICATE:
        if item.kind != "comparison" or item.comparator != _PREDICATE[sign]:
            raise ValueError("wrong question comparison")
    elif item.kind == "calculation":
        if execution is not None:
            inputs = _binary_inputs(execution, sign, {s.key: s for s in inputs})
    elif item.kind != "difference" or sign == "+":
        raise ValueError("wrong question operation")
    first, second = inputs
    # A caller can provide an ordered translation for a verbal request (e.g. the
    # labels are in another language). Never grant that latitude to bind_question.
    alias = (bound and verbal and item.kind == "difference"
             and item.source_sets == ((first.position.row_key, second.position.row_key),))
    left, right = question[:token.start()], question[token.end():]
    if execution and getattr(item, "references", ()):
        # A caller may name the variables in the question. The contract still
        # checks the exact references in expression order, independent of names.
        formula = re.search(rf"(?<!\w){re.escape(execution.expression)}(?!\w)", question)
        alias = bool(formula)
        if formula:
            # Both operand names may be listed after the literal expression.
            # Check their order there as well as the exact ordered references.
            a, b = _anchors(first), _anchors(second)
            suffix = question[formula.end():]
            if _words(suffix) & (a - b) and _words(suffix) & (b - a):
                cut = next(m.start() for m in re.finditer(r"\w+", suffix) if _words(m[0]) & (b - a))
                left += " " + suffix[:cut]
                right = suffix[cut:]
    for text, source, other in ((left, first, second), (right, second, first)):
        if literals:
            Locators.read(text).check(source.position)
        if required or excluded:
            _check_role(source, _roles(text)[0] or required, excluded)
        if not _ordered(text, source, other, alias=alias or free):
            raise ValueError("wrong operand order or ambiguous question")
