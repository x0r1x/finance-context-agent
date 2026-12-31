"""Literal constraints that can be checked independently of the question interpreter."""

import ast
import re

from finance_context_agent.agent.domain import Requirement
from finance_context_agent.agent.verify.arithmetic import _parse
from finance_context_agent.agent.verify.claims import Execution, Source

_SYMBOL = re.compile(r"<=|>=|[+−<>=≤≥-]|\b(?:минус|плюс|minus|plus)\b", re.I)
_HYPHENATED = re.compile(r"\w+(?:-\w+)+")
_DATE = re.compile(r"(?:\d{4}-\d{2}(?:-\d{2})?|\d{2}-\d{2}-\d{4})")
_VARIANCE = re.compile(r"\b(?:отклонени[ея]|variance)\b", re.I)
_PREDICATE = {"<": "lt", "<=": "le", "≤": "le", "=": "eq", ">": "gt", ">=": "ge", "≥": "ge"}

# Only the semantic roles defined by the publisher. Labels and row keys are not
# evidence of a role, even if they happen to contain the requested word.
_ROLE = re.compile(
    r"\b(?:(?P<actual>actuals?|факт(?:а|у|ом|е|ическ[а-яё]*)?)"
    r"|(?P<plan>plan(?:s|ned)?|budget(?:s|ed)?|(?:план|бюджет)(?:а|у|ом|е|ов[а-яё]*|н[а-яё]*)?)"
    r"|(?P<forecast>forecasts?|прогноз(?:а|у|ом|е|н[а-яё]*)?))\b", re.I,
)
_EXCLUDE_BEFORE = re.compile(
    r"\b(?:без(?: уч[её]та)?|кроме|исключ(?:и|ите|ить|ая)"
    r"|не(?: включ\w*| учитыв\w*| использ\w*| бери)?"
    r"|without|except|exclud\w*|ignore|no|not(?: include| use)?)\s+(?:the\s+)?$", re.I,
)
_EXCLUDE_AFTER = re.compile(
    r"\s+(?:не (?:включ\w*|учитыв\w*|использ\w*|бери)|исключ\w*|excluded)\b", re.I,
)


def _roles(text: str) -> tuple[tuple[str, ...], set[str]]:
    text = " ".join(text.split())
    required, excluded = [], set()
    start = 0
    for match in _ROLE.finditer(text):
        negative = (_EXCLUDE_BEFORE.search(text, start, match.start())
                    or _EXCLUDE_AFTER.match(text, match.end()))
        if negative:
            excluded.add(match.lastgroup)
        else:
            required.append(match.lastgroup)
        start = match.end()
    return tuple(required), excluded


def _check_role(source: Source, required: tuple[str, ...], excluded: set[str]) -> None:
    point = source.position
    role = getattr(point, "role", None)
    if (getattr(point, "role_state", None) != "confirmed" or role in (None, "other")
            or role in excluded or (required and set(required) != {role})):
        raise ValueError("unconfirmed or prohibited question role")


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def _anchors(source: Source) -> set[str]:
    point = source.position
    return _words(f"{source.label} {point.row_key} {point.cell}")


def _mentions(text: str, source: Source) -> bool:
    """A shared adjective alone cannot establish an independent quote."""
    def normal(value: str) -> str:
        return " ".join(value.casefold().replace("ё", "е").replace("-", " ").split())

    names = (source.label, source.position.row_key, source.position.cell)
    clause = normal(text)
    return any(name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", clause)
               for name in map(normal, names))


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
    if count > 1:
        # A separate quote and one operation can coexist. Never let two quotes
        # discharge the operation or infer the scope of multiple expressions.
        parts = re.split(r"[;.!?\n]", question)
        if item.kind == "source":
            separate = (part for part in parts if not _SYMBOL.search(part))
            if len(inputs) != 1 or not any(_mentions(s, inputs[0]) for s in separate):
                raise ValueError("no independent request for this source")
            if required or excluded:
                _check_role(inputs[0], required, excluded)
            return
        question = next(part for part in parts if _SYMBOL.search(part))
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
        if required or excluded:
            _check_role(source, _roles(text)[0] or required, excluded)
        if not _ordered(text, source, other, alias=alias):
            raise ValueError("wrong operand order or ambiguous question")
