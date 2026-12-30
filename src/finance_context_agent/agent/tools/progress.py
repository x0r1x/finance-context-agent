"""Compare successful tool actions by their meaning, not by transport IDs."""

import ast
from collections import Counter
from decimal import Decimal
from typing import Any

from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.tools.operations import Calculate, Rank, Read


def _formula(calc: Calculate) -> str:
    # calculate already validated the tree. Canonicalize without evaluating it again.
    expression = calc.expression.strip()

    def term(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return calc.bindings[node.id]
        if isinstance(node, ast.Constant):
            value = Decimal(str(ast.get_source_segment(expression, node)))
            digits = format(value, "f")
            return digits.rstrip("0").rstrip(".") if "." in digits else digits
        if isinstance(node, ast.UnaryOp):
            return f"{type(node.op).__name__}({term(node.operand)})"
        if not isinstance(node, ast.BinOp):
            raise ValueError("unsupported calculation")
        args = [term(node.left), term(node.right)]
        if isinstance(node.op, ast.Add | ast.Mult):
            args.sort()
        return f"{type(node.op).__name__}({','.join(args)})"

    return term(ast.parse(expression, mode="eval").body)


def observation(
    run: Investigation, tool: Read | Rank | Calculate, result: dict[str, Any],
) -> tuple:
    if isinstance(tool, Calculate):
        return ("calculation", tool.operation, _formula(tool), result["unit"])
    # Only catalogue slots count. Varying invented row keys must not keep a turn alive.
    rows = set(tool.row_keys)
    periods = (tool.period,) if isinstance(tool, Rank) else tool.periods
    wanted = set(periods) if periods else None
    requested = {(r.position_id, r.binding_id) for r in tool.references or ()}
    slots = []
    for row in run.book.rows:
        if row.row_key not in rows:
            continue
        positions = row.positions
        if not requested:
            # Unconfirmed slots and their multiplicity are discoveries as well.
            missing = Counter(row.periods) - Counter(p.period for p in positions)
            slots.extend((row.sheet, row.row_key, p) for p in missing.elements()
                         if wanted is None or p in wanted)
        if positions:
            slots.extend(
                (row.sheet, row.row_key, p.period, p.position_id, p.binding_id) for p in positions
                if (wanted is None or p.period in wanted)
                and (not requested or (p.position_id, p.binding_id) in requested)
            )
    slots.sort()
    points = [item["id"] for item in result["observations"]]
    if requested:
        known = {s[-2:]: s for s in slots}
        ordered = ((r.position_id, r.binding_id) for r in tool.references)
        slots = [known[k] for k in ordered if k in known]
    if isinstance(tool, Rank):
        return ("rank", slots, tool.descending, points)
    return ("read", slots, points if requested else sorted(points))
