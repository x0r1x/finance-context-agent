"""Formula dependencies are not proof that a particular input supplied the result."""

from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from finance_context_agent.agent.domain import Name


class Node(BaseModel, frozen=True):
    node_id: Name
    sheet: str | None = None
    addr: str | None = None
    row_key: str | None = None
    period_id: str | None = None
    node_type: str | None = None
    formula: str | None = None
    cached_value: str | None = None
    depth: StrictInt = Field(ge=0)


class Edge(BaseModel, frozen=True):
    source: Name
    target: Name
    kind: str | None = None
    members_total: StrictInt | None = Field(default=None, ge=0)
    members_shown: StrictInt | None = Field(default=None, ge=0)


class Trace(BaseModel, frozen=True):
    origin: Name
    direction: Literal["precedents", "dependents"]
    depth: StrictInt
    stopped: str | None
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    gaps: tuple[str, ...] = ()


def trace(
    document: dict, *, origin: str, direction: str, depth: int, gaps: tuple[str, ...],
) -> Trace:
    graph = Trace.model_validate(document)
    if (graph.origin, graph.direction, graph.depth) != (origin, direction, depth):
        raise ValueError("wrong trace request")
    issues = [*gaps, *graph.gaps]
    if not graph.nodes or graph.stopped not in {"leaf", "input", "complete"}:
        issues.append(f"trace stopped: {graph.stopped or 'unknown'}")
    if not any(n.depth == 0 for n in graph.nodes):
        issues.append("missing trace root")
    if graph.stopped == "complete" and not graph.edges:
        issues.append("no reported dependencies")
    ids = {node.node_id for node in graph.nodes}
    if len(ids) != len(graph.nodes) or any(node.depth > depth for node in graph.nodes):
        raise ValueError("inconsistent trace nodes")
    for edge in graph.edges:
        if edge.target not in ids or edge.source not in ids:
            issues.append("missing trace node")
        shown, total = edge.members_shown, edge.members_total
        if shown is not None and total is not None and shown > total:
            raise ValueError("inconsistent range coverage")
        if shown != total:
            issues.append("range members omitted")
    return graph.model_copy(update={"gaps": tuple(dict.fromkeys(issues))})
