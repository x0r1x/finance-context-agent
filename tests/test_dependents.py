"""Dependent walk over a parser trace. No graph turn and no model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from finance_context_agent.graph import walk_dependents

_FIXTURE = Path(__file__).parent / "fixtures" / "trace_dependents_direction.json"


def _node(node_id: str, row_key: str | None, depth: int = 0, **extra: Any) -> dict[str, Any]:
    node: dict[str, Any] = {"node_id": node_id, "depth": depth}
    if row_key is not None:
        node["row_key"] = row_key
    node.update(extra)
    return node


def _edge(source: str, target: str, kind: str | None = "ref") -> dict[str, Any]:
    edge: dict[str, Any] = {"source": source, "target": target}
    if kind is not None:
        edge["kind"] = kind
    return edge


def _doc(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    origin: str = "ebitda",
    depth: int = 2,
    stopped: str | None = "complete",
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "origin": origin,
        "direction": "dependents",
        "depth": depth,
        "nodes": nodes,
        "edges": edges,
    }
    if stopped is not None:
        document["stopped"] = stopped
    return document


def _row(result: dict[str, Any], key: str) -> dict[str, Any]:
    found = [row for row in result["rows"] if row["row_key"] == key]
    assert len(found) == 1
    return found[0]


def _texts(result: dict[str, Any]) -> str:
    return "\n".join(result["texts"])


def test_direction_fixture_walks_toward_the_formula() -> None:
    document = json.loads(_FIXTURE.read_text())
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert result["schema"] is False
    ocf = _row(result, "ocf")
    dscr = _row(result, "dscr")
    assert ocf["depth"] == 1
    assert ocf["chain"] == ["ebitda", "ocf"]
    assert ocf["path"] == ["EBITDA!C10", "OCF!D20"]
    assert dscr["depth"] == 2
    assert dscr["chain"] == ["ebitda", "ocf", "dscr"]
    assert dscr["path"] == ["EBITDA!C10", "OCF!D20", "DSCR!E30"]


def test_every_origin_cell_is_a_start() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("Model!D10", "ebitda"),
            _node("Model!E10", "ebitda"),
            _node("OCF!D20", "ocf", 1),
        ],
        [
            _edge("Model!D10", "Model!C10"),
            _edge("OCF!D20", "Model!E10"),
        ],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    ocf = _row(result, "ocf")
    assert ocf["depth"] == 1
    assert ocf["path"] == ["Model!E10", "OCF!D20"]


def test_intermediate_row_keeps_the_edge_count() -> None:
    document = _doc(
        [
            _node("EBITDA!C10", "ebitda"),
            _node("Revenue!B2", "revenue", 1),
            _node("Revenue!C2", "revenue", 2),
            _node("OCF!D20", "ocf", 3),
        ],
        [
            _edge("Revenue!B2", "EBITDA!C10"),
            _edge("Revenue!C2", "Revenue!B2"),
            _edge("OCF!D20", "Revenue!C2"),
        ],
        depth=3,
    )
    result = walk_dependents(document, origin="ebitda", depth=3)
    ocf = _row(result, "ocf")
    assert ocf["chain"] == ["ebitda", "revenue", "ocf"]
    assert ocf["depth"] == 3
    assert ocf["path"] == ["EBITDA!C10", "Revenue!B2", "Revenue!C2", "OCF!D20"]


def test_a_node_without_row_key_stays_on_the_path() -> None:
    document = _doc(
        [
            _node("EBITDA!C10", "ebitda"),
            _node("Model!Z1", None, 1),
            _node("OCF!D20", "ocf", 2),
        ],
        [
            _edge("Model!Z1", "EBITDA!C10"),
            _edge("OCF!D20", "Model!Z1"),
        ],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert [row["row_key"] for row in result["rows"]] == ["ocf"]
    ocf = _row(result, "ocf")
    assert ocf["chain"] == ["ebitda", "ocf"]
    assert ocf["depth"] == 2
    assert ocf["path"] == ["EBITDA!C10", "Model!Z1", "OCF!D20"]
    assert "Model!Z1" not in ocf["chain"]


def test_equal_paths_break_the_tie_before_compression() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("Model!A1", "aaa", 1),
            _node("Model!A2", "aaa", 2),
            _node("Model!B1", "aaa", 1),
            _node("Model!B2", "aaa", 2),
            _node("Model!D20", "ocf", 3),
        ],
        [
            _edge("Model!A1", "Model!C10"),
            _edge("Model!A2", "Model!A1"),
            _edge("Model!D20", "Model!A2"),
            _edge("Model!B1", "Model!C10"),
            _edge("Model!B2", "Model!B1"),
            _edge("Model!D20", "Model!B2"),
        ],
        depth=3,
    )
    result = walk_dependents(document, origin="ebitda", depth=3)
    ocf = _row(result, "ocf")
    assert ocf["chain"] == ["ebitda", "aaa", "ocf"]
    assert ocf["depth"] == 3
    assert ocf["path"] == ["Model!C10", "Model!A1", "Model!A2", "Model!D20"]


def test_directs_follow_node_order_not_edge_order() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("Revenue!D20", "revenue", 1),
            _node("OCF!E30", "ocf", 1),
        ],
        [
            _edge("OCF!E30", "Model!C10"),
            _edge("Revenue!D20", "Model!C10"),
        ],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert [row["row_key"] for row in result["rows"]] == ["revenue", "ocf"]


def _assert_schema(result: dict[str, Any]) -> None:
    assert result["schema"] is True
    assert result["rows"] == []
    assert result["unreached"] == []
    assert result["gaps"] == ["schema"]
    assert "Не удалось прочитать граф зависимостей." in result["texts"]
    assert "не найдено" not in _texts(result)


def test_contract_mismatches_are_schema() -> None:
    nodes = [_node("EBITDA!C10", "ebitda"), _node("OCF!D20", "ocf", 1)]
    edges = [_edge("OCF!D20", "EBITDA!C10")]
    precedents = _doc(nodes, edges)
    precedents["direction"] = "precedents"
    _assert_schema(walk_dependents(precedents, origin="ebitda", depth=2))
    foreign = _doc(nodes, edges, origin="other")
    _assert_schema(walk_dependents(foreign, origin="ebitda", depth=2))
    shallow = _doc(nodes, edges, depth=1)
    _assert_schema(walk_dependents(shallow, origin="ebitda", depth=2))
    flagged = _doc(nodes, edges)
    flagged["depth"] = True
    _assert_schema(walk_dependents(flagged, origin="ebitda", depth=2))
    missing = _doc([{"node_id": "EBITDA!C10", "row_key": "ebitda"}], [])
    _assert_schema(walk_dependents(missing, origin="ebitda", depth=2))
    boolean = _doc([_node("EBITDA!C10", "ebitda", True)], [])  # type: ignore[arg-type]
    _assert_schema(walk_dependents(boolean, origin="ebitda", depth=2))
    negative = _doc([_node("EBITDA!C10", "ebitda", -1)], [])
    _assert_schema(walk_dependents(negative, origin="ebitda", depth=2))
    unknown = _doc(nodes, [_edge("Missing!A1", "EBITDA!C10")])
    _assert_schema(walk_dependents(unknown, origin="ebitda", depth=2))
    assert walk_dependents(["nodes"], origin="ebitda", depth=2)["schema"] is True


def test_duplicate_node_id_is_schema_and_shared_row_key_is_not() -> None:
    duplicated = _doc(
        [_node("Model!C10", "ebitda"), _node("Model!C10", "ebitda")],
        [],
    )
    _assert_schema(walk_dependents(duplicated, origin="ebitda", depth=2))
    shared = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("OCF!D20", "ocf", 1),
            _node("OCF!E20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10"), _edge("OCF!E20", "Model!C10")],
    )
    result = walk_dependents(shared, origin="ebitda", depth=2)
    assert result["schema"] is False
    assert _row(result, "ocf")["depth"] == 1


def test_range_membership_confirms_c10_without_inventing_an_edge() -> None:
    nodes = [_node("Model!C10", "ebitda"), _node("OCF!D20", "ocf", 1)]
    for target in ("Model!C10:C12", "Model!$C$12:$C$10", "Model!C:C", "Model!10:10"):
        edges = [_edge("OCF!D20", target, "range")]
        document = _doc(nodes, edges)
        result = walk_dependents(document, origin="ebitda", depth=2)
        assert document["edges"] == edges
        ocf = _row(result, "ocf")
        assert ocf["depth"] == 1
        assert ocf["path"] == ["Model!C10", "OCF!D20"]
        assert "trace:range" not in result["gaps"]


def test_cells_past_the_prefix_do_not_hop() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("Model!C5000", None),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C:C", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["path"] == ["Model!C10", "OCF!D20"]
    assert result["gaps"].count("trace:cap") == 1
    text = _texts(result)
    assert "Узлов этого ответа вне развёртки: 1" in text
    assert "Model!C5000" in text
    assert "разобрать не удалось" not in text


def test_four_cells_outside_one_edge_share_one_sentence() -> None:
    nodes = [_node(f"Model!C{5000 + index}", None) for index in range(4)]
    nodes.append(_node("OCF!D20", "ocf", 1))
    document = _doc(nodes, [_edge("OCF!D20", "Model!C:C", "range")])
    result = walk_dependents(document, origin="ebitda", depth=2)
    text = _texts(result)
    assert text.count("Узлов этого ответа вне развёртки: 4") == 1
    assert "Model!C5000, Model!C5001, Model!C5002" in text
    assert "Model!C5003" not in text
    assert result["gaps"].count("trace:cap") == 1


def test_cap_sentences_stop_after_five_edges() -> None:
    nodes = []
    edges = []
    for index, column in enumerate("ABCDEF"):
        nodes.append(_node(f"Formula!Z{index + 1}", None, 1))
        nodes.append(_node(f"Model!{column}5000", None))
        edges.append(_edge(f"Formula!Z{index + 1}", f"Model!{column}:{column}", "range"))
    result = walk_dependents(_doc(nodes, edges), origin="ebitda", depth=2)
    text = _texts(result)
    assert text.count("развёрнута не целиком") == 5
    for column in "ABCDE":
        assert f"Model!{column}:{column}" in text
    assert "Model!F:F" not in text
    assert "Ещё ссылок с неполной развёрткой: 1." in text
    assert result["gaps"].count("trace:cap") == 1


def test_a_missing_column_edge_does_not_invent_a_cap() -> None:
    document = _doc([_node("Model!C10", "ebitda"), _node("Model!C5000", None)], [])
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert "trace:cap" not in result["gaps"]
    assert result["rows"] == []


def test_rectangle_prefix_is_row_major() -> None:
    document = _doc(
        [
            _node("Model!B1", "ebitda"),
            _node("Model!A1001", "ebitda"),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!A1:B2000", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["path"] == ["Model!B1", "OCF!D20"]
    assert "Model!A1001" in _texts(result)
    assert "trace:cap" in result["gaps"]


def test_an_unparsed_range_is_not_a_missing_link() -> None:
    document = _doc(
        [_node("Model!C10", "ebitda"), _node("OCF!D20", "ocf", 1)],
        [_edge("OCF!D20", "Model!не-диапазон", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert result["rows"] == []
    assert "ocf" not in result["unreached"]
    assert "trace:edge" not in result["gaps"]
    assert "trace:range" in result["gaps"]
    assert "Ссылку Model!не-диапазон разобрать не удалось." in _texts(result)


def test_a_ref_shaped_like_a_range_does_not_expand() -> None:
    nodes = [
        _node("Model!C10", "ebitda"),
        _node("Model!C11", "ebitda"),
        _node("Model!C12", "ebitda"),
        _node("OCF!D20", "ocf", 1),
    ]
    for kind in ("ref", None):
        document = _doc(nodes, [_edge("OCF!D20", "Model!C10:C12", kind)])
        result = walk_dependents(document, origin="ebitda", depth=2)
        assert result["rows"] == []
        assert "trace:kind" in result["gaps"]
        assert "не является диапазоном" in _texts(result)


def test_a_ref_to_a_known_cell_is_a_direct_hop() -> None:
    document = _doc(
        [_node("Model!C10", "ebitda"), _node("OCF!D20", "ocf", 1)],
        [_edge("OCF!D20", "Model!C10", "ref")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["depth"] == 1
    assert "trace:kind" not in result["gaps"]


def test_sheet_and_addr_supply_coordinates_when_the_id_is_not_a_cell() -> None:
    document = _doc(
        [
            _node("n1", "ebitda", sheet="Model", addr="C10"),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["path"] == ["n1", "OCF!D20"]


def test_a_cell_id_is_enough_when_sheet_and_addr_are_blank() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda", sheet="", addr=""),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["depth"] == 1


def test_a_bare_id_without_coordinates_is_not_outside_the_prefix() -> None:
    document = _doc(
        [
            _node("n1", "ebitda", sheet="", addr=""),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert result["rows"] == []
    assert "trace:addr" in result["gaps"]
    assert "прочитать не удалось" in _texts(result)
    assert "вне развёртки" not in _texts(result)


def test_disagreeing_coordinates_do_not_pick_a_side() -> None:
    document = _doc(
        [
            _node("Model!C11", "ebitda", sheet="Model", addr="C10"),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert result["rows"] == []
    assert "trace:addr" in result["gaps"]
    assert "не сходятся с sheet и addr" in _texts(result)


def test_an_exact_edge_ignores_a_coordinate_mismatch() -> None:
    document = _doc(
        [
            _node("Model!C11", "ebitda", sheet="Model", addr="C10"),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C11", "ref")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["path"] == ["Model!C11", "OCF!D20"]
    assert "trace:addr" not in result["gaps"]


def test_an_unreadable_bystander_does_not_drop_a_confirmed_range_hop() -> None:
    document = _doc(
        [
            _node("Model!C10", "ebitda"),
            _node("n-opaque", "opaque", sheet="", addr=""),
            _node("OCF!D20", "ocf", 1),
        ],
        [_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    result = walk_dependents(document, origin="ebitda", depth=2)
    assert _row(result, "ocf")["depth"] == 1
    assert _row(result, "ocf")["path"] == ["Model!C10", "OCF!D20"]
    assert "trace:addr" not in result["gaps"]
    assert "Координаты ячейки n-opaque" not in _texts(result)
