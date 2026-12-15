"""Catalog row shape shared with the parser client."""

from __future__ import annotations

from typing import Any


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    hints = row.get("hints")
    return {
        "row_key": row.get("row_key"),
        "label": row.get("label"),
        "sheet": row.get("sheet"),
        "label_path": list(row.get("label_path") or []),
        "axis_ids": list(row.get("axis_ids") or []),
        "disposition": row.get("disposition"),
        "kind": row.get("kind"),
        **({"has_formula": row["has_formula"]} if isinstance(row.get("has_formula"), bool) else {}),
        **({"hints": {
            name: hints[name] for name in ("unit", "currency", "scale")
            if isinstance(hints.get(name), str)
        }} if isinstance(hints, dict) else {}),
        **{key: row[key] for key in ("hidden", "article_role") if key in row},
    }
