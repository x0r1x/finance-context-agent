"""Provider-facing JSON Schema. The local parser remains the validation authority."""

from typing import Any

from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.tools.operations import schemas


def _names(part: Any) -> None:
    if isinstance(part, list):
        for value in part:
            _names(value)
    elif isinstance(part, dict):
        # Python searches for a non-space character. A generator interpreting
        # this as a full match would accept exactly one character.
        if part.get("type") == "string" and part.get("pattern") == r"\S":
            del part["pattern"]
        patterns = part.get("patternProperties", {})
        if set(patterns) == {r"\S"} and "additionalProperties" not in part:
            part["additionalProperties"] = part.pop("patternProperties")[r"\S"]
        for value in part.values():
            _names(value)


def provider_tools() -> list[dict[str, Any]]:
    tools = schemas()
    _names(tools)
    for tool in tools:
        function = tool["function"]
        props = function["parameters"]["properties"]
        for name, description in (
            ("sheet", "Exact complete sheet name from book_overview. Omit to search all."),
            ("row_keys", "Copy complete row_key identifiers from the catalogue, never prefixes."),
            ("periods", "Exact period strings from the workbook. Omit to read all periods."),
            ("period", "Copy one exact period from the workbook."),
            ("expression", "Complete arithmetic expression with variable names."),
        ):
            if name in props:
                props[name]["description"] = description
    return tools


def retry_options(run: Investigation, name: str, result: dict[str, Any]) -> None:
    """Show valid choices without guessing or executing a different request."""
    gaps = result.get("gaps", ())
    if name == "find_rows" and "unknown sheet" in gaps:
        result["retry"] = "Copy an exact available_sheets entry or omit sheet."
    if name in {"read_rows", "rank_rows"} and (
        "error" in result or any(g.startswith(("unknown row ", "unknown period ")) for g in gaps)
    ):
        result["retry"] = "Copy complete row_key and period IDs. Use find_rows to see more."
        # A page of suggestions is not an assertion of full coverage or a
        # restriction on subsequent calls. Never send raw cell values here.
        result["examples"] = [
            {"row_key": row.row_key, "periods": row.periods[:4]}
            for row in run.book.rows[:8]
        ]
    if name == "calculate" and "error" in result:
        result["available_observations"] = list(run.sources)
        result["retry"] = (
            "Check the operation and units. Bind each variable to a complete observation ID."
        )
