"""One repair hint from the published tool schema. Never echo validation messages or input."""

from collections import Counter

from pydantic import ValidationError


def _expected(node, defs):
    if "$ref" in node:
        node = defs[node["$ref"].split("/")[-1]]
    if "anyOf" in node:
        return " | ".join(_expected(item, defs) for item in node["anyOf"])
    if "enum" in node:
        return " | ".join(map(str, node["enum"]))
    if "properties" in node:
        return "object {" + ", ".join(node.get("required", [])) + "}"
    if "items" in node:
        kind = f"array of {_expected(node['items'], defs)}"
    else:
        kind = node.get("type", "see schema")
    if node.get("pattern", "").startswith("^p_"):
        return "string, ссылка p_… из confirmed_focus.parameters"
    limits = ("pattern", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum")
    return kind + "".join(f", {key}={node[key]}" for key in limits if key in node)


def _extra(key, fields):
    if key == "quote" and "task" in fields:
        return "quote допустимо в task[].quote. Если task уже принят, не передавай его заново."
    if key == "currency" and "quote" in fields and "periods" in fields:
        return "Валюту можно указать в read_series.currency или read_table.rows[].currency."
    return "Допустимы только поля " + ", ".join(fields) if fields else "Передай пустой объект {}."


def _branch(options, defs, value):
    """Only a unique field identifies a union arm. Common fields like 'by' do not."""
    names = [item["$ref"].split("/")[-1] for item in options if "$ref" in item]
    if len(names) != len(options):
        return None, " | ".join(_expected(item, defs) for item in options)
    arms = {name: defs[name]["properties"] for name in names}
    counts = Counter(key for fields in arms.values() for key in fields)
    tags = {key: name for name, fields in arms.items() for key in fields if counts[key] == 1}
    found = {name for key, name in tags.items() if isinstance(value, dict) and key in value}
    if len(found) != 1:
        return None, "Передай объект ровно с одним из полей " + ", ".join(tags)
    return found.pop(), None


def argument_hint(name: str, args: dict, specs: list[dict], error: ValidationError) -> dict:
    # Diagnostics are optional. Unfamiliar schema shapes must preserve the original rejection.
    try:
        return _schema_hint(name, args, specs, error)
    except (LookupError, TypeError, AttributeError, ValueError, RecursionError):
        return {}


def _schema_hint(name, args, specs, error):
    """Follow the first failing field through aliases, arrays and the selected union arms."""
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in specs}
    node = schemas[name]
    defs = node.get("$defs", {})
    value = args
    path = ""
    issues = [
        (e["loc"], e["type"])
        for e in error.errors(include_url=False, include_context=False, include_input=False)
    ]

    def hint(reason, expected):
        if len(path) > 100 or len(reason) > 64 or not isinstance(expected, str):
            return {}
        return {"tool": name, "path": path or "$", "reason": reason, "expected": expected[:320]}

    # Limit a chain of aliases / optional references even if a future schema is recursive.
    for _ in range(16):
        if not issues:
            return {}
        loc, reason = issues[0]
        if "$ref" in node:
            node = defs[node["$ref"].split("/")[-1]]
        if "anyOf" in node:
            options = [item for item in node["anyOf"] if item.get("type") != "null"]
            if len(options) == 1:
                node = options[0]
                continue
            arm, conflict = _branch(options, defs, value)
            if conflict:
                return hint("one_of", conflict)
            node = defs[arm]
            issues = [(p[1:], r) for p, r in issues if p and p[0] == arm]
            # A misplaced object can also leave siblings missing. Show its bad type first.
            issues.sort(key=lambda issue: issue[1] in {"missing", "extra_forbidden"})
            continue
        if not loc:
            return hint(reason, _expected(node, defs))
        key = loc[0]
        issues = [(p[1:], r) for p, r in issues if p and p[0] == key]
        if isinstance(key, int) and "items" in node:
            path += f"[{key}]"
            node, value = node["items"], value[key]
            continue
        fields = node.get("properties", {})
        if key not in fields:
            if reason != "extra_forbidden":
                return {}
            # Pydantic includes arbitrary extra keys verbatim in loc. Only use API vocabulary.
            known = any(
                key in model.get("properties", {})
                for schema in schemas.values()
                for model in (schema, *schema.get("$defs", {}).values())
            )
            path += ("." if path else "") + (key if known else "<extra>")
            return hint(reason, _extra(key, fields))
        path += ("." if path else "") + key
        if key in node.get("required", ()) and ("first" in fields or "last" in fields):
            count = "first" if "first" in fields else "last"
            required = ", ".join(f"{k} ({_expected(fields[k], defs)})" for k in node["required"])
            return hint(
                reason,
                f"Шаблон для {path.rpartition('.')[0]} "
                f'{{"{count}":"<parameter_ref>","by":"<unit>","from":"<origin>"}}. '
                f"Укажи {required}. Рядом допустимо where с полем phase.",
            )
        node, value = fields[key], value.get(key)
    return {}
