"""Score archived v2 dialogues against frozen expectations. See score_dialogues.md."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

OPS = {"Минимум": "min", "Максимум": "max", "Разность": "sub", "Изменение": "pct_change"}
UNITS = {"млн руб.": ("млн RUB", "m", 10**6), "тыс. руб.": ("тыс. RUB", "k", 1000)}
STOPS = {"v2:repair_limit", "v2:finish_required", "v2:model_budget"}
STOP_TEXT = "Не удалось проверить ответ в пределах этого хода. Это не означает, что данных нет."
PARTIAL_TEXT = "Часть запроса не подтверждена данными книги."
YEARS = r"\d{4}(?:, \d{4})*"
AMOUNT = r"(?P<approx>≈?)(?P<number>-?\d+(?:\.\d+)?)(?P<unit>%| (?:[а-яА-Я]+\.? )?[A-Z]{3})"
READ = re.compile(rf"(?P<title>[^:!?]+?), (?P<years>\d{{4}}): {AMOUNT} \((?P<address>[^()]+)\)\.")
CALC = re.compile(
    rf"(?P<op>{'|'.join(OPS)})(?: среди (?P<count>\d+) известных из (?P<total>\d+))?"
    rf" — (?P<title>[^:!?]+?): {AMOUNT}\. (?P<where>.+?)\. Проверены: (?P<years>{YEARS})\."
    rf"(?: Исключены: (?P<removed>{YEARS})\.)?(?: Нет подтверждения: (?P<gap>{YEARS})\.)?"
)
NOTICE = re.compile(rf"Охват неполный\. Не подтверждены периоды {YEARS}\.")


def number(value):
    return Decimal(str(value))


def periods(text):
    return text.split(", ") if text else []


def endpoints(points):
    return [(str(p["year"]), p["cell"]) for p in points]


def same_value(left, right):
    try:
        return number(left) == number(right)
    except InvalidOperation:
        return False


def citation_ok(cite, point, job, snapshot, unit):
    _, scale, factor = UNITS[unit]
    return (
        point["ok"] is True
        and point["value"] is not None
        and cite.get("job_id") == job
        and cite.get("snapshot") == snapshot
        and cite.get("label") == point["label"]
        and cite.get("period_id") == str(point["year"])
        and cite.get("unit") == {"kind": "money", "currency": "RUB", "scale": scale}
        and cite.get("scale_factor") == factor
        and cite.get("value") is not None
        and same_value(cite["value"], point["value"])
        and all(cite.get(k) == point[k] for k in ("phase", "scenario") if k in point)
    )


def calculate(op, points):
    values = [number(p["value"]) for p in points]
    years = [str(p["year"]) for p in points]
    if op == "read":
        return values[0], points[0]["sheet"] + "!" + points[0]["cell"]
    if op in ("min", "max"):
        result = (min if op == "min" else max)(values)
        hits = [
            f"{p['year']} ({p['sheet']}!{p['cell']})"
            for p in points
            if number(p["value"]) == result
        ]
        return result, ", ".join(hits)
    if op == "sub":
        return values[0] - values[1], f"{years[0]} − {years[1]}"
    return 100 * (values[0] - values[1]) / values[1], f"{years[1]} → {years[0]}"


def check_claim(match, cites, goals, source, job, units, question):
    """Check the displayed assertion on its own inputs, then compare to the requested scope."""
    fields = match.groupdict()
    op = OPS.get(fields.get("op"), "read")
    used = periods(fields["years"])
    gap = periods(fields.get("gap"))
    excluded = periods(fields.get("removed"))
    if len(cites) != len(used):
        return "missing_citation", None
    points = []
    for cite in cites:
        matches = [
            p
            for p in source["checks"]
            if (p["sheet"], p["cell"]) == (cite.get("sheet"), cite.get("cell"))
        ]
        if len(matches) != 1:
            return "unverified_source", None
        point = matches[0]
        unit = point.get("unit") or units.get((point["sheet"], point["label"]))
        if unit not in UNITS:
            return "manual", None
        if not citation_ok(cite, point, job, source["snapshot"], unit):
            return "citation", None
        points.append(point)
    first = points[0]
    label, sheet = first["label"], first["sheet"]
    title = fields["title"]
    if not (title == label or title.endswith(" / " + label)) or any(
        p["label"] != label or p["sheet"] != sheet for p in points
    ):
        return "subject", None
    if used != [str(p["year"]) for p in points]:
        return "period", None
    if len(set(used + excluded + gap)) != len(used + excluded + gap):
        return "coverage", None
    if op in ("sub", "pct_change") and len(points) != 2:
        return "roles", None
    if fields.get("count") or gap:
        if fields.get("count") != str(len(used)) or fields["total"] != str(len(used + gap)):
            return "coverage", None
    if op == "pct_change" and number(points[1]["value"]) <= 0:
        return "invalid_base", None
    result, where = calculate(op, points)
    if where != fields.get("where", fields.get("address")):
        return "address_or_roles", None
    display, _, factor = UNITS[unit]
    if op == "pct_change":
        display = "%"
    elif re.search(r"\bв рублях\b", question, re.I) and op == "read":
        display = "RUB"
        result *= factor
    if fields["unit"].strip() != display:
        return "unit", None
    epsilon = Decimal("1e-8") if fields["approx"] else 0
    if abs(number(fields["number"]) - result) > epsilon:
        return "value", None
    if not goals:
        return "manual", None
    eligible = []
    excluded_read = False
    for i, goal in enumerate(goals):
        if (op, sheet, label) != (goal["kind"], goal["sheet"], goal["label"]):
            continue
        expected = list(zip(map(str, goal["periods"]), goal["cells"], strict=True))
        removed = sorted(map(str, goal.get("excluded", [])))
        if op == "read":
            # Read lines never list exclusions. Check which periods were actually returned.
            if endpoints(points)[0] in expected:
                eligible.append((i, first["cell"]))
            elif used[0] in removed:
                excluded_read = True
        elif "excluded" in goal and sorted(excluded) != removed:
            continue
        elif op in ("min", "max"):
            if sorted(used + gap) == sorted(y for y, _ in expected) and all(
                pair in expected for pair in endpoints(points)
            ):
                if gap:
                    return "partial", None
                eligible.append((i, None))
        elif endpoints(points) == expected and not gap:
            eligible.append((i, None))
    if eligible:
        if excluded:
            calendar = {
                str(p["year"])
                for p in source["checks"]
                if (p["sheet"], p["label"]) == (sheet, label)
            }
            if not set(excluded) <= calendar:
                return "manual", None
        return "matched", eligible
    if op == "read":
        if excluded_read:
            return "excluded_read", None
        if any((g["sheet"], g["label"]) == (sheet, label) and g["kind"] == "read" for g in goals):
            return "extra_read", None
        return "supplement", None
    return "operation_or_scope", None


def coverage(candidates):
    """Maximum bipartite matching. A line covers at most one goal or read point."""
    assignments = {}

    def assign(line, seen):
        for target in candidates[line]:
            if target in seen:
                continue
            seen.add(target)
            if target not in assignments or assign(assignments[target], seen):
                assignments[target] = line
                return True
        return False

    for line in range(len(candidates)):
        assign(line, set())
    return assignments.keys()


def needs_question(goal, question, answer):
    # Older manifests did not specify the expected topic. Require an explicit request.
    topic = goal.get("topic")
    if not topic:
        explicit = re.search(r"(?:уточни|спроси)\b(.+)", question, re.I)
        if explicit:
            topic = next((s for s in ("лист", "год", "строк") if s in explicit[1]), None)
    # Only accept a single direct question. A statement mentioning the topic,
    # especially an unparsed monetary claim, cannot satisfy clarification.
    query, _, tail = answer.partition("?")
    if not topic or re.search(r"[.!?;:]", query) or re.search(r"[?\d]", tail):
        return False
    if re.search(r"[%₽$€]|\b(?:руб\w*|тыс|млн|млрд|RUB|USD|EUR)\b", answer, re.I):
        return False
    return bool(
        re.search(
            rf"\b(?:как(?:ой|ие|ом|ая|ую|их|ого)|which|what)\s+{re.escape(topic)}(?:а|е|ов|у|и|ы|ах|s)?\b",
            query,
            re.I,
        )
    )


def rate(turn, row, source, job, units):
    expected = turn["expected"]
    goals = [e for e in expected if e["kind"] in (*OPS.values(), "read")]
    required = {
        (i, cell)
        for i, e in enumerate(goals)
        for cell in (e["cells"] if e["kind"] == "read" else [None])
    }
    ask = len(expected) == 1 and expected[0]["kind"] == "ask"
    checks = []
    stop = bool(STOPS.intersection(row.get("gaps", []))) or row["http"] != 200
    if not row.get("answer") and stop:
        return dict(rating="stop", claims=[], stop=True, missing=len(required))
    if not isinstance(row.get("answer"), str) or not isinstance(row.get("cit"), list):
        return dict(rating="manual", claims=[], stop=stop, missing=len(required))
    question = None
    partial = False
    notices = set()
    claims = []
    manual = not expected or "gaps" not in row or "ask" not in row
    lines = row["answer"].strip().splitlines()
    for line_no, line in enumerate(lines, 1):
        match = CALC.fullmatch(line) or READ.fullmatch(line)
        if match:
            claims.append((line_no, match, len(periods(match["years"]))))
        elif line == STOP_TEXT:
            stop = True
        elif NOTICE.fullmatch(line):
            notices.update(re.findall(r"\d{4}", line))
        elif line == PARTIAL_TEXT or (
            line.startswith("Не подтверждено по запросу: «")
            and line.endswith("»")
            and line[len("Не подтверждено по запросу: «") : -1] in turn["q"]
        ):
            partial = True
        elif row.get("ask") and "?" in line and len(lines) == 1:
            if ask:
                question = "needed" if needs_question(expected[0], turn["q"], line) else "manual"
            else:
                question = "unnecessary"
        else:
            manual = True

    # Unparsed facts may consume their own citations. Never assign an overview's
    # citation to a numeric claim merely because it comes first in the flat list.
    ambiguous = manual and (
        sum(size for _, _, size in claims) != len(row["cit"])
        or any(not c.get("cell") for c in row["cit"])
    )
    candidates = []
    offset = 0
    for line_no, match, size in claims:
        if ambiguous:
            result, eligible = "manual", None
        else:
            result, eligible = check_claim(
                match, row["cit"][offset : offset + size], goals, source, job, units, turn["q"]
            )
        offset += size
        if eligible:
            candidates.append(eligible)
        checks.append({"line": line_no, "check": result})
    required.difference_update(coverage(candidates))

    requested = {str(y) for e in goals for y in e["periods"]}
    # An auxiliary read may lack intermediate years irrelevant to an endpoint comparison.
    auxiliary = (
        bool(notices)
        and notices.isdisjoint(requested)
        and set(row.get("gaps", []))
        == {"v2:partial_source", *(f"v2:missing_period:{y}" for y in notices)}
    )
    statuses = {c["check"] for c in checks}
    if statuses - {"matched", "partial", "manual", "supplement", "extra_read"}:
        rating = "wrong"
    elif stop and not checks:
        rating = "stop"
    elif manual or "manual" in statuses or offset != len(row["cit"]) or question == "manual":
        rating = "manual"
    elif stop:
        rating = "stop"
    elif question:
        rating = question
    elif (
        statuses & {"supplement", "extra_read"}
        and required
        and all(e["kind"] == "read" for e in goals)
    ):
        rating = "wrong"
    elif "extra_read" in statuses:
        rating = "manual"
    elif required or not goals or ((partial or notices) and not auxiliary) or "partial" in statuses:
        rating = "incomplete"
    elif len(goals) != len(expected) or (row["gaps"] and not auxiliary) or row["ask"]:
        rating = "manual"
    else:
        rating = "correct"
    return dict(
        rating=rating,
        claims=checks,
        missing=len(required),
        stop=stop,
        question=question,
        reported_ok=row.get("ok"),
    )


def validate_goals(case, source, units):
    for turn in case["turns"]:
        for goal in turn["expected"]:
            op = goal["kind"]
            if op not in ("read", *OPS.values()):
                continue
            key = (goal["sheet"], goal["label"])
            if units.setdefault(key, goal["unit"]) != goal["unit"]:
                raise ValueError("conflicting units")
            points = []
            for year, cell, value in zip(
                goal["periods"], goal["cells"], goal["values"], strict=True
            ):
                [point] = [
                    p for p in source["checks"] if p["sheet"] == key[0] and p["cell"] == cell
                ]
                if (
                    point["year"] != year
                    or point["label"] != key[1]
                    or number(point["value"]) != number(value)
                    or point.get("unit", goal["unit"]) != goal["unit"]
                ):
                    raise ValueError("goal differs from frozen source")
                points.append(point)
            if not points or len(set(goal["periods"])) != len(points):
                raise ValueError("empty or ambiguous goal")
            excluded = list(map(str, goal.get("excluded", [])))
            if len(set(excluded)) != len(excluded) or set(excluded).intersection(
                map(str, goal["periods"])
            ):
                raise ValueError("duplicate or requested period also excluded")
            if op in ("sub", "pct_change") and len(points) != 2:
                raise ValueError("expected two roles")
            if op != "read" and number(goal["result"]) != calculate(op, points)[0]:
                raise ValueError("invalid expected result")
            if op in ("min", "max") and "hits" in goal:
                winners = [
                    p["year"] for p in points if number(p["value"]) == number(goal["result"])
                ]
                if sorted(goal["hits"]) != sorted(winners):
                    raise ValueError("invalid expected extrema")


def score(cases, results, books, sources):
    rows = {}
    for row in results:
        key = (row["id"], row["turn"])
        if key in rows:
            raise ValueError("duplicate result")
        rows[key] = row
    # Legacy sources omit units. Use only frozen expectations for the same book and row.
    units_by_book = {book: {} for book in books}
    for case in cases:
        validate_goals(case, sources[case["book"]], units_by_book[case["book"]])
    reports = []
    for case in cases:
        book = case["book"]
        source = sources[book]
        units = units_by_book[book]
        turns = []
        for n, turn in enumerate(case["turns"], 1):
            row = rows.pop((case["id"], n), None)
            if row is None:
                turns.append({"rating": "missing"})
                continue
            if row["q"] != turn["q"] or row["book"] != book:
                raise ValueError("result differs from frozen question or book")
            turns.append(rate(turn, row, source, books[book]["job"], units))
        ratings = [t["rating"] for t in turns]
        if not ratings:
            raise ValueError("no turns")
        outcome = next(
            (
                s
                for s in ("wrong", "manual", "missing", "stop", "unnecessary", "incomplete")
                if s in ratings
            ),
            "correct",
        )
        if ratings[-1] == "needed" and outcome == "correct":
            outcome = "pending"
        reports.append({"id": case["id"], "outcome": outcome, "turns": turns})
    if rows or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("unmatched results or duplicate case")
    return {
        "cases": Counter(c["outcome"] for c in reports),
        "turns": Counter(t["rating"] for c in reports for t in c["turns"]),
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    def load(name):
        return json.loads((args.folder / f"{name}.json").read_bytes())

    rows = (args.folder / "results.jsonl").read_bytes().splitlines()
    report = score(load("cases"), map(json.loads, rows), load("books"), load("sources"))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
    print(report["cases"], report["turns"])


if __name__ == "__main__":
    main()
