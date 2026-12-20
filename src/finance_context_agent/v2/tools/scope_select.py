"""Bind ordered calendar operations to the user's actual words."""

import calendar as civil
import re
from datetime import date

from .data_contract import Gap, make_ref, norm
from .question_scope import _EXCLUDE, _PERIOD, without_titles

_KEEP = r"(?<!не )(?<!not )\b(?:остав\w*|возьми\w*|только|keep|only|take)\s+(?:the )?"
_ACTION = rf"(?P<exclude>{_EXCLUDE})|(?P<keep>{_KEEP})"
_PHASE = r"прогноз\w*|факт(?:ическ\w*)?|forecast|actual"
_ORDINAL = re.compile(
    rf"(?:(?:{_ACTION}))?(?P<quote>\b(?P<edge>перв\w*|последн\w*|first|last)\s+"
    r"(?:(?P<count>\d{1,2}|один|одного|дв[ае]|двух|три|трех|четыре|четырех|пят[ьи]|"
    r"one|two|three|four|five)\s+)?"
    rf"(?:(?P<phase>{_PHASE})\s+)?"
    r"(?P<unit>лет|год\w*|квартал\w*|месяц\w*|years?|quarters?|months?)"
    r"(?:\s+(?P<trailing>прогноза|факта))?\b)"
)
_EXPLICIT = re.compile(
    rf"(?:{_ACTION})(?P<quote>{_PERIOD}(?:(?:\s*,\s*|\s+(?:и|and)\s+|"
    rf"\s*(?:[–—-]|по|to|through)\s*){_PERIOD})*)"
)
_PHASE_ONLY = re.compile(rf"(?:{_ACTION})(?P<phase>{_PHASE})\b")


def _phase(word):
    if not word:
        return None
    return "forecast" if word.startswith(("прогноз", "forecast")) else "actual"


def parameters(question: str) -> dict:
    text = without_titles(question)
    result = {}

    def add(param):
        result[make_ref("p", "", "", param)] = param

    for match in _ORDINAL.finditer(text):
        if re.search(r"\b(?:не|not)(?:\s+\w+)?\s+$", text[: match.start()]):
            continue
        count = match["count"] or "1"
        number = (
            int(count)
            if count.isdecimal()
            else next(
                i
                for i, prefix in enumerate(
                    ("од|one", "дв|two", "тр|three", "четыр|four", "пят|five"), 1
                )
                if re.match(prefix, count)
            )
        )
        unit = match["unit"]
        by = "year"
        if unit.startswith(("квартал", "quarter")):
            by = "quarter"
        elif unit.startswith(("месяц", "month")):
            by = "month"
        anchor = {}
        tail = text[match.end() :]
        if re.match(r"\s+(?:всей модели|(?:of|in) the (?:whole |entire )?model)\b", tail):
            anchor = {"origin": "calendar"}
        elif re.match(r"\s+(?:внутри окна|в выборке|within the (?:window|selection))\b", tail):
            anchor = {"origin": "selection"}
        add(
            {
                **anchor,
                "quote": match["quote"],
                "value": number,
                "unit": by,
                "position": "first" if match["edge"].startswith(("перв", "first")) else "last",
                "phase": _phase(match["phase"] or match["trailing"]),
                "action": "exclude" if match["exclude"] else "keep",
            }
        )
    for match in _EXPLICIT.finditer(text):
        keys = re.findall(_PERIOD, match["quote"])
        if re.search(r"[–—-]|по|to|through", match["quote"]) and all(k.isdigit() for k in keys):
            if len(keys) != 2 or not 0 <= int(keys[1]) - int(keys[0]) < 32:
                continue
            keys = [str(y) for y in range(int(keys[0]), int(keys[1]) + 1)]
        if len(keys) <= 32:
            add(
                {
                    "quote": match["quote"],
                    "value": keys,
                    "unit": "periods",
                    "action": "exclude" if match["exclude"] else "keep",
                }
            )
    return dict(sorted(result.items(), key=lambda pair: text.index(pair[1]["quote"])))


def interval(point):
    try:
        start, end = (date.fromisoformat(point[f]) for f in ("start_date", "end_date"))
    except (ValueError, KeyError, TypeError):
        raise Gap("Для отсчёта нужны подтверждённые даты календаря", "missing") from None
    if (
        start.year != end.year
        or start.day != 1
        or end.day != civil.monthrange(end.year, end.month)[1]
        or end.month - start.month not in {0, 2, 11}
        or (end.month - start.month == 2 and end.month % 3)
    ):
        raise Gap("Не подтверждены границы года, квартала или месяца")
    return start, end


def group(point, by):
    start, end = interval(point)
    if by == "year":
        return start.year
    if by == "quarter" and (start.month - 1) // 3 == (end.month - 1) // 3:
        return start.year, (start.month - 1) // 3
    if by == "month" and start.month == end.month:
        return start.year, start.month
    raise Gap("Интервал выходит за пределы выбранной группы")


def _filtered(keys, calendar, phase):
    if not phase:
        return keys
    if any(calendar[k]["phase"] not in ("forecast", "actual") for k in keys):
        raise Gap("Не подтверждена фаза одного из периодов календаря", "partial")
    return [k for k in keys if calendar[k]["phase"] == phase]


def _match(rule, action, keys, calendar, params, question):
    if "phase" in rule:
        if not any(
            _phase(m["phase"]) == rule["phase"] and bool(m["exclude"]) == (action == "exclude")
            for m in _PHASE_ONLY.finditer(without_titles(question))
        ):
            raise Gap("Отбор по фазе не подтверждён вопросом")
        return _filtered(keys, calendar, rule["phase"]), rule
    field = next(k for k in ("periods", "first", "last") if k in rule)
    p = params.get(rule[field])
    if not p or p["action"] != action:
        raise Gap("Нет подтверждённого параметра для этого отбора")
    if field == "periods":
        if p["unit"] != "periods":
            raise Gap("Нужен параметр со списком периодов")
        chosen = [k for k in calendar if norm(k) in p["value"]]
        if len(chosen) != len(p["value"]):
            raise Gap("Период не найден в календаре")
        return chosen, p
    phase = (rule.get("where") or {}).get("phase")
    if p.get("position") != field or p["unit"] != rule["by"] or p["phase"] != phase:
        raise Gap("Отсчёт, фаза или единица не соответствуют параметру")
    if p.get("origin", rule["from"]) != rule["from"] or not 1 <= p["value"] <= 32:
        raise Gap("Не подтверждены начало отсчёта или размер группы")
    pool = list(calendar) if rule["from"] == "calendar" else keys
    pool = _filtered(pool, calendar, phase)
    groups = {k: group(calendar[k], rule["by"]) for k in pool}
    ordered = sorted(set(groups.values()), reverse=field == "last")
    if len(ordered) < p["value"]:
        raise Gap("В календаре недостаточно групп для отсчёта", "partial")
    take = set(ordered[: p["value"]])
    return [k for k, g in groups.items() if g in take], p


def select(parent, calendar, steps, question):
    params = parameters(question)
    keys = parent["selected"]
    removed = dict(parent["excluded"])
    reasons = []
    inherited = parent.get("parameters", [])
    if len(inherited) + len(steps) > 32:
        raise Gap("Слишком длинная цепочка отбора")
    required = [p for p in params.values() if p not in inherited]
    for step in steps:
        [(action, rule)] = step.items()
        chosen, param = _match(rule, action, keys, calendar, params, question)
        if param in reasons or param in inherited:
            raise Gap("Условие отбора уже применено")
        reasons.append(param)
        for key in keys:
            if (key in chosen) == (action == "exclude"):
                removed[key] = {"action": action, "rule": rule}
        keys = [k for k in keys if k not in removed]
    applied = [p for p in reasons if "quote" in p]
    if applied != required:
        # A read may itself already be exactly the requested time window.
        if len(required) != 1 or applied or required[0]["action"] != "keep":
            raise Gap("Не выполнены условия отбора в порядке вопроса")
        p = required[0]
        if p["unit"] == "periods":
            matches = {norm(k) for k in keys} == set(p["value"])
        else:
            keys_in_phase = _filtered(list(calendar), calendar, p["phase"])
            groups = {k: group(calendar[k], p["unit"]) for k in keys_in_phase}
            order = sorted(set(groups.values()), reverse=p["position"] == "last")
            matches = len(order) >= p["value"] and set(keys) == {
                k for k, g in groups.items() if g in order[: p["value"]]
            }
        if not matches:
            raise Gap("Отбор по вопросу не выполнен")
    if not keys:
        raise Gap("В выборке не осталось периодов", "missing")
    return keys, removed, [*inherited, *reasons]
