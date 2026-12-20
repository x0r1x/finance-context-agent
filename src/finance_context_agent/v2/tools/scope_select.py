"""Bind ordered calendar operations to the user's actual words."""

import calendar as civil
import re
from datetime import date

from .data_contract import Gap, make_ref, norm
from .period_scope import verified_bases
from .question_scope import _EXCLUDE, _PERIOD, without_titles

_KEEP = r"(?<!не )(?<!not )\b(?:остав\w*|возьми\w*|только|keep|only|take)\s+(?:the )?"
_ACTION = rf"(?P<exclude>{_EXCLUDE})|(?P<keep>{_KEEP})"
_PHASE = r"прогноз\w*|факт(?:ическ\w*)?|forecast|actual"
_ORDINAL = re.compile(
    rf"(?:(?:{_ACTION}))?(?P<quote>\b(?P<edge>перв\w*|последн\w*|first|last)\s+"
    r"(?:(?P<count>\d+|один|одного|дв[ае]|двух|три|трех|четыре|четырех|пят[ьи]|"
    r"one|two|three|four|five)\s+)?"
    rf"(?:(?P<phase>{_PHASE})\s+)?"
    r"(?P<unit>лет|год\w*|квартал\w*|месяц\w*|years?|quarters?|months?|прогноз(?:а|ов)?|forecasts?)"
    r"(?:\s+(?P<trailing>прогноза|факта))?\b)"
)
_EXPLICIT = re.compile(
    rf"(?:{_ACTION})(?P<quote>{_PERIOD}(?:(?:\s*,\s*|\s+(?:и|and)\s+|"
    rf"\s*(?:[–—-]|по|to|through)\s*){_PERIOD})*)"
)
_PHASE_ONLY = re.compile(rf"(?:{_ACTION})(?P<phase>{_PHASE})\b")
_YEAR = r"\b(?:19|20)\d{2}\b(?!-\d{2}\b)"
_LIST = re.compile(rf"(?P<quote>{_PERIOD}(?:(?:\s*,\s*|\s+(?:и|and)\s+){_PERIOD})+)")
_RANGE = re.compile(
    rf"(?P<quote>({_YEAR})(?:\s+год[ауе]?)?\s*(?:[–—-]|по|до|to|through)\s*({_YEAR}))"
)
_Q = r"(?:\d{4}\s*[-/]?\s*)?[qк][1-4](?:\s+\d{4})?"
_QUARTER_RANGE = re.compile(rf"\b{_Q}\s*(?:[–—-]|по|до|to|through)\s*{_Q}\b")
_NEGATED = re.compile(r"\b(?:не|not|don['’]t|never)(?:\s+\w+){0,3}\s+$")
_WINDOW = re.compile(r"\s+(?:внутри окна|в выборке|within the (?:window|selection))\b\s*")


def _invalid_count(match):
    token = match["count"] or "1"
    return token.isdecimal() and (len(token) > 2 or not 1 <= int(token) <= 32)


def check_selection_intent(question, *, binary=False):
    """Don't reinterpret a negated instruction as a positive phase predicate."""
    text = without_titles(question)
    if _QUARTER_RANGE.search(text):
        raise Gap("Диапазон кварталов требует явного списка всех ключей", "ambiguous")
    if any(_NEGATED.search(text[: m.start()]) for m in re.finditer(_PERIOD, text)):
        raise Gap("Уточните выбор периодов при отрицании", "ambiguous")
    for match in _ORDINAL.finditer(text):
        if _invalid_count(match):
            raise Gap("Допустимо от 1 до 32 групп", "invalid")
        if _NEGATED.search(text[: match.start()]):
            raise Gap("Уточните, какие периоды оставить при отрицании", "ambiguous")
    if not binary:
        for m in _RANGE.finditer(text):
            if not 0 <= int(m[3]) - int(m[2]) < 32:
                raise Gap("Нужен возрастающий диапазон до 32 лет", "ambiguous")


def _same_rule(param, previous):
    # The quote proves provenance. Rewording or changing the counting origin
    # cannot authorize a second reduction of the previously selected set.
    fields = ("unit", "action", "position", "value", "phase")
    for prior in previous:
        if all(param.get(k) == prior.get(k) for k in fields):
            if param.get("origin") and param["origin"] != prior.get("origin"):
                raise Gap("Изменено начало отсчёта. Уточните исходную выборку", "ambiguous")
            return True
    return False


def _phase(word):
    if not word:
        return None
    return "forecast" if word.startswith(("прогноз", "forecast")) else "actual"


def parameters(question: str) -> dict:
    text = without_titles(question)
    result = {}

    def add(param):
        if _NEGATED.search(text[: text.index(param["quote"])]):
            return
        result[make_ref("p", "", "", param)] = param

    for match in _ORDINAL.finditer(text):
        if _NEGATED.search(text[: match.start()]) or _invalid_count(match):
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
        elif _WINDOW.match(tail):
            anchor = {"origin": "selection"}
        shorthand = unit.startswith(("прогноз", "forecast"))
        add(
            {
                **anchor,
                **({"annual_only": True} if shorthand else {}),
                "quote": match["quote"],
                "value": number,
                "unit": by,
                "position": "first" if match["edge"].startswith(("перв", "first")) else "last",
                "phase": "forecast" if shorthand else _phase(match["phase"] or match["trailing"]),
                "action": "exclude" if match["exclude"] else "keep",
            }
        )
    explicit = list(_EXPLICIT.finditer(text))
    for match in explicit:
        if _QUARTER_RANGE.search(match["quote"]):
            continue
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
    for match in _LIST.finditer(text):
        if any(m.start() <= match.start() < m.end() for m in explicit):
            continue
        add(
            {
                "quote": match["quote"],
                "unit": "periods",
                "action": "keep",
                "implicit": True,
                "value": re.findall(_PERIOD, match["quote"]),
            }
        )
    for match in _RANGE.finditer(text):
        if any(m.start() <= match.start() < m.end() for m in explicit):
            continue
        start, end = int(match[2]), int(match[3])
        if 0 <= end - start < 32:
            add(
                {
                    "quote": match["quote"],
                    "unit": "periods",
                    "action": "keep",
                    "implicit": True,
                    "value": [str(year) for year in range(start, end + 1)],
                }
            )
    ordered = sorted(result.items(), key=lambda pair: text.index(pair[1]["quote"]))
    # The window is an input to the ordinal, even when named after it.
    for i in range(1, len(ordered)):
        before, after = ordered[i - 1][1], ordered[i][1]
        if before.get("origin") == "selection" and after.get("implicit"):
            start = text.index(before["quote"]) + len(before["quote"])
            if _WINDOW.fullmatch(text[start : text.index(after["quote"])]):
                ordered[i - 1], ordered[i] = ordered[i], ordered[i - 1]
    return dict(ordered)


def annual_key(key, point):
    if re.fullmatch(r"\d{4}", key):
        return key
    if "full_year" in verified_bases({"period_id": key, "timeline": point}):
        return point["end_date"][:4]
    return None


def _period_keys(calendar, keys, periods):
    if all(re.fullmatch(r"\d{4}", k) for k in periods):
        return {k: annual_key(k, calendar[k]) for k in keys}
    return {k: norm(k) for k in keys}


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
    if by == "year" and point.get("ordinal_year") is not None:
        return point["ordinal_year"]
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


def _match(rule, action, keys, calendar, params):
    if "phase" in rule:
        return _filtered(keys, calendar, rule["phase"]), {"action": action, **rule}
    field = next(k for k in ("periods", "first", "last") if k in rule)
    p = params.get(rule[field])
    if not p or p["action"] != action:
        raise Gap("Нет подтверждённого параметра для этого отбора")
    if field == "periods":
        if p["unit"] != "periods":
            raise Gap("Нужен параметр со списком периодов")
        mapped = _period_keys(calendar, calendar, p["value"])
        chosen = [k for k in calendar if mapped[k] in p["value"]]
        if len(chosen) != len(p["value"]) or {mapped[k] for k in chosen} != set(p["value"]):
            raise Gap("Период не найден в календаре")
        return chosen, p
    phase = (rule.get("where") or {}).get("phase")
    if p.get("position") != field or p["unit"] != rule["by"] or p["phase"] != phase:
        raise Gap("Отсчёт, фаза или единица не соответствуют параметру")
    if p.get("origin", rule["from"]) != rule["from"] or not 1 <= p["value"] <= 32:
        raise Gap("Не подтверждены начало отсчёта или размер группы")
    pool = list(calendar) if rule["from"] == "calendar" else keys
    pool = _filtered(pool, calendar, phase)
    if p.get("annual_only") and any(
        calendar[k].get("ordinal_year") is None
        and (interval(calendar[k])[0].month != 1 or interval(calendar[k])[1].month != 12)
        for k in pool
    ):
        raise Gap("Уточните единицу отсчёта прогноза", "ambiguous")
    groups = {k: group(calendar[k], rule["by"]) for k in pool}
    ordered = sorted(set(groups.values()), reverse=field == "last")
    if len(ordered) < p["value"]:
        raise Gap("В календаре недостаточно групп для отсчёта", "partial")
    take = set(ordered[: p["value"]])
    return [k for k, g in groups.items() if g in take], p


def select(parent, calendar, steps, question, *, binary=False):
    check_selection_intent(question, binary=binary)
    params = parameters(question)
    keys = parent["selected"]
    removed = dict(parent["excluded"])
    reasons = []
    inherited = parent.get("parameters", [])
    if len(inherited) + len(steps) > 32:
        raise Gap("Слишком длинная цепочка отбора")
    supplied = {rule.get("periods") for step in steps for rule in step.values()}
    required = []
    for ref, p in params.items():
        if _same_rule(p, inherited):
            continue
        if p.get("implicit"):
            available = set(_period_keys(calendar, keys, p["value"]).values())
            if not binary and not set(p["value"]) <= available:
                raise Gap(
                    "В выборке нет всех запрошенных лет. Уточните исходную область", "ambiguous"
                )
            if ref not in supplied and (binary or available == set(p["value"])):
                continue
        required.append(p)
    # Phase predicates have no parameter ref, but they still participate in
    # the same ordered plan as the ordinal and period predicates.
    text = without_titles(question)
    for m in _PHASE_ONLY.finditer(text):
        predicate = {"action": "exclude" if m["exclude"] else "keep", "phase": _phase(m["phase"])}
        if not _same_rule(predicate, inherited):
            i = next(
                (
                    i
                    for i, p in enumerate(required)
                    if "quote" in p and text.index(p["quote"]) > m.start()
                ),
                len(required),
            )
            required.insert(i, predicate)
    for step in steps:
        [(action, rule)] = step.items()
        chosen, param = _match(rule, action, keys, calendar, params)
        if (
            rule.get("from") == "calendar"
            and not param.get("origin")
            and any("quote" not in p for p in reasons)
        ):
            raise Gap("Нужно подтвердить отсчёт до отбора по фазе", "ambiguous")
        if action == "keep":
            unread = sorted(set(chosen) - set(keys) - set(removed))
            if unread:
                raise Gap("Не прочитаны периоды отбора: " + ", ".join(unread), "partial")
        if _same_rule(param, reasons) or _same_rule(param, inherited):
            raise Gap("Условие отбора уже применено")
        reasons.append(param)
        for key in keys:
            if (key in chosen) == (action == "exclude"):
                removed[key] = {"action": action, "rule": rule}
        keys = [k for k in keys if k not in removed]
    if reasons != required:
        # A read may itself already be exactly the requested time window.
        if len(required) != 1 or reasons or required[0]["action"] != "keep":
            raise Gap("Не выполнены условия отбора в порядке вопроса")
        p = required[0]
        if "quote" not in p:
            matches = all(calendar[k]["phase"] == p["phase"] for k in keys)
        elif p["unit"] == "periods":
            matches = set(_period_keys(calendar, keys, p["value"]).values()) == set(p["value"])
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
    applied = []
    for reason, step in zip(reasons, steps, strict=True):
        [rule] = step.values()
        # Preserve the actual counting origin even if it was implicit in the first turn.
        applied.append({**reason, "origin": rule["from"]} if "from" in rule else reason)
    return keys, removed, [*inherited, *applied]
