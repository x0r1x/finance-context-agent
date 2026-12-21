"""Small synthetic transcripts. No calls to FCA, a model or a workspace fixture."""

import pytest
from scripts.score_dialogues import PARTIAL_TEXT, score

POINTS = [
    dict(
        sheet="Свод",
        cell=cell,
        year=year,
        label="Sales",
        value=value,
        ok=True,
        unit="тыс. руб.",
        scenario="plan",
    )
    for cell, year, value in [("Z6", 2034, 36), ("V6", 2032, 30), ("W6", 2033, 30)]
]
SOURCE = {"book": {"snapshot": "v7", "checks": POINTS}}
BOOKS = {"book": {"job": "job"}}
READ = "Sales, 2034: 36 тыс. RUB (Свод!Z6)."
LOW = "Минимум — Sales: 30 тыс. RUB. 2032 (Свод!V6), 2033 (Свод!W6). Проверены: 2032, 2033."
HIGH = "Максимум — Sales: 36 тыс. RUB. 2034 (Свод!Z6). Проверены: 2034, 2032."
PCT = "Изменение — Sales: 20%. 2032 → 2034. Проверены: 2034, 2032."
SUB = "Разность — Sales: 6 тыс. RUB. 2034 − 2032. Проверены: 2034, 2032."


def goal(kind="read", indices=(0,), result=None):
    points = [POINTS[i] for i in indices]
    return dict(
        kind=kind,
        sheet="Свод",
        label="Sales",
        unit="тыс. руб.",
        periods=[p["year"] for p in points],
        cells=[p["cell"] for p in points],
        values=[p["value"] for p in points],
        result=result,
    )


def turn(*expected, q="Покажи продажи"):
    return dict(q=q, expected=list(expected))


def reply(answer, *indices, ok=True, ask=False, gaps=()):
    cites = []
    for i in indices:
        p = POINTS[i]
        cites.append(
            dict(
                job_id="job",
                snapshot="v7",
                sheet="Свод",
                cell=p["cell"],
                label=p["label"],
                value=str(p["value"]),
                period_id=str(p["year"]),
                unit=dict(kind="money", currency="RUB", scale="k"),
                scale_factor=1000,
                scenario="plan",
            )
        )
    return dict(http=200, ask=ask, answer=answer, ok=ok, gaps=gaps, cit=cites)


def run(*pairs, key="abc"):
    case = dict(id=key, book="book", turns=[t for t, _ in pairs])
    rows = [
        dict(r, book="book", id=key, turn=n, q=t["q"])
        for n, (t, r) in enumerate(pairs, 1)
        if r is not None
    ]
    return score([case], reversed(rows), BOOKS, SOURCE)["reports"][0]


def test_independent_of_flag_or_identifier_and_complete_after_clarification():
    clarify = (
        turn({"kind": "ask", "topic": "sheet"}, q="Which sales?"),
        reply("Which sheet?", ask=True),
    )
    target = turn(goal(), q="Свод")
    assert run(clarify)["outcome"] == "pending"
    assert run(clarify, (target, None))["outcome"] == "missing"
    assert run(clarify, (target, reply(READ, 0, ok=False)), key=910)["outcome"] == "correct"
    assert run(clarify, (target, reply(READ.replace("36", "40"), 0)))["outcome"] == "wrong"
    assert run((target, clarify[1]))["outcome"] == "unnecessary"
    assert run((clarify[0], reply("Which year?", ask=True)))["outcome"] == "manual"


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot", "v9"),
        ("sheet", "Факт"),
        ("cell", "W6"),
        ("value", "-36"),
        ("period_id", "2032"),
        ("scale_factor", 10**6),
        ("scenario", "actual"),
        ("unit", dict(kind="money", currency="USD", scale="k")),
        ("job_id", "another"),
    ],
)
def test_partial_citation(field, value):
    row = reply(READ + "\n" + PARTIAL_TEXT, 0, ok=False, gaps=["v2:partial_source"])
    row["cit"][0][field] = value
    assert run((turn(goal()), row))["outcome"] == "wrong"


def test_several_claims_and_tied_extrema():
    task = turn(goal(), goal("min", [1, 2], 30))
    assert run((task, reply(LOW + "\n" + READ, 1, 2, 0)))["outcome"] == "correct"
    assert run((task, reply(LOW, 1, 2)))["outcome"] == "incomplete"
    assert run((task, reply(LOW.replace(", 2033 (Свод!W6)", ""), 1, 2)))["outcome"] == "wrong"
    bad = reply(LOW + "\n" + READ.replace("тыс.", "млн") + "\n" + PARTIAL_TEXT, 1, 2, 0, ok=False)
    result = run((task, bad))["turns"][0]
    assert result["rating"] == "wrong"
    assert [x["check"] for x in result["claims"]] == ["matched", "unit"]


def test_repeated_inputs_remain_bound_to_each_result():
    task = turn(goal("max", [0, 1], 36), goal("sub", [0, 1], 6))
    assert run((task, reply(HIGH + "\n" + SUB, 0, 1, 0, 1)))["outcome"] == "correct"
    assert run((task, reply(HIGH + "\n" + SUB, 0, 1)))["outcome"] == "wrong"
    # Same union of evidence and same result, but different coverage for max.
    other = HIGH.replace("2032.", "2033.")
    assert run((task, reply(other + "\n" + SUB, 0, 2, 0, 1)))["outcome"] == "wrong"
    assert run((task, reply(HIGH + "\n" + SUB, 1, 0, 0, 1)))["outcome"] == "wrong"


@pytest.mark.parametrize(
    "kind,value,text,reverse",
    [
        ("sub", 6, SUB, "Разность — Sales: -6 тыс. RUB. 2032 − 2034. Проверены: 2032, 2034."),
        (
            "pct_change",
            20,
            PCT,
            "Изменение — Sales: ≈-16.666666667%. 2034 → 2032. Проверены: 2032, 2034.",
        ),
    ],
)
def test_roles_and_auxiliary_read(kind, value, text, reverse):
    task = turn(goal(kind, [0, 1], value))
    row = reply(
        text + "\n" + READ + "\nОхват неполный. Не подтверждены периоды 2033.\n" + PARTIAL_TEXT,
        0,
        1,
        0,
        ok=False,
        gaps=["v2:partial_source", "v2:missing_period:2033"],
    )
    assert run((task, row))["outcome"] == "correct"
    assert run((task, reply(reverse, 1, 0)))["outcome"] == "wrong"
    swapped = text.replace("2034", "@").replace("2032", "2034").replace("@", "2032")
    assert run((task, reply(swapped, 1, 0)))["outcome"] == "wrong"


def test_incomplete_coverage_differs_from_wrong_scope():
    task = turn(goal("max", [0, 1, 2], 36))
    partial = (
        HIGH.replace("Максимум", "Максимум среди 2 известных из 3") + " Нет подтверждения: 2033."
    )
    assert run((task, reply(partial, 0, 1)))["outcome"] == "incomplete"
    assert run((task, reply(partial.replace("36", "35"), 0, 1)))["outcome"] == "wrong"
    assert run((task, reply(HIGH, 0, 1)))["outcome"] == "wrong"
    assert run((task, reply("Новый формат", 0, 1)))["outcome"] == "manual"
    assert run((task, reply("", gaps=["v2:model_budget"])))["outcome"] == "stop"
    bad = reply(HIGH, 0, 1, ok=False, gaps=["v2:model_budget"])
    assert run((task, bad))["outcome"] == "wrong"


def test_unknown_line_and_bad_oracle_never_pass():
    assert run((turn(goal()), reply(READ + "\nSales went up.", 0)))["outcome"] == "manual"
    with pytest.raises(ValueError, match="invalid expected result"):
        run((turn(goal("max", [0, 1], 99)), reply(HIGH, 0, 1)))


READ32 = "Sales, 2032: 30 тыс. RUB (Свод!V6)."
READ33 = "Sales, 2033: 30 тыс. RUB (Свод!W6)."


@pytest.mark.parametrize(
    "answer",
    [
        "Лист «Юг». Какой год?",
        "На листе «Юг» ожидается 999 млн RUB. Какой год?",
        "На листе Свод 999 тыс. RUB. Какой лист выбрать?",
        "Какой год на листе Свод?",
        "Which year? Pick a sheet.",
    ],
)
def test_topic_outside_question_cannot_confirm_dialogue(answer):
    topic = "sheet" if answer.startswith("Which") else "лист"
    request = turn(dict(kind="ask", topic=topic))
    follow = turn(goal(), q="Свод"), reply(READ, 0)
    assert run((request, reply(answer, ask=True)), follow)["outcome"] == "manual"
    if topic == "лист":
        assert (
            run((request, reply("На каком листе искать?", ask=True)), follow)["outcome"]
            == "correct"
        )


def test_overlapping_goals_require_distinct_evidence_independent_of_order():
    broad = goal("max", [0, 1], 36)
    narrow = dict(broad, excluded=[2033])
    specific = HIGH + " Исключены: 2033."
    for goals in ((broad, narrow), (narrow, broad)):
        for lines in [(specific, HIGH), (HIGH, specific)]:
            assert run((turn(*goals), reply("\n".join(lines), 0, 1, 0, 1)))["outcome"] == "correct"
        assert run((turn(*goals), reply(specific, 0, 1)))["outcome"] == "incomplete"
        assert run((turn(*goals), reply(HIGH + "\n" + HIGH, 0, 1, 0, 1)))["outcome"] == "incomplete"
    task = turn(goal(), goal("read", [0, 1]))
    assert run((task, reply("\n".join((READ32, READ, READ)), 1, 0, 0)))["outcome"] == "correct"
    assert run((task, reply(READ + "\n" + READ32, 0, 1)))["outcome"] == "incomplete"


@pytest.mark.parametrize(
    "q", ["Покажи продажи за 2032–2034 без 2033.", "Sales 2032–2034 except 2033."]
)
def test_read_exclusions_by_displayed_membership(q):
    filtered = dict(goal("read", [0, 1]), excluded=[2033])
    task = turn(filtered, q=q)
    answer = READ + "\n" + READ32
    assert run((task, reply(answer, 0, 1)))["outcome"] == "correct"
    extra = reply(answer + "\n" + READ33, 0, 1, 2)
    assert run((task, extra))["outcome"] == "wrong"
    assert run((turn(filtered, goal("read", [2])), extra))["outcome"] == "correct"
    with pytest.raises(ValueError, match="excluded"):
        run((turn(dict(filtered, excluded=[2032])), extra))


def test_full_source_label_includes_slashes(monkeypatch):
    label = "Выручка / Revenue"
    monkeypatch.setitem(POINTS[0], "label", label)
    task = turn(dict(goal(), label=label))
    for title in (label, "Финансы / " + label):
        assert run((task, reply(READ.replace("Sales", title), 0)))["outcome"] == "correct"
    assert run((task, reply(READ.replace("Sales", "Revenue"), 0)))["outcome"] == "wrong"


@pytest.mark.parametrize("first", [True, False])
def test_unparsed_overview_does_not_shift_numeric_evidence(first):
    overview = "Лист «Свод», сводные показатели."
    row = reply(READ, 0)
    row["answer"] = "\n".join((overview, READ) if first else (READ, overview))
    row["cit"].insert(0 if first else 1, dict(job_id="job", snapshot="v7", sheet="Свод"))
    assert run((turn(goal()), row))["outcome"] == "manual"


def test_unsupported_exclusions_and_extra_years_require_review():
    task = turn(goal("max", [0, 1], 36))
    assert run((task, reply(HIGH + " Исключены: 1999.", 0, 1)))["outcome"] == "manual"
    assert run((turn(goal()), reply(READ + "\n" + READ32, 0, 1)))["outcome"] == "manual"
    ask = turn(dict(kind="ask", topic="год"))
    assert run((ask, reply("Какой годовой показатель выбрать?", ask=True)))["outcome"] == "manual"
