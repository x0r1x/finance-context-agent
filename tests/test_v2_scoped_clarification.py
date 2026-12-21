"""The scope planner can request a choice, even after compute declined its answer."""

import json
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_replay import ask as post
from tests.test_v2_scope_dialogue import (
    LABEL,
    YEARS,
    Annual,
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)


@pytest.fixture(params=["native", "json"])
def wire(request):
    return request.param


def ask(wire, slot, text):
    return action(wire, "clarify", {"slot": slot, "question": text}, "ask")


def question(answer):
    assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
    return answer["choices"][0]["message"]["content"]


def sheets():
    parser = Annual(reverse=True)
    base = parser.rows[0]
    parser.rows.extend(
        [
            dict(base, sheet="План 2031", row_key="r"),
            dict(base, sheet="Свод", row_key="s"),
            dict(base, sheet="Свод", row_key="t"),
            dict(base, sheet="Архив", row_key="u", hidden=True),
        ]
    )
    return parser


@pytest.mark.parametrize("deferred", [False, True])
async def test_sheet_choices_survive_replay_and_resume_on_the_chosen_source(wire, deferred):
    parser, saver = sheets(), MemorySaver()
    q = f"Покажи «{LABEL}» за 2026."
    subject = [{"quote": q, "label": LABEL, "periods": ["2026"]}]
    find = action(wire, "find_rows", {"query": LABEL}, "find")
    args = {
        "task": subject,
        "slot": "sheet",
        "question": "Суммы различаются. На каждом листе несколько строк. Взять «Архив»?",
    }
    prompt = action(wire, "clarify", args, "ask")
    model = Gateway([prompt, find] if deferred else [find, prompt])
    app = application(parser, model, saver, wire)
    text = question(await send(app, q, "source"))
    assert len(model.history) == 2 and parser.lookups == 0
    assert "лист" in text.casefold()
    for title in ("Баланс", "План 2031", "Свод"):
        assert text.count(title) == 1
    assert not any(word in text for word in ("различаются", "несколько", "Архив"))

    query = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": ["2026"]}
    model = Gateway([action(wire, "read_table", query, "read"), finish(wire, [])])
    app = application(parser, model, saver, wire, "refs")
    assert question(await send(app, q, "source")) == text and not model.history
    answer = await send(app, "Баланс", "selected")
    context = json.loads(model.history[0][1]["content"])
    assert context["pending_subjects"] == [dict(subject[0], sheet="Баланс")]
    assert context["preceding_clarification_exchange"]["clarifying_question"] == text
    assert answer["satisfactory"]
    [cell] = answer["citations"]
    assert (cell["sheet"], cell["period_id"], cell["cell"], cell["value"]) == (
        "Баланс",
        "2026",
        parser.cells["2026"],
        "90",
    )
    app.state.registry.jobs = AsyncMock(return_value=[])
    replay = await post(app, "source", q, job_id="b1", thread="series")
    assert replay.status_code == 403 and "План 2031" not in replay.text


@pytest.mark.parametrize("slot", ["row", "sheet"])
async def test_an_unconfirmed_sheet_does_not_prove_duplicate_rows(wire, slot):
    parser = sheets()
    args = {"query": LABEL, **({"sheet": "Баланс"} if slot == "row" else {})}
    table = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": ["2026"]}
    model = Gateway(
        [
            action(wire, "find_rows", args, "find"),
            action(wire, "read_table", table, "table"),
            ask(wire, slot, "На листе несколько строк. Взять первую?"),
        ]
    )
    app = application(parser, model, MemorySaver(), wire)
    text = question(await send(app, f"Покажи {LABEL} за 2026.", "source"))
    assert previous(model.history[-1])["status"] == "ambiguous"
    assert "несколько" not in text and "первую" not in text
    assert ("строк" if slot == "row" else "лист") in text.casefold()
    if slot == "sheet":
        assert "Баланс" in text and "План 2031" in text


@pytest.mark.parametrize("wrong", ["query", "alternative", "publication"])
async def test_sheet_suggestions_need_both_the_subject_and_current_publication(wire, wrong):
    parser = sheets()
    query = LABEL if wrong != "alternative" else "Выручка"
    lookup = {"query": query, "alternatives": [LABEL] if wrong == "alternative" else []}
    steps = [action(wire, "find_rows", lookup, "find")]

    def change_publication(messages):
        parser.etag = "new-version"
        table = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": ["2026"]}
        return action(wire, "read_table", table, "table")

    if wrong == "publication":
        steps.append(change_publication)
    model = Gateway([*steps, ask(wire, "sheet", "Взять «Свод»?")])
    app = application(parser, model, MemorySaver(), wire)
    subject = LABEL if wrong == "publication" else "Выручка"
    text = question(await send(app, f"Какая {subject} за 2026?", "check"))
    if wrong == "publication":
        assert previous(model.history[-1])["status"] == "unavailable"
    assert text == "Какой лист использовать?"


async def test_row_candidates_are_current_and_bound_to_one_search(wire):
    parser = Annual()
    parser.rows.append(dict(parser.rows[0], label="EBITDA с субсидиями", row_key="s"))
    model = Gateway(
        [
            action(wire, "find_rows", {"query": "EBITDA"}, "find"),
            ask(wire, "row", "Сумма 450. Взять третью?"),
            action(wire, "find_rows", {"query": "Total debt"}, "missing"),
            ask(wire, "row", "Строки одинаковые. Взять EBITDA?"),
        ]
    )
    app = application(parser, model, MemorySaver(), wire)
    text = question(await send(app, "Какая EBITDA?", "first"))
    assert LABEL in text and "EBITDA с субсидиями" in text and "450" not in text
    text = question(await send(app, "What is total debt?", "other"))
    assert "EBITDA" not in text and "строк" in text.casefold()


@pytest.mark.parametrize("unsafe", [False, True])
async def test_no_unverified_names_from_failed_or_unquotable_search(wire, unsafe):
    parser = sheets()
    steps = [action(wire, "find_rows", {"query": LABEL}, "ok")]
    if unsafe:
        parser.rows[1].update(sheet="Север». Итог 700. «")
    else:
        steps.append(action(wire, "find_rows", {"query": "Other measure"}, "missing"))
    steps.append(ask(wire, "sheet", "Итог 550. Взять «Запад»?"))
    app = application(parser, Gateway(steps), MemorySaver(), wire)
    text = question(await send(app, "Какая EBITDA?", "first"))
    assert "лист" in text and not any(x in text for x in ("550", "700", "Запад", "Свод"))


async def test_declining_deferred_lookup_cannot_restore_model_question(wire):
    model = Gateway(
        [
            ask(wire, "sheet", "Результат 700. Взять «Запад»?"),
            action(wire, "clarify", {"question": "Согласны с цифрой 700?"}, "again"),
        ]
    )
    app = application(sheets(), model, MemorySaver(), wire)
    text = question(await send(app, f"Покажи «{LABEL}».", "source"))
    assert len(model.history) == 2
    assert "лист" in text and "Запад" not in text and "700" not in text


@pytest.mark.parametrize("slot", ["method", "phase"])
async def test_unverified_result_cannot_escape_after_failed_compute(wire, slot):
    parser = Annual(-10, 25, reverse=True)
    if slot == "method":
        q = f"На сколько процентов изменилась {LABEL} с 2023 по 2027 год?"
        invented = "При делении на модуль базы (25 + 10) / 10 = 350%. Так считать?"
    else:
        q = f"Убери первые два прогнозных года и найди минимум {LABEL}."
        invented = "Пустой 2025 равен нулю. Исключить 2025 и 2026?"
        for obs in parser.obs:
            obs.update(scenario="base")
            if obs["period_id"] == "2025":
                obs.update(value_status="empty", value=None)

    def compute(messages):
        [row] = previous(messages)["data"]["rows"]
        args = {"scope": row["refs"]["scope_ref"]}
        if slot == "method":
            endpoints = [row["coverage"]["bound"][p] for p in ("2027", "2023")]
            args["expr"] = {"pct_change": endpoints}
        else:
            [two] = focus(messages)["parameters"]
            rule = {"first": two, "by": "year", "from": "calendar", "where": {"phase": "forecast"}}
            args.update(expr={"min": row["refs"]["series_ref"]}, select=[{"exclude": rule}])
        return action(wire, "compute", args, "calc")

    table = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": YEARS}
    model = Gateway([action(wire, "read_table", table, "read"), compute, ask(wire, slot, invented)])
    text = question(await send(application(parser, model, MemorySaver(), wire), q, "ask"))
    refusal = previous(model.history[-1])
    assert not refusal["fact_refs"]
    assert ("Отрицательная база" if slot == "method" else "фаза") in refusal["missing"][0]
    assert ("процент" if slot == "method" else "прогноз") in text.casefold()
    assert not any(ch.isdigit() for ch in text)


@pytest.mark.parametrize("profile", ["scope", "refs"])
async def test_no_evidence_and_omitted_slot(wire, profile):
    proposal = "Рост вдвое по данным несуществующей книги. Подтверждаете?"
    model = Gateway([action(wire, "clarify", {"question": proposal}, "ask")])
    app = application(Annual(), model, MemorySaver(), wire, profile)
    text = question(await send(app, "Покажи результаты.", "ask"))
    if profile == "scope":
        assert text.endswith("?") and "вдвое" not in text
    else:
        assert text == proposal
