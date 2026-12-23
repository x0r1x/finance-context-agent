"""Что известно коду, но не снято, доходит до итога ответа; сбои не выдаются за успех."""

import asyncio
import json
import logging
from datetime import date

import pytest

from finance_context_agent.analyst import defects, loop, tools
from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.reply import ModelUnavailable
from finance_context_agent.clients.llm import ModelError
from tests.test_analyst_loop import OK, READ, Model, book, calls, content, plan, run, say

SAID = "Выручка в 2020 - 36 500 млн руб."
START = calls(plan(("что там", "value")), READ)
DENIED = ModelError("401", status=401)


@pytest.fixture(autouse=True)
def _no_pauses(monkeypatch):
    monkeypatch.setattr(loop, "_RETRY_PAUSES", ())


def answer(text):
    return calls(say(text, (1, ["t1"])))


def look(found):
    return content(json.dumps(found, ensure_ascii=False))


@pytest.mark.parametrize(
    "tail",
    [(DENIED,), (content("не json"),),
     (look({"wrong_question": "не то"}), answer(SAID), DENIED)],
)  # fmt: skip
def test_a_review_that_failed_is_a_gap_and_the_text_is_untouched(tail, caplog):
    with caplog.at_level(logging.INFO):
        reply = run(Model(START, answer(SAID), *tail), "что там?")
    assert reply.text == SAID and not reply.satisfactory and "review_skipped" in reply.gaps
    assert "analyst review=skipped" in caplog.text


def test_a_proven_false_phrase_is_cut_when_the_redo_did_not_happen():
    false = "Выручка в 2020 не изменилась."
    found = {"false_claims": [{"claim": false, "row": "Выручка", "period": "2020",
                               "data": "36500"}]}  # fmt: skip
    reply = run(Model(START, answer(f"{SAID} {false}"), look(found), DENIED, DENIED), "что там?")
    assert false not in reply.text and SAID in reply.text
    assert "claim" in reply.gaps and not reply.satisfactory


def test_an_unconfirmed_claim_does_not_start_a_redo():
    claim = "Выручка держится ровно."
    found = {"false_claims": [{"claim": claim, "data": "36500"}]}
    model = Model(START, answer(f"{SAID} {claim}"), look(found))
    reply = run(model, "что там?")
    assert len(model.seen) == 3 and claim in reply.text and "claim" in reply.gaps


@pytest.mark.parametrize(
    ("text", "gap"),
    [("Выручка росла в двух годах: 2019, 2020 и 2021.", "count"),
     (f"{SAID} Строки «Ставка налога» в книге нет.", "absence"),
     ("Выручка в 2020 - 99 999 вместо 36 500 млн руб.", "swapped")],
)  # fmt: skip
def test_a_remark_the_model_repeated_stays_in_the_outcome(text, gap, caplog):
    with caplog.at_level(logging.INFO):
        reply = run(Model(START, answer(text), answer(text), answer(text), OK), "что там?")
    if gap == "swapped" and not reply.text:
        pytest.fail("текст вырезан целиком")
    assert gap in reply.gaps or (gap == "swapped" and "99 999" not in reply.text), reply.gaps
    assert not reply.satisfactory


@pytest.mark.parametrize(
    "found",
    [{"wrong_numbers": 1}, {"wrong_numbers": True}, {"false_claims": "да"}, {"unbacked": 5},
     {"unanswered": True}, {"wrong_question": ["x"]}, {"contradiction": 3},
     {"unsupported_absence": {"a": 1}}],
)  # fmt: skip
def test_a_crooked_review_field_is_skipped_and_the_others_are_used(found, caplog):
    found = {**found, "reversed_link": "перевёрнуто"}
    with caplog.at_level(logging.INFO):
        reply = run(Model(START, answer(SAID), look(found), answer(SAID), look(found)), "что там?")
    assert reply.text == SAID and "reversed_link" in reply.gaps
    assert "analyst review field=ignored" in caplog.text


@pytest.mark.parametrize("cuts", ["glued", "refused"])
def test_any_cut_is_marked_and_the_glue_keeps_the_proven_sentences(cuts):
    proven = "Выручка в 2019 - 36 000 млн руб."
    text = f"{SAID}\n{proven}\nВыручка в 2021 - 77 777 млн руб."
    glued = f"{SAID}\n{proven}\n⟦a⟧" if cuts == "glued" else SAID
    script = [START, answer(text), answer(text), OK, content(glued)]
    reply = run(Model(*script), "что там?")
    assert proven in reply.text and "[убрано:" in reply.text and "77 777" not in reply.text


def test_a_shortened_text_says_so():
    text = "\n".join([SAID, *["Пояснение словами про книгу и строки без чисел. " * 3] * 40])
    reply = run(Model(START, answer(text), answer(text), OK), "что там?")
    assert "truncated" in reply.gaps and reply.text.endswith(loop._SHORT_NOTE)


@pytest.mark.parametrize("empty", [content(""), content("  ")])
def test_empty_replies_are_an_unavailable_model(empty, caplog):
    with caplog.at_level(logging.INFO), pytest.raises(ModelUnavailable):
        run(Model(*[empty] * 6), "что там?")
    assert "reason=empty_reply" in caplog.text


def test_a_failed_defect_count_is_not_remembered(monkeypatch):
    seen = []

    async def collect(*_args):
        seen.append(1)
        if len(seen) == 1:
            raise ConnectionError
        return []

    monkeypatch.setattr(defects, "collect", collect)

    async def turns():
        held = await load_book(book(), "j-defects")
        for _ in range(3):
            since = asyncio.get_running_loop().time()
            for _call in range(2):  # в одном ходе повторяем не чаще раза
                defects.start(None, "j-defects", date(2026, 12, 23), held, since=since)
                await defects.known(held)
            await asyncio.sleep(0.02)

    asyncio.run(turns())
    assert len(seen) == 2


def test_parallel_tools_do_not_lose_each_others_cells():
    class Traced(type(book())):
        async def get_graph(self, job_id):
            return {"links": [{"cell": "Свод!C2", "formula": "X!A1*2", "refs": ["X!A1"]}]}

        async def trace(self, job_id, cell, **_kwargs):
            sheet, addr = cell.split("!")
            node = {"sheet": sheet, "addr": addr, "cached_value": "7", "node_type": "input"}
            return {"nodes": [node]}

    async def both(pending):
        source = book()
        source.__class__ = Traced
        box = tools.Toolbox(source, f"j-race{pending}", date(2026, 12, 23))
        held = await box.load()

        async def slow():
            await asyncio.sleep(0.2 if pending else 0)
            return []

        held.defects = (asyncio.create_task(slow()), asyncio.get_running_loop().time())
        await asyncio.sleep(0.01)
        first, _ = await asyncio.gather(
            box.run("trace", {"row": "r0", "direction": "inputs"}),
            box.run("find_rows", {"queries": ["выручка"]}),
        )
        return first

    assert asyncio.run(both(True))["nodes"] == asyncio.run(both(False))["nodes"]


@pytest.mark.parametrize(
    ("check", "gap"),
    [("finance_context_agent.analyst.loop._Turn.other_variants", "variant"),
     ("finance_context_agent.analyst.loop._miscounted", "count"),
     ("finance_context_agent.analyst.loop._Turn.present", "absence"),
     ("finance_context_agent.analyst.loop._Turn.swapped", "swapped")],
)  # fmt: skip
def test_a_broken_check_of_the_ready_text_does_not_lose_the_answer(check, gap, monkeypatch, caplog):
    def broken(*_args, **_kwargs):
        raise ValueError

    monkeypatch.setattr(check, broken)
    with caplog.at_level(logging.INFO):
        reply = run(Model(START, answer(SAID), OK), "что там?")
    assert reply is not None and reply.text == SAID and gap in reply.gaps
    assert f"analyst check failed name={gap}" in caplog.text


@pytest.mark.parametrize(
    ("row_name", "redo"), [("Выручка", True), ("Такой строки нет", False), ("", False)]
)
def test_a_claim_about_a_row_shown_to_the_reviewer_gets_one_redo(row_name, redo):
    claim = "Выручка складывается из продаж."
    found = {"false_claims": [{"claim": claim, "row": row_name, "data": "формула: нет"}]}
    model = Model(START, answer(f"{SAID} {claim}"), look(found), answer(f"{SAID} {claim}"), OK)
    reply = run(model, "что там?")
    assert (len(model.seen) > 3) is redo and claim in reply.text  # вырезается только доказанное
    if redo:
        assert "если верно, оставь" in model.sent(3)


def test_a_proven_false_phrase_is_cut_when_the_second_look_failed():
    false = "Выручка в 2020 не изменилась."
    found = {"false_claims": [{"claim": false, "row": "Выручка", "period": "2020",
                               "data": "36500"}]}  # fmt: skip
    text = f"{SAID} {false}"
    reply = run(Model(START, answer(text), look(found), answer(text), DENIED), "что там?")
    assert false not in reply.text and SAID in reply.text
    assert {"claim", "review_skipped"} <= set(reply.gaps)


@pytest.mark.parametrize(
    "shown",
    ["Выручка в 2020 - **36 500** млн руб.", "Выручка  в 2020 -\u00a036 500 млн руб.",
     "_Выручка_ в 2020 - `36 500` млн руб."],
)  # fmt: skip
def test_a_quote_is_found_in_an_answer_with_markup(shown):
    second = "Выручка в 2019 - 36 000 млн руб."
    found = {"contradiction": {"first": SAID, "second": second}}
    model = Model(START, answer(f"{shown} {second}"), look(found), answer(SAID), OK)
    run(model, "что там?")
    assert len(model.seen) > 3


def test_a_contradiction_as_plain_words_is_a_gap_without_a_redo(caplog):
    model = Model(START, answer(SAID), look({"contradiction": "фразы расходятся"}))
    with caplog.at_level(logging.INFO):
        reply = run(model, "что там?")
    assert len(model.seen) == 3 and "contradiction" in reply.gaps
    assert "contradiction=unconfirmed" in caplog.text


def test_an_unconfirmed_number_remark_is_logged(caplog, monkeypatch):
    place = [{"row": "Выручка", "period": "2020", "value": "36500"}]
    doubts = [{"number": "36 500", "found": place}]
    monkeypatch.setattr(loop._Turn, "doubts", lambda self, text: doubts)
    with caplog.at_level(logging.INFO):
        run(Model(START, answer(SAID), look({"wrong_numbers": ["36 500"]})), "что там?")
    assert "reason=place_not_confirmed" in caplog.text


def test_every_gap_of_the_analyst_is_in_the_registry():
    """Виды из пакета analyst общий сканер не видит, а в gaps ответа они попадают."""
    import ast
    from pathlib import Path

    from finance_context_agent.coverage import GAP_KINDS
    from tests import gap_literals as scan

    tree = ast.parse(Path(loop.__file__).read_text(encoding="utf-8"))
    tables = {"_REVIEW_GAPS"}  # там ещё и имена полей взгляда: берём значения
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in tables)]  # fmt: skip
    written = {
        head for root in scan._gap_roots(tree) for text in scan._strings(root)
        if scan.KIND.match(head := text.split(":", 1)[0])
    }  # fmt: skip
    assert {"number", "claim", "part", "choice"} <= written  # сбор работает
    kinds = written | set(loop._REVIEW_GAPS.values()) | set(loop._UNSETTLED) | {"contradiction"}
    assert sorted(kinds - set(GAP_KINDS)) == []
