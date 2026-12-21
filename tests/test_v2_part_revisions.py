"""Independent parts keep their sources when another date is corrected."""

from unittest.mock import AsyncMock

import pytest

from tests.test_v2_admission import state
from tests.test_v2_scope_dialogue import (
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)


async def two_rows(reverse=False):
    parser = Annual(reverse=reverse)
    axes = await parser.get_axes("b1")
    parser.get_axes = AsyncMock(return_value=axes)
    sales, profit = ("Revenue", "Profit") if reverse else ("Выручка", "Прибыль")
    for x in parser.rows + parser.obs:
        x["label"] = sales
    parser.rows.append({**parser.rows[0], "row_key": "margin", "label": profit})
    parser.obs.extend(
        [
            {
                **x,
                "row_key": "margin",
                "label": profit,
                "source": {**x["source"], "cell": x["source"]["cell"][0] + "87"},
                "value": "18",
            }
            for x in parser.obs
        ]
    )
    return parser, [sales, profit]


async def start(wire):
    parser, labels = await two_rows(wire == "json")
    saver = MemorySaver()
    quotes = (
        ["Show Revenue for 2025.", "Show Profit for 2025."]
        if wire == "json"
        else ["Покажи выручку за 2025 год.", "Покажи прибыль за 2025 год."]
    )
    goals = [
        dict(quote=q, label=label, periods=["2025"])
        for q, label in zip(quotes, labels, strict=True)
    ]
    rows = [dict(part=i, sheet="Баланс", label=name) for i, name in enumerate(labels, 1)]
    args = dict(task=goals, rows=rows, periods=["2025"])
    original = []

    def complete(messages):
        reply = previous(messages)
        original.extend(reply.get("fact_refs", []))
        parts = [dict(quote=q, refs=[ref]) for q, ref in zip(quotes, original, strict=True)]
        return action(wire, "finish", {"parts": parts}, "show")

    model = Gateway([action(wire, "read_table", args, "first"), complete, finish(wire, [])])
    first = await send(application(parser, model, saver, wire), " ".join(quotes), "first")
    assert first["satisfactory"] and len(first["citations"]) == 2, first
    return parser, saver, original, rows


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "variant",
    [
        "valid",
        "stale",
        "other",
        "missing",
        "old_handle",
        "old_year",
        "negative",
        "republished",
        "explicit",
        "omitted",
        "new_measure",
        "qualifier",
        "extra",
        "other_ordinal",
        "implicit_both",
        "standalone",
        "question",
        "fresh",
    ],
)
async def test_one_explicit_correction_is_not_a_new_version_of_every_part(wire, variant):
    parser, saver, original, rows = await start(wire)
    before = state(saver)["task"]["requirements"]
    question = "Profit for 2026." if wire == "json" else "Прибыль за 2026 год."
    if variant == "negative":
        question = "Not Profit for 2026." if wire == "json" else "Не меняй прибыль за 2026 год."
    if variant in {"explicit", "omitted", "other_ordinal"}:
        question = (
            "Only correct profit to 2026 in part two. Show both parts."
            if wire == "json"
            else "Во второй части исправь только год для прибыли на 2026. Покажи обе части."
        )
        if variant == "other_ordinal":
            question = question.replace("two", "one").replace("второй", "первой")
    if variant == "implicit_both":
        question = (
            "Update profit for 2026. Show both measures."
            if wire == "json"
            else "Обнови прибыль за 2026. Покажи оба показателя."
        )
    if variant == "standalone":
        question = "Show profit for 2026." if wire == "json" else "Покажи прибыль за 2026 год."
    if variant in {"fresh", "question"}:
        question = (
            "What is the profit for 2026?" if wire == "json" else "Какая прибыль за 2026 год?"
        )
        if variant == "fresh":
            question = ("New question. " if wire == "json" else "Новый вопрос. ") + question
    if variant == "qualifier":
        question = (
            "Profit for 2026 excluding subsidies."
            if wire == "json"
            else "Прибыль без субсидий за 2026 год."
        )
    if variant == "new_measure":
        question = (
            "Profit before tax for 2026."
            if wire == "json"
            else "Прибыль до налогообложения за 2026 год."
        )
    if variant == "extra":
        question += (
            " Also show EBITDA for that year." if wire == "json" else " Ещё EBITDA за тот же год."
        )
    seen = []

    def revise(messages):
        saved = focus(messages)["answered_parts"]
        target = saved[0 if variant == "other" else 1]
        edit = dict(change="period", part=target["part"], revision=target["revision"], quote="2026")
        if variant == "stale":
            edit["revision"] = "req_" + "f" * 24
        requested = "2025" if variant == "old_year" else "2026"
        args = dict(rows=[rows[1]], periods=[requested], edit=edit)
        if variant in {"omitted", "implicit_both", "standalone", "fresh", "question"}:
            args = dict(rows=[dict(sheet="Баланс", label=rows[1]["label"])], periods=[requested])
        return action(wire, "read_table", args, "reread")

    def submit(messages):
        reply = previous(messages)
        seen.append(reply)
        if variant == "republished":
            axes, _ = parser.get_axes.return_value
            parser.get_axes.return_value = axes, "new_axes_after_reread"
        carried = reply.get("retained_facts", [])
        refs = list(reply.get("fact_refs", []))
        if variant == "old_handle":
            refs.append(original[0])
        elif variant != "missing":
            refs.extend(x["ref"] for x in carried)
        item = dict(quote=question, refs=refs, missing=not refs)
        return action(wire, "finish", dict(parts=[item]), "finish")

    model = Gateway([revise, submit, finish(wire, []), finish(wire, [])])
    result = await send(application(parser, model, saver, wire), question, "correction")
    if variant in {"standalone", "question", "fresh"}:
        assert result["satisfactory"] and len(result["citations"]) == 1
        assert result["citations"][0]["cell"] == parser.cells["2026"][0] + "87"
        return
    if variant not in {"valid", "explicit"}:
        assert not result["satisfactory"], result
        return
    assert result["satisfactory"], [previous(x).get("code") for x in model.history[1:]]
    after = state(saver)["task"]["requirements"]
    assert after[0] == before[0] and after[1]["revision"] != before[1]["revision"]
    [held] = seen[0]["retained_facts"]
    assert held["part"] == 1 and held["ref"] not in original
    assert {(c["cell"], c["period_id"], str(c["value"])) for c in result["citations"]} == {
        (parser.cells["2025"], "2025", "65"),
        (parser.cells["2026"][0] + "87", "2026", "18"),
    }


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("include_old", [False, True])
@pytest.mark.parametrize("repeat", [False, True])
async def test_open_period_preserves_a_previously_read_independent_part(wire, include_old, repeat):
    parser, labels = await two_rows(wire == "json")
    saver = MemorySaver()
    quotes = (
        ["Show Revenue for 2025.", "Show Profit. Ask for its year."]
        if wire == "json"
        else ["Покажи выручку за 2025 год.", "Покажи прибыль. Уточни год для прибыли."]
    )
    goals = [
        dict(quote=quotes[0], label=labels[0], periods=["2025"]),
        dict(quote=quotes[1], label=labels[1]),
    ]
    first = dict(rows=[dict(part=1, sheet="Баланс", label=labels[0])], periods=["2025"], task=goals)
    gateway = Gateway(
        [
            action(wire, "read_table", first, "sales"),
            action(wire, "clarify", dict(slot="period", question="Which year?"), "ask"),
        ]
    )
    app = application(parser, gateway, saver, wire)
    await send(app, " ".join(quotes), "open")
    original = state(saver)
    assert original["task"]["open"]["slot"] == "period"
    assert len(original["facts"]) == 1
    if repeat:
        uncertain = "2026 or 2027?" if wire == "json" else "2026 или 2027?"
        payload = {"prompt_id": original["task"]["open"]["id"], "choice": "2026"}
        model = Gateway([action(wire, "resolve_reply", payload, "resolve")])
        prompt = await send(application(parser, model, saver, wire), uncertain, "repeat")
        assert len(model.history) == 1
        assert state(saver)["facts"] == original["facts"]
        assert prompt["awaiting_user"] and not prompt["citations"]
    reply = "For 2026." if wire == "json" else "За 2026 год."
    row = dict(part=2, sheet="Баланс", label=labels[1])
    received = []

    def revise(messages):
        received.extend(focus(messages).get("retained_facts", []))
        return action(wire, "read_table", dict(rows=[row], periods=["2026"]), "profit")

    def complete(messages):
        refs = previous(messages).get("fact_refs", [])
        if include_old:
            refs.extend(x["ref"] for x in received)
        return action(
            wire, "finish", dict(parts=[dict(quote=reply, refs=refs, missing=not refs)]), "finish"
        )

    gateway = Gateway([revise, complete, finish(wire, []), finish(wire, [])])
    result = await send(application(parser, gateway, saver, wire), reply, "answer")
    assert len(received) == 1 and received[0]["part"] == 1, result
    assert received[0]["ref"] not in original["facts"]
    assert result["satisfactory"] == include_old, [
        previous(x).get("code") for x in gateway.history[1:]
    ]
    if include_old:
        assert {(c["label"], c["period_id"]) for c in result["citations"]} == {
            (labels[0], "2025"),
            (labels[1], "2026"),
        }
