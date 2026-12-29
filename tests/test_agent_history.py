"""The server owns history, including turns that bypass the chat graph."""

import json

from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.turn import run_config
from tests.test_chat_engines import KEY, _app, _send
from tests.test_file_intake import _part


async def test_text_stream_and_upload_share_one_history_after_restart():
    saver = InMemorySaver()
    app, _ = _app("v2", saver)
    app.state.parser.upload_ids["model.xlsx"] = "book"
    first = await _send(app, [_part("model.xlsx")])
    assert first.status_code == 200
    second = await _send(app, "Покажи выручку за 2028 год.")
    assert second.status_code == 200
    other, model = _app("legacy", saver)
    third = await _send(other, "And for 2029?", stream=True)
    assert third.status_code == 200 and not model.seen
    state = await other.state.v2_graph.aget_state(run_config("v2_" + KEY))
    turns = json.loads(state.values["journal"])["turns"]
    assert [t["request"]["question"] for t in turns] == [
        "", "Покажи выручку за 2028 год.", "And for 2029?",
    ]
    assert turns[0]["reply"]["text"] == first.json()["choices"][0]["message"]["content"]
    assert all(t["job_id"] == "book" for t in turns)
    assert turns[1]["reply"]["gaps"] == ["v2:analysis_unavailable"]
    assert turns[2]["reply"]["text"] in third.text
    assert not (await other.state.graph.aget_state(run_config(KEY))).values
