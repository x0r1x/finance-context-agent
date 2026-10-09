import json

import httpx
import pytest

from finance_context_agent.clients.embed import EmbedClient

_TASK = "Find the row label of a finished finance workbook that answers the question"


def _embed(text: str) -> list[float]:
    if text.startswith("Instruct:"):
        return [1.0, 0.0]
    if "EBITDA" in text:
        return [1.0, 0.0]
    return [0.0, 1.0]


@pytest.mark.asyncio
async def test_row_labels_have_no_instruction_and_are_cached() -> None:
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        texts = list(body["input"])
        seen.append(texts)
        data = [{"index": index, "embedding": _embed(text)} for index, text in enumerate(texts)]
        return httpx.Response(200, json={"data": data})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = EmbedClient("http://127.0.0.1:1234/v1", "", "embed", client=client)
    rows = [
        {"row_key": "ebitda", "label": "EBITDA"},
        {"row_key": "debt", "label": "Debt"},
    ]
    assert await embedder.shortlist("job-1", "Какой EBITDA?", rows) == ["ebitda", "debt"]
    assert await embedder.shortlist("job-1", "Какой долг?", rows) == ["ebitda", "debt"]
    assert seen[0] == ["EBITDA", "Debt"]
    assert all(not text.startswith("Instruct:") for text in seen[0])
    assert seen[1] == [f"Instruct: {_TASK}\nQuery: Какой EBITDA?"]
    assert seen[2] == [f"Instruct: {_TASK}\nQuery: Какой долг?"]
    assert len(seen) == 3
    await embedder.aclose()
