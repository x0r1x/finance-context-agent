import asyncio

import httpx
import pytest

from finance_context_agent.clients.parser import ParserClient, ParserError


class _Script:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        url = str(request.url)
        etag = '"book"'
        if request.method == "HEAD":
            return httpx.Response(200, headers={"etag": etag})
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304, headers={"etag": etag})
        if url.endswith("/catalog?limit=1"):
            body = {"axes": [{"id": "forecast"}], "rows": [{"row_key": "only"}], "total": 4}
        elif "q=DSCR" in url:
            body = {
                "axes": [{"id": "forecast"}],
                "rows": [{"row_key": "dscr"}],
                "total": 1,
                "marker": "search",
            }
        elif url.endswith(
            "/observations?row_key=rk&precedent_depth=2&limit=24&period_id=2030&period_id=2031"
        ):
            body = {"observations": []}
        elif "/graph/trace?" in url:
            body = {"nodes": []}
        elif url.endswith("/summary"):
            body = {"coverage": {}}
        elif url.endswith("/context.json"):
            body = {"meta": {"source_filename": "model.xlsx"}, "blocks": []}
        elif url.endswith("/context-jobs?status=succeeded"):
            body = [{"job_id": "job-1", "source_filename": "model.xlsx"}]
        elif url.endswith("/readyz"):
            return httpx.Response(200, json={"status": "ready"})
        else:
            return httpx.Response(500, json={"error": "unexpected", "url": url})
        return httpx.Response(200, json=body, headers={"etag": etag})


def _client(script: _Script) -> ParserClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(script.handler))
    return ParserClient("http://parser", client=http)


@pytest.mark.asyncio
async def test_if_none_match_is_bound_to_the_full_url() -> None:
    script = _Script()
    parser = _client(script)
    axes, etag = await parser.get_axes("job-1")
    assert etag == '"book"'
    assert axes["rows"][0]["row_key"] == "only"

    found = await parser.search_rows("job-1", "DSCR")
    search_call = script.calls[-1]
    assert "if-none-match" not in {key.lower() for key in search_call.headers}
    assert found["marker"] == "search"

    again, _etag = await parser.get_axes("job-1")
    assert again["rows"][0]["row_key"] == "only"
    assert script.calls[-1].headers["if-none-match"] == '"book"'

    searched = await parser.search_rows("job-1", "DSCR")
    assert searched["marker"] == "search"
    assert script.calls[-1].headers["if-none-match"] == '"book"'
    await parser.aclose()


@pytest.mark.asyncio
async def test_observations_use_one_selector_and_repeat_periods() -> None:
    script = _Script()
    parser = _client(script)
    await parser.get_observations(
        "job-1",
        row_key="rk",
        period_ids=["2030", "2031"],
        precedent_depth=2,
        limit=24,
    )
    url = str(script.calls[-1].url)
    assert "row_key=rk" in url
    assert "period_id=2030" in url
    assert "period_id=2031" in url
    assert "concept_id" not in url
    assert "q=" not in url
    await parser.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["dependents", "precedents"])
async def test_trace_query_uses_from_and_the_asked_direction(direction: str) -> None:
    script = _Script()
    parser = _client(script)
    await parser.trace("job-1", "rk", direction=direction, depth=2)
    url = str(script.calls[-1].url)
    assert "from=rk" in url
    assert f"direction={direction}" in url
    assert "depth=2" in url
    await parser.aclose()


@pytest.mark.asyncio
async def test_trace_refuses_an_unknown_direction_before_the_request() -> None:
    # Парсер молча заменил бы неизвестное направление на precedents.
    script = _Script()
    parser = _client(script)
    with pytest.raises(ValueError, match="direction"):
        await parser.trace("job-1", "rk", direction="both", depth=2)
    assert script.calls == []
    await parser.aclose()


@pytest.mark.asyncio
async def test_trace_returns_the_trace_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "stopped": "leaf",
            "nodes": [{"node_id": "Model!C10"}],
            "edges": [{"source": "OCF!D20", "target": "Model!C10"}],
        }
        return httpx.Response(200, json=body)

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    body = await parser.trace("job-1", "ebitda", direction="dependents", depth=2)
    assert body["stopped"] == "leaf"
    assert body["nodes"] == [{"node_id": "Model!C10"}]
    assert body["edges"][0]["source"] == "OCF!D20"
    await parser.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code"),
    [(409, "report_not_ready"), (404, "not_found")],
)
async def test_trace_raises_the_parser_code(status: int, code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": code})

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ParserError) as caught:
        await parser.trace("job-1", "ebitda", direction="dependents", depth=2)
    assert caught.value.status == status
    assert caught.value.code == code
    await parser.aclose()


@pytest.mark.asyncio
async def test_trace_returns_a_json_array() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not-a-document"])

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    body = await parser.trace("job-1", "ebitda", direction="dependents", depth=2)
    assert body == ["not-a-document"]
    await parser.aclose()


@pytest.mark.asyncio
async def test_list_rows_joins_pages_without_concept_or_query() -> None:
    pages = {
        0: [
            {
                "row_key": str(index),
                "label": "CAPEX" if index == 0 else f"Row {index}",
                "concept_id": "secret",
                "sheet": "Input",
                "label_path": ["COSTS"],
                "axis_ids": ["a"],
                "disposition": "fact",
                "kind": "fact",
            }
            for index in range(1000)
        ],
        1000: [
            {
                "row_key": "tail",
                "label": "DSCR",
                "concept_id": "cov.dscr",
                "sheet": "Ratios",
                "label_path": [],
                "axis_ids": [],
                "disposition": "fact",
                "kind": "fact",
            },
            {"row_key": "blank", "label": "  ", "concept_id": "hidden"},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "q=" not in url
        offset = int(request.url.params["offset"])
        body = pages.get(offset)
        if body is None:
            return httpx.Response(500, json={"error": "unexpected", "url": url})
        return httpx.Response(200, json={"total": 1002, "rows": body})

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    rows = await parser.list_rows("job-1")
    assert rows[0]["label"] == "CAPEX"
    assert rows[-1]["row_key"] == "tail"
    assert all("concept_id" not in row for row in rows)
    assert len(rows) == 1001
    await parser.aclose()


@pytest.mark.asyncio
async def test_error_body_becomes_parser_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "selector_required"})

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ParserError) as caught:
        await parser.get_observations("job-1", row_key="")
    assert caught.value.status == 400
    assert caught.value.code == "selector_required"
    await parser.aclose()


@pytest.mark.asyncio
async def test_jobs_must_be_a_list() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"jobs": []})

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ParserError) as caught:
        await parser.list_jobs(status="succeeded")
    assert caught.value.code == "bad_jobs"
    await parser.aclose()


@pytest.mark.asyncio
async def test_head_does_not_send_a_cached_etag() -> None:
    script = _Script()
    parser = _client(script)
    await parser.get_axes("job-1")
    etag = await parser.head_catalog_etag("job-1")
    assert etag == '"book"'
    assert "if-none-match" not in {key.lower() for key in script.calls[-1].headers}
    document = await parser.get_context("job-1")
    assert document["meta"]["source_filename"] == "model.xlsx"
    assert str(script.calls[-1].url).endswith("/v1/context-jobs/job-1/context.json")
    assert "if-none-match" not in {key.lower() for key in script.calls[-1].headers}
    await parser.get_context("job-1")
    assert "if-none-match" not in {key.lower() for key in script.calls[-1].headers}
    assert not parser.remembers("/v1/context-jobs/job-1/context.json", [])
    await parser.aclose()


def _upload_client(recorded: list[httpx.Request], status: int = 202, body=None) -> ParserClient:
    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        if request.method == "POST":
            if status >= 400:
                return httpx.Response(status, json={"error": "file_too_large"})
            return httpx.Response(status, json=body or {"job_id": "abc", "status": "queued"})
        return httpx.Response(200, json={"job_id": "abc", "status": "running"})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ParserClient("http://parser", client=http)


@pytest.mark.asyncio
async def test_create_job_posts_the_file_as_multipart_field_file() -> None:
    recorded: list[httpx.Request] = []
    job = await _upload_client(recorded).create_job("book.xlsx", b"PK-bytes")
    assert job == {"job_id": "abc", "status": "queued"}
    request = recorded[0]
    assert (request.method, str(request.url)) == ("POST", "http://parser/v1/context-jobs")
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="file"; filename="book.xlsx"' in request.content
    assert b"PK-bytes" in request.content


@pytest.mark.asyncio
async def test_create_job_raises_the_parser_error_code_and_rejects_a_bad_body() -> None:
    with pytest.raises(ParserError) as refused:
        await _upload_client([], status=413).create_job("book.xlsx", b"x")
    assert (refused.value.status, refused.value.code) == (413, "file_too_large")
    with pytest.raises(ParserError) as bad:
        await _upload_client([], body={"status": "queued"}).create_job("book.xlsx", b"x")
    assert bad.value.code == "bad_job"


@pytest.mark.asyncio
async def test_get_job_reads_the_status_without_caching() -> None:
    recorded: list[httpx.Request] = []
    parser = _upload_client(recorded)
    assert (await parser.get_job("abc"))["status"] == "running"
    await parser.get_job("abc")
    assert [str(r.url) for r in recorded] == ["http://parser/v1/context-jobs/abc"] * 2
    assert all("if-none-match" not in r.headers for r in recorded)


@pytest.mark.asyncio
async def test_create_job_logs_the_name_size_status_and_job_id_but_no_bytes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="finance_context_agent.clients.parser")
    await _upload_client([]).create_job("book.xlsx", b"SECRET-BYTES")
    with pytest.raises(ParserError):
        await _upload_client([], status=413).create_job("book.xlsx", b"SECRET-BYTES")
    lines = [record.getMessage() for record in caplog.records]
    ok = "parser create_job name='book.xlsx' size=12 status=202 job_id=abc job_status=queued"
    assert ok in lines
    assert "parser create_job name='book.xlsx' size=12 status=413 code=file_too_large" in lines
    assert "SECRET-BYTES" not in caplog.text


@pytest.mark.asyncio
async def test_list_rows_uses_one_deadline_for_all_pages() -> None:
    offsets = []

    async def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        offsets.append(offset)
        if offset:
            await asyncio.Event().wait()
        return httpx.Response(200, json={
            "total": 1001,
            "rows": [{"row_key": str(i), "label": "row"} for i in range(1000)],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        parser = ParserClient("http://parser", client=client, timeout=0.1)
        with pytest.raises(ParserError, match="504 catalog_timeout"):
            await asyncio.wait_for(parser.list_rows("job"), 0.5)
    assert offsets == [0, 1000]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_tail", [True, False])
async def test_list_rows_never_returns_partial_catalog_with_known_total(has_tail: bool) -> None:
    offsets = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        offsets.append(offset)
        page = [{"row_key": str(offset), "label": "row"}] if not offset or has_tail else []
        return httpx.Response(200, json={"total": 2, "rows": page})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        parser = ParserClient("http://parser", client=client)
        if has_tail:
            assert [row["row_key"] for row in await parser.list_rows("job")] == ["0", "1"]
        else:
            with pytest.raises(ParserError, match="502 bad_catalog"):
                await parser.list_rows("job")
    assert offsets == [0, 1]


@pytest.mark.asyncio
async def test_traces_of_all_users_share_a_small_gate() -> None:
    """Трасса поднимает в парсере весь граф книги: пачка сразу съедает его память."""
    now = peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal now, peak
        now += 1
        peak = max(peak, now)
        await asyncio.sleep(0.01)
        now -= 1
        return httpx.Response(200, json={"nodes": []})

    parser = ParserClient(
        "http://parser", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await asyncio.gather(*(
        parser.trace(f"job-{n % 2}", f"S!A{n}", direction="precedents", keep=n % 3 == 0)
        for n in range(9)
    ))
    assert peak == 2
    await parser.aclose()
