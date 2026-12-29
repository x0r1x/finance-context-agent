import asyncio

import httpx
import pytest

from finance_context_agent.clients.parser import ParserClient, ParserError

_PATH = "/v1/context-jobs/job/observations"
_SOURCE = {"sheet": "Plan", "cell": "F8"}
_A = {"observations": [{
    "source": _SOURCE, "value": "42",
    "unit": {"kind": "money", "currency": "USD", "scale": "unit"},
}]}
_B = {"observations": [{
    "source": _SOURCE, "value": "42",
    "unit": {"kind": "ratio", "currency": None, "scale": None},
}]}
_EA, _EB = '"a"', '"b"'


@pytest.mark.parametrize("public", [False, True], ids=["pair", "observations"])
@pytest.mark.parametrize(
    ("shared", "delivery"),
    [(True, (200, 304)), (True, (304, 200)), (False, (200, 304))],
    ids=["late-304", "late-200", "separate-clients"],
)
async def test_conditional_get_keeps_its_own_snapshot(shared, delivery, public):
    ready = {code: asyncio.Event() for code in (304, 200)}
    deliver = {code: asyncio.Event() for code in (304, 200)}
    calls = []
    responses = iter([
        httpx.Response(200, json=_A, headers={"etag": _EA}),
        httpx.Response(304, headers={"etag": _EA}),
        httpx.Response(200, json=_B, headers={"etag": _EB}),
        httpx.Response(304, headers={"etag": _EB}),
    ])

    async def handler(request):
        calls.append(request)
        response = next(responses)
        if len(calls) in (2, 3):
            ready[response.status_code].set()
            await deliver[response.status_code].wait()
        return response

    async def read(client):
        if public:
            return await client.get_observations("job", row_key="Plan|8")
        return await client._get(_PATH, [("row_key", "Plan|8")])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        reader = ParserClient("http://parser", client=http)
        writer = reader if shared else ParserClient("http://parser", client=http)
        expected_a = _A if public else (_A, _EA)
        expected_b = _B if public else (_B, _EB)
        assert await read(reader) == expected_a
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            old = group.create_task(read(reader))
            await ready[304].wait()
            new = group.create_task(read(writer))
            await ready[200].wait()
            for status in delivery:
                deliver[status].set()
                await (new if status == 200 else old)
        assert old.result() == expected_a
        assert new.result() == expected_b
        assert await read(writer) == expected_b
    assert len({req.url for req in calls}) == 1
    assert [req.headers.get("if-none-match") for req in calls] == [
        None, _EA, _EA if shared else None, _EB,
    ]


async def test_pages_and_filters_revalidate_only_their_own_representation():
    first = [("q", "Debt"), ("offset", "0")]
    second = [("q", "Debt"), ("offset", "1")]
    other = [("q", "Tax"), ("offset", "0")]
    steps = [
        (first, None, 200, "Debt A", _EA),
        (second, None, 200, "Debt tail", _EA),
        (other, None, 200, "Tax", _EB),
        (first, _EA, 304, "Debt A", _EA),
        (first, _EA, 200, "Debt B", _EB),
        (second, _EA, 304, "Debt tail", _EA),
        (other, _EB, 304, "Tax", _EB),
        (first, _EB, 304, "Debt B", _EB),
    ]

    replies = iter(steps)

    def handler(request):
        params, condition, status, label, etag = next(replies)
        assert request.url.params.multi_items() == params
        assert request.headers.get("if-none-match") == condition
        body = {"rows": [{"label": label}]} if status == 200 else None
        return httpx.Response(status, headers={"etag": etag}, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ParserClient("http://parser", client=http)
        for params, _, _, label, etag in steps:
            body = {"rows": [{"label": label}]}
            assert await client._get("/v1/context-jobs/job/catalog", params) == (body, etag)


async def test_replacement_without_etag_discards_previous_validator():
    conditions = []
    replies = iter([
        httpx.Response(200, json=_A, headers={"etag": _EA}),
        httpx.Response(200, json=_B),
        httpx.Response(200, json=_B, headers={"etag": _EB}),
        httpx.Response(304),
    ])

    def handler(request):
        conditions.append(request.headers.get("if-none-match"))
        return next(replies)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ParserClient("http://parser", client=http)
        assert await client._get(_PATH, []) == (_A, _EA)
        assert await client._get(_PATH, []) == (_B, "")
        assert await client._get(_PATH, []) == (_B, _EB)
        assert await client._get(_PATH, []) == (_B, _EB)
    assert conditions == [None, _EA, None, _EB]


@pytest.mark.parametrize(
    ("warm", "status", "headers", "error"),
    [
        (None, 304, {}, "502 bad_not_modified"),
        ({}, 304, {}, "502 bad_not_modified"),
        ({"etag": _EA}, 304, {"etag": _EB}, "502 bad_not_modified"),
        ({"etag": _EA}, 403, {}, "403 parser_error"),
    ],
)
async def test_unconfirmed_response_never_serves_or_retries(warm, status, headers, error):
    conditions = []

    def handler(request):
        conditions.append(request.headers.get("if-none-match"))
        if warm is not None and len(conditions) == 1:
            return httpx.Response(200, json=_A, headers=warm)
        return httpx.Response(status, headers=headers)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ParserClient("http://parser", client=http)
        if warm is not None:
            assert await client.get_observations("job", row_key="x") == _A
        with pytest.raises(ParserError, match=error):
            await client.get_observations("job", row_key="x")
    assert conditions == ([None] if warm is None else [None, warm.get("etag")])


async def test_304_must_match_the_condition_actually_sent():
    async def replace_condition(request):
        if "if-none-match" in request.headers:
            request.headers["if-none-match"] = _EB

    def handler(request):
        if "if-none-match" not in request.headers:
            return httpx.Response(200, json=_A, headers={"etag": _EA})
        assert request.headers["if-none-match"] == _EB
        return httpx.Response(304)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), event_hooks={"request": [replace_condition]}
    ) as http:
        client = ParserClient("http://parser", client=http)
        assert await client._get(_PATH, []) == (_A, _EA)
        with pytest.raises(ParserError, match="502 bad_not_modified"):
            await client._get(_PATH, [])
