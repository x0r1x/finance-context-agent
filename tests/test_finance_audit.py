import asyncio
from datetime import date

import pytest

from finance_context_agent.finance import audit, controls


class Parser:
    def __init__(self, data):
        self.data = data
        self.reads = 0
        self.calls = 0

    async def head_catalog_etag(self, job):
        return str(id(self))

    async def get_context(self, job):
        self.reads += 1
        rows = [
            dict(
                row_key=f"S|{i}|a",
                sheet="S",
                row=i,
                label=label,
                series=[dict(axis_id="S!r1", values=values)],
            )
            for i, (label, values) in enumerate(self.data.items(), 2)
        ]
        return dict(
            axes=[
                dict(
                    id="S!r1",
                    sheet="S",
                    header_row=1,
                    periods=[dict(col=i + 2, period_key=str(2020 + i)) for i in range(4)],
                )
            ],
            blocks=[dict(sheet="S", rows=rows)],
        )

    async def get_graph(self, job):
        self.calls += 1
        return {"links": []}


@pytest.fixture(autouse=True)
def clear_cache():
    audit._cache.clear()


async def test_shared_index_and_subset():
    parser = Parser({"Долг на конец периода": [2, 1, 0]})
    args = dict(parser=parser, llm=None, job_id="x", codes=["I17"], rows={"DEBT_EOP": "S|2|a"})
    a, b = await asyncio.gather(audit.check(**args), audit.check(**args))
    assert a == b
    assert parser.reads == parser.calls == 1
    assert a["checks"][0]["status"] == controls.OK
    assert a["checks"][0]["series"]["left"]["2022"]["value"] == 0
    assert a["observations"]


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ({}, "role_missing"),
        ({"CFADS": [5], "Обслуживание долга": [0], "DSCR": [1]}, "zero_base"),
        ({"CFADS": [5], "Обслуживание долга": [None, 2], "DSCR": [1]}, "no_common_periods"),
        ({"CFADS": [5], "Обслуживание долга": [-2], "DSCR": [2.5]}, None),
    ],
)
async def test_dscr(values, reason):
    result = await audit.check(
        parser=Parser(values),
        llm=None,
        job_id="x",
        codes="I15",
        rows=dict(
            zip(
                ("CFADS", "DEBT_SERVICE", "DSCR"),
                [f"S|{i + 2}|a" for i in range(len(values))],
                strict=False,
            )
        ),
    )
    (item,) = result["checks"]
    assert item["reason"] == reason
    if not reason:
        assert item["status"] == controls.OK


async def test_failure_is_local(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError()

    monkeypatch.setattr(controls, "_balance_control", fail)
    result = await audit.check(parser=Parser({}), llm=None, job_id="x", codes=["I01", "I05"])
    a, b = result["checks"]
    assert a["failed"] and not b["failed"]
    assert "I01" in result["report"]


@pytest.mark.parametrize(
    ("status", "reason"),
    [(404, "book_not_found"), (409, "book_not_ready"), (504, "parser_timeout")],
)
async def test_unavailable_catalog(status, reason):
    from finance_context_agent.clients.parser import ParserError

    class Unavailable(Parser):
        async def get_context(self, job):
            raise ParserError(status, "missing")

    result = await audit.check(parser=Unavailable({}), job_id="x", llm=None, codes="I01")
    assert result["checks"][0]["reason"] == reason
    assert result["errors"] == [dict(reason=reason, status=status)]


async def test_large_catalog_two_documents():
    parser = Parser({f"Статья {i}": [1] for i in range(2499)} | {"Выручка": [2, 3, 4, 5]})
    result = await audit.check(parser=parser, job_id="x", llm=None, codes="F01")
    assert parser.reads == parser.calls == 1
    assert len(result["checks"][0]["series"]["left"]) == 4


async def test_trace_distinguishes_unrecorded_and_confirmed_input():
    class Trace(Parser):
        async def get_graph(self, job):
            return dict(links=[dict(cell="S!B2", formula="SUM(B3:B4)")])

        async def trace(self, job, address, *, direction, depth, keep=True):
            from finance_context_agent.clients.parser import ParserError

            assert address == "S!B4"
            assert (direction, depth) == ("precedents", 1)
            if job == "missing":
                raise ParserError(501, "not_recorded")
            return {
                "nodes": [
                    dict(
                        sheet="S",
                        addr=address.split("!")[1],
                        node_type="input",
                        cached_value="1",
                        formula=None,
                    )
                ]
            }

    parser = Trace({"Выручка": [2], "Статья": [1], "Другая": [None, 3]})
    # После дочитывания итог за 2021 пуст при заполненном слагаемом - пропуск назван.
    for job, reason in [("missing", "cell_unknown"), ("recorded", "incomplete")]:
        result = await audit.check(
            parser=parser, llm=None, job_id=job, codes="I04", rows={"REVENUE": "S|2|a"}
        )
        assert result["checks"][0]["reason"] == reason


async def test_different_currencies():
    class Currency(Parser):
        async def get_context(self, job):
            context = await super().get_context(job)
            rows = context["blocks"][0]["rows"]
            rows[1]["hints"] = {"currency": "USD"}
            rows[2]["hints"] = {"currency": "RUB"}
            return context

    parser = Currency({"DSCR": [1], "CFADS": [5], "Обслуживание долга": [5]})
    result = await audit.check(
        parser=parser,
        llm=None,
        job_id="x",
        codes="I15",
        rows={"DSCR": "S|2|a", "CFADS": "S|3|a", "DEBT_SERVICE": "S|4|a"},
    )
    assert result["checks"][0]["reason"] == "currency"


def test_disputed_is_not_missing():
    from finance_context_agent.finance.roles import RoleMatch

    match = RoleMatch("DA", "S!Статья", 50, "LOW", rec={"vals": {}})
    result = controls.ControlResult("I07", "Амортизация", controls.NO_DATA)
    assert audit._reasons(result, {"DA": match}, ["DA"]) == "role_disputed"


@pytest.mark.parametrize(("annual", "status"), [(10, controls.OK), (11, controls.BROKEN)])
async def test_competing_axes(annual, status):
    class Mixed(Parser):
        async def get_context(self, job):
            return dict(
                axes=[
                    dict(id="year", sheet="S", periods=[dict(col=6, period_key="2024")]),
                    dict(
                        id="quarter",
                        sheet="S",
                        periods=[dict(col=q + 1, period_key=f"2024Q{q}") for q in range(1, 5)],
                    ),
                ],
                blocks=[
                    dict(
                        sheet="S",
                        rows=[
                            dict(
                                row_key="S|2|a",
                                row=2,
                                label="Выручка",
                                series=[
                                    dict(axis_id="year", values=[annual]),
                                    dict(axis_id="quarter", values=[1, 2, 3, 4]),
                                ],
                            )
                        ],
                    )
                ],
            )

    result = await audit.check(parser=Mixed({}), job_id="x", llm=None, codes="I16")
    (item,) = result["checks"]
    assert item["status"] == status
    assert len(next(iter(item["series"]["right"].values()))["cells"]) == 4


async def test_number_between_formulas_is_signal():
    class Replaced(Parser):
        async def get_graph(self, job):
            return dict(links=[dict(cell=f"S!{col}2", formula="1+1") for col in "BD"])

    result = await audit.check(
        parser=Replaced({"Выручка": [2, 2, 2]}), job_id="x", llm=None, codes="I18"
    )
    (item,) = result["checks"]
    assert item["status"] == controls.SIGNAL and "S!C2" in item["detail"]


async def test_disputed_only_one_call():
    from finance_context_agent.finance.roles import RoleMatch

    class LLM:
        calls = 0

        async def complete(self, *, messages):
            self.calls += 1
            assert "EBITDA" not in messages[1]["content"]
            return {"content": '{"DA":2,"CAPEX":"нет","EBITDA":1}'}

    llm = LLM()
    candidates = {
        "DA": [RoleMatch("DA", key, 40, "LOW") for key in ("S!a", "S!b")],
        "CAPEX": [RoleMatch("CAPEX", "S!c", 40, "LOW")],
        "EBITDA": [RoleMatch("EBITDA", "S!d", 100, "HIGH")],
    }
    choices = await audit._choices(llm, candidates, set(candidates))
    assert llm.calls == 1 and choices == {"DA": "S!b", "CAPEX": None}


async def test_two_large_documents_never_enter_http_cache():
    import httpx

    from finance_context_agent.clients.parser import ParserClient

    seen = []

    def reply(request):
        seen.append(request.url.path.split("/")[-1])
        return httpx.Response(
            200, json={"axes": [], "blocks": [], "links": []}, headers={"etag": "abc"}
        )

    client = ParserClient("http://test", httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    try:
        for i in range(5):
            await audit.check(parser=client, llm=None, job_id=str(i), codes="I01")
        assert seen == ["catalog", "context.json", "graph.json"] * 5
        assert not client._bodies
        assert [k[0] for k in audit._cache] == list("1234")
    finally:
        await client.aclose()


async def test_parallel_trace_limit():
    from finance_context_agent.finance.book import _parallel

    peak = active = 0

    async def read(_):
        nonlocal peak, active
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1

    await _parallel(read, range(40))
    assert peak == 8


@pytest.mark.parametrize(
    "a,b",
    [
        ([1, 2], [4, 2]),
        ([0, 0, 0], [1, 2, 3]),
        ([4, 4, 4], [1, 2, 3]),
        ([1, 2, 3], [7, 9, 11]),
        ([1, 2, 3], [0, 0, 0]),
    ],
)
def test_degenerate_matches_are_not_evidence(a, b):
    from finance_context_agent.finance.evidence import independent

    assert not independent(a, b)


@pytest.mark.parametrize("sign", [-1, 1])
async def test_alternate_keeps_broken_and_signed_gap(sign):
    from finance_context_agent.finance import evidence
    from finance_context_agent.finance.book import read_book

    book = await read_book(
        Parser(
            {
                "EBIT": [8, 11, 15],
                "EBITDA": [14, 17, 21],
                "EBITDA после корректировок": [10, 14, 17],
                "Амортизация": [2 * sign, 3 * sign, 2 * sign],
            }
        ),
        "x",
    )
    selected = audit._selected(book, {}, {})
    result = controls.ControlResult("I06", "test", controls.BROKEN, "исходная разница")
    series = {k: {} for k in ("left", "right", "gap", "ratio")}
    evidence.identity(book, selected, result, series)
    assert result.status == controls.BROKEN
    assert "исходная разница" in result.detail and "подобраны" in result.detail
    assert len(series["gap"]) == 3
    assert all(pt["value"] == 0 for pt in series["gap"].values())


async def test_iferror_cross_sheet_sum():
    from finance_context_agent.finance.book import read_book
    from finance_context_agent.finance.evidence import arithmetic

    book = await read_book(Parser({"Поток": [20], "Проценты": [-2], "Погашение": [-3]}), "x")
    refs = []
    assert arithmetic(book.model, "Другой", "=IFERROR('S'!B2/-SUM(S!B3:B4),0)", refs) == 4
    assert refs == ["S!B2", "S!B3", "S!B4"]
    with pytest.raises(ValueError):
        arithmetic(book.model, "S", "=UNSUPPORTED(B2)", [])


async def test_formula_tranches_without_total():
    class Loans(Parser):
        async def get_graph(self, job):
            return dict(
                links=[
                    dict(cell=f"S!{col}{i}", formula=f"{col}{i - 3}+{col}{i - 2}-{col}{i - 1}")
                    for i in (5, 9)
                    for col in "BCD"
                ]
            )

    data = {}
    for i in (1, 2):
        data.update(
            {
                f"Остаток кредита на начало {i}": [10, 8, 5],
                f"Привлечение {i}": [0, 0, 0],
                f"Погашение {i}": [2, 3, 5],
                f"Остаток кредита на конец {i}": [8, 5, 0],
            }
        )
    result = await audit.check(parser=Loans(data), llm=None, job_id="x", codes=["I09", "I17"])
    # Остаток по формуле из тех же строк - расчёт; последний остаток - факт из книги.
    assert [i["status"] for i in result["checks"]] == [controls.CALC, controls.OK]
    assert [len(i["series"]["left"]) for i in result["checks"]] == [6, 2]


async def test_period_limits_formula_and_candidate_pool():
    class Ratios(Parser):
        async def get_graph(self, job):
            return dict(
                links=[
                    dict(cell=f"S!{col}2", formula=f"IFERROR({col}3/-({col}4+{col}5),0)")
                    for col in "BCD"
                ]
            )

    parser = Ratios(
        {"DSCR": [2, 3, 4], "CFADS": [10, 15, 20], "Проценты": [-2] * 3, "Погашение": [-3] * 3}
    )
    result = await audit.check(parser=parser, llm=None, job_id="x", codes="I15", period="2021")
    item = result["checks"][0]
    assert set(item["series"]["ratio"]) == {"2021"}
    assert item["series"]["ratio"]["2021"]["value"] == 3
    assert set(item["cells"]) == {f"S!C{i}" for i in range(2, 6)}


async def test_search_budget_does_not_confirm_partial(monkeypatch, caplog):
    import logging

    from finance_context_agent.finance import evidence
    from finance_context_agent.finance.book import read_book

    book = await read_book(
        Parser({"EBIT": [8, 11, 15], "EBITDA": [10, 14, 17], "Амортизация": [2, 3, 2]}), "x"
    )
    result = controls.ControlResult("I06", "test", controls.PARTIAL)
    monkeypatch.setattr(evidence, "MAX_SETS", 0)
    with caplog.at_level(logging.INFO):
        evidence.identity(book, audit._selected(book, {}, {}), result, {})
    assert result.status == controls.PARTIAL
    assert "reason=search_budget" in caplog.text


async def test_two_distinct_solutions_remain_ambiguous():
    from dataclasses import replace

    from finance_context_agent.finance import evidence
    from finance_context_agent.finance.book import read_book

    book = await read_book(
        Parser({"EBIT": [8, 11, 15], "EBITDA": [10, 14, 17], "Амортизация": [2, 3, 2]}), "x"
    )
    for role, values in (("DA", [1, 5, 4]), ("EBITDA", [9, 16, 19])):
        m = book.pool[role][0]
        vals = {p: (v, "A1", v) for p, v in zip(controls._vals(m.rec), values, strict=True)}
        book.pool[role].append(replace(m, key=m.key + " 2", rec=dict(m.rec, vals=vals)))
    result = controls.ControlResult("I06", "test", controls.PARTIAL)
    evidence.identity(book, audit._selected(book, {}, {}), result, {"gap": {}})
    assert result.status == controls.PARTIAL
    assert "неоднозначен" in result.detail


async def test_stale_pending_task_of_another_loop_is_not_awaited():
    parser = Parser({"Долг на конец периода": [2, 1, 0]})
    key = "job", await parser.head_catalog_etag("job"), date(2026, 1, 1)
    other = asyncio.new_event_loop()
    # Цикл остановлен, не доиграв задачу: так бывает после asyncio.run с отменой.
    work = asyncio.sleep(0)
    stale = audit._PENDING[key] = other.create_task(work)
    try:
        assert await audit._book(parser, "job", date(2026, 1, 1))
    finally:
        audit._PENDING.pop(key, None)
        stale._log_destroy_pending = False
        other.close()
        work.close()


async def test_task_cancelled_before_start_does_not_stick():
    parser = Parser({"Долг на конец периода": [2, 1, 0]})
    day = date(2026, 1, 1)
    first = asyncio.ensure_future(audit._book(parser, "job", day))
    while not audit._PENDING:
        await asyncio.sleep(0)
    next(iter(audit._PENDING.values())).cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not audit._PENDING
    assert await audit._book(parser, "job", day)


async def test_cancelling_the_first_waiter_leaves_the_book_to_the_second():
    parser = Parser({"Долг на конец периода": [2, 1, 0]})
    day = date(2026, 1, 1)
    first = asyncio.ensure_future(audit._book(parser, "job", day))
    second = asyncio.ensure_future(audit._book(parser, "job", day))
    while not audit._PENDING:
        await asyncio.sleep(0)
    first.cancel()
    assert await second
    assert not audit._PENDING
