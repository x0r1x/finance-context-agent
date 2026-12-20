"""Full-catalogue selection and bounded, versioned reuse at the HTTP boundary."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.v2.tools.catalog_cache import catalog_turn
from tests.test_v2_data import point, tool

RU = "EBITDA без субсидий"
EN = "EBITDA excluding subsidies"


def row(key, title, sheet, **extra):
    return dict(row_key=key, label=title, sheet=sheet, axis_ids=[key], **extra)


class Pages:
    def __init__(self, label=RU):
        self.rows = [
            row("first", label, "A"),
            row("other", "EBITDA с субсидиями", "B", label_path=["Блок №7"]),
            row("last", label, "Я"),
        ]
        self.roles = {"first": "plant", "other": "group", "last": "group"}
        self.tags = {"summary": "S1", "catalog": "C1"}
        self.fault = None
        self.calls = Counter()

    def __call__(self, request):
        name = request.url.path.split("/")[-1]
        params = request.url.params
        tag = self.tags.get(name, "obs")
        self.calls[name if name != "catalog" or "offset" in params else "axes"] += 1
        if name == "summary":
            body = {"sheets": [r["sheet"] for r in self.rows]}
        elif name == "catalog":
            offset = int(params.get("offset", 0))
            axes = [
                dict(id=r["row_key"], sheet=r["sheet"], periods=[dict(period_key="2025")])
                for r in self.rows
            ]
            body = dict(
                axes=axes, offset=offset, total=len(self.rows), rows=self.rows[offset : offset + 1]
            )
            if offset and self.fault == "etag":
                tag = "different"
            if offset and self.fault == "offset":
                body["offset"] = 0
            if offset and self.fault == "empty":
                body["rows"] = []
            if self.fault == "no_total":
                body.pop("total")
            if self.fault == "short":
                body.update(total=1, truncated=True)
        else:
            assert name == "observations"
            key = params["row_key"]
            r = next(r for r in self.rows if r["row_key"] == key)
            obs = point("2025", value="81") | {
                "source": {"sheet": r["sheet"], "cell": "M93" if key == "last" else "H43"},
                "label": r["label"],
                "row_key": key,
                "timeline": {"axis_id": key},
                "perimeter": self.roles[key],
            }
            if self.fault == "other_axis" and key == "first":
                obs["timeline"]["axis_id"] = "last"
            body = dict(observations=[obs], truncated=self.fault == "truncated")
        return httpx.Response(200, json=body, headers={"ETag": tag})


@asynccontextmanager
async def session(pages, question):
    async with httpx.AsyncClient(transport=httpx.MockTransport(pages)) as client:
        yield SimpleNamespace(
            parser=ParserClient("http://synthetic", client=client),
            registry=SimpleNamespace(jobs=AsyncMock(return_value=["book"])),
            client="local",
            user_id="me",
            job_id="book",
            thread_id="chat",
            turn_id="turn",
            state={},
            question=question,
        )


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("label, suffix", [(RU, "по группе"), (EN, "for the group")])
async def test_confirmed_source_not_first_or_highest_value(reverse, label, suffix):
    pages = Pages(label)
    if reverse:
        pages.rows.reverse()
    question = f"{label} {suffix}"
    async with session(pages, question) as ctx:
        with catalog_turn():
            found = await tool(ctx, "find_rows", query=question, alternatives=["EBITDA"], limit=1)
            assert found["status"] == "ok" and found["data"]["truncated"]
            (selected,) = found["data"]["rows"]
            assert selected["sheet"] == "Я" and selected["selectable"]
            assert not found["facts"] and "M93" not in str(found)
            out = await tool(ctx, "read_series", row_ref=selected["ref"], periods=["2025"])
            assert out["status"] == "ok"
            (source,) = out["facts"][0]["citations"]
            assert (source["cell"], source["label"], source["value"]) == ("M93", label, "81")
            assert pages.calls == {"catalog": 3, "axes": 4, "summary": 4, "observations": 3}
            ctx.question = "А по заводу?"
            ref = out["data"]["observations"][0]["ref"]
            reused = await tool(ctx, "compute", operation="minimum", refs=[ref])
            assert not reused["facts"]


@pytest.mark.parametrize("fault", ["empty", "no_total", "short", "offset", "etag"])
async def test_partial_publication_never_grants_or_caches_a_choice(fault):
    pages = Pages()
    pages.fault = fault
    async with session(pages, RU) as ctx:
        with catalog_turn():
            bad = await tool(ctx, "find_rows", query=RU)
            assert bad["status"] == "unavailable" and not ctx.state
            pages.fault = None
            found = await tool(ctx, "find_rows", query=RU, limit=1)
            assert found["status"] == "ambiguous" and found["data"]["total"] == 2
            assert not found["data"]["rows"][0]["selectable"]


@pytest.mark.parametrize("fault", ["truncated", "other_axis", "unknown", "tie", "negated"])
async def test_no_choice_by_title_value_or_incomplete_witness(fault):
    pages = Pages()
    pages.rows[-1]["sheet"] = "Группа"
    pages.fault = fault
    if fault in {"unknown", "tie"}:
        pages.roles["first"] = None if fault == "unknown" else "group"
    question = RU + (" не по группе" if fault == "negated" else " по группе")
    async with session(pages, question) as ctx:
        result = await tool(ctx, "find_rows", query=RU, limit=1)
        assert result["status"] == "ambiguous" and not result["data"]["rows"][0]["selectable"]


@pytest.mark.parametrize("query", ["EBITDA", "Блок №7", "other", "EBITDA с субсидиями"])
async def test_weak_or_opposite_match_never_selectable(query):
    pages = Pages()
    pages.rows = [pages.rows[1]]
    async with session(pages, RU) as ctx:
        found = await tool(ctx, "find_rows", query=query)
        assert found["status"] == "ambiguous"
        (candidate,) = found["data"]["rows"]
        assert not candidate["selectable"]
        rejected = await tool(ctx, "read_series", row_ref=candidate["ref"], periods=["2025"])
        assert not rejected["facts"]
        rejected = await tool(
            ctx,
            "read_table",
            rows=[dict(sheet="B", label=pages.rows[0]["label"])],
            periods=["2025"],
        )
        assert not rejected["facts"] and not pages.calls["observations"]


async def test_cache_is_scoped_to_authorization_turn_and_snapshot():
    pages = Pages()
    pages.rows = [pages.rows[-1]]
    async with session(pages, RU) as ctx:

        async def lookup():
            return await tool(ctx, "find_rows", query=RU)

        with catalog_turn():
            await asyncio.gather(lookup(), lookup())
            assert pages.calls["catalog"] == 1
            ctx.registry.jobs.return_value = []
            assert (await lookup())["status"] == "unavailable"
            ctx.registry.jobs.return_value = ["book"]
            for field in ["client", "user_id", "thread_id", "turn_id"]:
                ctx.state = {}
                setattr(ctx, field, "new")
                assert (await lookup())["status"] == "ok"
            for field in ["summary", "catalog"]:
                pages.tags[field] += "2"
                assert (await lookup())["status"] == "unavailable"
                ctx.state = {}
                assert (await lookup())["status"] == "ok"
            assert pages.calls["catalog"] == 7
        with catalog_turn():
            assert (await lookup())["status"] == "ok"
        assert pages.calls["catalog"] == 8


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("structured", [False, True])
async def test_graph_does_not_guess_one_of_two_sources_even_via_table(named, reverse, structured):
    pages = Pages()
    if reverse:
        pages.rows.reverse()
    question = RU + (" на листе «Я»" if named else "")
    async with session(pages, question) as ctx:
        ctx.task = {"question": question, "turn": "t"}
        options = {"task": [dict(quote=question, label=RU)]} if structured else {}
        result = await tool(ctx, "find_rows", query=RU, sheet="Я", **options)
        assert result["data"]["rows"][0]["selectable"] is named
        result = await tool(
            ctx, "read_table", rows=[dict(label=RU, sheet="Я")], periods=["2025"], **options
        )
        assert bool(result["facts"]) is named
        assert pages.calls["observations"] == int(named)


@pytest.mark.parametrize(
    "question,label,valid",
    [
        ("Покажи динамику EBITDA с 2024 по 2025 год", RU, True),
        ("Покажи EBITDA без первых двух лет", "EBITDA с субсидиями", True),
        ("Show margin without the first forecast year", "Margin including tax", True),
        ("Денежный поток без учёта НДС за 2025", "Денежный поток без учета НДС", True),
        ("Покажи EBITDA без субсидий", "EBITDA без амортизации", False),
        ("Покажи EBITDA без субсидий", "EBITDA", False),
        ("Покажи EBITDA с субсидиями", "EBITDA", False),
        ("Show EBITDA excluding subsidies", "EBITDA excluding rent", False),
        ("Show margin including operating tax", "Margin including operating leases", False),
        ("Денежный поток без учёта НДС", "Денежный поток без учёта налога на прибыль", False),
    ],
)
async def test_calendar_and_signed_component_are_distinct(question, label, valid):
    pages = Pages()
    pages.rows = [row("last", label, "Данные")]
    async with session(pages, question) as ctx:
        ctx.task = {"question": question, "turn": "t"}
        found = await tool(ctx, "find_rows", query=label)
        assert found["data"]["rows"][0]["selectable"] is valid
        table = await tool(
            ctx, "read_table", rows=[dict(label=label, sheet="Данные")], periods=["2025"]
        )
        assert bool(table["facts"]) is valid
        if valid:
            (source,) = table["facts"][0]["citations"]
            assert (source["cell"], source["label"]) == ("M93", label)
        else:
            assert not pages.calls["observations"]


async def test_alternative_cannot_remove_explicit_exclusion():
    pages = Pages()
    pages.rows = [row("last", "Cash flow", "A")]
    async with session(pages, "Cash flow excluding taxes") as ctx:
        found = await tool(ctx, "find_rows", query=ctx.question, alternatives=["Cash flow"])
        assert found["status"] == "ambiguous"
        assert not found["data"]["rows"][0]["selectable"]


async def test_perimeter_probe_cannot_read_a_forbidden_period():
    pages = Pages()
    async with session(pages, RU + " по группе, не используй 2025") as ctx:
        found = await tool(ctx, "find_rows", query=RU)
        assert found["status"] == "ambiguous" and not pages.calls["observations"]


async def test_show_both_sections_without_silently_picking_one():
    pages = Pages()
    sections = ["Текущие обязательства", "Долгосрочные обязательства"]
    pages.rows = [
        row(key, "Займы", "Отчёт", label_path=[section])
        for section, key in zip(sections, ["first", "last"], strict=True)
    ]
    requests = [dict(sheet="Отчёт", label="Займы", section=s) for s in sections]
    async with session(pages, "Покажи займы за 2025") as ctx:
        ctx.task = {"question": ctx.question, "turn": "t"}
        single = await tool(ctx, "read_table", rows=requests[:1], periods=["2025"])
        assert single["status"] == "ambiguous" and not single["facts"]
        both = await tool(ctx, "read_table", rows=requests, periods=["2025"])
        assert both["status"] == "ok"
        assert [f["citations"][0]["label_path"] for f in both["facts"]] == [[s] for s in sections]
        ctx.question = "Покажи займы в разделе «Текущие обязательства»"
        ctx.task = {"question": ctx.question, "turn": "next"}
        one = await tool(ctx, "read_table", rows=requests[:1], periods=["2025"])
        assert [f["citations"][0]["cell"] for f in one["facts"]] == ["H43"]
