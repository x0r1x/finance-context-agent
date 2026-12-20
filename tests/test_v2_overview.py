"""S01 through the real FCA slice client using the FCB summary-2/catalog-2 shapes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.v2.runtime import canonical
from finance_context_agent.v2.tools.data import execute_data


def row(sheet, label, key, axis, currency="RUB"):
    return dict(
        row_key=key,
        sheet=sheet,
        label=label,
        label_path=["Выручка"],
        kind="value",
        axis_ids=[axis],
        hints={"unit": "money", "scale": "m", "currency": currency},
    )


def axis(sheet, key, years, flags):
    return {
        "sheet": sheet,
        "id": key,
        "grain": "year",
        "periods": [
            dict(period_key=str(y), flags=f, start_date=f"{y}-01-01", end_date=f"{y}-12-31")
            for y, f in zip(years, flags, strict=True)
        ],
    }


async def overview(summary, rows, axes, *, sheet=None, wrong_sheet=False, changed=False):
    probes = []

    def handler(request):
        path = request.url.path
        tag = "A"
        if path.endswith("/summary"):
            body = summary
            tag = "B" if probes and changed else "A"
        elif path.endswith("/catalog"):
            # Deliberately return short pages, including a competing scale on the last.
            offset = int(request.url.params.get("offset", 0))
            body = dict(total=len(rows), rows=rows[offset : offset + 1], axes=axes)
        else:
            assert path.endswith("/observations") and request.url.params["limit"] == "1"
            key = request.url.params["row_key"]
            probes.append(key)
            candidate = next(r for r in rows if r["row_key"] == key)
            source = dict(sheet="other" if wrong_sheet else candidate["sheet"], cell="N19")
            obs = dict(
                row_key=key,
                label=candidate["label"],
                period_id="2027",
                value="82345123",
                value_status="cached",
                formula={"text": "=secret"},
                source=source,
                timeline={"axis_id": candidate["axis_ids"][0]},
            )
            body = dict(truncated=True, observations=[obs])
        return httpx.Response(200, json=body, headers={"ETag": tag})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ctx = SimpleNamespace(
            registry=SimpleNamespace(jobs=AsyncMock(return_value=["job"])),
            client="local",
            user_id="1",
            job_id="job",
            state={},
            thread_id="thread",
            parser=ParserClient("http://fcb", client=client),
        )
        result = await execute_data("book_overview", {"sheet": sheet}, ctx)
    assert len(probes) <= 6
    assert "82345123" not in str(result) and "=secret" not in str(result)
    return result


async def test_s01_file_catalog_observations_and_two_distinct_horizons():
    names = ["Титульный", "План", "Stress"]
    rows = [
        row("План", "Продажи", "a", "fy"),
        row("Stress", "Revenue", "b", "late"),
        row("План", "Экспорт", "c", "fy", "USD"),
    ]
    axes = [
        axis(
            "План",
            "fy",
            range(2024, 2030),
            [{"Факт": True, "Прогноз": False}] + [{"Прогноз": True, "База": True}] * 5,
        ),
        axis("Stress", "late", [2029, 2027], [{"Stress": True}] * 2),
        axis("Stress", "fy", [1990], [{"Actual": True}]),
    ]
    result = await overview({"sheets": names}, rows, axes)
    assert result["status"] == "ok"
    data = result["data"]
    assert data["file_sheets"] == names and data["file_sheet_count"] == 3
    assert data["sheets"] == names[1:] and data["catalog_sheet_count"] == 2
    assert [w["sheet"] for w in data["observation_sample"]] == names[1:]
    assert [h["currency"] for h in data["sections"][0]["hints"]] == ["RUB", "USD"]
    base, stress = data["axes"]
    assert [(s["flags"], s["first"], s["last"]) for s in base["spans"]] == [
        (["Факт"], "2024", "2024"),
        (["База", "Прогноз"], "2025", "2029"),
    ]
    assert stress["spans"][0]["first_dates"] == ["2029-01-01", "2029-12-31"]
    assert stress["spans"][0]["last"] == "2027" and stress["spans"][0]["count"] == 2
    assert "1990" not in str(result)
    assert not result["state"]["data_v2"]["obs"]
    assert {f["citations"][0]["source_type"] for f in result["facts"]} == {
        "FCB/summary",
        "FCB/catalog",
        "FCB/observations",
    }
    assert "Прогноз" in str(result["facts"]) and "2029" in str(result["facts"])
    blank = await overview({"sheets": names}, rows, axes, sheet="Титульный")
    assert blank["data"]["file_sheets"] == ["Титульный"]
    assert not blank["data"]["sections"] and not blank["data"]["observation_sample"]


async def test_no_file_inventory_or_inferred_phase_and_no_foreign_witness():
    rows = [row("Прогноз", "Отгрузка", "a", "t")]
    axes = [axis("Прогноз", "t", [2027], [{}])]
    result = await overview({}, rows, axes, wrong_sheet=True)
    data = result["data"]
    assert result["status"] == "partial"
    assert data["file_sheet_count"] is None and data["file_sheets"] is None
    assert data["axes"][0]["spans"][0]["flags"] == []
    assert not data["observation_sample"]
    assert "Состав файла неизвестен" in str(result["missing"])
    changed = await overview({"sheets": ["Прогноз"]}, rows, axes, changed=True)
    assert changed["status"] == "unavailable" and not changed["facts"]


async def test_partial_sample_can_be_narrowed_and_keeps_axis_conflicts():
    names = [f"Report {i}" for i in range(42)]
    rows = [row(n, "Revenue", n, "fy") for n in names]
    axes = [axis(n, "fy", [2027], [{"Actual": True, "Forecast": True}]) for n in names]
    result = await overview({"sheets": names}, rows, axes)
    data = result["data"]
    assert result["status"] == "partial"
    assert data["file_sheet_count"] == data["total_sections"] == data["total_axes"] == 42
    assert len(data["file_sheets"]) == 40 and len(data["observation_sample"]) == 6
    assert len(data["sections"]) < 42
    assert len(canonical([data, [f["text"] for f in result["facts"]]])) < 15000
    detail = await overview({"sheets": names}, rows, axes, sheet=names[-1])
    assert detail["data"]["sheets"] == [names[-1]]
    assert detail["data"]["axes"][0]["spans"][0]["flags"] == ["Actual", "Forecast"]


async def test_no_axis_from_same_id_on_another_sheet_or_fallback_calendar():
    names = ["Forecast", "Actual"]
    rows = [row("Forecast", "Sales", "p", "shared")]
    axes = [axis("Actual", "shared", [1990], [{"Actual": True}])]
    result = await overview({"sheets": names}, rows, axes, sheet="Forecast")
    assert result["status"] == "partial"
    assert not result["data"]["axes"] and "1990" not in str(result)
    assert "шкала периодов" in str(result["missing"])
    conflict = await overview({"sheets": ["Actual"]}, rows, axes)
    assert conflict["data"]["file_sheet_count"] is None
    assert "расходятся" in str(conflict["missing"])
