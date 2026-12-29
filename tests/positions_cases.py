"""Generated inputs for the positional reader, independent of real FCB storage."""

import hashlib
from contextlib import asynccontextmanager

import httpx

from finance_context_agent.agent.positions.reading import Route
from finance_context_agent.agent.positions.schema import RowQuery
from finance_context_agent.agent.positions.transport import PinnedPositions

ROUTE = Route(
    client="c", user_id="u", thread="t", branch="main", publisher="builder", session="s",
    book_id="book", job_id="a" * 64, source_sha256="b" * 64, expires_at=200,
)
QUERY = RowQuery(row_key="Реестр | Оплата + НДС", period_id="2031")
UNITS = {"test-v2": frozenset({("currency", "EUR"), ("currency", "USD"), ("physical", "kg")})}
PIN = {"FCB-Publication": "edition-one"}


def confirmed(value, *refs):
    return {"state": "confirmed", "value": value, "refs": list(refs), "reason": None}


def absent(state="unknown"):
    return {"state": state, "value": None, "refs": [], "reason": "unavailable"}


def position(index=0, code="USD", raw="8.50"):
    def proof(key, kind, address, text):
        return dict(id=key, kind=kind, sheet="Реестр", cell=address, range=None,
                    text=text, rule="rule-a")

    cell = f"D{index + 9}"
    binding = dict(
        binding_id=f"bind_{index}", owner_id=confirmed("owner", "label"),
        series_id=confirmed("payments", "label"), row_key=confirmed(QUERY.row_key, "label"),
        axis_id=confirmed("axis", "year"), slot=confirmed(index, "year"),
        period_id=confirmed(QUERY.period_id, "year"), header_refs=["label", "year"],
        role=absent(), scenario=absent(), perimeter=absent(), basis=absent(),
        concept=absent(), time=absent(),
        measure=dict(
            kind=confirmed("money", "unit"),
            numerator=confirmed(dict(family="currency", code=code), "unit"),
            denominator={**absent("not_applicable"), "refs": ["unit"]},
            storage_multiplier=confirmed("1", "unit"),
            display_divisor=confirmed("1", "format"), base=confirmed(raw, "source", "unit"),
        ),
    )
    return dict(
        position_id=f"id-{index}", sheet="Реестр", cell=cell,
        hidden=dict(sheet=False, row=bool(index % 2), column=False),
        source=dict(origin="literal", type="number", raw=raw, formula=None,
                    cache="cached", reason=None),
        evidence=[
            proof("source", "cell", cell, raw),
            proof("label", "label", "D3", "Оплата с НДС"),
            proof("year", "period", f"B{index + 9}", "2031"),
            proof("unit", "unit", f"C{index + 9}", f"Units: {code}"),
            proof("format", "format", cell, "General"),
        ],
        primary=confirmed(binding["binding_id"], "label", "year"),
        bindings=[binding], matched=[binding["binding_id"]],
    )


def document(points, query=QUERY, *, offset=0, limit=48):
    members = "".join(
        p["position_id"] + ":" + ",".join(sorted(p["matched"])) + "\n" for p in points
    )
    total = len(points)
    return dict(
        schema_version="positions-1",
        publication=dict(publication_id=PIN["FCB-Publication"], job_id=ROUTE.job_id,
                         source_sha256=ROUTE.source_sha256, producer_version="test-v2"),
        selection=query.model_dump(),
        coverage=dict(scope="row" if isinstance(query, RowQuery) else "position",
                      state="complete", exclusions=[]),
        page=dict(offset=offset, limit=limit, total=total,
                  next_offset=offset + limit if offset + limit < total else None,
                  members_sha256=hashlib.sha256(members.encode()).hexdigest()),
        positions=points[offset:offset + limit],
    )


class Store:
    def __init__(self):
        self.pin = None
        self.revoked = False
        self.clock = 100
        self.reserved = False

    @asynccontextmanager
    async def reserve(self, route, parent):
        assert not self.reserved
        self.reserved = True
        try:
            yield
        finally:
            self.reserved = False

    async def commit(self, assignment, parent):
        assert self.reserved
        if self.pin is not None or parent != 0:
            return False
        self.pin = assignment
        return True

    async def bind_producer(self, expected, bound):
        assert expected.producer_version is None and bound.producer_version
        assert bound.model_copy(update={"producer_version": None}) == expected
        if self.revoked or self.clock >= expected.route.expires_at:
            return False
        if self.pin not in (expected, bound):
            return False
        self.pin = bound
        return True

    async def allowed(self, route, assignment):
        return not self.revoked and (assignment is None or self.pin == assignment)


@asynccontextmanager
async def opened(handler, store=None, route=ROUTE):
    store = store or Store()

    async def dispatch(request):
        assert request.url.path.startswith(f"/v1/context-jobs/{route.job_id}/")
        if request.method == "HEAD":
            assert request.url.path.endswith("/catalog")
            assert store.reserved and store.pin is None
            assert "If-None-Match" not in request.headers
            assert "FCB-Publication" not in request.headers
            return httpx.Response(200, headers=PIN)
        assert request.method == "GET" and request.url.path.endswith("/positions")
        assert store.pin is not None and not store.reserved
        assert request.headers["FCB-Publication"] == PIN["FCB-Publication"]
        assert request.url.params["schema_version"] == "positions-1"
        return await handler(request)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(dispatch),
        headers={"If-None-Match": '"inherited"', "FCB-Publication": "default"},
    ) as client:
        yield await PinnedPositions.open(client, store, route, parent=0, now=lambda: store.clock)
