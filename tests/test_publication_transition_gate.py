"""A scenario label is never a substitute for the registry route or a parent receipt."""

from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest

from finance_context_agent.agent.domain import Navigate, Open, Reply
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.positions.transport import PinnedPositions
from tests.agent_cases import command
from tests.test_position_gate import catalogue, point, proposal, save, scenario


@asynccontextmanager
async def edition(revision, value):
    async with scenario([point(0, "G12", value)]) as (service, gate):
        release = f"budget-{revision}"
        pin = gate.reader.assignment.model_copy(update={
            "revision": revision, "publication_id": release,
        })
        service.store.pin = pin

        async def send(request):
            assert request.headers["FCB-Publication"] == release
            body = (await service.answer(request)).json()
            body["publication"]["publication_id"] = release
            return httpx.Response(200, headers={"FCB-Publication": release}, json=body)

        async with httpx.AsyncClient(
            base_url="https://example.invalid", transport=httpx.MockTransport(send),
        ) as http:
            reader = PinnedPositions(http, service.store, pin, now=lambda: 100)
            rows = (await reader.read(gate.readings[0].selection),)
            current = replace(gate, reader=reader, readings=rows)
            book, journal = catalogue(current, "id-0")
            yield current, book, journal


def open_intent(journal, publication, name):
    return command(journal.restore(), name, Open(publication=publication, branch=name))


@pytest.mark.parametrize("name", ["Уточнённая оценка", "Later forecast"])
async def test_renamed_successor_verifies_and_replays_but_foreign_parent_does_not(name):
    async with edition(1, "38") as (first, old, journal), edition(2, "112") as (
        gate, book, fresh,
    ):
        pin = first.reader.assignment
        pins = {old.publication: pin}
        intent = open_intent(journal, book.publication, name)
        journal = journal.append(fresh.turns[0].model_copy(update={"request": intent}))
        request, report = proposal(book, journal)
        checked = await gate.verify(report, journal=journal, book=book, pins=pins)
        assert checked.accepted and checked.position_proof.assignment == gate.reader.assignment
        saved = save(journal, request, checked)
        assert checked == await gate.verify(
            checked, journal=saved, book=book, replay=True, pins=pins,
        )
        for change in (
            {"route": pin.route.model_copy(update={"thread": "foreign"})},
            {"endpoint_sha256": "c" * 64},
            {"publication_id": "other"},
            {"revision": 2},
        ):
            other = {old.publication: pin.model_copy(update=change)}
            with pytest.raises(ValueError):
                await gate.verify(report, journal=journal, book=book, pins=other)
            with pytest.raises(ValueError):
                await gate.verify(checked, journal=saved, book=book, replay=True, pins=other)
        with pytest.raises(ValueError, match="registry parent"):
            await gate.verify(report, journal=journal, book=book)
        orphan = open_intent(Journal(), book.publication, name)
        with pytest.raises(ValueError, match="original branch"):
            gate.check_opening(orphan, Journal().restore(), Journal(), pins)


async def test_gap_needs_exact_cancellation_and_visit_cannot_revive_superseded_parent():
    async with (
        edition(1, "7") as (first, a, journal),
        edition(2, "7") as (second, b, fresh),
        edition(3, "13") as (third, c, _),
    ):
        pins = {a.publication: first.reader.assignment, b.publication: second.reader.assignment}

        def check(history):
            request = open_intent(history, c.publication, "Updates")
            third.check_opening(request, history.restore(), history, pins)

        with pytest.raises(ValueError, match="gap"):
            check(journal)
        request = open_intent(journal, b.publication, "Intermediate")
        declined = journal.append(Turn(
            request=request, status="cancelled", job_id=b.publication.job_id, reply=Reply(text=""),
        ))
        check(declined)
        retry = open_intent(declined, b.publication, "Accept")
        accepted = declined.append(fresh.turns[0].model_copy(update={"request": retry}))
        check(accepted)
        switch = command(accepted.restore(), "back", Navigate(target=1, switch=True))
        back = accepted.append(Turn(
            request=switch, job_id=a.publication.job_id, reply=Reply(text=""),
        ))
        with pytest.raises(ValueError, match="superseded"):
            check(back)
