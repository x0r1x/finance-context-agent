"""Controlled responses. No historical selector is assumed on the current FCB endpoint."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Open, Reply
from finance_context_agent.agent.memory.checkpoint import ScenarioMemory
from finance_context_agent.agent.reading import IncompleteRead, InvalidPage, Page, PagedReader
from tests.agent_cases import OWNER, A, B, command, series
from tests.test_chat_engines import _app, _send

FACTS = series(["84.00000000000000001"] * 2, row="Выручка", first=2035, col="G")
FIRST, LAST = (
    Page(scope=OWNER, publication=A, offset=i, total=2, facts=(fact,))
    for i, fact in enumerate(FACTS)
)


class Source:
    def __init__(self, *pages):
        self.pages = iter(pages)
        self.reads = []
        self.denied = False
        self.now = 100

    async def allowed(self, scope, ref):
        return not self.denied

    async def read_page(self, scope, ref, *, offset):
        self.reads.append((scope, ref, offset))
        return next(self.pages)


async def test_cursor_counts_facts_across_uneven_pages():
    facts = series([-3, 0, "7.00000000000000001"], row="Net cash flow", unit="USD", first=2041)
    source = Source(
        Page(scope=OWNER, publication=A, offset=0, total=3, facts=facts[:2]),
        Page(scope=OWNER, publication=A, offset=2, total=3, facts=facts[2:]),
    )
    assert await PagedReader(source).read(OWNER, A) == (A, facts)
    assert source.reads == [(OWNER, A, 0), (OWNER, A, 2)]


@pytest.mark.parametrize("delta", [
    {"publisher": B.publisher}, {"publication_id": "2"}, {"schema_version": "2"},
    {"file_id": "replacement"}, {"job_id": "other"}, {"expires_at": 500},
])
@pytest.mark.parametrize("offset", [0, 1])
async def test_equal_numbers_and_total_cannot_prove_identity(delta, offset):
    pages = [FIRST, LAST]
    pages[offset] = pages[offset].model_copy(update={"publication": A.model_copy(update=delta)})
    source = Source(*pages)
    with pytest.raises(InvalidPage, match="publication"):
        await PagedReader(source).collect(OWNER, A)
    assert source.reads == [(OWNER, A, i) for i in range(offset + 1)]


@pytest.mark.parametrize("field", ["client", "user_id", "thread", "job_id"])
async def test_a_page_from_another_scope_is_rejected_even_if_the_pin_is_allowed(field):
    other = OWNER.model_copy(update={field: "other"})
    reader = PagedReader(Source(FIRST, LAST.model_copy(update={"scope": other})))
    with pytest.raises(PermissionError):
        await reader.collect(OWNER, A)


@pytest.mark.parametrize("delta", [
    {"offset": 0}, {"offset": 2}, {"total": 3}, {"facts": ()},
    {"facts": FACTS}, {"facts": FIRST.facts},
])
async def test_unannounced_truncation_overlap_or_skipped_points_fail_closed(delta):
    source = Source(FIRST, LAST.model_copy(update=delta))
    with pytest.raises(InvalidPage):
        await PagedReader(source).read(OWNER, A)


@pytest.mark.parametrize("partial", [FIRST, LAST])
async def test_a_gap_cannot_be_used_as_a_snapshot_even_if_the_count_matches(partial):
    gap = partial.model_copy(update={"gaps": ("unknown_coverage",)})
    pages = (FIRST, gap) if partial.offset else (gap,)
    result = await PagedReader(Source(*pages)).collect(OWNER, A)
    assert result.gaps == gap.gaps and not result.complete
    assert result.facts == FACTS[:partial.offset + 1]
    with pytest.raises(IncompleteRead) as exc:
        await PagedReader(Source(*pages)).read(OWNER, A)
    assert exc.value.gaps == gap.gaps


async def test_a_proven_empty_selection_differs_from_unavailable_data():
    empty = Page(scope=OWNER, publication=A, total=0, offset=0, facts=())
    assert (await PagedReader(Source(empty)).collect(OWNER, A)).complete
    unknown = empty.model_copy(update={"gaps": ("unindexed",)})
    with pytest.raises(IncompleteRead):
        await PagedReader(Source(unknown)).read(OWNER, A)


@pytest.mark.parametrize("stop", [0, 1, 2])
@pytest.mark.parametrize("expired", [True, False])
async def test_access_can_end_before_during_or_at_the_end_of_a_read(stop, expired):
    ref = A.model_copy(update={"expires_at": 102})

    class Revocable(Source):
        async def allowed(self, scope, publication):
            if len(self.reads) == stop:
                self.denied = not expired
                if expired:
                    self.now = 102
            return await super().allowed(scope, publication)

    source = Revocable(*(p.model_copy(update={"publication": ref}) for p in (FIRST, LAST)))
    reader = PagedReader(source, clock=lambda: source.now)
    with pytest.raises(PermissionError):
        await reader.read(OWNER, ref)
    assert len(source.reads) == stop


async def test_wrong_job_never_reaches_a_permissive_source():
    source = Source(FIRST, LAST)
    with pytest.raises(PermissionError):
        await PagedReader(source).read(OWNER.model_copy(update={"job_id": "other"}), A)
    assert not source.reads


async def test_only_a_complete_retry_of_the_reserved_version_survives_restart():
    saver = InMemorySaver()

    def session(app, source):
        return ScenarioMemory(
            OWNER, graph=app.state.v2_graph, lock=app.state.lock, settings=app.state.settings,
            reader=PagedReader(source),
        )

    app, _ = _app("v2", saver)
    assert (await _send(app, job_id=OWNER.job_id)).status_code == 200
    memory = session(app, Source(FIRST, LAST.model_copy(update={"gaps": ("truncated",)})))
    before = (await memory.history()).restore()
    request = command(before, "open", Open(publication=A, branch="Base"))
    with pytest.raises(IncompleteRead):
        await memory.preview(request)

    app, _ = _app("legacy", saver)
    memory = session(app, Source(FIRST, LAST.model_copy(update={"publication": B})))
    with pytest.raises(InvalidPage):
        await memory.preview(request)
    journal = await memory.history()
    assert journal.pending.request == request and not journal.pending.preview
    assert journal.restore() == before

    app, _ = _app("legacy", saver)
    source = Source(FIRST, LAST)
    memory = session(app, source)
    assert await memory.preview(request) == FACTS
    assert source.reads == [(OWNER, A, 0), (OWNER, A, 1)]
    turn = await memory.commit(request, Reply(text="База"), proposed=FACTS)
    app, _ = _app("legacy", saver)
    source = Source()
    memory = session(app, source)
    assert await memory.commit(request, turn.reply) == turn
    version = (await memory.history()).restore().current
    assert version.publication == A and version.facts == FACTS
    source.denied = True
    with pytest.raises(PermissionError):
        await memory.history()
    with pytest.raises(PermissionError):
        await memory.preview(request)
    assert not source.reads
