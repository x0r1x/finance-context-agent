"""Exact selection and calculations on a controlled positions-1 catalogue."""

import json

import pytest

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import (
    Fact,
    FactReference,
    Open,
    Origin,
    Position,
    Publication,
    Reply,
)
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.positions.reading import Reference
from finance_context_agent.agent.reading import InvalidPage, Page, PagedReader
from finance_context_agent.agent.tools.book import Book, Row, find_rows, rank_rows, read_rows
from finance_context_agent.agent.tools.calculate import calculate
from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.tools.operations import execute, parse
from tests.agent_cases import OWNER, command
from tests.test_agent_reading import Source

PUB = Publication(
    publisher="private-publisher", session="private-session", book_id="private-book",
    publication_id="private-publication", job_id="a" * 64, file_id="b" * 64,
    schema_version="positions-1", producer_version="test/1",
)
SCOPE = OWNER.model_copy(update={"job_id": PUB.job_id})


def point(cell, unit, *, number="21", sheet="Поступления", period="2040", row="supplies",
          axis="FY", scale=1, binding="main", pid=None):
    ref = Reference(publication=PUB.key, position_id=pid or "p" + cell, binding_id=binding)
    return Fact(
        source=Position(
            sheet=sheet, row_key=row, cell=cell, period=period, unit=unit, axis=axis, scale=scale,
            owner="owner", basis="flow", reference=ref,
        ),
        value=number,
    )


H = point("H8", "USD", axis="receipts", binding="bh")
K = point("K8", "EUR", axis="payments", binding="bk")


def row(*facts, label="Оплата поставок"):
    pos = facts[0].source
    return Row(sheet=pos.sheet, label=label, row_key=pos.row_key, facts=facts)


def snapshot(*facts):
    return Version(number=1, first=1, parent=None, branch="base", publication=PUB, facts=facts)


class Snapshot:
    """Only the immutable history and calculation origin used by the local tools."""

    def __init__(self, journal):
        self.journal = journal

    async def history(self):
        return self.journal

    def origin(self, request, version):
        return Origin(
            dialog_id="dialog", request_key=request.key, version=version.number,
            publication=version.publication,
        )


async def opened(*facts):
    pages = [
        Page(scope=SCOPE, publication=PUB, offset=i, total=len(facts), facts=(f,))
        for i, f in enumerate(facts)
    ]
    publication, root = await PagedReader(Source(*pages)).read(SCOPE, PUB)
    assert root == facts
    journal = Journal()
    req = command(journal.restore(), "start", Open(publication=publication, branch="base"))
    return journal.append(Turn(request=req, job_id=PUB.job_id, reply=Reply(text="Base"), root=root))


@pytest.mark.parametrize("points", [(H, K), (K, H)])
def test_equal_labels_are_filters_and_do_not_identify_a_position(points):
    book = Book(publication=PUB, rows=(row(*points),))
    version = snapshot(*reversed(points))
    hit, = find_rows(book, "оплата").rows
    assert hit.periods == ("2040", "2040")
    assert [p.cell for p in hit.positions] == [f.source.cell for f in points]
    result = read_rows(book, version, (hit.row_key,), ("2040",))
    assert tuple(e.fact for e in result.evidence) == points
    assert not result.gaps
    with pytest.raises(ValueError, match="ambiguous"):
        version.point(hit.row_key, "2040")
    for fact in points:
        ref = fact.source.reference
        assert isinstance(ref, FactReference)
        assert version.point(hit.row_key, "2040", ref) == version.resolve(ref) == fact
        assert read_rows(book, version, references=(ref,)).evidence[0].fact == fact
    with pytest.raises(ValueError, match="outside"):
        version.point(hit.row_key, "2041", H.source.reference)
    with pytest.raises(ValueError):
        FactReference.model_validate(Reference(
            publication=PUB.key, position_id="pH8", binding_id=None,
        ))


def test_sheet_and_binding_cannot_be_substituted_even_when_the_amount_is_equal():
    other = point("H8", "USD", sheet="Budget", pid="en")
    alt = point("H8", "USD", axis=H.source.axis, binding="alternative")
    book = Book(publication=PUB, rows=(row(H, alt), row(other, label="Supplier payments")))
    version = snapshot(other, alt, H)
    assert find_rows(book, "payments", sheet="Budget").rows[0].positions[0].position_id == "en"
    assert [e.fact for e in read_rows(book, version, ("supplies",)).evidence] == [H, alt, other]
    pair = (alt.source.reference, H.source.reference)
    result = read_rows(book, version, references=pair)
    assert [e.fact for e in result.evidence] == [alt, H]
    with pytest.raises(ValueError, match="alternative"):
        calculate("a+b", dict(zip("ab", result.evidence, strict=True)),
                  execution_id="sum", method_version="local")
    assert not rank_rows(book, version, ("supplies",), "2040", references=pair).evidence
    with pytest.raises(ValueError, match="physical"):
        snapshot(H, point("H8", "USD", sheet="Budget", binding="other"))
    with pytest.raises(ValueError, match="physical"):
        snapshot(H, point("H8", "USD", pid="other"))


@pytest.mark.parametrize("field", ["publisher", "session", "book_id", "job_id", "publication_id"])
def test_all_publication_dimensions_are_required(field):
    changed = PUB.model_copy(update={field: "c" * 64})
    with pytest.raises(ValueError, match="publication"):
        Book(publication=changed, rows=(row(H, K),))
    wrong = K.source.reference.model_copy(update={"publication": changed.key})
    with pytest.raises(ValueError, match="publication"):
        snapshot(K).resolve(wrong)
    legacy = K.model_copy(update={"source": K.source.model_copy(update={"reference": None})})
    with pytest.raises(ValueError, match="publication"):
        snapshot(legacy)


def test_migration_requires_unique_match_and_exact_original_in_pinned_full_scope():
    saved = K.model_copy(update={"source": K.source.model_copy(update={"reference": None})})
    book = Book(publication=PUB, rows=(row(K),))
    assert book.resolve_legacy(saved, publication=PUB) == K.source.reference
    assert saved.source.reference is None
    for invalid in (
        Book(publication=PUB, rows=(row(K, H),)),
        Book(publication=PUB, rows=(row(point("K8", "USD")),)),
        book.model_copy(update={"gaps": ("hidden sheet",)}),
    ):
        with pytest.raises(ValueError):
            invalid.resolve_legacy(saved, publication=PUB)
    with pytest.raises(ValueError):
        book.resolve_legacy(saved, publication=PUB.model_copy(update={"session": "other"}))


async def test_paged_reader_rejects_repeated_id_or_mixed_scope():
    wrong = K.source.reference.model_copy(update={"binding_id": "other"})
    with pytest.raises(ValueError, match="missing"):
        snapshot(H, K).resolve(wrong)
    foreign = K.source.reference.model_copy(update={"publication": ("x", *PUB.key[1:])})
    swapped = K.source.model_copy(update={"reference": foreign})
    for invalid in (H, K.model_copy(update={"source": swapped})):
        pages = [Page(scope=SCOPE, publication=PUB, offset=i, total=2, facts=(f,))
                 for i, f in enumerate((H, invalid))]
        with pytest.raises(InvalidPage):
            await PagedReader(Source(*pages)).read(SCOPE, PUB)


def test_rank_requires_unambiguous_inputs_and_keeps_explicit_order_for_ties():
    a = point("AE14", "USD", sheet="Actual", period="2038", row="sales")
    b = point("D14", "USD", sheet="Actual", period="2038", row="sales")
    book = Book(publication=PUB, rows=(row(a, b, label="Net sales"),))
    v = snapshot(a, b)
    assert not rank_rows(book, v, ("sales",), "2038").evidence
    refs = b.source.reference, a.source.reference
    ranked = rank_rows(book, v, ("sales",), "2038", references=refs)
    assert [e.fact for e in ranked.evidence] == [b, a]
    assert not rank_rows(book, v, ("sales", "missing"), "2038", references=refs).evidence
    assert not rank_rows(book, v, ("sales",), "2040", references=refs).evidence
    assert not rank_rows(book, v, ("sales",), "2038", references=(K.source.reference,)).evidence
    # A missing second slot cannot silently make the first one the sole candidate.
    partial = Row(
        row_key="sales", sheet="Actual", label="Sales", periods=("2038", "2038"),
        facts=(a,), gaps=("D14: missing cache",),
    )
    limited = Book(publication=PUB, rows=(partial,))
    assert not rank_rows(limited, v, ("sales",), "2038").evidence
    assert read_rows(limited, v, references=(a.source.reference,)).evidence[0].fact == a


async def test_exact_operand_and_no_mixing_different_currencies():
    journal = await opened(H, K)
    state = journal.restore()
    req = command(state, "currency")
    book = Book(publication=PUB, rows=(row(H, K),))

    async def calc(positions, expression="b", source=book):
        return await calculate_for_turn(
            Snapshot(journal), req, source, version=state.current.number, expression=expression,
            positions=positions, execution_id="first", method_version="local/1",
        )

    result = await calc({"b": K.source.reference})
    assert (result.operands[0].fact, result.result, result.unit) == (K, 21, "EUR")
    with pytest.raises(ValueError, match="explicit"):
        await calc({"b": ("supplies", "2040")})
    with pytest.raises(ValueError, match="incompatible"):
        await calc({"a": H.source.reference, "b": K.source.reference}, "a+b")
    changed = point("K8", "EUR", axis="payments", binding="bk", number="22")
    with pytest.raises(ValueError, match="original"):
        await calc({"b": K.source.reference}, source=Book(publication=PUB, rows=(row(H, changed),)))


async def test_tools_never_take_or_expose_routing_fields():
    journal = await opened(K)
    book = Book(publication=PUB, rows=(row(K),))
    args = {"row_keys": ["supplies"], "references": [{"position_id": "pK8", "binding_id": "bk"}]}
    state = journal.restore()
    run = Investigation(Snapshot(journal), command(state, "q"), book, state.current)
    for name, inputs in (("find_rows", {}), ("read_rows", args), ("rank_rows", {
        **args, "period": "2040",
    })):
        output = await execute(run, parse(name, inputs))
        assert all(secret not in json.dumps(output) for secret in PUB.key)
        if name != "find_rows":
            assert output["observations"][0]["position"]["reference"] == args["references"][0]
    args["references"][0]["publication"] = PUB.key
    with pytest.raises(ValueError):
        parse("read_rows", args)
