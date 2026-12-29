from decimal import Decimal

import pytest

from finance_context_agent.agent.domain import Evidence, Fact, Position, Publication
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import (
    Book,
    Row,
    book_overview,
    find_rows,
    rank_rows,
    read_rows,
)

PUB = Publication(
    publisher="a", publication_id="1", job_id="job", file_id="file", schema_version="1",
)


def point(key, value, period="2035", **source):
    position = dict(
        sheet="План", row_key=key, cell="F7", period=period, axis="year", basis="plan",
        unit="RUB", scale=1, owner="plant",
    )
    return Fact(source=Position(**(position | source)), value=value)


def row(fact, *others, **kwargs):
    return Row(
        row_key=fact.source.row_key, sheet=fact.source.sheet, label="Оборот",
        facts=(fact, *others), **kwargs,
    )


def version(*facts, publication=PUB):
    return Version(
        publication=publication, facts=facts, number=3, first=1, branch="Base", parent=1,
    )


def test_discovery_keeps_original_labels_paths_and_empty_rows_without_choosing_an_owner():
    label = "Объём строительно-монтажных работ, тыс. м²"
    book = Book(publication=PUB, rows=(
        Row(row_key="north", sheet="СМР", label=label, path=("Север",), periods=("Q1", "Q2")),
        Row(row_key="south", sheet="СМР", label=label, path=("Юг",), periods=("Q1",)),
        Row(row_key="skip", sheet="СМР", label="Не учитывать", path=("Юг",)),
        Row(row_key="en", sheet="Forecast", label="Non-cash expenses", periods=("FY",)),
    ))
    overview = book_overview(book)
    assert overview.publication == PUB and overview.row_count == 4
    assert overview.sheets == ("СМР", "Forecast")
    assert overview.periods == ("Q1", "Q2", "FY")
    hits = find_rows(book, "объем строительно монтажных", sheet="СМР")
    assert hits.total == 2 and not hits.gaps
    assert [(hit.label, hit.path) for hit in hits.rows] == [(label, ("Север",)), (label, ("Юг",))]
    assert find_rows(book, "Юг объем").rows[0].row_key == "south"
    assert find_rows(book, "не учитывать").total == 1
    assert find_rows(book, "NON cash").rows[0].label == "Non-cash expenses"
    assert find_rows(book, "expenses", sheet="СМР").rows == ()
    assert find_rows(book, "expenses", sheet="missing").gaps


def test_page_limits_and_index_gaps_are_distinct_from_no_lexical_hits():
    rows = tuple(
        Row(row_key=f"block/{i}", label="Fee", sheet="Plan", path=(str(i),))
        for i in range(49)
    )
    book = Book(publication=PUB, rows=rows)
    first = find_rows(book, "fee", limit=48)
    assert first.total == 49 and first.next_offset == 48 and first.gaps
    last = find_rows(book, "fee", offset=first.next_offset)
    assert last.next_offset is None and last.gaps
    assert [hit.row_key for hit in first.rows + last.rows] == [r.row_key for r in rows]
    assert not find_rows(book, "costs").gaps
    partial = Book(publication=PUB, rows=rows[:-1], gaps=("missing page",))
    assert book_overview(partial).gaps == ("missing page",)
    assert find_rows(partial, "costs").gaps == ("missing page",)


def test_unbound_catalogue_can_be_searched_but_cannot_supply_evidence():
    gaps = ("unbound publication",)
    meta = Row(row_key="A", sheet="План", label="Цена", periods=("2035",))
    fact = point("A", 5)
    with pytest.raises(ValueError):
        Book(publication=None, rows=(meta,))
    with pytest.raises(ValueError):
        Book(publication=None, rows=(row(fact),), gaps=gaps)
    book = Book(publication=None, rows=(meta,), gaps=gaps)
    assert book_overview(book).gaps == gaps
    assert find_rows(book, "цена").rows[0].row_key == "A"
    assert find_rows(book, "missing").gaps == gaps
    v = version(fact)
    for result in (read_rows(book, v, ("A",)), rank_rows(book, v, ("A",), "2035")):
        assert result.gaps == gaps and not result.evidence


def test_read_uses_selected_snapshot_without_falling_back_to_hidden_branch_or_adjacent_year():
    a = point("A", 7)
    b = point("A", 7, "2036", cell="G7")
    c = point("B", 9, cell="F9")
    book = Book(publication=PUB, rows=(row(a, b), row(c)))
    changed = Fact(source=b.source, value="0.000000000000000000000000005")
    v = version(a, changed)
    assert find_rows(book, "оборот").rows[0].periods == ("2035", "2036")
    assert "facts" not in find_rows(book, "оборот").rows[0].model_dump()
    result = read_rows(book, v, ("A",), ("2036", "2035"))
    assert result.evidence == (Evidence(version=3, fact=changed), Evidence(version=3, fact=a))
    assert not result.gaps
    assert not read_rows(book, v, ("A",), ()).evidence
    for keys, periods in [(("A",), ("2034",)), (("B",), None), (("missing",), None)]:
        result = read_rows(book, v, keys, periods)
        assert result.gaps and not result.evidence
    assert book.rows[0].facts == (a, b)


def test_unconfirmed_scale_and_uncached_formula_are_not_zero():
    zero = point("A", 0)
    book = Book(publication=PUB, rows=(
        row(zero, periods=("2035", "2036"), gaps=("G7: no cache",)),
        Row(row_key="B", sheet="План", label="Плата", periods=("2035",), gaps=("scale?",)),
    ))
    v = version(zero, point("B", 0, cell="F8"))
    result = read_rows(book, v, ("A", "B"))
    assert [item.fact.value for item in result.evidence] == [Decimal(0)]
    assert {"G7: no cache", "scale?"} <= set(result.gaps)
    assert not rank_rows(book, v, ("A", "B"), "2035").evidence


def test_equal_values_cannot_bridge_publishers_source_changes_or_duplicate_ids():
    fact = point("A", 5)
    book = Book(publication=PUB, rows=(row(fact),))
    other = PUB.model_copy(update={"publisher": "b"})
    for v in (
        version(fact, publication=other), version(point("A", 5, cell="H7")),
        version(point("A", 5, owner="other")),
    ):
        result = read_rows(book, v, ("A",))
        assert result.gaps and not result.evidence
    with pytest.raises(ValueError):
        Book(publication=PUB, rows=(row(fact), row(fact)))
    with pytest.raises(ValueError):
        row(fact, point("A", 5, cell="G7"))
    with pytest.raises(ValueError):
        Row(row_key="r3", sheet="План", label="Revenue")
    with pytest.raises(ValueError):
        row(fact, point("B", 8, period="2036"))


def test_rank_uses_signed_scenario_decimals_in_one_period_even_beyond_decimal_precision():
    a = point("A", -1)
    edited = point("A", "10.00000000000000000000000000001")
    b = point("B", 10, cell="F8")
    c = point("C", -50, cell="F9")
    book = Book(publication=PUB, rows=(row(a), row(b), row(c)))
    v = version(edited, b, c)
    keys = ("B", "A", "C")
    result = rank_rows(book, v, keys, "2035", limit=2)
    assert [item.fact for item in result.evidence] == [edited, b]
    assert rank_rows(book, v, keys, "2035", descending=False).evidence[0].fact == c
    result = rank_rows(book, v, keys, "2036")
    assert result.gaps and not result.evidence


@pytest.mark.parametrize("change", [
    {"unit": "USD"}, {"unit": "RUB/t"}, {"scale": 1000}, {"axis": "month"}, {"basis": "actual"},
])
def test_rank_refuses_incompatible_operands(change):
    a = point("A", 7)
    b = point("B", 13, cell="F8", **change)
    book = Book(publication=PUB, rows=(row(a), row(b)))
    result = rank_rows(book, version(a, b), ("A", "B"), "2035")
    assert result.gaps and not result.evidence
