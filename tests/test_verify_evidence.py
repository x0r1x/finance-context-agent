from decimal import Decimal

import pytest

from finance_context_agent.agent.domain import Evidence, Fact, Position, Publication
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.evidence import Citation, cite, verify_citation

PUB = Publication(
    publisher="north", publication_id="2", job_id="job", file_id="file", schema_version="1",
)
SOURCE = Position(
    sheet="Прогноз", cell="G18", row_key="plant/output", period="2035", axis="year",
    owner="Завод", basis="план", unit="т", scale=1000,
)
ORIGINAL = Fact(source=SOURCE, value=55)
LABEL = "  Объём выпуска (без брака), тыс. т  "
ROW = Row(sheet=SOURCE.sheet, row_key=SOURCE.row_key, label=LABEL, facts=(ORIGINAL,))
BOOK = Book(publication=PUB, rows=(ROW,))
VERSION = Version(
    number=4, first=4, parent=2, branch="Завод", publication=PUB, facts=(ORIGINAL,),
)
ITEM = Evidence(version=VERSION.number, fact=ORIGINAL)
CITATION = Citation(publication=PUB, evidence=ITEM, label=LABEL)


def test_citation_keeps_exact_branch_value_and_verbatim_label_despite_unrelated_gaps():
    row = ROW.model_copy(update={"periods": ("2035", "2036"), "gaps": ("H18: missing cache",)})
    book = Book(publication=PUB, rows=(row,), gaps=("other sheet unavailable",))
    edited = Fact(source=SOURCE, value="54.000000000000000000000000000000002")
    version = VERSION.model_copy(update={"facts": (edited,)})
    item = Evidence(version=version.number, fact=edited)
    result = cite(book, version, item)
    assert result.label == LABEL
    assert result.publication == PUB
    assert result.evidence.fact.value == Decimal("54.000000000000000000000000000000002")
    saved = Citation.model_validate_json(result.model_dump_json())
    verify_citation(saved, book=book, version=version, expected=SOURCE)
    with pytest.raises(ValueError, match="label"):
        verify_citation(saved.model_copy(update={"label": LABEL.strip().replace("ё", "е")}),
                        book=book, version=version, expected=SOURCE)
    for stale in (ORIGINAL, Fact(source=SOURCE, value=54)):
        bad = Evidence(version=version.number, fact=stale)
        with pytest.raises(ValueError, match="value"):
            cite(book, version, bad)
        with pytest.raises(ValueError, match="value"):
            verify_citation(saved.model_copy(update={"evidence": bad}),
                            book=book, version=version, expected=SOURCE)


def test_equal_values_in_two_years_are_valid_only_for_the_requested_year():
    points = tuple(
        Fact(source=Position(
            sheet="Cash plan", row_key="net-sales", cell=cell, period=period, axis="FY",
            unit="USD", scale=1, owner="South", basis="budget",
        ), value="104.75")
        for period, cell in (("2035", "AG31"), ("2036", "AH31"))
    )
    row = Row(sheet="Cash plan", row_key="net-sales", label="Net sales, USD", facts=points)
    book = Book(publication=PUB, rows=(row,))
    version = VERSION.model_copy(update={"branch": "Budget", "facts": points})
    first, next_year = points
    result = cite(book, version, Evidence(version=version.number, fact=next_year))
    assert result.label == "Net sales, USD"
    verify_citation(result, book=book, version=version, expected=next_year.source)
    with pytest.raises(ValueError, match="position"):
        verify_citation(result, book=book, version=version, expected=first.source)


@pytest.mark.parametrize("change", [
    {"publisher": "south"}, {"publication_id": "3"}, {"job_id": "another-job"},
    {"file_id": "other-file"}, {"schema_version": "2"}, {"expires_at": 200},
])
def test_equal_values_do_not_identify_a_publication(change):
    other = PUB.model_copy(update=change)
    with pytest.raises(ValueError, match="publication"):
        cite(BOOK.model_copy(update={"publication": other}), VERSION, ITEM)
    with pytest.raises(ValueError, match="publication"):
        verify_citation(CITATION.model_copy(update={"publication": other}),
                        book=BOOK, version=VERSION, expected=SOURCE)


def test_same_fact_in_parent_does_not_authorize_a_different_branch():
    parent = VERSION.model_copy(update={"number": 2, "first": 2, "parent": None, "branch": "База"})
    with pytest.raises(ValueError, match="version"):
        cite(BOOK, parent, ITEM)
    with pytest.raises(ValueError, match="version"):
        verify_citation(CITATION, book=BOOK, version=parent, expected=SOURCE)


@pytest.mark.parametrize("change", [
    {"sheet": "Архив"}, {"cell": "H18"}, {"row_key": "other"}, {"period": "2036"},
    {"unit": "кг"}, {"scale": Decimal(1)}, {"axis": "quarter"}, {"owner": "Склад"},
    {"basis": "факт"},
])
def test_both_the_catalogue_and_scenario_must_confirm_the_whole_position(change):
    source = SOURCE.model_copy(update=change)
    swapped = Fact(source=source, value=ORIGINAL.value)
    version = VERSION.model_copy(update={"facts": (swapped,)})
    item = Evidence(version=version.number, fact=swapped)
    with pytest.raises(ValueError, match="catalogue"):
        cite(BOOK, version, item)
    with pytest.raises(ValueError, match="scenario"):
        verify_citation(CITATION, book=BOOK, version=version, expected=SOURCE)
    with pytest.raises(ValueError, match="position"):
        verify_citation(CITATION, book=BOOK, version=VERSION, expected=source)


def test_a_preview_or_unconfirmed_point_cannot_supply_a_citation():
    meta = Row(sheet=SOURCE.sheet, row_key=SOURCE.row_key, label=LABEL, periods=("2035",))
    for book, error in (
        (Book(publication=None, rows=(meta,), gaps=("preview",)), "unbound"),
        (Book(publication=PUB, rows=(meta,)), "catalogue point"),
    ):
        with pytest.raises(ValueError, match=error):
            cite(book, VERSION, ITEM)
        with pytest.raises(ValueError, match=error):
            verify_citation(CITATION, book=book, version=VERSION, expected=SOURCE)


@pytest.mark.parametrize("header", [{"sheet": "Итог"}, {"periods": ("2036",)}])
def test_contradictory_row_header_does_not_confirm_a_matching_fact(header):
    book = BOOK.model_copy(update={"rows": (ROW.model_copy(update=header),)})
    with pytest.raises(ValueError, match="catalogue"):
        verify_citation(CITATION, book=book, version=VERSION, expected=SOURCE)


def test_missing_or_duplicate_scenario_point_cannot_be_filled_from_the_book():
    for facts in ((), (ORIGINAL, ORIGINAL)):
        version = VERSION.model_copy(update={"facts": facts})
        with pytest.raises(ValueError, match="scenario point"):
            cite(BOOK, version, ITEM)
        with pytest.raises(ValueError, match="scenario point"):
            verify_citation(CITATION, book=BOOK, version=version, expected=SOURCE)
