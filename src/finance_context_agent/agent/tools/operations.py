"""Tool schemas and dispatch for read-only analysis. No tool can mutate a scenario."""

from typing import Annotated, Any, Literal

from pydantic import Field, StrictBool, ValidationError

from finance_context_agent.agent.domain import FactReference, Name, PositionID, Publication, Record
from finance_context_agent.agent.tools.book import (
    book_overview,
    find_rows,
    rank_rows,
    read_rows,
    search_terms,
)
from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.verify.claims import Claim, Draft, RevisionReason, Statement

type Key = Annotated[str, Field(pattern=r"^[\w.-]+$", max_length=64)]
type Positive = Annotated[int, Field(gt=0, strict=True)]


class Overview(Record):
    """Обзор листов, периодов, объёма и пробелов текущей книги."""


class Find(Record):
    """Ищи кандидатов по словам. Без query перечисли строки. Учитывай next_offset."""

    query: str | None = None
    sheet: Name | None = None
    limit: Positive = 20
    offset: int = Field(default=0, ge=0, strict=True)


class Selector(Record):
    """Only the caller's authorized catalogue can supply publication scope."""

    position_id: PositionID
    binding_id: PositionID

    def bind(self, publication: Publication | None) -> FactReference:
        if not publication or not publication.key:
            raise ValueError("no pinned positions available")
        return FactReference(
            publication=publication.key, position_id=self.position_id, binding_id=self.binding_id,
        )


class Read(Record):
    """Читай выбранные строки. Без periods запроси все периоды. Получи ссылки s1, s2 и т. д."""

    row_keys: tuple[Name, ...] = Field(min_length=1)
    periods: tuple[Name, ...] | None = Field(default=None, min_length=1)
    references: tuple[Selector, ...] | None = Field(
        default=None, min_length=1, description="Для точного выбора передай ID позиции и связи.",
    )


class Rank(Record):
    """Сравни сопоставимые строки за один период. Укажи всю рассматриваемую выборку."""

    row_keys: tuple[Name, ...] = Field(min_length=1)
    period: Name
    descending: StrictBool = True
    limit: Positive = 10
    references: tuple[Selector, ...] | None = Field(
        default=None, min_length=1,
        description="При совпадении года укажи ID всех сравниваемых позиций и связей.",
    )


class Calculate(Record):
    """Вычисли выражение по ссылкам на наблюдения. Для разных лет укажи год каждого имени."""

    expression: Name
    bindings: dict[Name, Name] = Field(min_length=1, description='Например {"a":"s1","b":"s2"}')
    expected_periods: dict[Name, Name] | None = None
    operation: Literal["actual_minus_plan"] | None = Field(
        default=None, description="Для отклонения факта от плана явно укажи actual_minus_plan.",
    )


class Intent(Statement):
    key: Key
    require_full_scope: StrictBool = False
    cross_period: StrictBool = False
    ranking_id: Positive | None = Field(
        default=None, description="Для value из rank_rows передай ranking.id его выборки.",
    )


class Commitments(Record):
    """До черновика зафиксируй все тезисы, операции и ранее полученные ссылки. Без чисел."""

    claims: tuple[Intent, ...] = Field(min_length=1)


class RevisionRequest(Commitments):
    """Исправь план целиком, сохрани все ключи и обязательства. Повтори проверку заново."""

    revision: Positive
    reason: RevisionReason


class Proposed(Draft):
    key: Key


class Finish(Record):
    """Верни черновик по зафиксированным тезисам. Десятичные значения передавай строкой."""

    drafts: tuple[Proposed, ...] = Field(min_length=1)


class Stop(Record):
    """Остановись при недостатке данных, неоднозначности или отсутствии нужного инструмента."""

    reason: Literal["insufficient_data", "ambiguous", "unsupported"]


_OPERATIONS: dict[str, type[Record]] = {
    "book_overview": Overview, "find_rows": Find, "read_rows": Read, "rank_rows": Rank,
    "revise_claims": RevisionRequest,
    "calculate": Calculate, "plan_claims": Commitments, "finish": Finish, "stop": Stop,
}


def schemas() -> list[dict[str, Any]]:
    tools = []
    for name, model in _OPERATIONS.items():
        parameters = model.model_json_schema()
        tools.append({"type": "function", "function": {
            "name": name, "description": parameters.pop("description"), "parameters": parameters,
        }})
    return tools


def parse(name: str, arguments: Any) -> Record:
    if name not in _OPERATIONS:
        raise ValueError("unknown tool")
    try:
        result = _OPERATIONS[name].model_validate(arguments)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_url=False)[0]
        location = ".".join(str(k) for k in issue["loc"])
        raise ValueError(f"invalid arguments {location} ({issue['type']})") from exc
    return result


async def execute(run: Investigation, tool: Record) -> dict[str, Any]:
    book = run.book
    if isinstance(tool, Overview):
        return book_overview(book).model_dump(mode="json", exclude={"publication"})
    if isinstance(tool, Find):
        hits = find_rows(book, **tool.model_dump())
        recovery = {}
        if "unknown sheet" in hits.gaps:
            recovery = {"available_sheets": book_overview(book).sheets}
        excluded: dict[str, Any] = {"publication": True}
        if not book.publication or book.publication.key is None:
            excluded["rows"] = {"__all__": {"positions"}}
        return {
            **recovery,
            **hits.model_dump(mode="json", exclude=excluded),
            "terms": sorted(set(search_terms(tool.query or ""))), "sheet": tool.sheet,
        }
    if isinstance(tool, Read | Rank):
        read = read_rows if isinstance(tool, Read) else rank_rows
        refs = tuple(r.bind(book.publication) for r in tool.references) if tool.references else None
        answer = run.observe(read(
            book, run.version, references=refs, **tool.model_dump(exclude={"references"}),
        ))
        if any(g.startswith(("unknown row ", "unknown period ")) for g in answer["gaps"]):
            answer["retry"] = "Copy full row_key from find_rows and periods from book_overview"
        return answer
    if isinstance(tool, Calculate):
        return await run.calculate(**tool.model_dump())
    if isinstance(tool, Commitments):
        claims = tuple(Claim(**item.model_dump(exclude={"ranking_id"})) for item in tool.claims)
        run.bind(
            claims, ranking_ids={c.key: c.ranking_id for c in tool.claims if c.ranking_id},
            revision=tool.revision if isinstance(tool, RevisionRequest) else None,
            reason=tool.reason if isinstance(tool, RevisionRequest) else None,
        )
        assert run.plan is not None
        return {"planned": [c.key for c in claims], "revision": len(run.plan.revisions) + 1}
    if isinstance(tool, Finish):
        report = run.check(tuple(Draft(**d.model_dump()) for d in tool.drafts))
        return {
            "checked": [item.key for item in report.accepted],
            "problems": [
                d.model_dump(mode="json", exclude={"checked"})
                for d in report.decisions if d.checked is None
            ],
        }
    if isinstance(tool, Stop):
        return {"stop": tool.reason}
    raise ValueError("unknown tool")
