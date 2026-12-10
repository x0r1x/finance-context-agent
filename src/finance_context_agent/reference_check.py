"""Independent validation of concrete semantic interpretations before they become slots."""

import logging
from dataclasses import dataclass
from typing import Any, Literal

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, decide_margin

logger = logging.getLogger(__name__)

ReferenceResult = Literal["yes", "no", "unclear", "error"]
_CRITERIA = {
    "yes": "реплика однозначно просит именно это",
    "no": "реплика отказывается, просит другое или вовсе не просит это",
    "unclear": "из реплики и прошлого хода нельзя однозначно сделать такой вывод",
}


@dataclass(frozen=True)
class ReferenceCheck:
    slot: str
    source: Literal["menu", "binary", "roles"]
    hypothesis: str


async def confirm_reference(
    ranker: Any,
    question: str,
    checks: tuple[ReferenceCheck, ...],
    margins: Margins,
    *,
    context: str = "",
) -> ReferenceResult:
    if not checks:
        return "yes"
    menu = {
        str(index): (
            "Независимо проверьте, делает ли пользователь именно этот выбор. "
            f"Проверяемый смысл: {check.hypothesis}",
            _CRITERIA,
        )
        for index, check in enumerate(checks)
    }
    text = f"Текущая реплика: {question}"
    if context:
        text += f"\nПодтверждённый прошлый ход: {context}"
    try:
        replies = await ranker.choose_many(text, menu)
        results: list[ReferenceResult] = []
        for key in menu:
            decision = decide_margin(
                replies[key].probabilities, set(_CRITERIA), menu_open=False, margins=margins,
            )
            match (decision.get("act"), decision.get("key")):
                case ("take", "yes"):
                    results.append("yes")
                case ("take", "no"):
                    results.append("no")
                case _:
                    results.append("unclear")
    except (ModelError, TimeoutError, KeyError):
        results = ["error"] * len(checks)
    for check, result in zip(checks, results, strict=True):
        logger.info(
            "reference_crosscheck result=%s slot=%s source=%s", result, check.slot, check.source,
        )
    for rejected in ("error", "no", "unclear"):
        if rejected in results:
            return rejected
    return "yes"
