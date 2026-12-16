#!/usr/bin/env python3
"""Замер плана ролей от CLM на синтетических вопросах с эталонным планом (не запускается в CI).

Считает по тому же коду, что и агент (``routing.roles_state``, ``roles_questions``,
``build_roles``, ``operations.operand_pairs``). Доли считаются по случаям, которые агент
поддерживает (одна база):
* верный план: код получил пары операндов, равные эталонным;
* честное уточнение: пар нет, и вопрос в эталоне помечен ``ambiguous`` (спросить правильно);
* лишний отказ: пар нет, а вопрос однозначен (провал модели, не честность);
* уверенная ошибка: пары получены и не равны эталонным, в том числе на неоднозначном вопросе;
* намерение «вместе / по отдельности» и полярность (кто не операнд) верны, каждое отдельно.

Случаи с несколькими базами `operand_pairs` не поддерживает (ровно одна база): они помечены
``supported=False``, считаются отдельной строкой и в доли модели не входят. Решение: N баз не
вводим, потому что результат пары «сравниваемое против базы» с несколькими базами не определён
правилом §8, а такой вопрос агент обязан уточнить.

Тексты вопросов в вывод не идут, только номера случаев и доли. Настройки — как у
``scripts/router_eval.py``: ``Settings()`` из окружения и ``.env`` в текущем каталоге. Запуск на
стенде: ``uv run python scripts/roles_eval.py``. Код выхода: 0 — прогнано; 2 — ошибка настроек;
3 — были сбои CLM (доли посчитаны по ответившим).
"""

from __future__ import annotations

import asyncio
import itertools
import sys
from collections import Counter
from dataclasses import dataclass

from pydantic import ValidationError

# ruff: noqa: E402
try:
    from finance_context_agent.clients.gateway import model_tls_context
    from finance_context_agent.clients.llm import ModelError
    from finance_context_agent.clients.ranker import Margins, RankerClient
    from finance_context_agent.operations import (
        OP_DIFF,
        OP_RATIO,
        OP_SHARE,
        OperandHints,
        operand_pairs,
    )
    from finance_context_agent.routing import build_roles, roles_questions, roles_state
    from finance_context_agent.settings import Settings
except ValidationError as exc:
    print(f"error: settings: {exc.error_count()} invalid", file=sys.stderr)
    raise SystemExit(2) from exc

LABELS = ["Альфа-сбор", "Бета-взнос", "Гамма-аренда", "Дельта-лицензия", "Эпсилон-прочее"]
TOTAL = "Итого-поступления"
KINDS = {
    OP_SHARE: ("share", "Какая доля {p} {link} {b}", ["в", "от", "входит в"]),
    OP_RATIO: ("ratio", "Во сколько раз {p} {link} {b}", ["больше", "меньше"]),
    OP_DIFF: ("diff", "На сколько {p} {link} {b}", ["отличаются от", "ниже чем"]),
}
# Какие связки ставят базу перед связкой: «Итого меньше A и B» — база названа после связки.
_BASE_FIRST = {"меньше", "ниже чем"}


@dataclass(frozen=True)
class Case:
    kind: str
    question: str
    names: list[str]
    expected: set[tuple[str, str]]
    ambiguous: bool = False
    together: bool | None = None  # ожидаемая группировка; None — не спрашивается
    mentions: frozenset[str] = frozenset()  # кто не операнд
    bases: int = 1

    @property
    def supported(self) -> bool:
        return self.bases == 1


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " и " + parts[-1]


def cases() -> list[Case]:
    found: list[Case] = []
    for kind, (_word, template, links) in KINDS.items():
        for count in (1, 2, 3, 4):
            for link in links:
                parts = LABELS[:count]
                base_first = link in _BASE_FIRST
                left, right = (TOTAL, _listed(parts)) if base_first else (_listed(parts), TOTAL)
                question = template.format(p=left, link=link, b=right) + " за 2022?"
                compared, base = (([TOTAL], parts) if base_first else (parts, [TOTAL]))
                expected = {(c, b) for c, b in itertools.product(compared, base)}
                # Несколько сравниваемых без слова «вместе» — по отдельности.
                found.append(Case(
                    kind, question, [*parts, TOTAL], expected, bases=len(base),
                    together=False if len(compared) > 1 else None,
                ))
    # Группировка: «вместе» и «по отдельности» дают разные числа.
    for count in (2, 3, 4):
        parts = LABELS[:count]
        names = [*parts, TOTAL]
        sep = {(c, TOTAL) for c in parts}
        found.append(Case(
            OP_SHARE, f"Какую долю по отдельности составляют {_listed(parts)} в {TOTAL} за 2022?",
            names, sep, together=False,
        ))
        found.append(Case(
            OP_SHARE, f"Какую долю вместе составляют {_listed(parts)} в {TOTAL} за 2022?",
            names, {(" + ".join(parts), TOTAL)}, together=True,
        ))
    # Полярность: названная и исключённая строка не операнд.
    for count in (1, 2, 3):
        parts = LABELS[:count]
        excluded = LABELS[count]
        found.append(Case(
            OP_SHARE, f"Какая доля {_listed(parts)} в {TOTAL} за 2022, без учёта {excluded}?",
            [*parts, excluded, TOTAL], {(c, TOTAL) for c in parts},
            together=False if count > 1 else None, mentions=frozenset({excluded}),
        ))
    # Неоднозначные вопросы: целое не названо, честный ответ - уточнение.
    for count in (2, 3):
        parts = LABELS[:count]
        found.append(Case(
            OP_SHARE, f"Какая доля у {_listed(parts)} за 2022?", parts, set(), ambiguous=True,
        ))
        found.append(Case(
            OP_DIFF, f"Сравни {_listed(parts)} за 2022", parts, set(), ambiguous=True,
        ))
    return found


async def run_case(
    ranker: RankerClient, margins: Margins, case: Case
) -> dict[str, bool | str | None]:
    state = roles_state(case.question, [KINDS[case.kind][0]], [(n, "") for n in case.names])
    answers = await ranker.choose_many(state, roles_questions(len(case.names)))
    plan = build_roles(answers, case.names, margins)
    result = operand_pairs(case.kind, case.names, OperandHints(), ["2022"], plan)
    if not result.pairs:
        outcome = "clarify" if case.ambiguous else "needless_refusal"
    else:
        outcome = "correct" if set(result.pairs) == case.expected else "confident_error"
    # Намерение засчитывается только при выданном плане: отказ - не «верно». None - не применимо.
    given = bool(plan.roles) and not plan.unsure
    grouping = None if case.together is None else given and plan.together == case.together
    mentioned = {name for name, role in plan.roles.items() if role == "mention"}
    polarity = None if case.ambiguous else given and mentioned == set(case.mentions)
    return {"outcome": outcome, "grouping": grouping, "polarity": polarity}


def intent_counts(results: list[tuple[Case, dict[str, bool | str | None]]]) -> Counter[str]:
    """Верные намерения и их знаменатели: только по случаям, где намерение применимо."""
    counts: Counter[str] = Counter()
    for _case, got in results:
        for name in ("grouping", "polarity"):
            if got[name] is None:
                continue
            counts[f"{name}_total"] += 1
            counts[f"{name}_ok"] += bool(got[name])
    return counts


async def main() -> int:
    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: settings: {exc.error_count()} invalid", file=sys.stderr)
        return 2
    margins = Margins.from_settings(settings)
    ranker = RankerClient(
        settings.resolved_ranker_base_url(), settings.ranker_api_key, settings.ranker_model,
        margins=margins, timeout=settings.ranker_timeout_sec,
        tls_context=model_tls_context(settings.tls_cert_path),
    )
    outcomes: Counter[str] = Counter()
    results: list[tuple[Case, dict[str, bool | str | None]]] = []
    failed: list[int] = []
    everything = cases()
    unsupported = [i for i, c in enumerate(everything, 1) if not c.supported]
    try:
        for number, case in enumerate(everything, start=1):
            if not case.supported:
                continue
            try:
                got = await run_case(ranker, margins, case)
            except ModelError:
                failed.append(number)
                continue
            outcomes[str(got["outcome"])] += 1
            results.append((case, got))
    finally:
        await ranker.aclose()
    answered = sum(outcomes.values())
    print(
        f"cases={len(everything)} unsupported_multi_base={len(unsupported)} "
        f"answered={answered} clm_error={len(failed)}"
    )
    for name in ("correct", "clarify", "needless_refusal", "confident_error"):
        share = outcomes[name] / answered if answered else 0.0
        print(f"{name}={outcomes[name]} share={share:.3f}")
    intents = intent_counts(results)
    for name in ("grouping", "polarity"):
        total = intents[f"{name}_total"]
        share = intents[f"{name}_ok"] / total if total else 0.0
        print(f"{name}_ok={intents[f'{name}_ok']} of={total} share={share:.3f}")
    if unsupported:
        print("unsupported_cases=" + ",".join(map(str, unsupported)))
    if failed:
        print("clm_error_cases=" + ",".join(map(str, failed)))
    return 3 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
