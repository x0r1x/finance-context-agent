"""Роутер: тексты вариантов для CLM, разбор его ответа и меню пути (docs/architecture.md §8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from finance_context_agent.clients.ranker import Choice, Margins, decide_margin

# Тексты выбраны прогоном scripts/router_eval.py на настроечной части набора
# (docs/roadmap.md, фаза 5, шаг 6); менять — только с новым прогоном.
KIND_INSTRUCTIONS = "Что именно спрашивает пользователь о финансовой модели?"
# Ключ — путь вопроса, текст — то, что видит CLM.
KIND_CRITERIA = {
    "metric": "значение финансового показателя-коэффициента из списка показателей",
    "why": "объяснить, почему значение такое, от чего оно зависит или что на него влияет",
    "compare": "сравнить значения между собой: два периода, два сценария или две книги",
    "row": (
        "значение строки, ячейки, допущения или статьи модели (выручка, ставка, цена, площадь), "
        "которых нет в списке показателей"
    ),
    "overview": "что вообще в книге: краткий обзор модели, её листы и структура",
    "books": "мои книги и файлы: какие загружены, открыть или загрузить другую",
    "other": "не про книгу: приветствие, благодарность, общие вопросы, просьбы не по теме",
}
THEN_INSTRUCTIONS = "Есть ли в вопросе вторая просьба, и какая?"
THEN_CRITERIA = {
    "none": "в вопросе одна просьба, второй части нет",
    "metric": "вторая часть просит ещё один показатель",
    "why": "вторая часть спрашивает, почему значение такое",
    "compare": "вторая часть просит сравнить с другим периодом или значением",
}
# Подписи путей в меню, когда CLM не уверен (ответ человека разбирает код).
PATH_LABELS = {
    "metric": "значение показателя",
    "why": "почему значение такое и на что оно влияет",
    "compare": "сравнение книг, периодов или показателей",
    "row": "значение строки",
    "overview": "что в книге",
    "books": "список книг",
    "other": "разговор или другое",
}
ROUTE_PICK = "route_pick"

# Прошлый ход (фаза 6б, шаги 3–4; docs/architecture.md §8, «Прошлый ход и список показателей»).
# Тексты выбраны замером на настроечной части tune3: менять — только с новым прогоном.
FOLLOW_INSTRUCTIONS = "Продолжает ли вопрос прошлый?"
FOLLOW_CRITERIA = {
    "yes": "Да: вопрос продолжает прошлый, без прошлого вопроса непонятно, о чём он.",
    "no": "Нет: вопрос понятен сам по себе, он о другом.",
}
# Вид прошлого хода словами: только для вопроса «продолжает ли». В текст роутера вид не идёт:
# CLM копирует его в выбор пути («ответ был о показателе» → снова показатель).
KIND_WORDS = {
    "metric": "о показателе",
    "why": "почему такое значение",
    "compare": "сравнение",
    "row": "о строке книги",
    "overview": "обзор книги",
    "books": "список книг",
    "other": "не о книге",
}
# Длина названия показателя в списке для роутера.
_METRIC_LIST_WIDTH = 80


def metric_name(criteria: dict[str, str], metric: str) -> str:
    """Имя показателя: часть текста варианта каталога до ``:``; нет в каталоге — сам id."""
    return criteria.get(metric, metric).split(":", 1)[0].strip()


def prior_text(prior: dict[str, str], criteria: dict[str, str], *, with_kind: bool) -> str:
    """Текст прошлого хода для CLM; ``with_kind`` — с видом ответа (вопрос «продолжает ли»)."""
    about = KIND_WORDS.get(prior.get("kind") or "", "") if with_kind else ""
    detail = []
    if about:
        detail.append(f"ответ был {about}")
    if prior.get("metric"):
        detail.append(f"показатель {metric_name(criteria, prior['metric'])}")
    if prior.get("row"):
        detail.append(f"строка «{prior['row']}»")
    text = f"Прошлый вопрос: «{prior.get('question', '')}»."
    if detail:
        text += (" Прошлый ответ: " if about else " Речь шла о: ") + ", ".join(detail) + "."
    return text


def prior_texts(
    priors: list[dict[str, str]], criteria: dict[str, str], *, with_kind: bool
) -> str:
    """Текст прошлых ходов: по строке на ход, от старого к новому."""
    return "\n".join(prior_text(prior, criteria, with_kind=with_kind) for prior in priors)


def router_state(question: str, criteria: dict[str, str], prior: str = "") -> str:
    """Текст состояния для CLM: список показателей, прошлый ход (без вида) и вопрос.

    Ни списка, ни прошлого хода нет — состояние равно вопросу.
    """
    lines = []
    if criteria:
        names = "; ".join(
            text.split(". ")[0][:_METRIC_LIST_WIDTH] for text in criteria.values()
        )
        lines.append(f"Показатели, которые считает сервис анализа: {names}.")
    if prior:
        lines.append(prior)
    if not lines:
        return question
    return "\n".join([*lines, f"Вопрос: {question}"])


@dataclass
class RouteChoice:
    """Ответ роутера. Решения по порогу уже приняты: ``*_decision`` — итог ``decide_margin``."""

    kind: str
    kind_decision: dict[str, Any]
    kind_top: float
    kind_second: float
    then: str
    metric: str
    metric_decision: dict[str, Any]
    metric_top: float
    metric2: str
    definitions: dict[str, str] = field(default_factory=dict)
    # Почему вопросов про показатели нет: no_fas / no_book / catalog_unavailable / empty_catalog.
    metrics_skipped: str = ""


def _top_two(choice: Choice) -> tuple[float, float]:
    scores = sorted(choice.probabilities.values(), reverse=True)
    return (scores[0] if scores else 0.0, scores[1] if len(scores) > 1 else 0.0)


def build_route(
    answers: dict[str, Choice],
    definitions: dict[str, str],
    margins: Margins,
    metrics_skipped: str = "",
) -> RouteChoice:
    """Собирает ``RouteChoice`` из ответов CLM; вопросов про метрики может не быть.

    ``metrics_skipped`` — причина, по которой их нет: путь «показатель» говорит о ней человеку.
    """
    kind = answers["kind"]
    kind_top, kind_second = _top_two(kind)
    then = decide_margin(
        answers["then"].probabilities, set(THEN_CRITERIA), menu_open=False, margins=margins
    )
    metric_answer = answers.get("metric")
    metric_decision: dict[str, Any] = {"act": "miss"}
    metric_key = ""
    metric_top = 0.0
    if metric_answer is not None:
        metric_decision = decide_margin(
            metric_answer.probabilities, set(definitions), menu_open=False, margins=margins
        )
        metric_key = metric_answer.key
        metric_top = _top_two(metric_answer)[0]
    metric2 = ""
    second_answer = answers.get("metric2")
    if second_answer is not None:
        taken = decide_margin(
            second_answer.probabilities, set(definitions), menu_open=False, margins=margins
        )
        if taken.get("act") == "take":
            metric2 = str(taken.get("key") or "")
    return RouteChoice(
        kind=kind.key,
        kind_decision=decide_margin(
            kind.probabilities, set(KIND_CRITERIA), menu_open=False, margins=margins
        ),
        kind_top=kind_top,
        kind_second=kind_second,
        then=str(then["key"]) if then.get("act") == "take" else "none",
        metric=metric_key,
        metric_decision=metric_decision,
        metric_top=metric_top,
        metric2=metric2,
        definitions=definitions,
        metrics_skipped=metrics_skipped,
    )


def second_part(then: str) -> str:
    """Вторая часть вопроса: ``none`` («больше ничего не спрашивают») значит, что её нет."""
    return "" if then == "none" else then


def path_menu_ask(keys: list[str], *, then: str = "", metric2: str = "") -> dict[str, Any]:
    """Вопрос человеку, когда CLM не выбрал путь: ``keys`` — варианты не ниже порога меню.

    ``then`` и ``metric2`` — что роутер понял в вопросе («и ICR»): пауза хранит это, чтобы
    выбранный путь «показатель» посчитал и вторую метрику.
    """
    ask: dict[str, Any] = {
        "kind": ROUTE_PICK,
        "source": "clm",
        "options": [
            {"n": number, "kind": key, "label": PATH_LABELS[key]}
            for number, key in enumerate(keys, start=1)
        ],
        "allow_none": True,
    }
    if second_part(then):
        ask["then"] = then
    if metric2:
        ask["metric2"] = metric2
    return ask


def path_menu_text(ask: dict[str, Any]) -> str:
    lines = "\n".join(f"{item['n']}. {item['label']}" for item in ask["options"])
    return (
        f"Не уверен, о чём вопрос. Выберите:\n\n{lines}\n\n"
        "0 — ничего из этого. Напишите номер или название."
    )
