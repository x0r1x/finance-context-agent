"""Роутер: тексты вариантов для CLM, разбор его ответа и меню пути (docs/architecture.md §8)."""

from __future__ import annotations

from collections.abc import Iterable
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
    "why": (
        "вторая часть спрашивает, почему значение такое, из чего оно складывается "
        "или от чего зависит"
    ),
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
# Пути, которые идут в путь показателя (``_metric_path``): показатель роутера нужен только им.
METRIC_KINDS = ("metric", "why", "compare")

# Вопрос «почему» про строку (фаза 6б): направление трассы графа решает CLM, не слова. Ход «из чего
# считается строка» (``precedents``) и ход «на что она влияет» (``dependents``) — разные ответы.
# Ниже порога ``why_direction_floor`` человеку показывается меню из двух пунктов.
# Тексты и порог выбраны замером d1-3B на 48 вопросах отдельного автора (.tmp/whydir, 2026-12-04):
# прежние варианты со словом «влияет» в обоих смыслах давали «что влияет на X» → dependents с
# p 0,92; «входы / выходы строки» при пороге 0,8 — 0 неверных из 44, меню у половины.
# Менять — только с новым прогоном.
WHY_DIRECTION_ASK = "why_direction"
WHY_DIRECTION_INSTRUCTIONS = "Что человек хочет узнать про строку книги?"
WHY_DIRECTION_CRITERIA = {
    "precedents": "входы строки: из каких строк и чисел она посчитана, почему значение такое",
    "dependents": "выходы строки: какие другие строки берут её значение дальше",
}


def why_direction_state(question: str, label: str) -> str:
    """Состояние для CLM: строка книги и вопрос."""
    return f"Строка книги: «{label}»\nВопрос: {question}"


def why_direction_ask(origin: str, label: str) -> dict[str, Any]:
    """Меню направления: пункт — вариант трассы, ``origin`` — строка, про которую спросили.

    Без «0»: оба пункта отвечают про одну и ту же строку, «ничего из этого» значит новый вопрос.
    """
    return {
        "kind": WHY_DIRECTION_ASK,
        "source": "clm",
        "origin": origin,
        "options": [
            {
                "n": 1,
                "kind": "precedents",
                "label": f"из чего считается строка «{label}»",
            },
            {
                "n": 2,
                "kind": "dependents",
                "label": f"на что строка «{label}» влияет",
            },
        ],
        "allow_none": False,
    }


def why_direction_text(ask: dict[str, Any]) -> str:
    lines = "\n".join(f"{item['n']}. {item['label']}" for item in ask["options"])
    return (
        "Не уверен, что вы хотите узнать про эту строку. Выберите:\n\n"
        f"{lines}\n\nНапишите номер или название."
    )


# Строка по смыслу в зоне сомнения (фаза 6б, ревью #34): CLM выбрала строку, но проверка «да» не
# уверена. Человека спрашивают «Вы про «X»?», а не цитируют строку как ответ
# (docs/architecture.md §8, «Строка по смыслу»).
ROW_VERIFY_ASK = "row_verify"
ROW_VERIFY_DECLINE = "decline"


# Подпись строки лежит в нескольких местах (лист, раздел): человек выбирает место (ревью #34).
ROW_PLACE_ASK = "row_place"


def row_place_ask(
    label: str, places: list[tuple[str, str]], *, cap: int
) -> dict[str, Any]:
    """Меню мест подписи: пункт — пара «лист, раздел»; ``places`` уже по алфавиту.

    Без «0»: место называют из списка, а «ничего из этого» — новый вопрос. Больше ``cap`` мест —
    лишние считаются в ``more``, текст меню просит назвать лист точнее.
    """
    options: list[dict[str, Any]] = []
    for number, (sheet, section) in enumerate(places[:cap], start=1):
        parts = ([f"лист {sheet}"] if sheet else []) + ([f"раздел {section}"] if section else [])
        options.append(
            {
                "n": number,
                "kind": "place",
                "row": label,
                "sheet": sheet,
                "section": section,
                "label": ", ".join(parts) or "без листа",
            }
        )
    ask: dict[str, Any] = {
        "kind": ROW_PLACE_ASK,
        "source": "clm",
        "options": options,
        "allow_none": False,
    }
    if len(places) > cap:
        ask["more"] = len(places) - cap
    return ask


def row_place_text(ask: dict[str, Any]) -> str:
    label = str(ask["options"][0].get("row") or "")
    lines = "\n".join(f"{item['n']}. {item['label']}" for item in ask["options"])
    text = f"Подпись «{label}» есть в нескольких местах книги. Какое нужно?\n\n{lines}"
    more = int(ask.get("more") or 0)
    if more:
        text += f"\nИ ещё {more} мест: назовите лист точнее."
    return text + "\n\nНапишите номер или название места."


def row_verify_ask(label: str) -> dict[str, Any]:
    """Меню «Вы про строку X?»: 1 — да (``row`` — подпись строки), 2 — нет, человек назовёт сам.

    Без «0»: «нет» уже есть пунктом 2, слова «нет» и «да» разбирает код (``_parse_pick``).
    """
    return {
        "kind": ROW_VERIFY_ASK,
        "source": "clm",
        "options": [
            {"n": 1, "kind": "row", "row": label, "label": f"да, показать строку «{label}»"},
            {"n": 2, "kind": ROW_VERIFY_DECLINE, "label": "нет, назову сам"},
        ],
        "allow_none": False,
    }


def row_verify_text(ask: dict[str, Any]) -> str:
    label = str(ask["options"][0].get("row") or "")
    lines = "\n".join(f"{item['n']} — {item['label']}" for item in ask["options"])
    return (
        f"Не нашёл строку дословно. Вы про «{label}»?\n\n{lines}\n\n"
        "Напишите номер или «да» / «нет»."
    )


# Прошлый ход (фаза 6б, шаги 3–4; docs/architecture.md §8, «Прошлый ход и список показателей»).
# Тексты выбраны замером на настроечной части tune3: менять — только с новым прогоном.
FOLLOW_INSTRUCTIONS = "Продолжает ли вопрос прошлый?"
FOLLOW_CRITERIA = {
    "yes": "Да: вопрос продолжает прошлый, без прошлого вопроса непонятно, о чём он.",
    "no": "Нет: вопрос понятен сам по себе, он о другом.",
}
# Показатель назван в вопросе (фаза 6в; docs/architecture.md §8, «Показатель только названный»):
# роутер берёт показатель и без имени в вопросе, поэтому названность проверяется отдельно. Имя целым
# словом решает код (``metric_named_in``), иначе один вопрос CLM на показатель. Тексты и пороги
# ``metric_named_floor`` / ``metric_ask_floor`` выбраны замером — .tmp/grounding; менять — только с
# новым прогоном.
METRIC_NAMED_INSTRUCTIONS = "Назван ли в вопросе этот показатель — по имени, сокращению или смыслу?"
METRIC_NAMED_NO = "Нет: этот показатель в вопросе не назван и по смыслу не спрошен."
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
# Ответ на меню словами («строку», «первое»): CLM выбирает пункт меню (docs/architecture.md §8,
# «Ответ на меню словами»). Ключи пунктов — их номера; «0» и «new» добавляются к ним.
PICK_WORDS_INSTRUCTIONS = "Какой пункт меню выбрал человек своим ответом?"
PICK_NONE = "0"
PICK_NONE_TEXT = "ничего из этого: ни один пункт меню не подходит"
PICK_NEW = "new"
PICK_NEW_TEXT = "это не ответ на меню, а новый вопрос"
# Цикл «какой ещё показатель» (фаза 6в, шаг 2; docs/architecture.md §8, «Сколько угодно
# показателей»): после первого показателя CLM спрашивают про ещё один, пока ответ не «больше нет».
# Тексты не замерены отдельным прогоном: менять — только с новым прогоном tune6v.
MORE_INSTRUCTIONS = "Какой ещё показатель спрошен в вопросе, кроме уже найденных?"
MORE_NONE = "none_left"
MORE_NONE_TEXT = "больше показателей в вопросе нет: все спрошенные уже найдены"
# Почему цикл встал: нет ещё показателей / упёрлись в потолок шагов / сбой CLM.
STOP_NONE_LEFT = "none_left"
STOP_CEILING = "ceiling"
STOP_CLM_FAILED = "clm_failed"
STOP_UNSURE = "unsure"
# Длина названия показателя в списке для роутера.
_METRIC_LIST_WIDTH = 80


@dataclass
class MetricRest:
    """Показатели вопроса после первого: список, который доживает до ответа и до паузы.

    ``more`` — названные показатели, которые ещё предстоит посчитать; ``unshown`` — названные,
    но не поместившиеся в потолок шагов (их ответ называет и даёт gap); ``stop`` — почему цикл
    встал, если не от «больше нет» (``STOP_CEILING`` / ``STOP_CLM_FAILED`` / ``STOP_UNSURE``).
    Единственное место формата: пауза (``ask``) и выбор человека (``state.route``) читают и пишут
    его только здесь.
    """

    more: list[str] = field(default_factory=list)
    unshown: list[str] = field(default_factory=list)
    stop: str = ""

    def __bool__(self) -> bool:
        return bool(self.more or self.unshown or self.stop)

    def without(self, metric: str) -> MetricRest:
        """Список без показателя, выбранного первым (в меню человек взял один из названных)."""
        return MetricRest(
            more=[key for key in self.more if key != metric],
            unshown=[key for key in self.unshown if key != metric],
            stop=self.stop,
        )

    def to_ask(self) -> dict[str, Any]:
        """Поля для ``ask`` и ``state.route``; пустое не пишется."""
        fields: dict[str, Any] = {}
        if self.more:
            fields["metrics"] = list(self.more)
        if self.unshown:
            fields["metrics_unshown"] = list(self.unshown)
        if self.stop:
            fields["metrics_stop"] = self.stop
        return fields

    @classmethod
    def from_ask(cls, ask: dict[str, Any]) -> MetricRest:
        """Читает ``to_ask``; пауза старого формата (``metric2``) — один элемент списка.

        Старый формат вызывающий отличает через ``legacy_metric2`` и пишет в лог.
        """
        more = [str(item) for item in ask.get("metrics") or [] if item]
        if not more and ask.get("metric2"):
            more = [str(ask["metric2"])]
        return cls(
            more=more,
            unshown=[str(item) for item in ask.get("metrics_unshown") or [] if item],
            stop=str(ask.get("metrics_stop") or ""),
        )


def legacy_metric2(ask: dict[str, Any]) -> bool:
    """Пауза старого формата: один показатель лежит в ``metric2``, а не в списке ``metrics``."""
    return bool(ask.get("metric2")) and not ask.get("metrics")


def metric_then(then: str, rest: MetricRest) -> str:
    """Вторая часть вопроса с учётом списка: показатели в списке — это ``then=metric``.

    Роутер мог ответить на вопрос «есть ли вторая просьба» «нет», а цикл «какой ещё показатель»
    нашёл названный: список сильнее. Режимы ``why`` / ``compare`` список не отменяет.
    """
    then = second_part(then)
    return "metric" if not then and rest.more else then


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


def router_state(
    question: str, criteria: dict[str, str], prior: str = "", found: list[str] | None = None
) -> str:
    """Текст состояния для CLM: список показателей, прошлый ход (без вида) и вопрос.

    Ни списка, ни прошлого хода нет — состояние равно вопросу. ``found`` — показатели, которые
    цикл «какой ещё» уже нашёл (``MORE_INSTRUCTIONS``): они называются перед вопросом.
    """
    lines = []
    if criteria:
        names = "; ".join(
            text.split(". ")[0][:_METRIC_LIST_WIDTH] for text in criteria.values()
        )
        lines.append(f"Показатели, которые считает сервис анализа: {names}.")
    if prior:
        lines.append(prior)
    if found:
        names = "; ".join(metric_name(criteria, key) for key in found)
        lines.append(f"Уже найдены показатели: {names}.")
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
    definitions: dict[str, str] = field(default_factory=dict)
    # Почему вопросов про показатели нет: no_fas / no_book / catalog_unavailable / empty_catalog.
    metrics_skipped: str = ""
    # Второй по вероятности показатель каталога после ``metric``: пара для меню, если ``metric``
    # не назван в вопросе (``metric_named``). Пусто: второго нет.
    metric_runner_up: str = ""
    # ``metric`` не назван, его место занял следующий названный: потеря первого говорит об этом.
    metric_promoted: bool = False
    # Показатели вопроса после ``metric`` (цикл «какой ещё», ``check_metrics_named``).
    rest: MetricRest = field(default_factory=MetricRest)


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
    runner_up = ""
    if metric_answer is not None:
        metric_decision = decide_margin(
            metric_answer.probabilities, set(definitions), menu_open=False, margins=margins
        )
        metric_key = metric_answer.key
        metric_top = _top_two(metric_answer)[0]
        ranked = sorted(metric_answer.probabilities.items(), key=lambda item: -item[1])
        runner_up = next(
            (key for key, _p in ranked if key != metric_key and key in definitions), ""
        )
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
        definitions=definitions,
        metrics_skipped=metrics_skipped,
        metric_runner_up=runner_up,
    )


def second_part(then: str) -> str:
    """Вторая часть вопроса: ``none`` («больше ничего не спрашивают») значит, что её нет."""
    return "" if then == "none" else then


def path_menu_ask(
    keys: list[str], *, then: str = "", rest: MetricRest | None = None
) -> dict[str, Any]:
    """Вопрос человеку, когда CLM не выбрал путь: ``keys`` — варианты не ниже порога меню.

    ``then`` и ``rest`` — что роутер понял в вопросе («и ICR»): пауза хранит это, чтобы
    выбранный путь «показатель» посчитал и остальные показатели.
    """
    rest = rest or MetricRest()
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
    ask.update(rest.to_ask())
    return ask


def _menu_text(head: str, ask: dict[str, Any]) -> str:
    lines = "\n".join(f"{item['n']}. {item['label']}" for item in ask["options"])
    return f"{head} Выберите:\n\n{lines}\n\n0 — ничего из этого. Напишите номер или название."


def path_menu_text(ask: dict[str, Any]) -> str:
    return _menu_text("Не уверен, о чём вопрос.", ask)


def bounded_spans(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Все вхождения ``needle`` в ``haystack`` целым словом: до и после нет буквы или цифры.

    Единственное место правила «имя — слово, а не кусок слова»: «EV» не в «Revenue», «DSCR» есть
    в «DSCR-P50», «DSCR_min» и «(DSCR)». Обе строки приводит к одному регистру вызывающий.
    Возвращает ``(начало, конец)`` каждого вхождения.
    """
    spans: list[tuple[int, int]] = []
    if not needle:
        return spans
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return spans
        end = found + len(needle)
        before = found == 0 or not haystack[found - 1].isalnum()
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            spans.append((found, end))
        start = found + 1


def bounded_label(haystack: str, needle: str) -> bool:
    """``needle`` входит в ``haystack`` целым словом (``bounded_spans``)."""
    return bool(bounded_spans(haystack, needle))


def _words(text: str) -> str:
    """Регистр и пробелы приведены к одному виду; ``_`` — граница слов, как пробел."""
    return " ".join(text.replace("_", " ").casefold().split())


def metric_names(criteria: dict[str, str], metric: str, known: Iterable[str] = ()) -> list[str]:
    """Имена показателя для поиска в подписях строк: полное и первая часть до ``_``.

    У ``DSCR_MIN`` это ``DSCR_MIN`` и ``DSCR``: книга подписывает строку «DSCR», а не «DSCR_MIN».
    Первая часть берётся, только если она сама показатель каталога (``known``): у ``NET_DEBT``
    «NET» показателем не является, и подпись «Net income» не его строка.
    """
    name = metric_name(criteria, metric)
    first = name.split("_", 1)[0]
    parts = [name]
    if first != name and _words(first) in {_words(key) for key in known}:
        parts.append(first)
    return list(dict.fromkeys(_words(part) for part in parts if part))


def verbatim_metrics(criteria: dict[str, str], question: str) -> list[str]:
    """Показатели, чей id стоит в вопросе целым словом, в порядке появления.

    Правило то же, что в ``judge_named`` (``bounded_label``), но только полное имя: у
    ``DSCR_MIN`` короткое «DSCR» его не называет. Имя внутри более длинного совпадения («DSCR»
    в «DSCR min») отдельным показателем не считается. Только вопрос, без прошлого хода: «а за
    2028?» не должно возвращать в список всё, о чём спрашивали раньше.
    """
    haystack = _words(question)
    hits: list[tuple[int, int, str]] = []
    for key in criteria:
        name = _words(metric_name(criteria, key))
        hits.extend((start, end, key) for start, end in bounded_spans(haystack, name))
    kept = [
        hit
        for hit in hits
        if not any(
            other[1] - other[0] > hit[1] - hit[0] and other[0] <= hit[0] and hit[1] <= other[1]
            for other in hits
        )
    ]
    first_seen: dict[str, int] = {}
    for start, _end, key in sorted(kept):
        first_seen.setdefault(key, start)
    return sorted(first_seen, key=first_seen.__getitem__)


def metric_named_in(
    criteria: dict[str, str], metric: str, known: Iterable[str], *texts: str
) -> bool:
    """Имя показателя (``metric_names``) входит целым словом в один из ``texts``.

    ``texts`` — вопрос и прошлый ход («а за прошлый год?» после «DSCR за 2028» называет DSCR
    через прошлый ход). Каталог сервиса анализа других названий не даёт: только id и определение.
    """
    haystack = _words(" ".join(texts))
    return any(bounded_label(haystack, name) for name in metric_names(criteria, metric, known))


def metric_named_criteria(
    criteria: dict[str, str], definitions: dict[str, str], metric: str
) -> dict[str, str]:
    """Варианты вопроса «назван ли показатель»: имя и первое предложение определения."""
    first = definitions.get(metric, "").split(".", 1)[0].strip()
    return {
        "yes": f"Да: человек спрашивает про показатель {metric_name(criteria, metric)} ({first}).",
        "no": METRIC_NAMED_NO,
    }


def metric_or_row_labels(
    criteria: dict[str, str],
    metric: str,
    rows: list[dict[str, Any]],
    known: Iterable[str] = (),
) -> tuple[list[str], str]:
    """Подписи названных в вопросе строк с именем показателя (меню «показатель или строка»).

    ``rows`` — строки, которые вопрос назвал дословно (``select.labels_named``). Имя входит в
    подпись целым словом (``bounded_label``) без учёта регистра. Подпись одна на все строки с
    ней; лишние не режутся: это делает ``metric_or_row_ask`` и говорит об этом в меню.
    ``(подписи, причина)``: подписей нет — причина ``no_named_row`` (вопрос не назвал ни одной
    строки) или ``name_not_in_label`` (назвал, но имени показателя в подписях нет).
    """
    if not rows:
        return [], "no_named_row"
    names = metric_names(criteria, metric, known)
    labels: list[str] = []
    for row in rows:
        label = str(row.get("label") or "").strip()
        if label and label not in labels and any(bounded_label(_words(label), n) for n in names):
            labels.append(label)
    if not labels:
        return [], "name_not_in_label"
    return labels, ""


def metric_or_row_ask(
    criteria: dict[str, str],
    metric: str,
    labels: list[str],
    *,
    cap: int,
    then: str = "",
    rest: MetricRest | None = None,
) -> dict[str, Any]:
    """Меню пути ``route_pick`` из показателя и названных строк (``metric_or_row_labels``).

    Показатель идёт полем ``metric``, строка — полем ``row`` (её подпись): ``ask_user`` кладёт их в
    ``state["route"]``, и выбранный путь не ищет их заново по тексту вопроса. Строк в меню не
    больше ``cap``; остальные считаются в ``more``, и текст меню говорит о них.
    """
    options: list[dict[str, Any]] = [
        {
            "n": 1,
            "kind": "metric",
            "metric": metric,
            "label": f"посчитать показатель {metric_name(criteria, metric)} (сервис анализа)",
        }
    ]
    options += [
        {"n": number, "kind": "row", "row": label, "label": f"показать строку «{label}» из книги"}
        for number, label in enumerate(labels[:cap], start=2)
    ]
    ask: dict[str, Any] = {
        "kind": ROUTE_PICK,
        "source": "clm",
        "options": options,
        "allow_none": True,
    }
    if len(labels) > cap:
        ask["more"] = len(labels) - cap
    rest = rest or MetricRest()
    if second_part(then):
        ask["then"] = then
    ask.update(rest.to_ask())
    return ask


def metric_or_row_text(ask: dict[str, Any]) -> str:
    text = _menu_text("Вопрос можно понять по-разному.", ask)
    more = int(ask.get("more") or 0)
    if more:
        text += f"\nИ ещё {more} строк с этим именем: назовите строку точнее."
    return text


def pick_words_state(menu_text: str, reply: str) -> str:
    """Состояние для CLM: текст меню, которое увидел человек, и его ответ."""
    return f"Меню агента:\n{menu_text}\n\nОтвет человека: {reply}"


def pick_words_criteria(ask: dict[str, Any]) -> dict[str, str]:
    """Варианты для CLM: подписи пунктов (ключ — номер), «0» если он есть в меню, «новый вопрос»."""
    criteria = {
        str(item["n"]): str(item.get("label") or item["n"])
        for item in ask.get("options") or []
        if isinstance(item, dict) and item.get("n") is not None
    }
    if ask.get("allow_none"):
        criteria[PICK_NONE] = PICK_NONE_TEXT
    criteria[PICK_NEW] = PICK_NEW_TEXT
    return criteria
