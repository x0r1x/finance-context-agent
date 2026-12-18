"""Роутер: тексты вариантов для CLM, разбор его ответа и меню пути (docs/architecture.md §8)."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from finance_context_agent.clients.ranker import Choice, Margins, decide_margin
from finance_context_agent.operations import ROLE_BASE, ROLE_COMPARED, ROLE_MENTION, ROLES, RolePlan
from finance_context_agent.periods import period_spans
from finance_context_agent.reference_check import ReferenceCheck, confirm_reference
from finance_context_agent.select import book_key

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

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
    "other": "вне области книги или неясно, какие действия с данными нужны",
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
# Вид операции над найденными значениями (четвёртый вопрос того же запроса): слова вопроса
# распознают закрытый список форм, а «во сколько мы выросли» или «сколько прибавили» понимает CLM.
# Тексты не прогнаны на живой модели: перед включением роутера обязателен прогон
# ``scripts/router_eval.py`` (docs/roadmap.md).
OPERATION_INSTRUCTIONS = "Какое действие над найденными значениями просит вопрос?"
OPERATION_NONE = "none"
OPERATION_CRITERIA = {
    "none": "просто показать значение или значения, никакого действия над ними нет",
    "change": "на сколько значение изменилось между двумя периодами: разница в единицах",
    "change_percent": "на сколько процентов или во сколько раз в процентах значение изменилось",
    "ratio": "во сколько раз одно значение больше или меньше другого, отношение значений",
    "share": "какую долю или какой процент одно значение составляет от другого или от итога",
    "first": "когда значение впервые стало выше или ниже порога, в каком периоде",
    "sum": "сложить значения за несколько периодов, общая сумма за период",
}
# План части: роли строк в доле, отношении и разности (docs/architecture.md §8, «Операция над
# найденными значениями»). Кандидатов (строки, названные в вопросе) нашёл код, CLM выбирает роль
# каждой и «вместе или по отдельности»; связки и падежи речи код для ролей не разбирает. Тексты не
# прогнаны на живой CLM: перед включением нужен прогон ``scripts/roles_eval.py``.
ROLE_ASK_PREFIX = "role"
TOGETHER_ASK = "together"
ROLE_INSTRUCTIONS = "Какую роль играет эта строка в расчёте, о котором спрашивает вопрос?"
ROLE_CRITERIA = {
    ROLE_BASE: (
        "база: то, от чего или к чему считают (целое для доли, знаменатель отношения, "
        "точка отсчёта разности)"
    ),
    ROLE_COMPARED: (
        "сравниваемая: то, что сравнивают с базой (часть доли, числитель отношения, "
        "уменьшаемое разности)"
    ),
    ROLE_MENTION: "упомянута в вопросе, но в расчёт не входит",
}
TOGETHER_INSTRUCTIONS = "Как считать несколько сравниваемых строк?"
TOGETHER_CRITERIA = {
    "separate": "каждую строку отдельно против базы, отдельным результатом",
    "together": "сложить сравниваемые строки и считать их сумму против базы одним результатом",
}
_ROLE_KIND_WORDS = {
    "share": "доля: какую часть составляют строки от целого",
    "ratio": "отношение: во сколько раз одно значение больше другого",
    "diff": "разность: на сколько одно значение отличается от другого",
}


def roles_state(question: str, kinds: list[str], rows: list[tuple[str, str]]) -> str:
    """Состояние для CLM: вопрос, действия и пронумерованные строки ``(подпись, лист)``."""
    actions = "; ".join(_ROLE_KIND_WORDS[kind] for kind in kinds if kind in _ROLE_KIND_WORDS)
    lines = "\n".join(
        f"{number}. «{label}»" + (f", лист «{sheet}»" if sheet else "")
        for number, (label, sheet) in enumerate(rows, start=1)
    )
    return f"Вопрос: {question}\nДействие: {actions}\nСтроки:\n{lines}"


def roles_questions(count: int) -> dict[str, tuple[str, dict[str, str]]]:
    """Вопросы одного запроса ``choose_many``: роль каждой строки и (от трёх) «вместе или нет»."""
    asked = {
        f"{ROLE_ASK_PREFIX}_{number}": (ROLE_INSTRUCTIONS, ROLE_CRITERIA)
        for number in range(1, count + 1)
    }
    if count >= _ROLES_TOGETHER_FROM:
        asked[TOGETHER_ASK] = (TOGETHER_INSTRUCTIONS, TOGETHER_CRITERIA)
    return asked


_ROLES_TOGETHER_FROM = 3


def build_roles(answers: dict[str, Choice], names: list[str], margins: Margins) -> RolePlan:
    """План по ответам CLM: роль принимается по тем же порогам, что и остальные выборы
    (``decide_margin``); не принятая роль — в ``unsure``, а не угаданная."""
    roles: dict[str, str] = {}
    unsure: list[str] = []
    for number, name in enumerate(names, start=1):
        choice = answers.get(f"{ROLE_ASK_PREFIX}_{number}")
        decision = (
            decide_margin(
                choice.probabilities, set(ROLE_CRITERIA), menu_open=False, margins=margins
            )
            if choice is not None
            else {}
        )
        if decision.get("act") == "take" and decision.get("key") in ROLES:
            roles[name] = str(decision["key"])
        else:
            logger.info(
                "router roles unsure number=%d answered=%s act=%s",
                number, choice is not None, decision.get("act") or "-",
            )
            unsure.append(name)
    together: bool | None = None
    pick = answers.get(TOGETHER_ASK)
    if pick is not None:
        decision = decide_margin(
            pick.probabilities, set(TOGETHER_CRITERIA), menu_open=False, margins=margins
        )
        if decision.get("act") == "take":
            together = decision.get("key") == "together"
    logger.info(
        "router roles taken=%d unsure=%d together=%s",
        len(roles), len(unsure), "-" if together is None else ("yes" if together else "no"),
    )
    return RolePlan(roles, tuple(unsure), together)


async def check_roles(
    ranker: Any, question: str, kinds: list[str], names: dict[str, str], sheets: dict[str, str],
    plan: RolePlan, margins: Margins, checks: tuple[ReferenceCheck, ...] = (),
) -> RolePlan:
    bases = [key for key, role in plan.roles.items() if role == ROLE_BASE]
    compared = [key for key, role in plan.roles.items() if role == ROLE_COMPARED]
    if plan.unsure or set(plan.roles) != set(names) or len(bases) != 1 or not compared:
        return plan
    if len(compared) > 1 and plan.together is None:
        return plan

    def described(key: str) -> str:
        return f"«{names[key]}»" + (f" на листе «{sheets[key]}»" if sheets.get(key) else "")

    group = "; ".join(described(key) for key in compared)
    actions = "; ".join(_ROLE_KIND_WORDS[kind] for kind in kinds if kind in _ROLE_KIND_WORDS)
    arrangement = "суммой перед операцией" if plan.together else "по отдельности"
    hypothesis = (
        f"Действие: {actions}. Сравниваемые значения (числители или уменьшаемые): "
        f"{group}, {arrangement}. База (знаменатель или вычитаемое): {described(bases[0])}."
    )
    verified = await confirm_reference(
        ranker, question, (*checks, ReferenceCheck("roles", "roles", hypothesis)), margins,
    )
    if verified == "yes":
        return plan
    return RolePlan(unsure=tuple(names), verification=verified)


# Подписи путей в меню, когда CLM не уверен (ответ человека разбирает код).
PATH_LABELS = {
    "metric": "значение показателя",
    "why": "почему значение такое и на что оно влияет",
    "compare": "сравнение книг, периодов или показателей",
    "row": "значение строки",
    "overview": "что в книге",
    "books": "список книг",
    "other": "другое или неясно",
    "pending": "незаконченная операция",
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


def _cut_menu(ask: dict[str, Any], cap: int) -> dict[str, Any]:
    """Показываем ``cap`` вариантов; остальные человек может назвать (``graph._parse_pick``)."""
    options = ask["options"]
    if len(options) > cap:
        ask.update(options=options[:cap], hidden=options[cap:], more=len(options) - cap)
    return ask


def row_place_ask(
    label: str, places: list[tuple[str, str]], *, cap: int
) -> dict[str, Any]:
    """Меню мест подписи: пункт — пара «лист, раздел»; ``places`` уже по алфавиту.

    Без «0»: место называют из списка, а «ничего из этого» — новый вопрос. Больше ``cap`` мест —
    лишние считаются в ``more``, текст меню просит назвать лист точнее.
    """
    options: list[dict[str, Any]] = []
    for number, (sheet, section) in enumerate(places, start=1):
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
    return _cut_menu(ask, cap)


def row_place_text(ask: dict[str, Any]) -> str:
    label = str(ask["options"][0].get("row") or "")
    lines = "\n".join(f"{item['n']}. {menu_label(item['label'])}" for item in ask["options"])
    text = f"Подпись «{label}» есть в нескольких местах книги. Какое нужно?\n\n{lines}"
    more = int(ask.get("more") or 0)
    if more:
        text += f"\nИ ещё {more} мест: назовите лист точнее."
    return text + "\n\nНапишите номер или название места."


# Выбор из вариантов, которые назвал код: один механизм на любой шаг хода. После ответа тот же
# вопрос идёт заново, а выбранное лежит в ``AgentState.picked`` под именем шага (``slot``).
CHOICE_ASK = "choice"


_MENU_LABEL_LIMIT = 200


def menu_label(text: str) -> str:
    """Подпись пункта одной строкой: имя раздела в книге бывает на полстраницы."""
    line = " ".join(text.split())
    return line if len(line) <= _MENU_LABEL_LIMIT else f"{line[:_MENU_LABEL_LIMIT].rstrip()}…"


def choice_ask(slot: str, options: list[dict[str, str]], *, cap: int) -> dict[str, Any]:
    """``options``: ``value`` - что вернуть шагу, ``label`` - имя варианта, ``note`` - пояснение,
    ``question`` - вопрос с уже внесённым выбором (пусто - исходный)."""
    ask: dict[str, Any] = {
        "kind": CHOICE_ASK,
        "slot": slot,
        "source": "clm",
        "options": [
            {"n": number, "kind": "choice", **option}
            for number, option in enumerate(options, start=1)
        ],
        "allow_none": False,
    }
    return _cut_menu(ask, cap)


def choice_text(head: str, ask: dict[str, Any]) -> str:
    lines = "\n".join(
        f"{item['n']}. {menu_label(item['label'])}"
        + (f" - {menu_label(item['note'])}" if item.get("note") else "")
        for item in ask["options"]
    )
    more = f"\nИ ещё {ask['more']}: назовите точнее." if ask.get("more") else ""
    return f"{head}\n\n{lines}{more}\n\nНапишите номер или название."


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
    """Части вопроса после первого показателя: список, который доживает до ответа и до паузы.

    ``more`` — названные показатели, которые ещё предстоит посчитать; ``unshown`` — названные,
    но не поместившиеся в потолок шагов (их ответ называет и даёт gap); ``stop`` — почему цикл
    встал, если не от «больше нет» (``STOP_CEILING`` / ``STOP_CLM_FAILED`` / ``STOP_UNSURE``).
    ``rows`` — подписи строк книги, названные в том же вопросе (фаза 6в, шаг 6); ``rows_unshown`` —
    строки сверх потолка. ``slots`` — слоты частей (``bind_slot``): предмет → имя слота → значения.
    ``ambiguous`` — слот → (предметы без значения, все значения): человека нужно спросить, ход
    не считает ничего (живёт только в ответе роутера, в паузу не пишется).
    Единственное место формата: пауза (``ask``) и выбор человека (``state.route``) читают и пишут
    его только здесь.
    """

    more: list[str] = field(default_factory=list)
    unshown: list[str] = field(default_factory=list)
    stop: str = ""
    rows: list[str] = field(default_factory=list)
    rows_unshown: list[str] = field(default_factory=list)
    slots: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    ambiguous: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)
    # Подписи строк, которые CLM считает самим первым показателем («Net debt / EBITDA» при
    # ``net_debt_ebitda``): не части вопроса, а меню «показатель или строка». Живёт только в ответе
    # роутера, в паузу не пишется.
    same_rows: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(
            self.more or self.unshown or self.stop or self.rows or self.rows_unshown or self.slots
        )

    def without(self, metric: str) -> MetricRest:
        """Список без показателя, выбранного первым (в меню человек взял один из названных)."""
        return replace(
            self,
            more=[key for key in self.more if key != metric],
            unshown=[key for key in self.unshown if key != metric],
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
        if self.rows:
            fields["metric_rows"] = list(self.rows)
        if self.rows_unshown:
            fields["metric_rows_unshown"] = list(self.rows_unshown)
        if self.slots:
            fields["metric_slots"] = {key: dict(value) for key, value in self.slots.items()}
        return fields

    @classmethod
    def from_ask(cls, ask: dict[str, Any]) -> MetricRest:
        """Читает ``to_ask``; пауза старого формата (``metric2``) — один элемент списка.

        Старый формат вызывающий отличает через ``legacy_metric2`` и пишет в лог.
        """
        more = [str(item) for item in ask.get("metrics") or [] if item]
        if not more and ask.get("metric2"):
            more = [str(ask["metric2"])]
        raw_slots = ask.get("metric_slots")
        slots: dict[str, dict[str, list[str]]] = {}
        if raw_slots is not None and not isinstance(raw_slots, dict):
            logger.warning("router part slots malformed type=%s", type(raw_slots).__name__)
        for subject, named in (raw_slots.items() if isinstance(raw_slots, dict) else []):
            if not isinstance(named, dict):
                logger.warning("router part slots malformed subject=%s", subject)
                continue
            slots[str(subject)] = {}
            for name, values in named.items():
                if isinstance(values, list):
                    slots[str(subject)][str(name)] = [str(item) for item in values]
                else:
                    # Строка не разбивается по символам: значение слота — список.
                    logger.warning("router part slots malformed subject=%s slot=%s", subject, name)
                    slots[str(subject)][str(name)] = []
        return cls(
            more=more,
            unshown=[str(item) for item in ask.get("metrics_unshown") or [] if item],
            stop=str(ask.get("metrics_stop") or ""),
            rows=[str(item) for item in ask.get("metric_rows") or [] if item],
            rows_unshown=[str(item) for item in ask.get("metric_rows_unshown") or [] if item],
            slots=slots,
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
    # Список готовых книг владельца, уже прочитанный в этом ходе (``None`` — не читался или не
    # получен: ``ready_failed``). Книги частей берут его отсюда, а не читают ещё раз.
    ready_books: list[dict[str, Any]] | None = None
    ready_failed: str = ""
    # Вид операции, названный CLM (``OPERATION_CRITERIA``), и исход решения: ``take`` (ключ взят,
    # в том числе ``none``), ``menu`` (не уверен), ``miss``, ``absent`` (вопроса не было).
    # Не взят — ``none``: операции нет.
    operation: str = OPERATION_NONE
    operation_act: str = "absent"


def _top_two(choice: Choice) -> tuple[float, float]:
    scores = sorted(choice.probabilities.values(), reverse=True)
    return (scores[0] if scores else 0.0, scores[1] if len(scores) > 1 else 0.0)


def build_route(
    answers: dict[str, Choice],
    definitions: dict[str, str],
    margins: Margins,
    metrics_skipped: str = "",
    kind_keys: set[str] | None = None,
) -> RouteChoice:
    """Собирает ``RouteChoice`` из ответов CLM; вопросов про метрики может не быть.

    ``metrics_skipped`` — причина, по которой их нет: путь «показатель» говорит о ней человеку.
    """
    kind = answers["kind"]
    kind_top, kind_second = _top_two(kind)
    then = decide_margin(
        answers["then"].probabilities, set(THEN_CRITERIA), menu_open=False, margins=margins
    )
    operation = OPERATION_NONE
    operation_act = "absent"
    operation_answer = answers.get("operation")
    if operation_answer is not None:
        decided = decide_margin(
            operation_answer.probabilities,
            set(OPERATION_CRITERIA),
            menu_open=False,
            margins=margins,
        )
        operation_act = str(decided["act"])
        if operation_act == "take" and decided["key"] in OPERATION_CRITERIA:
            operation = str(decided["key"])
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
            kind.probabilities,
            set(KIND_CRITERIA) if kind_keys is None else set(kind_keys),
            menu_open=False,
            margins=margins,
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
        operation=operation,
        operation_act=operation_act,
    )


def effective_act(decision: dict[str, Any]) -> tuple[str, str]:
    """Во что превращается решение роутера по ``kind``: ``(действие, ключ)``.

    Меню из одного пункта — выбирать нечего, это ``take`` этого пункта. Одно место для агента
    и для скрипта оценки, чтобы они не расходились. Остальное — как в решении, ключ пуст.
    """
    act = str(decision.get("act") or "")
    if not act:
        logger.warning("router decision without act")
        return "miss", ""
    if act == "take":
        key = str(decision.get("key") or "")
        if not key:
            logger.warning("router take without key")
            return "miss", ""
        return "take", key
    if act == "menu":
        keys = [key for key in decision.get("keys") or [] if key in PATH_LABELS]
        if len(keys) == 1:
            return "take", keys[0]
    return act, ""


def second_part(then: str) -> str:
    """Вторая часть вопроса: ``none`` («больше ничего не спрашивают») значит, что её нет."""
    return "" if then == "none" else then


def path_menu_ask(
    keys: list[str], *, then: str = "", rest: MetricRest | None = None, operation: str = ""
) -> dict[str, Any]:
    """Вопрос человеку, когда CLM не выбрал путь: ``keys`` — варианты не ниже порога меню.

    ``then`` и ``rest`` — что роутер понял в вопросе («и ICR»): пауза хранит это, чтобы
    выбранный путь «показатель» посчитал и остальные показатели. ``operation`` — вид операции,
    который CLM взял уверенно: без него ответ после меню потерял бы «во сколько мы выросли».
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
    if operation in OPERATION_CRITERIA and operation != OPERATION_NONE:
        ask["operation"] = operation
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
    return book_key(text)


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


def verbatim_hits(criteria: dict[str, str], question: str) -> list[tuple[int, int, str]]:
    """Вхождения id показателей в вопрос целым словом: ``(начало, конец, id)`` по порядку текста.

    Координаты — в ``_words(question)``. Имя внутри более длинного совпадения («DSCR» в
    «DSCR min») отдельным не считается. Единственное место этого правила: от него берут и список
    показателей (``verbatim_metrics``), и отрезки частей вопроса (``bind_slot``).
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
    return sorted(kept)


def verbatim_metrics(criteria: dict[str, str], question: str) -> list[str]:
    """Показатели, чей id стоит в вопросе целым словом, в порядке появления.

    Правило то же, что в ``judge_named`` (``bounded_label``), но только полное имя: у
    ``DSCR_MIN`` короткое «DSCR» его не называет (``verbatim_hits``). Только вопрос, без прошлого
    хода: «а за 2028?» не должно возвращать в список всё, о чём спрашивали раньше.
    """
    first_seen: dict[str, int] = {}
    for start, _end, key in verbatim_hits(criteria, question):
        first_seen.setdefault(key, start)
    return sorted(first_seen, key=first_seen.__getitem__)


def label_spans(question: str, label: str) -> list[tuple[int, int]]:
    """Где подпись строки стоит в вопросе целым словом: полная подпись, иначе без скобок.

    Координаты — в ``_words(question)``, как у ``verbatim_hits``. Короче трёх знаков подпись не
    ищется (те же пороги, что у поиска строки ``select._needle``).
    """
    haystack = _words(question)
    full = _words(label)
    if len(full) >= 3:
        spans = bounded_spans(haystack, full)
        if spans:
            return spans
    core = _words(re.sub(r"\([^()]*\)", " ", label))
    return bounded_spans(haystack, core) if len(core) >= 3 else []


# --- Часть вопроса = предмет + слоты (фаза 6в, шаг 6; docs/architecture.md §8) -----------------
SLOT_PERIOD = "period"
SLOT_BOOK = "book"
# Агрегат (минимум, среднее…) и условие (ниже 1.2) части: слова грамматики в ``aggregates``.
SLOT_AGGREGATE = "aggregate"
SLOT_CONDITION = "condition"
# Операция части (изменение, доля, разность, «впервые»): слова грамматики в ``operations``.
SLOT_OPERATION = "operation"
# Ссылка части на периоды условной части («в эти годы»): значение одно — ``same``.
SLOT_REFERENCE = "reference"
# Книги части сверх потолка бюджета (``Settings.part_books_limit``): не читаются, ответ называет.
SLOT_BOOK_OVER = "book_over"
VIA_OWN = "own"
VIA_SHARED = "shared"
VIA_ASKED = "asked"


@dataclass(frozen=True)
class Subject:
    """Предмет части вопроса: показатель или строка. ``start`` / ``end`` — отрезок в вопросе;
    предмет, названный по смыслу, отрезка не имеет."""

    id: str
    kind: str
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True)
class SlotValue:
    """Значение слота, найденное в вопросе: текст и место."""

    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Slot:
    """Слот части: имя, значения и откуда они взяты (``VIA_OWN`` / ``VIA_SHARED``)."""

    name: str
    values: tuple[str, ...]
    via: str


def bind_slot(
    name: str,
    subjects: list[Subject],
    values: list[SlotValue],
    *,
    breaks: list[int] | tuple[int, ...] = (),
    share_default: bool = True,
) -> tuple[dict[str, Slot], list[str]]:
    """Одно правило привязки слота к частям по положению в тексте: ``(слоты, без значения)``.

    Для любого слота (период, книга; режим, агрегат и условие придут следом) одно и то же:
    - вперёд: все значения стоят перед своими частями («За 2026 — DSCR, за 2027 — ICR»): значение
      открывает группу частей до следующего значения. Значений два и больше, форма чистая
      (значение, части, значение, части…); смешанная форма — как «иначе» ниже;
    - свой: значение закрывает группу частей, названных после предыдущего значения, и стоит
      после них («DSCR, ICR за 2027 и Revenue за 2030»: 2027 — DSCR и ICR, 2030 — Revenue).
      ``breaks`` — позиции слов-противопоставлений («а», «но»): группа не переходит через них;
    - значение без частей перед ним продолжает предыдущую группу («DSCR за 2026 и 2030»,
      «DSCR и ICR за 2026 и 2030»: каждая получает оба, это произведение);
    - общий: значение одно или все стоят до первой части («за 2030: …»): его получают части без
      своего. ``share_default=False`` (книга): общей бывает только та, что стоит до всех частей,
      иначе часть без своего значения остаётся без слота (читается из открытой), не спрашивается;
    - иначе часть без значения попадает во второй результат: человека спрашивают, не угадываем.
    Предмет без отрезка (названный по смыслу) своего значения не имеет. Значений нет — слота нет.
    """
    if not values:
        return {}, []
    ordered = sorted(values, key=lambda item: item.start)
    placed = sorted(
        (item for item in subjects if item.start is not None), key=lambda item: item.start or 0
    )
    forward = _forward(ordered, placed)
    if forward is not None:
        bound = {key: Slot(name, tuple(texts), VIA_OWN) for key, texts in forward.items()}
        return bound, [item.id for item in subjects if item.id not in bound]
    own: dict[str, list[str]] = {}
    head: list[str] = []
    pending: list[Subject] = []
    group: list[Subject] = []
    index = 0
    last_start: int | None = None
    for value in ordered:
        while index < len(placed) and (placed[index].start or 0) < value.start:
            start = placed[index].start or 0
            if pending and last_start is not None and any(last_start < b < start for b in breaks):
                pending = []
            pending.append(placed[index])
            last_start = start
            index += 1
        if pending:
            group, pending = pending, []
        elif not group:
            head.append(value.text)
            continue
        for subject in group:
            texts = own.setdefault(subject.id, [])
            if value.text not in texts:
                texts.append(value.text)
    distinct = list(dict.fromkeys(item.text for item in ordered))
    bound = {key: Slot(name, tuple(texts), VIA_OWN) for key, texts in own.items()}
    lacking = [item.id for item in subjects if item.id not in own]
    if head and own:
        # Значение до первой части при чужих значениях у остальных: чьё оно, неясно.
        return {}, [item.id for item in subjects]
    if lacking:
        if share_default and (len(distinct) == 1 or not own):
            for key in lacking:
                bound[key] = Slot(name, tuple(distinct), VIA_SHARED)
            return bound, []
        if not share_default:
            if head and not own:
                for key in lacking:
                    bound[key] = Slot(name, tuple(head), VIA_SHARED)
                return bound, []
            # Названо несколько разных значений, а у части своего нет: чьё оно, неясно.
            return (bound, lacking) if len(distinct) > 1 else (bound, [])
        return bound, lacking
    return bound, []


def _forward(
    ordered: list[SlotValue], placed: list[Subject]
) -> dict[str, list[str]] | None:
    """Форма «значение перед своей частью» ``(V S+)+`` (два значения и больше), иначе ``None``."""
    if len(ordered) < 2 or not placed:
        return None
    tokens = sorted(
        [(item.start, "v", item.text) for item in ordered]
        + [(item.start or 0, "s", item.id) for item in placed]
    )
    if tokens[0][1] != "v" or tokens[-1][1] != "s":
        return None
    if any(a[1] == "v" and b[1] == "v" for a, b in zip(tokens, tokens[1:], strict=False)):
        return None
    own: dict[str, list[str]] = {}
    current = ""
    for _start, kind, text in tokens:
        if kind == "v":
            current = text
        else:
            own.setdefault(text, []).append(current)
    return own


def book_spans(question: str, names: list[str]) -> list[SlotValue]:
    """Имена книг (файлы Excel) в вопросе с местом: значения слота «книга»."""
    haystack = _words(question)
    found: list[SlotValue] = []
    for name in names:
        spans = bounded_spans(haystack, _words(name))
        found.extend(SlotValue(name, start, end) for start, end in spans)
    return sorted(found, key=lambda item: item.start)


def named_books(question: str, names: list[str]) -> tuple[list[str], bool, str]:
    """Книги, названные в вопросе: ``(имена, точно ли, вопрос без них)``.

    Самое длинное имя на месте закрывает короткие внутри него. Без расширения имя точное, только
    если в нём несколько слов: «План» бывает и обычным словом вопроса, такую книгу предлагает меню.
    """
    by_text: dict[str, list[str]] = {}
    for name in dict.fromkeys(names):
        for text in {name, name.rsplit(".", 1)[0]}:
            by_text.setdefault(text, []).append(name)
    spans = sorted(book_spans(question, list(by_text)), key=lambda s: (s.start, -s.end))
    haystack, found, exact, end = _words(question), [], True, 0
    rest = ""
    for span in spans:
        if span.start < end:
            continue
        rest += haystack[end:span.start] + " "
        end = span.end
        found.extend(by_text[span.text])
        exact = exact and (span.text in names or len(_words(span.text).split()) > 1)
    rest = " ".join((rest + haystack[end:]).split())
    return list(dict.fromkeys(found)), exact, rest.strip(" .,:;!?«»\"'()-")


def period_values(question: str) -> list[SlotValue]:
    """Периоды вопроса (годы, кварталы, диапазоны лет) с местом: значения слота «период»."""
    return [SlotValue(text, start, end) for text, start, end in period_spans(_words(question))]


def rows_beside_metrics(
    metric_spans: list[tuple[int, int]], rows: list[tuple[str, int, int]]
) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Строки, чей отрезок не пересекает отрезков показателей: ``(оставленные, отброшенные)``.

    «DSCR» в «DSCR P50» — показатель, а не строка «DSCR - P99»: пересечение отдаёт вопрос меню
    «показатель или строка» (``metric_or_row_ask``), а не смешанному пути. Строка одна на
    подпись: повтор подписи в вопросе берётся первым вхождением, не пересекающим показатели.
    """
    kept: list[tuple[str, int, int]] = []
    dropped: list[str] = []
    for label, start, end in rows:
        if any(start < other_end and other_start < end for other_start, other_end in metric_spans):
            if label not in dropped:
                dropped.append(label)
            continue
        if all(item[0] != label for item in kept):
            kept.append((label, start, end))
    return kept, [label for label in dropped if all(item[0] != label for item in kept)]


def without_nested_labels(
    rows: list[tuple[str, int, int]],
) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Вхождения подписей без тех, что лежат внутри вхождения другой, более длинной подписи.

    «Net debt» внутри «Net debt / EBITDA» — слова той же подписи, а не вторая часть вопроса;
    отдельное вхождение «Net debt» дальше по тексту остаётся. Возвращает ``(вхождения, подписи,
    у которых не осталось ни одного)``.
    """
    kept = [
        (label, start, end)
        for label, start, end in rows
        if not any(
            other != label and other_start <= start and end <= other_end
            for other, other_start, other_end in rows
        )
    ]
    left = {label for label, _s, _e in kept}
    return kept, list(dict.fromkeys(label for label, _s, _e in rows if label not in left))


def label_may_name_metric(label: str, metric: str) -> bool:
    """Подпись делит с ключом показателя слово (три буквы и больше): тогда CLM стоит спросить.

    Не решение, а отбор: решает CLM (``check_metrics_named``). «Total Revenue» не делит слов с
    ``net_debt_ebitda`` и CLM не тратится; «Net debt» делит и проверяется.
    """
    words = {word for word in re.split(r"[^\w]+", _words(label)) if len(word) >= 3}
    parts = {part for part in _words(metric).split() if len(part) >= 3}
    return bool(words & parts)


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


# Вопрос просит расчёт по методике каталога: готовая строка книги его не заменяет.
_METHODOLOGY = re.compile(
    r"(?<!\w)(?:посчита\w*|рассчита\w*|расчёт\w*|расчет\w*|вычисл\w*|методик\w*|"
    r"по\s+формуле|calculate|compute|methodolog\w*)(?!\w)",
    re.IGNORECASE,
)


def asks_methodology(question: str) -> bool:
    """В вопросе слово расчёта по методике (закрытый список): готовой строкой не отвечаем."""
    return bool(_METHODOLOGY.search(question))


def ready_row_label(
    criteria: dict[str, str],
    metric: str,
    named: list[dict[str, Any]],
    known: Iterable[str] = (),
    *,
    on_sheet: bool = False,
) -> str:
    """Подпись готовой строки книги, если она одна и равна имени показателя целиком, иначе ``""``.

    Равенство, а не вхождение («DSCR covenant minimum» — другая строка): подпись совпадает с
    именем показателя каталога (``metric_names``, тот же ``_words``, что у меню «показатель или
    строка»). Строка одна — одна пара (лист, ключ): несколько мест — меню, а не выбор за человека.
    ``on_sheet``: ``named`` — все строки названного листа, а не названные в вопросе: чужие подписи
    листа готовой строке не мешают, берутся только равные имени показателя.
    """
    names = set(metric_names(criteria, metric, known))
    exact = [row for row in named if _words(str(row.get("label") or "")) in names]
    if not exact:
        return ""
    labels = {_words(str(row.get("label") or "")) for row in exact}
    places = {(str(row.get("sheet") or ""), str(row.get("row_key") or "")) for row in exact}
    if len(labels) != 1 or len(places) != 1 or (not on_sheet and len(named) != len(exact)):
        return ""
    return str(exact[0].get("label") or "").strip()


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
