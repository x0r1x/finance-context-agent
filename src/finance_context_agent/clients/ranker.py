"""CLM choice client. The body is the TypeSafe system-one request."""

from __future__ import annotations

import json
import logging
import re
import ssl
from dataclasses import dataclass
from typing import Any

import httpx

from finance_context_agent.clients.gateway import GatewayAuth
from finance_context_agent.clients.llm import ModelError, post_model
from finance_context_agent.settings import Settings, field_default

HOLD_FLOOR = 0.80
LIST_FLOOR = 0.75
# Не больше вариантов в одном вопросе-выборе протокола /v1/systemone.
MAX_OPTIONS = 26

logger = logging.getLogger(__name__)


class RankerSchemaError(ModelError):
    """Ответ CLM пришёл, но не соответствует контракту выбора."""


@dataclass(frozen=True)
class Margins:
    """Пороги решений по ответу CLM: единственное место, где они лежат.

    Значений по умолчанию нет: числа и их проверки живут только в ``Settings``
    (RANKER_PICK_FLOOR, RANKER_PICK_GAP, RANKER_MENU_FLOOR, RANKER_MENU_CAP), ``Margins``
    строится через ``from_settings``. Агент и скрипт оценки берут пороги из одного ``Settings``.
    """

    pick_floor: float
    pick_gap: float
    menu_floor: float
    menu_cap: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Margins:
        return cls(
            pick_floor=settings.ranker_pick_floor,
            pick_gap=settings.ranker_pick_gap,
            menu_floor=settings.ranker_menu_floor,
            menu_cap=settings.ranker_menu_cap,
        )


class TooManyOptionsError(ModelError):
    """В вопросе больше MAX_OPTIONS вариантов: запрос не отправлялся, ошибка на стороне агента."""


_INSTRUCTIONS = "Какой один пункт просит реплика?"
_ACT_INSTRUCTIONS = "Что просит реплика?"
_ACT_VALUES = "Одно число или ряд по периодам."
_ACT_SHEETS = "Какие есть строки и на каких они листах."
_HOLD_INSTRUCTIONS = "Что сделать с ответом?"
_HOLD_CELL = "Найти число или ряд одной строки."
_HOLD_HOLD = "Книга выбрана. Число не спрашивали."


class Choice:
    def __init__(
        self,
        key: str,
        probabilities: dict[str, float],
        sheets: float | None = None,
        hold: float | None = None,
    ) -> None:
        self.key = key
        self.probabilities = probabilities
        self.sheets = sheets
        self.hold = hold


class RankerClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        client: httpx.AsyncClient | None = None,
        *,
        margins: Margins,
        timeout: float | None = None,
        tls_context: ssl.SSLContext | None = None,
    ) -> None:
        self._margins = margins
        self._url = base_url.rstrip("/")
        self._model = model
        self._gateway = GatewayAuth(api_key)
        seconds = field_default("parser_timeout_sec") if timeout is None else timeout
        if client is not None and tls_context is not None:
            raise ValueError("Configure TLS on the supplied HTTP client")
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(float(seconds)),
            verify=tls_context if tls_context is not None else True,
        )
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def choose(
        self, state: str, criteria: dict[str, str], *, ask_act: bool = False, ask_hold: bool = False
    ) -> Choice:
        if len(criteria) > MAX_OPTIONS:
            # Протокол /v1/systemone (vLLM structured decisions) подписывает варианты буквами A–Z
            # и отвечает 400 на большее число. Не шлём заведомо отклонённый запрос.
            logger.warning("ranker too many options count=%d limit=%d", len(criteria), MAX_OPTIONS)
            raise TooManyOptionsError("too_many_options")
        questions: dict[str, Any] = {
            "pick": {
                "type": "choice",
                "instructions": _INSTRUCTIONS,
                "criteria": criteria,
            }
        }
        if ask_act:
            questions["act"] = {
                "type": "choice",
                "instructions": _ACT_INSTRUCTIONS,
                "criteria": {"values": _ACT_VALUES, "sheets": _ACT_SHEETS},
            }
        if ask_hold:
            questions["hold"] = {
                "type": "choice",
                "instructions": _HOLD_INSTRUCTIONS,
                "criteria": {"cell": _HOLD_CELL, "hold": _HOLD_HOLD},
            }
        body = await self._post(state, questions)
        choice = _choice(body, criteria)
        if ask_act:
            choice.sheets = _sheets(body)
        if ask_hold:
            choice.hold = _hold(body)
        logged = choice.key
        if ask_act and choice.sheets is not None and choice.sheets >= LIST_FLOOR:
            logged = "sheets"
        elif _prints_hold(ask_hold, choice, self._margins):
            logged = "hold"
        logger.info("ranker post %s %s", self._url, logged)
        return choice

    async def choose_many(
        self, state: str, questions: dict[str, tuple[str, dict[str, str]]]
    ) -> dict[str, Choice]:
        """Несколько вопросов-выборов одним запросом: ``{имя: (инструкция, варианты)}``."""
        for name, (_instructions, criteria) in questions.items():
            if len(criteria) > MAX_OPTIONS:
                logger.warning(
                    "ranker too many options question=%s count=%d limit=%d",
                    name,
                    len(criteria),
                    MAX_OPTIONS,
                )
                raise TooManyOptionsError("too_many_options")
        try:
            body = await self._post(
                state,
                {
                    name: {"type": "choice", "instructions": instructions, "criteria": criteria}
                    for name, (instructions, criteria) in questions.items()
                },
            )
            answers = {
                name: _choice(body, criteria, name)
                for name, (_text, criteria) in questions.items()
            }
        except ModelError as exc:
            logger.warning(
                "ranker choose_many failed questions=%s options=%s type=%s status=%s "
                "error=%s detail=%s",
                "+".join(questions),
                ",".join(str(len(criteria)) for _text, criteria in questions.values()),
                type(exc).__name__,
                getattr(exc, "status", None),
                exc,
                self._gateway.redact(_detail(exc)),
            )
            raise
        logger.info("ranker post %s %s", self._url, "+".join(questions))
        return answers

    async def _post(self, state: str, questions: dict[str, Any]) -> Any:
        payload = {"model": self._model, "state": state, "questions": questions}
        response = await post_model(self._client, self._url, payload, self._gateway)
        if not response.is_success:
            raise ModelError(
                str(response.status_code),
                status=response.status_code,
                body=self._gateway.response_body(response.text),
            )
        try:
            return response.json()
        except ValueError:
            # Тело не JSON (страница прокси, обрезанный ответ): это сбой CLM, а не ошибка агента.
            logger.warning("ranker bad json status=%d", response.status_code)
            raise ModelError(
                "ranker bad json",
                status=response.status_code,
                body=self._gateway.response_body(response.text),
            ) from None


_SAFE = re.compile(r"[\w.\-]{1,40}")


def _safe(value: Any) -> str:
    """Короткий структурный токен (имя типа, кода, поля); свободный текст не пропускаем."""
    text = str(value)
    return text if _SAFE.fullmatch(text) else "?"


def _detail(exc: ModelError) -> str:
    """Структура тела отказа для лога: ``type``, ``code``, ``detail[].type`` и ``loc``.

    Тело 422 у pydantic и vLLM может повторять запрос, а в нём вопрос пользователя, поэтому
    свободный текст не логируем. Не JSON (или обрезанный) — только длина.
    """
    body = str(getattr(exc, "body", "") or "")
    try:
        data = json.loads(body)
    except ValueError:
        return f"non_json len={len(body)}"
    if not isinstance(data, dict):
        return f"json_{type(data).__name__} len={len(body)}"
    parts = [f"{key}={_safe(data[key])}" for key in ("type", "code") if key in data]
    items = data.get("detail")
    for item in (items if isinstance(items, list) else [])[:5]:
        if isinstance(item, dict):
            loc = item.get("loc")
            where = ".".join(_safe(x) for x in loc[:6]) if isinstance(loc, list) else "-"
            parts.append(f"detail={_safe(item.get('type', '-'))}@{where}")
    return " ".join(parts) or f"json_keys={','.join(_safe(k) for k in list(data)[:8])}"


def decide_margin(
    probabilities: dict[str, float],
    keys: set[str],
    *,
    menu_open: bool,
    margins: Margins,
) -> dict[str, Any]:
    """Take a winner, keep an open menu, or offer the rows that cleared the floor."""
    if not probabilities:
        return {"act": "again"} if menu_open else {"act": "miss"}
    ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    winner, best = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0.0
    if best >= margins.pick_floor and best - second >= margins.pick_gap:
        return {"act": "take", "key": str(winner)}
    if menu_open:
        return {"act": "again"}
    ranked = [str(key) for key, score in ordered if key in keys and score >= margins.menu_floor]
    if ranked:
        return {"act": "menu", "keys": ranked[: margins.menu_cap]}
    return {"act": "miss"}


def _prints_hold(ask_hold: bool, choice: Choice, margins: Margins) -> bool:
    """The introduction is printed only when the row choice itself missed."""
    if not ask_hold or choice.hold is None or choice.hold < HOLD_FLOOR:
        return False
    decision = decide_margin(choice.probabilities, set(), menu_open=False, margins=margins)
    return decision.get("act") == "miss"


def _probability(score: Any, name: str) -> float:
    """Вероятность из ответа CLM: число (не bool), конечное, в [0, 1]; иначе ``ModelError``.

    ``name`` — ключ варианта для лога (не текст вопроса). Сумму не проверяем: протокол её не
    обещает (``docs/architecture.md`` §8), а у вопроса ``act``/``hold`` отдаются отдельные
    оценки, а не распределение.
    """
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise RankerSchemaError("ranker schema")
    try:
        value = float(score)
    except OverflowError:
        # Целое из JSON больше float: тоже число вне [0, 1], а не сбой агента.
        value = float("inf")
    # NaN и inf не проходят это сравнение, отдельная проверка не нужна.
    if not 0.0 <= value <= 1.0:
        logger.warning("ranker bad probability reason=out_of_range name=%s", name)
        raise RankerSchemaError("ranker schema")
    return value


def _choice(body: Any, criteria: dict[str, str], name: str = "pick") -> Choice:
    pick = _pick(body, name)
    key = pick.get("choice")
    raw = pick.get("probabilities")
    if not isinstance(key, str) or key not in criteria or not isinstance(raw, dict):
        raise RankerSchemaError("ranker schema")
    probabilities: dict[str, float] = {}
    for name, score in raw.items():
        if name not in criteria:
            raise RankerSchemaError("ranker schema")
        probabilities[str(name)] = _probability(score, str(name))
    if key not in probabilities:
        raise RankerSchemaError("ranker schema")
    return Choice(key, probabilities)


def _scored(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise RankerSchemaError("ranker schema")
    scored = body.get("questions")
    if not isinstance(scored, dict):
        scored = body.get("answers")
    if not isinstance(scored, dict):
        raise RankerSchemaError("ranker schema")
    return scored


def _pick(body: Any, name: str = "pick") -> dict[str, Any]:
    pick = _scored(body).get(name)
    if not isinstance(pick, dict):
        raise RankerSchemaError("ranker schema")
    return pick


def _sheets(body: Any) -> float:
    act = _scored(body).get("act")
    if not isinstance(act, dict):
        raise RankerSchemaError("ranker schema")
    return _named_score(act, "sheets")


def _hold(body: Any) -> float:
    hold = _scored(body).get("hold")
    if not isinstance(hold, dict):
        raise RankerSchemaError("ranker schema")
    return _named_score(hold, "hold")


def _named_score(question: dict[str, Any], name: str) -> float:
    raw = question.get("probabilities")
    if not isinstance(raw, dict):
        raise RankerSchemaError("ranker schema")
    return _probability(raw.get(name), name)
