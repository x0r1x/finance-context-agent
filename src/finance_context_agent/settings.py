"""Process settings. Postgres and SQLite are not configured."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from finance_context_agent.clients.gateway import normalize_gateway_key

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_BLANK_INTS = (
    "port",
    "checkpoint_ttl_minutes",
    "lock_ttl_sec",
    "recursion_limit",
    "content_budget",
    "clarify_budget",
    "observation_cap",
    "catalog_search_limit",
    "precedent_depth",
    "dependent_depth",
    "trace_deep_depth",
    "trace_chain_rows",
    "trace_chain_inputs",
    "max_dependent_rows",
    "dependent_observation_limit",
    "compare_books_max",
    "ranker_menu_cap",
    "why_findings_shown",
    "prior_turns",
    "pending_op_ttl_sec",
)
_BLANK_FLOATS = (
    "parser_timeout_sec",
    "fas_timeout_sec",
    "fas_wait_sec",
    "llm_timeout_sec",
    "llm_temperature",
    "ranker_timeout_sec",
    "ranker_pick_floor",
    "ranker_pick_gap",
    "ranker_menu_floor",
    "row_verify_floor",
    "row_verify_sure",
    "follow_floor",
    "why_direction_floor",
    "metric_named_floor",
    "metric_ask_floor",
    "pick_words_floor",
    "pick_zero_floor",
    "intake_wait_sec",
    "intake_poll_sec",
    "op_wait_sec",
)
_BLANK_BOOLS = (
    "checkpoint_refresh_on_read",
    "langgraph_strict_msgpack",
    "auth_disabled",
    "router_enabled",
)
_BLANK_STRINGS = (
    "redis_url",
    "parser_base_url",
    "fas_base_url",
    "llm_base_url",
    "tls_cert_path",
    "llm_model",
    "host",
    "ranker_base_url",
    "ranker_model",
    "client_key_openwebui",
    "client_key_librechat",
    "user_header",
    "thread_header",
    "openwebui_base_url",
    "openwebui_api_key",
)


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def normalize_base_url(url: str, *, rewrite_loopback_to: str | None = None) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    if path == "":
        path = "/v1"
    netloc = parts.netloc
    host = parts.hostname
    if rewrite_loopback_to and host in _LOOPBACK:
        userinfo = ""
        if parts.username:
            userinfo += parts.username
            if parts.password is not None:
                userinfo += f":{parts.password}"
            userinfo += "@"
        hostport = rewrite_loopback_to
        if parts.port is not None:
            hostport = f"{hostport}:{parts.port}"
        netloc = f"{userinfo}{hostport}"
    return urlunsplit((parts.scheme, netloc, path, parts.query, parts.fragment))


def rewrite_loopback_host(url: str, *, rewrite_loopback_to: str | None = None) -> str:
    """Replace a loopback host and leave the path alone.

    Parser routes are joined onto the base, including ``/readyz``. An empty
    path must stay empty. ``normalize_base_url`` is for the model base, where
    an empty path means ``/v1``.
    """
    stripped = url.strip()
    if not rewrite_loopback_to:
        return stripped
    parts = urlsplit(stripped)
    if parts.hostname not in _LOOPBACK:
        return stripped
    userinfo = ""
    if parts.username:
        userinfo += parts.username
        if parts.password is not None:
            userinfo += f":{parts.password}"
        userinfo += "@"
    hostport = rewrite_loopback_to
    if parts.port is not None:
        hostport = f"{hostport}:{parts.port}"
    netloc = f"{userinfo}{hostport}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    redis_url: str = "redis://localhost:6379/0"
    parser_base_url: str = "http://127.0.0.1:8080"
    parser_api_key: str = Field(default="", repr=False)
    parser_timeout_sec: float = Field(default=15, gt=0)
    # Сервис анализа. Пустой адрес: сервис выключен, агент отвечает только по строкам книги.
    fas_base_url: str = ""
    fas_api_key: str = Field(default="", repr=False)
    # Один HTTP-запрос и общий срок вызова с повторами (ожидание загрузки книги), секунды.
    # Сервис держит запрос до 10 с (SYNC_DEADLINE_MS), а анализ до 20 с (LOAD_SYNC_SEC):
    # таймаут запроса должен быть больше, иначе httpx оборвёт ожидание раньше ответа 504.
    # Загрузка большой книги занимала больше 38 с, поэтому общий срок 60 с, как INTAKE_WAIT_SEC.
    fas_timeout_sec: float = Field(default=30, gt=0)
    fas_wait_sec: float = Field(default=60, gt=0)
    # Сколько других книг сравнивается с открытой за один вопрос. Расчёт по каждой книге
    # идёт последовательно, до FAS_WAIT_SEC на книгу: если худший случай не укладывается в
    # LOCK_TTL_SEC, действует урезанный ``compare_books_limit()``, агент всё равно стартует.
    compare_books_max: int = Field(default=4, ge=1)
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_api_key: str = Field(default="", repr=False)
    # PEM с доверенными CA только для двух модельных клиентов.
    tls_cert_path: str = ""
    llm_model: str = "local"
    llm_timeout_sec: float = Field(default=60, gt=0)
    llm_temperature: float = Field(default=0, ge=0, le=2)
    # thinking.type для коротких вызовов аналитика; пусто - поле не шлём
    llm_quick_thinking: str = ""
    # Назначение только новым диалогам. В существующем выбор хранится в чекпоинте.
    agent_engine: Literal["legacy", "v2"] = "legacy"
    # Только legacy: вопрос по открытой книге можно передать аналитику сразу.
    analyst_direct: bool = False
    host: str = "0.0.0.0"
    port: int = 8090
    checkpoint_ttl_minutes: int = Field(default=1440, ge=1)
    checkpoint_refresh_on_read: bool = True
    lock_ttl_sec: int = Field(default=900, ge=1)
    recursion_limit: int = Field(default=40, ge=1)
    content_budget: int = Field(default=4, ge=1)
    clarify_budget: int = Field(default=2, ge=1)
    observation_cap: int = Field(default=48, ge=1, le=48)
    catalog_search_limit: int = Field(default=32, ge=1, le=100)
    precedent_depth: int = Field(default=2, ge=0, le=3)
    dependent_depth: int = Field(default=2, ge=1, le=3)
    # Цепочка «откуда цифра» (фаза 6в, шаг 8): глубина обхода входов одним вызовом парсера
    # (парсер принимает до 32), сколько строк цепочки названо в ответе и у скольки входов
    # показателя сервиса анализа цепочка идёт отдельной трассой парсера (``chain_worst``).
    trace_deep_depth: int = Field(default=8, ge=2, le=32)
    trace_chain_rows: int = Field(default=12, ge=1, le=40)
    trace_chain_inputs: int = Field(default=3, ge=1, le=8)
    max_dependent_rows: int = Field(default=4, ge=1, le=8)
    # Ряд годовой модели (12-24 года) целиком: иначе таблица трассы обрывается на 8-м периоде.
    dependent_observation_limit: int = Field(default=24, ge=1, le=48)
    langgraph_strict_msgpack: bool = True
    ranker_base_url: str = "http://127.0.0.1:8700/v1/systemone"
    ranker_api_key: str = Field(default="", repr=False)
    ranker_model: str = "clm-latest"
    ranker_timeout_sec: float = Field(default=60, gt=0)
    # Пороги решений по ответу CLM (docs/architecture.md §8): ручки поведения, подстраиваются
    # на банковской CLM после прогона scripts/router_eval.py без релиза. Значения по умолчанию.
    ranker_pick_floor: float = Field(default=0.55, ge=0, le=1)
    ranker_pick_gap: float = Field(default=0.15, ge=0, le=1)
    ranker_menu_floor: float = Field(default=0.25, ge=0, le=1)
    # Верхний предел — MAX_OPTIONS (клиент CLM), он проверяется в ``check_ranker_margins``.
    ranker_menu_cap: int = Field(default=8, ge=1)
    # Строка по смыслу (фаза 6б): строку, выбранную CLM, принимаем, если ответ «да» на вопрос
    # «есть ли такая строка» не ниже этого числа. Замер на настроечной части: у всех 23 верных
    # выборов p(yes) не ниже 0,257, у 3 из 6 отсутствующих строк ниже 0,25 (docs/roadmap.md).
    row_verify_floor: float = Field(default=0.25, ge=0, le=1)
    # Верхняя граница проверки строки по смыслу: от этого числа «да» — ответ без переспроса, между
    # ``row_verify_floor`` и этим числом человека спрашивают («Вы про «X»?»), ниже нижней — «строки
    # нет». Замер — .tmp/eval-out/rowsel-ctx-verify-tune3.jsonl (tune3, 30 вопросов без совпадения
    # по словам): при 0,6 ответом идут 5 верных из 16 и 0 неверных из 14, при 0,5 проходит один
    # неверный.
    row_verify_sure: float = Field(default=0.6, ge=0, le=1)
    # Прошлый ход (фаза 6б, шаги 3–4): идёт в текст роутера и поиска строки, если вероятность
    # ответа «да» на вопрос «продолжает ли вопрос прошлый» не ниже этого числа. Замер на tune3
    # (76 вопросов, d1-3B): при 0,2 верный вид 51, неверно принятых 11 (docs/roadmap.md).
    follow_floor: float = Field(default=0.2, ge=0, le=1)
    # Вопрос «почему» про строку: направление трассы (из чего считается или на что влияет)
    # принимается, если вероятность выбранного CLM варианта не ниже этого числа, иначе человеку
    # показывается меню из двух пунктов. Начальное значение, замер — .tmp/whydir.
    why_direction_floor: float = Field(default=0.8, ge=0, le=1)
    # Показатель, который взял роутер, принимается, только если он назван в вопросе (фаза 6в):
    # имя целым словом, иначе вопрос CLM «назван ли показатель». ``p(yes)`` не ниже
    # ``metric_named_floor``: назван. От ``metric_ask_floor`` до него: человеку меню показателя.
    # Ниже: не назван, показатель отброшен. Замер на d1 (tune3, tune4, tune6v) — .tmp/grounding,
    # docs/architecture.md §8.
    metric_named_floor: float = Field(default=0.6, ge=0, le=1)
    metric_ask_floor: float = Field(default=0.3, ge=0, le=1)
    # Ответ на меню словами («строку», «первое»): CLM выбирает пункт меню, пункт принимается, если
    # его вероятность не ниже этого числа. Не замерено. 0,5: выбранный пункт весит больше всех
    # остальных вместе (в том числе «это новый вопрос»), поэтому двусмысленное «показатель» при
    # двух показателях в меню не станет выбором. Неверный выбор хуже лишнего переспроса.
    pick_words_floor: float = Field(default=0.5, ge=0, le=1)
    # «0» («ничего из этого») словами принимается строже остальных пунктов: CLM сваливает в него
    # неуверенные ответы. Замер на d1-3B (12 настоящих «ни один»): при 0,9 принято 7 из 12 и 0
    # ложных; при 0,85 — 10 из 12, но один ложный («показатель», p 0,885). Ниже — новый вопрос.
    pick_zero_floor: float = Field(default=0.9, ge=0, le=1)
    # Сколько последних ходов книги помнит роутер (``AgentState.prior_turns``). 1 замерено на
    # настроечной части, больше 1 не замерено. 0: прошлый ход не используется вовсе.
    prior_turns: int = Field(default=1, ge=0)
    reference_semantic_menu_enabled: bool = True
    reference_crosscheck_enabled: bool = True
    # Сколько замечаний сервиса анализа показано в ответе «почему»; остальные считаются.
    why_findings_shown: int = Field(default=5, ge=1)
    # Путь вопроса выбирает CLM (docs/architecture.md §8). Выключен: работают правила по словам.
    # Выключен по умолчанию: включаем по решению с лидом после замера «с роутером и без»
    # на новой контрольной части (docs/roadmap.md, фаза 6, проверка).
    router_enabled: bool = False
    # Ключи клиентов чата. Пустой ключ клиента не принимается.
    client_key_openwebui: str = ""
    client_key_librechat: str = ""
    # Только для локальной отладки: ключ не проверяется, клиент = local.
    auth_disabled: bool = False
    user_header: str = "X-User-Id"
    thread_header: str = "X-Thread-Id"
    # Приём файлов из чата. Пустые адрес и ключ Open WebUI: файлы Open WebUI не берём.
    openwebui_base_url: str = ""
    openwebui_api_key: str = ""
    # Сколько секунд ждать готовности загруженной книги и как часто спрашивать парсер.
    intake_wait_sec: float = Field(default=60, ge=0)
    intake_poll_sec: float = Field(default=2, gt=0)
    # Сколько ждать уже принятую операцию внутри хода (§4, §11). Дольше блокировки нельзя:
    # ход не успеет отпустить чат. Ровно lock_ttl_sec тоже нельзя.
    op_wait_sec: float = Field(default=60, gt=0)
    # Сколько помним pending_op. Ровно этот срок ещё не истёк (сравнение строгое).
    pending_op_ttl_sec: int = Field(default=86400, ge=1)

    @field_validator("parser_api_key", "fas_api_key", "llm_api_key", "ranker_api_key")
    @classmethod
    def validate_gateway_key(cls, value: str) -> str:
        return normalize_gateway_key(value)

    @field_validator(*_BLANK_STRINGS, mode="before")
    @classmethod
    def blank_string_keeps_default(cls, value: object, info: ValidationInfo) -> object:
        if _blank(value):
            return cls.model_fields[info.field_name].default
        return value

    @field_validator(*_BLANK_INTS, *_BLANK_FLOATS, *_BLANK_BOOLS, mode="before")
    @classmethod
    def blank_value_keeps_default(cls, value: object, info: ValidationInfo) -> object:
        if _blank(value):
            return cls.model_fields[info.field_name].default
        return value

    def _compare_books_io(self, books: int) -> float:
        """Ratios, карточка, список книг, поиск и одна страница строк для меню."""
        return (
            (books + 2) * self.fas_wait_sec
            + 2 * self.parser_timeout_sec
            + books * (self.parser_timeout_sec + self.ranker_timeout_sec)
        )

    def compare_books_worst(
        self,
        books: int,
        *,
        catalog_cold: bool = True,
        router_steps: int = 2,
        menu_reply: bool = False,
    ) -> float:
        """Оценка одного хода, а не суммы хода и следующего ответа на меню.

        В обычном ходе есть проверка темы. Роутер добавляет проверку прошлого хода,
        выбор пути, один шаг «какой ещё показатель», пакет «назван ли» и холодный каталог FAS.
        Выбор пути и шаг поиска могут стоить по два запроса CLM.
        Ответ на меню получает отдельную блокировку: там только разбор ответа словами,
        без проверки темы и нового выбора пути. При старте считаем холодный большой каталог.
        """
        base = self._compare_books_io(books)
        if menu_reply or not self.router_enabled:
            return base + self.ranker_timeout_sec
        calls = 2 + int(bool(self.prior_turns)) + 2 * router_steps
        return (
            base
            + calls * self.ranker_timeout_sec
            + (self.fas_wait_sec if catalog_cold else 0)
        )

    def reference_worst(self) -> float:
        """Cold router budget, axis read and bounded semantic/role validation."""
        return self.compare_books_worst(0) + self.parser_timeout_sec + 4 * self.ranker_timeout_sec

    def reference_part_timeout(self) -> float:
        """A narrow row part gets one capped resolution and one capped reading."""
        # Потолок рассчитан на RANKER_TIMEOUT_SEC=60 и растёт вместе с ним: CLM бывает медленной.
        return max(min(50.0, self.ranker_timeout_sec), self.ranker_timeout_sec * 5 / 6)

    def compare_books_limit(self, *, catalog_cold: bool = True, router_steps: int = 2) -> int:
        """Действующий лимит других книг: наибольшее n до ``compare_books_max``, при котором
        худший случай короче блокировки чата. 0 — сравнение книг выключено."""
        limit = 0
        for books in range(1, self.compare_books_max + 1):
            estimate = self.compare_books_worst(
                books, catalog_cold=catalog_cold, router_steps=router_steps
            )
            if estimate >= self.lock_ttl_sec:
                break
            limit = books
        return limit

    def rows_worst(self, rows: int) -> float:
        """Добавка к худшему случаю хода за ``rows`` строк рядом с показателями, секунды.

        Строки названы в том же вопросе (фаза 6в, шаг 6) и читаются после показателей. Слагаемые:
        каталог строк читается ещё раз для части-строки (PARSER_TIMEOUT_SEC; первая страница
        каталога для меню «показатель или строка» уже в основе); на каждую строку: выбор аспекта
        (RANKER_TIMEOUT_SEC), проверка «не название ли это показателя» (RANKER_TIMEOUT_SEC) и
        три обращения к парсеру (оси периодов, ячейки, контекст книги для одиночных значений:
        PARSER_TIMEOUT_SEC); при нескольких местах ещё одно ограниченное меню применимости.
        """
        if rows <= 0:
            return 0.0
        return self.parser_timeout_sec + rows * (
            2 * self.ranker_timeout_sec + 3 * self.parser_timeout_sec + self.row_agreement_timeout()
        )

    def books_worst(self, books: int) -> float:
        """Добавка к худшему случаю хода за ``books`` других книг в частях вопроса, секунды.

        Части читаются из названных книг (фаза 6в, шаг 6, слот «книга»). Слагаемые: список готовых
        книг парсера читает основа (``metric_list_worst``); на каждую книгу поиск «в сборке»
        (PARSER_TIMEOUT_SEC), выбор CLM среди нескольких совпадений (RANKER_TIMEOUT_SEC), один
        ``ratios`` на все её показатели (FAS_WAIT_SEC: сбой не повторяется по одному) и каталог
        строк, если среди частей этой книги есть строка (PARSER_TIMEOUT_SEC). Чтение самих строк
        другой книги считает ``rows_worst``.
        """
        if books <= 0:
            return 0.0
        return books * (
            self.parser_timeout_sec
            + self.ranker_timeout_sec
            + self.fas_wait_sec
            + self.parser_timeout_sec
        )

    def row_agreement_timeout(self) -> float:
        """Малое меню CLM: одно решение или пакет на 2–3 места."""
        # Потолок рассчитан на RANKER_TIMEOUT_SEC=60 и растёт вместе с ним: CLM бывает медленной.
        return max(min(20.0, self.ranker_timeout_sec), self.ranker_timeout_sec / 3)

    def periods_worst(self, phrases: int, parts: int) -> float:
        """Добавка за периоды словами (фаза 6в, шаги 3–5), секунды.

        ``phrases`` — фразы периода в вопросе (``anchors.period_phrases``), ``parts`` — части,
        каждая читает оси книги один раз (PARSER_TIMEOUT_SEC). Выбор CLM опорной точки — один
        запрос на фразу (RANKER_TIMEOUT_SEC) в каждой части: у частей на разных осях точки разные,
        кэш выбора их не склеивает, поэтому худший случай — части × фразы, а не фразы. Нет фраз —
        нет добавки.
        """
        if phrases <= 0:
            return 0.0
        return max(parts, 1) * (self.parser_timeout_sec + phrases * self.ranker_timeout_sec)

    def read_phrases_worst(self, phrases: int) -> float:
        """``read_cells`` с фразами периода: оси и выбор CLM на каждую фразу, секунды."""
        if phrases <= 0:
            return 0.0
        return self.parser_timeout_sec + phrases * self.ranker_timeout_sec

    def chain_worst(self, inputs: int) -> float:
        """Добавка цепочки «откуда цифра» для показателя, секунды (фаза 6в, шаг 8).

        Слагаемые: каталог строк для подписей (PARSER_TIMEOUT_SEC) и по одной трассе парсера на
        каждый из ``inputs`` входов показателя (PARSER_TIMEOUT_SEC; глубину задаёт параметр
        вызова, лишних вызовов она не стоит). Чисел у входов цепочка не читает. Цепочка по строке
        (не показателю) вызовов не добавляет: тот же один вызов трассы, что и без неё.
        """
        return self.parser_timeout_sec * (1 + max(inputs, 0))

    def why_worst(self) -> float:
        """Вызовы сервиса анализа, которые стоит разбор показателя («почему», цепочка, вклады).

        След показателя, замечания книги и названия правил: три вызова (FAS_WAIT_SEC каждый).
        """
        return 3 * self.fas_wait_sec

    def sections_limit(
        self, metrics: int, steps: int = 1, free: int = 1, rows: int = 0, books: int = 0
    ) -> int:
        """Сколько показателей списка из ``metrics`` получают секцию трассы (цепочку «откуда» или
        вклады): наибольшее число, при котором худший случай хода короче блокировки чата.

        Секция стоит ``why_worst`` и ``chain_worst`` (``metric_list_worst(chain=k)``). Первая
        секция есть всегда: потолок списка (``metric_list_limit(chain=True)``) считает её.
        """
        count = 1
        while count < metrics and (
            self.metric_list_worst(metrics, steps, free, rows, books, 0, count + 1)
            < self.lock_ttl_sec
        ):
            count += 1
        return count

    def metric_list_worst(
        self,
        metrics: int,
        steps: int = 1,
        free: int = 1,
        rows: int = 0,
        books: int = 0,
        periods: int = 0,
        chain: int | bool = 0,
    ) -> float:
        """Худший случай хода с ``metrics`` показателями в вопросе, секунды.

        Основа — I/O одного показателя и три запроса CLM (тема, прошлый ход, «назван ли»).
        Бюджет сравнения книг сюда не входит: роутер и цикл учтены ниже. Сверх основы:
        - ``ratios`` остальных: один вызов на список и, если сервис спрашивает понятие (его
          ``needs_input`` не привязан к показателю), ещё по вызову на каждый из них —
          ``metrics`` вызовов (FAS_WAIT_SEC);
        - запрос роутера и шаги цикла CLM «какой ещё показатель» (RANKER_TIMEOUT_SEC). Роутер и
          каждый шаг цикла — ``steps`` запросов: два, если каталог с «больше нет» не влезает в
          один вопрос (``MAX_OPTIONS``), иначе один. Показатели, найденные кодом (названные в
          вопросе дословно, первый среди них; ``free`` — их число), шагов цикла не стоят: шаг
          нужен на каждый остальной и один на «больше нет», то есть ``max(metrics - free + 1, 0)``
          шагов;
        - подписи предметов для слов-операторов (``trace_words.subject_labels``): каталог строк
          читается ещё раз (PARSER_TIMEOUT_SEC), только когда в тексте вопроса мог быть оператор.
          Вопрос с «откуда» (``chain``) всегда кандидат, и этот вызов закладывается; вопросы с
          гипотезой или «связан» потолок списка не меняют (в них один показатель или строка);
        - ``chain`` — число показателей с секцией трассы (цепочка «откуда» или вклады):
          ``why_worst`` и ``chain_worst`` на каждую.
        """
        loops = max(metrics - free + 1, 0)
        calls = metrics if metrics > 1 else 0
        # Список готовых книг (PARSER_TIMEOUT_SEC) читается один раз: признак книги в вопросе
        # (``parts.has_book_sign``) срабатывает почти на любое «с / в / по + слово».
        return (
            self._compare_books_io(0)
            + 3 * self.ranker_timeout_sec
            + self.parser_timeout_sec
            + calls * self.fas_wait_sec
            + (loops * steps + steps) * self.ranker_timeout_sec
            + self.rows_worst(rows)
            + self.books_worst(books)
            + self.periods_worst(periods, metrics + rows)
            + int(chain) * (self.why_worst() + self.chain_worst(self.trace_chain_inputs))
            # Подписи для слов-операторов: каталог строк ещё раз; вопрос с «откуда» всегда
            # кандидат, поэтому цепочка закладывает его.
            + (self.parser_timeout_sec if chain else 0.0)
        )

    def metric_list_limit(
        self,
        steps: int = 1,
        free: int = 1,
        rows: int = 0,
        books: int = 0,
        periods: int = 0,
        chain: bool = False,
    ) -> int:
        """Потолок показателей в одном вопросе: наибольшее n, при котором худший случай короче
        блокировки чата (минимум 1: первый показатель считается всегда). Числа в настройках нет.
        ``rows`` — строки того же вопроса, ``books`` — другие книги частей: их время уже занято
        (``rows_worst``, ``books_worst``); ``chain`` — вопрос просит цепочку до вводных
        (``chain_worst``)."""
        return self._largest_under_lock(
            1, lambda n: self.metric_list_worst(n, steps, free, rows, books, periods, chain)
        )

    def _largest_under_lock(self, start: int, worst: Callable[[int], float]) -> int:
        """Наибольшее n от ``start``, при котором ``worst(n)`` короче блокировки чата.

        Одно место для потолков показателей, книг и строк: начало считается всегда."""
        count = start
        while worst(count + 1) < self.lock_ttl_sec:
            count += 1
        return count

    def part_books_limit(self, steps: int = 1, periods: int = 0, chain: bool = False) -> int:
        """Потолок других книг в частях вопроса: наибольшее число, при котором ход с одним
        показателем короче блокировки чата. Строки потом получают потолок поверх занятого книгами
        времени (``metric_rows_limit(steps, 1, books)``). 0 — книгам места нет: книга сверх
        потолка не открывается, часть называется в ответе с gap ``part_book_ceiling``."""
        return self._largest_under_lock(
            0, lambda n: self.metric_list_worst(1, steps, 1, 0, n, periods, chain)
        )

    def metric_rows_limit(
        self, steps: int = 1, free: int = 1, books: int = 0, periods: int = 0, chain: bool = False
    ) -> int:
        """Потолок строк рядом с показателем: наибольшее число строк, при котором ход с одним
        показателем (минимум, который считается всегда) короче блокировки чата. 0 — строкам
        места нет: их вопрос называет, но не показывает."""
        return self._largest_under_lock(
            0, lambda n: self.metric_list_worst(1, steps, free, n, books, periods, chain)
        )

    @model_validator(mode="after")
    def check_ranker_margins(self) -> Settings:
        """Противоречивые пороги и число вариантов сверх протокола — ошибка конфигурации."""
        # Импорт здесь: клиент CLM сам читает умолчания из этого модуля.
        from finance_context_agent.clients.ranker import MAX_OPTIONS

        if self.ranker_menu_floor > self.ranker_pick_floor:
            raise ValueError(
                "ranker_menu_floor must not exceed ranker_pick_floor: "
                f"{self.ranker_menu_floor} > {self.ranker_pick_floor}"
            )
        if self.row_verify_floor > self.row_verify_sure:
            raise ValueError(
                "row_verify_floor must not exceed row_verify_sure: "
                f"{self.row_verify_floor} > {self.row_verify_sure}"
            )
        # В вопросе «ответ на меню словами» к строкам меню добавляются показатель («показатель или
        # строка»), «0» и «новый вопрос»: три варианта сверх ``ranker_menu_cap``.
        limit = MAX_OPTIONS - 3
        if self.ranker_menu_cap > limit:
            raise ValueError(
                f"ranker_menu_cap must not exceed {limit} (the CLM protocol limit {MAX_OPTIONS} "
                f"minus 3 extra options of the menu-by-words question): {self.ranker_menu_cap}"
            )
        return self

    @model_validator(mode="after")
    def check_op_wait(self) -> Settings:
        """Ожидание операции короче блокировки чата, иначе ход не успевает её отпустить."""
        if self.op_wait_sec >= self.lock_ttl_sec:
            raise ValueError(
                "op_wait_sec must be shorter than lock_ttl_sec: "
                f"{self.op_wait_sec} >= {self.lock_ttl_sec}"
            )
        return self

    @model_validator(mode="after")
    def publish_msgpack(self) -> Settings:
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = (
            "true" if self.langgraph_strict_msgpack else "false"
        )
        return self

    def resolved_llm_base_url(self) -> str:
        rewrite = "host.docker.internal" if Path("/.dockerenv").exists() else None
        return normalize_base_url(self.llm_base_url, rewrite_loopback_to=rewrite)

    def resolved_parser_base_url(self) -> str:
        rewrite = "host.docker.internal" if Path("/.dockerenv").exists() else None
        return rewrite_loopback_host(self.parser_base_url, rewrite_loopback_to=rewrite)

    def resolved_fas_base_url(self) -> str:
        rewrite = "host.docker.internal" if Path("/.dockerenv").exists() else None
        return rewrite_loopback_host(self.fas_base_url, rewrite_loopback_to=rewrite)

    def resolved_ranker_base_url(self) -> str:
        rewrite = "host.docker.internal" if Path("/.dockerenv").exists() else None
        return rewrite_loopback_host(self.ranker_base_url, rewrite_loopback_to=rewrite)

    def resolved_openwebui_base_url(self) -> str:
        rewrite = "host.docker.internal" if Path("/.dockerenv").exists() else None
        return rewrite_loopback_host(self.openwebui_base_url, rewrite_loopback_to=rewrite)

    def saver_ttl(self) -> dict[str, Any]:
        return {
            "default_ttl": self.checkpoint_ttl_minutes,
            "refresh_on_read": self.checkpoint_refresh_on_read,
        }


def field_default(name: str) -> Any:
    return Settings.model_fields[name].default
