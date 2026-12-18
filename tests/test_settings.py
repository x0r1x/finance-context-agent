"""Settings defaults, .env-style overrides, and range checks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from finance_context_agent.settings import Settings, field_default, normalize_base_url

_SRC = Path(__file__).resolve().parents[1] / "src"
_MSGPACK_PROBE = (
    "import finance_context_agent.app\n"
    "from langgraph.checkpoint.serde._msgpack import STRICT_MSGPACK_ENABLED\n"
    "print(int(STRICT_MSGPACK_ENABLED))\n"
)

_KEYS = (
    "REDIS_URL",
    "PARSER_BASE_URL",
    "PARSER_TIMEOUT_SEC",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_TIMEOUT_SEC",
    "LLM_TEMPERATURE",
    "HOST",
    "PORT",
    "CHECKPOINT_TTL_MINUTES",
    "CHECKPOINT_REFRESH_ON_READ",
    "LOCK_TTL_SEC",
    "RECURSION_LIMIT",
    "CONTENT_BUDGET",
    "CLARIFY_BUDGET",
    "OBSERVATION_CAP",
    "CATALOG_SEARCH_LIMIT",
    "PRECEDENT_DEPTH",
    "DEPENDENT_DEPTH",
    "MAX_DEPENDENT_ROWS",
    "DEPENDENT_OBSERVATION_LIMIT",
    "LANGGRAPH_STRICT_MSGPACK",
    "RANKER_BASE_URL",
    "RANKER_API_KEY",
    "RANKER_MODEL",
    "RANKER_TIMEOUT_SEC",
    "RANKER_PICK_FLOOR",
    "RANKER_PICK_GAP",
    "RANKER_MENU_FLOOR",
    "RANKER_MENU_CAP",
    "WHY_FINDINGS_SHOWN",
    "CLIENT_KEY_OPENWEBUI",
    "CLIENT_KEY_LIBRECHAT",
    "AUTH_DISABLED",
    "USER_HEADER",
    "THREAD_HEADER",
    "FAS_BASE_URL",
    "FAS_TIMEOUT_SEC",
    "FAS_WAIT_SEC",
    "COMPARE_BOOKS_MAX",
    "OPENWEBUI_BASE_URL",
    "OPENWEBUI_API_KEY",
    "INTAKE_WAIT_SEC",
    "INTAKE_POLL_SEC",
    "OP_WAIT_SEC",
    "PENDING_OP_TTL_SEC",
)


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def test_defaults_match_today(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.parser_base_url == "http://127.0.0.1:8080"
    assert settings.parser_timeout_sec == 15
    assert settings.llm_base_url == "http://127.0.0.1:1234/v1"
    assert settings.llm_api_key == ""
    assert settings.llm_model == "local"
    assert settings.llm_timeout_sec == 60
    assert settings.llm_temperature == 0
    assert settings.host == "0.0.0.0"
    assert settings.port == 8090
    assert settings.checkpoint_ttl_minutes == 1440
    assert settings.checkpoint_refresh_on_read is True
    assert settings.lock_ttl_sec == 900
    assert settings.recursion_limit == 40
    assert settings.content_budget == 4
    assert settings.clarify_budget == 2
    assert settings.observation_cap == 48
    assert settings.catalog_search_limit == 32
    assert settings.precedent_depth == 2
    assert settings.dependent_depth == 2
    assert settings.max_dependent_rows == 4
    assert settings.dependent_observation_limit == 24
    assert settings.langgraph_strict_msgpack is True
    assert settings.ranker_base_url == "http://127.0.0.1:8700/v1/systemone"
    assert settings.ranker_api_key == ""
    assert settings.ranker_model == "clm-latest"
    assert settings.ranker_timeout_sec == 60
    assert settings.client_key_openwebui == ""
    assert settings.client_key_librechat == ""
    assert settings.auth_disabled is False
    assert settings.user_header == "X-User-Id"
    assert settings.thread_header == "X-Thread-Id"
    assert settings.openwebui_base_url == ""
    assert settings.openwebui_api_key == ""
    assert settings.intake_wait_sec == 60
    assert settings.intake_poll_sec == 2
    assert settings.op_wait_sec == 60
    assert settings.pending_op_ttl_sec == 86400
    assert settings.saver_ttl() == {"default_ttl": 1440, "refresh_on_read": True}
    assert os.environ["LANGGRAPH_STRICT_MSGPACK"] == "true"
    assert field_default("parser_timeout_sec") == 15
    assert field_default("observation_cap") == 48


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("OBSERVATION_CAP", "24")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("CHECKPOINT_REFRESH_ON_READ", "false")
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "false")
    settings = Settings(_env_file=None)
    assert settings.observation_cap == 24
    assert settings.llm_temperature == 0.2
    assert settings.checkpoint_refresh_on_read is False
    assert settings.langgraph_strict_msgpack is False
    assert settings.saver_ttl()["refresh_on_read"] is False
    assert os.environ["LANGGRAPH_STRICT_MSGPACK"] == "false"


def test_blank_value_keeps_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("CONTENT_BUDGET", "  ")
    monkeypatch.setenv("PARSER_BASE_URL", "")
    monkeypatch.setenv("DEPENDENT_DEPTH", " ")
    settings = Settings(_env_file=None)
    assert settings.content_budget == 4
    assert settings.parser_base_url == "http://127.0.0.1:8080"
    assert settings.dependent_depth == 2


def test_out_of_range_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("OBSERVATION_CAP", "49")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_compare_books_limit_has_a_default_and_a_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    assert Settings(_env_file=None).compare_books_max == 4
    monkeypatch.setenv("COMPARE_BOOKS_MAX", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("COMPARE_BOOKS_MAX", "")
    assert Settings(_env_file=None).compare_books_max == 4


def test_comparing_books_must_fit_into_the_chat_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("FAS_WAIT_SEC", "200")
    monkeypatch.setenv("LOCK_TTL_SEC", "900")
    # Агент стартует, но лимит урезан: worst(n) = (n+1)*200 + 15 + n*(15+60) + 200 + 60 < 900.
    # n=1: 400 + 15 + 75 + 200 + 60 = 750; n=2: 600 + 15 + 150 + 200 + 60 = 1025. Действует 1.
    settings = Settings(_env_file=None)
    assert settings.compare_books_max == 4
    assert settings.compare_books_limit() == 1


def test_compare_limit_reserves_the_cold_catalog_and_split_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    assert Settings(_env_file=None).compare_books_limit() == 4  # роутер выключен
    settings = Settings(_env_file=None, router_enabled=True, compare_books_max=8)
    assert settings.compare_books_worst(4, catalog_cold=False, router_steps=1) == 990
    assert settings.compare_books_worst(4, catalog_cold=False) == 1110
    assert settings.compare_books_worst(3, catalog_cold=False) == 975
    assert settings.compare_books_worst(2, catalog_cold=False) == 840
    assert settings.compare_books_limit(catalog_cold=False) == 2
    assert settings.compare_books_worst(2) == settings.lock_ttl_sec == 900
    assert settings.compare_books_limit() == 1


def test_a_slow_ranker_disables_comparing_even_one_other_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    settings = Settings(_env_file=None, router_enabled=True, ranker_timeout_sec=150)
    assert settings.compare_books_worst(1, catalog_cold=False) == 1425
    assert settings.compare_books_worst(1) == 1485
    assert settings.compare_books_limit() == 0


def test_the_compare_limit_can_drop_to_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("LOCK_TTL_SEC", "100")
    assert Settings(_env_file=None).compare_books_limit() == 0


def test_dependent_depth_stays_between_one_and_three(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("DEPENDENT_DEPTH", "3")
    assert Settings(_env_file=None).dependent_depth == 3
    monkeypatch.setenv("DEPENDENT_DEPTH", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("DEPENDENT_DEPTH", "4")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def _probe_msgpack(cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("LANGGRAPH_STRICT_MSGPACK", None)
    env["PYTHONPATH"] = os.pathsep.join((str(_SRC), env.get("PYTHONPATH", ""))).rstrip(os.pathsep)
    return subprocess.run(
        [sys.executable, "-c", _MSGPACK_PROBE],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_default_msgpack_flag_is_on_when_langgraph_imports(tmp_path: Path) -> None:
    result = _probe_msgpack(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_dotenv_msgpack_flag_reaches_langgraph(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LANGGRAPH_STRICT_MSGPACK=false\n")
    result = _probe_msgpack(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0"


class _DockerPath:
    def __init__(self, value: object) -> None:
        self._value = str(value)

    def exists(self) -> bool:
        return self._value == "/.dockerenv"


class _HostPath:
    def __init__(self, value: object) -> None:
        self._value = str(value)

    def exists(self) -> bool:
        return False


@pytest.mark.parametrize(
    ("kind", "env", "docker", "raw", "expected"),
    [
        pytest.param(
            "parser",
            None,
            True,
            None,
            "http://host.docker.internal:8080",
            id="loopback-inside-docker",
        ),
        pytest.param(
            "parser",
            "http://user:secret@localhost:9090/custom?x=1",
            True,
            None,
            "http://user:secret@host.docker.internal:9090/custom?x=1",
            id="keeps-port-path-query-userinfo",
        ),
        pytest.param(
            "parser", None, False, None, "http://127.0.0.1:8080", id="loopback-outside-docker"
        ),
        pytest.param(
            "parser",
            "http://parser:8080/root",
            True,
            None,
            "http://parser:8080/root",
            id="non-loopback-inside-docker",
        ),
        pytest.param(
            "model",
            None,
            False,
            "http://127.0.0.1:1234",
            "http://127.0.0.1:1234/v1",
            id="empty-model-base-gains-v1",
        ),
    ],
)
def test_base_url(
    kind: str,
    env: str | None,
    docker: bool,
    raw: str | None,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if kind == "model":
        assert normalize_base_url(raw or "") == expected
        return
    _clear(monkeypatch)
    if env is not None:
        monkeypatch.setenv("PARSER_BASE_URL", env)
    monkeypatch.setattr(
        "finance_context_agent.settings.Path", _DockerPath if docker else _HostPath
    )
    assert Settings(_env_file=None).resolved_parser_base_url() == expected


def test_identity_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("CLIENT_KEY_OPENWEBUI", "k1")
    monkeypatch.setenv("CLIENT_KEY_LIBRECHAT", "k2")
    monkeypatch.setenv("AUTH_DISABLED", "true")
    monkeypatch.setenv("USER_HEADER", "X-Forwarded-User")
    monkeypatch.setenv("THREAD_HEADER", "X-Chat-Id")
    settings = Settings(_env_file=None)
    assert settings.client_key_openwebui == "k1"
    assert settings.client_key_librechat == "k2"
    assert settings.auth_disabled is True
    assert settings.user_header == "X-Forwarded-User"
    assert settings.thread_header == "X-Chat-Id"


def test_blank_identity_values_keep_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("AUTH_DISABLED", "")
    monkeypatch.setenv("USER_HEADER", " ")
    monkeypatch.setenv("THREAD_HEADER", "")
    monkeypatch.setenv("CLIENT_KEY_OPENWEBUI", "")
    settings = Settings(_env_file=None)
    assert settings.auth_disabled is False
    assert settings.user_header == "X-User-Id"
    assert settings.thread_header == "X-Thread-Id"
    assert settings.client_key_openwebui == ""


def test_intake_settings_come_from_the_environment_and_blank_keeps_the_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("OPENWEBUI_BASE_URL", "http://owui:8080")
    monkeypatch.setenv("OPENWEBUI_API_KEY", "k")
    monkeypatch.setenv("INTAKE_WAIT_SEC", "5")
    settings = Settings(_env_file=None)
    assert settings.openwebui_base_url == "http://owui:8080"
    assert settings.openwebui_api_key == "k"
    assert settings.intake_wait_sec == 5
    for key in ("INTAKE_WAIT_SEC", "INTAKE_POLL_SEC"):
        monkeypatch.setenv(key, " ")
    blank = Settings(_env_file=None)
    assert (blank.intake_wait_sec, blank.intake_poll_sec) == (60, 2)


def test_open_webui_loopback_becomes_the_docker_host_inside_a_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("OPENWEBUI_BASE_URL", "http://localhost:3000")
    monkeypatch.setattr("finance_context_agent.settings.Path", _DockerPath)
    assert Settings(_env_file=None).resolved_openwebui_base_url() == (
        "http://host.docker.internal:3000"
    )


def test_op_wait_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.op_wait_sec == 60
    assert settings.pending_op_ttl_sec == 86400
    monkeypatch.setenv("OP_WAIT_SEC", " ")
    monkeypatch.setenv("PENDING_OP_TTL_SEC", "")
    blank = Settings(_env_file=None)
    assert blank.op_wait_sec == 60
    assert blank.pending_op_ttl_sec == 86400


def test_op_wait_must_be_shorter_than_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("OP_WAIT_SEC", "900")
    monkeypatch.setenv("LOCK_TTL_SEC", "900")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    assert Settings(_env_file=None, op_wait_sec=60, lock_ttl_sec=900).op_wait_sec == 60


@pytest.mark.parametrize(("ranker", "small_menu", "row_part"), [
    (10, 10, 10), (30, 20, 30), (60, 20, 50), (180, 60, 150),
])
def test_small_clm_limits_follow_a_raised_ranker_timeout(ranker, small_menu, row_part):
    """При обычном таймауте потолки прежние, при поднятом не обрывают медленную CLM."""
    settings = Settings(_env_file=None, ranker_timeout_sec=ranker, lock_ttl_sec=2400)
    assert settings.row_agreement_timeout() == small_menu
    assert settings.reference_part_timeout() == row_part
