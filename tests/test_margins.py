"""Пороги роутера и число замечаний — ручки настроек, а не константы кода."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from finance_context_agent.clients.ranker import MAX_OPTIONS, Margins, decide_margin
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.scope import outside
from finance_context_agent.settings import Settings
from tests import test_why_metric as why
from tests.fakes import FakeParser, FakeRanker, ScriptedModel
from tests.test_router import JOB, _ask, _ranker, _traffic_parser
from tests.test_router_eval import SAMPLE, router_eval

_KEYS = (
    "RANKER_PICK_FLOOR",
    "RANKER_PICK_GAP",
    "RANKER_MENU_FLOOR",
    "RANKER_MENU_CAP",
    "WHY_FINDINGS_SHOWN",
)
_TODAY = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)
_ROOT = Path(__file__).resolve().parents[1]
# Лидер 0.6 с отрывом 0.3: с порогом 0.55 берём, с порогом 0.7 — меню из двух строк.
_PROBABILITIES = {"a": 0.6, "b": 0.3, "c": 0.1}


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def test_the_default_margins_are_the_ones_of_today(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    assert Margins.from_settings(Settings(_env_file=None)) == _TODAY
    assert Settings(_env_file=None).why_findings_shown == 5


def test_margins_have_no_defaults_and_no_dead_hold_knob() -> None:
    # Пороги живут в Settings: в обход него Margins не создать.
    with pytest.raises(TypeError):
        Margins()  # type: ignore[call-arg]
    assert [item.name for item in dataclasses.fields(Margins)] == [
        "pick_floor",
        "pick_gap",
        "menu_floor",
        "menu_cap",
    ]
    # Порог hold ничего не решает в агенте (ask_hold никто не передаёт): ручки нет.
    assert "ranker_hold_floor" not in Settings.model_fields


def test_a_pick_floor_from_the_environment_turns_a_take_into_a_menu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    keys = set(_PROBABILITIES)
    today = Margins.from_settings(Settings(_env_file=None))
    assert decide_margin(_PROBABILITIES, keys, menu_open=False, margins=today) == {
        "act": "take",
        "key": "a",
    }
    monkeypatch.setenv("RANKER_PICK_FLOOR", "0.7")
    margins = Margins.from_settings(Settings(_env_file=None))
    assert margins.pick_floor == 0.7
    assert decide_margin(_PROBABILITIES, keys, menu_open=False, margins=margins) == {
        "act": "menu",
        "keys": ["a", "b"],
    }


def test_the_menu_cap_and_the_menu_floor_come_from_the_margins() -> None:
    probabilities = {f"k{n}": 0.3 for n in range(6)}
    keys = set(probabilities)
    capped = dataclasses.replace(_TODAY, menu_cap=3)
    assert len(decide_margin(probabilities, keys, menu_open=False, margins=capped)["keys"]) == 3
    strict = dataclasses.replace(_TODAY, menu_floor=0.4)
    assert decide_margin(probabilities, keys, menu_open=False, margins=strict) == {"act": "miss"}


def test_a_menu_floor_above_the_pick_floor_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    with pytest.raises(ValidationError, match="menu_floor"):
        Settings(_env_file=None, ranker_menu_floor=0.6, ranker_pick_floor=0.5)
    assert Settings(_env_file=None, ranker_menu_floor=0.5, ranker_pick_floor=0.5)


def test_the_menu_cap_is_bounded_by_the_protocol_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    assert MAX_OPTIONS == 26
    # В вопросе CLM «показатель или строка» кроме строк меню ещё показатель, «0» и «новый вопрос».
    assert Settings(_env_file=None, ranker_menu_cap=MAX_OPTIONS - 3).ranker_menu_cap == 23
    with pytest.raises(ValidationError, match="ranker_menu_cap must not exceed 23"):
        Settings(_env_file=None, ranker_menu_cap=MAX_OPTIONS - 2)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ranker_menu_cap=MAX_OPTIONS + 1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ranker_menu_cap=0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ranker_pick_floor", -0.1),
        ("ranker_pick_gap", 2),
        ("ranker_menu_floor", -1),
        ("why_findings_shown", 0),
    ],
)
def test_a_value_out_of_range_stops_the_start(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_a_blank_value_keeps_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("RANKER_PICK_FLOOR", "")
    monkeypatch.setenv("RANKER_MENU_CAP", "")
    monkeypatch.setenv("WHY_FINDINGS_SHOWN", "")
    assert Margins.from_settings(Settings(_env_file=None)) == _TODAY
    assert Settings(_env_file=None).why_findings_shown == 5


async def test_the_router_in_the_graph_takes_the_margins_from_the_settings() -> None:
    kind = {"metric": 0.70, "row": 0.28, "overview": 0.01, "other": 0.01}

    def graph(ranker: FakeRanker, **settings: Any):
        return build_graph(
            _traffic_parser(),
            ScriptedModel().push_text("перевод"),
            InMemorySaver(),
            Settings(_env_file=None, router_enabled=True, **settings),
            registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
            ranker=ranker,
            fas=None,
        )

    default = await _ask(graph(_ranker("metric", kind_probabilities=kind)), "Traffic Evolution?")
    assert (default.values.get("ask") or {}).get("kind") != "route_pick"
    strict = await _ask(
        graph(_ranker("metric", kind_probabilities=kind), ranker_pick_floor=0.95),
        "Traffic Evolution?",
    )
    assert strict.values["ask"]["kind"] == "route_pick"
    assert [item["kind"] for item in strict.values["ask"]["options"]] == ["metric", "row"]


async def test_the_topic_gate_takes_the_margins_too() -> None:
    probabilities = {"other": 0.90, "books": 0.05}
    ranker = FakeRanker().push("other", probabilities).push("other", probabilities)
    assert await outside(ranker, "Расскажи 2+2", "", "", margins=_TODAY) is True
    strict = dataclasses.replace(_TODAY, pick_floor=0.95)
    assert await outside(ranker, "Расскажи 2+2", "", "", margins=strict) is False


async def test_the_number_of_shown_findings_comes_from_the_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = why._fas()
    template = next(
        item for item in fas.findings_body["items"] if item["binding_key"] == why.MATCHED_KEY
    )
    fas.findings_body = {
        **fas.findings_body,
        "items": [
            {**copy.deepcopy(template), "fingerprint": f"fp{number}"} for number in range(7)
        ],
    }
    parser = FakeParser()
    parser.rows[why.JOB] = [why.catalog_row("traffic", "Traffic Evolution")]
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True, why_findings_shown=2),
        registry=MemoryBookRegistry({owner_key("local", "local"): [why.JOB]}),
        ranker=why._why_ranker(),
        fas=fas,
    )
    from finance_context_agent.turn import new_turn_input, run_config

    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(
            new_turn_input(why.NAMED, why.JOB), run_config("t"), durability="sync"
        )
    snap = await graph.aget_state(run_config("t"))
    text = snap.values["draft"]
    assert text.count("Числовой литерал в формуле — low") == 2
    assert "и ещё 5" in text


def test_the_eval_script_reads_the_margins_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear(monkeypatch)
    assert Margins.from_settings(router_eval.load_settings()) == _TODAY
    monkeypatch.setenv("RANKER_PICK_FLOOR", "0.7")
    monkeypatch.setenv("RANKER_MENU_CAP", "5")
    assert Margins.from_settings(router_eval.load_settings()) == dataclasses.replace(
        _TODAY, pick_floor=0.7, menu_cap=5
    )
    monkeypatch.setenv("RANKER_MENU_FLOOR", "0.9")
    with pytest.raises(ValidationError):
        router_eval.load_settings()


def test_the_margins_are_saved_in_the_result_file(tmp_path: Path) -> None:
    margins = dataclasses.replace(_TODAY, pick_floor=0.7)
    path = router_eval.write_json(tmp_path, "tune", {}, {}, margins=margins)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["margins"] == {
        "pick_floor": 0.7,
        "pick_gap": 0.15,
        "menu_floor": 0.25,
        "menu_cap": 8,
    }


def test_a_bad_margin_in_the_environment_is_exit_two(tmp_path: Path) -> None:
    # Пакет агента читает настройки при импорте, поэтому проверяем отдельным процессом.
    env = {k: v for k, v in os.environ.items() if k not in _KEYS}
    env["RANKER_MENU_FLOOR"] = "0.9"
    env["PYTHONPATH"] = str(_ROOT / "src")
    done = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "router_eval.py"), str(SAMPLE)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2, done.stderr
    assert "error: ranker margins" in done.stderr
    assert "Traceback" not in done.stderr


def test_the_eval_margins_come_from_the_dotenv_of_the_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("RANKER_PICK_FLOOR=0.7\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # Фикстура conftest отключает .env для тестов; здесь файл нужен нарочно.
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    settings = router_eval.load_settings()
    assert settings.ranker_pick_floor == 0.7
    margins = Margins.from_settings(settings)
    path = router_eval.write_json(tmp_path, "tune", {}, {}, margins=margins)
    assert json.loads(path.read_text(encoding="utf-8"))["margins"]["pick_floor"] == 0.7
    # Окружение важнее файла.
    monkeypatch.setenv("RANKER_PICK_FLOOR", "0.6")
    assert router_eval.load_settings().ranker_pick_floor == 0.6


def test_tests_do_not_read_the_dotenv_of_the_developer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("RANKER_PICK_FLOOR=0.95\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Settings().ranker_pick_floor == 0.55
