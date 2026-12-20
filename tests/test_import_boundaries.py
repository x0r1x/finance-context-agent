"""Exercise the CI contracts on real package copies, including a bridge outside v2."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "finance_context_agent"


@pytest.fixture
def package(tmp_path):
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    return shutil.copytree(
        ROOT / "src" / PACKAGE, tmp_path / PACKAGE, ignore=shutil.ignore_patterns("__pycache__")
    )


def lint(package):
    return subprocess.run(
        ["lint-imports", "--no-cache", "--no-logo"],
        cwd=package.parent,
        env={**os.environ, "PYTHONPATH": str(package.parent), "COLUMNS": "180", "NO_COLOR": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )


def append(path, statement):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{statement}\n")


def test_adapters_can_use_shared_clients_and_arithmetic(package):
    assert (package / "v2/tools/arithmetic.py").is_file()
    append(package / "v2/tools/compute.py", "from .arithmetic import subtract")
    append(package / "v2/graph.py", "from finance_context_agent.clients import parser")
    append(package / "v2/tools/arithmetic.py", "from .data_contract import dec")
    result = lint(package)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("indirect", [False, True], ids=["direct", "via_bridge"])
@pytest.mark.parametrize(
    ("source", "targets"),
    [
        ("v2.graph", ["graph", "routing", "parts", "operations", "tools"]),
        (
            "v2.tools.arithmetic",
            ["clients.llm", "settings", "api.schemas", "v2.protocol", "v2.state", "session"],
        ),
    ],
)
def test_forbidden_dependencies(package, source, targets, indirect):
    path = package.joinpath(*source.split(".")).with_suffix(".py")
    if indirect:
        append(path, "from finance_context_agent import bridge")
        path = package / "bridge.py"
    imports = [f"{PACKAGE}.{name}" for name in targets]
    if source == "v2.tools.arithmetic":
        imports.extend(["redis", "httpx", "langgraph"])
    for name in imports:
        append(path, f"import {name}")

    result = lint(package)
    assert result.returncode == 1, result.stdout
    importer = f"{PACKAGE}.{source}"
    if indirect:
        assert f"{importer} -> {PACKAGE}.bridge " in result.stdout, result.stdout
        importer = f"{PACKAGE}.bridge"
    for name in imports:
        assert f"{importer} -> {name} " in result.stdout, result.stdout
        boundary = name.removesuffix(".llm").removesuffix(".schemas")
        assert f"is not allowed to import {boundary}:" in result.stdout, result.stdout
