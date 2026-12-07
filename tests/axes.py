"""Реальные оси книг: ответы работающего парсера (``GET /v1/context-jobs/{id}/axes``).

Файлы лежат в ``tests/fixtures/axes/``; снятые с книг packt-project-finance, rvi-project-finance,
VEB-shabloni-primeri-modeli, Meridian DCF, DebtLens, monthly_1000x60, Halyard и escrow_214.
У Halyard и escrow_214 осей нет совсем (``axes: []``) — это настоящий ответ парсера.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

_DIR = Path(__file__).parent / "fixtures" / "axes"


@cache
def _load(name: str) -> tuple[dict[str, Any], ...]:
    data = json.loads((_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return tuple(data["axes"])


def real_axes(name: str) -> list[dict[str, Any]]:
    """Копия осей книги ``name`` (правка теста не портит другие тесты)."""
    return copy.deepcopy(list(_load(name)))


def axis_of(name: str, axis_id: str) -> list[dict[str, Any]]:
    """Одна ось книги по id (без остальных): когда тесту нужна ровно она."""
    return [axis for axis in real_axes(name) if axis["id"] == axis_id]
