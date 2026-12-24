"""Ряд одной строки книги - общий контракт инструментов.

Значения хранятся в единицах книги (как в ячейке), масштаб отдельно: ставка 0.12 остаётся
0.12, показ в процентах - дело вывода.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Point:
    key: str  # period_key оси: "2018", "2017Q1", "2017-03-31", "Q1"
    text: str  # подпись периода в книге
    value: Decimal | None  # None - пусто или не число
    cell: str  # "Лист!F12"; у вычисленного ряда ""
    formula: str | None = None
    # Только у значения вне периодов: value | note | unknown. key у него - заголовок колонки,
    # text - что стоит в ячейке строкой.
    role: str = ""


@dataclass(frozen=True)
class Series:
    ref: str  # "r417" или "t2.result"
    label: str
    sheet: str
    path: tuple[str, ...]  # разделы над строкой
    grain: str | None  # year | quarter | month | model_quarter | None
    kind: str | None  # money | rate | price | ratio | None
    currency: str | None
    scale: Decimal | None  # множитель к базовой единице; None - неизвестен
    unit_per: str | None  # «л» у цены за литр
    points: tuple[Point, ...]  # по порядку оси, с пустыми
    # Часть периодов выпала (разреженный расчёт): соседние точки - не соседние периоды.
    partial: bool = False
    singles: tuple[Point, ...] = ()  # значения вне периодов
    unit_text: str = ""  # единица из колонки «ед. изм.» строки, когда своей у ряда нет


class ToolError(Exception):
    """Отказ инструмента: код и текст для модели - что не так и как исправить."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
