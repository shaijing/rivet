"""Shared transform argument validation."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from typing import Any


def _normalize_fill(fill: float | Iterable[float]) -> float | list[float]:
    return fill if isinstance(fill, (int, float)) else list(fill)


def _normalize_compression_quality(quality: int | Iterable[int], codec: str = "JPEG") -> list[int]:
    values = [quality, quality] if isinstance(quality, Integral) else list(quality)
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in values
    ):
        raise TypeError(f"{codec} quality must be an integer or a pair of integers")
    return [int(value) for value in values]


def _crop_pad_side_ranges(amount: Any) -> list[tuple[Any, Any]] | None:
    if amount is None:
        return None
    if isinstance(amount, (int, float)):
        sides = [amount] * 4
    else:
        sides = list(amount)
        if len(sides) == 2:
            sides *= 2
        elif len(sides) != 4:
            raise ValueError("CropAndPad expects a scalar, two axis amounts, or four side amounts")
    return [
        (side, side) if isinstance(side, (int, float)) else tuple(side)
        for side in sides
    ]
