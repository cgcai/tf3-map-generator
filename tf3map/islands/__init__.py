"""South-East Asian tropical islands theme (``theme="islands"``).

Lightweight facade: importing this package does not pull in NumPy, SciPy,
Numba, or CuPy. Call :func:`generate` to run the full terrain pipeline.
"""
from __future__ import annotations

from typing import Any

from ..island_params import ISLAND_OVERRIDES, ISLAND_PARAMS

RIDGE_LEVELS: tuple[str, str] = ("no way round", "way round")

__all__ = ["ISLAND_OVERRIDES", "ISLAND_PARAMS", "RIDGE_LEVELS", "generate"]


def generate(args: Any, P: dict[str, Any], theme: Any) -> dict[str, Any]:
    """Run the islands terrain pipeline (lazy import keeps CLI/registry fast)."""
    from .pipeline import generate as _generate

    return _generate(args, P, theme)
