"""Constants and logging shared by all terrain-generation stages.

This module intentionally depends only on the Python standard library so
lightweight CLI commands (such as ``--list-themes``) do not pay the import
cost of NumPy, SciPy, Numba, or CuPy.
"""
from __future__ import annotations

import time

PX_FINE: float = 4.0      # metres per pixel in TF3
UPSAMPLE: int = 4         # coarse grid = 16 m/px

_T0: float = time.monotonic()


def log(msg: str) -> None:
    """Print a timestamped progress message to stdout."""
    print(f"[{time.monotonic() - _T0:7.1f}s] {msg}", flush=True)
