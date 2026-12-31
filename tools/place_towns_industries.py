#!/usr/bin/env python3
"""Thin CLI entry point for ``tf3map.placement`` (town & industry placement)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tf3map.placement.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
