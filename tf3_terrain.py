#!/usr/bin/env python3
"""CLI shim for ``tf3map.cli`` (out-of-band terrain generator for Transport Fever 3)."""
from __future__ import annotations

from tf3map.cli import build_parser, main, parse_set

__all__ = ["build_parser", "main", "parse_set"]

if __name__ == "__main__":
    raise SystemExit(main())
