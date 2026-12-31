"""Shared CLI and tooling helpers (stdlib-only except lazy Pillow font loading).

Centralizes repository paths, TF3 map-size labels, key=value parsing,
SHA-256 hashing, git subprocess queries, and TrueType font lookup so
``tf3_terrain.py``, ``tools/*.py``, and ``tf3map/placement/`` do not
duplicate them.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[1]

MAP_SIZES: dict[int, str] = {
    2049: "Small",
    2817: "Medium",
    3585: "Large",
    4097: "Very Large",
}


def format_map_size(size_px: int) -> str:
    """Return the TF3 Map Editor size label for a square heightmap side."""
    return f"{MAP_SIZES.get(size_px, str(size_px))} 1:1"


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_cmd(*args: str, cwd: Path = ROOT, timeout: float = 10.0) -> tuple[int, str]:
    """Run a git subcommand safely, returning ``(returncode, stripped_stdout)``."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def git_rev(cwd: Path = ROOT) -> str:
    """Return ``git describe --always --dirty``, or ``""`` if unavailable."""
    rc, out = git_cmd("describe", "--always", "--dirty", cwd=cwd)
    return out if rc == 0 else ""


def parse_kv_overrides(
    items: Sequence[str],
    schema: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings, validating keys and coercing types against *schema*.

    Raises ``ValueError`` with a clear user-facing message on malformed pairs,
    unknown keys, or invalid numeric values.
    """
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid override '{item}': expected KEY=VALUE")
        key, raw = item.split("=", 1)
        if key not in schema:
            raise ValueError(f"unknown parameter '{key}' ({context})")
        default = schema[key]
        if isinstance(default, bool):
            low = raw.strip().lower()
            if low in ("1", "true", "yes", "on"):
                out[key] = True
            elif low in ("0", "false", "no", "off"):
                out[key] = False
            else:
                raise ValueError(f"invalid boolean value '{raw}' for '{key}'")
        elif isinstance(default, int):
            try:
                fval = float(raw)
            except ValueError as exc:
                raise ValueError(f"invalid integer value '{raw}' for '{key}'") from exc
            if not fval.is_integer():
                raise ValueError(f"expected integer value for '{key}', got '{raw}'")
            out[key] = int(fval)
        elif isinstance(default, float):
            try:
                out[key] = float(raw)
            except ValueError as exc:
                raise ValueError(f"invalid numeric value '{raw}' for '{key}'") from exc
        else:
            out[key] = type(default)(raw)
    return out


def load_font(size: int, bold: bool = False) -> tuple[Any, bool]:
    """Load a sans-serif TrueType font (Arial or DejaVu Sans) with Pillow fallback.

    Returns ``(font, is_truetype)``.
    """
    from PIL import ImageFont

    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in names:
        for cand in (fonts_dir / name, name):
            try:
                return ImageFont.truetype(str(cand), size), True
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default(), False
