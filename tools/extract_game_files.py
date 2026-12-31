#!/usr/bin/env python3
"""Extract TF3's text assets (Lua, Teal, .mdl, JSON, txt, .py; <= 20 MB) for reading.

Transport Fever 3 keeps its scripts and configs in ``.zip`` archives under
``base/``, ``dlcs/``, and ``mods/`` of the install. This script copies matching
text files out (read-only on the game side) into
``out/game_files/<archive path without .zip>/...`` so they can be searched.
Paths exceeding Windows' legacy limit are redirected to ``out/game_files/_long/``
with a mapping in ``_longmap.txt``.

Usage:
  python tools/extract_game_files.py [--game DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from collections.abc import Sequence
from pathlib import Path

DEFAULT_GAME_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3")
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "out" / "game_files"
TEXT_EXTS: frozenset[str] = frozenset({".lua", ".tl", ".mdl", ".json", ".txt", ".py"})
MAX_MEMBER_BYTES: int = 20_000_000
MAX_WIN_PATH: int = 240


def safe_extract_path(dst: Path, rel_archive: Path, member_name: str) -> Path:
    """Resolve *member_name* inside ``dst / rel_archive`` and reject path traversal (Zip Slip)."""
    parts = [p for p in member_name.replace("\\", "/").split("/") if p not in ("", ".")]
    if any(p == ".." or ":" in p for p in parts):
        raise ValueError(f"unsafe archive member path: {member_name!r}")
    target = (dst / rel_archive / Path(*parts)).resolve()
    dst_resolved = dst.resolve()
    if not target.is_relative_to(dst_resolved):
        raise ValueError(f"archive member escapes output directory: {member_name!r}")
    return target


def extract_game_files(game_dir: Path, out_dir: Path) -> tuple[int, int]:
    """Extract text assets from *game_dir* archives into *out_dir*. Returns ``(file_count, total_bytes)``."""
    if not game_dir.is_dir():
        raise FileNotFoundError(f"game directory not found: {game_dir}")
    dst = out_dir.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    total_bytes = 0
    with open(dst / "_longmap.txt", "w", encoding="utf-8") as longmap:
        for sub in ("base", "dlcs", "mods"):
            sub_dir = game_dir / sub
            if not sub_dir.is_dir():
                continue
            for zip_path in sorted(sub_dir.rglob("*.zip")):
                rel = zip_path.relative_to(game_dir).with_suffix("")
                try:
                    zf = zipfile.ZipFile(zip_path)
                except zipfile.BadZipFile as exc:
                    print(f"skip {zip_path}: {exc}")
                    continue
                with zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if Path(info.filename).suffix.lower() not in TEXT_EXTS or info.file_size > MAX_MEMBER_BYTES:
                            continue
                        try:
                            target = safe_extract_path(dst, rel, info.filename)
                        except ValueError as exc:
                            print(f"skip unsafe member in {zip_path}: {exc}")
                            continue
                        if len(str(target)) > MAX_WIN_PATH:
                            digest = hashlib.sha256(str(target).encode("utf-8")).hexdigest()[:10]
                            stem = target.name[:120]
                            short = dst / "_long" / f"{digest}_{stem}"
                            longmap.write(f"{short}|{rel.as_posix()}|{info.filename}\n")
                            target = short
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(zf.read(info))
                        n += 1
                        total_bytes += info.file_size
    return n, total_bytes


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", type=Path, default=DEFAULT_GAME_DIR, help="Transport Fever 3 installation directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="destination directory for extracted text files")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        n, total_bytes = extract_game_files(args.game, args.out)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"{n} files, {total_bytes / 1e6:.0f} MB -> {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
