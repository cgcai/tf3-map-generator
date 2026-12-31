#!/usr/bin/env python3
"""Audit TF3 Steam userdata or copy a generated test set with SHA-256 verification.

SAFETY: Never run --copy (or delete files) without explicit user approval.
Read-only --audit is safe at any time.

Usage:
  .venv\\Scripts\\python.exe .agents\\skills\\tf3-ingame-test\\scripts\\userdata_sync.py --audit
  .venv\\Scripts\\python.exe .agents\\skills\\tf3-ingame-test\\scripts\\userdata_sync.py --copy --src out\\seed71\\s71 --slug nusa_belah --dry-run
  .venv\\Scripts\\python.exe .agents\\skills\\tf3-ingame-test\\scripts\\userdata_sync.py --copy --src out\\seed71\\s71 --slug nusa_belah [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

DEFAULT_USERDATA = Path(r"C:\Program Files (x86)\Steam\userdata\29456707\3493540\local")
ROOT = Path(__file__).resolve().parents[4]

COPY_SPECS = [
    ("heightmap.png", "heightmaps"),
    ("biomes.png", "biomes"),
    ("islands.png", "biomes"),
    ("mountains.png", "biomes"),
    ("volcano.png", "biomes"),
    ("towns_industries.lua", "towns_industries"),
]

AUDIT_FOLDERS = ("heightmaps", "biomes", "towns_industries", "save_maps", "save")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def example_hash_index(repo_root: Path) -> dict[str, str]:
    idx: dict[str, str] = {}
    base = repo_root / "example" / "maps"
    if not base.exists():
        return idx
    for mj in base.rglob("map.json"):
        try:
            meta = json.loads(mj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rel_dir = mj.parent.relative_to(repo_root).as_posix()
        for fname, info in meta.get("files", {}).items():
            digest = info.get("sha256")
            if digest:
                idx[digest] = f"{rel_dir}/{fname}"
    return idx


def do_audit(userdata: Path) -> int:
    if not userdata.exists():
        print(f"error: userdata folder not accessible: {userdata}", file=sys.stderr)
        return 2
    ref_hashes = example_hash_index(ROOT)
    print(f"Steam userdata audit: {userdata}")
    for sub in AUDIT_FOLDERS:
        folder = userdata / sub
        print(f"\n[{sub}\\]")
        if not folder.exists():
            print("  (missing)")
            continue
        entries = sorted(p for p in folder.iterdir() if p.is_file())
        if not entries:
            print("  (empty)")
            continue
        for p in entries:
            st = p.stat()
            mtime = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            size_mb = st.st_size / (1024 * 1024)
            note = ""
            if sub in ("heightmaps", "biomes", "towns_industries"):
                digest = sha256_file(p)
                match = ref_hashes.get(digest)
                if match:
                    note = f"  == {match}"
                elif p.name.lower().startswith("claude_"):
                    note = "  [legacy claude_*]"
            elif sub == "save":
                note = "  [gameplay save - keep]"
            print(f"  {p.name:<46} {size_mb:7.2f} MB  {mtime}{note}")
    return 0


def do_copy(userdata: Path, src_prefix: Path, slug: str, overwrite: bool, dry_run: bool) -> int:
    if not re.fullmatch(r"[a-z0-9_]+", slug):
        print("error: --slug must be lowercase alphanumeric + underscore (e.g. nusa_belah)", file=sys.stderr)
        return 2
    plan: list[tuple[Path, Path]] = []
    missing: list[Path] = []
    conflicts: list[Path] = []
    for suffix, subdir in COPY_SPECS:
        src = Path(f"{src_prefix}_{suffix}")
        dst = userdata / subdir / f"gemini_{slug}_{suffix}"
        if not src.exists():
            missing.append(src)
        if dst.exists() and not overwrite:
            conflicts.append(dst)
        plan.append((src, dst))

    if missing:
        print("error: missing source file(s):", file=sys.stderr)
        for p in missing:
            print(f"  - {p}", file=sys.stderr)
        return 2
    if conflicts:
        print("error: destination file(s) already exist (re-run with --overwrite after user approval):", file=sys.stderr)
        for p in conflicts:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"{'[DRY-RUN] ' if dry_run else ''}Copying 6 files as gemini_{slug}_* -> {userdata}")
    for src, dst in plan:
        src_h = sha256_file(src)
        if dry_run:
            print(f"  WOULD COPY {src.name} -> {dst}  (sha256 {src_h[:12]})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst_h = sha256_file(dst)
        if src_h != dst_h:
            print(f"  SHA-256 MISMATCH: {dst} ({src_h} != {dst_h})", file=sys.stderr)
            return 1
        print(f"  SHA-256 MATCH  {dst.relative_to(userdata)}  ({dst_h[:12]})")

    sp = Path(f"{src_prefix}_settings.json")
    if sp.exists():
        meta = json.loads(sp.read_text(encoding="utf-8"))
        imp = meta.get("import_settings", {})
        print("\nImport settings (from settings.json):")
        print(f"  Theme / Climate : {meta.get('theme', 'ria_coast')} / {meta.get('climate', 'tropical')}")
        print(f"  Size            : {meta.get('size_px', '-')} px")
        print(f"  Minimum Height  : {imp.get('Minimum Height', '-')}")
        print(f"  Maximum Height  : {imp.get('Maximum Height', '-')}")
        print(f"  Water Level     : {imp.get('Water Level', 0)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--userdata", type=Path, default=DEFAULT_USERDATA)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true", help="read-only listing + SHA-256 match against example/maps")
    mode.add_argument("--copy", action="store_true", help="copy 6 generated files as gemini_<slug>_* (needs approval)")
    ap.add_argument("--src", type=Path, help="source map prefix (e.g. out/seed71/s71)")
    ap.add_argument("--slug", help="lowercase map slug (e.g. nusa_belah)")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting existing userdata files")
    ap.add_argument("--dry-run", action="store_true", help="preview copy plan without writing files")
    args = ap.parse_args(argv)

    if args.audit:
        return do_audit(args.userdata)
    if not args.src or not args.slug:
        ap.error("--copy requires --src and --slug")
    return do_copy(args.userdata, args.src, args.slug, args.overwrite, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
