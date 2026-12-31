#!/usr/bin/env python3
"""contact_sheet.py - run ``tf3_terrain.py`` for several seeds in parallel and
build one contact-sheet image plus a stats table, for quick parameter tuning.

Usage:
  python tools/contact_sheet.py --tag NAME --seeds 3 7 11 19
         [--theme NAME] [--size 4097] [--jobs 4] [--image preview|crop|dbg1_evolved|...]
         [--cols 2|3] [--reuse] [--] [args for tf3_terrain.py ...]

Outputs (repo-relative, git-ignored):
  out/sheets/NAME/sSEED_*        generator outputs per seed
  out/sheets/NAME/sSEED.log      stdout/stderr of each run
  out/sheets/NAME.png            contact sheet (longest side <= ~3000 px)
  out/sheets/NAME.json           all settings.json contents + run metadata
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tf3map.cli_util import git_rev, load_font  # noqa: E402
from tf3map.themes import DEFAULT_THEME, get_theme  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

GENERATOR = ROOT / "tf3_terrain.py"
SHEETS = ROOT / "out" / "sheets"

MAX_SIDE = 3000          # longest side of the contact sheet (px)
TILE_W = 900             # preferred tile width (px)
FONT_PX = 22             # caption font size at TILE_W
TARGET_FLAT = 0.25       # playability targets from GEMINI.md: >= 25% of land < 3% slope,
TARGET_STEEP = 0.45      # shipped TF3 maps have 21-39% > 40%; flag extreme > 45%
IMAGE_SUFFIX = {"preview": "preview", "crop": "preview_crop"}
RESERVED = ("--seed", "--size", "--out", "--theme", "--list-themes", "-h", "--help")

BG = (27, 27, 27)
HEADER_BG = (14, 14, 14)
CAPTION_BG = (42, 42, 42)
FG = (235, 235, 235)
DIM = (160, 160, 160)
GOOD = (123, 216, 143)
BAD = (255, 123, 114)


# --------------------------------------------------------------------------
# command line

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    argv_list = list(argv)
    if "--" in argv_list:
        i = argv_list.index("--")
        own, extra = argv_list[:i], argv_list[i + 1:]
    else:
        own, extra = argv_list, []
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    ap.add_argument("--tag", required=True, help="batch name; outputs go to out/sheets/TAG*")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--theme", default=DEFAULT_THEME, help=f"generator theme (default {DEFAULT_THEME})")
    ap.add_argument("--size", type=int, default=4097, help="heightmap side in px (4k+1)")
    ap.add_argument("--jobs", type=int, default=4, help="concurrent generator runs (4097: ~3-4 GB each)")
    ap.add_argument(
        "--image",
        default="preview",
        help="per-seed image: preview, crop, or a suffix such as dbg1_evolved",
    )
    ap.add_argument("--cols", type=int, choices=(1, 2, 3), help="grid columns (default: 2 or 3)")
    ap.add_argument("--reuse", action="store_true", help="skip seeds whose settings.json already exists")
    args, unknown = ap.parse_known_args(own)
    args.extra = unknown + extra
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        ap.error("--tag may only contain letters, digits, '.', '_' and '-'")
    if args.jobs < 1:
        ap.error("--jobs must be >= 1")
    try:
        get_theme(args.theme)
    except ValueError as exc:
        ap.error(str(exc))
    for a in args.extra:
        flag = a.split("=", 1)[0]
        if flag in RESERVED:
            ap.error(f"{flag} is set by contact_sheet.py; do not pass it through")
    args.seeds = list(dict.fromkeys(args.seeds))  # dedupe, keep order
    return args


# --------------------------------------------------------------------------
# running the generator

FLAG_KERNELS: dict[str, str] = {"hydraulic": "--drops"}
OPTIONAL_KERNELS: set[str] = {"flow_routing_random", "face_edge_bounds", "edge_clamp_sweep"}


def option_value(extra: Sequence[str], flag: str) -> str | None:
    """Value of *flag* in pass-through args (``--flag v`` or ``--flag=v``), or None."""
    for i, a in enumerate(extra):
        if a == flag and i + 1 < len(extra):
            return extra[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def numba_cache_cold(extra: Sequence[str] = (), theme: str = DEFAULT_THEME) -> bool:
    """True if a Numba kernel active for *theme*/*extra* has no up-to-date ``*.nbi`` cache."""
    pkg = ROOT / "tf3map"
    py_files = [
        p
        for p in pkg.rglob("*.py")
        if "placement" not in p.parts and (theme == "islands" or "islands" not in p.parts)
    ]
    srcs = {p: p.read_text(encoding="utf-8") for p in py_files}
    allsrc = "\n".join(srcs.values())
    for src, text in srcs.items():
        cache = src.parent / "__pycache__"
        names = re.findall(r"@njit\([^)]*cache\s*=\s*True[^)]*\)\s*\ndef\s+(\w+)", text)
        t_src = src.stat().st_mtime
        for name in names:
            if theme != "islands" and name in OPTIONAL_KERNELS:
                continue
            calls = len(re.findall(rf"\b{name}\s*\(", allsrc)) - 1
            if calls < 1:
                continue
            if name in FLAG_KERNELS:
                try:
                    if float(option_value(extra, FLAG_KERNELS[name]) or 0) <= 0:
                        continue
                except ValueError:
                    pass
            if not any(p.stat().st_mtime >= t_src for p in cache.glob(f"{src.stem}.{name}-*.nbi")):
                return True
    return False


def rel(path: str | os.PathLike[str]) -> str:
    """Repo-relative path with forward slashes, for messages and JSON."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def tail(path: Path, n: int = 20) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()[-n:]
    except OSError as exc:
        return [f"(cannot read log: {exc})"]


class Batch:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dir = SHEETS / args.tag
        self.t0 = time.monotonic()
        self.runs: dict[int, dict[str, Any]] = {}
        self.n_todo = 0
        self.env = dict(os.environ)
        self.env.setdefault("PYTHONIOENCODING", "utf-8")

    def say(self, msg: str) -> None:
        print(f"[{time.monotonic() - self.t0:7.1f}s] {msg}", flush=True)

    def prefix(self, seed: int | str) -> Path:
        return self.dir / f"s{seed}"

    def settings_path(self, seed: int) -> Path:
        return Path(f"{self.prefix(seed)}_settings.json")

    def cmd(self, seed: int | str) -> list[str]:
        out = f"out/sheets/{self.args.tag}/s{seed}"
        return [
            sys.executable,
            str(GENERATOR),
            "--theme",
            self.args.theme,
            "--seed",
            str(seed),
            "--size",
            str(self.args.size),
            "--out",
            out,
            *self.args.extra,
        ]

    def reusable(self, seed: int) -> bool:
        p = self.settings_path(seed)
        if not p.exists():
            return False
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        size, theme = s.get("size_px"), s.get("theme", DEFAULT_THEME)
        if size != self.args.size:
            self.say(f"seed {seed}: existing run has size {size}, not {self.args.size}; re-running")
            return False
        if theme != self.args.theme:
            self.say(f"seed {seed}: existing run has theme {theme}, not {self.args.theme}; re-running")
            return False
        return True

    def run(self, seeds: Sequence[int], jobs: int, env: Mapping[str, str] | None = None) -> None:
        """Run *seeds* with at most *jobs* concurrent processes."""
        pending = deque(seeds)
        running: dict[int, tuple[subprocess.Popen[bytes], Any]] = {}
        run_env = dict(self.env if env is None else env)
        try:
            while pending or running:
                while pending and len(running) < jobs:
                    seed = pending.popleft()
                    log_path = Path(f"{self.prefix(seed)}.log")
                    fh = open(log_path, "wb")
                    cmd = self.cmd(seed)
                    try:
                        fh.write(("# " + subprocess.list2cmdline(cmd) + "\n").encode())
                        fh.flush()
                        t_start = time.time()
                        proc = subprocess.Popen(
                            cmd,
                            cwd=ROOT,
                            env=run_env,
                            stdin=subprocess.DEVNULL,
                            stdout=fh,
                            stderr=subprocess.STDOUT,
                        )
                    except OSError:
                        fh.close()
                        raise
                    running[seed] = (proc, fh)
                    self.runs[seed] = {"status": "running", "log": rel(log_path), "t_start": t_start}
                    self.say(f"seed {seed}: started (pid {proc.pid})")
                time.sleep(0.2)
                for seed, (proc, fh) in list(running.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    fh.close()
                    del running[seed]
                    self.finish(seed, rc)
        except KeyboardInterrupt:
            for proc, fh in running.values():
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except (OSError, subprocess.SubprocessError):
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
            self.say("interrupted; killed running generators")
            raise

    def finish(self, seed: int, rc: int) -> None:
        r = self.runs[seed]
        r["returncode"] = rc
        r["elapsed_s"] = round(time.time() - r["t_start"], 1)
        sp = self.settings_path(seed)
        fresh = sp.exists() and sp.stat().st_mtime >= r["t_start"] - 1
        r["status"] = "ok" if rc == 0 and fresh else "failed"
        done = sum(1 for x in self.runs.values() if x["status"] in ("ok", "failed"))
        progress = f"({done}/{self.n_todo} done)"
        if r["status"] == "ok":
            self.say(f"seed {seed}: ok in {r['elapsed_s']:.1f} s  {progress}")
            return
        why = f"exit code {rc}" if rc != 0 else "exit code 0 but no new settings.json"
        self.say(
            f"seed {seed}: FAILED ({why}) after {r['elapsed_s']:.1f} s  {progress}; "
            f"last 20 lines of {r['log']}:"
        )
        for line in tail(ROOT / r["log"]):
            print("    | " + line)
        sys.stdout.flush()

    def execute(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        todo: list[int] = []
        for seed in self.args.seeds:
            if self.args.reuse and self.reusable(seed):
                self.runs[seed] = {"status": "reused", "log": rel(f"{self.prefix(seed)}.log")}
                self.say(f"seed {seed}: reusing {rel(self.settings_path(seed))}")
            else:
                todo.append(seed)
        self.n_todo = len(todo)
        if not todo:
            return
        jobs = min(self.args.jobs, len(todo))
        if jobs > 1 and numba_cache_cold(self.args.extra, self.args.theme):
            self.say(f"numba cache is cold or stale; running seed {todo[0]} alone first to compile")
            self.run(todo[:1], 1)
            first = todo[0]
            todo = todo[1:]
            if self.runs[first]["status"] != "ok":
                self.say("warm-up seed failed; running remaining seeds sequentially")
                jobs = 1
        if not todo:
            return
        par_env = dict(self.env)
        if "NUMBA_NUM_THREADS" not in os.environ:
            par_env["NUMBA_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // jobs))
        self.say(
            f"running {len(todo)} seed(s), {jobs} at a time, "
            f"NUMBA_NUM_THREADS={par_env.get('NUMBA_NUM_THREADS', 'default')}: "
            + subprocess.list2cmdline(self.cmd("N")[1:])
        )
        self.run(todo, jobs, env=par_env)


# --------------------------------------------------------------------------
# stats

def load_settings(batch: Batch) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for seed, r in batch.runs.items():
        if r["status"] in ("ok", "reused"):
            try:
                out[seed] = json.loads(batch.settings_path(seed).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"seed {seed}: cannot read settings.json ({exc})")
                r["status"] = "failed"
    return out


def metrics(s: Mapping[str, Any]) -> dict[str, Any]:
    sl = s.get("land_slope_share", {})
    rivers = s.get("rivers") or []
    ridge = s.get("ridge") or {}
    return {
        "max_m": s.get("height_m", {}).get("max"),
        "med_m": s.get("height_m", {}).get("land_median"),
        "land": s.get("land_fraction"),
        "<3%": sl.get("<3%"),
        "<8%": sl.get("<8%"),
        ">40%": sl.get(">40%"),
        "water_km2": s.get("river_water_km2"),
        "rivers": len(rivers),
        "wet_km": round(sum(r.get("wet_reach_km", 0) for r in rivers), 1) if rivers else None,
        "ridge_lvl": ridge.get("way_round_level"),
        "cross_pct": ridge.get("crossing_pct"),
        "round_pct": ridge.get("round_grade_pct"),
    }


def mean_metrics(ms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = ms[0].keys()
    out: dict[str, Any] = {}
    for k in keys:
        vals = [m[k] for m in ms if isinstance(m[k], (int, float))]
        out[k] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def print_table(batch: Batch, settings: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    is_islands = batch.args.theme == "islands"

    def pct(v: float | None) -> str:
        return f"{100 * v:5.1f}" if v is not None else "    -"

    def num(v: float | None, fmt: str) -> str:
        return format(v, fmt) if v is not None else "-".rjust(len(format(0, fmt)))

    if is_islands:
        head = (
            f"{'seed':>6} {'status':>7} {'time_s':>7} {'max_m':>7} {'med_m':>6} {'land%':>6}"
            f" {'<3%':>5} {'<8%':>5} {'>40%':>5} {'lvl':>4} {'cross%':>7} {'round%':>7}"
        )
    else:
        head = (
            f"{'seed':>6} {'status':>7} {'time_s':>7} {'max_m':>7} {'med_m':>6} {'land%':>6}"
            f" {'<3%':>5} {'<8%':>5} {'>40%':>5} {'water_km2':>9} {'rivers':>6} {'wet_km':>6}"
        )

    def row(label: str, status: str, t: str, m: Mapping[str, Any]) -> str:
        base = (
            f"{label:>6} {status:>7} {t:>7} {num(m['max_m'], '7.1f')} {num(m['med_m'], '6.1f')}"
            f" {pct(m['land']):>6} {pct(m['<3%'])} {pct(m['<8%'])} {pct(m['>40%'])}"
        )
        if is_islands:
            return f"{base} {num(m['ridge_lvl'], '4.0f')} {num(m['cross_pct'], '7.1f')} {num(m['round_pct'], '7.1f')}"
        return (
            f"{base} {num(m['water_km2'], '9.2f')} {num(m['rivers'], '6.3g')}"
            f" {num(m['wet_km'], '6.1f')}"
        )

    print()
    print(head)
    print("-" * len(head))
    ms: list[dict[str, Any]] = []
    for seed in batch.args.seeds:
        r = batch.runs[seed]
        t = f"{r['elapsed_s']:.1f}" if "elapsed_s" in r else "-"
        if seed in settings:
            m = metrics(settings[seed])
            ms.append(m)
            print(row(str(seed), r["status"], t, m))
        else:
            print(f"{seed:>6} {r['status']:>7} {t:>7}   (no stats; see {r['log']})")
    if len(ms) > 1:
        print("-" * len(head))
        print(row("mean", "", "", mean_metrics(ms)))
    print(f"targets: <3% >= {100 * TARGET_FLAT:.0f}%, >40% < {100 * TARGET_STEEP:.0f}%")
    return ms


# --------------------------------------------------------------------------
# contact sheet

def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        if im.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            import numpy as np
            a = np.asarray(im, dtype=np.float64)
            lo, hi = float(a.min()), float(a.max())
            a = (a - lo) / (hi - lo if hi > lo else 1.0) * 255.0
            return Image.fromarray(a.astype(np.uint8)).convert("RGB")
        return im.convert("RGB")


def draw_runs(draw: ImageDraw.ImageDraw, xy: tuple[int, int], runs: Sequence[tuple[str, tuple[int, int, int], Any]]) -> None:
    """Draw ``[(text, colour, font), ...]`` left to right starting at *xy*."""
    x, y = xy
    for text, colour, font in runs:
        draw.text((x, y), text, fill=colour, font=font)
        x += draw.textlength(text, font=font)


def fit_text(draw: ImageDraw.ImageDraw, text: str, font: Any, width: float) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text + "..."


def build_sheet(
    batch: Batch,
    settings: Mapping[int, Mapping[str, Any]],
    out_png: Path,
    note: str = "",
) -> tuple[int, int] | None:
    args = batch.args
    is_islands = args.theme == "islands"
    suffix = IMAGE_SUFFIX.get(args.image, args.image)
    tiles: list[tuple[int, Image.Image | None, str]] = []
    for seed in args.seeds:
        if seed not in settings:
            continue
        path = Path(f"{batch.prefix(seed)}_{suffix}.png")
        r = batch.runs[seed]
        if not path.exists():
            tiles.append((seed, None, f"no {path.name}"))
        elif r["status"] == "ok" and path.stat().st_mtime < r["t_start"] - 1:
            tiles.append((seed, None, f"{path.name} is stale (not written by this run)"))
        else:
            tiles.append((seed, open_rgb(path), ""))
    if not tiles:
        return None

    n = len(tiles)
    cols = args.cols or (1 if n == 1 else 2 if n in (2, 4) else 3)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    aspect = max((im.height / im.width for _, im, _ in tiles if im is not None), default=1.0)

    def layout(tw: int) -> dict[str, int]:
        s = tw / TILE_W
        pad = max(6, round(12 * s))
        fpx = max(12, round(FONT_PX * s))
        line = round(fpx * 1.3)
        cap_h = 2 * line + pad + 4
        head_h = 2 * line + pad + 4
        th = round(tw * aspect)
        w = cols * tw + (cols + 1) * pad
        h = head_h + rows * (th + cap_h) + (rows + 1) * pad
        return dict(pad=pad, fpx=fpx, line=line, cap_h=cap_h, head_h=head_h, th=th, w=w, h=h)

    tw = TILE_W
    L = layout(tw)
    while max(L["w"], L["h"]) > MAX_SIDE and tw > 120:
        tw = int(tw * 0.97)
        L = layout(tw)

    font, is_ttf = load_font(L["fpx"])
    bold, _ = load_font(L["fpx"], bold=True)
    km2 = "km\u00b2" if is_ttf else "km2"
    pad, line = L["pad"], L["line"]
    sheet = Image.new("RGB", (L["w"], L["h"]), BG)
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([0, 0, L["w"], L["head_h"]], fill=HEADER_BG)
    n_fail = sum(1 for s in args.seeds if s not in settings)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    rev = git_rev()
    line1 = (
        f"theme {args.theme}  |  size {args.size}  |  image {args.image}  |  {n} ok"
        + (f", {n_fail} failed" if n_fail else "")
        + f"  |  {stamp}"
        + (f"  |  {rev}" if rev else "")
        + (f"  |  {note}" if note else "")
    )
    tag_w = draw.textlength(args.tag + "   ", font=bold)
    draw.text((pad, pad // 2 + 2), args.tag, fill=FG, font=bold)
    draw.text(
        (pad + tag_w, pad // 2 + 2),
        fit_text(draw, line1, font, L["w"] - 2 * pad - tag_w),
        fill=DIM,
        font=font,
    )
    line2 = (
        "args: "
        + (subprocess.list2cmdline(args.extra) if args.extra else "(defaults)")
        + f"   |   targets: <3% >= {100 * TARGET_FLAT:.0f}%, >40% < {100 * TARGET_STEEP:.0f}%"
    )
    draw.text((pad, pad // 2 + 2 + line), fit_text(draw, line2, font, L["w"] - 2 * pad), fill=DIM, font=font)

    for i, (seed, im, tile_note) in enumerate(tiles):
        x = pad + (i % cols) * (tw + pad)
        y = L["head_h"] + pad + (i // cols) * (L["th"] + L["cap_h"] + pad)
        if im is not None:
            th = round(tw * im.height / im.width)
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y + (L["th"] - th) // 2))
        else:
            draw.rectangle([x, y, x + tw - 1, y + L["th"] - 1], outline=DIM)
            draw.text((x + pad, y + pad), fit_text(draw, tile_note, font, tw - 2 * pad), fill=BAD, font=font)
        cy = y + L["th"]
        draw.rectangle([x, cy, x + tw - 1, cy + L["cap_h"] - 1], fill=CAPTION_BG)
        m = metrics(settings[seed])

        def p(v: float | None) -> str:
            return f"{100 * v:.1f}%" if v is not None else "-"

        def judged(v: float | None, ok: Any) -> tuple[int, int, int]:
            return BAD if v is None else (GOOD if ok(v) else BAD)

        def f(v: float | None, fmt: str) -> str:
            return "-" if v is None else format(v, fmt)

        tx, ty = x + pad, cy + pad // 2 + 2
        if is_islands:
            draw_runs(
                draw,
                (tx, ty),
                [
                    (f"seed {seed}", FG, bold),
                    ("    max ", DIM, font),
                    (f"{f(m['max_m'], '.0f')} m", FG, font),
                    ("    ridge lvl ", DIM, font),
                    (f(m["ridge_lvl"], ".0f"), FG, font),
                    ("    cross ", DIM, font),
                    (f"{f(m['cross_pct'], '.1f')}%", FG, font),
                    ("    round ", DIM, font),
                    (f"{f(m['round_pct'], '.1f')}%", FG, font),
                ],
            )
        else:
            draw_runs(
                draw,
                (tx, ty),
                [
                    (f"seed {seed}", FG, bold),
                    ("    max ", DIM, font),
                    (f"{f(m['max_m'], '.0f')} m", FG, font),
                    ("    rivers ", DIM, font),
                    (str(m["rivers"]), FG, font),
                    ("    water ", DIM, font),
                    (f"{f(m['water_km2'], '.2f')} {km2}", FG, font),
                    ("    wet reach ", DIM, font),
                    (f"{f(m['wet_km'], '.1f')} km", FG, font),
                ],
            )
        draw_runs(
            draw,
            (tx, ty + line),
            [
                ("land slope  <3% ", DIM, font),
                (p(m["<3%"]), judged(m["<3%"], lambda v: v >= TARGET_FLAT), font),
                ("    <8% ", DIM, font),
                (p(m["<8%"]), FG, font),
                ("    >40% ", DIM, font),
                (p(m[">40%"]), judged(m[">40%"], lambda v: v < TARGET_STEEP), font),
            ],
        )

    sheet.save(out_png, optimize=True)
    return sheet.size


# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not GENERATOR.exists():
        raise SystemExit(f"generator not found: {GENERATOR}")
    out_png = SHEETS / f"{args.tag}.png"
    out_json = SHEETS / f"{args.tag}.json"
    prev: dict[str, Any] = {}
    if out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    prev_args = {r.get("seed"): r.get("args", prev.get("extra_args")) for r in prev.get("runs", [])}

    batch = Batch(args)
    try:
        batch.execute()
    except KeyboardInterrupt:
        return 130
    wall = time.monotonic() - batch.t0

    run_args = {
        s: (prev_args.get(s, args.extra) if batch.runs[s]["status"] == "reused" else args.extra)
        for s in args.seeds
    }
    mixed = [s for s in args.seeds if s in prev_args and run_args[s] != args.extra]
    if mixed:
        print(
            f"warning: reused seed(s) {' '.join(map(str, mixed))} were generated with other "
            + "pass-through args: "
            + "; ".join(f"s{s}: {run_args[s]}" for s in mixed)
        )

    settings = load_settings(batch)
    ms = print_table(batch, settings)
    note = f"reused with other args: {' '.join(map(str, mixed))}" if mixed else ""
    size = build_sheet(batch, settings, out_png, note) if settings else None

    record = {
        "tag": args.tag,
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": git_rev(),
        "theme": args.theme,
        "size": args.size,
        "image": args.image,
        "jobs": args.jobs,
        "extra_args": args.extra,
        "command": subprocess.list2cmdline(batch.cmd("SEED")[1:]),
        "wall_time_s": round(wall, 1),
        "mean": mean_metrics(ms) if ms else None,
        "runs": [
            {
                "seed": seed,
                "status": batch.runs[seed]["status"],
                "returncode": batch.runs[seed].get("returncode"),
                "elapsed_s": batch.runs[seed].get("elapsed_s"),
                "log": batch.runs[seed]["log"],
                "args": run_args[seed],
                "settings": settings.get(seed),
            }
            for seed in args.seeds
        ],
    }
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")

    failed = [s for s in args.seeds if batch.runs[s]["status"] == "failed"]
    reused = [s for s in args.seeds if batch.runs[s]["status"] == "reused"]
    print()
    print(
        f"batch wall time: {wall:.1f} s  ({len(settings)} with stats, {len(reused)} reused, "
        f"{len(failed)} failed{': ' + ' '.join(map(str, failed)) if failed else ''})"
    )
    if size:
        print(f"sheet: {out_png}  ({size[0]}x{size[1]} px)")
    else:
        print("sheet: not written (no successful runs)")
    print(f"stats: {out_json}")
    return 1 if failed or not settings else 0


if __name__ == "__main__":
    raise SystemExit(main())
