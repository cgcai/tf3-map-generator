#!/usr/bin/env python3
"""package_map.py - regenerate a map from its seed and package it, ready to
import, under ``example/maps/<slug>/`` with a ``map.json`` (seed, command
lines, generator commit, import settings, file hashes) and a README.

Usage:
  python tools/package_map.py --name "Tulang Naga" --seed 3 --towns 20 --theme islands --grade
  python tools/package_map.py --verify example/maps/tulang_naga

The map is generated from scratch with the committed code (``tf3_terrain.py``,
then ``tools/place_towns_industries.py``) into ``out/package/<slug>/``, so the
package only contains what the tools produce: no hand edits. ``--verify``
checks on-disk integrity against ``map.json``, regenerates the package from its
metadata, and compares every file hash.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tf3map.cli_util import format_map_size, git_cmd, sha256_file  # noqa: E402
from tf3map.climates import Climate, get_climate  # noqa: E402
from tf3map.common import PX_FINE  # noqa: E402
from tf3map.themes import DEFAULT_THEME, get_theme  # noqa: E402

PY = sys.executable
Image.MAX_IMAGE_PIXELS = None
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def make_slug(name: str, explicit_slug: str | None = None) -> str:
    """Validate an explicit slug or derive a safe filesystem slug from *name*."""
    slug = explicit_slug if explicit_slug is not None else re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug or not _SLUG_RE.fullmatch(slug):
        raise ValueError(
            f"invalid slug '{slug}': must start with a letter/digit and contain only lowercase letters, digits, '_' or '-'"
        )
    return slug


def files_for(climate: Climate, prefix: Path) -> dict[str, str]:
    """Generated file suffix -> packaged as ``<slug>_<suffix>``, with description."""
    out = {"heightmap.png": "16-bit heightmap: Map Editor > Terrain > import heightmap"}
    if climate.maps is not None:
        out["biomes.png"] = f"biome image ({len(climate.biomes)} {climate.name} biomes, interval centres): Biomes tab"
        for layer in climate.layers:
            with Image.open(f"{prefix}_{layer}.png") as im:
                empty = im.getextrema()[1] == 0
            out[f"{layer}.png"] = f"{layer} layer mask{' (empty)' if empty else ''}: Biomes tab"
    out["towns_industries.lua"] = "towns and starting industries: Towns & Industries import"
    out["settings.json"] = "import settings and terrain statistics from the generator"
    return out


def versions() -> dict[str, str]:
    """Python and library versions (byte-identical regeneration needs the same ones)."""
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "scipy", "numba", "PIL", "cupy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


def git(*args: str) -> str:
    """Run a git query in ``ROOT``, returning stripped stdout or ``""`` on failure."""
    rc, out = git_cmd(*args, cwd=ROOT)
    return out if rc == 0 else ""


def run(cmd: Sequence[str], log_path: Path) -> str:
    """Run a subprocess, capturing combined stdout/stderr into *log_path*."""
    print("  $ " + subprocess.list2cmdline(list(cmd)), flush=True)
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise SystemExit(f"failed ({proc.returncode}), see {log_path}")
    return log_path.read_text(encoding="utf-8", errors="replace")


def generate(
    theme: str,
    climate: str,
    seed: int,
    size: int,
    towns: int,
    industries: str,
    place_seed: int,
    extra: Sequence[str],
    cpu: bool,
    work: Path,
    *,
    summary_json: Path | None = None,
    grade: bool = False,
    gap_goal: float | None = None,
    fill_cap: int | None = None,
    water: float | None = None,
) -> tuple[Path, str, str, list[str], list[str]]:
    """Run the generator and placement tool; returns ``(prefix, glog, plog, gen, place)``."""
    work.mkdir(parents=True, exist_ok=True)
    prefix = work / "map"
    gen = [
        PY,
        "tf3_terrain.py",
        "--theme",
        theme,
        "--climate",
        climate,
        "--seed",
        str(seed),
        "--size",
        str(size),
        "--out",
        str(prefix),
    ]
    if water is not None:
        gen += ["--water", f"{water:g}"]
    if extra:
        gen += ["--set", *extra]
    if cpu:
        gen.append("--cpu")
    place = [
        PY,
        "tools/place_towns_industries.py",
        "--map",
        str(prefix),
        "--towns",
        str(towns),
        "--industries",
        industries,
        "--seed",
        str(place_seed),
    ]
    if gap_goal is not None:
        place += ["--gap-goal", f"{gap_goal:g}"]
    if fill_cap is not None:
        place += ["--fill-cap", str(fill_cap)]
    if grade:
        place.append("--grade")
    if summary_json is not None:
        place += ["--summary-json", str(summary_json)]
    glog = run(gen, work / "generate.log")
    plog = run(place, work / "place.log")
    return prefix, glog, plog, gen, place


def rel_cmd(cmd: Sequence[str]) -> str:
    """Format a command line as a user would type it (relative paths, venv python)."""
    out = [r".venv\Scripts\python.exe"]
    for a in cmd[1:]:
        p = Path(a)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(ROOT.resolve()).as_posix()
                out.append(rel)
                continue
            except ValueError:
                pass
        out.append(a.replace("\\", "/"))
    return " ".join(out)


def summary(plog: str, summary_json: Path | None = None) -> dict[str, Any]:
    """Extract town and industry summary from structured JSON (preferred) or log regexes."""
    if summary_json is not None and summary_json.exists():
        try:
            data = json.loads(summary_json.read_text(encoding="utf-8"))
            return {
                "towns": data.get("towns"),
                "towns_cap": data.get("towns_cap"),
                "industries": data.get("industries"),
                "street_mst": data.get("street_mst"),
                "industry_set": data.get("industry_set"),
                "town_needs": data.get("town_needs"),
            }
        except (OSError, ValueError):
            pass
    towns = re.findall(r"^placed (\d+)/(\d+) towns, (\d+) industries", plog, re.M)
    mst = re.findall(r"^\s*(?:street MST.*?: )?(\d+)/(\d+) (?:road )?edges pass", plog, re.M)
    if not mst:
        mst = re.findall(r"(\d+)/(\d+) (?:road )?edges pass", plog)
    sea = re.findall(r"^\s*sea / ridge links .*: (\d+)$", plog, re.M)
    inds = re.findall(r"^industries: \w+ set - (.*)$", plog, re.M)
    needs = re.findall(r"^town needs at the start .*?\): (.*)$", plog, re.M)
    return dict(
        towns=int(towns[-1][0]) if towns else None,
        towns_cap=int(towns[-1][1]) if towns else None,
        industries=int(towns[-1][2]) if towns else None,
        street_mst=(
            f"{mst[-1][0]}/{mst[-1][1]} edges buildable"
            + (f" + {sea[-1]} sea links (ships)" if sea and int(sea[-1]) else "")
        )
        if mst
        else None,
        industry_set=inds[-1] if inds else None,
        town_needs=needs[-1] if needs else None,
    )


def package(a: argparse.Namespace) -> None:
    """Regenerate a map from scratch and package it under ``example/maps/<slug>/``."""
    slug = make_slug(a.name, a.slug)
    dest = ROOT / "example" / "maps" / slug
    work = ROOT / "out" / "package" / slug
    theme = get_theme(a.theme)
    climate = get_climate(a.climate or theme.climates[0])
    print(f"generating '{a.name}' ({theme.name}, {climate.name}, seed {a.seed}, {a.size} px) in {work}")
    summary_path = work / "placement_summary.json"
    prefix, glog, plog, gen, place = generate(
        theme.name,
        climate.name,
        a.seed,
        a.size,
        a.towns,
        a.industries,
        a.place_seed,
        a.set,
        a.cpu,
        work,
        summary_json=summary_path,
        grade=a.grade,
        gap_goal=a.gap_goal,
        fill_cap=a.fill_cap,
        water=a.water,
    )
    dest.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for suf, what in files_for(climate, prefix).items():
        src = Path(f"{prefix}_{suf}")
        dst = dest / f"{slug}_{suf}"
        shutil.copyfile(src, dst)
        files[dst.name] = dict(sha256=sha256_file(dst), bytes=dst.stat().st_size, what=what)

    for suf, name, w in (("preview.png", "preview.jpg", 2048), ("placement.png", "placement.jpg", 2048)):
        with Image.open(f"{prefix}_{suf}") as raw:
            im = raw.convert("RGB")
            if im.width > w:
                im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
            im.save(dest / f"{slug}_{name}", quality=88)

    st = json.loads(Path(f"{prefix}_settings.json").read_text(encoding="utf-8"))
    backend = st.get("backend")
    if not backend:
        found = re.findall(r"backend: (\w+)", glog)
        backend = found[-1] if found else None
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "tf3map", "tf3_terrain.py", "tools/place_towns_industries.py"))
    n = a.size
    # Strip internal --summary-json from user-facing commands list.
    user_place = [c for i, c in enumerate(place) if c != "--summary-json" and (i == 0 or place[i - 1] != "--summary-json")]
    meta = dict(
        name=a.name,
        slug=slug,
        description=a.description,
        seed=a.seed,
        theme=theme.name,
        climate=climate.name,
        game=dict(
            title="Transport Fever 3",
            climate=climate.title,
            economy=theme.game_economy,
            map_size=format_map_size(n),
            size_px=n,
            side_km=round((n - 1) * PX_FINE / 1000, 3),
            import_settings=st["import_settings"],
            town_name_list=f"{theme.town_name_list} (suggested)",
        ),
        generator=dict(
            commit=commit,
            dirty=dirty,
            backend=backend,
            environment=versions(),
            commands=[rel_cmd(gen), rel_cmd(user_place)],
            params_overridden=st.get("params", {}),
            placement_seed=a.place_seed,
            industries_mode=a.industries,
            towns_cap=a.towns,
            grade=a.grade,
            **({} if a.water is None else {"water": a.water}),
            **({} if a.gap_goal is None else {"gap_goal": a.gap_goal}),
            **({} if a.fill_cap is None else {"fill_cap": a.fill_cap}),
        ),
        hand_edited=False,
        terrain=dict(
            height_m=st["height_m"],
            land_fraction=st["land_fraction"],
            land_slope_share=st["land_slope_share"],
            rivers=st.get("rivers"),
            river_water_km2=st.get("river_water_km2"),
            deep_harbours_xy_m=st.get("deep_harbours_xy_m"),
        ),
        placement=summary(plog, summary_path),
        files=files,
        created=datetime.date.today().isoformat(),
    )
    (dest / "map.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_readme(dest, meta)
    write_index()
    print(f"packaged {dest} (commit {commit[:8]}{', DIRTY tree' if dirty else ''}, backend {meta['generator']['backend']})")


def write_readme(dest: Path, m: Mapping[str, Any]) -> None:
    """Write the packaged map's ``README.md`` with import and regeneration steps."""
    s = m["game"]["import_settings"]
    t = m["terrain"]
    p = m["placement"]
    slug = m["slug"]
    theme = get_theme(m.get("theme", DEFAULT_THEME))
    climate_name = m.get("climate") or theme.climates[0]
    climate = get_climate(climate_name)
    layers = [x for x in climate.layers if f"{slug}_{x}.png" in m["files"]]
    has_biomes = f"{slug}_biomes.png" in m["files"]

    copy_parts = [f"`{slug}_heightmap.png` to your userdata `heightmaps` folder"]
    if has_biomes:
        copy_parts.append(f"the biome image and the {len(layers)} layer masks to `biomes`")
    copy_parts.append("the `.lua` to `towns_industries` (`...\\Steam\\userdata\\<id>\\3493540\\local\\`)")

    import_steps = [
        f"1. Copy {', '.join(copy_parts[:-1])}, and {copy_parts[-1]}.",
        f"2. Map Editor: create a **{m['game']['climate']}** editor map (the climate cannot be changed later), "
        f"**{m['game']['map_size']}**, economy **{m['game']['economy']}**, name list "
        f"**{m['game']['town_name_list'].split(' (')[0]}** (the game names industries after a random town of the list).",
        f"3. Terrain: import `{slug}_heightmap` with Minimum Height **{s['Minimum Height']}**, Maximum Height "
        f"**{s['Maximum Height']}**, Water Level **{s['Water Level']}**.",
    ]
    step_no = 4
    if has_biomes:
        layer_str = "; " + ", ".join(f"`{slug}_{x}`" for x in layers) + " as the layers." if layers else "."
        import_steps.append(f"{step_no}. Biomes tab: `{slug}_biomes` as the biome image{layer_str}")
        step_no += 1
    import_steps.append(
        f"{step_no}. Towns & Industries: select `{slug}_towns_industries`, wait for the right-hand preview to update, "
        "click **Import**, wait for it to finish, then click **Import a second time** (`Keep Towns = No`, "
        "`Keep Industries = No`) so industries spawn after the imported towns exist and inherit "
        "`<nearest town> <type>` names. Then open Main Street Connections, click **Generate**, and save the map."
    )

    lines = [
        f"# {m['name']}",
        "",
        m["description"],
        "",
        f"![preview]({slug}_preview.jpg)",
        "",
        "| | |",
        "|---|---|",
        f"| Game | Transport Fever 3, **{m['game']['climate']}**, **{m['game']['map_size']}** "
        f"({m['game']['side_km']} km), economy **{m['game']['economy']}** |",
        f"| Theme | {theme.title} (`{theme.name}`), climate `{climate_name}` |",
        f"| Seed | **{m['seed']}** (generator), placement seed {m['generator']['placement_seed']} |",
        f"| Heights | {t['height_m']['min']} to {t['height_m']['max']} m; land median {t['height_m']['land_median']} m |",
        f"| Land slope | < 3 %: {t['land_slope_share']['<3%'] * 100:.0f} %, > 40 %: {t['land_slope_share']['>40%'] * 100:.0f} % |",
        f"| Towns | {p['towns']} (cap {p['towns_cap']}); street connections: {p['street_mst']} |",
        f"| Industries | {p['industries']} from the towns' starting needs ({m['generator']['industries_mode']}) |",
        "",
        "## Import",
        "",
        *import_steps,
        "",
        "## Regenerate",
        "",
        "Nothing here is hand-edited; the files are the output of:",
        "",
        "```",
        *m["generator"]["commands"],
        "```",
        "",
        f"at commit `{m['generator']['commit'][:10]}` with the {m['generator']['backend']} backend "
        "(`python tools/package_map.py --verify example/maps/" + slug + "` checks the hashes in `map.json`). "
        "The GPU and CPU backends differ by under 0.1 m at a few pixels.",
        "",
        "## Files",
        "",
        "| File | What |",
        "|---|---|",
        *[f"| `{k}` | {v['what']} |" for k, v in m["files"].items()],
        f"| `{slug}_preview.jpg`, `{slug}_placement.jpg` | hillshade preview; towns, industries and street connections |",
        "| `map.json` | seed, commands, commit, import settings, statistics, file hashes |",
        "",
    ]
    (dest / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_index() -> None:
    """Regenerate ``example/maps/README.md`` from all packaged ``map.json`` files."""
    base = ROOT / "example" / "maps"

    def map_rows(pattern: str, prefix: str = "") -> list[str]:
        out: list[str] = []
        for mj in sorted(base.glob(pattern)):
            m = json.loads(mj.read_text(encoding="utf-8"))
            imp = m["game"]["import_settings"]
            mm = f"{imp['Minimum Height']:g} / {imp['Maximum Height']:g} m"
            out.append(
                f"| [{m['name']}]({prefix}{m['slug']}/) | {m['seed']} | {m['game']['climate']}, "
                f"{m['game']['map_size']} ({m['game']['economy']}) | {mm} | {m['description']} |"
            )
        return out

    lines = [
        "# Example Maps",
        "",
        "Packaged maps from this generator, ready to import into the **Transport Fever 3** Map Editor. "
        "Each folder includes the 16-bit heightmap, climate biome & layer masks, `towns_industries.lua`, "
        "preview images, a `map.json` manifest (seed, exact commands, and SHA-256 hashes), and a per-map README. "
        "Generated reproducibly via `tools/package_map.py` (no hand edits).",
        "",
        "| Map | Seed | Format & Economy | Import Min / Max | Description |",
        "|---|---|---|---|---|",
        *map_rows("*/map.json"),
    ]
    inc = map_rows("incomplete/*/map.json", "incomplete/")
    if inc:
        lines += [
            "",
            "## Incomplete",
            "",
            "Earlier or work-in-progress maps kept under `incomplete/`:",
            "",
            "| Map | Seed | Format & Economy | Import Min / Max | Description |",
            "|---|---|---|---|---|",
            *inc,
        ]
    lines += [
        "",
        "## How to Load a Map in Transport Fever 3",
        "",
        "1. **Find your TF3 Steam userdata folder** (Windows default):  ",
        "   `C:\\Program Files (x86)\\Steam\\userdata\\<steam-id>\\3493540\\local\\`  ",
        "   *(Tip: inside the TF3 Map Editor's import dialogs, the folder icon opens each subfolder directly.)*",
        "2. **Copy the map's files** from the chosen map folder into the matching userdata subfolders:",
        "   - `<slug>_heightmap.png` → `heightmaps\\`",
        "   - `<slug>_biomes.png`, `<slug>_islands.png`, `<slug>_mountains.png`, `<slug>_volcano.png` → `biomes\\`",
        "   - `<slug>_towns_industries.lua` → `towns_industries\\`",
        "3. **Create a new Map Editor map** matching the map's README (**Climate**, **Map Size**, **Economy**, and suggested **Town Name List**—climate and size cannot be changed later).",
        "4. **Import the heightmap** (**Terrain → Generate Heightmap → Import**):",
        "   - Select `<slug>_heightmap`.",
        "   - Set **Minimum Height** and **Maximum Height** to the values shown in the table above (or `<slug>_settings.json`).",
        "   - Set **Water Level** to **`0`** and click **Import**.",
        "5. **Import biomes** (**Biomes** tab):",
        "   - Select `<slug>_biomes` as the biome image and `<slug>_islands`, `<slug>_mountains`, `<slug>_volcano` as the layer masks, then click **Generate / Import**.",
        "   - *(Skipping this step leaves the blank map's original biomes instead of matching the generated terrain.)*",
        "6. **Import towns & industries — two-pass workaround** (**Towns & Industries → Import**):",
        "   - Select `<slug>_towns_industries` and **wait for the right-hand preview to finish updating**.",
        "   - Click **Import** once (`Keep Towns = No`, `Keep Industries = No`), wait for it to finish, then click **Import a second time** with the same settings.",
        "   - *(TF3's Map Editor runs `makeIndustries` before `makeTowns` on a single pass; importing twice lets industries spawn after the imported towns exist so they inherit `<nearest town> <type>` names.)*",
        "7. **Generate streets & save:** Open **Main Street Connections** → click **Generate** (on archipelago maps, inter-island sea links are expected to be served by ships/ferries), inspect shipping channels with the **Navigable Waters** data layer if desired, and **Save** the map.",
        "",
    ]
    (base / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def verify_on_disk(dest: Path, m: Mapping[str, Any]) -> int:
    """Verify every committed file in *dest* matches its SHA-256 and byte count in ``map.json``."""
    bad = 0
    for name, info in m["files"].items():
        p = dest / name
        if not p.exists():
            print(f"  MISSING  {name}")
            bad += 1
            continue
        ok = p.stat().st_size == info["bytes"] and sha256_file(p) == info["sha256"]
        if not ok:
            print(f"  CORRUPT  {name} (on-disk file differs from map.json)")
            bad += 1
    return bad


def verify(path: str | os.PathLike[str]) -> int:
    """Verify on-disk integrity, regenerate a packaged map from ``map.json``, and compare hashes."""
    dest = Path(path).resolve()
    map_json = dest / "map.json"
    if not map_json.is_file():
        print(f"ERROR    missing {map_json}")
        return 1
    try:
        m = json.loads(map_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"ERROR    cannot read {map_json}: {exc}")
        return 1
    disk_bad = verify_on_disk(dest, m)
    g = m["generator"]
    slug = m["slug"]
    work = ROOT / "out" / "package" / (slug + "_verify")
    theme = get_theme(m.get("theme", DEFAULT_THEME))
    climate = m.get("climate") or theme.climates[0]
    print(
        f"regenerating {m['name']} ({theme.name}, {climate}, seed {m['seed']}) in {work}; packaged at commit "
        f"{g['commit'][:10]}, now at {git('rev-parse', 'HEAD')[:10]}"
    )
    prefix, _, _, _, _ = generate(
        theme.name,
        climate,
        m["seed"],
        m["game"]["size_px"],
        g["towns_cap"],
        g["industries_mode"],
        g["placement_seed"],
        [f"{k}={v}" for k, v in g["params_overridden"].items()],
        g["backend"] == "CPU",
        work,
        grade=bool(g.get("grade", False)),
        gap_goal=g.get("gap_goal"),
        fill_cap=g.get("fill_cap"),
        water=g.get("water"),
    )
    bad = disk_bad
    expected_prefix = f"{slug}_"
    for name, info in m["files"].items():
        if not name.startswith(expected_prefix):
            print(f"  INVALID  {name} (expected prefix '{expected_prefix}')")
            bad += 1
            continue
        suf = name[len(expected_prefix):]
        gen_path = Path(f"{prefix}_{suf}")
        if not gen_path.is_file():
            print(f"  MISSING  {name} (not produced by generator)")
            bad += 1
            continue
        if suf == "settings.json":
            rec_path = dest / name
            if not rec_path.is_file():
                print(f"  MISSING  {name} (on disk)")
                bad += 1
                continue
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                got = json.loads(gen_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"  CORRUPT  {name} ({exc})")
                bad += 1
                continue
            keys = [k for k in rec if k != "file"]
            ok = all(got.get(k) == rec[k] for k in keys)
            bad += not ok
            print(f"  {'OK      ' if ok else 'DIFFERS '} {name} (semantic)")
            continue
        h = sha256_file(gen_path)
        ok = h == info["sha256"]
        bad += not ok
        print(f"  {'OK      ' if ok else 'DIFFERS '} {name}")
    print("identical" if not bad else f"{bad} file(s) differ")
    return bad


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--slug")
    ap.add_argument("--description", default="")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--theme", default=DEFAULT_THEME, help=f"generator theme (default {DEFAULT_THEME})")
    ap.add_argument("--climate", help="game climate (default: the theme's first)")
    ap.add_argument("--size", type=int, default=4097)
    ap.add_argument("--water", type=float, default=None, help="override sea fraction (passed to tf3_terrain.py)")
    ap.add_argument("--towns", type=int, default=20)
    ap.add_argument("--industries", default="demand")
    ap.add_argument("--place-seed", type=int, default=1)
    ap.add_argument("--grade", action="store_true", help="grade steep industry pads and town spurs on the heightmap")
    ap.add_argument("--gap-goal", type=float, default=None, help="override dead-zone gap goal (m) for placement")
    ap.add_argument("--fill-cap", type=int, default=None, help="override dead-zone fill cap for placement")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--verify", metavar="DIR", help="regenerate a packaged map and compare hashes")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.verify:
        return 1 if verify(a.verify) else 0
    if not (a.name and a.seed is not None):
        ap.error("--name and --seed are required (or --verify DIR)")
    try:
        make_slug(a.name, a.slug)
        theme = get_theme(a.theme)
        get_climate(a.climate or theme.climates[0])
    except ValueError as exc:
        ap.error(str(exc))
    if a.climate and a.climate not in theme.climates:
        ap.error(f"theme {theme.name} supports the climate(s) {', '.join(theme.climates)}, not '{a.climate}'")
    package(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
