#!/usr/bin/env python3
"""
package_map.py - regenerate a map from its seed and package it, ready to
import, under example/maps/<slug>/ with a map.json (seed, command lines,
generator commit, import settings, file hashes) and a README.

Usage
  python tools/package_map.py --name "Chaoshan Coast" --seed 17 --towns 20 [--theme ria_coast]
  python tools/package_map.py --verify example/maps/chaoshan_coast

The map is generated from scratch with the committed code (tf3_terrain.py,
then tools/place_towns_industries.py) into out/package/<slug>/, so the
package only contains what the tools produce: no hand edits. --theme and
--climate (default: the theme's first) go to the generator and into
map.json. --verify regenerates a package from its map.json (theme and
climate included) and compares the file hashes.
Runs are deterministic on one machine and backend; the GPU and CPU
backends differ by < 0.1 m at a few pixels, so verify with the backend
recorded in map.json.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tf3map.climates import get_climate  # noqa: E402
from tf3map.themes import DEFAULT_THEME, get_theme  # noqa: E402

# the game name list to pick for the editor map (its industries are named after
# random towns of that list): the towns we import follow the theme
GAME_NAMES = {"ria_coast": "China"}
GAME_NAMES_DEFAULT = "Asia"             # the tropical climate's default list
# the economy to pick for the editor map: the placement tool's industries and
# town needs follow it (islands: the climate's own economy, as the game would;
# ria_coast: all industries, the user's choice for that map)
GAME_ECONOMY = {"ria_coast": "All industries"}
GAME_ECONOMY_DEFAULT = "Tropical"

PY = sys.executable
Image.MAX_IMAGE_PIXELS = None


def files_for(climate, prefix):
    """Generated file suffix -> packaged as <slug>_<suffix>, and what it is
    (the biome image and layer masks are the climate's)."""
    out = {"heightmap.png": "16-bit heightmap: Map Editor > Terrain > import heightmap"}
    if climate.maps is not None:
        out["biomes.png"] = f"biome image ({len(climate.biomes)} {climate.name} biomes, interval centres): Biomes tab"
        for layer in climate.layers:
            empty = Image.open(f"{prefix}_{layer}.png").getextrema()[1] == 0
            out[f"{layer}.png"] = f"{layer} layer mask{' (empty)' if empty else ''}: Biomes tab"
    out["towns_industries.lua"] = "towns and starting industries: Towns & Industries import"
    out["settings.json"] = "import settings and terrain statistics from the generator"
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    """Python and library versions (byte-identical regeneration needs the same ones)."""
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "scipy", "numba", "PIL", "cupy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def run(cmd, log):
    print("  $ " + " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}), see {log}")
    return Path(log).read_text(encoding="utf-8", errors="replace")


def generate(theme, climate, seed, size, towns, industries, place_seed, extra, cpu, work):
    """Run the generator and the placement tool; returns (prefix, logs, commands)."""
    work.mkdir(parents=True, exist_ok=True)
    prefix = work / "map"
    gen = [PY, "tf3_terrain.py", "--theme", theme, "--climate", climate, "--seed", str(seed),
           "--size", str(size), "--out", str(prefix)]
    if extra:
        gen += ["--set", *extra]
    if cpu:
        gen.append("--cpu")
    place = [PY, "tools/place_towns_industries.py", "--map", str(prefix), "--towns", str(towns),
             "--industries", industries, "--seed", str(place_seed)]
    glog = run(gen, work / "generate.log")
    plog = run(place, work / "place.log")
    return prefix, glog, plog, gen, place


def rel_cmd(cmd):
    """A command line as a user would type it (relative paths, venv python)."""
    out = [r".venv\Scripts\python.exe"]
    for a in cmd[1:]:
        out.append(os.path.relpath(a, ROOT) if os.path.isabs(a) and str(a).startswith(str(ROOT)) else a)
    return " ".join(out).replace("\\", "/").replace(".venv/Scripts/python.exe", r".venv\Scripts\python.exe")


def summary(plog):
    """Town and industry counts from the placement log."""
    towns = re.findall(r"^placed (\d+)/(\d+) towns, (\d+) industries", plog, re.M)
    mst = re.findall(r"(\d+)/(\d+) (?:road )?edges pass", plog)
    sea = re.findall(r"^\s*sea / ridge links .*: (\d+)$", plog, re.M)
    inds = re.findall(r"^industries: demand set - (.*)$", plog, re.M)
    needs = re.findall(r"^town needs at the start .*?\): (.*)$", plog, re.M)
    return dict(towns=int(towns[-1][0]) if towns else None, towns_cap=int(towns[-1][1]) if towns else None,
                industries=int(towns[-1][2]) if towns else None,
                street_mst=(f"{mst[-1][0]}/{mst[-1][1]} edges buildable"
                            + (f" + {sea[-1]} sea links (ships)" if sea and int(sea[-1]) else "")) if mst else None,
                industry_set=inds[-1] if inds else None, town_needs=needs[-1] if needs else None)


def package(a):
    slug = a.slug or re.sub(r"[^a-z0-9]+", "_", a.name.lower()).strip("_")
    dest = ROOT / "example" / "maps" / slug
    work = ROOT / "out" / "package" / slug
    theme = get_theme(a.theme)
    climate = get_climate(a.climate or theme.climates[0])
    print(f"generating '{a.name}' ({theme.name}, {climate.name}, seed {a.seed}, {a.size} px) in {work}")
    prefix, glog, plog, gen, place = generate(theme.name, climate.name, a.seed, a.size, a.towns, a.industries,
                                              a.place_seed, a.set, a.cpu, work)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for suf, what in files_for(climate, prefix).items():
        src = Path(f"{prefix}_{suf}")
        dst = dest / f"{slug}_{suf}"
        shutil.copyfile(src, dst)
        files[dst.name] = dict(sha256=sha256(dst), bytes=dst.stat().st_size, what=what)
    # previews as JPEG (the PNGs are large)
    for suf, name, w in (("preview.png", "preview.jpg", 2048), ("placement.png", "placement.jpg", 2048)):
        im = Image.open(f"{prefix}_{suf}").convert("RGB")
        if im.width > w:
            im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        im.save(dest / f"{slug}_{name}", quality=88)
    st = json.loads(Path(f"{prefix}_settings.json").read_text())
    backend = re.findall(r"backend: (\w+)", glog)
    commit = git("rev-parse", "HEAD")
    # only the code that makes the map counts
    dirty = bool(git("status", "--porcelain", "--", "tf3map", "tf3_terrain.py", "tools/place_towns_industries.py"))
    n = a.size
    meta = dict(
        name=a.name, slug=slug,
        description=a.description,
        seed=a.seed,
        theme=theme.name,
        climate=climate.name,
        game=dict(title="Transport Fever 3", climate=climate.title, economy=GAME_ECONOMY.get(theme.name, GAME_ECONOMY_DEFAULT),
                  map_size=f"{'Very Large' if n == 4097 else 'Large' if n == 3585 else n} 1:1",
                  size_px=n, side_km=round((n - 1) * 4 / 1000, 3),
                  import_settings=st["import_settings"], town_name_list=GAME_NAMES.get(theme.name, GAME_NAMES_DEFAULT) + " (suggested)"),
        generator=dict(commit=commit, dirty=dirty, backend=backend[-1] if backend else None,
                       environment=versions(),
                       commands=[rel_cmd(gen), rel_cmd(place)],
                       params_overridden=st.get("params", {}), placement_seed=a.place_seed,
                       industries_mode=a.industries, towns_cap=a.towns),
        hand_edited=False,
        terrain=dict(height_m=st["height_m"], land_fraction=st["land_fraction"],
                     land_slope_share=st["land_slope_share"], rivers=st.get("rivers"),
                     river_water_km2=st.get("river_water_km2"),
                     deep_harbours_xy_m=st.get("deep_harbours_xy_m")),
        placement=summary(plog),
        files=files,
        created=datetime.date.today().isoformat(),
    )
    (dest / "map.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_readme(dest, meta)
    write_index()
    print(f"packaged {dest} (commit {commit[:8]}{', DIRTY tree' if dirty else ''}, backend {meta['generator']['backend']})")


def write_readme(dest, m):
    s = m["game"]["import_settings"]
    t = m["terrain"]
    p = m["placement"]
    slug = m["slug"]
    theme = get_theme(m["theme"])
    layers = [x for x in get_climate(m["climate"]).layers if f"{slug}_{x}.png" in m["files"]]
    lines = [
        f"# {m['name']}", "",
        m["description"], "",
        f"![preview]({slug}_preview.jpg)", "",
        "| | |", "|---|---|",
        f"| Game | Transport Fever 3, **{m['game']['climate']}**, **{m['game']['map_size']}** "
        f"({m['game']['side_km']} km), economy **{m['game']['economy']}** |",
        f"| Theme | {theme.title} (`{theme.name}`), climate `{m['climate']}` |",
        f"| Seed | **{m['seed']}** (generator), placement seed {m['generator']['placement_seed']} |",
        f"| Heights | {t['height_m']['min']} to {t['height_m']['max']} m; land median {t['height_m']['land_median']} m |",
        f"| Land slope | < 3 %: {t['land_slope_share']['<3%'] * 100:.0f} %, > 40 %: {t['land_slope_share']['>40%'] * 100:.0f} % |",
        f"| Towns | {p['towns']} (cap {p['towns_cap']}); street connections: {p['street_mst']} |",
        f"| Industries | {p['industries']} from the towns' starting needs ({m['generator']['industries_mode']}) |",
        "",
        "## Import", "",
        f"1. Copy `{slug}_heightmap.png` to your userdata `heightmaps` folder, the biome image and the "
        f"{len(layers)} layer masks to `biomes`, and the `.lua` to `towns_industries` "
        "(`...\\Steam\\userdata\\<id>\\3493540\\local\\`).",
        f"2. Map Editor: create a **{m['game']['climate']}** editor map (the climate cannot be changed later), "
        f"**{m['game']['map_size']}**, economy **{m['game']['economy']}**, name list **{m['game']['town_name_list'].split(' (')[0]}** (the game names "
        "industries after a random town of the list).",
        f"3. Terrain: import `{slug}_heightmap` with Minimum Height **{s['Minimum Height']}**, Maximum Height "
        f"**{s['Maximum Height']}**, Water Level **{s['Water Level']}**.",
        f"4. Biomes tab: `{slug}_biomes` as the biome image; "
        + ", ".join(f"`{slug}_{x}`" for x in layers) + " as the layers.",
        f"5. Towns & Industries: import `{slug}_towns_industries`. Then Main Street Connections, Generate, "
        "and save the map.",
        "",
        "## Regenerate", "",
        "Nothing here is hand-edited; the files are the output of:", "",
        "```", *m["generator"]["commands"], "```", "",
        f"at commit `{m['generator']['commit'][:10]}` with the {m['generator']['backend']} backend "
        "(`python tools/package_map.py --verify example/maps/" + slug + "` checks the hashes in `map.json`). "
        "The GPU and CPU backends differ by under 0.1 m at a few pixels.",
        "",
        "## Files", "",
        "| File | What |", "|---|---|",
        *[f"| `{k}` | {v['what']} |" for k, v in m["files"].items()],
        f"| `{slug}_preview.jpg`, `{slug}_placement.jpg` | hillshade preview; towns, industries and street "
        "connections |",
        "| `map.json` | seed, commands, commit, import settings, statistics, file hashes |",
        "",
    ]
    (dest / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_index():
    base = ROOT / "example" / "maps"
    rows = []
    for mj in sorted(base.glob("*/map.json")):
        m = json.loads(mj.read_text(encoding="utf-8"))
        rows.append(f"| [{m['name']}]({m['slug']}/) | {m['seed']} | {m['game']['climate']}, "
                    f"{m['game']['map_size']} | {m['description']} |")
    (base / "README.md").write_text("\n".join([
        "# Example maps", "",
        "Packaged maps from this generator, ready to import into the Transport Fever 3 Map Editor. "
        "Each folder has the heightmap, biome masks, towns and industries, a `map.json` with the seed "
        "and the exact commands, and a README with the import steps. Made with `tools/package_map.py`.", "",
        "| Map | Seed | Format | |", "|---|---|---|---|", *rows, ""]), encoding="utf-8", newline="\n")


def verify(path):
    dest = Path(path).resolve()
    m = json.loads((dest / "map.json").read_text(encoding="utf-8"))
    g = m["generator"]
    work = ROOT / "out" / "package" / (m["slug"] + "_verify")
    theme = get_theme(m.get("theme", "ria_coast"))          # packages from before the themes: ria_coast
    climate = m.get("climate") or theme.climates[0]
    print(f"regenerating {m['name']} ({theme.name}, {climate}, seed {m['seed']}) in {work}; packaged at commit "
          f"{g['commit'][:10]}, now at {git('rev-parse', 'HEAD')[:10]}")
    prefix, _, _, _, _ = generate(theme.name, climate, m["seed"], m["game"]["size_px"], g["towns_cap"],
                                  g["industries_mode"], g["placement_seed"],
                                  [f"{k}={v}" for k, v in g["params_overridden"].items()],
                                  g["backend"] == "CPU", work)
    bad = 0
    for name, info in m["files"].items():
        suf = name[len(m["slug"]) + 1:]
        if suf == "settings.json":
            continue          # holds the output path
        h = sha256(f"{prefix}_{suf}")
        ok = h == info["sha256"]
        bad += not ok
        print(f"  {'OK      ' if ok else 'DIFFERS '} {name}")
    print("identical" if not bad else f"{bad} file(s) differ")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--slug")
    ap.add_argument("--description", default="")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--theme", default=DEFAULT_THEME, help=f"generator theme (default {DEFAULT_THEME})")
    ap.add_argument("--climate", help="game climate (default: the theme's first)")
    ap.add_argument("--size", type=int, default=4097)
    ap.add_argument("--towns", type=int, default=20)
    ap.add_argument("--industries", default="demand")
    ap.add_argument("--place-seed", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--verify", metavar="DIR", help="regenerate a packaged map and compare hashes")
    a = ap.parse_args()
    if a.verify:
        sys.exit(1 if verify(a.verify) else 0)
    if not (a.name and a.seed is not None):
        ap.error("--name and --seed are required (or --verify DIR)")
    try:
        theme = get_theme(a.theme)
        get_climate(a.climate or theme.climates[0])
    except ValueError as e:
        ap.error(str(e))
    if a.climate and a.climate not in theme.climates:
        ap.error(f"theme {theme.name} supports the climate(s) {', '.join(theme.climates)}, not '{a.climate}'")
    package(a)


if __name__ == "__main__":
    main()
