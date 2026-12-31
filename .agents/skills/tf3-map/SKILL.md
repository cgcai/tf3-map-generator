---
name: tf3-map
description: >-
  End-to-end Transport Fever 3 map design, terrain generation, seed screening,
  town/industry placement, visual review, and reproducible packaging. Use for
  any request to design a TF3 map or gameplay layout (e.g. Singapore 1950s,
  water-expedient archipelago), list or switch map themes/climates, calibrate
  parameters, run seed contact sheets, screen and reject seeds with dead zones,
  place or grade towns/industries, or package/organize maps under example/maps.
---

# TF3 Map Creation Workflow

Read [GEMINI.md](../../../GEMINI.md) for ground rules, worktree `.venv` fallback,
and `CUPY_CACHE_DIR`. Run Python via `.venv\Scripts\python.exe` (or main repo
venv when in a worktree). Outputs go to `out/` (git-ignored).

## Reference Docs (Read on Demand)

- [Pipeline & Tools Reference](./references/pipeline_and_tools.md) — `ria_coast`
  and `islands` pipelines, GPU backend, full CLI flags, placement rules, and
  packaged example maps.
- [Design Direction & Lessons Learned](./references/design_direction.md) —
  theme-specific design rules, v1–v12 terrain lessons (avoid regressing solved
  artifacts), and historical parameter findings.
- Helper script: [audit_batch.py](./scripts/audit_batch.py) — fast, read-only
  audit table for a contact sheet batch or single map (checks `import_settings`,
  slopes, water connectivity, volcano mask, placement MST/coverage).

## Themes & Climates

A **theme** (`tf3map/themes/`) defines a landscape pipeline and parameter
defaults; a **climate** (`tf3map/climates.py`) defines game biomes and layer
masks. Inspect what is available first:

```powershell
.venv\Scripts\python.exe tf3_terrain.py --list-themes
```

> [!WARNING] **CLI `--set` Trap:** `tf3_terrain.py --set` uses `nargs="*"`.
> Always pass **all** overrides after ONE `--set` (`--set k1=v1 k2=v2`).
> Passing `--set k1=v1 --set k2=v2` silently discards `k1=v1`!

Check `tools\place_towns_industries.py --help` and `tools\package_map.py --help`
on the current branch before running—newer branches expose opt-in flags like
`--grade`, `--gap-goal 2450`, `--fill-cap 12`, and `isl_edge_wave=1.0`.

## End-to-End Workflow

### 1. Gameplay Scoping (Before Running Heavy Generation)

Clarify or confirm the gameplay contract up front:
- **Map size & climate:** Default **Very Large 1:1 (`4097 px` / `16.4 km`)**
  (largest non-experimental TF3 size). Seeds differ per theme and per `--size`.
- **Transport dynamics:** Rail/road vs. shipping balance (e.g., for
  water-expedient islands, seal the dividing ridge with `isl_ridge_open=0`,
  widen inter-island channels, disable tombolos `tombolo_n=0`, and lighten reefs).
- **Economy & era:** `Tropical` (`tropic.eco`, 5 tier-0 chains, 2 balanced needs
  per town) for `islands`; `All industries` for `ria_coast` (or when bricks,
  cement, steel, rubber, etc. fit the scenario).
- **Landform guardrails:** Volcanoes **off** (`isl_volcano=0`) unless explicitly
  asked; no dredged ports; zero dead zones (every area needs a reason to visit).
- **Design-only requests** (e.g. *"how would you organize a 1950s Singapore map?"*):
  Structure around distinct gameplay regions, terrain bottlenecks/harbours,
  11–15 settlements spaced for TF3's scale, starting tier-0 chains, era
  progression arc, and concrete upfront choices (aspect ratio, borders, economy).

### 2. Single-Seed Parameter Calibration

Before running a 6–12 seed contact sheet, test new `--water` or `--set` values
on **one seed** at full `4097` size:
1. Set `$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"` (prevents silent CPU fallback).
2. Run `tf3_terrain.py` + `tools\place_towns_industries.py` on 1 seed.
3. Verify:
   - Sea-level rise stayed near ~5 m (high `--water` with high `isl_drown` can
     trigger 20+ m SLR, drowning coastal aprons and slashing town count).
   - `water_bodies == 1`, `edge_land_km2 == 0` (for `islands`), volcano mask
     extrema `(0, 0)` when volcano is off.
   - Town count near target (11–14 on VL `islands`), slopes and relief look
     natural in `*_preview.png` and `*_placement.png` (inspect via `read_file`).

### 3. Contact Sheets & Placement Screening

Run 6–12 seeds in parallel (`--jobs 2` or `3` at 4097 px; each uses ~3–4 GB RAM):

```powershell
$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"
.venv\Scripts\python.exe tools\contact_sheet.py --theme islands --tag batch1 `
  --seeds 5 7 13 19 23 29 --size 4097 --jobs 2 --cols 3 -- --water 0.58 --set isl_volcano=0 isl_ridge_open=0
```

> [!WARNING] **Contact Sheet Clobber Trap:** `contact_sheet.py` always writes
> `out\sheets\<TAG>.png` regardless of `--image`. Before running
> `--image placement --reuse`, copy `out\sheets\<TAG>.png` to
> `out\sheets\<TAG>_preview.png` (or copy the generated placement sheet to
> `<TAG>_placement.png` and re-run `--image preview --reuse`).

Run placement across the batch (2–3 in parallel, saving logs to `s<SEED>_place.log`
so `audit_batch.py` can summarize them), then screen every seed strictly:
1. Run `.venv\Scripts\python.exe .agents\skills\tf3-map\scripts\audit_batch.py --sheet out\sheets\batch1`
   (and run any dead-zone pixel check if strict zero-dead-zone filtering is active).
2. **Reject seeds** with unvisited dead zones, broken/failed land MST edges,
   unconnected `NO ROUTE` industries, drowned aprons, or missing base supply chains.
3. Visually inspect the contact sheet and candidate `*_placement.png` images via
   `read_file`. If screening multiple batches, build a curated 2×2 comparison
   sheet of only the passing seeds.
4. Present the shortlist to the user with a **per-seed gameplay mechanics summary**
   (settlements, land MST vs. sea/ridge links, supply chain geography, terrain
   bottlenecks, and trade-offs).

### 4. Iterative Refinement on the Chosen Seed

Once the user picks a seed (e.g. Seed 71):
- **Preserve raw ungraded terrain:** Save ungraded `tf3_terrain.py` outputs in
  `out\<iter>\raw\` and copy them into `out\<iter>\` before each placement/grading
  pass (`--grade`). This avoids 2-minute terrain rebuilds on placement tweaks and
  prevents double-grading drift.
- **Visual before/after proof:** Whenever tuning coastlines, grading, orientation,
  or placement, generate side-by-side 4 m zoomed before/after crops (showing
  building pads, field plots, shorelines, and road vectors) into the artifact
  directory and inspect them with `read_file` before reporting to the user.
- **Self-validation:** Always run `tools\place_towns_industries.py --map <PREFIX> --check <PREFIX>_towns_industries.lua`
  and verify 0 failed land MST edges, 0 submerged pads/fields, and no 90° cliffs.
- **Map naming:** Give the map an evocative regional name matching its theme
  (e.g. Malay/Indonesian for SEA islands like *Tulang Naga*, *Bukit Meja*,
  *Nusa Belah*; South China names for `ria_coast` like *Chaoshan Coast*).

### 5. In-Game Test & Packaging

- To hand over a test set to Steam userdata, inspect existing userdata, or triage
  in-game screenshots/logs, switch to the [tf3-ingame-test](../tf3-ingame-test/SKILL.md)
  skill.
- To package a finished map the user wants to keep (zero hand edits):

```powershell
$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"
.venv\Scripts\python.exe tools\package_map.py --theme T --name "Map Name" --seed S --towns 20
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\<slug>
```

- **Example map organization:** Keep mature/canonical packaged maps directly
  under `example/maps/<slug>/`; move incomplete or superseded maps under
  `example/maps/incomplete/<slug>/` when requested, updating `example/maps/README.md`
  and verifying `package_map.py`'s index generator preserves the split.
- Commit when the user asks and verify a clean worktree (`git status`).
