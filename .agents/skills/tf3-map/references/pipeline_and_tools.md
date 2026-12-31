# Pipeline & Tools Reference

## Architecture & Module Map

CLI entrypoints stay stable across branches (`tf3_terrain.py`, `tools/contact_sheet.py`,
`tools/place_towns_industries.py`, `tools/package_map.py`, `tools/extract_game_files.py`).

### Core Package (`tf3map/`)
- `params.py` — shared tunables, overridable via `--set key=value`.
- `themes/` — theme registry (`Theme`: `name`, `title`, `summary`, `inspiration`,
  `climates`, CLI `defaults`, `params` merged over `PARAMS`, `generate`).
  - `ria_coast.py` — South China ria coast.
  - `islands.py` — South-East Asian archipelago.
- `climates.py` — game climates (biome names, layer mask names, mask writer;
  `tropical` currently registered).
- `layout.py`, `evolve.py`, `coast.py`, `rivers.py`, `landforms.py` (Danxia mesas,
  tower karst, karst islands), `biomes.py`, `kernels.py` (numba), `noise.py`,
  `render.py`, `xp.py` (optional CuPy GPU backend).
- Shared stages & pipelines: `stages.py` (`init_run`, `raise_relief`,
  `valley_floors`, `fine_incision`, `slope_cap`, `export`), `ria_coast.py`
  (`generate_ria_coast`), with `pipeline.py` as a compatibility facade.
- Islands implementation: `tf3map/islands/` (11-module acyclic subpackage +
  `island_params.py` with `MappingProxyType` immutable defaults).
- Placement implementation: `tf3map/placement/` (21-module acyclic DAG including
  `geometry.py` and `grading.py`), with `tools/place_towns_industries.py` as a
  thin CLI shim.
- Every `*_settings.json` records `theme`, `climate`, and `import_settings`
  (`"Minimum Height"`, `"Maximum Height"`, `"Water Level"`).

### Opt-In Shared Options (`params.py`)

Off by default so the `ria_coast` canonical map stays byte-identical; enabled in `islands`:
- `flow_random`: coarse evolution draws receivers with probability `~ slope^p`
  (eliminates D8 grid snapping of trunk valleys; relief ~10% higher; `evolve`
  requires `flow_random=..., seed=...`).
- `face_cap`: `slope_cap` enforces the slope cap across both triangle faces of
  every 2×2 cell, not only per axis (64.5° → 55.1° max).
- `crest_round_k`: `round_crests` before fine incision—convexity-scaled lowering
  of knife-edge crests (`keep` protects cliffs and cones).

### GPU Backend (`xp.py`)

- 4 m array stages are `@xp.stage` functions (host arrays in/out, `xp.np`/`xp.nd`
  inside; automatic CPU fallback on OOM; **never draw from `rng` inside a GPU stage**).
- Numba and coarse-grid work stay on CPU.
- `--cpu` or `TF3_GPU=0` forces CPU execution. GPU and CPU differ by `< 0.1 m`
  at a few pixels—always verify packages with the same backend recorded in `map.json`.
- **Sandboxed execution:** Always set `$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"`,
  otherwise CuPy silently falls back to CPU when `%USERPROFILE%\.cupy\kernel_cache`
  is read-only.
- Timing on this machine (Core Ultra 9 285H, 16 cores, RTX 5070 Laptop): 3585 map
  ~68 s CPU / ~52 s GPU; 4097 map ~1–2 min (slower when running concurrently or
  while the game is open).

---

## Terrain Pipelines

### `ria_coast` Pipeline (10 Stages)
1. **Paleo layout** (16 m/px, `layout.py`): open sea pinned along one edge
   (`sea_strip`), smooth paleo coastline, noise-warped province ellipses (inland
   range `mtn_*` with saddles, tower karst `karst_*`, red-bed Danxia `danxia_*`,
   granite hill massifs and lowland basins).
2. **Coarse evolution** (`evolve.py`): priority-flood + D8, implicit stream power
   with deposition (Yuan et al. 2019 `xi-q` model, `G`), linear diffusion,
   isotropic 16-direction chamfer threshold-slope limit.
3. **Sea-level rise** (`coast.transgress`): sea rises until `--water` floods
   (bounded by `slr_min/max`) on the depression-filled surface so all flooded
   water is connected; lower valleys drown into rias.
4. **Delta + rivers**: largest river fills its drowned valley (`build_delta`),
   enclosed bays silt up, drainage re-routes and rivers are selected
   (`select_rivers` cuts D8 loops ≤ 160 m and flat-plain detours ≤ 1 km).
   Floodplain profile `fp_profile` rises from ~1 m at mouth to ~12 m at head.
5. **Post-rise evolution** with pinned river corridors and held deltas; then
   tilted Danxia blocks (`landforms.danxia_blocks`, own RNG stream; `danxia_blocks=0`
   restores caprock mode).
6. **Valley floors** (`kernels.valley_fill`): alluvial fill by drainage area,
   relaxed harmonically, restricted to low-gradient non-mountain valleys.
7. **Upsample to 4 m** with detail noise; 0 m sea contour (`sea_from_contour`).
8. **Fine incision at 4 m**: depth-bounded stream-power + diffusion (`G_fine = 0`,
   zero erodibility on flats), followed by Poisson-disk/fengcong tower karst.
9. **Water**: silty shelf seabed (`coast.seabed`) with one natural deep rocky
   harbour; karst islands; carved rivers (`rivers.carve_rivers`: regime width
   narrowing upstream + exponential estuary funnel, depth 8 m → 3 m capped by bay
   depth and faded to seabed at mouth, steep cut banks rising upstream, meanders
   only on wide floodplains, guaranteed sea connectivity); isolated pits filled.
10. **Export**: `*_heightmap.png`, `*_settings.json`, climate biome & layer masks,
    `*_preview.png`, `*_preview_crop.png` (`--debug` adds intermediate previews).

### `islands` Pipeline
Island layout (bent superellipse main island with off-centre spine, satellites,
plateau island, optional volcano; sea on all edges) → coarse evolution → 5 m SLR
→ bay infill (no river-like channels) → post-rise evolution → `ensure_ridge` &
`ensure_route_round` (controlled by `isl_ridge_open`, levels 0 sealed to 3 open)
→ `raise_relief` → alluvial fill plains with footslope → upsample to 4 m →
plateau rebuild & optional volcano → `fine_incision` → broad isthmus tombolos →
fringing reef seabed with bay-head gaps & 2 deep harbours → beach faces → sea
karst / lagoon island / coral cays → `slope_cap` → `export` (islands mask = small
low islets only; volcano mask = cone only) + `ridge_report` in `*_settings.json`.

---

## CLI Tools Reference

### `tf3_terrain.py`
```powershell
.venv\Scripts\python.exe tf3_terrain.py [--theme NAME] [--climate C] --seed S [--size 4097] [--water F] [--drops F] [--set K=V ...] [--out PREFIX] [--debug] [--cpu]
.venv\Scripts\python.exe tf3_terrain.py --list-themes
```
- **Single `--set` flag only:** `--set a=1 b=2` (repeating `--set` overwrites earlier values).
- **Water-expedient archipelago preset** (calibrated in Seed 71 / *Nusa Belah* runs):
  `--theme islands --water 0.58 --set isl_volcano=0 isl_ridge_open=0 isl_drown=0.95 isl_outline=0.15 isl_other_area=32000000 isl_plateau=1 isl_plateau_p=1.0 isl_plateau_area=12000000 isl2_r_min=1200 isl2_r_max=2800 isl_plateau_r_min=1100 isl_plateau_r_max=2400 sat_n_min=5 sat_n_max=7 sat_r_min=700 sat_r_max=1350 sat_gap_min=500 sat_gap_max=3400 isl_spine_off=0.22 isl_pocket_q=0.20 isl_plain_frac=0.76 isl_frac_low=0.58 isl_bench_w=520 isl_u_spine=0.00060 isl_hills_w_broad=0.68 tombolo_n=0 isl_channel_min=500 isl_channel_4m=400 reef_cover=0.35 reef_w_max=220 sea_shelf_w=260 sea_shelf_d=10.0` (plus `isl_edge_wave=1.0` where supported).

### `tools/contact_sheet.py`
```powershell
.venv\Scripts\python.exe tools\contact_sheet.py --theme NAME --tag TAG --seeds 3 5 7 11 19 23 --size 4097 --jobs 3 [--cols 2|3] [--image preview|crop|placement|dbg...] [--reuse] [-- extra tf3_terrain args...]
```
- Writes `out/sheets/TAG/sSEED_*`, `sSEED.log`, `out/sheets/TAG.png`, and `out/sheets/TAG.json`.
- Auto-warms Numba cache on seed 1 if cold before launching parallel workers; sets `NUMBA_NUM_THREADS = cpu_count // jobs`.
- **Gotcha:** Running `--image placement --reuse` overwrites `out/sheets/TAG.png`. Copy the preview sheet first or copy the output to `TAG_placement.png` and rebuild `--image preview --reuse`.

### `tools/place_towns_industries.py`
```powershell
.venv\Scripts\python.exe tools\place_towns_industries.py --map PREFIX [--towns 20] [--target N] [--industries demand|raw|starter|all] [--economy tropic|all] [--needs balanced|legacy] [--seed 1] [--out PREFIX] [--check FILE.lua] [--debug]
```
*(Check `--help` for opt-in flags available on the current branch, such as `--grade`, `--gap-goal 2450`, `--fill-cap 12`, `--summary-json`.)*
- Reads `theme` and `climate` from `PREFIX_settings.json` (no `--theme` flag needed).
- Theme defaults: `islands` → `--economy tropic --needs balanced --target 13` (aim 11–14 settlements, 2.5 km spacing); `ria_coast` → `--economy all --needs legacy`.
- Default `--industries demand` builds starting chains from towns' tier-0 needs (1 commercial + 1 industrial per town, matching TF3's map editor).
- Multi-landmass & interaction regions: landmasses ≥ 2 km² and opposite sides of a dividing ridge specialize in raw resources, town needs favor cargo made elsewhere, and `link_regions` guarantees cross-region chains (ships, around ridge, or over pass). Land MST edges must be buildable; inter-island edges are sea links (ships).
- Writes `PREFIX_towns_industries.lua` and `PREFIX_placement.png`; self-validates and prints MST/sea-link/coverage summary.

### `tools/package_map.py`
```powershell
.venv\Scripts\python.exe tools\package_map.py --theme NAME --name "Name" --seed S --towns 20 [--climate C] [--set K=V ...]
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\<slug>
```
- Regenerates from scratch into `out/package/<slug>/` and packages `example/maps/<slug>/` (`heightmap`, biome/layer masks, `towns_industries.lua`, `settings.json`, JPEG previews, `map.json` with SHA-256 hashes & exact commands, `README.md`), updating `example/maps/README.md`.
- `--verify` regenerates with the backend recorded in `map.json` and checks SHA-256 hashes.

### `tools/extract_game_files.py`
Extracts text files (`.lua`, `.tl`, `.mdl`, `.json`) from `.zip` archives in the TF3 Steam install into `out/game_files/` (git-ignored). Does **not** copy loose unpacked files directly under `base\content\industries\`.

---

## Packaged Example Maps (No Hand Edits)

- `example/maps/tulang_naga` — *Tulang Naga* (*Dragon's Spine*, `islands` seed 3, Very Large 1:1, Tropical economy, graded pads & TF3 road-facing orientation) — canonical mature reference map.
- `example/maps/incomplete/bukit_meja` — *Bukit Meja* (*Table Hill*, `islands` seed 11, Very Large 1:1, Tropical; packaged at `76de8e9` before `tropic` economy switch).
- `example/maps/incomplete/chaoshan_coast` — *Chaoshan Coast* (`ria_coast` seed 17, Very Large 1:1, Tropical, All industries, v12).
