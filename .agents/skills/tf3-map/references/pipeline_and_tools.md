# Pipeline & Tools Reference

## Package Layout (`tf3_terrain.py` -> `tf3map/cli.py` -> theme -> `tf3map/stages.py`)

- `cli.py`, `cli_util.py` — terrain CLI (`tf3_terrain.py` is a thin shim) and
  shared stdlib-only tool utilities (`ROOT`, `MAP_SIZES`, `parse_kv_overrides`,
  `sha256_file`, `git_cmd`, `load_font`).
- `params.py`, `island_params.py` — immutable (`MappingProxyType`) parameter
  registries, overridable with `--set key=value`.
- `themes/` — acyclic registry (`base.py` holds `Theme` dataclass + metadata
  including `game_economy`, `town_name_list`, `placement_economy`;
  `ria_coast.py`, `islands.py`).
- `climates.py`, `biomes.py` — lazy climate registry (zero heavy imports on
  `--list-themes`) and tropical biome/layer mask writer.
- `common.py`, `grid_utils.py`, `xp.py` (optional GPU backend), `noise.py`,
  `render.py`, `kernels.py` (Numba, including `sea_geodesic`), `evolve.py`,
  `layout.py`, `coast.py` (public `shelter`, `fill_isolated_water_host`),
  `rivers.py` (`fp_profile`, `finish_river`, `floodplain_half_width`),
  `landforms.py` (Danxia mesas, tower karst, karst islands).
- `stages.py` (shared stages: `init_run`, `upsample`, `resample`,
  `raise_relief`, `valley_floors`, `round_crests`, `fine_incision`,
  `land_floor`, `finish_water`, `slope_cap`, `land_stats`, `export`) and
  `ria_coast.py` (`generate_ria_coast`), re-exported by `pipeline.py`.
- `islands/` — 11-module subpackage with lazy `__init__.py` (`_common.py`,
  `layout.py`, `volcano.py`, `plateau.py`, `plains.py`, `ridge.py`,
  `features.py`, `seabed.py`, `report.py`, `pipeline.py`).
- `placement/` — 19-module strict-DAG subpackage powering
  `tools/place_towns_industries.py` (15-line CLI shim): `config`, `economy`,
  `names`, `kernels`, `grid`, `terrain`, `routing`, `rules`, `regions`,
  `towns`, `needs`, `industries`, `coverage`, `chains`, `lua_io`, `validate`,
  `preview`, `cli`.
- Every `*_settings.json` records `theme`, `climate`, and `backend`; the tools
  read them.

### Opt-in Shared Options (`params.py`)

Off by default so the `ria_coast` canonical map stays byte-identical; on in the
`islands` theme:
- `flow_random`: coarse evolution draws each receiver among downslope
  neighbours with probability `~ slope^p` (no D8 grid snapping of trunk
  valleys, relief ~10% higher; `evolve` needs `flow_random=..., seed=...`).
- `face_cap`: `slope_cap` holds the cap on both triangle faces of every 2x2
  cell, not only per direction (64.5 -> 55.1 deg max).
- `crest_round_k`: `round_crests` before fine incision — convexity-scaled
  lowering of knife-edge crests (`keep` protects cliffs and cones).

### GPU Backend (`xp.py`)

4 m array stages are `@xp.stage` functions (host arrays in/out, `xp.np`/`xp.nd`
inside; CPU redo on out-of-memory; must not draw from `rng`). Numba and
coarse-grid work stay on the CPU. `--cpu` / `TF3_GPU=0` is byte-identical to
the CPU code; the GPU differs by < 0.1 m at a few pixels. Setup:
`pip install -r requirements-gpu.txt` (CuPy, CUDA 12 wheels, no toolkit needed).

**Timing on this machine** (Core Ultra 9 285H, 16 cores, RTX 5070 Laptop): 3585
map ~68 s on the CPU, ~52 s with the GPU (rest is numba); much slower while the
game or other runs load the CPU. A 1025 or 2049 map is a *different world
scale*, so judge maps at their real size.

---

## `ria_coast` Pipeline (`generate_ria_coast`)

1. **Paleo layout** (16 m/px coarse grid, `layout.py`): open sea pinned along
   one map edge (`sea_strip`) plus a smooth paleo coastline. Terrain provinces
   as noise-warped ellipses in `(across, along)` coordinates from the sea edge:
   the range in one inland area (`mtn_*`, ridges along the trend with saddles =
   passes), tower karst on the other side (`karst_*`), a red-bed Danxia zone
   between (`danxia_*`), granite hill massifs and lowland basins elsewhere
   (`frac_low`, `basin_amp`). Uplift, erodibility (strata along the trend, soft
   basins), per-zone diffusivity.
2. **Landscape evolution** graded to the paleo coast (`evolve.py`): priority-
   flood + D8, implicit stream power with deposition (Yuan et al. 2019 xi-q
   model, `G`; one Gauss-Seidel pass when `G = 0`), linear diffusion, isotropic
   threshold-slope limit (16-direction chamfer Lipschitz clamp).
3. **Sea-level rise** (`coast.transgress`): the sea rises until `--water` of
   the map floods (bounded by `slr_min/max`), using the depression-filled
   surface, so all flooded water is connected. Lower valleys become rias.
4. **Delta + rivers**: the largest river fills its drowned valley/bay with a
   flat plain (`build_delta`, geodesic distance through the water) and an
   explicit falling course to the front; bays it closes off silt up. Drainage
   is re-routed and rivers picked (`select_rivers`: D8 loops cut within 160 m,
   and wide detours within 1 km where the shortcut stays on flat plain, e.g. a
   path skirting the delta's edge). Floodplain profile `coast.fp_profile`:
   `fp_grad` plus a concave-up `fp_rise` over the wet reach, so the banks rise
   from ~1 m at the mouth to ~12 m at the head (one water plane: an entrenched
   upper course stands in for a river that climbs).
5. **Evolution after the rise** with river corridors pinned to the profiles and
   deltas held; then Danxia mesas (`landforms.danxia_blocks`): broad blocks
   from the smoothed hill mass of the zone, split by gorges along two joint
   sets, each a cuesta tilted down a regional dip (cliff 90–165 m on the up-dip
   side, a climbable back slope on the other); own random stream.
   `danxia_blocks = 0` restores the v5–v8 caprock transfer.
6. **Valley floors** (`kernels.valley_fill`): alluvial fill by drainage area,
   capped by local relief, relaxed to a smooth harmonic surface; seams between
   floors and hillsides rounded.
7. **Upsample to 4 m**, light detail noise; the sea is the 0 m contour
   (`sea_from_contour`; corner-only sea links opened first so rias survive).
8. **Fine incision at 4 m**: a short stream-power + diffusion run cuts gullies
   along the real drainage; cut depth bounded by `gully_*` below the coarse
   surface; flats get zero erodibility and no deposition (`G_fine = 0`). Then
   tower karst (Poisson-disk towers, fengcong clusters) in its zone.
9. **Water**: sea floor (`coast.seabed`: shallow silty shelf, deeper off rock;
   one natural deep harbour in the most sheltered rocky bay, a bowl along its
   shores plus a widening trough down mid-water to equally deep open sea),
   karst islands, land floor; rivers carved below 0 m (`rivers.carve_rivers`):
   - width = regime width (`10 * sqrt(A km^2)`, min 24 m) narrowing to half
     over the top quarter of the wet reach, plus an exponential estuary funnel
     (1.5x the mouth width over 0.3 of the wet reach), ±10% irregularity;
   - depth 8 m at the mouth to 3 m at the head, capped by the median depth of
     the bay (never deeper than the bay), the last 400 m fading to the sea
     floor at the mouth;
   - banks steepest at the water line (no flat shelf, which the game paints as
     beach) and steepening upstream (slope 0.4 -> 1.0); cut banks steeper and
     point bars gentler on bends;
   - meanders only where the floodplain is wide; mild wandering elsewhere;
   - the channel breaks through to the sea where it first comes within
     `river_break_gap` of it (no strips or islands between river and sea); a
     mouth on a narrow ria arm continues along it as an estuary; mouths open
     like funnels; every carved pixel is checked to reach the sea.
   - Isolated pits filled.
10. **Export**: `*_heightmap.png`, `*_settings.json` (import settings, slope
    shares, rivers, deep harbours, biome shares, non-default params), biome
    masks (`*_biomes.png` 16-bit, `*_islands/_mountains/_volcano.png`; coast
    biome only within `biome_coast_d` of the sea), `*_preview.png`,
    `*_preview_crop.png`; `--debug` adds stage previews and a dump.

## `islands` Pipeline (`islands.generate`)

Island layout (main island as a bent superellipse with an off-centre spine,
satellites, plateau and optional volcano sites; sea on all edges) -> evolution
graded to the paleo coast -> 5 m sea-level rise -> infill (narrow arms and bays
silted into bay-head / strand plains: no river-like water) -> evolution after
the rise -> `ensure_ridge` (crest kept high) and `ensure_route_round` (a gentle
way round one end; a graded col only as a last resort) -> `raise_relief` ->
alluvial plains as a fill surface `max(hills, fill)` with a footslope ->
upsample -> plateau island rebuild, optional volcano -> `fine_incision` ->
tombolos -> reef sea floor (fringing reefs by shelter, gaps at bay heads, two
deep harbours) -> beach faces -> sea karst + lagoon island, coral cays ->
`slope_cap` -> `export` (`islands` mask = small low islets only, `volcano` mask
= the cone); `ridge_report` adds ridge and per-island stats (`ridge`,
`other_islands`) to `settings.json`.

---

## Tools Reference

- `tf3_terrain.py [--theme NAME] [--climate C] --seed S --out PREFIX`
  `--list-themes` lists themes (title, climates, default sea share,
  inspiration, overrides).
- `tools/contact_sheet.py [--theme NAME] --tag NAME --seeds 3 7 11 19 5 23 --jobs 6 [-- --set k=v]`
  Runs seeds in parallel and writes `out/sheets/NAME.png` (tiles with slope and
  river stats, targets coloured) and `NAME.json`. `--image crop` shows the 4 m
  crops; `--reuse` skips finished seeds.
- `tools/place_towns_industries.py --map PREFIX [--towns N] [--seed S] [--industries demand|raw|starter|all | --all-industries] [--check FILE.lua]`
  Writes `PREFIX_towns_industries.lua` (editor import) and
  `PREFIX_placement.png`:
  - Towns at geographic sites (+ upland villages) up to `--towns` (a cap), the
    editor's town-connection MST checked buildable, terrain- and route-aware
    industries, no ports, self-validating.
  - Default `demand`, as the editor does (`map_editor.tl` generates industries
    from towns' cargo needs; vanilla export industries are exactly its towns'
    need chains): per needed cargo, the chain from `all.eco`
    `cargoRequiredIndustries`, count ~ `2.7 * towns_needing_it * weight` (K
    fitted to vanilla export), nothing else. The game spawns more as it
    develops (`industryDevelopment.spawnIndustries`; a processor needs its
    `requiredIndustryTags` on the map). `raw` = input-free industries only,
    `starter` = + tier-0 processors, `all` = every chain.
  - Town needs: 1 commercial + 1 industrial, tier 0, as the game starts every
    town (more only at levels 5/7/9/11 after deliveries).
  - Industry names cannot be imported (the editor's record has `position`,
    `angle`, `onWater`, `fileName`, `tag`); the game names them
    `"<random town from the map's name list> <type>"`, so pick the Chinese name
    list for `ria_coast` (Asia for `islands`). The log/PNG suggest
    `"<nearest town> <type>"`.
  - **Several landmasses (`islands` theme or multi-landmass maps):** towns go
    on every landmass with room (>= 5 km^2 with a town footprint; islets with a
    village footprint); an MST edge between landmasses is a **sea link** (the
    editor fails it; ships), while each landmass's towns must connect by their
    own edges. **Interaction regions**: each landmass >= 2 km^2 (small islets
    grouped) and the main island's two sides of its dividing ridge (split where
    road distance across is >= 1.6x straight); raw resources get a home region
    (`specialise`), town needs favour cargo made elsewhere, and `link_regions`
    gives every region a chain partner in another region (by ship, round the
    ridge, or over the pass). At most one street edge crosses the ridge (a
    "ridge link" if the editor cannot build it). Island site types: harbour
    town, bay-head beach town, isthmus town, volcano-flank village, islet
    fishing village; no river types. Town names follow the theme (`NAME_SETS`:
    South China / South-East Asian).
- `tools/extract_game_files.py` — extracts the game's zipped Lua/JSON to
  `out/game_files/` for reading.
- `tools/package_map.py [--theme NAME] --name NAME --seed S [--towns 20]` —
  regenerates a map from scratch with committed code and packages it under
  `example/maps/<slug>/`; `--verify example/maps/<slug>` regenerates and
  compares hashes (same backend: GPU and CPU differ by < 0.1 m).

## Packaged Example Maps (No Hand Edits)

- `example/maps/chaoshan_coast` — `ria_coast` seed 17, Very Large, tropical
  (v12 test set, user-approved 2026-10-09).
- `example/maps/tulang_naga` — `islands` seed 3 (v62 test set, updated
  2026-10-14 to tropical economy).
- `example/maps/bukit_meja` — `islands` seed 11 (v62 test set, user-approved
  2026-10-10).
