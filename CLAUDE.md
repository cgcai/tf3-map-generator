# TF3 Map Generator

Out-of-band terrain generator for **Transport Fever 3**. It writes a 16-bit
grayscale PNG heightmap that is imported through the in-game Map Editor. The
goal is a realistic-looking map that is also good to play on. A native in-game
generator (`.gen.lua` + node tree) is explicitly **not** required.

## Ground rules

- Python dependencies go in the project venv `.venv/` only. Never `pip install`
  into the global interpreter. Run everything with `.venv\Scripts\python.exe`.
  Setup (Windows): `py -m venv .venv`, then
  `.venv\Scripts\python.exe -m pip install -r requirements.txt`; optionally
  `-r requirements-gpu.txt` (CuPy; never in `requirements.txt`).
- Generated outputs go in `out/` (git-ignored). Commit code, docs and small
  preview JPEGs only, never heightmaps.
- Commit at meaningful milestones with clear messages.
- Prefer wall-clock speed: run seeds in parallel (`tools/contact_sheet.py`) and
  hand independent work (research, self-contained modules) to subagents.

## Design direction (from the user)

- **Tropical biome, modelled on the South China coast** (eastern Guangdong /
  southern Fujian: Shantou and the Han River delta, Xiamen, Hong Kong):
  ria coast with drowned valleys, bays and steep granite islands; a flat
  deltaic plain where the main river enters its drowned valley; flat paddy
  valley floors between steep, densely gullied hills; NE-SW ranges of
  ~800-1100 m parallel to the coast.
- **One map edge is open sea**, and **all water is one connected body**
  (navigability starts with connectivity).
- **No dredged or graded approaches by default.** Rivers and coasts keep
  their natural depths; part of the game is the player dredging channels and
  choosing where to cut passes.
- **No port/harbour sites.** Ports are player-built and siting them is part
  of the challenge. When generating towns/industries, fishing grounds and
  other (onWater) industries are fine.
- **Meanders only on wide soft alluvium** (deltas, broad plains). In valleys
  confined by hills a river follows the valley with mild irregular wandering.
- Water Level in the import is always **0 m** (the wiki's recommendation).
- **Target size: Large 1:1 (3585 px, 14.3 km)**, the default `--size`.
- **Seed 19 is the canonical map** (the user's favourite: distinct zones,
  large open plains, plateaus that give a reason to climb). Keep its open
  plains open; put some resources on plateau tops.
- **Not flat**: South China is mostly hills ("eight parts mountain, one part
  water, one part farmland"); flat land is deltas, coastal plains, paddy
  valley floors and basins. The shipped TF3 maps have 21-39% of land steeper
  than 40%, so ~25-30% is in character.
- **A composite of real-world terrain provinces** is wanted, even if they do
  not occur together: ranges concentrated in **one area** (with passes),
  granite hill country, a red-bed **Danxia** mesa zone, **tower karst**
  (Guilin/Li River) and karst islands (Ha Long Bay), ria coast, a delta.
- **Silty coast, rare deep harbours**: shallow shelf, mouth bars; one (or
  two) natural deep-water harbours per map. **Rivers are never deeper than
  the bay they drain into**, and blend into the sea floor at the mouth.
- **Industries for an "all industries" game** (paper mills etc. in the
  tropics are fine); logical, terrain-aware placement; still no ports.

## TF3 facts (official wiki)

- Heightmap import (`gamemanual:gamemodes:mapeditor`): 16-bit grayscale PNG
  in the userdata `heightmaps` folder; fields Minimum Height (black), Maximum
  Height (white), Water Level (recommended 0). Water is **one flat plane**:
  every river, lake or sea is terrain below 0 m; any closed pit below 0 floods.
- Climate (Temperate / Subarctic / Dry / Tropical) is chosen when the editor
  map is created and cannot be changed later. So: create a **Tropical** map of
  the matching size, then import the heightmap. Biome masks can be imported
  (Biomes tab, userdata `biomes` folder), but their file format is not
  documented; export a vanilla map with "Biomes Data" to learn it.
- Map sizes (`gamemanual:mapsizes`, 1 px = corner of a 4 x 4 m square, so N px
  covers (N-1) x 4 m): Tiny* 1025 (4.1 km), Small 2049 (8.2 km), Medium 2817
  (11.3 km), Large 3585 (14.3 km), **Very Large 4097 (16.4 km)**, Huge* 5121.
  (*experimental, needs `experimentalMapFeatures`.) Non-square formats exist
  (e.g. Very Large 1:2 = 2817 x 5633).
- Navigability (`gamemanual:management:statisticsdatalayers`,
  `modding:vehicles:types`): a per-water-cell state, water "deep enough and not
  obstructed by low bridges"; ships route only through connected navigable
  water. **No depth or width threshold is documented.** A ship-lane example
  sits ~2.1 m below the water surface. Check in game with the navigable-waters
  data layer. Harbours need their landing area in navigable water and road
  access on land.

### From the game files (read-only scan of the install, 2026-10-08)

- No navigability depth constant exists in Lua/JSON/.mdl (engine-internal).
  The shipped Deluxe maps (Emerald Shores tropical, Northern Gates, Redrock
  Bends) store terrain as h = -100 + 0.05 v; water level 0; their rivers are
  70-290 m wide and ~17 m deep, coasts reach ~5 m depth 20 m offshore.
- Coordinates (verified on a game export): x = col*4 - half, y = half -
  row*4, half = (N-1)*4/2; row 0 of the heightmap is north (+y).
- Tropical climate: biomes 0-4 (ocean, coast, lowland, hills, interior) and
  layers islands / mountains / volcano. Import: one grayscale Biomes image
  (0-100% split into 5 equal intervals; we write interval centres, 16-bit)
  plus black/white layer masks, PNG or TGA, 1/8/16-bit, from userdata
  `biomes`. Biomes drive tree types, materials and industry preferences.
- towns_industries import (userdata `towns_industries`, Lua `function data()
  return {industries = {...}, towns = {...}} end`): industries have
  fileName "::/industries/<tag>/<tag>.con", tag, onWater, position, angle;
  water industries: fishing_grounds, oil_platform, sand_excavator. Town
  generation: max 0.2 towns/km^2, `allowInRoughTerrain = false`; main
  street connections bridge at most 250 m.
- Track slopes: standard 8.5% buildable / 13% max; fields tolerate 0.7.

## Pipeline (`tf3_terrain.py` -> `tf3map/pipeline.py`)

Package layout: `params.py` (all tunables, overridable with
`--set key=value`), `layout.py`, `evolve.py`, `coast.py`, `rivers.py`,
`kernels.py` (numba), `noise.py`, `render.py`, `pipeline.py`, `xp.py`
(optional GPU backend).

GPU backend (`xp.py`): 4 m array stages are `@xp.stage` functions (host
arrays in/out, `xp.np`/`xp.nd` inside; CPU redo on out-of-memory; must not
draw from `rng`). Numba and coarse-grid work stay on the CPU. `--cpu` /
`TF3_GPU=0` is byte-identical to the CPU code; the GPU differs by < 0.1 m at
a few pixels.

1. **Paleo layout** (16 m/px coarse grid, `layout.py`): open sea pinned along
   one map edge (`sea_strip`) plus a smooth paleo coastline; lowland basins
   vs granite hill massifs, and ranges, from anisotropic noise stretched
   along a structural trend parallel to the coast; zone shares by quantile
   (`frac_low`, `frac_mtn`). Uplift, erodibility (strata along the trend, soft
   basins), per-zone diffusivity.
2. **Landscape evolution** graded to the paleo coast (`evolve.py`): priority-
   flood + D8, implicit stream power with deposition (Yuan et al. 2019 xi-q
   model, `G`), linear diffusion, isotropic threshold-slope limit (16-direction
   chamfer Lipschitz clamp).
3. **Sea-level rise** (`coast.transgress`): sea rises until `--water` of the
   map floods (bounded by `slr_min/max`), using the depression-filled surface,
   so all flooded water is connected. Lower valleys become rias and islands.
4. **Delta + rivers**: the largest river fills its drowned valley/bay with a
   flat plain (`build_delta`, geodesic distance through the water); bays the
   delta closes off silt up too. Drainage is then re-routed and the major
   rivers picked (`select_rivers`), each with a graded floodplain profile.
5. **Evolution after the rise** with river corridors pinned to the graded
   profiles and deltas held.
6. **Valley floors** (`kernels.valley_fill`): alluvial fill by drainage area,
   capped by local relief, then relaxed to a smooth harmonic surface.
7. **Upsample to 4 m**, light detail noise; the sea is the 0 m contour
   (`sea_from_contour`, largest water body; corner-only sea links opened first
   so narrow rias survive).
8. **Fine incision at 4 m**: a short stream-power + diffusion run cuts gullies
   along the real drainage; cut depth bounded by `gully_*` below the coarse
   surface; flats get zero erodibility and no deposition (`G_fine = 0`).
   Particle (droplet) erosion is optional (`--drops`, default 0).
9. **Water**: sea shelf, small land floor, rivers carved below 0 m
   (`rivers.carve_rivers`: natural depth 4 m at the mouth shallowing to 1.5 m,
   meanders only where the floodplain is wide, guaranteed connection to the
   sea), isolated pits filled.
10. **Export**: `*_heightmap.png`, `*_settings.json` (import settings, slope
    shares, rivers, non-default params), `*_preview.png`, `*_preview_crop.png`
    (centre 4 km at 4 m/px); `--debug` adds stage previews and a pre-incision
    dump.

Timing on this machine (Core Ultra 9 285H, 16 cores, RTX 5070 Laptop): 3585
map ~68 s on the CPU, ~52 s with the GPU (rest is numba). A 1025 or 2049 map
is a *different world scale* (4 or 8 km with the same relief), so judge the
16 km map at 4097.

### Tools

`tools/contact_sheet.py --tag NAME --seeds 3 7 11 19 5 23 --jobs 6 [-- --set k=v]`
runs seeds in parallel and writes `out/sheets/NAME.png` (tiles with slope and
river stats, targets coloured) and `NAME.json`. `--image crop` shows the 4 m
crops, `--reuse` skips finished seeds.

## Iterations

Previews in `docs/iterations/`.

- **v1** (`kd = 0.004`, no channel threshold): badlands everywhere, 2% of land
  under 3% slope.
- **v2** (`kd = 0.04`, `a_c = 0.12 km^2`, 31 deg talus, rescaling): smooth blobs,
  plateau tops, coast scratches, rivers barely exist (0.05 km^2 of water).
- **v3** (temperate, in commit e28796a): erosion-deposition, chamfer slope
  limit, zoned uplift, graded pinned rivers, valley fill. Rivers held water
  ~10 km inland. Findings:
  - The v2 "plateaus" and lacy uplift came from the **domain warp**: warp
    fields without a short-wavelength cutoff fold over and shred every field.
    Band-limit them (`lmin` ~1.5 km).
  - A hard channel threshold `a_c` gives pillow hills with funnel pits at
    channel heads; a D8-receiver slope limit gives staircase facets. Use
    `a_c = 0` and the isotropic chamfer limit.
  - Particle erosion with a high `min_slope` carves long straight gullies on
    flats (the v2 coast scratches).
- **v4** (tropical, current): paleo landscape + sea-level rise + delta, 4 m
  incision, edge-pinned sea. `v4_tropical_16km.jpg`. Six seeds (3 5 7 11 19
  23): 46-52% of land under 3% slope, ~12% over 40%, peaks 770-1100 m, 2-3
  rivers holding 1.1-1.4 km^2 of water connected to the sea. Findings:
  - The 4 m incision must be depth-bounded, or it re-cuts the main valleys to
    base level and planes peaks down (900 m -> 550 m).
  - Deposition at 4 m piles up along straight D8 flow paths on flats; fill
    levels of adjacent valleys leave steps. Hence `G_fine = 0` and relaxing
    the filled floors.
  - A delta can close a bay into a lagoon that then drains nowhere; such
    water must silt up (or be connected) and rivers re-selected afterwards.

## Next steps

1. Import a 4097 map into a **Tropical** Very Large editor map (Min/Max from
   `_settings.json`, Water 0). Check in game: the navigable-waters layer on the
   rivers and bays (river depth 4 m at the mouth to 1.5 m upstream, unknown
   game threshold), coast and delta look, any artifacts, town placement.
2. Steep land is ~12% (target < 10%); `frac_mtn` lowers it.
3. Optional: biome masks (forest on steep slopes, paddy/farmland on flats,
   mangroves on the delta front) once the mask format is known.
4. GPU offload of the 4 m array stages is done (`xp.py`); GPU diffusion and
   slope limit were not worth it. Further speed must come from numba.
