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
  preview JPEGs only, never heightmaps - except finished maps the user asks
  to keep, packaged with `tools/package_map.py` under `example/maps/<slug>/`
  (heightmap, biome masks, towns/industries, `map.json` with seed, commands,
  commit, versions and hashes, README with import steps).
- Commit at meaningful milestones with clear messages.
- Prefer wall-clock speed over tokens: run seeds in parallel
  (`tools/contact_sheet.py`). The main session is the **orchestrator**: it
  splits work into pieces with clear file ownership, delegates them to
  parallel background subagents, stays responsive to the user, reviews and
  integrates (docs, commits). Agents sharing the working tree must not run
  git checkout/reset/stash or edit files outside their list.

## Design direction (from the user)

**Themes** (2026-10-09): the generator makes several landscape styles,
`--theme NAME` (`--list-themes`); `ria_coast` (below, the default) and
`islands` (see "Islands theme"). Do not fixate on tropical: themes list the
game climates they support (`--climate`), and new themes/climates must fit
the seam (`tf3map/themes/`, `tf3map/climates.py`). The rules on water,
ports, dredging, water level, size, economy and town/industry placement
below hold for every theme.

### ria_coast (default)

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
- **Target size: Very Large 1:1 (4097 px, 16.4 km)**, the default `--size`
  (chosen 2026-10-08 so enough towns fit; Large 3585 before), with **20
  towns** (`--towns 20`; the game's own default there would be 21). A seed
  gives a different landscape at each size (the noise is drawn on the map
  grid), so seeds must be re-chosen when the size changes.
- **Seed 17 at Very Large is the canonical map** (chosen 2026-10-08 from a
  12-seed Very Large sheet, `out/sheets/vl_seeds`; runner-up 31): sea on
  the west, a ria bay with branching arms in the NW and Ha Long islands
  offshore, three rivers draining west from one range in the SE (~1360 m)
  through hill country to coastal/deltaic plains, a karst plain in the
  north. **No offshore island** (the user declined it). At Large the
  shortlist was 37, 41, 29, 19, 11 (37 canonical there); those stay useful
  regression seeds. Every region, including karst islands and hills, needs
  a reason to go there (a town or industries); put some resources on
  plateau tops.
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
- **Towns and industries where they would really be**: towns at estuary
  heads / lowest bridging points, delta and bay-head towns, confluences,
  valley mouths, pass gateways; industries next to their inputs and markets
  by *route* distance (never an oil refinery across the range from its
  crude, as the stock game does). **A reason to go to every part of the
  map** (resources out in the hills, range and plateaus). Default town count
  as the game's (Large 1:1: 16), towns >= ~2 km apart, and every edge of the
  game's town-connection tree buildable.
- **River look** (user, 2026-10-08): narrow near the source, wide at the
  mouth; upstream the valley floor rises and the banks get higher and
  steeper (the flat water plane forbids a climbing river); no beach-like
  gentle banks.

### Islands theme (user, 2026-10-09/10)

- Why: the game's tropical climate is tuned for an archipelago (its native
  generator has Ocean/Islands sliders, no rivers, sand on every shore).
  **South-East Asian islands** (Taiwan, Phuket, Bali, Singapore, Java,
  Borneo, Koh Samui/Phangan, Langkawi, Lantau, Nusa Penida, El Nido...).
  **Avoid rivers.** Sea on all edges, one connected water body.
- **Force the player to interact with all islands.** The **main island is
  divided by a central ridge** (a continuous crest) so routes must go
  round it, over a pass or through a tunnel.
- **Passes and the way round are optional** (user, 2026-10-10): one seeded
  draw, `isl_ridge_open` (own random stream; `--set` forces a level), sets
  how open the ridge is, from 0 sealed (no road at all: the player grades,
  tunnels or uses boats) to 3 (a low col plus a gentle way round). The
  level and the measured crossing and round grades are reported in
  settings.json and on the sheet. (Before: a gentle way round at least
  one end on every map.)
- **No sculpted passes** (user, 2026-10-10, after the v54 s4 test: "reads
  too artificial"): graded pass valleys (filled floors, lowered cols) were
  removed. For now (user: "a natural looking map I have to plan
  around") there are no passes of any kind: cols come from the evolution
  only, and `isl_ridge_open` only decides whether there is a way round.
- **Plains not dead flat** (same test): hills get the ria relief
  exaggeration; plains keep relief (piedmont fans, swells, knolls, beach
  ridges, dry channels) while staying buildable.
- **Tombolos are broad isthmuses** (user, 2026-10-10), natural necks of
  land several hundred metres wide, not thin sand bars.
- **Smaller islands are one terrain feature each** (no dividing ridge), and
  **each must support a town or an industry** (buildable) while looking
  natural; game concessions are fine (flat aprons/terraces) as long as it
  stays visually appealing.
- **Only formations of the region**: no Guilin tower karst on land and no
  Danxia (they do not occur with these islands); sea karst islets (Phang
  Nga, El Nido) are regional and stay.
- **The volcano is off** (`isl_volcano=1` still builds it): it took a lot
  of space and reads as bolted on. User (2026-10-10): rework it later,
  possibly as its own theme (a Bali-like volcanic island). When on:
  compact, < ~950 m (the game's volcano layer only counts below 1000 m).
- **Seed 11 is the user's favourite** (v57, 2026-10-10): a main island
  with two sides and a smaller north island with buildable space. Keep
  its character when changing the theme; check it in every crop set.
- Town/industry rules carry over. The placement tool gives every island
  (and each side of the ridge) a role linked to other regions by chains.
  **20 towns is a ceiling, not a target** (user, 2026-10-10): towns only
  at logical sites with Chaoshan spacing, best first, stop when no good
  site is left; no gap-fill towns. Coverage comes from industries.
  **Target 11-14 settlements** on a Very Large islands map (user,
  2026-10-14, Tulang Naga: 10 was too few for the game's balance, 15 too
  dense). The game's own default is 21 for Very Large (0.4 x 0.2 towns
  per km^2 of the whole map, sea included), and industries are also set
  per km^2 of map, so few towns concentrate industries and pollution.
- **Tropical economy** (user, 2026-10-14): island maps use the climate's
  own economy (`tropic.eco`): no brickworks, clay pit, cement plant,
  brewery, paper mill or printing press (bricks ran as an "infinite
  resource machine"); oil from oil platforms (oil well only as the game's
  fallback); create the editor map with the Tropical economy. Every town
  starts with exactly 2 needs, 1 commercial (fish, meat, vegetables) and
  1 industrial (fuel, planks), balanced across towns as the game does;
  unknown cargos are dropped on import, leaving a town with 1 need.
- Industry names: the Lua has no name field (the editor's record has none;
  the game names industries from the map's name list).

## Paths (this machine)

- **Game install** (read only; writing anything there needs the user's
  approval): `C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3`
  - Scripts and configs are inside `.zip` archives in `base\content\`
    (`base`, `climates`, `economy`, `game_mechanics`, `scripts`, `gui`,
    `locale`, `names`, ...) and in `dlcs\...`, `mods\release\...`.
    `tools\extract_game_files.py` copies all their text files (Lua, Teal,
    .mdl, JSON) to `out\game_files\` (git-ignored) for grepping.
  - Unpacked: `base\content\industries`, `assets\industries`,
    `terrain\materials`, `rendering`, `vehicle\ship`, ...
  - Deluxe reference maps: `dlcs\urbangames_deluxe_upgrade_pack\maps\`
    (`Emerald Shores.sav` tropical, `Northern Gates.sav`, `Redrock Bends.sav`).
- **Userdata**: `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\`
  with `heightmaps\`, `biomes\`, `towns_industries\` (imports and game
  exports), `save_maps\` (editor maps), `crash_dump\stdout.txt` (game log).
  Copy test sets there only after the user approves, with `claude` in every
  file name (current sets: `claude_isl_s3_*` = example/maps/tulang_naga at a831ddc (tropical economy, 2026-10-14) and `claude_isl_s11_*`, islands v62, generator 33bce36 + placement e946c20; all older sets removed 2026-10-10).
  Verify copies by hash. Deleting there also needs approval; PowerShell's
  Remove-Item is blocked under `Program Files`, Git Bash `rm` works.
- **Wiki**: `https://wiki.transportfever3.com/doku.php?id=<page>` (pages
  `gamemanual:...`, `modding:...`).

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
- **Shore sand is painted by the engine**, not by our biomes: the tropical
  material tree (`climates\tropical\tropical_clima.tree.lua`, a distance map
  from heightmap values < 0) lays sand on all ground within 30 m of water,
  fading out by 55 m, and switches the grass layers off there. It cannot
  tell sea from river. Only steep ground beats it: cliff rock
  (`clf_rck_01/02`, slope remap 0.2-0.3, probably squared slope, i.e. rock
  from ~24 deg, full above ~29 deg / slope 0.55; unverified). Biome 1 does
  not paint sand (it only picks the `gr_tr_02` grass and palms/beach trees).
- **Tropical climate node trees** (read 2026-10-09; `tropical_clima.tree.lua`
  materials, `tropical_gen.tree.lua` native generator,
  `tropical_import_gen.tree.lua` mask import):
  - The **import generator runs only from the Biomes tab** when a biome image
    is supplied; it derives no biomes or layers from the terrain. A
    heightmap import alone keeps the editor map's original biomes. So every
    climate needs its own mask writer to match our terrain.
  - Biome k = image value in [k-0.5, k+0.5); edges softened (biome 0 fades in
    over 70 m, 1-4 bleed 100-250 m outward, 2-4 get +-120 m noise).
  - **Volcano layer** = mask x (0 <= h < 1000 m): mossy/quarry rocks ramp in
    from 100-160 m height, gully rock above 30-50 m; below ~100 m a volcano
    is grass. Keep volcano summits under ~1000 m. **Mountains layer** = mask
    x same band x (1 - volcano); it only removes forest-floor grass.
  - **Islands layer** only raises tree density on islands; the import
    rescales its heights to 0-80 m by the global maximum under the mask, so
    one tall island thins the trees on all low ones: mask small islets only.
  - Trees: hill trees/palms on slopes ~21-41 deg between ~42 and 220 m
    altitude (none above ~220 m, little on flat land), beach vegetation
    50-180 m from water, cliff shrubs on 36-47 deg slopes within 75 m of
    water. Ground textures per biome are grasses only; no lava texture.
  - Native generator: low terrain (hills <= ~290 m, volcano cones ~345 m
    with a crater, islands <= ~80 m and 0.4-1.1 km^2), sea floor -4 m at
    200 m, -8 m at 400 m, then a step to -29/-50 m; **no rivers** in
    tropical (temperate and dry have river nodes). The climate is built for
    low islands.
- **Map sizes** (`new_game_or_map_settings_page.tl`, tiles of 64 px + 1):
  1:1, 1:2 and 1:3 always available, 1:4 and 1:5 experimental. Large 1:1
  3585, **Large 1:2 2561 x 5121**, Very Large 1:2 2817 x 5633, Medium 1:2
  2049 x 4097. The heightmap must match the editor map exactly; the long
  axis is probably the image height (numTilesY), untested.
- **Towns**: default count = floor(0.4 * floor(0.2 * map km^2)): Small 5,
  Medium 10, Large 16, Very Large 21 (`map_editor.tl`, `difficulty_util.tl`).
- **Main street connections** (`map_editor.tl`, C++ `init_streets_util`):
  the editor proposes the Euclidean minimum spanning tree of the towns
  (Prim's, straight-line distance, no cap), routes each edge with A*,
  bridges up to `townConnectionMaxBridgeLength = 250` m, apparently no
  tunnels. A failed edge is skipped ("NOT connected"), which splits the
  network. Seed 19 v7: 19/20 built; the failure crossed ~296 m of shallow
  water between 1 m banks ("Too Much Incline"). Generate also connects
  industries (17/27: collisions, construction not possible, incline). The
  game log is `crash_dump\stdout.txt`. Save the map after Generate.

## Pipeline (`tf3_terrain.py` -> theme -> `tf3map/pipeline.py`)

Package layout: `params.py` (shared tunables, overridable with
`--set key=value`), `themes/` (registry: `Theme` = name, title, summary,
inspiration, climates, CLI defaults, params merged over PARAMS, generate;
`ria_coast.py`, `islands.py`), `climates.py` (game climates: biome and layer
names, mask writer; tropical only), `layout.py`, `evolve.py`, `coast.py`,
`rivers.py`, `landforms.py` (Danxia mesas, tower karst, karst islands),
`islands.py` + `island_params.py` (the islands theme), `biomes.py`,
`kernels.py` (numba), `noise.py`, `render.py`, `pipeline.py` (the ria
pipeline `generate_ria_coast` and the shared stages `raise_relief`,
`valley_floors`, `fine_incision`, `slope_cap`, `export`), `xp.py`
(optional GPU backend). Adding a theme: a module in `themes/` with `THEME`
(import its pipeline inside `generate`) and one line in
`themes/__init__.py`. Adding a climate: an entry in `climates.py` with the
names from the game's `<name>.clima.lua` and a mask function. Every
`_settings.json` records `theme` and `climate`; the tools read them.

Opt-in shared options (params.py; off by default so the ria canonical map
stays byte-identical, on in the islands theme): `flow_random` (coarse
evolution draws each receiver among the downslope neighbours with
probability ~ slope^p: no D8 grid snapping of trunk valleys, relief ~10 %
higher; evolve needs `flow_random=..., seed=...`), `face_cap` (slope_cap
holds the cap on both triangle faces of every 2x2 cell, not only per
direction: 64.5 -> 55.1 deg max) and `crest_round_k` (`round_crests`
before the fine incision: convexity-scaled lowering of knife-edge crests;
`keep` protects cliffs and cones).

The ria_coast pipeline:

GPU backend (`xp.py`): 4 m array stages are `@xp.stage` functions (host
arrays in/out, `xp.np`/`xp.nd` inside; CPU redo on out-of-memory; must not
draw from `rng`). Numba and coarse-grid work stay on the CPU. `--cpu` /
`TF3_GPU=0` is byte-identical to the CPU code; the GPU differs by < 0.1 m at
a few pixels. Setup: `pip install -r requirements-gpu.txt` (CuPy, CUDA 12
wheels, no toolkit needed).

1. **Paleo layout** (16 m/px coarse grid, `layout.py`): open sea pinned along
   one map edge (`sea_strip`) plus a smooth paleo coastline. Terrain
   provinces as noise-warped ellipses in (across, along) coordinates from the
   sea edge: the range in one inland area (`mtn_*`, ridges along the trend
   with saddles = passes), tower karst on the other side (`karst_*`), a
   red-bed Danxia zone between (`danxia_*`), granite hill massifs and
   lowland basins elsewhere (`frac_low`, `basin_amp`). Uplift, erodibility
   (strata along the trend, soft basins), per-zone diffusivity.
2. **Landscape evolution** graded to the paleo coast (`evolve.py`): priority-
   flood + D8, implicit stream power with deposition (Yuan et al. 2019 xi-q
   model, `G`; one Gauss-Seidel pass when G = 0), linear diffusion, isotropic
   threshold-slope limit (16-direction chamfer Lipschitz clamp).
3. **Sea-level rise** (`coast.transgress`): the sea rises until `--water` of
   the map floods (bounded by `slr_min/max`), using the depression-filled
   surface, so all flooded water is connected. Lower valleys become rias.
4. **Delta + rivers**: the largest river fills its drowned valley/bay with a
   flat plain (`build_delta`, geodesic distance through the water) and an
   explicit falling course to the front; bays it closes off silt up.
   Drainage is re-routed and the rivers picked (`select_rivers`: D8 loops
   cut within 160 m, and wide detours within 1 km where the shortcut stays
   on flat plain, e.g. a path skirting the delta's edge). Floodplain profile `coast.fp_profile`: fp_grad plus a concave-up
   `fp_rise` over the wet reach, so the banks rise from ~1 m at the mouth to
   ~12 m at the head (one water plane: an entrenched upper course stands in
   for a river that climbs).
5. **Evolution after the rise** with river corridors pinned to the profiles
   and deltas held; then Danxia mesas (`landforms.danxia_blocks`): broad
   blocks from the smoothed hill mass of the zone, split by gorges along two
   joint sets, each a cuesta tilted down a regional dip (cliff 90-165 m on
   the up-dip side, a climbable back slope on the other); own random stream.
   `danxia_blocks = 0` restores the v5-v8 caprock transfer.
6. **Valley floors** (`kernels.valley_fill`): alluvial fill by drainage area,
   capped by local relief, relaxed to a smooth harmonic surface; seams
   between floors and hillsides rounded.
7. **Upsample to 4 m**, light detail noise; the sea is the 0 m contour
   (`sea_from_contour`; corner-only sea links opened first so rias survive).
8. **Fine incision at 4 m**: a short stream-power + diffusion run cuts gullies
   along the real drainage; cut depth bounded by `gully_*` below the coarse
   surface; flats get zero erodibility and no deposition (`G_fine = 0`).
   Then tower karst (Poisson-disk towers, fengcong clusters) in its zone.
9. **Water**: sea floor (`coast.seabed`: shallow silty shelf, deeper off rock;
   one natural deep harbour in the most sheltered rocky bay, a bowl along its
   shores plus a widening trough down mid-water to equally deep open sea),
   karst islands, land floor; rivers carved below 0 m (`rivers.carve_rivers`):
   - width = regime width (10 sqrt(A km^2), min 24 m) narrowing to half over
     the top quarter of the wet reach, plus an exponential estuary funnel
     (1.5x the mouth width over 0.3 of the wet reach), +-10% irregularity;
   - depth 8 m at the mouth to 3 m at the head, capped by the median depth
     of the bay (never deeper than the bay), the last 400 m fading to the sea
     floor at the mouth;
   - banks steepest at the water line (no flat shelf, which the game paints
     as beach) and steepening upstream (slope 0.4 -> 1.0); cut banks steeper
     and point bars gentler on bends;
   - meanders only where the floodplain is wide; mild wandering elsewhere;
   - the channel breaks through to the sea where it first comes within
     `river_break_gap` of it (no strips or islands between river and sea);
     a mouth on a narrow ria arm continues along it as an estuary; mouths
     open like funnels; every carved pixel is checked to reach the sea.
   Isolated pits filled.
10. **Export**: `*_heightmap.png`, `*_settings.json` (import settings, slope
    shares, rivers, deep harbours, biome shares, non-default params),
    biome masks (`*_biomes.png` 16-bit, `*_islands/_mountains/_volcano.png`;
    coast biome only within `biome_coast_d` of the sea), `*_preview.png`,
    `*_preview_crop.png`; `--debug` adds stage previews and a dump.

The islands pipeline (`islands.generate`): island layout (main island as a
bent superellipse with an off-centre spine, satellites, plateau and
optional volcano sites; sea on all edges) -> evolution graded to the paleo
coast -> 5 m sea-level rise -> infill (narrow arms and bays silted into
bay-head / strand plains: no river-like water) -> evolution after the rise
-> `ensure_ridge` (crest kept high) and `ensure_route_round` (a gentle way
round one end; a graded col only as a last resort) -> `raise_relief` ->
alluvial plains as a fill surface `max(hills, fill)` with a footslope ->
upsample -> plateau island rebuild, optional volcano -> `fine_incision` ->
tombolos -> reef sea floor (fringing reefs by shelter, gaps at bay heads,
two deep harbours) -> beach faces -> sea karst + lagoon island, coral cays
-> `slope_cap` -> `export` (islands mask = small low islets only, volcano
mask = the cone); `ridge_report` adds ridge and per-island stats
(`ridge`, `other_islands`) to settings.json.

Timing on this machine (Core Ultra 9 285H, 16 cores, RTX 5070 Laptop): 3585
map ~68 s on the CPU, ~52 s with the GPU (rest is numba); much slower while
the game or other runs load the CPU. A 1025 or 2049 map is a *different
world scale*, so judge maps at their real size.

### Tools

- `tf3_terrain.py [--theme NAME] [--climate C] --seed S --out PREFIX`;
  `--list-themes` lists the themes (title, climates, default sea share,
  inspiration, overrides). The project skill `.claude/skills/tf3-map`
  describes the whole workflow (themes, sheets, placement, test sets,
  packaging).
- `tools/contact_sheet.py [--theme NAME] --tag NAME --seeds 3 7 11 19 5 23 --jobs 6 [-- --set k=v]`
  runs seeds in parallel and writes `out/sheets/NAME.png` (tiles with slope
  and river stats, targets coloured) and `NAME.json`. `--image crop` shows
  the 4 m crops, `--reuse` skips finished seeds.
- `tools/place_towns_industries.py --map PREFIX [--towns N] [--seed S]
  [--industries demand|raw|starter|all | --all-industries] [--check FILE.lua]`
  writes `PREFIX_towns_industries.lua` (editor import) and
  `PREFIX_placement.png`: towns at geographic sites (+ upland villages) up
  to --towns (a cap), the editor's town-connection MST checked buildable,
  terrain- and route-aware industries, no ports, self-validating. Default
  `demand`, as the editor does (map_editor.tl generates industries from the
  towns' cargo needs; the vanilla export's industries are exactly its
  towns' need chains): per needed cargo, the chain from all.eco
  `cargoRequiredIndustries`, count ~ 2.7 x towns needing it x weight (K
  fitted to the vanilla export), nothing else (no mines unless a chain
  needs them). The game spawns more as it develops
  (industryDevelopment.spawnIndustries, a processor needs its
  requiredIndustryTags on the map). `raw` = only input-free industries,
  `starter` + tier-0 processors, `all` = every chain. Town needs:
  1 commercial + 1 industrial, tier 0, as the game starts every town
  (more only at levels 5/7/9/11 after deliveries).
  Industry names cannot be imported (the editor's record has position,
  angle, onWater, fileName, tag); the game names them "<random town from
  the map's name list> <type>", so pick the Chinese name list when
  creating the editor map (Asia for the islands theme). The log/PNG
  suggest "<nearest town> <type>".
  Several landmasses (islands theme, or any map with them): towns go on
  every landmass with room (>= 5 km^2 with a town footprint; islets with a
  village footprint); an MST edge between landmasses is a **sea link**
  (the editor fails it; ships), but each landmass's towns must connect by
  their own edges. **Interaction regions**: each landmass >= 2 km^2 (small
  islets grouped) and the main island's two sides of its dividing ridge
  (split where road distance across is >= 1.6x straight); raw resources get
  a home region (`specialise`), town needs favour cargo made elsewhere, and
  `link_regions` gives every region a chain partner in another region (by
  ship, round the ridge or over the pass). At most one street edge crosses
  the ridge (a "ridge link" if the editor cannot build it). Island site
  types: harbour town, bay-head beach town, isthmus town, volcano-flank
  village, islet fishing village; no river types. Town names follow the
  theme (`NAME_SETS`: South China / South-East Asian).
- `tools/extract_game_files.py`: the game's zipped Lua/JSON to
  `out/game_files/` for reading.
- `tools/package_map.py [--theme NAME] --name NAME --seed S [--towns 20]` regenerates a
  map from scratch with the committed code and packages it under
  `example/maps/<slug>/`; `--verify example/maps/<slug>` regenerates and
  compares hashes (same backend: GPU and CPU differ by < 0.1 m).
- **Example maps**: `example/maps/chaoshan_coast` (seed 17, Very Large,
  tropical; the v12 test set, user-approved 2026-10-09);
  `example/maps/tulang_naga` (islands seed 3) and `example/maps/bukit_meja`
  (islands seed 11), the v62 test sets (user-approved 2026-10-10). No hand
  edits.

Test set for the user: `tf3_terrain.py --seed 17 --out out/vl7/s17`, then
`place_towns_industries.py --map out/vl7/s17 --towns 20`; copy `heightmap`,
`biomes` + 3 layer masks and `towns_industries.lua` into the userdata
folders as `claude_s17_*` (with approval). Import: create a **Tropical,
Very Large 1:1** editor map with the **All industries** economy (the v7 test
ran `tropic.eco`, which lacks beverages/books/cement/bricks/paper), Min/Max
from `_settings.json`, Water 0; Biomes tab: the biomes image plus
islands/mountains/volcano layers; Towns & Industries import; Main Street
Connections, Generate, then save.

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
- **v4** (tropical): paleo landscape + sea-level rise + delta, 4 m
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
- **v5-v7** (first in-game test, then Large 1:1, seed 19 canonical): the user
  found v4 too flat with solid impassable mountain blocks. Composite
  provinces (range in one area with passes, Danxia mesas by a caprock
  transfer function since evolution dissected plateaus away, tower karst and
  Ha Long islands), biome masks, silty shelf with one deep harbour, river
  mouths blended into the sea floor and never deeper than the bay, explicit
  delta courses and loop cutoffs (geodesic flow paths hooked on the delta),
  funnel mouths, estuaries along narrow ria arms, placement tool. Seed 19:
  36% of land < 3% slope, 27% > 40%, peaks ~830 m, 3 rivers.
- **v8** (second in-game test of seed 19): karst praised. Fixed: sandy,
  flat river banks (engine sand within 30 m of water; now steep banks rising
  upstream, rock in the upper course), constant river width (now tapering
  ~200 m -> ~15 m), a two-circle island at the middle river's mouth (river
  ran along the shore; now breaks through), a dredged-looking harbour
  channel (now a natural trough), too many towns (16) and a failed street
  connection (MST check in the placement tool). GPU backend merged.
  Corridor edges still leave low terraces (~1.5 m) beside the rivers.
- **v9** (seed 37 canonical, from a 12-seed sheet): estuary funnels follow a
  path smoothed in proportion to the channel width (a wide funnel no longer
  traces small wiggles of the coarse path into a string of beads), meander
  wavelength from the channel width, meanders fade out in the funnel mouth;
  wide flat-plain detours cut; Danxia as tilted blocks (the caprock version
  read as thin winding cliff lines). Shortlist 37/41/29/19/11 all clean.

- **v10** (first in-game test at Very Large, seed 17): steep faces stretch
  the game's top-projected terrain textures (a 76 deg karst wall looked
  smeared): a final 55 deg slope cap (`max_slope_deg`), karst walls 58 deg
  and broader towers (height/radius 0.95-1.4), Danxia cliffs 52 deg.
  Karst towers stayed as tall as the hill summits beside the plain (real
  towers rise 50-200 m and stand well below the ranges): heights 40-200 m
  (median 85) and at most 0.65 of the surrounding hill relief. Above the
  water's head a river went on as a flat, rock-walled dry trench with a
  round end; now a creek whose bed climbs to the floodplain over 1 km,
  narrowing, with 0.35 side slopes. Bend asymmetry smoothed (it hatched
  narrow channels). Towns keep 700 m from river heads (Mianhu grew over
  one). River-bank sand confirmed as the engine's: a rock strip where our
  banks are steep, then 30-55 m of sand.
  The map read flat in game except the range. The shipped maps' 1 km
  relief (median): Emerald Shores 174 m, Northern Gates 277, Redrock Bends
  138; ours 123 (and their rivers are ~17 m deep, so the game's designers
  exaggerate vertically). Height above the drainage network (HAND, A >=
  0.5 km^2) is now raised x1.7 in the hills and x1.15 in the range after
  the coarse evolution (valley floors, corridors, delta and plains stay):
  seed 17 median 1 km relief 196 m, max 1510 m, <3% 30% of land, >40% 44%;
  s_c_fine 42 deg. The slope cap also trims ridge/cliff corners (a 55 deg
  rise in x and y at once is a 63 deg face): nothing over 58 deg.
  Mountain artifacts: flat valley fills in steep and mountain valleys made
  stepped "puddles" and D8 zig-zag floors, and a D8 trunk channel locked to
  a grid row left a 3.6 km dead-straight valley. Fill now only where the
  channel gradient is under 2-6 % and not in the range (`fill_grad_*`,
  x (1 - mtn)^2), with softened outlines; heights in the range are sampled
  through a smooth ~60 m displacement (`mtn_warp`, own random stream, away
  from river corridors) at upsampling. A deeper fix would be D-infinity /
  multiple-flow routing or stochastic receivers in the evolution (changes
  every seed's look).

- **v11** (in-game test of v10): hills "feel right". Karst read as cones or
  mounds: walls back 2/3 of the way to v9 (70 deg, height/radius 1.2-2.1)
  with a 70 deg cap on karst towers only (`karst_max_slope_deg`; 55 deg
  elsewhere). Headwaters still read as a dry trench (the entrenched
  floodplain is ~12 m above the water at the head): the creek above the
  water is now only `river_creek_depth` 2 m deep, and round the water's
  head the valley floor is lowered in a gentle bowl (`river_head_grade`
  3 %, blended into the floor, not into hillsides), so the river fades out
  in a shallow pool.

- **v12**: the game paints the dry headwater bowl as one big beach (sand
  within 30-55 m of water), so the bowl and the dry creek are gone: the
  river narrows to a point over its last 300 m (`river_head_point`) and
  the channel closes within 80 m of the water's end. Danxia blocks read as
  rectangles (straight joint gorges crossing at right angles, square
  opening): joint directions now drift (+-20 deg over ~3.5 km), gorges
  wander ~90 m, vary in width and die out within ~1 km, block outlines are
  rounded (smoothed mask, disk opening).

## Next steps

1. In game (v9, seed 37): river banks (rock vs sand), navigability of the 1.3-2.4 m
   deep rivers (they follow the shallow bay depth) and the harbour, street
   and industry connections with the new placement.
2. Thought experiments asked by the user (not started): an offshore
   Hong Kong / Lamma-style island with a town (needs more sea; easier on a
   1:2 map), and Large 1:2 support (generalise the square-grid assumptions).
3. Optional: mangroves on the delta front, finer biome detail.
