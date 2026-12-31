# Transport Fever 3 Facts & Game-File Internals

## Official Wiki Specs

Wiki URL pattern: `https://wiki.transportfever3.com/doku.php?id=<page>` (`gamemanual:...`, `modding:...`).

- **Heightmap import** (`gamemanual:gamemodes:mapeditor`): 16-bit grayscale PNG
  in the userdata `heightmaps` folder; fields Minimum Height (black), Maximum
  Height (white), Water Level (recommended 0). Water is **one flat plane**:
  every river, lake or sea is terrain below 0 m; any closed pit below 0 floods.
- **Climate** (Temperate / Subarctic / Dry / Tropical) is chosen when the editor
  map is created and cannot be changed later. So: create a **Tropical** map of
  the matching size, then import the heightmap. Biome masks can be imported
  (Biomes tab, userdata `biomes` folder), but their file format is not
  documented; export a vanilla map with "Biomes Data" to learn it.
- **Map sizes** (`gamemanual:mapsizes`, 1 px = corner of a 4 x 4 m square, so N
  px covers `(N - 1) * 4` m): Tiny* 1025 (4.1 km), Small 2049 (8.2 km), Medium
  2817 (11.3 km), Large 3585 (14.3 km), **Very Large 4097 (16.4 km)**, Huge*
  5121. (`*` experimental, needs `experimentalMapFeatures`.) Non-square formats
  exist (e.g. Very Large 1:2 = 2817 x 5633).
- **Navigability** (`gamemanual:management:statisticsdatalayers`,
  `modding:vehicles:types`): a per-water-cell state, water "deep enough and not
  obstructed by low bridges"; ships route only through connected navigable
  water. **No depth or width threshold is documented.** A ship-lane example
  sits ~2.1 m below the water surface. Check in game with the navigable-waters
  data layer. Harbours need their landing area in navigable water and road
  access on land.

## From the Game Files (Read-Only Scan, 2026-10-08/09)

- No navigability depth constant exists in Lua/JSON/.mdl (engine-internal).
  The shipped Deluxe maps (`Emerald Shores.sav` tropical, `Northern Gates.sav`,
  `Redrock Bends.sav`) store terrain as `h = -100 + 0.05 * v`; water level 0;
  their rivers are 70–290 m wide and ~17 m deep, coasts reach ~5 m depth 20 m
  offshore.
- **Coordinates** (verified on a game export): `x = col*4 - half`,
  `y = half - row*4`, `half = (N - 1)*4/2`; row 0 of the heightmap is north (`+y`).
- **Tropical climate**: biomes 0–4 (`ocean`, `coast`, `lowland`, `hills`,
  `interior`) and layers `islands` / `mountains` / `volcano`. Import: one
  grayscale Biomes image (0–100% split into 5 equal intervals; we write
  interval centres, 16-bit) plus black/white layer masks, PNG or TGA,
  1/8/16-bit, from userdata `biomes`. Biomes drive tree types, materials and
  industry preferences.
- **`towns_industries` import** (userdata `towns_industries`, Lua
  `function data() return {industries = {...}, towns = {...}} end`): industries
  have `fileName = "::/industries/<tag>/<tag>.con"`, `tag`, `onWater`,
  `position`, `angle`; water industries: `fishing_grounds`, `oil_platform`,
  `sand_excavator`. Town generation: max 0.2 towns/km^2,
  `allowInRoughTerrain = false`; main street connections bridge at most 250 m.
- **Track slopes**: standard 8.5% buildable / 13% max; fields tolerate 0.7.
- **Shore sand is painted by the engine**, not by our biomes: the tropical
  material tree (`climates\tropical\tropical_clima.tree.lua`, a distance map
  from heightmap values < 0) lays sand on all ground within 30 m of water,
  fading out by 55 m, and switches the grass layers off there. It cannot tell
  sea from river. Only steep ground beats it: cliff rock (`clf_rck_01/02`,
  slope remap 0.2–0.3, probably squared slope, i.e. rock from ~24 deg, full
  above ~29 deg / slope 0.55; unverified). Biome 1 does not paint sand (it
  only picks the `gr_tr_02` grass and palms/beach trees).
- **Tropical climate node trees** (`tropical_clima.tree.lua` materials,
  `tropical_gen.tree.lua` native generator, `tropical_import_gen.tree.lua` mask
  import):
  - The **import generator runs only from the Biomes tab** when a biome image
    is supplied; it derives no biomes or layers from the terrain. A heightmap
    import alone keeps the editor map's original biomes. So every climate needs
    its own mask writer to match our terrain.
  - Biome `k` = image value in `[k - 0.5, k + 0.5)`; edges softened (biome 0
    fades in over 70 m, 1–4 bleed 100–250 m outward, 2–4 get ±120 m noise).
  - **Volcano layer** = `mask * (0 <= h < 1000 m)`: mossy/quarry rocks ramp in
    from 100–160 m height, gully rock above 30–50 m; below ~100 m a volcano is
    grass. Keep volcano summits under ~1000 m. **Mountains layer** =
    `mask * same_band * (1 - volcano)`; it only removes forest-floor grass.
  - **Islands layer** only raises tree density on islands; the import rescales
    its heights to 0–80 m by the global maximum under the mask, so one tall
    island thins the trees on all low ones: mask small islets only.
  - **Trees**: hill trees/palms on slopes ~21–41 deg between ~42 and 220 m
    altitude (none above ~220 m, little on flat land), beach vegetation 50–180 m
    from water, cliff shrubs on 36–47 deg slopes within 75 m of water. Ground
    textures per biome are grasses only; no lava texture.
  - **Native generator**: low terrain (hills <= ~290 m, volcano cones ~345 m
    with a crater, islands <= ~80 m and 0.4–1.1 km^2), sea floor -4 m at 200 m,
    -8 m at 400 m, then a step to -29/-50 m; **no rivers** in tropical
    (temperate and dry have river nodes). The climate is built for low islands.
- **Map sizes** (`new_game_or_map_settings_page.tl`, tiles of `64 px + 1`):
  1:1, 1:2 and 1:3 always available, 1:4 and 1:5 experimental. Large 1:1 3585,
  **Large 1:2 2561 x 5121**, Very Large 1:2 2817 x 5633, Medium 1:2 2049 x 4097.
  The heightmap must match the editor map exactly; the long axis is probably
  the image height (`numTilesY`), untested.
- **Towns**: default count = `floor(0.4 * floor(0.2 * map km^2))`: Small 5,
  Medium 10, Large 16, Very Large 21 (`map_editor.tl`, `difficulty_util.tl`).
- **Main street connections** (`map_editor.tl`, C++ `init_streets_util`): the
  editor proposes the Euclidean minimum spanning tree of the towns (Prim's,
  straight-line distance, no cap), routes each edge with A*, bridges up to
  `townConnectionMaxBridgeLength = 250` m, apparently no tunnels. A failed edge
  is skipped ("NOT connected"), which splits the network. Seed 19 v7: 19/20
  built; the failure crossed ~296 m of shallow water between 1 m banks
  ("Too Much Incline"). Generate also connects industries (17/27: collisions,
  construction not possible, incline). The game log is `crash_dump\stdout.txt`.
  Save the map after Generate.
