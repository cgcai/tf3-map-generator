# TF3 Game Facts & Verified Engine Internals

Verified from the official TF3 wiki (`https://wiki.transportfever3.com`) and
read-only inspection of the TF3 Steam install, `out/game_files/`, and `stdout.txt`.

---

## Map Sizes, Scale & Coordinates

- **Scale:** `1 px` = corner of a `4 × 4 m` square (`N px` covers `(N - 1) × 4 m`).
  Grid sizes are `64 * tiles + 1`.
- **1:1 sizes:**
  - Tiny\* `1025` (4.1 km)
  - Small `2049` (8.2 km)
  - Medium `2817` (11.3 km)
  - Large `3585` (14.3 km)
  - **Very Large `4097` (16.384 km)** — largest standard (non-experimental) size
  - Huge\* `5121` (20.5 km)
  *(\*requires `experimentalMapFeatures = true`)*
- **Non-square formats:** `1:2` and `1:3` always available (`1:4` and `1:5`
  experimental): Medium 1:2 `2049 × 4097`, Large 1:2 `2561 × 5121`, Very Large
  1:2 `2817 × 5633`. Heightmap dimensions must match the editor map exactly.
- **Coordinates (verified on game export):**
  `x = col * 4 - half`, `y = half - row * 4`, `half = (N - 1) * 4 / 2`.
  Row `0` of the heightmap is north (`+y`). Water is `h < 0 m`.
- **Heightmap import:** 16-bit grayscale PNG (`Minimum Height` = black,
  `Maximum Height` = white, `Water Level = 0` recommended). Water is **one flat
  plane**; every river, lake, or sea is terrain `< 0 m`, and any closed pit
  below `0 m` floods.
- **Shipped Deluxe reference maps:** (`Emerald Shores.sav` tropical,
  `Northern Gates.sav`, `Redrock Bends.sav`) encode `h = -100 + 0.05 * v`,
  water level `0`; rivers 70–290 m wide and ~17 m deep; coasts ~5 m deep 20 m
  offshore; median 1 km relief: Emerald Shores `174 m`, Northern Gates `277 m`,
  Redrock Bends `138 m`.
- **Navigability:** Engine-internal (no depth constant in Lua/JSON/.mdl). Ship
  lane example sits ~2.1 m below surface. Always verify in-game with the
  Navigable Waters data layer.
- **Track slopes:** standard `8.5%` buildable / `13%` max; fields tolerate `0.7`.

---

## Climates, Biomes & Tropical Material Tree

- Climate (`Temperate`, `Subarctic`, `Dry`, `Tropical`) is fixed at editor map
  creation and cannot be changed later.
- **Import generator rule (`tropical_import_gen.tree.lua`):** Only runs from the
  Biomes tab when a biome image is supplied; derives **no** biomes or layers
  from terrain alone. A heightmap-only import keeps the editor map's original biomes.
- **Format:** One grayscale Biomes image (`0–100%` split into 5 equal intervals;
  we write interval centres in 16-bit) + black/white layer masks (1/8/16-bit PNG
  or TGA) from userdata `biomes\`.
- **Tropical biomes (0–4):** `ocean`, `coast`, `lowland`, `hills`, `interior`.
  Edges softened: biome 0 fades over 70 m, 1–4 bleed 100–250 m, 2–4 get ±120 m noise.
- **Tropical layers:**
  - `volcano`: `mask × (0 <= h < 1000 m)` — mossy/quarry rocks ramp in at
    100–160 m, gully rock above 30–50 m; below ~100 m is grass. **Keep volcano
    summits `< 1000 m`.** No lava texture exists.
  - `mountains`: `mask × (0 <= h < 1000 m) × (1 - volcano)` — removes forest-floor grass.
  - `islands`: increases tree density on islands, rescaling heights to 0–80 m by
    the global max under the mask. **Mask small low islets only**, or one tall
    island thins trees on all low islets.
- **Shore sand is engine-painted (`tropical_clima.tree.lua`):** Distance map
  from `h < 0` paints sand on ALL ground within `30 m` of water (fading out by
  `55 m`) and switches off grass—cannot distinguish sea from river. Only steep
  cliff rock beats it (rock from ~24°, full above ~29° / slope ~0.55). Biome 1
  does NOT paint sand; it selects coastal grass + palms.
- **Trees:** Hill trees/palms on ~21–41° slopes between ~42–220 m altitude
  (none above ~220 m, sparse on flat land); beach vegetation 50–180 m from
  water; cliff shrubs on 36–47° slopes within 75 m of water.
- **Native tropical generator:** Low terrain (hills ≤ ~290 m, volcano ~345 m,
  islands ≤ ~80 m), **no rivers** (temperate and dry have river nodes).
- **Other climate layers (for future `climates.py` support):**
  - `temperate`: `mountains`, `rivers`
  - `dry`: `coast_hills`, `mesas`, `monument_valley`, `mountains`, `rivers`
  - `subarctic`: `lakes`, `mountains`, `swamps`

---

## Towns, Streets, Economy & Industry Geometry

- **Default town counts:** `floor(0.4 * floor(0.2 * map_km2))` — Small 5,
  Medium 10, Large 16, Very Large 21 (`map_editor.tl`, `difficulty_util.tl`).
  Max density `0.2 towns/km²`, `allowInRoughTerrain = false`.
- **Main Street Connections (`init_streets_util`):** Euclidean MST (Prim's,
  straight-line distance), A* routing per edge, max bridge `250 m`
  (`townConnectionMaxBridgeLength`), no tunnels. Failed edges are skipped
  (`NOT connected` in `stdout.txt`).
- **Towns & Industries Lua format (`towns_industries\*.lua`):**
  `function data() return {industries = {...}, towns = {...}} end`
  - Industry record: `fileName = "::/industries/<tag>/<tag>.con"`, `tag`,
    `onWater`, `position`, `angle`. **No `name` field exists.**
  - Water industries (`onWater = true`): `fishing_grounds`, `oil_platform`, `sand_excavator`.
- **Economies:**
  - `tropic.eco` (used for `islands`): 5 base tier-0 chains (`vegetables`,
    `fish`, `meat`, `planks`, `fuel`) from 7 industries (`farm`,
    `livestock_farm`, `fishing_grounds`, `forest`, `saw_mill`, `oil_platform`,
    `oil_refinery`). Excludes `bricks_works`, `clay_pit`, `cement_plant`,
    `brewery`, `paper_mill`, `printing_press`, `quarry`, and prefers
    `oil_platform` over `oil_well`. Every town starts with **2 balanced needs**:
    1 commercial (`fish`, `meat`, `vegetables`) + 1 industrial (`fuel`, `planks`).
  - `all.eco` (used for `ria_coast`): full industry chains.
- **Verified Land Industry Geometry (from `base\content\industries\*.zip` & `industryutil.lua`):**
  - **Road entrance & snap nodes:** Every land industry's road entrance stub
    exits in local **`-Y` (`-90°`)** into a front `street_cross_01/02` segment.
    TF3's **ONLY free road snap nodes** are the outer **`±X` ends** of
    `street_cross_01/02`—orient cross-streets tangent to the valley/approach
    road and avoid perpendicular hairpins (`> 57°`).
  - **Footprints & skirts:** Flat `mesh_equal` pads reach up to `250 × 168 m`.
    Most industries have ~`46.7 m` `mesh_greater`/`mesh_less` slopes (~40.6°);
    `rubber_farm` has `29.2 m`. **Critical exception: `forest` (Logging Camp)
    has a `0.0 m` skirt (`mesh_equal == mesh_greater == 130 × 120 m`)**, which
    creates **90° vertical cliffs** on hillslopes unless graded!
  - **Field plot extents (`fieldConfig.fields` in `.con.lua`):** Outer pasture/
    crop/tree plot rectangles extend far beyond the main pad:
    - `farm`: up to **314 m**
    - `livestock_farm`: up to **306 m**
    - `cotton_farm`: up to **300 m**
    - `rubber_farm`: up to **286 m**
    - `forest`: up to **277 m**
    Checking only a 60 m or 175 m centre radius lets outer plot corners clip
    underwater!
- **Map Editor naming bug (`map_editor.tl`):** `makeIndustries` runs before
  `makeTowns` on import; see
  [Editor Import & Quirks](../../tf3-ingame-test/references/editor_import_and_quirks.md)
  for the two-pass import workaround.
