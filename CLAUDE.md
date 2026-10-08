# TF3 Map Generator

Out-of-band terrain generator for **Transport Fever 3**. It writes a 16-bit
grayscale PNG heightmap that is imported through the in-game Map Editor. The
goal is a realistic-looking map that is also good to play on. A native in-game
generator (`.gen.lua` + node tree) is explicitly **not** required.

## Ground rules

- Python dependencies go in the project venv `.venv/` only. Never `pip install`
  into the global interpreter. Setup (Windows):
  `py -m venv .venv` → `.venv\Scripts\activate` → `pip install -r requirements.txt`
- Generated outputs go in `out/` (git-ignored). Commit code, docs and small
  preview JPEGs only, never heightmaps.

## TF3 heightmap import facts

Source: TF3 wiki, Map Editor page (`gamemanual:gamemodes:mapeditor`).

- 1 pixel = 4 × 4 m. The file must be a `.png`, ideally 16-bit grayscale. It
  goes in the `heightmaps` folder of the TF3 userdata directory (the Map Editor
  import dialog has a button that opens that folder).
- Import dialog fields: **Minimum Height** (the height of black pixels),
  **Maximum Height** (white pixels) and **Water Level**.
- **Water is one flat plane across the whole map.** The wiki recommends 0 m.
  So every river, lake or sea must be terrain carved below 0 m. Anything
  above 0 is dry land, and any closed pit below 0 floods.
- Map sizes: Very Large 1:1 = 16,384 m = **4097 px**. Smaller sizes are
  1025, 2049 and so on. These come from community sources plus the "same sizes
  as TF2" statement; I couldn't load the wiki's `gamemanual:mapsizes` page, so
  check the exact TF3 table there.
- Optional extras: biome masks can be imported too. The easiest way to learn
  their format is to generate a vanilla map and export with "Biomes Data" on.
  Towns, industries and the road network can be generated in the Map Editor
  after the heightmap import.

## Pipeline (`tf3_terrain.py`)

1. **Layout** on a coarse grid (16 m/px):
   - land/sea from a gradient plus domain-warped noise, with small islands and
     inland seas removed
   - an uplift field running from coastal plain to hills to ridged mountain
     belts
   - rock erodibility from warped strata
2. **Landscape evolution:**
   - implicit stream-power incision (Braun & Willett 2013, n = 1, m = 0.5)
     using priority-flood and D8 routing
   - linear hillslope diffusion
   - a threshold-slope (talus) pass
   - drainage networks and ridgelines come out of the simulation, not out of
     noise
3. **Upsample** to 4 m/px with cubic interpolation, then add slope-scaled
   detail noise.
4. **Fine erosion:** particle hydraulic erosion (numba), then thermal erosion.
5. **TF3 water handling:**
   - a continental shelf for the sea
   - a minimum height for land so coasts stay above water
   - lower courses of large rivers carved below 0 m, tapering upstream
   - isolated below-zero pits filled
6. **Export:**
   - `*_heightmap.png` (16-bit)
   - `*_settings.json` with the import Min/Max/Water values and slope stats
   - `*_preview.png` and `*_preview_crop.png` (centre, 4 m/px)
   - with `--debug`: intermediate stage previews

Hot loops are numba `@njit(cache=True)`. Timing on 2 cloud cores: about 6 s
for `--size 1025` and about 75 s for `--size 4097`. Iterate at 1025 or 2049.

## Status: work in progress, the look is not right yet

Two iterations so far. Previews are in `docs/iterations/`.

- **v1** (`kd = 0.004`, no channel threshold), file `v1_too_rough_4km.jpg`:
  - good dendritic drainage
  - but every square metre is a ridge or a gully, like eroded badlands
  - 45% of land is steeper than 40% slope, and only 2% is under 3%
  - no plains to build on
- **v2**, the current code (`kd = 0.04`, channel threshold `a_c = 0.12 km²`,
  31° threshold slope during evolution plus 40 thermal iterations after
  rescaling), file `v2_too_smooth_16km.jpg`. It overcorrected:
  - the lowlands are featureless smooth blobs with no drainage texture
  - the high ground shows flat, brownish plateau tops
  - there are short linear "scratch" artifacts at a few coastline spots
  - slopes: 27% of land < 3%, 62% < 8%, 7.7% > 40%
- **Rivers barely exist** (0.05 km² of water). The carving only triggers where
  the valley floor is below `--river-height` (14 m), and most valleys sit
  higher than that. This is the biggest realism gap.

### Hypotheses to check

- The plateaus may come from:
  - `mtn` uplift being clipped and saturated at 1, which gives broad
    uniform-uplift blocks
  - large hillslopes (`a_c` = 469 coarse cells) rounding into domes under
    strong diffusion
  - the post-scaling thermal pass
  Inspect `out/*_dbg1_evolved.png` (coarse result) to see which.
- The right `kd` is probably around 0.008–0.015. Could also make diffusion
  weaker in high-uplift zones.
- Rivers need a graded long profile that reaches 0 m at the coast. Options:
  - pin trunk channels to a concave profile toward sea level after evolution
  - give the coastal plain near-zero uplift so trunks stay low
  - carve trunks first and let the terrain evolve around them

### Next steps

1. Tune evolution parameters at `--size 1025 --debug`. Compare against the v1
   and v2 previews.
2. Fix the rivers so a few major rivers hold water well inland, with a wide
   floodplain where they're carved.
3. Check playability on the slope histogram. Rough targets, adjustable:
   - at least 30% of land under 3% slope
   - under 10% steeper than 40%
   - continuous low corridors between regions
4. Generate a 4097 map, import it in TF3 (Min/Max from `_settings.json`,
   Water 0) and check the coastlines, rivers and artifacts in game.
5. Optional: export biome masks (forest, rock, etc.) from slope, height and
   moisture.
