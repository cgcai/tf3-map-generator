# Nusa Belah

The Cloven Isles: a water-expedient South-East Asian archipelago whose main island is split by a sealed central ridge, surrounded by buildable satellite islands, a limestone tableland, wide shipping channels, zero dead zones, TF3 road-facing industry orientation, and graded building sites.

![preview](nusa_belah_preview.jpg)

| | |
|---|---|
| Game | Transport Fever 3, **Tropical**, **Very Large 1:1** (16.384 km), economy **Tropical** |
| Theme | South-East Asian islands (`islands`), climate `tropical` |
| Seed | **71** (generator), placement seed 1 |
| Heights | -56.5 to 632.6 m; land median 58.7 m |
| Land slope | < 3 %: 25 %, > 40 %: 46 % |
| Towns | 12 (cap 20); street connections: 5/5 edges buildable + 6 sea links (ships) |
| Industries | 27 from the towns' starting needs (demand) |

## Import

1. Copy `nusa_belah_heightmap.png` to your userdata `heightmaps` folder, the biome image and the 3 layer masks to `biomes`, and the `.lua` to `towns_industries` (`...\Steam\userdata\<id>\3493540\local\`).
2. Map Editor: create a **Tropical** editor map (the climate cannot be changed later), **Very Large 1:1**, economy **Tropical**, name list **Asia** (the game names industries after a random town of the list).
3. Terrain: import `nusa_belah_heightmap` with Minimum Height **-60.0**, Maximum Height **640.0**, Water Level **0**.
4. Biomes tab: `nusa_belah_biomes` as the biome image; `nusa_belah_islands`, `nusa_belah_mountains`, `nusa_belah_volcano` as the layers.
5. Towns & Industries: select `nusa_belah_towns_industries`, wait for the right-hand preview to update, click **Import**, wait for it to finish, then click **Import a second time** (`Keep Towns = No`, `Keep Industries = No`) so industries spawn after the imported towns exist and inherit `<nearest town> <type>` names. Then open Main Street Connections, click **Generate**, and save the map.

## Regenerate

Nothing here is hand-edited; the files are the output of:

```
.venv\Scripts\python.exe tf3_terrain.py --theme islands --climate tropical --seed 71 --size 4097 --out out/package/nusa_belah/map --water 0.58 --set isl_plateau_p=1.0 isl_edge_wave=1.0 isl_drown=0.95 isl_other_area=32000000 isl_outline=0.15 isl_spine_off=0.22 isl_hills_w_broad=0.68 isl_u_spine=0.0006 isl_plain_frac=0.76 isl_frac_low=0.58 isl_bench_w=520 isl_pocket_q=0.2 isl2_r_min=1200 isl2_r_max=2800 isl_plateau_area=12000000 isl_plateau_r_min=1100 isl_plateau_r_max=2400 isl_ridge_open=0 sat_n_min=5 sat_n_max=7 sat_r_min=700 sat_r_max=1350 sat_gap_min=500 sat_gap_max=3400 isl_channel_4m=400 isl_channel_min=500 tombolo_n=0 reef_w_max=220 reef_cover=0.35 sea_shelf_w=260 sea_shelf_d=10.0
.venv\Scripts\python.exe tools/place_towns_industries.py --map out/package/nusa_belah/map --towns 20 --industries demand --seed 1 --gap-goal 2450 --fill-cap 12 --grade
```

at commit `225fff4bc7` with the GPU backend (`python tools/package_map.py --verify example/maps/nusa_belah` checks the hashes in `map.json`). The GPU and CPU backends differ by under 0.1 m at a few pixels.

## Files

| File | What |
|---|---|
| `nusa_belah_heightmap.png` | 16-bit heightmap: Map Editor > Terrain > import heightmap |
| `nusa_belah_biomes.png` | biome image (5 tropical biomes, interval centres): Biomes tab |
| `nusa_belah_islands.png` | islands layer mask: Biomes tab |
| `nusa_belah_mountains.png` | mountains layer mask: Biomes tab |
| `nusa_belah_volcano.png` | volcano layer mask (empty): Biomes tab |
| `nusa_belah_towns_industries.lua` | towns and starting industries: Towns & Industries import |
| `nusa_belah_settings.json` | import settings and terrain statistics from the generator |
| `nusa_belah_preview.jpg`, `nusa_belah_placement.jpg` | hillshade preview; towns, industries and street connections |
| `map.json` | seed, commands, commit, import settings, statistics, file hashes |
