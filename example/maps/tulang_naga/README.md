# Tulang Naga

Dragon's Spine: a South-East Asian main island split by one long diagonal ridge, a coastal plain on its north-west side, a Langkawi-like cluster of islands and karst islets, and a rocky granite tail in the south.

![preview](tulang_naga_preview.jpg)

| | |
|---|---|
| Game | Transport Fever 3, **Tropical**, **Very Large 1:1** (16.384 km), economy **Tropical** |
| Theme | South-East Asian islands (`islands`), climate `tropical` |
| Seed | **3** (generator), placement seed 1 |
| Heights | -70.7 to 664.3 m; land median 66.7 m |
| Land slope | < 3 %: 26 %, > 40 %: 48 % |
| Towns | 11 (cap 20); street connections: 8/8 edges buildable + 2 sea links (ships) |
| Industries | 22 from the towns' starting needs (demand) |

## Import

1. Copy `tulang_naga_heightmap.png` to your userdata `heightmaps` folder, the biome image and the 3 layer masks to `biomes`, and the `.lua` to `towns_industries` (`...\Steam\userdata\<id>\3493540\local\`).
2. Map Editor: create a **Tropical** editor map (the climate cannot be changed later), **Very Large 1:1**, economy **Tropical**, name list **Asia** (the game names industries after a random town of the list).
3. Terrain: import `tulang_naga_heightmap` with Minimum Height **-80.0**, Maximum Height **670.0**, Water Level **0**.
4. Biomes tab: `tulang_naga_biomes` as the biome image; `tulang_naga_islands`, `tulang_naga_mountains`, `tulang_naga_volcano` as the layers.
5. Towns & Industries: select `tulang_naga_towns_industries`, wait for the right-hand preview to update, click **Import**, wait for it to finish, then click **Import a second time** (`Keep Towns = No`, `Keep Industries = No`) so industries spawn after the imported towns exist and inherit `<nearest town> <type>` names. Then open Main Street Connections, click **Generate**, and save the map.

## Regenerate

Nothing here is hand-edited; the files are the output of:

```
.venv\Scripts\python.exe tf3_terrain.py --theme islands --climate tropical --seed 3 --size 4097 --out out/package/tulang_naga/map
.venv\Scripts\python.exe tools/place_towns_industries.py --map out/package/tulang_naga/map --towns 20 --industries demand --seed 1 --grade
```

at commit `5257c793fa` with the GPU backend (`python tools/package_map.py --verify example/maps/tulang_naga` checks the hashes in `map.json`). The GPU and CPU backends differ by under 0.1 m at a few pixels.

## Files

| File | What |
|---|---|
| `tulang_naga_heightmap.png` | 16-bit heightmap: Map Editor > Terrain > import heightmap |
| `tulang_naga_biomes.png` | biome image (5 tropical biomes, interval centres): Biomes tab |
| `tulang_naga_islands.png` | islands layer mask: Biomes tab |
| `tulang_naga_mountains.png` | mountains layer mask: Biomes tab |
| `tulang_naga_volcano.png` | volcano layer mask (empty): Biomes tab |
| `tulang_naga_towns_industries.lua` | towns and starting industries: Towns & Industries import |
| `tulang_naga_settings.json` | import settings and terrain statistics from the generator |
| `tulang_naga_preview.jpg`, `tulang_naga_placement.jpg` | hillshade preview; towns, industries and street connections |
| `map.json` | seed, commands, commit, import settings, statistics, file hashes |
