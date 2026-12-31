# Bukit Meja

Table Hill: a South-East Asian main island with two sides divided by a central ridge, a broad western plain, and a buildable tableland island to the north.

![preview](bukit_meja_preview.jpg)

| | |
|---|---|
| Game | Transport Fever 3, **Tropical**, **Very Large 1:1** (16.384 km), economy **All industries** |
| Theme | South-East Asian islands (`islands`), climate `tropical` |
| Seed | **11** (generator), placement seed 1 |
| Heights | -62.8 to 631.3 m; land median 43.3 m |
| Land slope | < 3 %: 34 %, > 40 %: 41 % |
| Towns | 12 (cap 20); street connections: 9/9 edges buildable + 2 sea links (ships) |
| Industries | 21 from the towns' starting needs (demand) |

## Import

1. Copy `bukit_meja_heightmap.png` to your userdata `heightmaps` folder, the biome image and the 3 layer masks to `biomes`, and the `.lua` to `towns_industries` (`...\Steam\userdata\<id>\3493540\local\`).
2. Map Editor: create a **Tropical** editor map (the climate cannot be changed later), **Very Large 1:1**, economy **All industries**, name list **Asia** (the game names industries after a random town of the list).
3. Terrain: import `bukit_meja_heightmap` with Minimum Height **-70.0**, Maximum Height **640.0**, Water Level **0**.
4. Biomes tab: `bukit_meja_biomes` as the biome image; `bukit_meja_islands`, `bukit_meja_mountains`, `bukit_meja_volcano` as the layers.
5. Towns & Industries: import `bukit_meja_towns_industries`. Then Main Street Connections, Generate, and save the map.

## Regenerate

Nothing here is hand-edited; the files are the output of:

```
.venv\Scripts\python.exe tf3_terrain.py --theme islands --climate tropical --seed 11 --size 4097 --out out/package/bukit_meja/map
.venv\Scripts\python.exe tools/place_towns_industries.py --map out/package/bukit_meja/map --towns 20 --industries demand --seed 1
```

at commit `76de8e96bc` with the GPU backend (`python tools/package_map.py --verify example/maps/incomplete/bukit_meja` checks the hashes in `map.json`). The GPU and CPU backends differ by under 0.1 m at a few pixels.

## Files

| File | What |
|---|---|
| `bukit_meja_heightmap.png` | 16-bit heightmap: Map Editor > Terrain > import heightmap |
| `bukit_meja_biomes.png` | biome image (5 tropical biomes, interval centres): Biomes tab |
| `bukit_meja_islands.png` | islands layer mask: Biomes tab |
| `bukit_meja_mountains.png` | mountains layer mask: Biomes tab |
| `bukit_meja_volcano.png` | volcano layer mask (empty): Biomes tab |
| `bukit_meja_towns_industries.lua` | towns and starting industries: Towns & Industries import |
| `bukit_meja_settings.json` | import settings and terrain statistics from the generator |
| `bukit_meja_preview.jpg`, `bukit_meja_placement.jpg` | hillshade preview; towns, industries and street connections |
| `map.json` | seed, commands, commit, import settings, statistics, file hashes |
