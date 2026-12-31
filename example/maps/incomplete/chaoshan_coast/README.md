# Chaoshan Coast

A South China coast after the Chaoshan region: a ria bay with branching arms and Ha Long-style karst islands in the north-west, three rivers running west from a 1500 m range through granite hill country to deltaic plains, a tower-karst plain and red-bed Danxia mesas.

![preview](chaoshan_coast_preview.jpg)

| | |
|---|---|
| Game | Transport Fever 3, **Tropical**, **Very Large 1:1** (16.384 km), economy **All industries** |
| Seed | **17** (generator), placement seed 1 |
| Heights | -16.0 to 1493.8 m; land median 65.8 m |
| Land slope | < 3 %: 28 %, > 40 %: 46 % |
| Towns | 19 (cap 20); street connections: 18/18 edges buildable |
| Industries | 20 from the towns' starting needs (demand) |

## Import

1. Copy `chaoshan_coast_heightmap.png` to your userdata `heightmaps` folder, the biome image and the three layer masks to `biomes`, and the `.lua` to `towns_industries` (`...\Steam\userdata\<id>\3493540\local\`).
2. Map Editor: new map, **Tropical**, **Very Large 1:1**, economy **All industries**, town names: Chinese (the game names industries after a random town of the list).
3. Terrain: import `chaoshan_coast_heightmap` with Minimum Height **-20.0**, Maximum Height **1500.0**, Water Level **0**.
4. Biomes tab: `chaoshan_coast_biomes` as the biome image; `chaoshan_coast_islands`, `chaoshan_coast_mountains`, `chaoshan_coast_volcano` as the layers.
5. Towns & Industries: import `chaoshan_coast_towns_industries`. Then Main Street Connections, Generate, and save the map.

## Regenerate

Nothing here is hand-edited; the files are the output of:

```
.venv\Scripts\python.exe tf3_terrain.py --seed 17 --size 4097 --out out/package/chaoshan_coast/map
.venv\Scripts\python.exe tools/place_towns_industries.py --map out/package/chaoshan_coast/map --towns 20 --industries demand --seed 1
```

at commit `db1761f7f6` with the GPU backend (`python tools/package_map.py --verify example/maps/incomplete/chaoshan_coast` checks the hashes in `map.json`). The GPU and CPU backends differ by under 0.1 m at a few pixels.

## Files

| File | What |
|---|---|
| `chaoshan_coast_heightmap.png` | 16-bit heightmap: Map Editor > Terrain > import heightmap |
| `chaoshan_coast_biomes.png` | biome image (5 tropical biomes, interval centres): Biomes tab |
| `chaoshan_coast_islands.png` | islands layer mask: Biomes tab |
| `chaoshan_coast_mountains.png` | mountains layer mask: Biomes tab |
| `chaoshan_coast_volcano.png` | volcano layer mask (empty): Biomes tab |
| `chaoshan_coast_towns_industries.lua` | towns and starting industries: Towns & Industries import |
| `chaoshan_coast_settings.json` | import settings and terrain statistics from the generator |
| `chaoshan_coast_preview.jpg`, `chaoshan_coast_placement.jpg` | hillshade preview; towns, industries and street connections |
| `map.json` | seed, commands, commit, import settings, statistics, file hashes |
