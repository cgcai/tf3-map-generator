# TF3 Map Generator

Generates realistic heightmaps for Transport Fever 3, modelled on the tropical
South China coast: a ria coastline with drowned valleys and islands, a delta
plain, flat valley floors between steep gullied hills, and ranges inland. It
simulates landscape evolution, a post-glacial sea-level rise, delta building
and 4 m gully incision, and carves rivers below TF3's flat 0 m water plane so
they hold water connected to the sea.

**Status:** work in progress. See `CLAUDE.md` for the design and current state.

**Ready-made maps:** [`example/maps`](example/maps/), e.g.
[Chaoshan Coast](example/maps/chaoshan_coast/) (seed 17, Tropical, Very Large
1:1), with import steps. `tools/package_map.py` regenerates and packages a map
from its seed and verifies a package byte for byte.

## Setup (Windows, project-local venv)

```
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional, with an NVIDIA GPU (about 20% faster; needs only the driver):

```
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

Without it, or with `--cpu` / `TF3_GPU=0`, everything runs on the CPU.

## Generate a map

```
.venv\Scripts\python.exe tf3_terrain.py --seed 3 --size 4097 --out out\seed3
```

`--size 4097` is a Very Large 1:1 map (16.4 km); a run takes about a minute.
Other options: `--water` (sea share), `--drops` (extra droplet erosion),
`--debug` (stage previews) and `--set key=value` to override any parameter in
`tf3map/params.py`.

Compare several seeds at once (runs in parallel, writes a contact sheet):

```
.venv\Scripts\python.exe tools\contact_sheet.py --tag try1 --seeds 3 5 7 11 19 23 --jobs 6
```

Outputs in `out\`:

- `seed3_heightmap.png`: the 16-bit heightmap to import
- `seed3_settings.json`: the import settings and map statistics
- `seed3_preview.png` and `seed3_preview_crop.png`: shaded previews

## Import into TF3

1. Copy `*_heightmap.png` into the TF3 userdata `heightmaps` folder. In the
   Map Editor's import dialog, the folder button opens it.
2. Create a new Map Editor map with climate **Tropical** and size **Very
   Large, 1:1** (climate and size can't be changed later).
3. Open Generate Heightmap, go to the Import tab, and set Minimum Height and
   Maximum Height to the values in `*_settings.json`. Set Water Level to 0.
4. Import, then generate towns, industries and street connections in the
   editor. Use the navigable-waters data layer to see where ships can go.
