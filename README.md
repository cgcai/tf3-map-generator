# TF3 Map Generator

Generates realistic heightmaps for Transport Fever 3, with biome masks and a
towns-and-industries file for the Map Editor. It simulates landscape
evolution, a post-glacial sea-level rise and 4 m gully incision, then shapes
coasts, reefs and landforms for the chosen **theme**:

- `ria_coast` (default): the tropical South China coast. A ria coastline with
  drowned valleys and islands, a delta plain, flat valley floors between
  steep gullied hills, ranges inland, rivers carved below TF3's flat 0 m
  water plane.
- `islands`: a South-East Asian archipelago. A main island divided by a
  ridge you have to route round, granite islands on flat aprons, a limestone
  plateau island, tombolos, sea karst, coral reefs, no rivers; an optional
  volcano.

`--list-themes` lists them. Towns and industries are placed where they
would really be, and on island maps every island gets a role in a supply
chain with the others.

**Status:** work in progress. See `GEMINI.md` (and `.agents/skills/tf3-map/`) for the design and current state.

**Ready-made maps:** [`example/maps`](example/maps/), e.g.
[Chaoshan Coast](example/maps/chaoshan_coast/) (South China ria coast, seed 17),
[Tulang Naga](example/maps/tulang_naga/) and [Bukit Meja](example/maps/bukit_meja/)
(South-East Asian islands, seeds 3 and 11), all Tropical, Very Large 1:1, with
import steps. `tools/package_map.py` regenerates and packages a map
from its seed and verifies a package byte for byte.

## Setup (Windows, project-local venv)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional, with an NVIDIA GPU (about 20% faster; needs only the driver):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

Without it, or with `--cpu` / `TF3_GPU=0`, everything runs on the CPU.

## Generate a map

```powershell
.venv\Scripts\python.exe tf3_terrain.py --seed 17 --size 4097 --out out\seed17
.venv\Scripts\python.exe tf3_terrain.py --theme islands --seed 3 --out out\isl3
.venv\Scripts\python.exe tf3_terrain.py --list-themes
```

`--size 4097` is a Very Large 1:1 map (16.4 km); a run takes about a minute.
Other options: `--theme`, `--climate` (the game climate; tropical so far),
`--water` (sea share; default per theme), `--drops` (extra droplet erosion),
`--debug` (stage previews) and `--set key=value` to override any parameter of
the theme (`tf3map/params.py` plus the theme's own).

Compare several seeds at once (runs in parallel, writes a contact sheet):

```powershell
.venv\Scripts\python.exe tools\contact_sheet.py --tag try1 --seeds 3 5 7 11 19 23 --jobs 6
```

Towns and industries (writes the editor's import file and a placement map):

```powershell
.venv\Scripts\python.exe tools\place_towns_industries.py --map out\seed17 --towns 20
```

Outputs in `out\`:

- `*_heightmap.png`: the 16-bit heightmap to import
- `*_settings.json`: import settings, backend, and map statistics
- `*_biomes.png`, `*_islands.png`, `*_mountains.png`, `*_volcano.png`: climate biome and layer masks (plus `*_biomes_preview.png`)
- `*_preview.png` and `*_preview_crop.png`: shaded relief previews
- `*_towns_industries.lua` and `*_placement.png`: editor towns/industries import and placement overlay

## Import into TF3

1. Copy `*_heightmap.png` to your userdata `heightmaps` folder, the biome image
   and layer masks to `biomes`, and `*_towns_industries.lua` to `towns_industries`.
2. Create a new Map Editor map with the matching climate (**Tropical**), size
   (**Very Large, 1:1**), economy (**All industries** for `ria_coast`,
   **Tropical** for `islands`), and suggested town name list (**China** for
   `ria_coast`, **Asia** for `islands`).
3. Terrain: import `*_heightmap.png` with Minimum Height and Maximum Height from
   `*_settings.json` and Water Level **0**.
4. Biomes tab: import `*_biomes.png` and the layer masks (`*_islands`,
   `*_mountains`, `*_volcano`).
5. Towns & Industries: import `*_towns_industries.lua`, then run
   Main Street Connections -> Generate and save the map.

## Package Layout & Tests

```text
tf3_terrain.py              # CLI shim -> tf3map.cli
tf3map/
  cli.py, cli_util.py       # Terrain CLI and shared tool helpers
  common.py, grid_utils.py  # Constants, logging, 2-D grid/geodesic helpers
  params.py, island_params.py  # Immutable parameter registries
  themes/                   # Acyclic theme registry (base.py, ria_coast.py, islands.py)
  climates.py, biomes.py    # Lazy climate registry and biome mask writer
  xp.py, noise.py, render.py, kernels.py, evolve.py
  coast.py, rivers.py, layout.py, landforms.py
  stages.py, ria_coast.py   # Shared stages and South China ria coast pipeline
  islands/                  # South-East Asian islands subpackage (11 modules)
  placement/                # Geography-driven town & industry placement DAG (19 modules)
tools/
  place_towns_industries.py # CLI shim -> tf3map.placement.cli
  contact_sheet.py          # Parallel seed comparison sheets
  package_map.py            # Reproducible map packaging & SHA-256 verification
  extract_game_files.py     # Safe read-only TF3 text asset extractor
tests/                      # Unit, architectural DAG, CLI, and smoke tests
```

Run the automated test suite and static checks:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m pyflakes tf3_terrain.py tf3map tools tests
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\tulang_naga
```
