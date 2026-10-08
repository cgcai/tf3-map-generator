# TF3 Map Generator

Generates realistic heightmaps for Transport Fever 3. It simulates tectonic
uplift and river erosion, adds fine hydraulic and thermal erosion, and makes
seas and rivers sit below TF3's flat 0 m water plane.

**Status:** work in progress. See `CLAUDE.md` for the current state.

## Setup (Windows, project-local venv)

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Generate a map

```
python tf3_terrain.py --seed 7 --size 4097 --out out\seed7
```

`--size 4097` gives a Very Large 1:1 map (16.4 km). Use 1025 or 2049 for quick
tests. Run `python tf3_terrain.py --help` for the other options (`--water`,
`--relief`, `--river-area`, `--river-height`, `--debug`).

Outputs in `out\`:

- `seed7_heightmap.png`: the 16-bit heightmap to import
- `seed7_settings.json`: the import settings to use
- `seed7_preview.png` and `seed7_preview_crop.png`: shaded previews

## Import into TF3

1. Copy `*_heightmap.png` into the TF3 userdata `heightmaps` folder. In the
   Map Editor's import dialog, the folder button opens it.
2. Start the Map Editor with a matching map size, then open Generate
   Heightmap and go to the Import tab.
3. Set Minimum Height and Maximum Height to the values in `*_settings.json`,
   and set Water Level to 0.
4. Import, then generate towns, industries and street connections in the
   editor.
