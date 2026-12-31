---
name: tf3-map
description: >-
  Generate, compare, place towns/industries on, package and hand over Transport
  Fever 3 heightmaps with this repo's generator. Use for any request to make a
  TF3 map, pick or switch a map theme (e.g. South China ria coast, South-East
  Asian islands), list the supported themes or climates, run a seed contact
  sheet, place towns and industries, package a finished map under example/maps,
  or prepare a test set for the game.
---

# TF3 Map Generator Workflow

Repo: the project root (`tf3_terrain.py`, package `tf3map/`, `tools/`).
Read [GEMINI.md](../../../GEMINI.md) for the design rules, ground rules, and
local paths. Run Python only as `.venv\Scripts\python.exe` (never `pip install`
globally). Outputs go to `out/` (git-ignored).

## Reference Docs (read on demand)

- [TF3 Game Facts & Engine Internals](./references/tf3_game_facts.md) — official
  wiki specs, Deluxe reference maps, coordinates, tropical climate node trees,
  biome/layer masks, map sizes, town counts, and main street MST/bridge limits.
- [Pipeline & Tools Reference](./references/pipeline_and_tools.md) — `ria_coast`
  and `islands` pipeline stages, GPU backend (`xp.py`), timing, full CLI tool
  details, and packaged example maps.
- [Iterations & Backlog](./references/iterations_and_backlog.md) — v1–v12
  engineering lessons learned (avoid regressing solved terrain artifacts) and
  open next steps.

## Themes

A **theme** is a landscape style: its own pipeline and parameter defaults
(`tf3map/themes/`). A **climate** is the game climate the map is made for
(biome masks; `tf3map/climates.py`). A theme lists the climates it supports;
the first is its default.

List the themes (name, title, climates, default sea share, inspiration):

```powershell
.venv\Scripts\python.exe tf3_terrain.py --list-themes
```

Switch theme with `--theme NAME` (default `ria_coast`), and climate with
`--climate NAME` (default: the theme's first). Every tool that runs the
generator takes the same flag:

```powershell
.venv\Scripts\python.exe tf3_terrain.py --theme islands --seed 5 --out out\isl\s5
.venv\Scripts\python.exe tools\contact_sheet.py --theme islands --tag isl_a --seeds 1 2 3 4 5 6 --jobs 3
.venv\Scripts\python.exe tools\package_map.py --theme islands --name "Name" --seed 5 --towns 20
```

`*_settings.json` records the theme and climate, and the placement tool reads
it from there (names and site types follow the theme), so placement needs no
theme flag. `--set key=value` overrides any parameter of the chosen theme
(`theme_params`); unknown keys are an error.

A seed means a different landscape per theme and per `--size`: choose seeds
again when either changes. Judge maps at their real size (Very Large 4097 px =
16.4 km is the default).

Adding a theme: a new module `tf3map/themes/<name>.py` defining `THEME`
(`name`, `title`, `summary`, `inspiration`, `climates`, `defaults`, `params`,
`generate`) plus one line in `tf3map/themes/__init__.py`. Reuse the stage
helpers in `tf3map/stages.py` (`init_run`, `raise_relief`, `valley_floors`,
`fine_incision`, `slope_cap`, `export`). Adding a climate: an entry in
`tf3map/climates.py` with the game's biome and layer names (from the climate's
`.clima.lua`) and a biome-mask function.

## Workflow

1. **Seeds:** Run a contact sheet of 6–12 seeds for the theme
   (`out\sheets\TAG.png`), inspect it visually, and shortlist with the user.
2. **Map:** Run `tf3_terrain.py --theme T --seed S --out out\DIR\sS`; inspect
   the preview and `_settings.json` (import Min/Max, slope shares, land share).
3. **Towns and industries:** Run
   `tools\place_towns_industries.py --map out\DIR\sS --towns 20`
   (default `--industries demand`; `raw|starter|all` on request). The town
   count is a cap. Inspect `_placement.png` and the log (street MST, sea links
   between islands, coverage).
4. **Test in game** *(only with the user's explicit approval for each copy or
   delete)*: copy into the Steam userdata folders using a clear generated-map
   prefix in every file name (e.g., `<prefix>_<tag>_heightmap.png` to
   `heightmaps\`, biomes + layer masks to `biomes\`, `_towns_industries.lua` to
   `towns_industries\`), verify by SHA-256 hash, and give the import steps:
   - Create an editor map of the theme's climate and matching size with the
     appropriate economy (`All industries` for `ria_coast`, `Tropical`
     economy for `islands`).
   - Import heightmap with Min/Max from `_settings.json`, Water Level `0`.
   - Biomes tab: import biomes image + layer masks (`islands`, `mountains`,
     `volcano`).
   - Towns & Industries import, then Main Street Connections -> Generate ->
     save. (Industry names cannot be imported; the game names them from the
     map's name list — pick Chinese for `ria_coast`, Asia for `islands`.)
5. **Package** a map the user wants to keep:
   `tools\package_map.py --theme T --name "Name" --seed S --towns 20`
   writes `example/maps/<slug>/` (files, `map.json` with seed, theme, climate,
   commands, commit and hashes, README with import steps);
   `--verify example/maps/<slug>` regenerates and compares hashes. Commit when
   the user asks.
