---
name: tf3-game-forensics
description: >-
  Inspect Transport Fever 3's installed game files, extracted Lua/Teal/JSON
  scripts, industry .zip archives, and Zstandard-compressed .sav files as
  read-only ground truth. Use whenever verifying TF3 engine mechanics, climates,
  biome node trees, economies (.eco.lua), industry footprints/skirts/field plots
  or road snap nodes, map sizes, Map Editor behavior (map_editor.tl), or
  debugging saved map files instead of guessing.
---

# TF3 Game-File & Save Forensics

Never guess Transport Fever 3 engine behavior when you can verify it directly
against the installed game files. Read
[TF3 Game Facts & Verified Engine Internals](./references/tf3_game_facts.md)
first—many engine constants, climate rules, and industry geometry facts are
already extracted and documented there.

## Source-of-Truth Locations (Strictly Read-Only!)

1. **Steam install (READ-ONLY — never modify):**
   `C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3`
   - **Zipped scripts/configs:** `base\content\{base,climates,economy,game_mechanics,scripts,gui,locale,names,...}.zip`, `dlcs\...`, `mods\release\...`.
   - **Industry `.zip` archives:** `base\content\industries\*.zip` — each archive contains `.con.lua` / `.script.lua` defining exact flat `mesh_equal` pads, `mesh_greater`/`mesh_less` terrain skirts, `street_cross_01/02` road snap nodes, and `fieldConfig.fields` plot rectangles.
   - **CRITICAL — Loose unpacked files (NOT in `out\game_files\`!):**
     `tools\extract_game_files.py` only unpacks `.zip` archives! Loose Lua/Teal files sitting directly under `base\content\industries\` (notably `industryutil.lua`, `fieldutil.lua`), `assets\industries\`, `terrain\materials\`, `rendering\`, and `vehicle\ship\` must be read directly from the Steam install.
   - **Deluxe reference maps:** `dlcs\urbangames_deluxe_upgrade_pack\maps\` (`Emerald Shores.sav`, `Northern Gates.sav`, `Redrock Bends.sav`).
2. **Extracted text tree (git-ignored):**
   - Local workspace: `out\game_files\` (generate with `.venv\Scripts\python.exe tools\extract_game_files.py`).
   - **Worktree shortcut:** Before re-extracting, check if the main repo already has `C:\Users\cgcai\projects\TF3MapGenerator\out\game_files\`.
3. **Steam userdata saves & logs (read-only inspection):**
   - `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\save_maps\*.sav`
   - `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\crash_dump\stdout.txt`

## Key Paths Inside `out\game_files\`

- **Map Editor & UI:** `base\content\gui\gui\map_editor\map_editor.tl`, `base\content\gui\gui\menu\new_game_or_map_settings_page.tl`, `base\content\gui\gui\main\react.lua`
- **Climates & Materials:** `base\content\climates\climates\<name>\<name>.clima.lua`, `<name>_clima.tree.lua`, `<name>_gen.tree.lua`, `<name>_import_gen.tree.lua`
- **Economies & Placement:** `base\content\economy\tropic.eco.lua`, `all.eco.lua`, `placementparamsutil.lua`, `industryDevelopment`
- **Construction & Math:** `base\content\scripts\scripts\mat4.tl`, `construction\constructionutil.lua`, `builtin.d.tl`
- **Names:** `base\content\names\...`, `base\content\mission\name_util.tl`

## Fast Investigation Procedures

### Searching Game Files Without Hanging
- **Do NOT** run recursive PowerShell `Get-ChildItem -Recurse | Select-String`
  over all of `out\game_files\` (thousands of files stall for 15–30+ s).
- Target a narrow subdirectory (`base\content\gui\`, `base\content\economy\`,
  `base\content\climates\`) OR write a small Python `os.walk` script in
  `<artifact_dir>/scratch/` and run it via `.venv\Scripts\python.exe`.

### Inspecting Industry `.zip` Archives
Write a scratch Python script using stdlib `zipfile` over
`C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3\base\content\industries\*.zip`
(outside sandbox if `Program Files` access is denied) to inspect:
- `mesh_equal`, `mesh_greater`, `mesh_less` polygons (pad + skirt widths; watch for `0 m` skirts like `forest`)
- `curves.street` and `street_cross_01/02` (free road snap nodes are at outer `±X` ends)
- `fieldConfig.fields` rectangles (exact outer plot extents up to ~314 m)
- Water industry `dock` / `runway` vectors (`fishing_grounds`, `oil_platform`, `sand_excavator`)

### Inspecting `.sav` Files (Zstandard)
- TF3 `.sav` files are **Zstandard-compressed** (magic bytes `\x28\xb5\x2f\xfd`)
  and decompress to **~150–200 MB**.
- Python 3.14 in `.venv` includes stdlib **`compression.zstd`**.
- **Never** brute-force loop regexes over the entire 170 MB blob (it will hang).
  Decompress once to a bounded stream or search for targeted anchors/slices
  (e.g. specific town names, `towns`, `industries`, header structs) in a scratch
  Python script in `<artifact_dir>/scratch/`.
