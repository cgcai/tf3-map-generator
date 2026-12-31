# TF3 Map Editor Import Checklist & Engine Quirks

## Steam Userdata Directory Map

Root: `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\`

| Subfolder | Contents | Test-Set File Mapping (`gemini_<slug>_*`) |
|---|---|---|
| `heightmaps\` | 16-bit grayscale heightmaps | `gemini_<slug>_heightmap.png` |
| `biomes\` | Biome index image + climate layer masks | `gemini_<slug>_biomes.png`, `gemini_<slug>_islands.png`, `gemini_<slug>_mountains.png`, `gemini_<slug>_volcano.png` |
| `towns_industries\` | Editor Lua imports & exports | `gemini_<slug>_towns_industries.lua` |
| `save_maps\` | Saved Map Editor `.sav` + `.jpg` | Editor maps (cleanup candidate when superseded) |
| `save\` | Gameplay `.sav` + `.jpg` | **Self-contained gameplay saves — do NOT delete unless explicitly asked** |
| `crash_dump\stdout.txt` | Live TF3 runtime log | Read-only diagnostic goldmine for street/MST/industry errors |

---

## Step-by-Step Map Editor Import Instructions

Always fill in exact values from `*_settings.json` (`import_settings["Minimum Height"]`,
`import_settings["Maximum Height"]`, `import_settings["Water Level"]`):

1. **Create a new Map Editor map** (climate and size cannot be changed later):
   - **Climate:** match `climate` (e.g. **Tropical**)
   - **Map Size:** match `size_px` (e.g. **Very Large, 1:1** for `4097 × 4097`)
   - **Economy:** **Tropical** for `islands` maps; **All industries** for `ria_coast` maps
   - **Town Name List:** **Asia** for `islands`; **China** for `ria_coast`
     *(TF3 names industries as `<town name> <industry type>`, drawing from towns on the map or the map's name list.)*
2. **Terrain → Generate Heightmap → Import tab:**
   - Select `gemini_<slug>_heightmap`
   - **Minimum Height:** `<import_settings["Minimum Height"]>`
   - **Maximum Height:** `<import_settings["Maximum Height"]>`
   - **Water Level:** `0`
   - Click **Import**.
3. **Biomes tab:**
   - **Biomes image:** `gemini_<slug>_biomes`
   - **Layer masks:** `gemini_<slug>_islands`, `gemini_<slug>_mountains`, `gemini_<slug>_volcano`
   - Click **Generate / Import**. *(The biome import generator only runs when a biome image is supplied; importing only a heightmap leaves the default map's biomes untouched.)*
4. **Towns & Industries → Import (Two-Pass Workaround):**
   - Select `gemini_<slug>_towns_industries` and **wait for the file preview to finish updating** before clicking Import (avoids `react.lua` async preview race).
   - **Pass 1:** Set **Keep Existing Towns = No**, **Keep Existing Industries = No** → click **Import**. *(Populates the imported towns onto the map.)*
   - **Pass 2:** Immediately click **Import** a **second time** (still with **Keep Existing Towns = No**, **Keep Existing Industries = No**, or keeping towns while re-importing industries) so TF3 names the industries after the imported towns instead of random fallback names from the name list.
5. **Main Street Connections:**
   - Open **Main Street Connections** → click **Generate**.
   - Check the **Navigable Waters** data layer to confirm harbour/shipping approaches.
6. **Save** the map in the Map Editor.

---

## Known TF3 Map Editor Quirks (Verified in `map_editor.tl` & `stdout.txt`)

- **Why industry names don't "stick" on pass 1:**
  1. TF3's Lua industry import record (`fileName`, `tag`, `onWater`, `position`, `angle`) has **no `name` field**—the engine always auto-names industries from existing towns (or falls back to the map's name list).
  2. In `map_editor.tl`, `makeIndustries` runs **before** `makeTowns` on a single import pass, so on a blank map zero imported towns exist yet when industries are named! Running Import twice ensures the imported towns exist when industries are created.
- **Async preview race (`react.lua` `useDependentState`):** Clicking Import immediately after picking a `.lua` file can import stale preview state; wait ~1 second for the preview to refresh.
- **Main Street Connections (`init_streets_util`):** Computes the Euclidean MST (Prim's) of towns, routes each edge with A*, bridges up to **250 m** (`townConnectionMaxBridgeLength`), and does **not** build tunnels. Failed edges log `Towns '<A>' and '<B>' NOT connected: Collision` or `Too Much Incline` in `crash_dump\stdout.txt`. Sea links across wide water are expected to fail on multi-island maps (served by ships).
- **Unknown cargos silently dropped:** Importing `All industries` town needs into a `Tropical` economy editor map drops unsupported cargos (e.g. bricks, cement), leaving towns with only 1 need. Always match the editor map's economy to the placement run.
