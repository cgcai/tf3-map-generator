# Example Maps

Packaged maps from this generator, ready to import into the **Transport Fever 3** Map Editor. Each folder includes the 16-bit heightmap, climate biome & layer masks, `towns_industries.lua`, preview images, a `map.json` manifest (seed, exact commands, and SHA-256 hashes), and a per-map README. Generated reproducibly via `tools/package_map.py` (no hand edits).

| Map | Seed | Format & Economy | Import Min / Max | Description |
|---|---|---|---|---|
| [Nusa Belah](nusa_belah/) | 71 | Tropical, Very Large 1:1 (Tropical) | -60 / 640 m | The Cloven Isles: a water-expedient South-East Asian archipelago whose main island is split by a sealed central ridge, surrounded by buildable satellite islands, a limestone tableland, wide shipping channels, zero dead zones, TF3 road-facing industry orientation, and graded building sites. |
| [Tulang Naga](tulang_naga/) | 3 | Tropical, Very Large 1:1 (Tropical) | -80 / 670 m | Dragon's Spine: a South-East Asian main island split by one long diagonal ridge, a coastal plain on its north-west side, a Langkawi-like cluster of islands and karst islets, and a rocky granite tail in the south. |

## How to Load a Map in Transport Fever 3

1. **Find your TF3 Steam userdata folder** (Windows default):  
   `C:\Program Files (x86)\Steam\userdata\<steam-id>\3493540\local\`  
   *(Tip: inside the TF3 Map Editor's import dialogs, the folder icon opens each subfolder directly.)*
2. **Copy the map's files** from the chosen map folder into the matching userdata subfolders:
   - `<slug>_heightmap.png` → `heightmaps\`
   - `<slug>_biomes.png`, `<slug>_islands.png`, `<slug>_mountains.png`, `<slug>_volcano.png` → `biomes\`
   - `<slug>_towns_industries.lua` → `towns_industries\`
3. **Create a new Map Editor map** matching the map's README (**Climate**, **Map Size**, **Economy**, and suggested **Town Name List**—climate and size cannot be changed later).
4. **Import the heightmap** (**Terrain → Generate Heightmap → Import**):
   - Select `<slug>_heightmap`.
   - Set **Minimum Height** and **Maximum Height** to the values shown in the table above (or `<slug>_settings.json`).
   - Set **Water Level** to **`0`** and click **Import**.
5. **Import biomes** (**Biomes** tab):
   - Select `<slug>_biomes` as the biome image and `<slug>_islands`, `<slug>_mountains`, `<slug>_volcano` as the layer masks, then click **Generate / Import**.
   - *(Skipping this step leaves the blank map's original biomes instead of matching the generated terrain.)*
6. **Import towns & industries — two-pass workaround** (**Towns & Industries → Import**):
   - Select `<slug>_towns_industries` and **wait for the right-hand preview to finish updating**.
   - Click **Import** once (`Keep Towns = No`, `Keep Industries = No`), wait for it to finish, then click **Import a second time** with the same settings.
   - *(TF3's Map Editor runs `makeIndustries` before `makeTowns` on a single pass; importing twice lets industries spawn after the imported towns exist so they inherit `<nearest town> <type>` names.)*
7. **Generate streets & save:** Open **Main Street Connections** → click **Generate** (on archipelago maps, inter-island sea links are expected to be served by ships/ferries), inspect shipping channels with the **Navigable Waters** data layer if desired, and **Save** the map.
