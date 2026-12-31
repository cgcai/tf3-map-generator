# TF3 Map Generator

An **agent-first**, out-of-band terrain and placement generator for **Transport Fever 3**. It produces realistic 16-bit grayscale heightmaps, climate biome & layer masks, and geography-aware town-and-industry layouts ready to import into the TF3 Map Editor—designed to be both visually believable and rewarding to play across rail, road, and maritime networks.

| Terrain Preview ([Nusa Belah](example/maps/nusa_belah/), Seed 71) | Placement, Street MST & Supply-Chain Preview |
|---|---|
| ![Nusa Belah Terrain Preview](example/maps/nusa_belah/nusa_belah_preview.jpg) | ![Nusa Belah Placement Preview](example/maps/nusa_belah/nusa_belah_placement.jpg) |

*Shown above: [**Nusa Belah**](example/maps/nusa_belah/) (*The Cloven Isles*, Very Large 1:1 / 16.4 km, Tropical)—a water-expedient South-East Asian archipelago with a sealed central ridge, buildable satellite islands, a limestone tableland, graded industry pads, road-facing industry entrances, and zero dead zones. Also see [**Tulang Naga**](example/maps/tulang_naga/) (*Dragon's Spine*, Seed 3).*

---

## What This Repo Does

- **Physically-based terrain simulation (`tf3map/`):** Simulates coarse landscape evolution (stream power, erosion-deposition, diffusion, isotropic slope limits), post-glacial sea-level rise, and 4 m gully incision, then shapes coasts, reefs, and regional landforms for the selected **theme**:
  - `islands` — South-East Asian archipelago: a main island divided by a central ridge (sealed or open around one end), granite satellites on buildable aprons, a tilted limestone plateau island, fringing coral reefs, natural deep harbours, sea karst, coral cays, and optional volcano (off by default).
  - `ria_coast` — South China ria coast: drowned ria valleys and islands, flat deltaic & paddy valley floors between steep gullied hills, an inland mountain range with passes, Danxia tilted mesas, tower karst, and tapered navigable rivers carved below TF3's flat 0 m water plane.
- **Gameplay-first town & industry placement (`tf3map/placement/`):**
  - Places towns at real geographic anchors (harbours, bay heads, isthmuses, estuaries, valley mouths, plateaus) and validates every land edge of TF3's Euclidean **Main Street Connections** MST so no town network splits unexpectedly.
  - Organizes islands and ridge sides into **interaction regions** with specialized resources and cross-region supply chains so ships, ferries, and mountain passes all stay relevant.
  - Enforces **zero dead zones**, matches the target TF3 economy (`Tropical` or `All industries`), keeps industries clear of town-to-town MST road corridors, and checks exact TF3 `fieldConfig.fields` plot extents (up to 314 m) at 4 m resolution so outer pastures, crops, and forestry plots never clip underwater.
- **TF3-native road orientation & realistic site grading:**
  - Uses exact footprint and road-entrance geometry extracted from TF3's own industry archives so cross-street snap ends (`street_cross_01/02`) align cleanly with valley approach roads.
  - Smoothly grades steep building pads (including zero-skirt Logging Camps) and steep town spurs into C1 cut-and-fill benches with gentle road-exit aprons, eliminating 90° vertical cliffs in the Map Editor.
- **Reproducible, verified map packages (`example/maps/`):** Every finished map is generated end-to-end with zero hand edits, bundled with exact import settings, previews, and SHA-256 hashes verified by byte-identical regeneration.

---

## How to Use It (Agent-First UX)

**You are not expected to run command lines manually.** This repository is built around an **agent-first workflow** (Antigravity / Gemini): open the repo in your coding agent and describe the map, gameplay puzzle, or in-game fix you want in plain language.

The repository ships with [`GEMINI.md`](GEMINI.md) and four modular workflow skills under [`.agents/skills/`](.agents/skills/) that guide the agent automatically across fresh context windows:

- **`tf3-map`** — Gameplay scoping, single-seed parameter calibration, parallel contact sheets with per-seed mechanics summaries, dead-zone screening, placement/grading, and packaging.
- **`tf3-ingame-test`** — Approval-gated Steam userdata sync (`gemini_<slug>_*` with SHA-256 checks), Map Editor import instructions (including the two-pass naming workaround), and in-game bug/screenshot triage using TF3's `crash_dump/stdout.txt`.
- **`tf3-game-forensics`** — Read-only inspection of TF3's installed game files, industry `.zip` geometry, climates, economies, and Zstd-compressed `.sav` files as ground truth.
- **`tf3-dev-verify`** — Safe code edits, adding new themes/climates, preserving byte-for-byte determinism, and tiered verification (`pyflakes`, `unittest`, and 4097 px GPU hash verification).

### Example Conversation Flow

1. **Ask for a map & review contact sheets:**
   > *"Create a Very Large island map where water routes beat trains, with Tropical base supply chains, no volcanoes, and zero dead zones. Show me a contact sheet with gameplay summaries for each seed."*
2. **Pick a seed & refine visually:**
   > *"Let's build on Seed 71. Grade steep building pads, orient industries to match TF3's road entrances, and give the island a name."*
3. **Send it to Transport Fever 3:**
   > *"Copy Nusa Belah into my Steam userdata folder and give me the import steps."*
   *(The agent asks for explicit approval before copying or deleting in Steam userdata and verifies every copied file by SHA-256.)*
4. **Test in-game & iterate with screenshots:**
   > *"Kuah Livestock Farm's outer edge is underwater and Donggang Logging Camp is misaligned"* *(attach in-game screenshots if helpful)*.
   The agent inspects TF3's logs and 4 m terrain around those exact buildings, fixes the root cause, shows zoomed before/after crops, and updates the test set.
5. **Package a keeper:**
   > *"Package Nusa Belah under `example/maps` and verify it."*

---

## Ready-Made Maps

Want to play immediately without generating anything? Browse [**`example/maps/`**](example/maps/) for packaged, verified maps and step-by-step instructions on **how to load them into the Transport Fever 3 Map Editor**:

- [**Nusa Belah**](example/maps/nusa_belah/) — Seed 71, Tropical, Very Large 1:1 (12 towns, 27 industries, sealed ridge + 6 sea links, zero dead zones, graded sites).
- [**Tulang Naga**](example/maps/tulang_naga/) — Seed 3, Tropical, Very Large 1:1 (11 towns, 22 industries, diagonal dividing ridge + Langkawi-style island cluster, graded sites).

---

<details>
<summary><strong>Reference: Environment Setup & Manual CLI (Used Under the Hood by the Agent)</strong></summary>

### First-Time Setup (Windows, project-local `.venv`)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional NVIDIA GPU acceleration (~20% faster; CUDA wheels included, no toolkit install needed):
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

### Core CLI Entrypoints

```powershell
# List supported themes and climates
.venv\Scripts\python.exe tf3_terrain.py --list-themes

# Generate a single 4097 px (Very Large 1:1) map
.venv\Scripts\python.exe tf3_terrain.py --theme islands --seed 3 --out out\isl3

# Generate & compare multiple seeds in parallel (writes out\sheets\<tag>.png)
.venv\Scripts\python.exe tools\contact_sheet.py --theme islands --tag batch1 --seeds 3 5 7 11 19 23 --jobs 3

# Place towns & industries (with optional site grading & strict dead-zone fill)
.venv\Scripts\python.exe tools\place_towns_industries.py --map out\isl3 --towns 20 --grade

# Package and byte-verify a map under example\maps\<slug>\
.venv\Scripts\python.exe tools\package_map.py --theme islands --name "My Map" --seed 3 --towns 20 --grade
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\nusa_belah

# Run static checks and unit tests
.venv\Scripts\python.exe -m pyflakes tf3_terrain.py tf3map tools tests
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

</details>
