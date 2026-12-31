# TF3 Map Generator

Out-of-band terrain generator for **Transport Fever 3**. It writes a 16-bit
grayscale PNG heightmap imported through the in-game Map Editor. The goal is a
realistic-looking map that is also good to play on. A native in-game generator
(`.gen.lua` + node tree) is explicitly **not** required.

For full generation/packaging workflows, engine internals, pipeline stages, and
iteration lessons learned, activate the **`tf3-map`** skill at
`.agents/skills/tf3-map/SKILL.md` and its reference docs under
`.agents/skills/tf3-map/references/`:
- [tf3_game_facts.md](./.agents/skills/tf3-map/references/tf3_game_facts.md) — official wiki specs & game-file scan findings (climate node trees, layer masks, map sizes, MST/bridge limits).
- [pipeline_and_tools.md](./.agents/skills/tf3-map/references/pipeline_and_tools.md) — `ria_coast` & `islands` pipelines, GPU backend (`xp.py`), timing, and full CLI tool reference.
- [iterations_and_backlog.md](./.agents/skills/tf3-map/references/iterations_and_backlog.md) — v1–v12 engineering lessons learned and open next steps.

## Ground rules

- Python dependencies go in the project venv `.venv/` only. Never `pip install`
  into the global interpreter. Run everything with `.venv\Scripts\python.exe`.
  Setup (Windows): `py -m venv .venv`, then
  `.venv\Scripts\python.exe -m pip install -r requirements.txt`; optionally
  `-r requirements-gpu.txt` (CuPy; never in `requirements.txt`).
- Generated outputs go in `out/` (git-ignored). Commit code, docs and small
  preview JPEGs only, never heightmaps — except finished maps the user asks
  to keep, packaged with `tools/package_map.py` under `example/maps/<slug>/`
  (heightmap, biome masks, towns/industries, `map.json` with seed, commands,
  commit, versions and hashes, README with import steps).
- Commit at meaningful milestones with clear messages.
- Prefer wall-clock speed over tokens: run seeds in parallel
  (`tools/contact_sheet.py`). The main session is the **orchestrator**: split
  work into pieces with clear file ownership, delegate them to parallel
  background subagents, stay responsive to the user, review and integrate
  (docs, commits). Agents sharing the working tree must not run
  `git checkout`/`reset`/`stash` or edit files outside their assigned list.

## Design direction (from the user)

**Themes** (2026-10-09): the generator makes several landscape styles,
`--theme NAME` (`--list-themes`); `ria_coast` (default) and `islands`. Do not
fixate on tropical: themes list the game climates they support (`--climate`),
and new themes/climates must fit the seam (`tf3map/themes/`,
`tf3map/climates.py`). The rules on water, ports, dredging, water level, size,
economy and town/industry placement below hold for every theme.

### `ria_coast` (default)

- **Tropical biome, modelled on the South China coast** (eastern Guangdong /
  southern Fujian: Shantou and the Han River delta, Xiamen, Hong Kong):
  ria coast with drowned valleys, bays and steep granite islands; a flat
  deltaic plain where the main river enters its drowned valley; flat paddy
  valley floors between steep, densely gullied hills; NE-SW ranges of
  ~800–1100 m parallel to the coast.
- **One map edge is open sea**, and **all water is one connected body**
  (navigability starts with connectivity).
- **No dredged or graded approaches by default.** Rivers and coasts keep
  their natural depths; part of the game is the player dredging channels and
  choosing where to cut passes.
- **No port/harbour sites.** Ports are player-built and siting them is part
  of the challenge. When generating towns/industries, fishing grounds and
  other (`onWater`) industries are fine.
- **Meanders only on wide soft alluvium** (deltas, broad plains). In valleys
  confined by hills a river follows the valley with mild irregular wandering.
- Water Level in the import is always **0 m** (the wiki's recommendation).
- **Target size: Very Large 1:1 (4097 px, 16.4 km)**, the default `--size`
  (chosen 2026-10-08 so enough towns fit; Large 3585 before), with **20
  towns** (`--towns 20`; the game's own default there would be 21). A seed
  gives a different landscape at each size (the noise is drawn on the map
  grid), so seeds must be re-chosen when the size changes.
- **Seed 17 at Very Large is the canonical map** (chosen 2026-10-08 from a
  12-seed Very Large sheet, `out/sheets/vl_seeds`; runner-up 31): sea on
  the west, a ria bay with branching arms in the NW and Ha Long islands
  offshore, three rivers draining west from one range in the SE (~1360 m)
  through hill country to coastal/deltaic plains, a karst plain in the
  north. **No offshore island** (the user declined it). At Large the
  shortlist was 37, 41, 29, 19, 11 (37 canonical there); those stay useful
  regression seeds. Every region, including karst islands and hills, needs
  a reason to go there (a town or industries); put some resources on
  plateau tops.
- **Not flat**: South China is mostly hills ("eight parts mountain, one part
  water, one part farmland"); flat land is deltas, coastal plains, paddy
  valley floors and basins. The shipped TF3 maps have 21–39% of land steeper
  than 40%, so ~25–30% is in character.
- **A composite of real-world terrain provinces** is wanted, even if they do
  not occur together: ranges concentrated in **one area** (with passes),
  granite hill country, a red-bed **Danxia** mesa zone, **tower karst**
  (Guilin/Li River) and karst islands (Ha Long Bay), ria coast, a delta.
- **Silty coast, rare deep harbours**: shallow shelf, mouth bars; one (or
  two) natural deep-water harbours per map. **Rivers are never deeper than
  the bay they drain into**, and blend into the sea floor at the mouth.
- **Industries for an "all industries" game** (paper mills etc. in the
  tropics are fine); logical, terrain-aware placement; still no ports.
- **Towns and industries where they would really be**: towns at estuary
  heads / lowest bridging points, delta and bay-head towns, confluences,
  valley mouths, pass gateways; industries next to their inputs and markets
  by *route* distance (never an oil refinery across the range from its
  crude, as the stock game does). **A reason to go to every part of the
  map** (resources out in the hills, range and plateaus). Default town count
  as the game's (Large 1:1: 16), towns >= ~2 km apart, and every edge of the
  game's town-connection tree buildable.
- **River look** (user, 2026-10-08): narrow near the source, wide at the
  mouth; upstream the valley floor rises and the banks get higher and
  steeper (the flat water plane forbids a climbing river); no beach-like
  gentle banks.

### `islands` theme (user, 2026-10-09/10)

- Why: the game's tropical climate is tuned for an archipelago (its native
  generator has Ocean/Islands sliders, no rivers, sand on every shore).
  **South-East Asian islands** (Taiwan, Phuket, Bali, Singapore, Java,
  Borneo, Koh Samui/Phangan, Langkawi, Lantau, Nusa Penida, El Nido...).
  **Avoid rivers.** Sea on all edges, one connected water body.
- **Force the player to interact with all islands.** The **main island is
  divided by a central ridge** (a continuous crest) so routes must go
  round it, over a pass or through a tunnel.
- **Passes and the way round are optional** (user, 2026-10-10): one seeded
  draw, `isl_ridge_open` (own random stream; `--set` forces a level), sets
  how open the ridge is, from 0 sealed (no road at all: the player grades,
  tunnels or uses boats) to 3 (a low col plus a gentle way round). The
  level and the measured crossing and round grades are reported in
  `settings.json` and on the sheet.
- **No sculpted passes** (user, 2026-10-10, after the v54 s4 test: "reads
  too artificial"): graded pass valleys (filled floors, lowered cols) were
  removed. For now (user: "a natural looking map I have to plan around")
  there are no passes of any kind: cols come from the evolution only, and
  `isl_ridge_open` only decides whether there is a way round.
- **Plains not dead flat** (same test): hills get the ria relief
  exaggeration; plains keep relief (piedmont fans, swells, knolls, beach
  ridges, dry channels) while staying buildable.
- **Tombolos are broad isthmuses** (user, 2026-10-10), natural necks of
  land several hundred metres wide, not thin sand bars.
- **Smaller islands are one terrain feature each** (no dividing ridge), and
  **each must support a town or an industry** (buildable) while looking
  natural; game concessions are fine (flat aprons/terraces) as long as it
  stays visually appealing.
- **Only formations of the region**: no Guilin tower karst on land and no
  Danxia (they do not occur with these islands); sea karst islets (Phang
  Nga, El Nido) are regional and stay.
- **The volcano is off** (`isl_volcano=1` still builds it): it took a lot
  of space and reads as bolted on. User (2026-10-10): rework it later,
  possibly as its own theme (a Bali-like volcanic island). When on:
  compact, < ~950 m (the game's volcano layer only counts below 1000 m).
- **Seed 11 is the user's favourite** (v57, 2026-10-10): a main island
  with two sides and a smaller north island with buildable space. Keep
  its character when changing the theme; check it in every crop set.
- Town/industry rules carry over. The placement tool gives every island
  (and each side of the ridge) a role linked to other regions by chains.
  **20 towns is a ceiling, not a target** (user, 2026-10-10): towns only
  at logical sites with Chaoshan spacing, best first, stop when no good
  site is left; no gap-fill towns. Coverage comes from industries.
  **Target 11–14 settlements** on a Very Large islands map (user,
  2026-10-14, Tulang Naga: 10 was too few for the game's balance, 15 too
  dense). The game's own default is 21 for Very Large (`0.4 * floor(0.2 * km^2)`
  of the whole map, sea included), and industries are also set per km^2 of
  map, so few towns concentrate industries and pollution.
- **Tropical economy** (user, 2026-10-14): island maps use the climate's
  own economy (`tropic.eco`): no brickworks, clay pit, cement plant,
  brewery, paper mill or printing press (bricks ran as an "infinite
  resource machine"); oil from oil platforms (oil well only as the game's
  fallback); create the editor map with the Tropical economy. Every town
  starts with exactly 2 needs, 1 commercial (fish, meat, vegetables) and
  1 industrial (fuel, planks), balanced across towns as the game does;
  unknown cargos are dropped on import, leaving a town with 1 need.
- Industry names: the Lua has no name field (the editor's record has none;
  the game names industries from the map's name list).

## Paths (this machine)

- **Game install** (read only; writing anything there needs the user's
  approval): `C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3`
  - Scripts and configs are inside `.zip` archives in `base\content\` and
    `dlcs\...`, `mods\release\...`. Run `tools\extract_game_files.py` to
    extract text files (Lua, Teal, `.mdl`, JSON) to `out\game_files\`
    (git-ignored) for grepping.
  - Deluxe reference maps: `dlcs\urbangames_deluxe_upgrade_pack\maps\`
    (`Emerald Shores.sav` tropical, `Northern Gates.sav`, `Redrock Bends.sav`).
- **Userdata**: `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\`
  with `heightmaps\`, `biomes\`, `towns_industries\`, `save_maps\`,
  `crash_dump\stdout.txt` (game log).
  - **Approval required** for every copy to or delete from Steam userdata.
  - Verify copies by SHA-256 hash.
  - Use a clear, consistent filename prefix on generated test sets so they
    are easy to identify and clean up (historically `claude_<tag>_*`; current
    sets as of 2026-10-14: `claude_isl_s3_*` = `example/maps/tulang_naga` at
    `a831ddc`, and `claude_isl_s11_*`, islands v62).
  - Note: PowerShell's `Remove-Item` may be blocked under `Program Files`
    without elevation; check permissions/Git Bash if needed after approval.
- **Wiki**: `https://wiki.transportfever3.com/doku.php?id=<page>`
  (`gamemanual:...`, `modding:...`).

## Quick commands

```powershell
.venv\Scripts\python.exe tf3_terrain.py --list-themes
.venv\Scripts\python.exe tf3_terrain.py --theme ria_coast --seed 17 --out out\vl\s17
.venv\Scripts\python.exe tools\contact_sheet.py --theme islands --tag isl_a --seeds 1 2 3 4 5 6 --jobs 3
.venv\Scripts\python.exe tools\place_towns_industries.py --map out\vl\s17 --towns 20
.venv\Scripts\python.exe tools\package_map.py --theme islands --name "Name" --seed 5 --towns 20
```
