---
name: tf3-ingame-test
description: >-
  Manage Transport Fever 3 Steam userdata files, produce Map Editor import
  instructions, and triage in-game visual or routing bugs from user reports,
  screenshots, and crash_dump/stdout.txt. Use whenever the user asks to inspect
  or clean Steam userdata, copy or overwrite test map files for TF3, provide
  import steps, or diagnose in-game editor problems (submerged buildings or
  fields, 90-degree grading cliffs, blocked town roads, misaligned industry
  entrances, or town/industry naming bugs).
---

# TF3 In-Game Testing, Userdata & Bug Triage

Read [GEMINI.md](../../../GEMINI.md) for local paths and environment rules.
See [Editor Import & Quirks](./references/editor_import_and_quirks.md) for the
exact Steam userdata layout, two-pass Towns & Industries import workaround, and
known `map_editor.tl` quirks.

Helper script: [userdata_sync.py](./scripts/userdata_sync.py) — read-only
Steam userdata audit (`--audit`) and SHA-256-verified test-set copy (`--copy`).

## Hard Safety Gate on Steam Userdata

Userdata root: `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\`

- **Read-only operations are always allowed:** listing userdata folders,
  hashing files against `example/maps/`, and reading `crash_dump\stdout.txt`.
- **Every copy, overwrite, or delete requires explicit user approval** (unless
  the user explicitly pre-authorized overwriting for the current fix pass, e.g.
  *"Overwrite when you're done"*).
- **Never touch gameplay saves (`save\`)** during map cleanup unless the user
  explicitly requests it; distinguish editor maps (`save_maps\`) and import sets
  (`heightmaps\`, `biomes\`, `towns_industries\`) from self-contained gameplay
  saves (`save\`).
- **Naming prefix:** Every copied test file must carry `gemini_<slug>_*`
  (legacy `claude_*` files are cleanup candidates).
- **Deleting under `Program Files`:** PowerShell `Remove-Item` can be blocked
  under `Program Files (x86)`. Use Python `Path.unlink()` or Git Bash `rm`
  (outside sandbox, only after explicit approval).

## Workflows

### 1. Audit & Clean Steam Userdata

1. Run read-only audit (retry outside sandbox if sandbox blocks `Program Files`):
   ```powershell
   .venv\Scripts\python.exe .agents\skills\tf3-ingame-test\scripts\userdata_sync.py --audit
   ```
2. Present a concise table grouping files by map set (`heightmaps\`, `biomes\`,
   `towns_industries\`, `save_maps\`, `save\`), flagging SHA-256 matches to
   `example/maps/`, legacy `claude_*` sets, and superseded editor saves.
3. Propose specific deletion candidates and wait for explicit approval before
   deleting anything. Report freed bytes and verify remaining files afterwards.

### 2. Copy Test Set & Provide Import Instructions

1. Confirm explicit user approval to copy (or overwrite) the 6 map files:
   `*_heightmap.png`, `*_biomes.png`, `*_islands.png`, `*_mountains.png`,
   `*_volcano.png`, and `*_towns_industries.lua`.
2. Run dry-run first if unsure, then copy and SHA-256 verify:
   ```powershell
   .venv\Scripts\python.exe .agents\skills\tf3-ingame-test\scripts\userdata_sync.py `
     --copy --src out\<dir>\<prefix> --slug <slug> [--overwrite]
   ```
   Verify all 6 files report `SHA-256 MATCH` and print exact `import_settings`.
3. Provide the complete Map Editor checklist from
   [Editor Import & Quirks](./references/editor_import_and_quirks.md), always
   plugging in the exact values from `*_settings.json` (`Minimum Height`,
   `Maximum Height`, `Water Level = 0`), climate, map size, economy (`Tropical`
   for `islands`, `All industries` for `ria_coast`), town name list (`Asia` for
   `islands`, `China` for `ria_coast`), and the **two-pass Towns & Industries
   import** step.

### 3. In-Game Bug & Screenshot Triage Loop

When the user reports named building issues (e.g. *"Kuah Livestock Farm edges
underwater"*, *"Moalboal Livestock Farm blocks road"*, *"Donggang Logging Camp
misaligned"*) or uploads in-game screenshots:

1. **Read `crash_dump\stdout.txt` first:**
   Check `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\crash_dump\stdout.txt`
   for engine-level street/industry errors (`NOT connected: Collision`,
   `Init streets add proposal error: Collision / Too Much Incline`).
2. **Audit exact 4 m geometry around every reported site** (write a scratch
   Python script in `<artifact_dir>/scratch/`—never complex inline `python -c`):
   - **Submerged buildings / field corners:** Check not just the centre or
     `mesh_equal` pad, but the full `mesh_greater` skirt AND exact TF3
     `fieldConfig.fields` plot corners/edges (up to **314 m** for `farm`,
     **306 m** for `livestock_farm`, **300 m** for `cotton_farm`, **286 m** for
     `rubber_farm`, **277 m** for `forest`). Verify against TF3's `.con.lua`
     archives using [tf3-game-forensics](../tf3-game-forensics/SKILL.md) if in doubt.
   - **90° grading cliffs:** Check `forest` (0 m built-in skirt in TF3!) and
     grading window boundaries (`> 55°` step cliffs when a constant cut slope
     fails to daylight before the window edge).
   - **Blocked town-to-town roads:** Check whether an industry pad or field plot
     intrudes on a town-to-town MST road corridor (`MST_ROAD_GAP` /
     `MST_ROAD_FIELD_GAP`).
   - **Misaligned road entrances / hairpins:** Remember TF3's ONLY free road snap
     nodes on land industries are the outer `±X` ends of `street_cross_01/02`
     (front exit `-Y` leads into that cross-street). Check road-valley tangent
     alignment and verify `P._angle_cache` is not poisoned by an unrouted
     (`R=None`) call.
   - **Unnatural straight island edges:** Check for hard `np.clip` saturation on
     island boundaries; keep coastline fixes area-neutral so marginal islands
     (e.g. ~5.0 km²) do not shrink below the town-footprint threshold and drop a town.
3. **Iterate cleanly from raw terrain:**
   Copy pristine ungraded terrain from `out\<iter>\raw\` before re-running
   placement/grading so you never double-grade or waste 2+ minutes rebuilding
   unchanged terrain.
4. **Visually verify EVERY fix at 4 m before copying:**
   Render zoomed 4 m before/after crops (overlaying building pads, field plot
   rectangles, 0 m shoreline, slope heatmap, and cross-street snap vectors) and
   inspect them with `read_file`. Run `--check` validation to confirm 0 failed
   land MST edges, 0 wet field plots, and clean slopes.
5. **Commit clean checkpoints**, then ask for approval (or overwrite if the user
   already pre-authorized it), copy with SHA-256 verification, and summarize
   every reported item with before/after numbers.
