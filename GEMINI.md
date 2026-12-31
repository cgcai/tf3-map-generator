# TF3 Map Generator

Out-of-band terrain and placement generator for **Transport Fever 3**. Writes 16-bit grayscale PNG heightmaps, climate biome/layer masks, and Map Editor `towns_industries` Lua imports. Goal: realistic-looking maps that play well across transport modes. A native in-game `.gen.lua` generator is explicitly **not** required.

## Project Skills (Load on Demand)

Activate the matching skill under `.agents/skills/` instead of improvising procedures:

| Skill | Use When |
|---|---|
| [tf3-map](.agents/skills/tf3-map/SKILL.md) | Designing a TF3 map, switching themes/climates, calibrating parameters, running seed contact sheets, screening dead zones, placing towns/industries, or packaging under `example/maps/`. |
| [tf3-ingame-test](.agents/skills/tf3-ingame-test/SKILL.md) | Auditing/copying/deleting files in Steam userdata, writing Map Editor import steps (two-pass workaround), reading `crash_dump/stdout.txt`, or triaging in-game screenshots/bugs. |
| [tf3-game-forensics](.agents/skills/tf3-game-forensics/SKILL.md) | Verifying TF3 engine facts, economies, climates, industry footprints/skirts/field plots/road snap nodes, `map_editor.tl`, or Zstd-compressed `.sav` files against the Steam install. |
| [tf3-dev-verify](.agents/skills/tf3-dev-verify/SKILL.md) | Editing/refactoring `tf3map/` or `tools/`, adding themes/climates, preserving byte-for-byte map reproducibility, running lint/tests/GPU verification, or orchestrating parallel subagents. |

## Ground Rules & Environment Hygiene

- **Project venv only:** Never `pip install` globally. Run Python via `.venv\Scripts\python.exe`.
  - **Worktree fallback:** Git worktrees do not contain git-ignored `.venv/` or `out/`. If `.venv\Scripts\python.exe` is missing, use the main repo venv at `C:\Users\cgcai\projects\TF3MapGenerator\.venv\Scripts\python.exe` (retry with `BypassSandbox: true` if sandboxed execution denies access outside the worktree; also check `C:\Users\cgcai\projects\TF3MapGenerator\out\game_files\` for extracted game files).
  - Setup (Windows): `py -m venv .venv`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`; optional GPU backend: `-r requirements-gpu.txt` (CuPy; never add to `requirements.txt`).
- **Sandboxed GPU cache (critical):** Inside the terminal sandbox, CuPy cannot write `%USERPROFILE%\.cupy\kernel_cache` and silently falls back to CPU, causing `< 0.1 m` pixel diffs that break `package_map.py --verify` on GPU-packaged maps. Always set `$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"` when running GPU generation or verification inside the sandbox.
- **Git in worktrees:** Because a worktree's `.git` file points outside the worktree (`C:/Users/cgcai/projects/TF3MapGenerator/.git/worktrees/...`), sandboxed `git` fails with `fatal: not a git repository: (NULL)` (and `.git/index.lock` can block writes). Retry `git` commands with `BypassSandbox: true` when sandboxed `git` fails.
- **PowerShell hygiene:**
  - Never run multi-line or heavily quoted Python snippets via `python -c "..."` in `pwsh`; write a scratch `.py` file under `<artifact_dir>/scratch/` and run it.
  - Never run unpruned `Get-ChildItem -Recurse` over the repo root (`.venv/` and `out/` stall it); use `git ls-files` or exclude `.venv`, `out`, `.git`, `__pycache__`.
- **Outputs & commits:**
  - Generated outputs go in `out/` (git-ignored). Commit code, docs, and small preview JPEGs only—never raw heightmaps except finished maps packaged via `tools/package_map.py` under `example/maps/<slug>/` (no hand edits; mature maps at top level, WIP/earlier maps under `example/maps/incomplete/` when requested).
  - Commit at meaningful milestones with clear messages and verify a clean worktree.
  - Never modify existing default behavior in a way that breaks SHA-256 reproducibility of committed `example/maps/` packages; gate new behavior behind opt-in parameters or CLI flags.
- **Multi-agent orchestration:** Prefer wall-clock speed over tokens—run seeds in parallel (`tools/contact_sheet.py`) and decompose independent work across background subagents with **strictly disjoint file ownership**. Subagents sharing the working tree must never run git write commands (`checkout`, `reset`, `stash`, `commit`) or edit files outside their assigned list.

## Non-Negotiable Design Pillars

Full per-theme rules and v1–v12 engineering lessons live in [design_direction.md](.agents/skills/tf3-map/references/design_direction.md). Across **every** theme:

1. **Themes & climates are decoupled:** Switch landscape style via `--theme NAME` (`--list-themes`) and game climate via `--climate NAME`. New themes/climates fit `tf3map/themes/` and `tf3map/climates.py`.
2. **Water & coasts:** Water Level is always `0 m` (one flat water plane). All water is **one connected body**. No dredged/graded approaches by default and **no port/harbour sites** (ports and dredging are player decisions; `onWater` industries like fishing grounds and oil platforms are fine).
3. **Standard target size:** **Very Large 1:1 (`4097 px` / `16.384 km`)** is the largest standard non-experimental TF3 size and the default `--size`. Judge maps at real size; seeds produce different landscapes per theme and per `--size`.
4. **Gameplay-first placement & zero dead zones:**
   - Every region/island must give the player a reason to visit; **reject seeds with dead zones**.
   - Towns sit at real geographic sites (`--towns 20` is a ceiling, not a quota; target **11–14 settlements** on Very Large `islands` maps). Every town-connection MST edge on land must be buildable.
   - Industries sit near inputs/markets by *route* distance, never blocking town MST roads, never partially submerged (including outer `fieldConfig.fields` plots up to ~314 m), oriented toward roads (`street_cross_01/02` `±X` snap ends), and never creating 90° terrain cliffs.
   - Economy matches the theme: **`Tropical` (`tropic.eco`)** for `islands` (5 tier-0 chains, 2 balanced needs per town), **`All industries`** for `ria_coast`.
   - Volcanoes are **off by default** (`isl_volcano=0`) unless explicitly requested.

## Local Paths (This Machine)

| Resource | Path | Access Policy |
|---|---|---|
| Main repo / shared venv | `C:\Users\cgcai\projects\TF3MapGenerator\` | Read-only from worktrees (`.venv`, `out\game_files\`). |
| TF3 game install | `C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3` | **Read-only.** Never write without explicit user approval. |
| Extracted game text | `out\game_files\` (via `tools\extract_game_files.py`) | Git-ignored. Note: loose unpacked files under `base\content\industries\` are not in `.zip`s—read them directly from the install. |
| Steam userdata | `C:\Program Files (x86)\Steam\userdata\29456707\3493540\local\` | **Approval required** for every copy, overwrite, or delete. Read-only inspection and `crash_dump\stdout.txt` are safe. Use `gemini_<slug>_*` prefix and verify every copy by SHA-256. |
| TF3 official wiki | `https://wiki.transportfever3.com/doku.php?id=<page>` | Reference (`gamemanual:...`, `modding:...`). |

## Quick Commands

```powershell
# List themes
.venv\Scripts\python.exe tf3_terrain.py --list-themes

# Generate one map (GPU-safe in sandbox)
$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"
.venv\Scripts\python.exe tf3_terrain.py --theme islands --seed 3 --out out\isl\s3

# Compare seeds in parallel (note: single --set flag with space-separated KEY=VAL)
.venv\Scripts\python.exe tools\contact_sheet.py --theme islands --tag try1 --seeds 3 5 7 11 19 23 --jobs 3

# Place towns & industries (check --help for branch-specific opt-in flags like --grade, --gap-goal)
.venv\Scripts\python.exe tools\place_towns_industries.py --map out\isl\s3 --towns 20

# Package or byte-verify a finished map
.venv\Scripts\python.exe tools\package_map.py --theme islands --name "Map Name" --seed 3 --towns 20
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\tulang_naga
```
