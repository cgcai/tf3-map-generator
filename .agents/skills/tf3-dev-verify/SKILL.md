---
name: tf3-dev-verify
description: >-
  Develop, refactor, extend, and verify Python code in TF3MapGenerator (tf3map/,
  tools/, themes, climates, placement, grading) while preserving byte-for-byte
  reproducibility of packaged maps. Use whenever editing repository code,
  adding a theme or climate, refactoring modules, running linters/tests or
  golden-master GPU verification, or orchestrating parallel engineering subagents.
---

# TF3 Engineering, Determinism & Verification Workflow

Read [GEMINI.md](../../../GEMINI.md) first for ground rules, worktree `.venv`
fallback, `CUPY_CACHE_DIR`, git-in-worktree, and PowerShell rules.

## 1. Environment & Pre-Flight Checklist

1. **Python interpreter:** Use `.venv\Scripts\python.exe` (or main repo
   `C:\Users\cgcai\projects\TF3MapGenerator\.venv\Scripts\python.exe` if working
   in a fresh worktree without `.venv/`; retry with `BypassSandbox: true` if
   sandboxed execution denies access outside the worktree). Never `pip install`
   globally.
2. **Installed QA tools in `.venv`:** `pyflakes` and stdlib `unittest` are
   installed (`pytest`, `ruff`, `mypy` are NOT installed in `.venv`—do not
   assume them).
3. **GPU cache inside sandbox (CRITICAL):** Always set before any GPU run:
   ```powershell
   $env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"
   ```
   Without this, CuPy fails writing to `%USERPROFILE%\.cupy\kernel_cache` and
   silently falls back to CPU, breaking SHA-256 verification on GPU-packaged maps.
4. **Git in worktrees:** If sandboxed `git` prints `fatal: not a git repository: (NULL)`
   (or `.git/index.lock` permission denied), rerun only the `git` command with
   `BypassSandbox: true`.
5. **Fast file listing & scripting:** Use `git ls-files` (never unpruned
   `Get-ChildItem -Recurse` over repo root). For multi-line Python snippets or
   test harnesses, write a `.py` file under `<artifact_dir>/scratch/` rather
   than complex `python -c "..."` strings in `pwsh`.

## 2. Byte-for-Byte Determinism & Backward-Compatibility Contract

Committed packages under `example/maps/` (canonical `example/maps/tulang_naga`,
plus terrain PNGs of `example/maps/incomplete/{chaoshan_coast,bukit_meja}`) are
SHA-256 verified by `tools\package_map.py --verify`.

- **Opt-in everything new:** Gate new terrain or placement behaviors behind
  opt-in parameters or CLI flags whose defaults preserve existing outputs
  (examples: `flow_random=0`, `face_cap=0`, `isl_edge_wave=0.0`, `--grade`,
  `--gap-goal`, `--fill-cap`).
- **Determinism hazards (never break inadvertently on canonical paths):**
  - Exact `rng` draw order and seeded sub-streams (`np.random.default_rng(...)`).
  - `INDUSTRIES` dictionary insertion order and tie-breaking sort keys.
  - `evolve()` `label` strings (salted via `zlib.crc32` when `flow_random` is active).
  - `@xp.stage` GPU boundaries (never draw from `rng` inside a GPU stage; GPU
    vs CPU differ by `< 0.1 m` on a few pixels).
  - Floating-point expression ordering: even algebraically equivalent
    `smooth_min`/`smooth_max` formulas can shift ±1 ULP and cascade into
    different placement decisions!
  - `.gitattributes`: `example/maps/**/*.lua` and `*_settings.json` MUST remain
    `binary` so CRLF normalization never breaks SHA-256 hashes.
- **Known `incomplete/` maps caveat:** `example/maps/incomplete/bukit_meja`
  (`76de8e9`) and `example/maps/incomplete/chaoshan_coast` (`db1761f`) were
  packaged before the Tropical-economy and TF3-orientation/field-plot placement
  upgrades. Verify their **5 terrain PNGs** byte-for-byte against `map.json`,
  and run full 7/7 `--verify` on `example/maps/tulang_naga`.
- **`*_settings.json` schema:** Import height bounds live at
  `meta["import_settings"]["Minimum Height"]` and `["Maximum Height"]` (NOT
  `meta["import"]`).

## 3. Adding a Theme or Climate

- **New theme:**
  1. Add `tf3map/themes/<name>.py` defining `THEME = Theme(...)` (`name`,
     `title`, `summary`, `inspiration`, `climates`, `defaults`, `params`,
     `generate`). Import the heavy pipeline lazily *inside* `generate()` so the
     theme registry stays cheap to import for CLI tools (no top-level `numpy`/
     `scipy`/`numba`/`cupy`/`PIL`).
  2. Register it in `tf3map/themes/__init__.py` (`THEMES`).
  3. Reuse shared stages (`raise_relief`, `valley_floors`, `fine_incision`,
     `slope_cap`, `export`) from `tf3map/pipeline.py` (or `tf3map/stages.py` on
     refactored branches).
  4. Verify with `tf3_terrain.py --list-themes` and a smoke generation run.
- **New climate:**
  1. Inspect `out\game_files\base\content\climates\climates\<name>\<name>.clima.lua`,
     `<name>_clima.tree.lua`, and `<name>_import_gen.tree.lua` (see
     [tf3-game-forensics](../tf3-game-forensics/SKILL.md)).
  2. Add a mask writer returning `(biome_index_uint8, {layer: bool_mask})` for
     every layer in that climate, register it in `tf3map/climates.py`
     (`CLIMATES`), and add the climate name to each supporting `Theme.climates`.

## 4. Tiered Verification Ladder

Run verification from fastest to slowest; never skip golden-master checks after
non-trivial refactors or pipeline edits.

### Tier 1 — Static & Unit Checks (Seconds)
```powershell
# Static check (0 warnings required)
.venv\Scripts\python.exe -m pyflakes tf3_terrain.py tf3map tools

# Unit test suite (if tests/ exists on the current branch)
if (Test-Path tests) {
  .venv\Scripts\python.exe -m pyflakes tests
  .venv\Scripts\python.exe -m unittest discover -s tests -v
}
```
Also confirm `--list-themes` works cleanly without loading heavy libraries when
refactoring registry/CLI modules.

### Tier 2 — Fast Branch-Coverage Smoke & Placement Checks (~1–2 min)
Before touching large modules, capture SHA-256 baselines in
`<artifact_dir>/scratch/` (writing outputs to `out/verify_tmp/`, never mutating
`example/maps/`):
- **Minimum safe grid sizes:**
  - `ria_coast`: **`--size 513`** minimum (`129` crashes with 0 land cells
    because `sea_strip=900 m` swallows a 512 m map).
  - `islands` with `isl_volcano=1`: **`--size 2049`** minimum (`1025` crashes
    in `math.sqrt` because the volcano footprint exceeds 4.1 km).
- Recommended 2049 px branch-coverage matrix for terrain refactors:
  - `islands --seed 3 --size 2049 --set isl_volcano=1`
  - `islands --seed 3 --size 2049 --set isl_hong_p=1.0`
  - `islands --seed 3 --size 2049 --set isl_ridge_open=0`
  - `ria_coast --seed 17 --size 2049 --set danxia_blocks=0`
  - `ria_coast --seed 17 --size 2049 --cpu`
- Placement `--check` mode: copy inputs to `out/verify_check/` and run
  `tools\place_towns_industries.py --map out\verify_check\<slug> --check out\verify_check\<slug>_towns_industries.lua`.

### Tier 3 — Full 4097 px GPU Golden-Master Verification (~2–3 min)
```powershell
$env:CUPY_CACHE_DIR = "$PWD\out\.cupy_cache"
.venv\Scripts\python.exe tools\package_map.py --verify example\maps\tulang_naga
```
`tulang_naga` must print `identical` (all hashed files matching `map.json`).
For `example\maps\incomplete\chaoshan_coast` (seed 17, `ria_coast`) and
`example\maps\incomplete\bukit_meja` (seed 11, `islands`), verify that all 5
regenerated terrain PNGs (`heightmap`, `biomes`, `islands`, `mountains`,
`volcano`) match their `map.json` SHA-256 hashes.

## 5. Multi-Agent Refactoring & Review Pattern

For large refactors or multi-module features:
1. **Parallel read-only audit first:** Launch `research` subagents across
   non-overlapping domains (core `tf3map/`, `islands`, `placement`, CLI tools)
   to map dependencies, RNG/determinism boundaries, and code smells.
2. **Capture baselines before editing:** Record pre-refactor SHA-256 hashes of
   placement `.lua` outputs + normalized stdout and 2049 px terrain PNGs.
3. **Disjoint-ownership parallel implementation:** Assign each `self` subagent
   an explicit, non-overlapping file list and forbid subagents from running
   `git checkout/reset/stash/commit` or editing files outside their list.
4. **Verify actual signatures from disk:** Never write tests against subagent
   prose summaries alone—read the implemented signatures/constants first.
5. **Adversarial review before completion:** Run a read-only `research`
   subagent acting as a strict code reviewer (bugs, edge cases, resource leaks,
   determinism hazards, CLI error handling) concurrently with Tier 3 GPU
   verification, fix every blocker with regression tests, and re-verify.
