# Iterations & Backlog

Previews live in `docs/iterations/`. Keep these findings in mind to avoid
re-introducing solved terrain artifacts.

## Iteration Findings (v1–v12)

- **v1** (`kd = 0.004`, no channel threshold): badlands everywhere, 2% of land
  under 3% slope.
- **v2** (`kd = 0.04`, `a_c = 0.12 km^2`, 31 deg talus, rescaling): smooth
  blobs, plateau tops, coast scratches, rivers barely exist (0.05 km^2 of water).
- **v3** (temperate, commit `e28796a`): erosion-deposition, chamfer slope
  limit, zoned uplift, graded pinned rivers, valley fill. Rivers held water
  ~10 km inland. Key findings:
  - The v2 "plateaus" and lacy uplift came from the **domain warp**: warp
    fields without a short-wavelength cutoff fold over and shred every field.
    Band-limit them (`lmin` ~1.5 km).
  - A hard channel threshold `a_c` gives pillow hills with funnel pits at
    channel heads; a D8-receiver slope limit gives staircase facets. Use
    `a_c = 0` and the isotropic chamfer limit.
  - Particle erosion with a high `min_slope` carves long straight gullies on
    flats (the v2 coast scratches).
- **v4** (tropical): paleo landscape + sea-level rise + delta, 4 m incision,
  edge-pinned sea (`v4_tropical_16km.jpg`). Six seeds (3 5 7 11 19 23): 46–52%
  of land under 3% slope, ~12% over 40%, peaks 770–1100 m, 2–3 rivers holding
  1.1–1.4 km^2 of water connected to the sea. Key findings:
  - The 4 m incision must be depth-bounded, or it re-cuts the main valleys to
    base level and planes peaks down (900 m -> 550 m).
  - Deposition at 4 m piles up along straight D8 flow paths on flats; fill
    levels of adjacent valleys leave steps. Hence `G_fine = 0` and relaxing the
    filled floors.
  - A delta can close a bay into a lagoon that then drains nowhere; such water
    must silt up (or be connected) and rivers re-selected afterwards.
- **v5–v7** (first in-game test, then Large 1:1, seed 19 canonical): v4 was too
  flat with solid impassable mountain blocks. Added composite provinces (range
  in one area with passes, Danxia mesas, tower karst and Ha Long islands),
  biome masks, silty shelf with one deep harbour, river mouths blended into the
  sea floor and never deeper than the bay, explicit delta courses and loop
  cutoffs (geodesic flow paths hooked on the delta), funnel mouths, estuaries
  along narrow ria arms, placement tool. Seed 19: 36% of land < 3% slope, 27%
  > 40%, peaks ~830 m, 3 rivers.
- **v8** (second in-game test of seed 19): karst praised. Fixed sandy flat
  river banks (engine sand within 30 m of water; now steep banks rising
  upstream, rock in upper course), constant river width (now tapering ~200 m ->
  ~15 m), two-circle island at middle river mouth (river ran along shore; now
  breaks through), dredged-looking harbour channel (now a natural trough), too
  many towns (16) and failed street connection (MST check in placement tool).
  GPU backend merged. Corridor edges still leave low terraces (~1.5 m) beside
  rivers.
- **v9** (seed 37 canonical, from a 12-seed sheet): estuary funnels follow a
  path smoothed in proportion to channel width (no string-of-beads on wide
  funnels), meander wavelength from channel width, meanders fade out in funnel
  mouth; wide flat-plain detours cut; Danxia as tilted blocks (caprock version
  read as thin winding cliff lines). Shortlist 37/41/29/19/11 all clean.
- **v10** (first in-game test at Very Large, seed 17):
  - Steep faces stretch the game's top-projected terrain textures (76 deg karst
    wall smeared): final 55 deg slope cap (`max_slope_deg`), karst walls 58 deg
    and broader towers, Danxia cliffs 52 deg.
  - Karst towers capped at heights 40–200 m (median 85) and <= 0.65 of
    surrounding hill relief so they stand below ranges.
  - Towns keep 700 m from river heads (Mianhu grew over one). River-bank sand
    confirmed as engine's (rock strip on steep banks, then 30–55 m of sand).
  - Shipped maps' median 1 km relief: Emerald Shores 174 m, Northern Gates
    277 m, Redrock Bends 138 m; ours was 123 m (vertical exaggeration is normal
    in TF3). Added HAND (`A >= 0.5 km^2`) relief raise: x1.7 in hills, x1.15 in
    range after coarse evolution (floors/corridors/delta/plains stay): seed 17
    median 1 km relief 196 m, max 1510 m, < 3% 30%, > 40% 44%; `s_c_fine` 42 deg.
  - Mountain artifacts: flat valley fills in steep valleys made stepped puddles
    and D8 zig-zag floors; fill now only where channel gradient < 2–6% and not
    in range (`fill_grad_*`, `x (1 - mtn)^2`); range heights sampled through
    smooth ~60 m displacement (`mtn_warp`) at upsampling.
- **v11** (in-game test of v10): hills "feel right". Karst read as cones or
  mounds: walls raised back to 70 deg (`height/radius` 1.2–2.1) with a 70 deg
  cap on karst towers only (`karst_max_slope_deg`; 55 deg elsewhere).
- **v12**: engine painted the v11 dry headwater bowl as one big beach (sand
  within 30–55 m of water), so the bowl and dry creek were removed: river
  narrows to a point over its last 300 m (`river_head_point`) and closes within
  80 m of the water's end. Danxia blocks read as rectangles: joint directions
  now drift (±20 deg over ~3.5 km), gorges wander ~90 m, vary in width and die
  out within ~1 km, block outlines rounded (smoothed mask, disk opening).

## Open Next Steps

1. **In game (`ria_coast`):** check river banks (rock vs sand), navigability of
   1.3–2.4 m deep rivers and harbour, and street/industry connections with new
   placement.
2. **Thought experiments asked by the user (not started):**
   - Offshore Hong Kong / Lamma-style island with a town (needs more sea;
     easier on a 1:2 map).
   - Large 1:2 support (generalise square-grid assumptions).
   - Rework the volcano later, possibly as its own Bali-like volcanic island
     theme.
3. **Optional:** mangroves on the delta front, finer biome detail.
