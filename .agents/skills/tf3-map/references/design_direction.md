# Map Design Direction & Engineering Lessons Learned

This file preserves the user's design standards across themes and the v1–v12
terrain lessons so new context windows never regress already-solved artifacts.

---

## Universal Gameplay & Terrain Standards

- **Composite realism + playability:** Maps should look physically grounded yet
  create interesting transport puzzles (forced detours, ridge crossings, harbour
  siting, multi-modal rail + shipping + road networks).
- **One connected water body, Water Level 0 m:** Every river, bay, and strait
  must connect to the sea. No closed below-0 flooded pits.
- **No pre-dredged channels or port sites:** Rivers and coasts keep natural
  depths; ports and dredging are player decisions. `onWater` industries
  (`fishing_grounds`, `oil_platform`, `sand_excavator`) are fine.
- **Zero dead zones:** Every island, valley, plateau, and region must give the
  player a reason to visit (a town or linked industry). **Reject seeds with dead
  zones** during screening.
- **Logical geography:** Towns sit at estuary heads, bay heads, confluences,
  isthmuses, harbour coves, valley mouths, and pass gateways; industries sit near
  inputs/markets by *route* distance (never a refinery across an impassable range
  from crude).
- **High visual polish bar in-game:** Zero tolerance for 90° vertical building
  cliffs, ruler-straight island edges, partially submerged buildings or outer
  field/pasture corners, industries blocking town MST roads, or hairpinned/
  misaligned road entrances.

---

## Theme Design Direction

### `ria_coast` (South China Ria Coast — Default)
- **Inspiration:** Eastern Guangdong / southern Fujian (Shantou / Han River
  delta, Xiamen, Hong Kong, Guilin / Li River, Danxiashan, Ha Long Bay).
- **Layout:** Open sea on one edge; drowned ria valleys, steep granite islands,
  flat delta plain, flat paddy valley floors between steep densely gullied hills
  (~25–30% of land > 40% slope), NE–SW ranges ~800–1100+ m concentrated in one
  area with passes, red-bed Danxia tilted blocks, tower karst plain + Ha Long
  karst islets.
- **Rivers & coasts:** Silty shallow shelf with mouth bars and 1–2 natural deep
  rocky harbours; rivers never deeper than the bay they enter and fade into the
  seabed at the mouth; narrow upstream, wide funnel at mouth; meanders only on
  wide soft alluvium; steep banks rising upstream (no beach-like river banks).
- **Economy & towns:** `All industries` economy, Chinese name list, canonical
  Very Large seed `17` (*Chaoshan Coast*; runner-up `31`; Large regression seeds
  `37, 41, 29, 19, 11`). Put resources on plateau tops and in hills so every
  province has a reason to visit. No offshore island on Chaoshan Coast.

### `islands` (South-East Asian Archipelago)
- **Inspiration:** Taiwan, Phuket, Bali, Singapore, Java, Borneo, Koh Samui /
  Phangan, Langkawi, Lantau, Nusa Penida, El Nido.
- **Layout:** Sea on all edges, **no rivers** (TF3's tropical climate has no
  native rivers and paints sand on all shorelines).
- **Main island:** Divided by a continuous central ridge so routes must go round,
  over a col, or through a tunnel. **No artificially sculpted/graded passes**—cols
  come from erosion only; `isl_ridge_open` (0 sealed → 3 open) controls whether a
  way round exists. For **water-expedient** maps, seal the ridge (`isl_ridge_open=0`)
  and disable tombolos (`tombolo_n=0`) so ferries/freighters beat rail.
- **Plains & coasts:** Plains must NOT be dead flat (keep piedmont fans, swells,
  knolls, beach ridges while buildable). Tombolos are broad natural isthmuses
  (hundreds of metres wide), not thin sandbars. Avoid ruler-straight outer island
  bounds (`isl_edge_wave` where available).
- **Secondary islands:** One terrain feature each (no dividing ridge); each must
  support a town or industry (natural flat aprons/terraces acceptable).
- **Regional authenticity:** Sea karst islets (Phang Nga / El Nido) stay; NO
  inland Guilin tower karst and NO Danxia.
- **Volcano off by default:** `isl_volcano=0` (read as bolted-on; future
  standalone Bali-style theme). When enabled, keep summit `< ~950 m` (TF3's
  volcano layer only counts below 1000 m).
- **Settlements & economy:** `--towns 20` is a ceiling, never a quota—place only
  at logical sites (no filler). Target **11–14 settlements** on Very Large
  (10 too few for pollution/industry balance, 15 too dense; 2.5 km spacing). Use
  **Tropical economy (`tropic.eco`)**: 5 tier-0 chains (`vegetables`, `fish`,
  `meat`, `planks`, `fuel`), 2 balanced starting needs per town (1 commercial +
  1 industrial), Asia name list. No brickworks/clay/cement/brewery/paper/printing.
- **Reference seeds:** Seed `3` (*Tulang Naga* — canonical mature map), Seed `11`
  (*Bukit Meja* — user favourite island shape; keep its character in regression
  checks), Seed `71` (*Nusa Belah* — water-expedient zero-dead-zone archipelago).

### Gameplay-First Scenario Design (e.g. 1950s Singapore)
When asked to design a custom historical/regional map before coding:
1. Partition the map into **3–4 distinct economic regions** with complementary
   roles (hinterland raw resources, urban core + harbour, industrial enclave,
   offshore refining/working islands) so every transport mode stays relevant.
2. Add **natural topographic & maritime bottlenecks** (central hills/catchment,
   narrow causeway strait ≤ 250 m bridgeable or ferry-served, limited deep-water
   harbours, flat airfield plain) to drive era-based infrastructure choices.
3. Map the **era progression arc** (e.g. 1950s barges/diesels/single causeway →
   1960s–70s heavy freight & new towns → 1980s+ tunnels, MRT loops, container
   shipping, jet hubs) onto TF3's town-spacing and economy rules.
4. Surface the 2–3 highest-leverage upfront choices (aspect ratio 1:1 vs 1:2,
   border regions included, `tropic` vs `all` economy) before generating code.

---

## Terrain Iterations v1–v12 (Do Not Regress!)

Previews in `docs/iterations/`:
- **v1–v2:** Low diffusion (`kd=0.004`) → badlands; high `kd=0.04` + hard `a_c`
  → pillow blobs and funnel pits; un-band-limited domain warps fold and shred
  fields (always band-limit warps, `lmin ~ 1.5 km`); high `min_slope` particle
  erosion scratches straight gullies on flats.
- **v3:** Implicit stream power + deposition, isotropic 16-dir chamfer slope cap
  (D8-receiver caps make staircase facets), `a_c = 0`, graded pinned rivers.
- **v4:** Depth-bound 4 m fine incision (otherwise it planes peaks 900 → 550 m);
  set `G_fine = 0` at 4 m (deposition piles along D8 paths on flats); silt up any
  lagoon closed off by a delta and re-select rivers afterwards.
- **v5–v8:** Composite provinces; river widths taper upstream with steep banks;
  rivers break through to sea within `river_break_gap` (prevents coastal strip
  islands); natural deep harbour trough (not dredged canal); MST validation in
  placement tool; GPU backend merged.
- **v9:** Smooth estuary funnel centreline proportional to channel width (fixes
  beaded wide funnels); Danxia switched from caprock lines to tilted blocks.
- **v10:** TF3 top-projected textures stretch on vertical cliffs → final 55° cap
  (`max_slope_deg`, trimming 2×2 corner diagonals); HAND vertical exaggeration
  (`raise_relief`) matches shipped Deluxe maps' ~140–280 m 1 km relief; valley
  fill gated to `< 2–6%` non-mountain valleys (fixes stepped mountain puddles);
  smooth `mtn_warp` breaks D8 grid-locked straight trunk valleys.
- **v11–v12:** Karst towers capped at 70° (`karst_max_slope_deg`, height 40–200 m,
  ≤ 0.65× nearby hills) so they read as towers not cones; river headwaters taper
  to a point over 300 m (`river_head_point`) with no dry trench or dry bowl
  (TF3 paints dry bowls within 30–55 m of water as huge beaches); Danxia joints
  drift/wander with rounded outlines so mesas do not look rectangular.

---

## Known Open Backlog
- In-game verification of `ria_coast` river navigability & harbour depth.
- Non-square aspect ratios (Large 1:2 `2561×5121`, Very Large 1:2 `2817×5633`)
  for wider corridors/straits (e.g. Hong Kong offshore island, Singapore Strait).
- Standalone Bali-style volcanic island theme.
- Additional game climates (`temperate`, `dry`, `subarctic` in `tf3map/climates.py`).
