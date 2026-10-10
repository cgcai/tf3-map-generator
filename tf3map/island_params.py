"""Parameters of the islands theme (tf3map/islands.py): its new tunables
and its overrides of the shared tf3map/params.py. A light module, so the
theme registry can read them without importing the pipeline."""

# New tunables of the islands theme (SI units: m, yr; angles in degrees).
# Merged over tf3map/params.py PARAMS by the theme (tf3map/themes/islands.py).
ISLAND_PARAMS = {
    # what the map has
    "isl_volcano": 0,           # 1: a stratovolcano (joined or across a strait); off by default
    "isl_plateau": 1,           # 1: a limestone plateau island (Nusa Penida) where there is room ...
    "isl_plateau_p": 0.75,      # ... on this share of the seeds
    # paleo layout (before the sea-level rise)
    "isl_edge_margin": 750.0,   # paleo land keeps this far from the map edges (m); the sea is on all four
    "isl_aspect_min": 1.5,      # main island length / width ...
    "isl_aspect_max": 2.2, 
    "isl_se_min": 2.0,          # outline: superellipse exponent (2 = ellipse; higher fills the map better)
    "isl_se_max": 2.8,
    "isl_drown": 1.15,          # paleo main island area / its area after the rise
    "isl_other_area": 7.0e6,    # paleo area of the other islands (m^2), for sizing the main island
    "isl_outline": 0.2,         # outline noise of the main island (share of its radius)
    "isl_bend": 0.45,           # banana bend of the main island (share of its half-width)
    "isl_spine_off": 0.3,       # ridge spine offset towards the steep side (share of the half-width)
    "isl_spine_w_steep": 0.42,  # uplift falls off over this share of the half-width on the steep side ...
    "isl_spine_w_broad": 0.85,  # ... and this on the broad side (coastal plain beyond)
    "isl_u_spine": 9.0e-4,      # uplift (m/yr) on the spine crest (peaks ~400-700 m after the relief raise)
    "isl_u_hill": 1.6e-4,       # uplift of the hill massifs
    "isl_u_low": 1.0e-5,        # uplift of the coastal plain
    "isl_saddle_depth": 0.15,   # share of the spine uplift missing at saddles (passes)
    "isl_plain_frac": 0.45,     # outer share of the broad side that is coastal plain
    "isl_frac_low": 0.42,       # share of the rest of the main island in lowland basins
    "isl_pocket_q": 0.3,        # pocket plains on the steep side's outer part where a noise > ~this
    # a second granite island in the largest free space (if there is room)
    "isl2_gap": 900.0,          # its distance from the main island and the volcano (m)
    "isl2_r_min": 700.0,        # its radius (m)
    "isl2_r_max": 2200.0,
    "isl2_u": 3.2e-4,           # its uplift (m/yr)
    # limestone plateau island (built on the coarse grid after the rise, held fixed)
    "isl_plateau_area": 8.0e6,  # its expected area, for sizing the main island (m^2)
    "isl_plateau_r_min": 1000.0,  # its radius (m)
    "isl_plateau_r_max": 2300.0,
    "isl_plateau_h_low_min": 20.0,   # height of its top at the low coast (m) ...
    "isl_plateau_h_low_max": 40.0,
    "isl_plateau_h_high_min": 170.0, # ... and on the up-tilted side, above sheer sea cliffs (m)
    "isl_plateau_h_high_max": 260.0,
    "isl_plateau_hills": 30.0,  # knolls rolling its upper top (m)
    "isl_plateau_valley_d": 30.0,   # dry valleys running down the dip (m deep)
    "isl_plateau_cliff_deg": 50.0,  # its sea cliffs (up-tilted side only)
    "isl_plateau_flat_min": 450.0,  # coastal flat (terrace and beach) on the low side (m wide)
    "isl_plateau_flat_max": 700.0,
    # the dividing ridge of the main island
    "ridge_both_open": 0.25,    # share of seeds where both ends drop to a lowland gap (else one)
    "ridge_end_min": 0.68,      # an open end starts to drop at this share of the half-length ...
    "ridge_end_max": 0.85,      # ... (it is down 0.16 further on)
    "ridge_gap_min": 0.22,      # an open end stops at least this far (share of the half-length) short of the tip
    "ridge_tip_massif": 0.5,    # beyond the gap the tip rises again into hills on this share of the open ends
    "ridge_wrap": 0.3,          # at an open end, a coastal strip along the steep side reaches this far in
                                #   (share of the half-length), joining the way round to that side's bays ...
    "ridge_wrap_w": 700.0,      # ... this wide (m)
    "ridge_p0": 0.2,            # probability of no pass ...
    "ridge_p1": 0.5,            # ... of one pass (else two)
    "ridge_pass_depth": 0.4,    # share of the ridge uplift missing at a pass ...
    "ridge_pass_w": 650.0,      # ... over this half-length along the ridge (m)
    "ridge_crest_min": 420.0,   # the crest is raised where it falls below this (coarse grid, m) ...
    "ridge_pass_min": 260.0,    # ... and the passes below this
    "ridge_bump_w": 500.0,      # ... by a bump this wide (m, e-folding) across the ridge line
    # alluvial plains: a fill surface rising inland, the hills stand out of it
    "fill_plain_grad": 9.0e-3,  # its rise inland (m/m; varies +-50 % along the coast, half on the windward side) ...
    "fill_low_boost": 14.0,     # ... raised this much (m) in the lowland basins and the ridge's end gap ...
    "basin_undulation": 0.8,    # ... with a faint undulation (m)
    "fill_foot_h": 25.0,        # concave footslope: hillsides blend into the plain over this height (m)
    "route_round_w": 320.0,     # the way round the ridge: a strip this wide (m) under 8 % grade ...
    "route_boost": 6.0,         # ... else the fill in the end gap is raised by this (m) per step
    # granite islets (satellites)
    "sat_n_min": 3,
    "sat_n_max": 6,
    "sat_r_min": 350.0,         # paleo radius (m)
    "sat_r_max": 850.0,
    "sat_u": 2.5e-4,            # uplift (m/yr): islets 50-300 m high
    "sat_apron_r": 480.0,       # islets at least this big (paleo radius, m) stand on a flat apron (village, industry)
    "sat_gap_min": 250.0,       # distance of the islets from the main island's paleo coast (m)
    "sat_gap_max": 2500.0,
    # sea-level rise and infill
    "infill_w": 300.0,          # sea arms narrower than this (m) ...
    "infill_cove": 300.0,       # ... are silted up beyond a cove this long (m)
    "infill_z0": 0.7,           # height of the infilled plains at the new shore (m) ...
    "infill_grad": 1.2e-3,      # ... rising this much per metre inland
    "bay_a_min": 0.15e6,        # valleys draining at least this much (m^2) build bay-head plains ...
    "bay_len": 650.0,           # ... reaching bay_len * sqrt(A / km^2) through the water (m) ...
    "bay_len_max": 2200.0,
    "bay_depth_max": 14.0,      # ... into water no deeper than this (m)
    "bay_open": 140.0,          # strips of bay fill narrower than this (m) are dropped
    # stratovolcano
    "volc_joined": 0.5,         # probability that the volcano is joined to the main island by a saddle
    "volc_h_min": 600.0,        # summit height (m): under ~950, so the game's volcano layer (0-1000 m) covers it
    "volc_h_max": 820.0,
    "volc_top_deg_min": 32.0,   # upper flank slope (deg) ...
    "volc_top_deg_max": 36.0,
    "volc_p_min": 2.0,          # ... profile h ~ (1 - r/Rb)^p: concave up, steep top, gentle lava-fan base
    "volc_p_max": 2.4,
    "volc_base_z": -40.0,       # the profile reaches this depth at its base radius Rb (m)
    "volc_apron_s_min": 0.015,  # lava-fan apron (ring plain) round the cone: slope (m/m) ...
    "volc_apron_s_max": 0.03,
    "volc_apron_w_min": 450.0,  # ... and width from the cone's toe to the coast (m)
    "volc_apron_w_max": 700.0, 
    "volc_strait_min": 650.0,   # separate volcano: strait width (m) ...
    "volc_strait_max": 1700.0,
    "volc_overlap": 0.3,        # joined: its coast overlaps the main island's by this share of its radius
    "volc_lobe": 0.07,          # lava-fan lobes of the lower flanks (share of the radius)
    "volc_crater_r_min": 170.0, # summit crater rim radius (m) ...
    "volc_crater_r_max": 320.0,
    "volc_crater_d_min": 50.0,  # ... and depth below the rim (m)
    "volc_crater_d_max": 120.0,
    "volc_gully_n": 16,         # barrancos round the cone at mid-flank (zero lines of a radially
                                #   stretched noise field on a polar grid; more, finer ones lower down)
    "volc_gully_d": 50.0,       # their depth (m) at mid-flank ...
    "volc_gully_t": 0.3,        # ... and width: share of the flank in gullies ~ this (noise threshold)
    "volc_gully_lr": 900.0,     # their correlation length down the slope (m): straighter when longer
    "volc_flows_min": 1,        # young lava flows from flank vents into the sea (lava deltas)
    "volc_flows_max": 3,
    "volc_flow_t_min": 8.0,     # flow thickness (m)
    "volc_flow_t_max": 18.0,
    "volc_flow_w_min": 180.0,   # flow width at its front (m)
    "volc_flow_w_max": 420.0,
    "volc_cones_min": 1,        # parasitic cinder cones on the flanks
    "volc_cones_max": 3,
    "volc_cone_h_min": 45.0,    # cone height (m); slopes ~30 deg, crater ~0.4 of the base
    "volc_cone_h_max": 130.0,
    "volc_k_fine": 0.6,         # erodibility of the young cone relative to the old island at 4 m
    # tombolos
    "tombolo_n": 2,             # at most this many islets tied to a bigger island
    "tombolo_len_max": 1300.0,  # longest sand bar (m)
    "tombolo_w": 45.0,          # half-width at its narrowest (m) ...
    "tombolo_flare": 3.0,       # ... flaring to this many times that where it meets the islands
    "tombolo_h": 1.6,           # crest height (m)
    "tombolo_isthmus_len": 950.0,  # the first bar, if at most this long (m), is a broad isthmus ...
    "tombolo_isthmus_w": 300.0, # ... this half-width (m), room for a town
    # beaches
    "beach_slope": 0.025,       # low shores rise at most this steeply from the waterline ...
    "beach_h": 6.0,             # ... where the land is lower than this (m)
    # sea floor: fringing reefs and clear deep water
    "reef_w_min": 80.0,         # reef flat width from the shore (m) ...
    "reef_w_max": 400.0,
    "reef_flat_min": 0.3,       # ... its depth (m) ...
    "reef_flat_max": 1.8,
    "reef_drop_min": 10.0,      # ... the drop-off at its edge to this depth (m) ...
    "reef_drop_max": 24.0,
    "reef_front_w": 45.0,       # ... over this distance (m)
    "reef_cover": 0.7,          # share of the gentle coast with a reef
    "reef_gap_a": 0.25e6,       # valleys draining this much (m^2) or more leave a gap in the reef ...
    "reef_gap_w": 120.0,        # ... about this wide (m, grows with the drainage area)
    "sea_shelf_w": 420.0,       # without a reef: a shelf ~this wide (m) ...
    "sea_shelf_d": 8.0,         # ... falling to this depth (m), then a step down to ...
    "sea_deep_min": 32.0,       # ... the deep water, this deep (m) ...
    "sea_deep_max": 58.0,
    "sea_rock_d": 9.0,          # extra inshore depth off rocky shores (m)
    "isl_harbour_depth": 16.0,  # natural deep-water harbours (the volcano strait or a sheltered bay)
    "isl_harbour_r": 800.0,
    # karst islets (Phang Nga Bay) in the most sheltered bay
    "isl_karst": 1,             # 0: none
    "isl_karst_r": 1500.0,      # radius of the karst-islet zone (m)
    "isl_hong": 1,              # a limestone island ringed round a lagoon open to the sea (Koh Hong, El Nido) ...
    "isl_hong_r_min": 130.0,    # ... lagoon radius (m)
    "isl_hong_r_max": 240.0,
    "isl_hong_h_min": 60.0,     # ... crest height (m)
    "isl_hong_h_max": 130.0,
    "isl_hong_gap_min": 50.0,   # ... width of its opening to the sea (m)
    "isl_hong_gap_max": 90.0,
    # coral cays on reef platforms out in open water
    "isl_cays": 2,
    "isl_cay_d_min": 900.0,     # their distance from the nearest island (m)
    "isl_cay_d_max": 2600.0,
    # biome layers
    "islet_max_h": 150.0,       # islands layer: only islets up to this height (the import scales heights under it)
}

# shared parameters the theme sets differently from the ria coast
ISLAND_OVERRIDES = {
    "relief_k_mtn": 1.3,        # the spine: a little more than the ria coast's range
    "slr_min": 5.0,             # always some drowned valley mouths
    "relief_k_hill": 1.35,      # hills: a little less raised than on the ria coast (more flat land)
    "s_c_deg": 31.0,            # threshold hillslope (the ria coast: 33)
    "fill_grad_lo": 0.04,       # alluvial floors also in the short, steeper island valleys
    "fill_grad_hi": 0.12,
    "biome_mtn_h": 380.0,       # interior biome on the spine and the volcano's upper cone
}
