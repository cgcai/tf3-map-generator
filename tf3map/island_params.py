"""Parameters of the islands theme (``tf3map/islands/``): its new tunables
and its overrides of the shared ``tf3map/params.py``. A pure-Python module so
the theme registry can read them without importing the heavy pipeline."""
from __future__ import annotations

from types import MappingProxyType

# New tunables of the islands theme (SI units: m, yr; angles in degrees).
# Merged over tf3map/params.py PARAMS by the theme (tf3map/themes/islands.py).
_ISLAND_PARAMS: dict[str, float | int] = {
    # what the map has
    "isl_volcano": 0,           # 1: a stratovolcano (joined or across a strait); off by default
    "isl_plateau": 1,           # 1: a limestone plateau island (Nusa Penida) where there is room ...
    "isl_plateau_p": 0.45,      # ... on this share of the seeds
    # paleo layout (before the sea-level rise)
    "isl_edge_margin": 750.0,   # paleo land keeps this far from the map edges (m); the sea is on all four
    "isl_edge_keep": 600.0,     # every island, cay and karst islet keeps this far (m) from the map edges
    "isl_edge_wave": 0.0,       # >0: unclipped multi-scale wavy edge trim (avoids straight ruler-cut shores)
    "isl_aspect_min": 1.5,      # main island length / width ...
    "isl_aspect_max": 2.2, 
    "isl_se_min": 2.0,          # outline: superellipse exponent (2 = ellipse; higher fills the map better)
    "isl_se_max": 2.8,
    "isl_drown": 1.15,          # paleo main island area / its area after the rise
    "isl_other_area": 7.0e6,    # paleo area of the other islands (m^2), for sizing the main island
    "isl_outline": 0.2,         # outline noise of the main island (share of its radius)
    "isl_bend": 0.45,           # banana bend of the main island (share of its half-width)
    "isl_spine_off": 0.3,       # ridge spine offset towards the steep side (share of the half-width)
    "isl_spine_w_steep": 0.33,  # uplift falls off over this share of the half-width on the steep side ...
    "isl_spine_w_broad": 0.58,  # ... and this on the broad side (coastal plain beyond)
    "isl_hills_w_steep": 0.42,  # the hill country round the ridge: as wide as the old spine (shares of the
    "isl_hills_w_broad": 0.75,  #   half-width, steep and broad side) ...
    "isl_hill_far": 0.8,        # hill uplift away from the ridge: this share of it (foothills) ...
    "isl_hill_far_w": 1.6,      # ... reached beyond this many hill-country widths from the ridge line
    "isl_far_s_c_deg": 19.0,    # the threshold hillslope eases to this away from the spine (rolling hill
    "isl_steep_w": 1.3,         #   country), beyond about this many spine widths
    "foot_k_fine": 0.4,         # the 4 m gully incision away from the spine: this share of it
    "isl_u_spine": 6.6e-4,      # uplift (m/yr) on the spine crest (peaks ~550-750 m after the relief raise and cap)
    "isl_u_hill": 1.45e-4,      # uplift of the hill massifs
    "isl_u_foothill": 1.8e-4,   # uplift of the foothill belt round the spine (the hill-country breadth)
    "isl_u_low": 1.0e-5,        # uplift of the coastal plain
    "isl_saddle_depth": 0.15,   # share of the spine uplift missing at saddles (passes)
    "isl_plain_frac": 0.68,     # outer share of the broad side that is coastal plain
    "isl_frac_low": 0.52,       # share of the rest of the main island in lowland basins
    "isl_plain_gaps": 0.35,     # share of the broad side's plain band where hill spurs come down between plains
    "isl_bench_w": 450.0,       # a coastal bench this wide (m) runs along the broad side, joining its plains
    "isl_pocket_q": 0.6,        # pocket plains on the steep side's outer part where a noise > ~this
    # a second granite island in the largest free space (if there is room)
    "isl2_gap": 900.0,          # its distance from the main island and the volcano (m)
    "isl2_r_min": 700.0,        # its radius (m)
    "isl2_r_max": 2200.0,
    "isl2_u": 3.2e-4,           # its uplift (m/yr)
    # limestone plateau island: an uplifted reef-limestone block, tilted (more uplift on one side),
    # dissected by the evolution; an escarpment stands on its up-tilted coast, a coastal flat on the other
    "isl_plateau_area": 8.0e6,  # its expected area, for sizing the main island (m^2)
    "isl_plateau_r_min": 1000.0,  # its radius (m)
    "isl_plateau_r_max": 2300.0,
    "isl_plateau_u": 2.2e-4,    # uplift (m/yr) on its up-tilted side (x0.12 on the low side)
    "isl_plateau_k": 0.6,       # erodibility relative to granite (resistant limestone)
    "isl_plateau_h_low_min": 20.0,   # (initial tilt: top on the low side ...
    "isl_plateau_h_low_max": 40.0,
    "isl_plateau_h_high_min": 170.0, # ... and on the up-tilted side, m)
    "isl_plateau_h_high_max": 260.0,
    "isl_plateau_cliff_deg": 52.0,  # threshold slope of its escarpment and its sea cliffs (up-tilted side)
    "isl_plateau_top_min": 160.0,   # after the evolution it is rebuilt as a tilted tableland this high (m) ...
    "isl_plateau_top_max": 300.0,
    "isl_plateau_edge_low": 0.5,  # ... falling to the sea at this slope on its down-tilt side, in spurs and
                                #   valleys (cliffs on the up-tilt side) ...
    "plateau_lobe": 0.18,       # its outline: lobes and bays this strong (share of the smoothed footprint)
    "plateau_rim_valley": 45.0, # valleys cut back into its rim this deep (m) where its drainage leaves the top
    "plateau_ramp": 0.12,       # ... the block's down-tilt flank rising from the sea at this grade (the way up) ...
    "plateau_roll": 9.0,        # ... rolling karst relief on its top (m, std) ...
    "plateau_dry_valley": 11.0, # ... shallow dry valleys (m) ...
    "plateau_dolines_min": 2,   # ... and a few dolines,
    "plateau_dolines_max": 5,
    "plateau_doline_r_min": 35.0,  # this wide (radius, m)
    "plateau_doline_r_max": 80.0,
    # the dividing ridge of the main island
    "ridge_both_open": 0.0,     # share of seeds where both ends drop to a lowland gap (else one)
    "ridge_end_min": 0.72,      # an open end starts to drop at this share of the half-length ...
    "ridge_end_max": 0.84,      # ... (it is down 0.12 further on)
    "ridge_gap_min": 0.2,       # an open end stops at least this far (share of the half-length) short of the tip
    "ridge_tip_massif": 0.5,    # beyond the gap the tip rises again into hills on this share of the open ends
    "ridge_wrap": 0.3,          # at an open end, a coastal strip along the steep side reaches this far in
                                #   (share of the half-length), joining the way round to that side's bays ...
    "ridge_wrap_w": 700.0,      # ... this wide (m)
    "isl_ridge_open": -1,       # the way round the ridge: 0 none, 1 at one end; -1 drawn per seed
    "ridge_closed_end": 0.96,   # a closed end runs out to a headland: the ridge drops from this share of the half-length
    "ridge_crest_min": 440.0,   # the crest is raised where it falls below this (coarse grid, m; not in the lows) ...
    "ridge_crest_max_min": 660.0,  # ... and lowered where it stands above a cap drawn per seed in this range
    "ridge_crest_max_max": 770.0,  #   (coarse grid; the 4 m stages take off ~30-40 m more)
    "ridge_bump_w": 900.0,      # ... by scaling the relief, fading over this (m, e-folding) across the ridge line
    # alluvial plains: a fill surface rising inland, the hills stand out of it
    "fill_plain_grad": 7.0e-3,  # its rise inland (m/m; varies +-50 % along the coast, half on the windward side) ...
    "fill_low_boost": 7.0,      # ... raised this much (m) in the lowland basins and the ridge's end gap ...
    "basin_undulation": 1.0,    # ... with a faint undulation (m)
    "fill_foot_h": 45.0,        # concave footslope: hillsides blend into the plain over this height (m) ...
    "fill_apron_h": 3.0,        # ... and a colluvial apron raises the plain by up to this at the hill foot (m) ...
    "fill_apron_l": 250.0,      # ... fading over this distance (m, e-folding)
    "piedmont_h": 5.0,          # the plain rises towards the hill foot by up to this (m; 1-3 %) ...
    "piedmont_l": 500.0,        # ... fading over this (m, e-folding)
    "plain_swell_c": 1.0,       # swells on the plains (m, std; 0.9-2.5 km wavelengths)
    "fill_pond_grad": 5.0e-3,   # closed hollows fill with this slope towards their outlet (m/m)
    "sat_fill_d": 300.0,        # on the islets the plain fill reaches only this far (m) in from the shore
    "fill_relax_n": 5000,       # relaxation steps of the plain surface (16 m cells)
    "fan_a_min": 0.1e6,         # alluvial fans where a valley draining this much (m^2) opens onto the plain:
    "fan_h": 2.0,               #   height fan_h + fan_hk sqrt(A km^2) (m) ...
    "fan_hk": 4.0,
    "fan_r": 180.0,             #   ... radius fan_r + fan_rk sqrt(A km^2) (m)
    "fan_rk": 260.0,
    "knoll_density": 0.4,       # low knolls (inselbergs) per km^2 of broad plain ...
    "knoll_h_min": 5.0,         # ... this high (m)
    "knoll_h_max": 30.0,
    "knoll_rocky": 0.35,        # ... this share of them steeper rocky inselbergs
    "knoll_cluster": 4.0,       # ... in clusters of about this many ...
    "knoll_cluster_r": 700.0,   # ... within this (m) of a cluster's centre
    "plain_ch_a": 0.4e6,        # dry channels across the plains where the drainage gathers this (m^2) ...
    "plain_ch_d0": 0.6,         # ... depth (m) plus ...
    "plain_ch_dk": 0.3,         # ... this times sqrt(A km^2) ...
    "plain_ch_d_max": 1.0,      # ... at most this
    "round_grade_c": 0.06,      # the way round: with the crest zone blocked, a road at this grade
                                #   (coarse grid) joins the lowland into one part (no other
    "round_minor": 0.03,        #   part holds this share of it); else up to round_terraces strand
    "round_terraces": 6,        #   plains join the cut-off plains (round the ridge's open end: off
    "round_avoid_w": 1500.0,    #   the ridge line's closed half within this, m):
    "terrace_w": 380.0,         #   the coast's land grows out by up to this (m; a strand plain) ...
    "terrace_gap": 350.0,       #   ... keeping this far (m) from other islands ...
    "terrace_z0": 2.0,          #   ... its surface this high at the new shore (m) ...
    "terrace_rise": 0.012,      #   ... rising inland at this grade ...
    "terrace_h": 10.0,          #   ... to no higher than this (m)
    "terrace_ridge_h": 0.35,    #   beach ridges this high (m) at the shore ...
    "terrace_ridge_l": 140.0,   #   ... this far apart (m)
    "terrace_foot_r": 150.0,    #   the hills' foot behind: a concave apron (curvature radius, m) ...
    "terrace_foot_w": 100.0,    #   ... up to this far (m) from the plain
    # crenulated plain coasts
    "cren_w": 220.0,            # the shore band of the plains nudged up and down (m) ...
    "cren_h": 1.3,              # ... by a noise this strong (m, std): coves and low points ...
    "cren_spur": 450.0,         # ... hill spurs within this (m) of the shore run out to small headlands ...
    "cren_mouth_a": 1.0e6,      # ... and valleys draining this much (m^2) open a notch at the shore ...
    "cren_notch_l": 260.0,      # ... this long (m) ...
    "cren_notch_w": 70.0,       # ... this wide at the mouth (half-width, m)
    # granite islets (satellites)
    "sat_n_min": 3,
    "sat_n_max": 6,
    "sat_r_min": 350.0,         # paleo radius (m)
    "sat_r_max": 850.0,
    "sat_u": 2.5e-4,            # uplift (m/yr): islets 50-300 m high
    "sat_apron_r": 300.0,       # islets at least this big (paleo radius, m) stand on a flat apron (village, industry)
    "sat_gap_min": 350.0,       # distance of the islets from the main island's paleo coast (m)
    "sat_s_c_deg": 26.0,        # the islets' threshold hillslope (the main island: s_c_deg)
    "sat_relief": 0.82,         # the islets' relief after the raise (their domes stay under the slope cap)
    "sat_ridge_p": 0.4,         # share of the islets (paleo radius >= 450 m) that are ridge islands, not domes
    "sat_gap_max": 2500.0,
    # a site on every other island: a terrace (raised beach / marine bench) on its flank
    "pad_min_area": 0.15e6,     # islands from this area (m^2) ...
    "pad_r": 155.0,             # ... get a flat terrace about this radius (m; lobed) ...
    "pad_along": 1.3,           #   (drawn out along the contours by this, narrower across them by
    "pad_across": 0.8,          #   this) ...
    "pad_r_min": 120.0,         #   (smaller where the island is too small, none under this) ...
    "pad_shore": 60.0,          # ... whose edge keeps this far from the water (m) ...
    "pad_shore_min": 25.0,      #   (down to this on narrow islands) ...
    "pad_ramp": 0.12,           # ... and stands no higher than a ramp this steep reaches from the shore ...
    "pad_tilt": 0.025,          # ... tilted seawards this much (m/m) ...
    "pad_blend": 130.0,         # ... a riser / ramp this wide (m) to the natural ground
    "pad_spread_h": 6.0,        # ... spreading over ground up to this much (m) above it (follows the contours)
    "pad_beach": 0.08,          # ... and towards the water no higher than this rise from the waterline (m/m)
    "pad_keep": 0.35,           # ... keeping this share of the ground's own relief on the bench ...
    "pad_slope": 0.075,         # ... if it then stays under this mean slope within 150 m (else less)
    "pad_z_min": 10.0,          # ... and stands at least this high (m) where the island is high enough
    "pad_ok": 0.06,             # islands with this mean slope within 150 m of a point are flat enough already
    "pad_open": 0.2,            # a terrace opens to the sea: water on at least this share of the ring round it
    "pad_ring_hi": 0.7,         #   ... and low ground leading to the water in at least 1 - this of the
                                #   directions (no bowl ringed by hills)
    "pad_apron_area": 0.25e6,   # islands from this area (m^2) too narrow for a site grow a flat apron ...
    "pad_apron_l": 210.0,       # ... this half-length along the shore (m) ...
    "pad_apron_w": 170.0,       # ... and half-width across it (m) ...
    "pad_apron_gap": 380.0,     # ... keeping this far (m) from other land
    # sea-level rise and infill
    "isl_channel_4m": 320.0,    # at 4 m every other island keeps at least this far (m) from the main one
    "isl_channel_min": 450.0,   # infill keeps this far (m) from the other islands (no bridge-short gaps)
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
    "volc_coast_irr": 0.045,    # the volcano's coast: irregular by this share of its radius (std)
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
    "volc_lobe": 0.12,          # lava-fan lobes of the lower flanks (share of the radius)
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
    "tombolo_len_max": 850.0,   # longest neck (m) ...
    "tombolo_islet_min": 0.25e6,  # ... to an islet of at least this area (m^2) ...
    "tombolo_elong_max": 2.4,   # ... not a long thin ridge (length / width) ...
    "tombolo_bow": 0.4,         # ... bowed this much (share of the old 10-20 %: no hooked arms)
    "tombolo_flare": 1.7,       # ... an isthmus flaring to this many times its neck where it meets the islands ...
    "tombolo_h": 3.0,           # ... its crest this high (m) ...
    "tombolo_dune_h": 1.2,      # ... with low dunes and beach ridges this high (m) ...
    "tombolo_isthmus_w": 210.0, # ... and this half-width at its neck (m): room for a town
    # texture of the plains (4 m)
    "beach_ridge_h": 0.35,      # beach ridges and swales near the shore: half-height (m) ...
    "beach_ridge_l": 160.0,     # ... and spacing (m)
    "plain_swell_h": 0.35,      # faint undulation inland (m)
    "land_pit_grad": 4.5e-3,    # closed hollows on land are filled with this slope towards their outlet (m/m)
    "land_pit_grad_hill": 0.06, # ... on steep ground rising this steeply from the outlet (no flat discs on hillsides)
    # beaches
    "beach_slope": 0.025,       # low shores rise at most this steeply from the waterline ...
    "beach_h": 6.0,             # ... where the land is lower than this (m)
    "beach_h0": 2.5,            # ... fully below this height, fading out up to beach_h (no step behind the beach)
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
    "isl_harbour_depth": 21.0,  # natural deep-water harbours (the volcano strait or a sheltered bay)
    "isl_harbour_r": 800.0,
    # karst islets (Phang Nga Bay) in the most sheltered bay
    "isl_karst": 1,             # 0: none
    "isl_karst_r": 1500.0,      # radius of the karst-islet zone (m)
    "isl_hong": 1,              # a limestone island ringed round a lagoon open to the sea (Koh Hong, El Nido) ...
    "isl_hong_p": 0.4,          # ... on this share of the maps (own random draw) ...
    "isl_hong_r_min": 110.0,    # ... lagoon radius (m)
    "isl_hong_r_max": 240.0,
    "isl_hong_h_min": 60.0,     # ... crest height (m)
    "isl_hong_h_max": 130.0,
    "isl_hong_gap_min": 50.0,   # ... width of its opening to the sea (m)
    "isl_hong_gap_max": 90.0,
    "isl_hong_channel": 320.0,  # ... it keeps this far (m) from other land ...
    "isl_hong_site": 360.0,     # ... its terrace at least this deep (m: a 300 m site clear of rock and water) ...
    "isl_hong_terrace": 420.0,  # ... and a sandy terrace up to this wide (m) on the side away from it (a site)
    # coral cays on reef platforms out in open water
    "isl_cays": 2,
    "isl_cay_d_min": 900.0,     # their distance from the nearest island (m)
    "isl_cay_d_max": 2600.0,
    "isl_warp": 70.0,           # hills and ridge sampled through a smooth displacement this big (m, std) at 4 m
    "isl_warp_fine": 18.0,      # ... plus a finer one this big (m, std; 160-600 m wavelengths)
    "soften_deg": 46.0,         # before the 55 deg slope cap: relief steeper than this scaled down
    "soften_sm": 140.0,         #   round its local mean over this (m) ...
    "soften_raise": 4.0,        #   ... hollows raised at most this (m) ...
    "soften_iter": 3,           #   ... this many times (fewer planar faces and knife crests)
    # biome layers
    "mtn_biome_h": 400.0,       # the interior (mountain) biome above about this height (feathered)
    "islet_max_h": 150.0,       # islands layer: only islets up to this height (the import scales heights under it)
}

ISLAND_PARAMS = MappingProxyType(_ISLAND_PARAMS)

# shared parameters the theme sets differently from the ria coast
_ISLAND_OVERRIDES: dict[str, float | int] = {
    "relief_k_mtn": 1.2,        # the spine: a little more than the ria coast's range (1.15)
    "slr_min": 5.0,             # always some drowned valley mouths
    "relief_k_hill": 1.4,       # hill country away from the ridge: raised a little less (foothills) ...
    "relief_k_near": 1.7,       # ... the ridge's flanks as on the ria coast ...
    "relief_near_lo": 0.15,     # ... (flanks: spine weight between these)
    "relief_near_hi": 0.55,
    "s_c_deg": 31.0,            # threshold hillslope (the ria coast: 33)
    "fill_relief": 0.0,         # no backfilled valley floors (they ponded into raised platforms with
                                #   scarps); the alluvial fill makes the plains and valley floors
    "biome_mtn_h": 380.0,       # interior biome on the spine and the volcano's upper cone
    "flow_random": 1.0,         # random flow routing in the coarse evolution: no N-S/E-W snapped valleys
    "face_cap": 1,              # the slope cap holds on every triangle face
    "crest_round_k": 0.5,       # rounded granite crests (stages.round_crests)
    # sea karst (landforms.karst_islands), Phang Nga style: a wide range of
    # sizes and heights, tall sheer stacks and pinnacle groups (flat-sided,
    # fluted, irregular in plan), looser clusters
    "karst_h_sigma": 0.75,
    "karst_r_min": 30.0,
    "karst_r_max": 300.0,
    "karst_isl_r_scale": 0.5,
    "karst_aspect_min": 1.5,
    "karst_aspect_max": 2.6,
    "karst_dome_p": 3.5,
    "karst_dome_q": 1.6,
    "karst_outline": 0.24,
    "karst_flute": 0.045,
    "karst_rough": 0.06,
    "karst_multi_r": 80.0,
    "karst_k_cluster": 0.7,
    "karst_isl_cluster_frac": 0.3,
    "karst_isl_density": 3.0,
    "karst_isl_h_scale": 0.85,
}

ISLAND_OVERRIDES = MappingProxyType(_ISLAND_OVERRIDES)
