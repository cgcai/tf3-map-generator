"""Generator parameters (SI units: m, yr). Override any of them on the
command line with --set key=value."""

# Landscape-evolution parameters (SI units: m, yr)
PARAMS = {
    # layout and uplift (paleo-landscape, before the sea-level rise)
    "paleo_sea": 0.12,     # share of the map that is sea before the rise
    "sea_strip": 900.0,    # open sea along the whole sea edge is at least ~this wide (m)
    "frac_low": 0.35,      # share of paleo land in lowland basins
    # provinces: centre `across` (0 = sea edge, 1 = far edge) and radii
    # across / along the coast, as fractions of the map side
    "mtn_across": 0.88, "mtn_ra": 0.24, "mtn_rl": 0.30,
    "karst_across": 0.45, "karst_ra": 0.15, "karst_rl": 0.19,
    "danxia_across": 0.62, "danxia_ra": 0.10, "danxia_rl": 0.13,
    "karst_isl_reach": 2500.0,  # karst islands up to this far offshore (m); tuning in landforms.KARST_DEFAULTS
    "basin_amp": 0.35,     # how strongly hill massifs/basins break up the inland trend
    "u_low": 1.0e-5,       # uplift (m/yr) of the lowland basins
    "u_hill": 2.0e-4,
    "u_mtn": 5.0e-3,       # added at the crest of the ranges
    "range_aniso": 3.2,    # ranges are this many times longer than wide
    "saddle_depth": 0.6,   # share of range uplift missing at saddles/passes
    "relief_k_hill": 1.7,  # height above the drainage network (A >= relief_a_ch) times this in the hills ...
    "relief_k_mtn": 1.15,  # ... and this in the range (the shipped maps: 1 km relief median 140-280 m)
    "relief_a_ch": 0.5e6,
    "mtn_warp": 60.0,      # displacement (m, std) bending D8-straight valleys in the range
    "danxia_cliff": 110.0, # height of the caprock cliffs (m)
    "danxia_blocks": 1,    # 1: blocky mesas split by joint gorges; 0: caprock transfer (v5-v8)
    "danxia_frac": 0.45,   # blocks: footprint threshold on the relative smoothed hill mass ...
    "danxia_noise": 0.18,  # ... perturbed by this much noise
    "danxia_joint_sp": 900.0,  # joint gorge spacing (m) ...
    "danxia_joint_wobble": 90.0,  # ... their wander (m) and the drift of the joint direction (rad)
    "danxia_joint_turn": 0.35,
    "danxia_gorge_w": 50.0,    # ... and width (m)
    "danxia_min_area": 0.06e6, # smallest block (m^2)
    "danxia_dome": 0.15,   # share of the hill relief kept on the block tops
    "danxia_dip": 0.85,    # share of a block's wall height lost down the dip (cuesta back slope)
    "danxia_low_keep": 0.35,   # share of the relief kept between blocks
    "danxia_top": 0.3,     # mesa-top relief kept, as a share of the hill relief
    "danxia_cap": 0.2,     # cap level above the local mean height, in local relief units
    "plateau_cliff_deg": 52.0,  # threshold slope of the red-bed cliffs
    "max_slope_deg": 55.0, # nothing steeper anywhere: the game projects terrain textures from above,
                           # so steep faces stretch (1/cos: 1.7x at 55 deg, 4x at 76 deg) ...
    "karst_max_slope_deg": 70.0,  # ... except karst towers (2/3 of the way back to the v9 walls)
    "face_cap": 0,         # 1: slope_cap also holds max_slope_deg on every triangle face (both diagonals
                           #    of each 2x2 cell); 0: per-direction clamp only, faces up to ~64 deg (v10-v12)
    # crest rounding (pipeline.round_crests; off while crest_round_k = 0): convex crests are lowered
    # towards a Gaussian-smoothed surface, rounding knife-edge ridges and pyramid peaks
    "crest_round_k": 0.0,  # share of the convexity removed per iteration (0 = off; ~0.5-0.8)
    "crest_round_m": 30.0, # smoothing scale (m, Gaussian sigma): ~ the radius of the rounded crest
    "crest_round_iter": 3, # iterations (rounding deepens and widens with each)
    "crest_round_min": 1.0,    # convexity (m above the smoothed surface) left alone: low knolls, swells
    "crest_round_h0": 5.0,     # no rounding below this height (m) ...
    "crest_round_h1": 30.0,    # ... full from this height
    "plain_grad": 1.5e-3,  # initial slope of the coastal plain (m/m)
    # landscape evolution
    "k": 2.0e-5,           # stream-power erodibility (1/yr for m = 0.5)
    "kd": 0.015,           # hillslope diffusivity (m^2/yr), plains and hills
    "kd_mtn": 0.008,       # ... and in the mountains
    "G": 0.6,              # deposition coefficient (0 = detachment-limited)
    "a_c": 0.0,            # channel-head drainage area (m^2); 0 = none
    "flow_random": 0.0,    # 0: D8 receivers in the coarse evolution (v3-v12); p > 0: each step draws every
                           #    cell's receiver among its downslope neighbours with probability ~ slope^p
                           #    (1: unbiased directions), so trunk valleys no longer lock onto grid rows
    "s_c_deg": 33.0,       # threshold hillslope angle
    "dt": 3.0e4,
    "steps": 120,
    "steps_pinned": 30,    # of which the last ones run after the sea-level rise
    # fine incision at 4 m (gullies and small valleys)
    "k_fine": 5.0e-4,
    "kd_fine": 0.008,
    "s_c_fine_deg": 42.0,
    "dt_fine": 3000.0,
    "steps_fine": 6,
    "G_fine": 0.0,         # no deposition at 4 m: on flats it piles up along straight D8 paths
    "gully_d0": 3.0,       # gullies cut at most d0 + d_slope * slope metres
    "gully_d_slope": 30.0, # below the coarse surface ...
    "gully_d_max": 20.0,   # ... and never more than this
    # sea-level rise and delta
    "slr_min": 2.0,        # the rise (m) is chosen to reach the --water sea share,
    "slr_max": 60.0,       # within these bounds
    "n_deltas": 1,         # rivers (largest first) that build a delta
    "delta_len": 3500.0,   # reach of the delta plain from the old mouth, through the water (m)
    "delta_depth": 25.0,   # only water shallower than this is filled
    "delta_z_front": 0.6,  # height of the delta plain at its seaward edge (m)
    "delta_room_max": 700.0,  # meander room across the delta (m)
    "ria_min_depth": 3.0,  # coarse sea cells are at least this deep before upsampling (m)
    # sea floor: shallow, silty coast (natural deep-water harbours are rare)
    "shelf_z0": 0.5,       # depth at the waterline (m)
    "shelf_near": 1.5, "shelf_near_len": 150.0,  # + near-shore deepening (m, m)
    "shelf_far": 18.0, "shelf_far_len": 2500.0,  # + offshore deepening (m, m)
    "shelf_rock": 4.0,     # extra inshore depth off rocky shores (m)
    "n_harbours": 2,       # natural deep-water harbours (sheltered rocky bays)
    "harbour_min_shelter": 0.45,
    "harbour_depth": 12.0, # their depth (m) ...
    "harbour_radius": 700.0,   # ... fading over this reach through the water (m)
    "harbour_shore_len": 80.0, # ... from the shore over this distance (m)
    "harbour_trough_w": 220.0, # their trough out to open water: width scale (m) ...
    "harbour_trough_widen": 0.15,  # ... growing by this per metre out
    # major rivers
    "n_rivers": 3,
    "river_a_min": 12e6,   # smallest mouth drainage area (m^2)
    "river_a_stop": 1.0e6, # main stem traced up to this drainage area
    "river_min_len": 5000.0,
    "river_sep": 2500.0,   # minimum distance between mouths (m)
    "river_wet_frac": 0.6, # share of the main stem that holds water ...
    "river_wet_max": 10000.0,  # ... up to this length (m)
    "river_pin_extra": 1500.0, # graded (pinned) reach beyond the wet reach
    "fp_mouth": 1.2,       # floodplain height at the mouth (m)
    "fp_grad": 0.4e-3,     # floodplain gradient along the wet reach (m/m) ...
    "fp_rise": 9.0,        # ... plus a concave-up rise of this much (m) by its head: higher banks upstream
    "fp_w": 45.0,          # floodplain half-width = fp_w * sqrt(A km^2) (m)
    "fp_w_min": 60.0,
    "fp_w_max": 400.0,
    "river_smooth": 40.0,  # centreline smoothing (m)
    "river_w_min": 24.0,   # regime width (m) ...
    "river_w_coef": 10.0,  # ... = max(min, coef * sqrt(A km^2)), narrowing to river_head_w
    "river_head_w": 0.5,   #     of it over the top river_head_frac of the wet reach,
    "river_head_frac": 0.25,
    "estuary_k": 1.5,      # plus an estuary funnel: estuary_k * the mouth's regime width,
    "estuary_len": 1200.0, #     converging upstream over max(estuary_len, estuary_frac * wet reach)
    "estuary_frac": 0.3,
    "river_w_noise": 0.1,  # irregularity of the width
    "river_depth": 8.0,    # natural bed depth below 0 m at the mouth (m) ...
    "river_depth_head": 3.0,  # ... shallowing to this at the head of the wet reach
    "river_bank_slope_lo": 0.4,  # bank slope at the water line on the delta ...
    "river_bank_slope_hi": 1.0,  # ... steepening to this at the head (rock above ~0.55 in game)
    "river_bend_asym": 0.7,      # cut banks steeper / point bars gentler by up to exp(this)
    "river_head_point": 300.0,   # the river narrows to a point over this much before the water ends (m)
    "river_break_gap": 200.0,    # near the mouth a channel this close to the sea breaks through (m)
    "funnel_w_max": 90.0,        # mouth funnel closing uses at most this width (m)
    # alluvial valley floors
    "fill_a_min": 0.2e6,   # channels draining at least this are backfilled
    "fill_d": 4.0,         # fill depth (m) at 1 km^2 ...
    "fill_exp": 0.4,       # ... growing as A^fill_exp
    "fill_max": 14.0,
    "fill_blend": 0.7,     # footslope blend height, in fill depths
    "fill_relief": 0.4,    # fill at most this share of the local valley depth
    "fill_relax": 60,      # smoothing iterations on the filled floors
    "fill_grad_lo": 0.02,  # valley floors are filled where the channel is gentler than this ...
    "fill_grad_hi": 0.06,  # ... fading out by this gradient (steep valleys stay V-shaped)
    # biome masks (tropical: 0 ocean, 1 coast, 2 lowland, 3 hills, 4 ranges)
    "biome_coast_h": 6.0,  # coast biome: land below this height (m) ...
    "biome_coast_d": 1200.0,  # ... within this distance of the sea (m)
    "biome_low_h": 25.0,   # lowland biome below this height, or flat floors up to 2.5x it
    "biome_mtn_h": 450.0,  # interior/mountain biome above this height
    "biome_rock_h": 700.0, # bare rock layer above this height
}
