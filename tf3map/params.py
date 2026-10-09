"""Generator parameters (SI units: m, yr). Override any of them on the
command line with --set key=value."""

# Landscape-evolution parameters (SI units: m, yr)
PARAMS = {
    # layout and uplift (paleo-landscape, before the sea-level rise)
    "paleo_sea": 0.12,     # share of the map that is sea before the rise
    "sea_strip": 900.0,    # open sea along the whole sea edge is at least ~this wide (m)
    "frac_low": 0.35,      # share of paleo land in lowland basins
    "frac_mtn": 0.10,      # share of paleo land in the ranges
    "basin_amp": 0.35,     # how strongly hill massifs/basins break up the inland trend
    "u_low": 1.0e-5,       # uplift (m/yr) of the lowland basins
    "u_hill": 6.0e-5,
    "u_mtn": 3.0e-3,       # added at the crest of the ranges
    "plain_grad": 1.5e-3,  # initial slope of the coastal plain (m/m)
    # landscape evolution
    "k": 2.0e-5,           # stream-power erodibility (1/yr for m = 0.5)
    "kd": 0.015,           # hillslope diffusivity (m^2/yr), plains and hills
    "kd_mtn": 0.008,       # ... and in the mountains
    "G": 0.6,              # deposition coefficient (0 = detachment-limited)
    "a_c": 0.0,            # channel-head drainage area (m^2); 0 = none
    "s_c_deg": 33.0,       # threshold hillslope angle
    "dt": 3.0e4,
    "steps": 120,
    "steps_pinned": 30,    # of which the last ones run after the sea-level rise
    # fine incision at 4 m (gullies and small valleys)
    "k_fine": 5.0e-4,
    "kd_fine": 0.008,
    "s_c_fine_deg": 38.0,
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
    "fp_grad": 0.4e-3,     # floodplain gradient along the wet reach (m/m)
    "fp_w": 30.0,          # floodplain half-width = fp_w * sqrt(A km^2) (m)
    "fp_w_min": 48.0,
    "fp_w_max": 260.0,
    "river_smooth": 40.0,  # centreline smoothing (m)
    "river_w_min": 16.0,   # water width (m) ...
    "river_w_coef": 5.0,   # ... = max(min, coef * sqrt(A km^2)) + estuary
    "estuary_w": 110.0,
    "estuary_len": 1200.0,
    "river_depth": 4.0,    # natural bed depth below 0 m at the mouth (m) ...
    "river_depth_head": 1.5,  # ... shallowing to this at the head of the wet reach
    "river_bank_w": 14.0,  # bank slope width (m)
    # alluvial valley floors
    "fill_a_min": 0.2e6,   # channels draining at least this are backfilled
    "fill_d": 4.0,         # fill depth (m) at 1 km^2 ...
    "fill_exp": 0.4,       # ... growing as A^fill_exp
    "fill_max": 14.0,
    "fill_blend": 0.7,     # footslope blend height, in fill depths
    "fill_relief": 0.4,    # fill at most this share of the local valley depth
    "fill_relax": 60,      # smoothing iterations on the filled floors
}
