"""Generator parameters (SI units: m, yr). Override any of them on the
command line with --set key=value."""

# Landscape-evolution parameters (SI units: m, yr)
PARAMS = {
    # layout and uplift
    "frac_hill": 0.40,     # share of land in the hill zone
    "frac_mtn": 0.16,      # share of land in the mountain zone
    "u_plain": 1.0e-5,     # uplift (m/yr) of the coastal lowland
    "u_hill": 8.0e-5,
    "u_mtn": 3.0e-3,       # added at the crest of the mountain belts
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
    "steps_pinned": 40,    # of which the last ones run with graded rivers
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
    "river_depth": 3.0,    # bed below 0 m at the mouth (m)
    "river_bank_w": 14.0,  # bank slope width (m)
    # alluvial valley floors
    "fill_a_min": 0.2e6,   # channels draining at least this are backfilled
    "fill_d": 4.0,         # fill depth (m) at 1 km^2 ...
    "fill_exp": 0.4,       # ... growing as A^fill_exp
    "fill_max": 14.0,
    "fill_blend": 1.5,     # footslope blend height, in fill depths
}
