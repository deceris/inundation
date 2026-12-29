# Rain against the kinematic wave

Analytical rain-runoff cases. Harness: [rain_runoff.py](rain_runoff.py). Effort:
[docs/implementation/56-rain-analytical/](../../docs/implementation/56-rain-analytical/).
The SWASHES MacDonald channels with rain are in [swashes.py](swashes.py).

## What it validates

Uniform rain on a dry slope with Manning friction, scored on the outlet hydrograph (the
volume through the open edge between snapshots):

- Kinematic plane: a 100 m strip, n 0.03, wall at the top, normal-depth or free outlet at
  the foot. Rain for 3 t_c, recession for 3 t_c, against the closed-form rising
  hydrograph (Woolhiser and Liggett 1967) and recession (Morris and Woolhiser 1980).
- Tilted V-catchment (Di Giammarco et al. 1996): two 800 m × 1000 m hillslopes and a 20 m
  channel under 10.8 mm/h for 90 min, against the kinematic planes feeding a kinematic
  channel, and shown in the published spread of seven models (Maxwell et al. 2014).

Both schemes (first order and MUSCL) run every case.

## Cases

| Case | S0 | i [mm/h] | dx [m] | S0·dx/H0 | Against the kinematic wave |
| --- | --- | --- | --- | --- | --- |
| `plane_s1_i50` | 0.01 | 50 | 0.25 | 0.27 | checked; in the standard run |
| `plane_s1_i100` | 0.01 | 100 | 0.25 | 0.18 | checked; in the standard run |
| `plane_s1_i200` | 0.01 | 200 | 0.25 | 0.12 | checked; in the standard run |
| `plane_s5_i100` | 0.05 | 100 | 0.25 | 1.43 | checked; fails, first order explained |
| `plane_s1_i50_dx1` | 0.01 | 50 | 1 | 1.07 | checked; fails, explained |
| `plane_s1_i100_dx1` | 0.01 | 100 | 1 | 0.70 | checked; fails, explained |
| `plane_s1_i200_dx1` | 0.01 | 200 | 1 | 0.46 | checked; fails, first order explained |
| `plane_s5_i100_dx1` | 0.05 | 100 | 1 | 5.70 | checked; fails, explained |
| `plane_s1_i100_free` | 0.01 | 100 | 1 | 0.70 | context (free outlet) |
| `plane_s02_i200` | 0.002 | 200 | 1 | 0.06 | context (near k F0² = 5) |
| `v_catchment_dx20`, `v_catchment_dx10` | 0.05 / 0.02 | 10.8 | 20, 10 | | checked |

The standard validation run takes the three planes at 0.25 m (decided 2026-12-22). At 1 m
the plane is limited by the bed: the cell-centred bed drops S0·dx per cell, and where
that drop nears the film depth H0 the hydrostatic reconstruction turns each face into an
overfall. The 1 m planes and the steep plane are judged on the same limits; a check that
fails there for that limit carries its explanation and still fails.

## Checks

The rule is in
[docs/implementation/72-checks-and-explanations/](../../docs/implementation/72-checks-and-explanations/plan.md):
every comparison with a reference is a check that passes or fails. The limits are the
ones fixed before the first run in the plan of effort 56; none was changed.

Every run: every depth finite, no negative depth, mass balance within 5e-4 of the rain
volume, and identical repeats when `--repeats` is 2 or more.

Every plane: the outflow over the last interval of rain within 0.01 of i L.

Planes the closed form can judge: hydrograph L1 over the rain volume 0.05; rising t50
error over t_c 0.05; recession t50 relative error 0.10. On the steep plane and at 1 m
cells, the 17 checks effort 56 recorded as failing for the bed step carry that
explanation (`BED_STEP_RECORDED` in the harness) with the value each has on the merged
code (full run of 2026-12-28); a value that moves is reported as moved, a check that now
passes as a stale explanation. Eight more second-order checks fail there on the merged
code that passed in effort 56: since commit `64d9f40` second order falls back to first
order where the water is shallower than the bed drop to the next cell. No document under
`docs/` records a cause for those eight, so they fail without an explanation.

V-catchment against the kinematic reference: hydrograph L1 0.10, outflow at the end of
rain within 5 %. Both orders are inside both on the merged code (the second-order surges
effort 56 describes are gone since the same commit).

Context, shown without a verdict, with the reason in the harness:

- `plane_s1_i100_free`: the kinematic wave has no downstream condition, and the run shows
  what a zero-gradient outlet changes.
- `plane_s02_i200`: at k F0² = 5.7 the kinematic wave is itself near its limit of
  validity.
- The V-catchment in the spread of the seven models of Maxwell et al. (2014): the outlet
  discharge every 5 min (Figure 6, p. 1542) and the peak against 4.800 to 4.866 m³/s
  (Table 4, p. 1541). Those models solve the kinematic or diffusive wave and differ from
  each other by a factor of three on the rising limb. The spread is read from the paper
  into [data/v_catchment_maxwell2014.csv](data/v_catchment_maxwell2014.csv); its header
  says how and with what reading uncertainty. Each run's count inside is in its row
  (`maxwell2014_inside` of `maxwell2014_bands`).

These three keep their health checks, and the two planes the equilibrium outflow.

## Running

```sh
just benchmark-rain --output-dir .tmp/rain-bench
# one case, one order
just benchmark-rain --cases plane_s1_i100 --schemes fv1_heun
```

Diagnostics: `--refine N` multiplies every plane's cells along the slope; `--dry-tol`
overrides the dry tolerance. Outputs: `summary.json` (the check list under `checks`, the
verdict under `passed`) and one hydrograph plot per case in `--output-dir`. The exit code
is 1 when any check fails, explained or not; a full run therefore exits 1 today, and the
standard run of the three 0.25 m planes exits 0.
