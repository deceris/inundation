# Flood-propagation benchmark (EA Test 4)

Flood-front celerity benchmark — UK Environment Agency "Benchmarking of 2D
Hydraulic Modelling Packages" **Test 4, speed of flood propagation over an
extended floodplain**, run from the published May-2010 dataset. Harness:
[flood_propagation.py](flood_propagation.py). Effort:
[docs/implementation/18-flood-propagation/](../../../docs/implementation/18-flood-propagation/).

## What it validates

A dry, horizontal 1000 m × 2000 m plain is flooded through a 20 m breach in
the middle of its western wall. The published objective is the **celerity of
the advancing front** plus the transient depths and velocities at its leading
edge — pure wetting/drying front tracking, with no topography to hide behind
and no shock to capture.

Unlike the other EA cases this one carries a genuine reference. The inflow
sits on a closed wall, so reflection makes the half-plane problem identical
to a full-plane axisymmetric one at twice the discharge, and the published
gauges are laid out for exactly that: points 1–5 on the axis at radii
50–400 m, and point 6 at 424.26 m on the 45° diagonal, which makes it a
grid-orientation isotropy probe. `bench/common.solve_radial_inflow` solves
that 1-D problem on a fine grid with the same friction law and reports depth,
speed and first-wetting time per radius.

## Dataset

`benchmark_assets/Test4 dataset 2010` (tracked in the repo; seven required EA Test 2/3/4 input files are committed,
`--dataset-dir` to override):

| File              | Use                                     |
| ----------------- | --------------------------------------- |
| `Test4BC.csv`     | inflow hydrograph, minutes vs cumecs    |
| `Test4output.csv` | 6 output points                         |

There is deliberately **no DEM** — the spec fixes the ground at elevation 0
throughout, so the flat bed is exact rather than an approximation, and this
case carries no well-balancedness exposure.

## Setup

| Parameter            | Default                | Meaning                                  |
| -------------------- | ---------------------- | ---------------------------------------- |
| Domain               | 1000 m (E–W) × 2000 m  | closed (reflective) walls, bed z = 0     |
| Grid                 | 200 × 400              | `--nx` / `--ny` (dx = 5 m, spec value)   |
| Manning `n`          | 0.05                   | spec value, uniform                      |
| Inflow               | 20 m line at (0, 1000) | peak 20 m³/s, ~5 h base, 285 000 m³      |
| Initial condition    | dry bed                | spec                                     |
| `t_end`              | 18 000 s (5 h)         | `--t-end`                                |
| Probe time           | 7 200 s (2 h)          | `--probe-time`, profile comparison       |
| `dt_max` / `dt_init` | 2.0 s / 1e-2 s         | timestep bounds                          |

The published inflow is a boundary condition. The solver has open boundaries
(efforts 21 and 29), but this harness injects the inflow by choice as four
equal-split volume sources on the first cell column along the published line,
which keeps every wall closed and the volume budget exact. The hydrograph is applied as 60 s
piecewise-constant phases sampled at midpoints, which integrates the
published piecewise-linear curve exactly (every breakpoint is a whole minute)
and keeps the default backend on its GPU-resident path. It ends exactly at
`t_end`, so there is no settle tail — the run finishes on the recession limb.

### Two runs per backend

- **Scored run** to 5 h, snapshots every 60 s → mass balance, front-arrival
  times at the six gauges, determinism.
- **Untimed probe run** to `--probe-time` → its final state carries `h`, `hu`
  and `hv`, giving depth *and velocity* against the reference. The scored run
  keeps depth snapshots only, so velocity needs its own run. It also counts the
  mass the positivity clamp adds (`probe_clamp_mass_m3`, report-only; 0 so far)
  beside its final-minus-injected volume (`probe_volume_drift_m3`).

### Validity window

The reference describes an unbounded plain. Every nearest wall is 1000 m from
the source and the front reaches them at ~189 min, so profile comparisons
must stay earlier than that; the harness refuses a `--probe-time` past
180 min. The 5 h run is still scored, on invariants and arrivals.

## Checks

The rule is in
[docs/implementation/72-checks-and-explanations/](../../../docs/implementation/72-checks-and-explanations/plan.md):
every comparison with a reference is a check that passes or fails, and the health checks
decide the verdict in every run. `case_checks` builds the list from the run's numbers.

| Check                        | Limit     | Basis                                            |
| ---------------------------- | --------- | ------------------------------------------------ |
| every depth finite           | yes       | health                                           |
| smallest depth               | ≥ 0       | health                                           |
| volume balance, 5 h run      | 1e-6      | closed, dry start; see below                     |
| volume balance, probe run    | 1e-6      | the same limit on the run the profiles come from |
| positivity clamp, probe run  | 0 m³      | the clamp may create no water (effort 19)        |
| repeats reproduce            | 1e-4      | plan of effort 18; only with `--repeats` ≥ 2     |
| every point wetted           | yes       | the reference wets all six within 65 min         |
| arrival time, worst point    | 0.10      | front celerity at the six points: the headline   |
| depth profile L1             | 0.05      | at the probe time, points 2–6                    |
| speed profile L1             | 0.05      | at the probe time, points 2–6                    |
| diagonal point beyond axis   | 0.02 m    | plan of effort 18                                |

The arrival, depth and speed limits are the harness's own since effort 18 (its plan
allowed 0.15, 0.10 and 0.25); they come from no outside reference. The reference is the
axisymmetric solve described above.

Point 1 (r = 50 m) is excluded from the profile norms — it sits only five
source-radii out, where the line-vs-disc idealisation of the inflow still
shows — but is still checked on arrival time. The reference's own arrival times
carry ~1.5 % discretisation error at dr = 1 m, and snapshots resolve 60 s;
the arrival limit leaves room for both.

The volume limit was 1e-3 until effort 72, a value set for the drift before the
compensated update of effort 24 (2.6e-4 then, 2.1e-8 to 2.3e-8 since). It is now the
1e-6 that EA Test 1 holds its balance to. How the residual behaved under refinement and
stopping time before that update is in
[19-grid-convergence/results.md](../../../docs/implementation/19-grid-convergence/results.md).

## Backends

Default backend is `gpu_resident_batch`. Other retained Vulkan implementations
are selectable with `--backends`. Velocity scoring uses momentum downloads.

## Running

```sh
# In the dev container:
just benchmark-propagation --repeats 3 --warmup 1 --gif

# On the macOS host (unsandboxed, patched kp in .venv):
.venv/bin/python -m inundation.bench.flood_propagation --repeats 3 --warmup 1 --gif

# Explicit backend matrix:
just benchmark-propagation --backends gpu_resident_batch,fixed_dt_batch_barrier
```

`--repeats >= 2` enables the determinism check; `--warmup` runs are excluded
from timing. The animation comes from a single _untimed_ extra run, so perf
numbers stay clean, and its frames are resampled onto uniform simulated time
(the solver snapshots every phase boundary, so the 60 s hydrograph phases
would otherwise dominate the frame list).

### Key flags

- `--backends` — CSV of solver impls (see above).
- `--dataset-dir` — published dataset location.
- `--nx` / `--ny` — grid resolution.
- `--t-end` / `--dt-max` / `--cfl-interval` — run length and timestep controls.
- `--probe-time` — when depth/speed profiles are compared with the reference.
- `--gif` — top-down 2D depth-heatmap animation.
- `--gif-backend` / `--gif-frames` — animation controls.
- `--scheme` — `fv1_heun` (default), `muscl_heun` or `muscl_hancock` (the last two on `gpu_resident_batch` only); `--schemes` takes a CSV of them and runs each. A MUSCL run is its own case (`<case>-muscl_heun`); its plots carry `-muscl_heun`.

## Artifacts

Written under `.tmp/flood-propagation-bench/`:

- `plain-<nx>x<ny>.parquet` — flat-bed mesh.
- `summary.json` — the check list and verdict (`checks`, `passed`), the limits, per-gauge arrivals/depths/speeds against the
  reference, correctness + perf metrics.
- `propagation-<backend>-2d.gif` — top-down depth heatmap of the advance.

## Measured result

See
[results.md](../../../docs/implementation/18-flood-propagation/results.md).
