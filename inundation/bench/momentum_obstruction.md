# Momentum-obstruction benchmark (EA Test 3)

Momentum-conservation correctness benchmark — UK Environment Agency
"Benchmarking of 2D Hydraulic Modelling Packages" **Test 3, momentum
conservation over a small obstruction**. Harness:
[momentum_obstruction.py](momentum_obstruction.py). Effort:
[docs/implementation/16-momentum-obstruction/](../../../docs/implementation/16-momentum-obstruction/).

## What it validates

Whether the solver preserves the shallow-water **momentum (inertia) terms**
during a fast transient — the physics a diffusive-wave or over-dissipative
scheme drops. The case runs the **published May-2010 dataset**
(`benchmark_assets/Test3 dataset 2010`, tracked in the repo): the georeferenced ASCII DEM
(`test3DEM.asc`, prismatic 1:200 slope with two depressions separated by an
obstruction) and the upstream inflow hydrograph (`Test3BC.csv`, 65.5 m³/s
plateau, 1310 m³ total). The flood wave travels down the slope and arrives
at the first depression as a fast bore. By design the inflow volume is
*just sufficient* to fill the first depression to the obstruction crest —
an inertia-free model (which moves water strictly down surface gradients)
at best fills it and stops, so any pond past the obstruction is an
unambiguous momentum signature.

### Adaptation

The published inflow is an upstream *boundary* condition. The solver has
open boundaries (efforts 21 and 29), but this harness injects the hydrograph
by choice as a line of
near-boundary **volume sources** hugging the x = 0 wall (1 s
piecewise-constant phases, volume-exact). Volume sources carry no momentum
vector — the wave acquires all momentum on the slope descent, exactly as in
the published setup — and all other boundaries are closed per the spec
(this solver's walls are reflective). An earlier synthetic variant that
injected a surge directly into a bowl beside the sill was retired: it did
not discriminate momentum. See the
[effort plan](../../../docs/implementation/16-momentum-obstruction/plan.md)
and [decisions.md](../../../docs/planning/decisions.md).

No closed form exists (model-_intercomparison_ benchmark), so the checks are
invariants of the setup and the envelope of the published packages, not an error norm.

## Setup

| Parameter            | Default                          | Meaning                       |
| -------------------- | -------------------------------- | ----------------------------- |
| Domain               | 300 m × 100 m (per spec)         | closed (reflective) boundary  |
| Grid                 | 150 × 50                         | `--nx` / `--ny` (dx = 2 m, native DEM) |
| Bed                  | `test3DEM.asc` (prismatic; troughs 9.75 at x = 150/250, crest ~10.0 at x ≈ 200) | `--dataset-dir` |
| Inflow               | `Test3BC.csv`: 0→65.5 m³/s (5–15 s), hold to 25 s, back to 0 by 35 s; 1310 m³ | near-boundary volume sources |
| Point 1              | gauge (150, 50) per spec         | first depression              |
| Obstruction          | crest ≈ 10.0 between the gauges  | barrier to cross              |
| Point 2              | gauge (250, 50) per spec         | momentum target               |
| Manning `n`          | 0.01 uniform (per spec)          | roughness                     |
| `t_end`              | 900 s per spec (float32-exact)   | `--t-end` (inflow + settle)   |
| `dt_max` / `dt_init` | 2.0 s / 1e-2 s                   | timestep bounds               |
| `cfl_interval`       | 10                               | steps per CFL recompute       |

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark;
a known failure carries its written explanation in the harness and still fails
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
The checks are built in `run_checks`, for every backend and order that is run.

The timed run:

| Check                             | Limit          | Basis                                            |
| --------------------------------- | -------------- | ------------------------------------------------ |
| volume balance                    | 5e-5           | final volume vs injected hydrograph volume       |
| depth finite, not negative        | -1e-6 m        | round-off of the wetting and drying clamp        |
| depth at Point 1 at the end       | ≥ 0.05 m       | first depression retains a settled pond          |
| higher pond surface minus crest   | ≤ -0.005 m     | both pond surfaces below the crest (disconnected)|
| depth at Point 2 at the end       | ≥ 0.02 m       | momentum signature: second depression ponded     |
| difference between repeat runs    | 2e-3           | only with `--repeats` ≥ 2; one run is "not checked" |

Mass balance is the anchor (closed walls + volume-conserving
sources). Every backend is paired with an untimed **still-water control**:
the inflow volume placed at rest in the first depression, filled to the
crest (the deepest lake inertia-free transport could build — the dataset
sizes the inflow to the depression's capacity by design, so Point 1's
settled surface ends only ~9 mm below the crest and the disconnection
margin is accordingly 5 mm). Only if the
control leaves Point 2 dry can inflow-run ponding be attributed to
momentum, so the control carries its own checks: Point 2 no deeper than 0.005 m, its
volume balance against the volume it started with, depth finite and not negative.
Since the well-balance fix of effort 17 the control leaves Point 2
exactly dry.
Dryness of the obstruction is asserted via **water-surface elevation**
(both ponds below the crest), not the crest cell's raw depth: at dx = 2 m
the crest gauge retains a thin residual film — an inherent SWE
wetting/drying artifact. The default `gpu_resident_batch` repeats
bit-identically; the repeat check is a tolerance so that the atomic
fallback can also be scored (see the determinism note in [dambreak.md](dambreak.md)).

The series run: after the timed runs, one untimed run at the spec's 2 s output with
momentum snapshots gives the level at both points and the speed at Point 1 (depth of at
least 0.01 m), written to `test3-series-<backend>.csv`. `Test3envelope.csv` holds the
spread of the full shallow-water packages read from Figure 4.8: arrival, peak level, level
at 600 s at both points and peak speed at Point 1, and HEC-RAS 5.0.4 from RD-51. Each of
its 7 values is a check: the run must lie inside the band widened by the reading
uncertainty. The series run also carries its own volume balance and depth checks.

The envelope file's header names the figure, the page, the packages in the band and any
left out, with the report's reason. The bands were fixed on 2026-12-22, before the first
run with them. Bands and readings:
[57-ea-envelopes](../../docs/implementation/57-ea-envelopes/plan.md).

### Known failure

At first order the peak level at Point 2 is 9.797 m against 9.805 to 9.836 m ± 0.003 m:
0.005 m under the band, so the check fails and the benchmark fails. Less water crosses the
crest at first order (0.047 m at Point 2 against 0.058 m with the second-order scheme,
which is inside the band at 9.808 m); why is not investigated. The explanation is written
at the check (`LOW_POND_BEHIND_THE_OBSTRUCTION`) and the report shows it beside the
failure, and says so when the value moves by more than 1 mm.

`summary.json` holds the check list under `checks` and the overall verdict under `passed`.

## Backends

Default backend is `gpu_resident_batch`. Available Vulkan implementations are
`fixed_dt_batch_barrier` and `gpu_resident_batch`. The release
is a pure initial condition, so every backend stays on its GPU-resident path.

## Running

```sh
# In the dev container:
just benchmark-obstruction --repeats 3 --warmup 1 --gif

# On the macOS host (unsandboxed, patched kp in .venv):
.venv/bin/python -m inundation.bench.momentum_obstruction --repeats 3 --warmup 1 --gif

# Explicit backend matrix:
just benchmark-obstruction --backends gpu_resident_batch,fixed_dt_batch_barrier
```

`--repeats >= 2` enables the determinism check; `--warmup` runs are excluded
from timing. The animation comes from a single _untimed_ extra run, so perf
numbers stay clean. Frames are resampled onto uniform simulated time before
rendering: the solver emits a snapshot at every phase boundary, so the
one-second hydrograph phases would otherwise crowd the start of the run and
make playback lurch when the inflow stops.

### Key flags

- `--backends` — CSV of solver impls (see above).
- `--nx` / `--ny` — grid resolution.
- `--dt-max` / `--cfl-interval` — timestep controls.
- `--dataset-dir` / `--t-end` — dataset location and end time.
- `--output-interval-s` — snapshot cadence for timed runs (default: one final
  snapshot).
- `--gif` — top-down 2D terrain + depth-heatmap animation.
- `--gif-backend` / `--gif-frames` — animation controls.
- `--scheme` — `fv1_heun` (default), `muscl_heun` or `muscl_hancock` (the last two on `gpu_resident_batch` only); `--schemes` takes a CSV of them and runs each. A MUSCL run is its own case (`<case>-muscl_heun`); its envelope rows and plots carry `-muscl_heun`.

With `--gif` a longitudinal **side-view** profile animation is emitted
alongside the top-down heatmap (same untimed run).

## Artifacts

Written under `.tmp/momentum-obstruction-bench/`:

- `obstruction-v2-<nx>x<ny>.parquet` — generated mesh.
- `summary.json` — the check list, per-point levels/WSE and the performance numbers.
- `obstruction-<backend>-2d.gif` — top-down terrain + depth heatmap of the
  surge overtopping the obstruction.
- `obstruction-<backend>-side.gif` — longitudinal side view (bed +
  water-surface profile) of the surge overtopping the obstruction.

## Measured result (MoltenVK, `gpu_resident_batch`)

See
[results.md](../../../docs/implementation/16-momentum-obstruction/results.md).
