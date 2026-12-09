# Parallel Open-Boundary Tally — Results

**Status: done.** The change in [plan.md](plan.md), measured on MoltenVK on the local
M1 Max, 2026-12-08: the code at `8b82777` ("before") against the same commit with this
change ("after"), each run from a frozen copy of its tree, one after the other. That
base carried the two-way basin coupling of effort 33, which `main` does not; the change
was then moved onto `main` and checked there again ([On `main`](#on-main)).

## Speed

A step on the two Szczecin meshes, with rain on every cell, the model edge open, culvert
links and infiltration:

| Mesh | Open edges | Before | After | Whole run |
| --- | --- | --- | --- | --- |
| Derdowskiego 2 m, 227 742 cells | 5 764 + 72 | 8.19 ms/step | 1.55 ms/step | 531.6 → 100.6 s (5.29×) |
| Catchment, 809 887 cells | 11 621 | 18.37 ms/step | 3.84 ms/step | 716.6 → 149.7 s (4.79×) |

The whole-run figures are the 30 min physics runs below: the same 64 913 and 39 014
steps before and after.

### Per pass, `INUNDATION_GPU_TIMESTAMPS=1`

GPU time per step, averaged over the full step graphs after 5 warm-up graphs (49 graphs
of 133 steps on 0.23 M, 32 on 0.81 M); "barriers" is the sum of the pipeline barriers
between the passes. Before: the debug mode on the old tally kernel, 6 min of 37.1 mm/h
(log `~/.cache/deceris/starkregen/szczecin-derdowskiego/timing/time_passes.log`). After:
6 min of 90 mm/h (`after_chain.log`). Both rain on every cell, so every block is active
from the first step.

| Pass | 0.23 M before | 0.23 M after | 0.81 M before | 0.81 M after |
| --- | --- | --- | --- | --- |
| Open tally (both stages) | 6.762 | 0.104 | 14.671 | 0.113 |
| Flux (both stages) | 0.165 | 0.173 | 0.873 | 1.036 |
| Update (both stages) | 0.716 | 0.750 | 1.441 | 1.824 |
| Source | 0.045 | 0.057 | 0.292 | 0.364 |
| Infiltration | 0.017 | 0.017 | 0.032 | 0.034 |
| Links (3 passes) | 0.050 | 0.050 | 0.057 | 0.064 |
| Block dilate | 0.014 | 0.015 | 0.021 | 0.020 |
| Step control | 0.013 | 0.015 | 0.022 | 0.021 |
| Barriers | 0.352 | 0.356 | 0.362 | 0.406 |
| **Step (ms)** | **8.135** | **1.537** | **17.770** | **3.883** |

- The tally is 1 % to 3 % of the step instead of 83 %. A step is now led by the two
  update passes (49 % on 0.23 M, 47 % on 0.81 M), then the flux.
- The other passes are within 0 % to 27 % of their before figures, all larger after.
  These are separate runs with different rain and water on the ground, and each run's
  ns-per-tick scale is calibrated from its own wall time; the larger flux and update on
  0.81 M are not explained by this change, which does not touch those kernels.
- The flag costs about 1 % of the step: 8.03 against 8.13 ms/step with it off and on
  (before), `h_final` bit-identical.

## Physics: before against after

`h`, `hu`, `hv` at every snapshot, compared bit for bit, with the flag off. 30 min of
90 mm/h on every cell, snapshots every 5 min, full float32 state:

- 0.23 M: Bukowa inflow (900 m³), three culvert links, infiltration on 67 484 cells.
- 0.81 M: the catchment, edge open, base links, infiltration.

| | 0.23 M | 0.81 M |
| --- | --- | --- |
| `h`, `hu`, `hv` (7 snapshots) | bit-identical | bit-identical |
| `h_final` | bit-identical | bit-identical |
| Link volumes | bit-identical | bit-identical |
| Infiltrated, stored | identical (1 984.562269, 40 023.591158 m³) | identical (93 061.481993, 974 842.124595 m³) |
| Steps | 64 913 both | 39 014 both |
| Edge outflow | 5 998.211455 → 5 998.211477 m³ | 52 947.281475 → 52 947.281775 m³ |
| Largest stretch difference | 2.3e-5 m³, 3.8e-9 relative | 3.0e-4 m³, 5.7e-9 relative |

The stretch volumes change in the ninth digit: the old kernel added every edge of a
stretch into one compensated float32 pair, the new one keeps a pair per edge and adds
them in float64 on the host. Neither is exact; the new sum adds fewer terms per float32
pair.

**Does the tally feed back?** Not in a single-mesh run: no physics kernel binds the
tally buffer, it is bookkeeping read for the volume balance and the stretch volumes, as
the bit-identical state above shows, and nothing on `main` reads them back. In a
coupled run (`inundation/coupling.py`, effort 33, not on `main`) the volumes are what one
basin passes to the other at each exchange, so there a difference in their ninth digit
can reach the state. In that base's coupled gate cases (`basin_exchange`) every gated
metric came out identical before and after; only
`backwater`'s balance moved, 2.9926e-11 → 2.9932e-11.

## Gate suite

`inundation.bench.report --skip-unit-tests`, first order and the MUSCL cases of
`disconnected_water_body`, `valley_flooding` and `dambreak_building`. Before: all suites
pass except `dambreak_building` (FAIL) and `swashes` (ERROR). After: the same.

- `dambreak_building`: 6A first order fails as it did in
  [effort 40](../40-dambreak-building/results.md); 6A MUSCL, 6B first order and 6B MUSCL
  pass. Every metric identical before and after.
- `swashes`: the SWASHES binary is not installed in this environment (the error since
  2026-12-03), so it stops in 0.2 s without a solver run, before and after.
- Of the 55 cases, 35 have every metric identical, 14 differ only in the wall time
  they report (`basin_exchange`, `open_boundary`), and 6 in a balance:

| Suite, case | Changed metric before → after |
| --- | --- |
| `disconnected_water_body` first order | balance 1.88926e-9 → 1.88899e-9 |
| `disconnected_water_body` MUSCL | balance 1.33141e-9 → 1.33137e-9 |
| `open_boundary` ritter | balance 1.59043e-11 → 1.59044e-11 |
| `open_boundary` backwater-m1 | balance 2.00959e-9 → 2.00960e-9 |
| `open_boundary` backwater-m2 | balance 5.46966e-10 → 5.46968e-10 |
| `basin_exchange` backwater | balance 2.9926e-11 → 2.9932e-11 |

The volumes in, out and stored that the balances come from agree to the sixth digit
shown; the balance figures move in their fifth.

### Wall time of the small cases

The gate suite's cases are small meshes with tens to hundreds of open edges, where the
old tally was already cheap. Their median wall time moved between 1.30× faster
(`radial_dambreak`, no open edges) and 0.83× (`basin_exchange` ritter). A rerun of the
cases that came out slower, in
three rounds, each case run once from the before tree and once from the after tree in
turn, median of 3 repeats per run (`~/.cache/deceris/solver-snapshots/ab/ab.log`):

| Case | Gate suite before → after | Rerun before (3 rounds) | Rerun after (3 rounds) | Mean after / before |
| --- | --- | --- | --- | --- |
| `basin_exchange` ritter | 7.92 → 9.55 s | 7.744, 7.730, 7.751 s | 7.768, 7.768, 7.769 s | 1.003 |
| `open_boundary` stoker-free | 0.276 → 0.320 s | 0.293, 0.288, 0.293 s | 0.292, 0.283, 0.285 s | 0.986 |
| `open_boundary` stoker-normal | 0.274 → 0.296 s | 0.297, 0.306, 0.309 s | 0.289, 0.297, 0.299 s | 0.971 |
| `open_boundary` stoker-stage | 0.275 → 0.315 s | 0.287, 0.291, 0.282 s | 0.294, 0.305, 0.292 s | 1.035 |
| `open_boundary` uniform-200 | 3.66 → 4.00 s | 4.123, 4.126, 4.091 s | 4.042, 4.101, 4.101 s | 0.992 |
| `open_boundary` uniform-400 | 6.09 → 6.15 s | 6.759, 6.866, 6.851 s | 6.796, 6.934, 6.791 s | 1.002 |

Run in turn, before and after agree within 3.5 % either way, inside the spread of the
rounds themselves. The gate suite's slowdowns came from its two runs being hours apart, not from the
change.

Per-suite metrics: `~/.cache/deceris/solver-snapshots/bench/{before,before-rest,after}/*/summary.json`.

## On the cluster GPUs

2026-12-09, the tested code with the flag on, on the two cluster nodes (NVIDIA driver,
Linux): the same 6 min of 90 mm/h on every cell as the Mac's after figures.

| Pass (ms/step) | 0.23 M GTX 1660 S | 0.23 M RTX 2060 | 0.81 M GTX 1660 S | 0.81 M RTX 2060 |
| --- | --- | --- | --- | --- |
| Update (both stages) | 0.606 | 0.607 | 1.595 | 1.513 |
| Flux (both stages) | 0.303 | 0.289 | 0.966 | 0.927 |
| Source | 0.174 | 0.141 | 0.499 | 0.415 |
| Infiltration | 0.018 | 0.017 | 0.106 | 0.101 |
| Links (3 passes) | 0.018 | 0.024 | 0.024 | 0.033 |
| Open tally (both stages) | 0.010 | 0.011 | 0.015 | 0.017 |
| Block dilate, step control | 0.006 | 0.007 | 0.006 | 0.007 |
| Barriers | 0.004 | 0.005 | 0.004 | 0.006 |
| **Step (ms)** | **1.138** | **1.101** | **3.215** | **3.019** |

- Before this change a step on the 0.23 M mesh took about 8 ms on both cards, as on the
  Mac (the Szczecin runs of 2026-12-08); there is no per-pass figure from before on them.
- The barriers cost nothing here: their 0.36 to 0.41 ms is MoltenVK's.
- The update is 50 % to 55 % of the step, the flux 26 % to 31 %, the rain source 13 % to
  14 %. The two cards stay within 6 % of each other.

Logs: `~/.cache/deceris/solver-snapshots/cluster-timing/run.log`.

## Tests

Full `pytest` on the after tree: 750 passed, 15 skipped, 1 failed. The failure was
`test_gpu_coupling.py::test_two_basins_flow_into_a_third`, stopped at t = 370 s because
the device ran no work (the control block came back with `steps: 0` on a valid `dt`),
macOS discarding the command buffer after another process's GPU fault. Rerun in
turn with the before tree, it passed 3 of 3 times on each (22 s each). Ruff and pyright
(strict) are clean on the changed files.

Added after review, `tests/unit/test_gpu_pass_timing.py` (8) and one in
`test_gpu_open_boundaries.py`:

- The timing bookkeeping on made-up timestamps: ticks per label, warm-up and short
  graphs left out, a wrapped counter dropping its graph, timestamps above 2^63, a
  timestamp count that does not match the labels refused, the note for a shorter graph.
- On the GPU: a run with the flag on has the same `h_final`, volumes and step count as
  one without, and reports every pass; an operation recorded without a label is refused.
- A channel 150 edges wide, so each stretch spans three tally workgroups and the second
  starts inside one: inflow to 1e-6, the balance closed by the tally to 1e-6,
  `download_open_volumes` equal to the last snapshot. With half the workgroups
  dispatched the balance is off by 1.4 % and the test fails.

The shader's workgroup size and the host's dispatch now come from one constant
(`TALLY_WORKGROUP`); the kernel's source text is unchanged, so the figures above stand.

## On `main`

The two commits were moved from `8b82777` onto `origin/main` (`ac6a400`), which differs
from that base by the two-way coupling and the level-rise work. Applied there without
code conflicts and checked again, the same day:

- 0.23 M physics run, `ac6a400` against `ac6a400` plus this change: `h`, `hu`, `hv` at
  all 7 snapshots, `h_final` and link volumes bit-identical, 64 913 steps both; edge
  outflow 5 998.211455 → 5 998.211477 m³, the same figures as on the first base. Wall
  551.4 → 98.4 s (8.50 → 1.52 ms/step, 5.60×).
- Full `pytest`: 683 passed, 15 skipped (no coupling or level-rise tests on this base).

## Files

- `inundation/vulkan/shaders/resident.py`: `TALLY_RESIDENT_GLSL`, one invocation per
  open edge.
- `inundation/vulkan/gpu_resident_batch.py`: the per-edge tally buffer, the host sum in
  `download_open_volumes`, and the debug pass timing (`_PassTiming`, `_rec`).
