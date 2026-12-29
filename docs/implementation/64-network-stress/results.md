# Drainage Network Stress Cases — Results

**Status: done.** Run on 2026-12-22 on the float64 reference (`inundation/network.py`),
Apple M1 Max, branch `vb/network-stress`. Harness `inundation/bench/network_stress.py`;
cases and bands in [plan.md](plan.md), committed (`35da9b4`) before the first run. The GPU
pass (`network_stress_gpu.py`, section 3) ran on 2026-12-23; three of the five QA
networks could not finish on it because the device stopped running work.

Every hard gate passes in every run: finite, no negative depth, volume closed to 1e-13 of
the inflow or better, repeats bit-identical. Against the report-only bands:

- The five SWMM QA networks run stably and keep their peaks: flow peak within 0.5 % of
  SWMM on four of five, depth peak within 2 % on four. The `worst` differences, 8 to 48 %,
  all come from fronts and switches (filling of dry pipes, the end of the inflow, the
  constriction and the drop surcharging) that the reference places minutes earlier or
  later than SWMM. 15 of 25 band rows are outside.
- Mixed flow does not work with the constant slot at sub-metre conduits. In the closed
  Kerger pipe, and in the shut Trajkovic pipe, the nodes at the crown throw spikes of 3 to
  100 m of head. No Kerger band is met; in Trajkovic, 5 of 28 rows at 0.1 m conduits are
  inside. This needs a change to the network's numerics and is written up as a proposal
  (Deferred, [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md)).

## Fixed before the first run, and what changed since

- `plan.md` with every case, metric and band: commit `35da9b4`.
- Before any run: rims "100 m above the crown" instead of 10 m (a 10 m rim lets the
  exact Kerger heads, up to 11.35 m, flood). Bands unchanged.
- After the first run, nothing in the bands changed. Added, and labelled as diagnostics
  in `summary.json` and below: Kerger with 1.167 m² node shafts and with 5 m conduits;
  Trajkovic with the pipe as the workflow lengthens it (`lengthened(table, 0.2 s)`).
- The `published` SWMM run is not quite the published input: epaswmm 5.3.0.dev9 crashes
  in its first routing step with `NORMAL_FLOW_LIMITED NO`, so it runs with FROUDE. SWMM
  values are read from its binary output, because the solver's `get_value` raises on a
  negative flow in that build (TEST4).

## What was run

```sh
../py -m inundation.bench.external_data swmm-qa
../py -m inundation.bench.network_stress --swmm-python /tmp/ns-swmm-venv/bin/python \
    --output-dir .tmp/ns-final
```

`/tmp/ns-swmm-venv`: Python 3.12, `epaswmm` 5.3.0.dev9, numpy 2.5.5, outside git. Logs in
`.tmp/logs/ns-final.log` of the worktree. Wall time: 50 to 115 s per QA network (two
repeats plus two SWMM runs), 0.2 to 4 min per mixed-flow run.

## 1. SWMM QA networks

### Hard gates

| Case | Reference steps | Closure / inflow | Repeat identical | Flooded |
| --- | --- | --- | --- | --- |
| TEST1 flat | 20 451 | 1.5e-14 | yes | 0 |
| TEST2 constriction | 21 600 | 1.2e-13 | yes | 0 |
| TEST3 drop | 21 600 | 2.3e-14 | yes | 1 233 m³ (SWMM floods too) |
| TEST4 inverted siphon | 23 209 | 1.8e-15 | yes | 0 |
| TEST5 offsets | 43 200 | 9.3e-14 | yes | 0 |

### Against SWMM 5.3 `matched` (bands: worst ≤ 0.10, peak ≤ 0.05, swing ratio ≤ 1.5)

Worst over nodes or conduits; bold is outside its band.

| Case | Flow worst | Depth worst | Flow peak | Depth peak | Swing ratio |
| --- | --- | --- | --- | --- | --- |
| TEST1 | **0.197** | 0.077 | 0.005 | 0.012 | 0.90 |
| TEST2 | **0.204** | **0.188** | **0.104** | **0.106** | **2.27** |
| TEST3 | **0.230** | **0.232** | **0.052** | 0.006 | **2.38** |
| TEST4 | **0.460** | **0.324** | 0.004 | 0.019 | **1.62** |
| TEST5 | **0.237** | **0.483** | 0.000 | 0.000 | 1.01 |

Where the worst difference sits (from the saved series), and how often anything is off:

| Case | Worst depth: when, node, reference / SWMM | Worst flow: when, conduit, reference / SWMM | Report times with any error > 0.05 |
| --- | --- | --- | --- |
| TEST1 | 3.23 h, node 0, 0.61 / 0.77 m | 3.22 h, conduit 8, 0.73 / 0.17 m³/s | 1.5 % (depth), 1.0 % (flow) |
| TEST2 | 1.62 h, node 1, 5.08 / 3.77 m | 1.65 h, conduit 1, 1.56 / 1.27 m³/s | 11 %, 12 % |
| TEST3 | 2.77 h, node 7, 10.2 / 6.9 m | 2.77 h, conduit 106, 0.91 / 1.62 m³/s | 1.7 %, 7.6 % |
| TEST4 | 0.11 h, node 6, 21.0 / 13.6 m | 0.09 h, conduit 5, 2.02 / 0.70 m³/s | 0.8 %, 3.3 % |
| TEST5 | 0.28 h, node 9, 0.43 / 1.02 m | 0.23 h, conduit 7, 0 / 0.27 m³/s | 1.9 %, 1.2 % |

- TEST1: the flow recedes at 3.2 h; SWMM rings there (5 to 11 slope reversals per
  conduit), the reference does not (1). Peaks agree to 2.5 cm and 0.014 m³/s.
- TEST2: the constriction surcharges at 1.6 h. The reference's head at node 1 jumps by
  1.5 m within minutes and its flow in conduits 1 and 3 oscillates for an hour (101 and
  71 slope reversals against SWMM's 39 and 3); SWMM rises smoothly over 20 minutes. Peak
  head at nodes 1 to 4 is 0.72 to 0.74 m above SWMM's (7.5 vs 6.8 m at node 1).
- TEST3: the drop line empties at 2.77 h, about 2 minutes earlier in SWMM; conduits
  104 to 106 above the drop oscillate as they surcharge (17 to 36 reversals vs 3 to 7).
  Both flood at node 8: 1 233 m³ in the reference, 1 143 m³ in SWMM.
- TEST4: filling of the siphon at 0.1 h; the reference fills the low nodes first with a
  spike (conduits 5 and 6 reach 2.0 m³/s, conduit 6 briefly runs backwards), then both
  hold 22.9 m of head at the low point, within 0.16 m of each other, for three hours.
- TEST5: the arrival of the first wave in the dry pipes, the reference about a minute
  later per node downstream; after the first hour the depth error is under 0.041.

Context (no band): SWMM `published` against the reference has flow worst 0.04, 0.34,
0.31, 0.65, 0.16 and depth worst 0.06, 0.23, 0.44, 0.40, 0.32 for TEST1 to TEST5;
SWMM 4.4h against the reference has flow worst 0.67, 0.30, 0.45, 0.53, 0.09. SWMM's own
options move it as far as the reference is from it, except at TEST2's surcharge.

## 2. Mixed flow with the 1 % slot

### 2a. Kerger et al. (2011), section 4.3 (p. 2038, Figs 7 and 8)

Exact solution recomputed for the 1 % slot (c = 22.1 m/s): bores at 5.78 m/s with 0.973 m
of head behind them, meeting at 4.33 s; the water hammer runs out at 21.96 m/s and leaves
3.73 m; the largest exact head to 8 s is 11.35 m. For the paper's slot (c = 50 m/s, 0.196 %
of the width): 5.99 m/s, 1.00 m, meeting at 4.17 s, 49.75 m/s, 7.2 m (the paper's Fig. 8
shows the same plateau and hammer heads; it was not digitised).

| Run | Front at 2 s / 3.5 s (m) | Plateau err (share of jump) | Hammer err | L1 max (m) | Max head (m) | Largest jump between neighbours (m) |
| --- | --- | --- | --- | --- | --- | --- |
| slot, dx 0.5 m | no front | +5.05 | −1.33 | 10.7 | 100.5 (rim) | 100.3 |
| slot, dx 0.25 m | no front | −0.89 | −1.33 | 10.3 | 100.5 (rim) | 100.2 |
| diag. paper slot, dx 0.5 m | no front | +10.4 | −1.13 | 48.1 | 100.5 (rim) | 100.5 |
| diag. paper slot, dx 0.25 m | no front | −1.56 | −1.15 | 47.9 | 100.5 (rim) | 100.5 |
| diag. 1.167 m² shafts, dx 0.5 m | no front | −0.98 | −1.21 | 9.4 | 0.57 | 0.10 |
| diag. slot, dx 5 m | −6.9 / −15.6 | +1.33 | +1.10 | 10.2 | 31.6 | 31.1 |
| diag. 1.167 m² shafts, dx 5 m | −10.8 / −18.0 | −0.90 | −1.21 | 9.2 | 0.91 | 0.43 |

Bands: ±1.0 m, ±5 %, ±10 %, ≤ 0.10 m; none is met. Closure 1e-15 in every run.

- With pipe nodes (1e-6 m² shaft) the first step, sized from the still water (0.23 s),
  fills the end nodes past the crown; from then on single nodes flip between free surface
  and the slot and their head jumps by 3 to 100 m (up to the rim, where water leaves and
  is counted). No bore forms. Smaller steps (down to 0.0005 s in a probe run) and longer
  conduits (5 m) do not remove the spikes.
- With manhole shafts every node stores 1.167 m² of surface, 118 m² over the pipe against
  25 m² of pipe plan: the pipe never fills, the bore never forms. With 5 m conduits the
  storage is 13 m² and the pipe still does not pressurise in 8 s.
- So the case is out of reach of the constant slot as the network uses it: the top width
  falls to near zero just under the crown and jumps to the slot (in a box section, 100×),
  the node head is updated once per step without iteration, and the step bound reads
  mid-conduit sections, not the node surface at the crown.

#### Where the first spike starts (diagnostic, `--parts spikes`)

The 1 % slot, pipe nodes, 0.5 m conduits, stepped at most `dt_max` and at the network's
bound. A spike is a node head more than 1 m above the exact solution's highest head at
that time.

| `dt_max` (s) | Steps to 8 s | First over the crown | First spike: time, step, node | Fill before, head after | Steps with a spike | Max head (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 (the bound decides) | 890 | 0.227 s, step 1 | 0.227 s, step 1 (dt 0.227 s), node 0 | 0.80 → 45.5 m | 883 | 100.5 (rim) |
| 0.01 | 873 | 0.05 s, step 5 | 0.05 s, step 5, node 0 | 0.99 → 2.43 m | 863 | 100.5 |
| 0.002 | 4 000 | 0.042 s, step 21 | 0.050 s, step 25, node 0 | 3.83 (1.92 m) → 2.33 m | 3 927 | 100.5 |
| 0.0005 | 16 001 | 0.042 s, step 84 | 0.0485 s, step 97, node 0 | 3.82 (1.91 m) → 2.02 m | 15 694 | 100.5 |

- The first spike is always at an inflow end node. It reaches the crown at 0.042 s
  whatever the step: 0.3026 m³/s fills its 0.125 m² of pipe surface (half a conduit)
  from 0.4 to 0.5 m in 0.041 s. Above the crown its surface is the slot, 0.00125 m², and
  the inflow alone raises it at 240 m/s until the conduit's flow catches up. Its
  neighbour is still at 0.40 m.
- With the network's own bound the first step (0.227 s, sized from the still water)
  takes the node from 80 % full to 45 m in one step.
- A smaller cap does not remove the spikes: at 0.0005 s, 98 % of the steps have one and
  the head still reaches the rim. The bound itself falls to 2e-12 s at times there.

### 2b. Trajkovic et al. (1999), Figs 3 and 4 (digitised by Hodges, 2020)

Steady inflow 120 s, then G2 shut; heads from the pipe bottom at the taps.

| Run | Steady out / in | Head at t = 0, model / measured (m) | Max node depth (m) | Steps |
| --- | --- | --- | --- | --- |
| Fig. 3, slope 0.027, dx 0.1 m | 1.00 | 0.021 / 0.015 to 0.017 | 27.2 | 20 984 |
| Fig. 3, dx 0.05 m | 0.32 (never steady) | 0.043 to 0.048 | 100.1 (rim) | 42 001 |
| diag. Fig. 3, workflow lengthening (1.95 to 3.7 m) | 1.00 | 0.021 | 0.62 | 721 |
| Fig. 4, slope 0.014, dx 0.1 m | 1.00 | 0.024 / 0.015 to 0.017 | 0.61 | 20 077 |
| Fig. 4, dx 0.05 m | 0.12 (never steady) | 0.007 to 0.060 | 100.1 (rim) | 66 350 |
| diag. Fig. 4, workflow lengthening | 1.00 | 0.024 | 0.46 | 721 |

Per tap, model minus measured (bands: arrival ±1.0 s, crown ±2.0 s, head at 29.5 s
±0.02 m, RMS ≤ 0.015 m); "–" where model or measurement never reaches the level:

| Run | Tap | Arrival (s) | Crown (s) | Head at 29.5 s (m) | RMS (m) |
| --- | --- | --- | --- | --- | --- |
| Fig. 3, dx 0.1 | P7 | −0.80 | −4.8 | −0.096 | 0.180 |
| Fig. 3, dx 0.1 | P5 | −5.1 | −9.7 | −0.111 | 0.203 |
| Fig. 3, dx 0.05 | P7 | −2.5 | −10.9 | −0.169 | 0.367 |
| Fig. 3, dx 0.05 | P5 | −14.4 | −20.7 | −0.119 | 0.060 |
| Fig. 4, dx 0.1 | P3 | −7.8 | – | +0.010 | 0.042 |
| Fig. 4, dx 0.1 | P4 | −6.3 | – | +0.010 | 0.033 |
| Fig. 4, dx 0.1 | P5 | −4.4 | −14.6 | +0.004 | 0.025 |
| Fig. 4, dx 0.1 | P6 | −2.1 | −13.9 | −0.027 | 0.049 |
| Fig. 4, dx 0.1 | P7 | −0.73 | −11.2 | −0.044 | 0.045 |
| diag. Fig. 3, workflow | P7 | +7.1 | +15.2 | −0.107 | 0.065 |
| diag. Fig. 3, workflow | P5 | +12.4 | – | −0.084 | 0.067 |
| diag. Fig. 4, workflow | P3 to P7 | – to +9.8 | – to +3.9 | −0.032 to −0.064 | 0.036 to 0.049 |

Fig. 4 at dx 0.05 m: every row outside (arrivals 2 to 24 s early, heads 0.03 to 0.12 m
low). Inside its band: 5 of 28 rows at dx 0.1 m (Fig. 3 P7 arrival; Fig. 4 P7 arrival and
P3 to P5 head at 29.5 s), none elsewhere.

- The shut pipe never builds a smooth pressurised column: node heads sit near the crown
  and jump to 0.3 to 27 m (dx 0.1) or to the rim (dx 0.05), hundreds of jumps over 5 cm
  per tap in 30 s. Model arrivals are early because the first spike, not the surge,
  crosses the 0.01 m threshold.
- At dx 0.05 m even the steady supercritical flow does not settle in 120 s.
- With the workflow's lengthening (conduits of 1.95 to 3.7 m) the run is smooth (0 to 14
  jumps) but slow and low: the surge arrives 6 to 12 s late and the head at 29.5 s is
  0.03 to 0.11 m under the measurement, since the lengthened conduits carry the slot's
  slow wave and the nodes' storage.

## What could not be obtained or run

- Trajkovic et al. (1999) itself: IWA Publishing answers 403, no open copy found. The
  heads are Hodges' digitisation (CC0); the setup is from Hodges (2020) Tables 1 and 2,
  pp. 14 and 15. The slope and inflow of Type A4 (Fig. 4) are not in Hodges' paper; he
  infers slope 0.014, used here, with the A1 inflow.
- Trajkovic: the reopening after 30 s (an undershot gate; the network has no orifice),
  Type D (Fig. 6), the upstream gate G1, and trapped air.
- Kerger Fig. 8 curves are not digitised (and are for 50 m/s); only the exact solution
  is compared with.
- TEST1 to TEST3 on the GPU (device stalls, section 3).

## 3. GPU network kernels (diagnostic, `network_stress_gpu.py`)

Each case through the kernels of the resident solver (`set_network`, `run`,
`download_network`), one dry walled 20 m cell per node at the node's rim, beside the
float64 reference stepped the same way (same caps, landing on the same times). QA
inflow is held constant over each chunk at its mid-chunk value, on both sides. Trajkovic:
both restart at the shut from the spin-up's node depths with still conduits (the kernels
take a new table only through `set_network`, which starts from still conduits).

```sh
../py -m inundation.bench.network_stress_gpu --parts kerger,trajkovic --output-dir .tmp/ns-gpu-mixed
../py -m inundation.bench.network_stress_gpu --parts kerger,trajkovic --kerger-dt 0.002,0.0005 \
    --output-dir .tmp/ns-gpu-mixed2
../py -m inundation.bench.network_stress_gpu --parts qa --output-dir .tmp/ns-gpu-qa
../py -m inundation.bench.network_stress_gpu --parts qa --cases test1,test2,test3,test5 \
    --chunk 30 --output-dir .tmp/ns-gpu-qa30
```

Logs: `.tmp/logs/ns-gpu-*.log`. One GPU job at a time, after the full run had ended.

### Kerger, 0.5 m conduits, output every 0.05 s to 8 s

| `dt_max` (s) | Steps, GPU / reference | First spike, GPU / reference | Output times with a spike, GPU / reference | Max head, GPU / reference (m) | Volume closure (GPU) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 925 / 1 169 | 0.05 s, node 0, 2.6023 / 2.6022 m | 159 / 159 of 160 | 100.51 / 100.50 | 4e-15 |
| 0.01 | 999 / 900 | 0.05 s, node 0, 2.4331 / 2.4331 m | 159 / 159 | 100.50 / 100.50 | 7e-16 |
| 0.002 | 4 160 / 4 000 | 0.05 s, node 0, 2.3277 / 2.3276 m | 158 / 158 | 100.50 / 100.50 | 4e-16 |
| 0.0005 | 16 160 / 16 000 | 0.05 s, node 0, 2.3225 / 2.3224 m | 158 / 158 | 99.82 / 100.50 | 2e-15 |

The spikes are on the kernels too, in the same place, at the same time and to 1e-4 m
at the first one. After that the two runs part: which node spikes next depends on
float32 against float64 rounding, so the profiles differ by up to the spike height
(median 0.66 m at 0.002 s, 1.5 m at 0.0005 s), while how often, where and how high the
spikes go stays the same. The kernels and the reference count their steps a little
differently (the kernels' bound is in float32 and in clock ticks), hence the step
counts. Smaller caps do not remove the spikes on the GPU either.

### Trajkovic Fig. 3, 0.1 m conduits

Spin-up: GPU and reference node depths agree to 7e-6 m at 120 s. After the shut both
spike: the largest node depth is 59.1 m on the GPU and 26.0 m in the reference, and the
taps jump by more than 5 cm 61 to 92 times (GPU) and 82 to 118 times (reference) in
30 s. The tap series differ by up to 2.2 to 6.6 m (spike against no spike), median
0.012 m.

### SWMM QA networks

| Case | Chunk (s) | Steps, GPU / reference | Depth, worst difference | Flow, worst difference / peak | Swing, GPU / reference |
| --- | --- | --- | --- | --- | --- |
| TEST4 | 10 | 24 319 / 24 319 | 0.5 mm (2e-5 of 23.7 m) | 1.2e-4 | 2.59 / 2.59 |
| TEST5 | 30 | 43 200 / 43 200 | 1.1e-6 m | 4.5e-6 | 2.6 / 2.6 |
| TEST1 | 10, 30 | device stall at 3 000, 12 310, 9 420 and 6 960 s | – | – | – |
| TEST2 | 10, 30 | device stall at 1 500 and 1 980 s | – | – | – |
| TEST3 | 10, 30 | device stall at 4 560 and 12 540 s | – | – | – |

A stall: `run` raises "the device no longer runs submitted work (the control block came
back unchanged)", with a valid step (0.83 s) in the control block and no step taken. The
full benchmark run lost three suites to the same message the same night, and the
stalls come at different times in each attempt, so they are not read as the network's
doing; the QA harness calls `run` once per chunk, 600 to 1 800 times per network, which
gives a stall many chances. Kerger and Trajkovic (160 to 600 calls) stalled once in six
runs.

## Open

- TEST1 to TEST3 on the GPU, when the device stalls are understood (or with fewer `run`
  calls per network).
- Slot and surcharge numerics: proposal under Deferred in
  [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md), with this
  harness as its test.

## Addition, 2026-12-23: the GPU pass completed

After the restart of the machine
([66-gpu-device-stall](../66-gpu-device-stall/results.md)) the whole GPU pass ran without
a stall, TEST1 to TEST3 included.

| Network | GPU steps | Reference steps | Largest depth, GPU [m] | Largest depth, reference [m] | Flooded on GPU [m³] |
| --- | --- | --- | --- | --- | --- |
| TEST1, flat run | 21 124 | 21 124 | 2.09425 | 2.09425 | 0 |
| TEST2, constriction | 21 600 | 21 600 | 7.69151 | 7.69149 | 0 |
| TEST3, drop | 24 699 | 21 600 | 15.43177 | 14.14942 | 797.6 |
| TEST4, inverted siphon | 24 319 | 24 319 | 23.70173 | 23.70172 | 0 |
| TEST5, inlet offsets | 43 200 | 43 200 | 1.21887 | 1.21887 | 0 |

TEST1 and TEST2 agree with the float64 reference as TEST4 and TEST5 did. TEST3 does not:
the GPU takes 3 099 more steps, reaches 1.28 m more depth and floods 798 m³. It is the
network with the surcharge swings of section 1; the difference is not yet explained and
is open.
