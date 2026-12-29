# Drainage Network Stress Cases — Plan

**Status: done; GPU pass partial (device stalls, see results).** Bands fixed before the first run; see [results.md](results.md).

## Why

Effort 49 checks the drainage network against SWMM 5.3 on five small networks of its own
(chain, surcharge, tree, backwater, flap), pipes only under dry streets
([49-drainage-network/results.md](../49-drainage-network/results.md)). The survey ranks two
further pieces of evidence for the pipes
([drainage-literature.md](../55-benchmark-survey/drainage-literature.md) section 5, ranks 5
and 6):

1. The five SWMM quality-assurance "challenge" networks that need no element the network
   lacks: TEST1 flat, TEST2 constriction, TEST3 drop, TEST4 inverted siphon, TEST5 offsets
   (Rossman 2006, EPA/600/R-06/097, section 5, pp. 53 to 71). They are recognised stress
   layouts; their only reference is SWMM, so they are stability evidence, not accuracy.
2. Mixed free-surface and pressurised flow, where the network's constant slot (1 % of the
   width, `NETWORK_SLOT_FRACTION`) and its one explicit update per step are least tested: an
   exact Riemann case (Kerger et al. 2011) and laboratory pressure heads (Trajkovic et al.
   1999).

Nothing in the solver changes. A finding that needs a change is written up under
"Deferred" in [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md).

## What runs the network

The float64 reference `inundation/network.py` (`network_step`), as the effort 49 SWMM
tests do. The GPU kernels are checked against that reference to 2e-5 m on seven cases in
`tests/unit/test_gpu_network.py`. A GPU pass of the five QA networks through
`set_network` and `download_network` on walled cells is a second step, run only when the
GPU is free, one short job at a time; it compares the kernels with the reference and with
SWMM on the same networks.

## 1. SWMM QA challenge networks

### Inputs

- `epaswmm5_qa.zip` from EPA (2 758 982 bytes, SHA-256 `a18a5303…7253`), holding
  `data.zip` with `test1.zip` to `test5.zip`. Each has the SWMM 5 input (`testN.inp`, US
  units) and SWMM 4.4h Explicit results (`testN_q.dat` conduit flows, `testN_y.dat` node
  depths, every 30 s, 60 s for TEST5). No licence is stated, so the zip stays out of git:
  a `swmm-qa` entry in `benchmark_assets/_external/manifest.json`, fetched by
  `just benchmark-data swmm-qa`.
- `epaswmm` 5.3.0.dev9, not a project dependency. Without it the harness runs the
  reference alone and records the SWMM comparison as not run.

### The networks as the reference reads them (from the `.inp` files, read on 2026-12-22)

| Case | Nodes, conduits | Pipes | Inflow at the head node | Run | What stresses it |
| --- | --- | --- | --- | --- | --- |
| TEST1 | 10 + free outfall, 10 | 4 ft, 100 ft each, 0 % slope, n 0.011 | 100 cfs square wave, 0:15 to 3:00, ramps 15 min | 5 h | flat, no gravity drive |
| TEST2 | 5 + free outfall, 5 | 12 ft and 3 ft alternating, 1 000 ft, 0.05 %, n 0.02 | 50 cfs square wave | 6 h | constriction surcharges; node 5 only 13 ft deep |
| TEST3 | 12 + free outfall, 12 | six 6 ft at 0.1 %, drop of 32.8 ft at conduit 106's outlet, six 3 ft | 28 → 108 → 28 cfs | 6 h | drop, then a 3 ft line surcharged |
| TEST4 | 10 + free outfall, 10 | 4 ft, 100 ft; inverts 80 ft, down to 10 ft and back | 100 cfs square wave | 5 h | inverted siphon, 70 ft of head; conduit 7 drawn uphill |
| TEST5 | 10 + free outfall, 10 | 4 ft, 100 ft, 3 ft inlet offset each, n 0.011 | 10, 20, 30, 40 cfs steps | 12 h | offsets: free falls into every node |

Conversion: feet × 0.3048, cfs × 0.3048³. Rim = invert + maximum depth; water above it
leaves (SWMM: flooding, `ALLOW_PONDING NO`). Node shaft: SWMM's default minimum surface
area, 12.566 ft² = 1.167 m², which is also the network's default.

### SWMM runs

- `matched` (the comparison): the published input with its `[OPTIONS]` replaced by the
  options effort 49's SWMM tests use, so both models solve the same equations: partial
  inertial damping, normal flow limited at both ends, slot surcharge, 0.5 s fixed routing
  step, no lengthening, minimum node area 12.566 ft².
- `published`: the input as published (no damping, no normal flow limit, SWMM 5.3's
  default surcharge method, 5 s step). Context only: how far SWMM moves with its options.
- SWMM 4.4h from the `.dat` files: context only.

### Metrics, per node and per conduit, at the report times

Against SWMM `matched`, as effort 49 does:

- `worst`: largest absolute difference over the run / SWMM's largest absolute value;
- `peak`: difference of the two peaks / SWMM's largest absolute value;
- `peak_time_s`: difference of the times of the peaks;
- in m and m³/s as well.

Per network, the worst of those over nodes and over conduits. Instability, per conduit,
on the reference and on SWMM alike: total variation of the flow series divided by twice
its peak (1 for a single rise and fall), and the number of reversals of the series'
slope larger than 1 % of the peak.

### Gates and bands

Hard gates (fail the harness): every depth and flow finite, no negative depth, the
reference's volume closes to 1e-10 of its inflow, a repeat run is bit-identical.

Report-only bands, against SWMM `matched`, fixed now:

| Metric | Band |
| --- | --- |
| flow `worst`, depth `worst` | ≤ 0.10 |
| flow `peak`, depth `peak` | ≤ 0.05 |
| oscillation ratio, reference / SWMM, worst conduit | ≤ 1.5 |

The effort 49 tests hold their own networks to 3 to 8 % `worst` and 1 to 3 % `peak`; these
layouts are harder, so the band is wider and it does not move after the first run.

## 2. Mixed flow with the constant slot

A pipe is a chain of short conduits between nodes whose shaft area is 1e-6 m² (a pipe,
not manholes) and whose rims are 100 m above the crown (nothing floods). Inflow at an end
is lateral inflow into its end node.

### 2a. Kerger et al. (2011), "multiple-point transitions"

Kerger, F., Archambeau, P., Erpicum, S., Dewals, B. J., Pirotton, M. (2011) J. Comput.
Appl. Math. 235:2030–2040, doi:10.1016/j.cam.2010.09.026. Author's copy on ORBi
(hdl 2268/4272). Section 4.3, p. 2038, Figs 7 and 8 (p. 2039):

- square pipe 0.5 m wide, 50 m long, horizontal, frictionless;
- still water 0.4 m deep;
- at both ends the discharge goes at once from 0 to 0.3026 m³/s into the pipe;
- pressure wave celerity 50 m/s;
- exact solution by the Rankine–Hugoniot relations (eq. 35): two pressurisation bores
  run in from the ends and meet at the centre, where a water hammer starts.

What can and cannot be reproduced:

- The slot here is 1 % of the width, 5 mm, a celerity of 22.1 m/s, not 50 m/s. The case is
  run with the network's slot, and the exact solution is recomputed for it (bore speed
  and pressurised head from eq. 35 with the same section; after the bores meet, the two
  shocks of the symmetric collision from the same relations).
- Kerger's own curves (Fig. 8) are not digitised and are for 50 m/s; they are not
  compared with.
- Diagnostic only: the same run with the slot set for 50 m/s (0.196 % of the width) by
  patching the reference's slot constant in the harness process, to separate what the
  slot width does from what the scheme does. Not a gate, not a model change.

Grid: conduits of 0.5 m (100) and 0.25 m (200). Output every 0.25 s to 8 s (the water
hammer reaches the ends at about 5.2 s with the 1 % slot).

Report-only bands against the exact solution:

| Metric | Band |
| --- | --- |
| bore position at 2 s and 3.5 s | ± 1.0 m |
| head behind the bore (mean over the plateau) at 3.5 s | ± 5 % of the exact jump above 0.4 m |
| head at the centre after the collision (mean over 0.5 s once the shocks are 2 m past it) | ± 10 % of the exact jump above the pre-collision head |
| head profile L1 at each output time to 8 s | ≤ 0.10 m |

### 2b. Trajkovic et al. (1999), laboratory pressure heads

Trajkovic, B., Ivetić, M., Calomino, F., D'Ippolito, A. (1999) Water Sci. Technol.
39(9):105–112, doi:10.2166/wst.1999.0453. The paper itself could not be obtained (IWA
Publishing answers 403; no open copy found). Its Figures 3 (P7 and P5, Type A, three
reopening heights), 4 (Type A, P3 to P7) and 6 (Type D) were digitised by Hodges and
published with the PipeAC code, CC0: Hodges, B. R. (2020) "PipeAC code and supporting
data", Texas Data Repository, doi:10.18738/T8/5GJ6ST, folder `validation/`. The setup is
taken from Hodges, B. R. (2020) Water 12(6):1727, doi:10.3390/w12061727, section 5,
Table 1 (p. 14: G1 at 0, P2 to P8 at 2.5, 3.7, 4.7, 5.7, 6.7, 7.7, 8.2 m, G2 at 8.3 m) and
Table 2 (p. 15).

What the network can run: Type A while gate G2 is closed (0 to 30 s). Circular pipe
0.1 m, slope 0.027, Manning n 0.008, 0.0013 m³/s into the upstream end (fixed, as Hodges
does), steady supercritical flow out of a free outfall at G2 for 120 s, then G2 shut at
t = 0: the last conduit (0.05 m, G2 to the outfall) gets a flap and the outfall a stage
far above it, so no water passes. The heads are node depths at the taps, from the pipe
bottom, as Trajkovic reports them.

What it cannot run: the reopening after 30 s (the gate is an undershot orifice; the
network has no orifice), Type D (a pressurised downstream reservoir behind a partly open
gate), and the upstream gate G1 (fixed inflow instead, as in Hodges). Trapped air, which
Hodges notes the paper reports, is not modelled.

Compared: Fig. 3 upper (P7) and lower (P5), the three curves alike until 30 s, as their
mean; Fig. 4 (P3 to P7), Type A4, whose slope Hodges infers as 0.014 (not given in the
paper), so it is a secondary comparison run at slope 0.014. Grid: conduits of 0.1 m and
0.05 m.

Report-only bands, per tap, fixed now:

| Metric | Band |
| --- | --- |
| arrival: first time the head is 0.01 m above its value at t = 0 | ± 1.0 s |
| pressurisation: first time the head reaches the crown, 0.1 m | ± 2.0 s |
| head at 29.5 s | ± 0.02 m |
| RMS difference from arrival to 29.5 s | ≤ 0.015 m |

### Gates for part 2

Hard: finite, no negative depth, volume closes to 1e-10 of the inflow.

## Harness

`inundation/bench/network_stress.py` with `network_stress.md`; CPU tests in
`tests/unit/test_bench_network_stress.py`; `just benchmark-network-stress`; registered in
`inundation/bench/report.py`. The QA inputs come through `external_data.require`; if they
are absent, part 1 is skipped with the data hint and part 2 still runs. The digitised
Trajkovic curves (CC0) are committed under `benchmark_assets/network_stress/`.
