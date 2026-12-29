# Drainage network stress cases

Stress evidence for the drainage network (effort 49). Harness:
[network_stress.py](network_stress.py). Effort, bands and results:
[docs/implementation/64-network-stress/](../../docs/implementation/64-network-stress/).

## What it validates

The network's float64 reference (`inundation/network.py`, `network_step`), the equations
the GPU kernels are checked against, on cases the effort 49 SWMM tests do not cover. It runs
on the CPU only.

| Part | Case | Reference |
| --- | --- | --- |
| `qa` | SWMM 5 QA challenge networks TEST1 to TEST5: flat, constriction, drop, inverted siphon, offsets (Rossman 2006, EPA/600/R-06/097, section 5) | SWMM 5.3 with options set to the network's equations (`matched`); SWMM 5.3 with the published options (`published`, context); SWMM 4.4h results in the same zip (context) |
| `kerger` | Two pressurisation bores in a closed 0.5 m box pipe meeting in a water hammer (Kerger et al. 2011, section 4.3) | Exact Rankine-Hugoniot solution for the network's slot |
| `trajkovic` | A 0.1 m pipe at 2.7 % filling behind a shut gate, Type A (Trajkovic et al. 1999, Figs 3 and 4) | Laboratory heads digitised by Hodges (2020), `benchmark_assets/network_stress/` |

## Inputs

- QA networks: `just benchmark-data swmm-qa` (EPA's `epaswmm5_qa.zip`, no licence stated,
  kept out of git). Without it the five networks are listed as not run, with that hint,
  and the other parts run.
- SWMM: `--swmm-python <interpreter>` with EPA's `epaswmm` installed (5.3.0.dev9 was
  used). SWMM runs in that interpreter as a subprocess; the wheel and the project need
  different numpy builds, and mixing them crashes the process. Without it the reference
  runs alone, and each network's comparison with SWMM is listed as not checked, with
  the reason.

## Setup

- QA networks are read from the published `.inp` (feet and cfs converted to SI). Rim =
  invert + maximum depth, node shaft 1.167 m² (SWMM's minimum node area, the network's
  default), no inlets, losses or flaps. Report times as published (30 s, 60 s for TEST5).
- `matched` SWMM options: partial inertial damping, normal flow limited at both ends,
  slot surcharge, 0.5 s fixed step, no lengthening. `published`: as published, except
  `NORMAL_FLOW_LIMITED` FROUDE for NO, which crashes epaswmm 5.3.0.dev9.
- Pipes in `kerger` and `trajkovic` are chains of short conduits whose nodes have a
  1e-6 m² shaft and rims 100 m above the crown. Inflow is lateral inflow into the end
  node. Diagnostics beside the planned runs: the slot of the paper's 50 m/s celerity,
  1.167 m² shafts, 5 m conduits, and the Trajkovic pipe as the workflow would lengthen it.
- Trajkovic: 120 s of steady flow out of a free outfall at gate G2, then G2 shut (a flap
  on the last conduit and the outfall's stage 100 m up) for 30 s.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the harness
(the rule: [effort 72](../../docs/implementation/72-checks-and-explanations/plan.md)).
A known failure carries its written explanation at the check, in `network_stress.py`,
and still fails.

Health, in every run of every part: finite, no negative depth, the volume closes to
1e-10 of the inflow, and repeat runs bit-identical when more than one was made (`qa`).

Against the references, with the limits the effort's `plan.md` fixed before the first run:

| Part | Check | Limit |
| --- | --- | --- |
| qa | flow and depth `worst`: largest difference over SWMM's largest value | ≤ 0.10 |
| qa | flow and depth `peak`: difference of the peaks over SWMM's largest value | ≤ 0.05 |
| qa | swing ratio: total variation of a conduit's flow over SWMM's, worst conduit | ≤ 1.5 |
| kerger | bore position at 2 s and 3.5 s | ± 1.0 m |
| kerger | head behind the bore at 3.5 s, share of the exact jump | ± 5 % |
| kerger | centre head after the water hammer, share of the exact jump | ± 10 % |
| kerger | head profile L1, worst output time to 8 s | ≤ 0.10 m |
| trajkovic | arrival (head 0.01 m above its start) | ± 1.0 s |
| trajkovic | time the head reaches the crown | ± 2.0 s |
| trajkovic | head at 29.5 s | ± 0.02 m |
| trajkovic | RMS from the measured arrival to 29.5 s | ≤ 0.015 m |

Which runs are judged:

- `qa`: the five networks against SWMM `matched`, when `--swmm-python` is given. In the
  run of 2026-12-22, 15 of the 25 checks were outside; each carries its explanation.
- `kerger`: the two planned runs, the network's 1 % slot at conduits of 0.5 m and 0.25 m.
  All 10 checks fail.
- `trajkovic`: Figure 3 (slope 0.027) at conduits of 0.1 m and 0.05 m, taps P7 and P5.
  15 of 16 checks fail.

The 25 failures of `kerger` and `trajkovic` have one explanation: the constant slot fails
at pressurisation, and nodes at the crown throw heads of 3 to 100 m
([results.md](../../docs/implementation/64-network-stress/results.md), section 2). So
the harness fails until the network's numerics change.

## Context, without a verdict

Each with its reason in the code:

- the diagnostic runs: the slot of the paper's 50 m/s celerity, 1.167 m² shafts, 5 m
  conduits, and the Trajkovic pipe as the workflow would lengthen it. They carry health
  checks;
- Trajkovic's Figure 4: its slope and inflow are not in the source (Hodges infers 0.014);
- SWMM as published and SWMM 4.4h: other equations and options than the network's;
- two numbers the plan fixed no limit for: the largest head of a Kerger run beside the
  largest exact head, and the Trajkovic pipe's outflow over inflow before the gate shuts.

Swing: total variation of a series over twice its peak (1 for one rise and fall), and the
number of slope reversals among moves larger than 1 % of the peak.

## Diagnostics

- `--parts spikes`: the Kerger pipe stepped at caps of 1, 0.01, 0.002 and 0.0005 s;
  where and when the first crown spike appears and how full the node was before it.
- [network_stress_gpu.py](network_stress_gpu.py): the QA networks, the Kerger pipe at
  those caps and the Trajkovic pipe through the GPU network kernels, each beside the
  reference stepped the same way (needs Vulkan; no bands).
- With `--parts spikes` alone, or `--parts qa` without the inputs, nothing is judged: the
  harness writes no check list and, in the second case, exits with code 2.

## Run

```sh
just benchmark-data swmm-qa
just benchmark-network-stress --swmm-python /path/to/venv-with-epaswmm/bin/python
just benchmark-network-stress --parts kerger,trajkovic
```

Output in `--output-dir` (default `.tmp/network-stress-bench`): `summary.json`, a PNG per
QA network, `kerger.png`, `trajkovic-fig3.png`, `trajkovic-fig4.png`, and the series as
`.npz`.
