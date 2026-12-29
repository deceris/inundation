# Liège Flow Split — Results

**Status: done (investigation). Diagnostic options added to the harness; default runs,
gates and the solver unchanged.**

Measured on an Apple M1 Max through MoltenVK, branch `vb/liege` from `f7b70e0`,
2026-12-22, `gpu_resident_batch`, one test per process. Subset and experiments as fixed
in [plan.md](plan.md). Harness rows in `.tmp/e{1,2,3,4}/meshes/*.json` of the worktree,
logs in `.tmp/logs/`. Errors are computed minus measured, in percentage points of the
total outflow. Bifurcation errors are on QR1, district errors on QR2 (QR3 takes most of the
opposite sign in both).

## Answer

Ranked by evidence:

1. **The outlet condition admits inflow; the facility's outlet does not (bifurcation:
   most of the error).** The facility sets each outlet depth with an adjustable overflow
   weir at the street end that spills into a shaft. The harness puts a `Stage` on the
   same line. That boundary holds the depth to 0.01 mm, but where the separation bubble
   of a branch reaches the outlet it also feeds the bubble from outside: 2 to 27 % of the
   outward flux comes back in. An outflow-only outlet on a rating, its coefficient
   searched until every outlet holds the measured depth to 0.1 mm, moves bifurcation QR1
   from −12.1 / −24.3 / −24.6 to −0.3 / −4.5 / −8.6 points (tests 44, 51, 60, 1 cm).
2. **No turbulent mixing, with numerical diffusion standing in for it (the rest, and all
   of the district).** Without a closure, the only mixing across the shear layer at a
   branch entry is numerical diffusion. With the stage outlet the error grows with every
   step that removes diffusion: 2 → 1 → 0.5 cm takes test 51 from −19.3 to −24.3 to
   −27.5, and MUSCL to −32 to −36. The bubble widens in step, from 20 % to 25 % to 33 %
   and up to 47 % of the street. District QR2 behaves the same with either outlet:
   −2.9 / −4.0 / −5.6 (test 17, stage) and −4.2 / −5.2 (rated, 2 and 1 cm). Ryckmans et
   al. (2026) report the same mechanism on aligned layouts with a first-order HLLC code
   and no closure.
3. **Outlet-depth precision: excluded.** The solver holds every outlet within 0.013 mm
   of its target in 22 of 24 outlets and within 0.1 mm in all, steady to 0.02 mm over the
   last 30 s. In our solver ±1 mm moves the split by 0.04 to 10 points. Explaining −24
   points in tests 51 and 60 would need an 8 to 21 mm error, and the district's −5 points in
   test 34 about 25 mm.
4. **Resolution (cells across a street): not the cause.** With the stage outlet,
   refinement makes things worse. With the rated outlet it helps the bifurcation (test 51:
   −8.1 / −4.5 / −3.3 at 10 / 20 / 40 cells), but not the district.

The error pattern runs against the published ±1 mm sensitivity: that sensitivity falls
as depth grows (Li 2021 §4.1; here 10 points/mm at h/w 0.10, 4.8–7.8 at 0.24, 1.2–2.9 at
0.56–0.63), while our error grows with depth.

## 1. What the facility controls and what the harness imposes

- Li et al. 2022 (Sci Data, Methods and Fig. 2a): each street ends in an **adjustable
  weir** over a spill shaft. The outflow then runs along a 1.5 m measurement channel to a
  90° V-notch weir with a calibrated rating. The outlet depths h1, h2, h3 are measured
  by ultrasonic sensors at the blue crosses of Fig. 3, at the end of each modelled
  street. "The flow depths were prescribed as boundary conditions at the outlet of each
  street (i.e. at the positions shown by the blue cross)."
- Li et al. 2021 (WRR §2.1, Fig. 3): "The flow depth was regulated with adjustable weirs
  at the outlets". "The red crosses also define the locations where the downstream
  boundary condition was prescribed in the computations". Wolf2D prescribes the depth
  there, at 40 cells across a street with depth-averaged k-ε. The harness outline ends at
  the same lines (bifurcation outlets at x = 2.08 and y = 2.08; district at x = 3.36 and
  y = 2.6), so the location matches.
- The facility therefore controls a weir crest, and a weir passes water one way. The
  depth at the sensor is the result, set to the target by adjusting the crest. Rivière
  et al. (2011, WRR, §2.2–2.3) describe the same kind of control, sharp-crested adjustable
  weirs at the exit channels. They describe the downstream state through the weir's
  stage-discharge relation, because downstream depths "are not well defined or easy to
  measure; the stagnation and separation points and the recirculating regions in the
  intersection all generate surface waves". The side-branch outflow is "too strongly
  three-dimensional, principally because of the recirculating region".
- The harness imposes `Stage(h_k)` on each outlet line (`OPEN_STAGE` in `ghost_state`).
  The ghost carries the target depth and the inside cell's outgoing Riemann invariant.
  The face depth therefore matches the target, and the normal velocity follows the
  inside. The edge passes mass both ways (`boundary_mass_flux`), and in supercritical
  outflow the stage is released.

## 2. E1: what depth the solver holds (1 cm, first order)

Per outlet, the depth of the first cell row inside the end, averaged over the snapshots
of the steady window (270–300 s), minus the target. "End" extrapolates rows 0 and 1 to
the end line.

| Test | Error (QR) | Outlet: row 0 / end [mm] | Row-0 Froude mean / max | Range over window [mm] |
|---|---|---|---|---|
| bif 2 | +0.2 | 1: +0.000 / +0.000; 3: +0.013 / +0.004 | 0.06/0.33; 0.54/0.54 | < 1e-5 |
| bif 22 | +0.8 | 1: +0.000 / +0.000; 3: +0.006 / +0.002 | 0.03/0.16; 0.37/0.37 | < 1e-5 |
| bif 44 | −12.1 | 1: −0.001 / +0.000; 3: +0.001 / +0.000 | 0.35/0.62; 0.18/0.19 | < 1e-5 |
| bif 51 | −24.3 | 1: −0.002 / +0.001; 3: +0.001 / +0.000 | 0.32/0.67; 0.20/0.20 | < 1e-5 |
| bif 57 | +1.1 | 1: +0.010 / +0.004; 3: +0.001 / +0.000 | 0.51/0.62; 0.17/0.18 | < 1e-5 |
| bif 60 | −24.6 | 1: −0.005 / +0.001; 3: +0.001 / +0.000 | 0.46/0.86; 0.21/0.21 | < 1e-5 |
| dist 2 | −3.1 | all within ±0.003 / ±0.001 | ≤ 0.35 | < 1e-5 |
| dist 17 | −4.0 | all within ±0.004 / ±0.001 | ≤ 0.39 | < 1e-5 |
| dist 25 | −4.0 | 3: +0.064 / +0.030, others ≤ 0.010 | 3: 0.80/0.89 | < 1e-5 |
| dist 34 | −4.9 | 3: +0.099 / +0.059, others ≤ 0.004 | 3: 0.85/0.99 | 1: 0.004, 2: 0.016 |

No outlet cell reached Froude 1, so the stage was never released. The depth is
steady and exact; partial reflection has nothing left to act on at steady state. The
errors reproduce the ones reported in the harness docstring. The first-order runs are
bit-identical to the harness before this change: state hash `c8dd747c…` on bifurcation
44 at 2 cm, from both the old and the new code.

**Recirculation.** In every bifurcation test but the shallowest (57), the separation
bubble on the inner wall of branch 1 runs the whole 1.28 m (6.4 street widths) to the
outlet. In test 51 it holds 25 % of the width at constant size from 0.08 m onward
(`.tmp/prof.py` on the saved state). The bubble is fed through the stage edge. The last
cell row has backflow on 3 to 10 of 20 cells, and the inward flux is a fraction of the
outward one:

| Test | Branch 1 outlet in/out | District outlet 2 in/out |
|---|---|---|
| bif 2, 22 (M1, r = 1) | 0.27 | — |
| bif 44 / 51 / 60 | 0.04 / 0.09 / 0.08 | — |
| bif 57 | 0 (bubble 0.70 m) | — |
| dist 2 / 17 / 25 / 34 | — | 0.02 / 0.07 / 0.05 / 0.16 |

## 3. E2: sensitivity to ±1 mm at each outlet (1 cm)

Change of QR1 (bifurcation) or QR2 (district), in points, when one outlet's prescribed
depth moves by −1 mm and by +1 mm:

| Test | h/w | Error | h1 −1 / +1 | h2 −1 / +1 | h3 −1 / +1 |
|---|---|---|---|---|---|
| bif 2 | 0.18 | +0.2 | +3.42 / -3.61 | — | -2.96 / +3.43 |
| bif 22 | 0.63 | +0.8 | +2.73 / -2.81 | — | -2.76 / +2.78 |
| bif 44 | 0.24 | -12.1 | +4.82 / -4.95 | — | -7.34 / +7.82 |
| bif 51 | 0.58 | -24.3 | +1.74 / -1.74 | — | -2.75 / +2.85 |
| bif 57 | 0.10 | +1.1 | +3.24 / -4.78 | — | -10.24 / +10.25 |
| bif 60 | 0.56 | -24.6 | +1.15 / -1.17 | — | -2.38 / +2.44 |
| dist 2 | 0.21 | -3.1 | -3.65 / +3.79 | +5.24 / -6.07 | -1.69 / +2.05 |
| dist 17 | 0.53 | -4.0 | -1.49 / +1.50 | +2.08 / -2.22 | -0.63 / +0.69 |
| dist 25 | 0.22 | -4.0 | -0.41 / +0.49 | +0.81 / -0.86 | -0.10 / +0.14 |
| dist 34 | 0.73 | -4.9 | -0.14 / +0.15 | +0.20 / -0.20 | -0.04 / +0.05 |

The sensitivity falls with depth and, in the district, with the Froude number: 10
points per mm at h/w 0.10 (bifurcation 57, outlet 3), 1.2 to 2.9 at h/w 0.56–0.63, 2 to 6
in the district's Fr0_2 series and 0.04 to 0.9 in Fr0_6. The error does the opposite. It
is largest in the deep bifurcation tests, where the sensitivity is smallest, and in the
district it is −3 to −5 points whether the sensitivity is 6 or 0.2 points per mm. The
solver holds the outlets to 0.01–0.1 mm, so outlet precision contributes under a point
anywhere. Li et al. (2021) find up to 46 points at F = 0.2. Their F is
the prototype-scenario Froude number of the bifurcation series; it is not comparable
with our inlet Froude of 0.40 to 0.56.

## 4. The outlet condition: stage against an outflow-only rating

`--outlet-rating-iterations N` reruns each test with every outlet as `NormalDepth`. That
condition is outflow-only (`outflow_only` in the kernels), passing `q = K h^(5/3)` per
unit width at the local depth. K is searched per outlet until each outlet's row-0 depth
equals the measured depth:

1. A fixed-point first step from the stage run's outflow.
2. One probe per outlet (K × 1.15).
3. Newton steps on an affine fit of the depth errors against log K over all rated runs.

The search stops at 0.1 mm. Only the measured outlet depths enter; the compared
outflows never do. This stands in for the facility's weir: one-way, with the depth set
by adjusting the control. The plain per-outlet secant tried first did not converge,
because the outlets are coupled through the fixed inflow (one K moves every depth). Its
rows were discarded.

The table gives the error, then for rated runs the runs to converge and the largest
outlet depth residual. MUSCL uses the stage outlet.

| Layout | Index | h/w | F | Compared | Stage 2 cm | Stage 1 cm | Stage 0.5 cm | MUSCL 2 / 1 / 0.5 cm | Rated 2 cm | Rated 1 cm | Rated 0.5 cm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bif | 2 | 0.18 | 0.54 | QR1 10.2 | +0.4 | +0.2 | — | — / — / — | — | +2.9 (4, 0.01 mm) | — |
| bif | 22 | 0.63 | 0.40 | QR1 5.7 | +0.7 | +0.8 | — | — / — / — | — | +2.5 (4, 0.05 mm) | — |
| bif | 44 | 0.24 | 0.46 | QR1 69.9 | -9.5 | -12.1 | — | -20.8 / -20.5 / — | -3.0 (5, 0.02 mm) | -0.3 (5, 0.05 mm) | — |
| bif | 51 | 0.58 | 0.48 | QR1 78.2 | -19.3 | -24.3 | -27.5 | -32.8 / -35.6 / -31.7 | -8.1 (6, 0.01 mm) | -4.5 (7, 0.01 mm) | -3.3 (7, 0.02 mm) |
| bif | 57 | 0.10 | 0.49 | QR1 62.2 | +0.0 | +1.1 | — | — / — / — | — | +1.3 (1, 0.07 mm) | — |
| bif | 60 | 0.56 | 0.56 | QR1 80.9 | -19.2 | -24.6 | — | -31.5 / -33.5 / — | -10.8 (5, 0.03 mm) | -8.6 (6, 0.05 mm) | — |
| dist | 2 | 0.21 | 0.18 | QR2 22.4 | -2.4 | -3.1 | — | — / — / — | — | -3.8 (5, 0.02 mm) | — |
| dist | 17 | 0.53 | 0.18 | QR2 22.5 | -2.9 | -4.0 | -5.6 | -7.7 / +10.1 / -5.2 | -4.2 (5, 0.09 mm) | -5.2 (5, 0.09 mm) | -6.7 (6, 0.01 mm) |
| dist | 25 | 0.22 | 0.31 | QR2 24.0 | -1.8 | -4.0 | — | — / — / — | — | -3.0 (5, 0.02 mm) | — |
| dist | 34 | 0.73 | 0.34 | QR2 23.0 | -2.5 | -4.9 | — | — / — / — | -2.3 (7, 0.05 mm) | -4.1 (8, 0.04 mm) | — |

F is the inlet Froude number `Q / (w h sqrt(g h))` at the measured inlet depth; h/w is that
depth over the 0.2 m street.

- Bifurcation, 1 cm: the rated outlet removes 98 %, 82 % and 65 % of the error of tests
  44, 51 and 60. The bubble no longer feeds through the outlet. In test 51 it narrows
  from 25 % to 15 % of the width and closes in the last 0.1 m before the end. Along the
  branch the depth dips to 83 mm and recovers to the target 100 mm at the outlet, so the
  closure is forced by the boundary, not reached by mixing.
- With the rated outlet the bifurcation converges under refinement (test 51: −8.1, −4.5,
  −3.3 at 2, 1 and 0.5 cm). With the stage outlet it diverges.
- The district is not explained by the outlet. Rated or stage, QR2 is 2 to 6 points low
  and grows with refinement. QR1 rises by 2.7 points with the rated outlet on test
  17 at 1 cm.
- Small-error tests: bifurcation 57 is unchanged (+1.1 → +1.3). The M1 tests, with equal
  outlet depths and 6–10 % to branch 1, move from +0.2 and +0.8 to +2.9 and +2.5. District
  2 and 25 move from −3.1 and −4.0 to −3.8 and −3.0.
- Gate verdicts at 1 cm, by the harness's own `judge`:

  | Test | Stage | Rated |
  |---|---|---|
  | bif 2, 22, 57 | pass | pass |
  | bif 44 | QR1 −12.1 > 4.6 | hB −2.15 mm > 1.95 (split passes) |
  | bif 51 | QR1 −24.3 > 3.2 | QR1 −4.5 > 3.2 |
  | bif 60 | QR1 −24.6 > 3.2 | QR1 −8.6 > 3.2 |
  | dist 2 | QR3 +4.2 > 2.8 | QR2 −3.8 > 3.5, QR3 +3.1 > 2.8 |
  | dist 17 | QR2 −4.0 > 2.5, QR3 +3.2 > 2.8 | QR1 +3.5 > 2.6, QR2 −5.2 > 2.5 |
  | dist 25 | QR2 −4.0 > 3.2 | pass |
  | dist 34 | QR2 −4.9 > 2.4, QR3 +3.3 > 2.6 | QR1 +2.9 > 2.5, QR2 −4.1 > 2.4 |

## 5. E3: mesh and reconstruction (stage outlet)

Columns "Stage" and "MUSCL" of the table in section 4. Bubble width at its widest, in
branch 1 of test 51 (share of the 0.2 m street, from the saved states):

| | 2 cm | 1 cm | 0.5 cm |
|---|---|---|---|
| first order | 0.20 | 0.25 | 0.33 |
| MUSCL | 0.40 | 0.35 | 0.47 |

Every step that removes numerical diffusion widens the bubble and lowers the lateral
share, in both layouts. Seven of the ten MUSCL runs are also not steady by the harness's measure
(4e-3 to 1e-1 against 1e-3). This is the behaviour Ryckmans, Finaud-Guyot & Soares-Frazão (2026,
J Hydroinf 28(6):649, doi:10.2166/hydro.2026.021) report for SW2D-LEMON, a first-order
HLLC finite-volume code without a turbulence closure, on the Velickovic et al. (2017)
layouts:

- Lateral-street discharge falls with refinement on aligned layouts. Their Table 6, layout
  A, irregular triangles: 2.99 % at 5 cm, 1.30 % at 2 cm, 0.66 % at 1 cm, 0.28 % at
  0.5 cm.
- Aligned quadrilaterals give the least lateral discharge of all mesh types. Table 5,
  layout A at 1 cm: 0.06 % against 0.66 % for irregular triangles.
- Their explanation: "lateral exchanges are weak and likely associated with shear-layer
  development and turbulent effects at intersections. Since no turbulence closure is
  employed … lateral flows and associated recirculation zones are only reproduced
  through numerical artefacts, whose magnitude strongly depends on mesh topology and
  resolution". Rotated layouts, driven by inertia, are far less sensitive.

The harness mesh is aligned squares, the least diffusive case for exchange across a
street. Their streets are 10 cells wide at 1 cm, against 20 here.

The published k-ε results on this data (Li 2021 WRR; Li 2024 WRR: within 2.5 points, 4
at worst, at 40 cells) are the counter-case: with a closure, refinement converges to the
measurement.

## 6. Pattern against Froude number and depth over width

Error at 1 cm with the stage outlet, against h/w (measured inlet depth over 0.2 m) and
the inlet Froude number `Q / (w h sqrt(g h))`:

- Bifurcation. The error is large only where the outlet depths differ (series M2_D and
  M3_E, r = 0.8 and 0.7, QR1 60–80 %) and grows with h/w: test 57 at 0.10 gives +1.1,
  test 44 at 0.24 gives −12.1, and tests 51 and 60 at 0.56–0.58 give −24. The inlet
  Froude number varies little (0.40–0.56) and does not order the errors. M1 series
  (r = 1, QR1 6–10 %) are within a point at any depth, although their outlet re-entry is
  the largest.
- District. QR2 is low at every depth and both Froude numbers (Fr0_2, Fr0_6 series),
  growing with h/w and with refinement.
- The published ±1 mm sensitivity falls with depth; ours does too (section 3). The error
  rises with depth, so it does not follow the boundary sensitivity. A cause that grows
  with h/w on a fixed bed fits weaker friction relative to inertia: the bubble's length
  scales with h / c_f, so a deeper flow carries a separated jet further before friction
  closes it.

## 7. Proposed fix

1. **Outflow-only stage at the Liège outlets (fixes most of the bifurcation).** The
   right model of the facility's outlet is a level that water can only leave over. Two
   ways to get it:
   - In the solver: an outflow-only variant of `OPEN_STAGE`, treated by
     `OPEN_FLUX_MASS_GLSL` as `OPEN_FREE` and `OPEN_NORMAL` already are (an inward flux
     is redone against the wall ghost). One run per test. This is a solver change, so it
     is proposed and not made here. The existing `Stage` does what it is specified to do;
     a sea or river level must admit inflow, so there is no boundary defect to show on a
     minimal case.
   - In the harness, today: `--outlet-rating-iterations 8`. It costs 4 to 8 runs per
     test, so a full bifurcation layout at 1 cm goes from about 1 hour to 5–8 hours. On
     the subset it passes the same three bifurcation tests as the stage outlet, fails
     test 44 on its inlet depth by 0.2 mm instead of its split by 7.6 points, still fails
     51 and 60, and passes one district test instead of none. It is not made the
     default: it is not clearly right as a gate change at that cost. Whether the gated
     run should switch is a decision for the lead, best taken once the solver variant
     exists, since that variant would give the same answer in one run.
2. **A turbulence closure (the rest).** This is the only lever left for the district and
   for the residual bifurcation error, and the mesh study points at it. A depth-averaged
   eddy viscosity `ν_t = α u* h` (Dewals et al. 2023, the closure that did best there)
   adds the shear-layer mixing that numerical diffusion currently fakes. Its measure of
   success: the split converges under refinement in both layouts. A solver change, out
   of scope here.
3. Not recommended: running the gate on a coarser grid. The 2 cm grid scores better for
   the wrong reason, more numerical diffusion.

## What was not measured

- The 0.5 cm grid ran on tests 51 and district 17 only (the plan named 44, 51, 60 and 17),
  and MUSCL with the rated outlet did not run. Both were cut to keep the shared GPU free.
- No turbulence closure was tried (solver change). [Effort 73](../73-eddy-viscosity/results.md)
  did it later: it confirms cause 2 and does not fix every test.
- The rating search uses `NormalDepth`'s `h^(5/3)` law, not a weir's `h^(3/2)`. At a fixed
  depth only K matters, and K is searched, so the law changes nothing at the converged
  point. It would matter for the depth's response to the split during the search.
- Velocities were not compared with the LSPIV data of Li 2022.
