# Rerun at bffcf5f (effort 49 drainage network), compared with 70a6cd4

Repo: `/Users/daniel.kraszewski/work/uninterrupted/flumo/inundation`
HEAD: `bffcf5fd53cb3835d18ad4ee8cfcd8f834fff23e`, which is "Merge pull request #3 from deceris/urban-drainage-hybrid".

New since 70a6cd4: 8 commits, `c3dc44b` … `d1815e4` plus the merge. 19 files changed, +5 214 / −51:

- `inundation/network.py`
- network kernels in `vulkan/shaders/resident.py` and `gpu_resident_batch.py`
- `workflow.py` sidecar reading
- `links.py` `CellLookup`
- `bench/network_cost.py`
- `tests/unit/test_network.py`, `test_gpu_network.py`, `_network.py`, `test_gpu_source_bound.py`
- 4 `decisions.md` entries
- `docs/implementation/49-drainage-network/`

Machine and driver as in `local-run.md`: M1 Max, MoltenVK 1.4.2, native `.venv` with patched `kp`.

Run 2026-12-22 15:14–16:43 CET. No tracked file was edited, nothing was committed.

Tags:

- **[M]**: measured in this run.
- **[D]**: quoted from repo docs.
- **[I]**: my inference.

## 0. Headline

- **`uv sync` was not needed.** `uv.lock` and `pyproject.toml` are unchanged since 70a6cd4. Only `justfile` gained `benchmark-network-cost`.
- **pytest on the GPU (`just test`):**
  - Result: **904 passed, 6 skipped, 0 failed** in 20 m 33 s.
  - At 70a6cd4 it was 826 / 1 / 0 in 12 m 37 s.
  - The 6 skips are the 5 SWMM comparisons (`epaswmm` is not installed in the project venv) and the digitised Test 6 data.
  - The 5 SWMM tests **pass** when `epaswmm` 5.3.0.dev9 is present. In a throwaway CPU venv: `test_network.py` 53 passed in 95 s.
- **Every gate metric is bit-identical to 70a6cd4.**
  - Across the 11 `benchmark-report` suites, **871 numeric and boolean values** are identical, including step counts, volumes and verdicts. Timing fields are excluded.
  - The MUSCL-copy runs of dam break, bowl and open boundary match too: **226 values**, 0 moved.
  - So the network code leaves every run without a network unchanged bit for bit, as the plan required. **Nothing moved; there are no differences to quantify.**
  - The verdicts are therefore the same as in `local-run.md`:
    - `benchmark-report` RESULT: FAIL, only `dambreak_building` (6A first order, G5 peak 0.0714 m).
    - MUSCL fails only open-boundary `order 0.78 < 0.9` and `reflection_rel 0.059`.
- **The SWMM comparison in `49-drainage-network/results.md` reproduces exactly** (§3.3).
- **EA Test 8B could now be built almost as specified**, but not as is. It needs:
  - a per-phase lateral-inflow hydrograph, which the solver has but the workflow does not expose;
  - the EA data, which is not in the repo;
  - acceptance that the manhole is two-way coupled, where the specification says one-way.
- **EA Test 7 still cannot be run as specified.** The network has closed circular and box conduits only. It has no open irregular cross-sections, no rating-curve boundary, no weir, sluice or bridge, and no lateral bank exchange along a line.

## 1. Commands, wall times, logs

Logs and outputs were kept outside the repo. One GPU job ran at a time.

| Job | Command | Wall | Result [M] |
|---|---|---|---|
| pytest | `just test` | 20 m 33 s | 904 passed, 6 skipped, 4 warnings (same 4 as before) |
| SWMM tests, CPU | `python -m pytest -p no:cacheprovider tests/unit/test_network.py` with `epaswmm` 5.3.0.dev9 installed **only in that throwaway venv** | 95 s | 53 passed |
| SWMM metrics, CPU | a script: the tests' own `compare`, `worst` and `peaks`, printed | 119 s | §3.3 |
| benchmark-report | `just benchmark-report --skip-unit-tests` | 3 514 s (70a6cd4: 3 635 s) | 10 PASS, `dambreak_building` FAIL; `report.html` 36.4 MB |
| MUSCL copy | `muscl-batch2.sh`: dam break, bowl, open boundary, with `--repeats 2 --warmup 0`. The copy is outside the repo, fresh from bffcf5f with the same two default flips as in `local-run.md` | 11 / 7 / 472 s | dam break and bowl pass; open boundary exit 1 (the two known gates) |
| network_cost | `-m inundation.bench.network_cost --mesh plain-200x400.parquet --nodes 400` with `--t-end 600 --repeats 2`, then `--t-end 3600 --repeats 3` | 6 s and 28 s | §3.4 |

Comparisons were made with a script, which diffs every leaf of `summary.json` between two run roots and skips only timing keys. ## 2. Gate metrics: 70a6cd4 against bffcf5f [M]

Baseline: the 70a6cd4 `benchmark-report` run in `a directory outside the repo`. It used the same command and arguments (`--repeats 2 --warmup 1`, GIF runs), so this is the like-for-like comparison. The individual runs in `local-run.md` §3 used `--warmup 0`, but they were already shown bit-identical to that report run.

| Suite | Values compared | Identical | Moved |
|---|---|---|---|
| dambreak (Stoker, Ritter) | 34 | 34 | 0 |
| radial_dambreak | 22 | 22 | 0 |
| disconnected_water_body (EA 1, FO + MUSCL) | 94 | 94 | 0 |
| floodplain_depressions (EA 2) | 57 | 57 | 0 |
| momentum_obstruction (EA 3) | 30 | 30 | 0 |
| flood_propagation (EA 4) | 68 | 68 | 0 |
| valley_flooding (EA 5, FO + MUSCL) | 177 | 177 | 0 |
| dambreak_building (EA 6A/6B, FO + MUSCL) | 95 | 95 | 0 |
| parabolic_bowl | 23 | 23 | 0 |
| open_boundary (10 cases) | 167 | 167 | 0 |
| swashes (8 cases, resident backend) | 104 | 104 | 0 |
| **Total, report** | **871** | **871** | **0** |
| MUSCL copy: dambreak | 34 | 34 | 0 |
| MUSCL copy: parabolic_bowl | 23 | 23 | 0 |
| MUSCL copy: open_boundary | 169 | 169 | 0 |
| **Total, MUSCL** | **226** | **226** | **0** |

So every row of the gate table in `local-run.md` §3 holds unchanged at bffcf5f, to the last bit. That covers:

- Ritter front 0.1393; bowl 0.17270; M2 1.323 %
- EA 6A first order G5 peak 0.07144 m (the only failure); 6B 1.6914 m
- EA 5 arrivals; EA 4 drift 2.29e-8
- EA 2 and EA 3 depths
- SWASHES on the resident backend
- the MUSCL open-boundary order 0.7754 and reflection 0.05876

**Not re-run at bffcf5f** (not requested):

| Item | Expectation [I] |
|---|---|
| SWASHES on the `baseline` backend | Unaffected: the network is resident-only (`NETWORK_BACKENDS = {gpu_resident_batch}`) |
| Lake at rest | Code path unchanged without a network; the pytest lake-at-rest checks passed |
| Grid convergence | Same harness as the report suites, which are bit-identical |
| MUSCL EA 2, 3 and 4, radial | Same reasoning |

Wall times differ only by noise: report 3 514 s against 3 635 s. The pytest suite grew by about 8 minutes, from the 28 new GPU network tests and the network host tests.

## 3. The new capability: drainage network (effort 49)

### 3.1 What it is [D, checked in code]

`inundation/network.py` is the float64 reference and the reader. The five `NETWORK_*_GLSL` kernels in `vulkan/shaders/resident.py` run inside the `gpu_resident_batch` step, after links. They use **SWMM's dynamic-wave node-link equations** with one explicit update per solver step.

**Inputs.** Two sidecars beside the mesh, `<mesh>.nodes.csv` and `<mesh>.conduits.csv`. You can also set `WorkflowConfig.network_source`; `use_network=False` turns it off. Nodes are placed on cells by mesh `id` or by x/y.

| Aspect | What exists |
|---|---|
| Node types | `manhole`, `outfall` (`NODE_MANHOLE`, `NODE_OUTFALL`). Storage = shaft `area_m2` (default SWMM's 1.167 m²) plus half of each conduit it ends. Rim defaults to the cell's bed |
| Outfall types | `free` (takes the lower of critical and normal depth); `cell` (discharges onto its mesh cell and can back water up from it); `stage` (constant `stage_m` per node for the whole run; `set_network(stage=)` can replace it per run, **not per phase**). One conduit per outfall |
| Conduits | `circular` (diameter) and `box` (width × height); length, `offset_in` / `offset_out`, Manning n (default 0.013), entry and exit losses `ke_in` / `ke_out`, `flap` gate |
| Momentum | SWMM form: semi-implicit friction and local losses, partial inertial damping (`NETWORK_DAMPING_FROUDE` 0.5), upstream area weighting following the flow, SWMM normal-flow limit; one explicit update from the heads at the step start (SWMM iterates instead) |
| Pressurisation | **Preissmann slot of constant 1 % of the width** (`NETWORK_SLOT_FRACTION`), not SWMM's Sjöberg slot. Node volume is the state; depth follows by guarded Newton to 1e-13 |
| Surcharge and flooding | Water above the rim (or above the street's level when the street is over the rim) floods onto the node's cell. A drowned manhole stands at the street's level. There is no ponding on the node. Outputs give flooding seconds and the first flooded time |
| Inlets (street to pipe) | Per manhole: weir over `inlet_perimeter_m` (C_w 0.4) or drowned orifice through `inlet_area_m2` (C_o 0.6), whichever is smaller. Capped at `NETWORK_HELD_FRACTION` of the cell's water above the rim. Inlets on one cell are scaled down together. A manhole **without** an inlet lets water out but none in |
| Lateral inflow | Solver API `set_network_inflow(per-node m³/s)`, constant until set again. **Not exposed in `SimulationPhase` or `WorkflowConfig`**: a workflow run has no lateral inflow [V, grep] |
| Time step | The network's bound (0.9 of the wave crossing time, using the slot celerity when full) only ever shortens the surface step. Conduits that would force a step under 0.2 s are lengthened (`network_lengthen_step_s`); SWMM uses the open-channel speed for this instead |
| Backends | `gpu_resident_batch` only. Deterministic (bit-identical repeats). Compensated volume pairs. Without a network the run is bit-identical (confirmed above) |
| Outputs | `network_volumes_m3` per snapshot (held; cumulative lateral, taken, returned, out). Per node: peak depth, taken, returned, outfall volume, flooding seconds, first-flooded time. Per conduit: peak flow, peak fill. Node and conduit ids. There are **no node depth or conduit flow time series** in `WorkflowResult`; only peaks and per-snapshot totals |
| Not in v1 (plan, "Left out") | Pumps, weirs, orifices, storage units; other pipe shapes; subcatchment rain; infiltration into pipes; MUSCL interplay beyond what links handle; HEC-22 inlet ratings |

### 3.2 Validation that exists

1. **Float64 reference against SWMM 5.3** (`epaswmm` 5.3.0.dev9), in `tests/unit/test_network.py`.
   - Setup: dynamic wave at 0.5 s, slot surcharge, minimum node area, 1 h runs, compared every 60 s.
   - **Pipes only, with dry streets.** The GPU kernels are not compared with SWMM directly; the reference stands in between.
2. **GPU kernels against that reference**, in `tests/unit/test_gpu_network.py` (28 tests, in pytest, they need Vulkan):
   - seven pipe and street-exchange cases within 2e-5 m depth;
   - volume tallies closing to the compensated pairs;
   - still water at a stage or under a lake staying still;
   - bit-identical repeats;
   - the dt bound;
   - runs without a network, or with one that moves nothing, are bit for bit the same.
3. **Coupled balance through the workflow.** The balance closes at every snapshot, and street plus network close together to about 1e-6 of the volume moved.
4. **Robustness (results only, not in pytest):** 60 random networks stayed finite and closed to 2e-13 m³.

### 3.3 The five SWMM networks: measured here [M] against the docs and the test tolerances

All metrics are fractions of SWMM's largest value:

- **worst**: the largest difference over the hour.
- **peak**: the largest difference between the two series' peaks.

| Network | Flow worst | Depth worst | Flow peak | Depth peak | Flooded m³ | Volume gap m³ | Test asserts | Docs (49) |
|---|---|---|---|---|---|---|---|---|
| Chain: 3 × 100 m, 0.5 m pipes, 0.5 %, 0.15 m³/s pulse | 2.17 % | 2.59 % | 0.07 % | 0.05 % | 0 | 2.9e-12 | worst < 3 % / 3 %, flow peak < 1 % | 2.2 / 2.6 / 0.1 / 0.0 % |
| Surcharge: 0.4 m pipes at twice capacity (0.35 m³/s) | 3.90 % | 3.38 % | 1.04 % | 1.21 % | 121.7 | 2.0e-12 | worst < 5 %, peaks < 2 % | 3.9 / 3.4 / 1.0 / 1.2 %, 121.7 |
| Tree: two branches with drops into a 1 m × 0.8 m box trunk, entry and exit losses | 4.31 % | 6.54 % | 0.16 % | 0.11 % | 0 | −1.1e-12 | worst < 8 %, flow peak < 1 %, depth peak < 3 % | 4.3 / 6.5 / 0.2 / 0.1 % |
| Backwater: stage outfall 0.9 m above invert | 8.40 % | 4.30 % | 0.12 % | 0.52 % | 0 | −1.3e-12 | 300–1 800 s: depth ±8 mm, flow ±2 l/s; whole hour depth ±5 cm, flow ±10 l/s (absolute) | 8.4 / 4.3 / 0.1 / 0.5 % |
| Backwater with flap | 3.79 % | 2.17 % | 0.12 % | 0.52 % | 0 | −1.2e-12 | same | 3.8 / 2.2 / 0.1 / 0.5 % |

Max settled (300–1 800 s) depth difference in both backwater cases: 5.7 mm against the 8 mm tolerance.

**Is it in pytest?**

- Yes: 5 test functions (6 with the flap parametrisation), decorated `needs_swmm`.
- They **skip unless `epaswmm` is importable**, and it is not a project dependency, so they skip in the dev container and in the repo's `.venv`. That is 5 of my 6 skips.
- Effort 49 records them as passing "when run with `epaswmm`"; I confirmed that.
- **In normal CI the SWMM comparison does not run** [I].

### 3.4 Cost probe [M]

There is no Kłodzko mesh on this machine, so the probe ran on the 80 000-cell flat EA 4 plain:

- 20 × 20 grid tree, 401 nodes, 400 conduits of 0.30–1.16 m
- every manhole with an inlet
- 50 mm/h rain for 1 h

| Run | Steps | ms per step (best of 3) | Network held / taken / out |
|---|---|---|---|
| No network | 2 071 | 1.437 | – |
| Network | 2 152 | 2.429 | 3 314 / 6 016 / 2 703 m³ |

- **+0.99 ms per step (+69 %).** The 10-minute run gave +1.28 ms (+89 %) over 370 steps.
- Effort 49 reports **+0.32 ms (+9.3 %)** on Kłodzko: 491 k cells, M1 Pro, 3 026 nodes.
- On this small mesh the network's fixed dispatch cost is a large share of a short step, so the percentages can't be compared.
- The absolute extra time here is about 3× the documented 0.32 ms. This is a different machine (M1 Max) and a different mesh, with fewer steps, so I can't call it a regression [I]. A probe on the Kłodzko mesh would settle it.
- The network also shortened the run's steps here (2 071 → 2 152), unlike on Kłodzko.

### 3.5 What is **not** validated

- **Street exchange against anything external.** Inlet weir and orifice, flooding back, drowned manholes and cell outfalls are checked only against the repo's own float64 reference and against invariants (still water, closing balance). Effort 49 says it itself: "SWMM's comparison covers the pipes with dry streets only."
  - There is no comparison with a coupled 1D–2D code, laboratory data or an EA benchmark.
  - The inlet coefficients are generic.
- **Network size and topology.**
  - The SWMM networks have at most 6 nodes and 5 conduits.
  - There are no loops, pumps or storage units.
  - There is no network of city size against SWMM. The Kłodzko 3 026-node grid is a synthetic cost probe with no reference.
- **High surcharge.** The constant 1 % slot differs from SWMM's Sjöberg slot at high surcharge. Only one surcharge case is compared (pipes at about twice capacity).
- **Short conduits.** Lengthening differs from SWMM's (slot speed against open-channel speed). It is not compared with SWMM.
- **Combinations not tested:**
  - network + MUSCL
  - network + open boundaries, atmosphere or infiltration
  - NVIDIA timing (phase 4 not started)
- **Two-way exchange through a grate.** Water can go back up an inlet only through the rim and flood logic. A manhole without an inlet never takes water in.
- **Real data.** The pipe network data is synthetic. There is no field case and no observations.

### 3.6 Could EA Test 8B now be run as specified?

Specification, from SC120002 §4.10, pp. 109–115, App. A.9, and `ea-sc120002.md`:

- Test 8A's site and DEM at 2 m, with buildings and two-class roughness.
- A **1 400 mm circular pipe**, about 1 070 m long, invert 2 m below ground.
- **One manhole** of 1 m² at 467 m, rim 31.46 m.
- **Upstream inflow hydrograph**: 1.6 m³/s base, up to about 6.3 m³/s at about 120 min.
- **Free outfall** downstream; no rain; 5 h.
- Outputs: manhole discharge every 30 s (packages 4 954–5 840 m³ in total), levels and speeds at 9 points.
- "The surface flow is assumed not to affect the manhole outflow."

| Requirement | Status at bffcf5f |
|---|---|
| Circular 1.4 m pipe, ~1 070 m, invert 2 m below ground | ✓ `circular`, any diameter, offsets, Manning n. Three nodes and two conduits (467 m + ~603 m); "the course of the pipe is irrelevant" |
| Manhole 1 m², rim 31.46 m, linked at one point | ✓ `area_m2` = 1, `rim` = 31.46. Water above the rim floods onto its cell. With no inlet it never takes street water back, which matches the packages that show no backflow; some packages show −0.35 m³/s |
| Upstream inflow hydrograph | ⚠ The solver has `set_network_inflow` (piecewise constant, set between `run()` calls). **The workflow and `SimulationPhase` have no network inflow.** A harness would drive the solver directly, as `parabolic_bowl.py` and `network_cost.py` do, or the workflow would need a per-phase `network_inflow` (a small code change). Workaround: a sealed upstream node fed by an inlet from a walled source cell, which is hacky [I] |
| Upstream end not a manhole | ⚠ Every non-outfall node is a manhole with a rim. Give the inflow node a very high rim so it never floods [I] |
| Free outfall | ✓ `free` |
| "Surface does not affect the manhole outflow" | ✗ as stated. The coupling is two-way: once the hollow fills above 31.46 m, the street level over the rim limits flooding (a drowned manhole stands at street level). The packages were also coupled, so this is arguably the realistic variant, but it is not the one-way specification. It could be imitated by putting the manhole on a cell that never ponds, but that misplaces the flood |
| Buildings, 2 m grid, two roughness classes, 5 h, no rain | ✓ Building cells (holes or `building_id`), per-cell Manning column, closed boundaries |
| Manhole discharge time series every 30 s | ✓ indirectly. With one manhole, the difference of `network_volumes_m3` "returned" between snapshots at `output_interval_s` = 30 gives the discharge. Its total compares directly with Table 4.11. There is no per-node time series |
| Point levels and speeds every 30 s | ✓ from depth and momentum snapshots (`capture_momentum_snapshots`) |
| Dataset | ✗ The Test 8 data (DEM, buildings, land cover, `Test8B-pipe-inflow.csv`, output points) is **not in `benchmark_assets/`** |

**Verdict [I]:** 8B is now runnable with the real 1D pipe instead of `ea-sc120002.md`'s prescribed point source. Three things are needed first:

1. the EA data;
2. a way to feed the inflow hydrograph: a harness that drives the solver directly, or a per-phase workflow field;
3. acceptance that the manhole link is two-way.

It would also be the first external test of the street exchange (the flooding half only).

### 3.7 Could the 1D river of EA Test 7 be run?

Test 7 specification: about 20 km of River Severn as 1D cross-sections M013–M054 (irregular chainage and elevation sections, n = 0.028). Further requirements:

- An upstream inflow hydrograph and a **downstream rating curve**.
- 1D–2D linking by **bank and embankment overtopping along lines**.
- A culvert, a 10 m sluice, a 40 m bridge opening.
- Floodplains at 20 m; 72 h.

| Requirement | Status |
|---|---|
| Open channel of irregular cross-section | ✗ Only closed `circular` and `box` conduits. A tall `box` approximates a rectangular channel, but not the surveyed sections, and the slot sits above its crown |
| River–floodplain exchange along the banks | ✗ Exchange is per node: inlet weir or orifice into the node, and flooding over the rim. There are no lateral weirs along a reach. Many nodes with perimeter inlets could approximate bank overflow, but inflow back from the floodplain to the river would go through inlets with a held cap and no head-based two-way weir |
| Downstream rating curve | ✗ The network has no rating-curve outfall (free, cell or constant stage only), and the 2D boundaries have no rating curve either (`decisions.md`: "no stretch-wide rating curve"; `NormalDepth` is the nearest) |
| Sluice, bridge, culvert | Culvert: ✓ via links (effort 35) or a network conduit. Sluice and bridge: ✗ (no weirs or orifices in the network) |
| Upstream inflow hydrograph | Same gap as 8B (no workflow lateral inflow); or a 2D `Inflow` boundary |

**Verdict [I]:** Test 7 cannot be run as specified, as 1D river plus 2D floodplain. The feasible variant is **fully 2D**, with the river channel in the mesh:

- `Inflow` boundary upstream;
- `NormalDepth` instead of the rating curve downstream;
- culvert as a link;
- sluice and bridge as mesh openings.

SOBEK ran it fully 2D at 10 m in the report. The effort-49 network adds nothing essential to Test 7.

## 4. Not run, and why

| Item | Why |
|---|---|
| `network_cost` on the documented Kłodzko mesh (491 k cells) | Mesh not on this machine; a substitute mesh was used (§3.4) |
| SWMM tests in the repo `.venv` or the dev container | `epaswmm` is not a project dependency; I installed it only in a throwaway venv, so the project env is unchanged |
| SWASHES on `baseline`, lake at rest, grid convergence, MUSCL EA 2/3/4 and radial at bffcf5f | Not requested; the code paths are bit-identical per §2 [I] |
| NVIDIA | No NVIDIA GPU here |
| EA 8B or 7 trial runs | No data; would need new harness code inside the repo, which is out of bounds |
