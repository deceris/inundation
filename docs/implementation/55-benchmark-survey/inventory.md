# 01: What the inundation repo has today for validation (inventory)

Repo: `/Users/daniel.kraszewski/work/uninterrupted/flumo/inundation`, HEAD `70a6cd4` (branch `main`).
Surveyed 2026-12-22. Read-only: nothing in the repo was edited.

Labels used below:

- **[V]**: I checked it myself (read the code, ran it, or listed the files).
- **[D]**: quoted from the repo docs (ledger, `results.md`, harness `.md`). I did not re-measure it.
- **[I]**: my inference.

---

## 0. TL;DR

- There are **12 benchmark harnesses** under `inundation/bench/` [V]:
  - lake at rest
  - Stoker/Ritter 1D dam break
  - radial dam break
  - Thacker parabolic bowl
  - SWASHES (8 cases)
  - open-boundary analytical suite (10 cases)
  - EA SC120002 Tests 1, 2, 3, 4, 5, 6A and 6B
  - a grid-convergence driver
- The docs say every one of them passes. The exception is **EA Test 6A at first order**, which fails one gate: the first peak at G5 is 0.071 m against a band of 0.08 to 0.125 m [D].
- **None of the solver runs are in the pytest suite as CPU tests.** Every harness needs Vulkan (MoltenVK on the Mac host, or NVIDIA).
  - The `tests/unit/test_bench_*.py` files test only the harness logic: loaders, analytical references and the gate functions.
  - A handful of GPU pytest tests do run the solver against references: the parabolic bowl, MUSCL order, a float64 step-parity check, atmosphere, links and infiltration. They skip when no Vulkan device is present.
- **What I measured:** pytest, CPU only, in a throwaway venv outside the repo without `kp` (Kompute). Result: **489 passed, 259 skipped, 1 failed, 2 collection errors**.
  - The 1 failure and the 2 errors all come from `kp` not being installed. None of them is a real defect.
  - Every `test_bench_*` harness test passed, including SWASHES. One test skipped because the digitised Test 6 laboratory data is absent.
  - **No solver benchmark was run.** All of them need a GPU, the dev image `deceris-inundation:dev` is not built on this machine.
- **EA SC120002 coverage:** Tests 1 to 6B are present. **Tests 7 (river–floodplain 1D–2D linking), 8A (rain plus point source, urban) and 8B (surcharging sewer) are absent.** These are the natural next candidates, because the solver already has rain, sources, buildings and culvert links.
- **`bench-report/deceris-inundation-benchmark_report.html` is stale** [V]. It was generated on 2026-09-09, covers only 5 suites (dam break, radial, EA 2, 3 and 4) and shows "211 passed" unit tests. It predates efforts 24 onwards, as well as SWASHES, the bowl, open boundaries and EA 1, 5 and 6.

---

## 1. Benchmark inventory

Common facts for all rows unless a row says otherwise:

- Harness: `inundation/bench/<module>.py`. Spec: the sibling `.md` file.
- Ledger: `docs/implementation/benchmark.md`.
- Default backend: `gpu_resident_batch`, first order.
- "pytest" says what `tests/unit/` covers. **Harness-logic** means CPU tests of loaders, references and gates with no solver run.
- "By hand" means a `just benchmark-*` recipe or `python -m`, which also runs from `just benchmark-report` if the suite is in `report.py` `SUITES`.

### 1.1 Analytical and verification cases

| # | Name / module | Physics exercised | Reference | Scientific source | Metric : gate | Where | pytest? |
|---|---|---|---|---|---|---|---|
| 1 | Lake at rest, `lake_at_rest.py` | Well-balancing (C-property) over a Gaussian bump. Variant A fully wet, variant B partly dry. Minimal (1e-4) and production (0.035) friction. | Exact: u = 0 | Standard C-property test (Audusse et al. hydrostatic reconstruction, effort 17) | max \|u\|. **Not a hard gate**: it only prints an "ESCALATION" flag if max \|u\| > 0.01 m/s on production friction (`ESCALATION_MAX_ABS_U`, line 43) [V] | `docs/implementation/00-lake-at-rest/`, `17-audusse-…`; `just benchmark-lake` | Harness: no. The lake-at-rest property is asserted inside GPU tests (e.g. `test_gpu_muscl.py::test_a_lake_stays_at_rest_over_a_bumpy_bed`, `test_gpu_atmosphere.py`). Not in `report.py` SUITES [V] |
| 2 | 1D dam break, `dambreak.py`, cases `stoker` and `ritter` | Shock and rarefaction (wet bed); dry-bed front | Closed form | Stoker (1957) wet bed; Ritter (1892) dry bed | L1 rel depth ≤ 0.05; Ritter front rel ≤ 0.15; volume drift ≤ 1e-5; determinism ≤ 1e-5 [V spec] | `13-analytical-dambreak/`; `dambreak.md` | Harness-logic: `test_bench_dambreak_analytical.py` checks the Ritter and Stoker formulas, including Rankine–Hugoniot. **No `just benchmark-dambreak` recipe exists**, although `dambreak.md` documents one (see §3). Runs through `just benchmark-report` |
| 3 | Radial dam break, `radial_dambreak.py` | 2D cylindrical bore; grid-orientation isotropy | Fine 1D axisymmetric FV solve (`common.solve_radial_dambreak`, HLL + SSP-RK2, 2000 cells). **Another model, not exact** | Classic circular dam break (Toro-style); no specific dataset | L1 rel ≤ 0.10; front rel ≤ 0.05; isotropy spread ≤ 0.08; volume ≤ 1e-5; determinism ≤ 1e-5 | `14-radial-dambreak/`; `just benchmark-radial-dambreak` | Harness-logic: `test_bench_radial_dambreak.py` |
| 4 | Thacker parabolic bowl, `parabolic_bowl.py` | Repeated wetting and drying; moving shoreline; frictionless planar oscillation (2D) | Exact | Thacker (1981), J. Fluid Mech. 107 | Mean depth L1 rel < 0.18 at nx = 200; film speed max < 1.0 m/s; volume drift < 1e-7 (`parabolic_bowl.py:43-46`) [V] | `just benchmark-bowl`. Results are only in effort 24 and 34 tables (no folder of its own) | **Yes (GPU):** `test_gpu_parabolic_bowl.py` has 2 tests, error against the exact solution and film stability over 3 periods. Also `test_bench_parabolic_bowl.py` (CPU) |
| 5 | SWASHES, `swashes.py`, 8 cases | 1D bumps (subcritical, transcritical, with shock); emerged-bump lake at rest; MacDonald long subcritical and short transitional with shock (friction, steady); Thacker 1D; Thacker 2D planar | The SWASHES 1.05.00 binary (`swashes==1.5.0` extra), evaluated at the cell centres | Delestre et al. 2013, doi:10.1002/fld.3741. SWASHES ids 1111, 1112, 1113, 1115, 1212, 1222, 1411, 2112 | Per case (depth L1, q L1, mass), from `swashes.py` CASES [V]: bump sub 2e-3 / 2e-3 / 5e-4; transcrit 1e-2 / 2e-3 / 5e-4; shock 1.5e-2 / 1e-2 / 5e-4; lake 1e-5 / 1e-5 (max \|hu\|) / 1e-5; MacDonald long 1.5e-2 / 1.5e-2 / 5e-4; MacDonald short 1e-2 / 1e-2 / 5e-4; Thacker 1D 7e-2 / – / 1e-5; Thacker 2D 0.35 / – / 1e-5 | `31-swashes/`; `just benchmark-swashes` | Harness-logic: `test_bench_swashes.py` (skips without the extra). **Passed in my run** [V] |
| 6 | Open-boundary suite, `open_boundary.py`, 10 cases | Uniform flow against Manning; Ritter through a cut against a longer channel; Stoker through free outflow (reflection); lake at rest under a stage boundary; M1 and M2 backwater curves; two-basin one-way coupling | Analytical (Manning normal depth, Ritter, gradually-varied-flow ODE) or self-consistency (a longer domain, the whole channel) | Textbook open-channel hydraulics; no external dataset | Uniform depth < 1 %, order ≥ 0.9, discharge < 1e-3; Ritter cut < 1e-3 m with the wall control ≥ 0.1 m; Stoker free reflection < 5 %; lake level < 1e-4 m and speed < 1e-3 m/s; backwater < 1.5 %; basin volume < 1e-6, depth < 1 %, outflow < 2 %; balance < 1e-7; clamp < 1e-9 (`open_boundary.py:63-117`) [V] | `29-open-boundaries/`; `just benchmark-open-boundary` | GPU tests `test_gpu_open_boundaries.py` and `test_gpu_open_ghost.py`; CPU tests `test_open_boundaries.py` |
| 6b | Steady flat channel (effort "21-open-boundaries") | Inflow q plus a depth outlet; steady uniform state | Exact h = H, hu = q | none | \|hu−q\|/q < 1e-2; \|h−H\| < 5e-3 m; mass < 1e-4 [D] | `docs/implementation/21-open-boundaries/results.md` | **The `just benchmark-open-channel` recipe it quotes does not exist, and I found no open_channel module** [V]. The case is probably folded into the tests or into `open_boundary.py` [I] |
| 7 | Grid convergence, `grid_convergence.py` | Observed order for Stoker, Ritter, radial and EA Test 4 depth, speed and arrival | The references of rows 2, 3 and 9 | none | Reports observed order and monotonicity; no pass/fail gate [D] | `19-grid-convergence/`. No just recipe [V] | No. Order is also checked in `test_gpu_muscl.py::test_a_smooth_wave_converges_at_the_scheme_s_order` (GPU) |
| 8 | Float64 step parity, `tests/unit/_cpu_step.py` | One Heun step: fluxes, wet/dry, CFL bound, high bed datum | A float64 CPU mirror of the scheme (self-consistency or verification) | none | Depth 2e-6 m, momentum 2e-5, CFL 1e-4 rel; 5e-6 / 6e-7 at a 300 m datum [D, effort 24] | `24-solver-accuracy-fixes/` | **Yes (GPU):** `test_gpu_step_parity.py`, 30 parametrised cases |

### 1.2 UK Environment Agency SC120002 (Néelz and Pender 2013) cases

Reports, linked and not kept in the repo: [SC120002](https://assets.publishing.service.gov.uk/media/6033a943d3bf7f721f4b0d49/_SC120002_Benchmarking_2D_hydraulic_models_Report.pdf) and [RD-51](https://www.hec.usace.army.mil/software/hec-ras/documentation/RD-51_Benchmarking_2D.pdf).

The report's table of contents gives these printed start pages:

| Test | Title | Page |
|---|---|---|
| 1 | Disconnected water body | 18 |
| 2 | Floodplain depressions | 22 |
| 3 | Obstruction | 36 |
| 4 | Flood propagation | 40 |
| 5 | Valley flooding | 51 |
| 6 | Dam break | 68 |
| 7 | River–floodplain linking | 83 |
| 8A | Rain plus point source, urban | 99 |
| 8B | Surcharging sewer | 109 |

I read this from the TOC via `pdftotext` [V]. Figure 4.25, which Test 6 compares against, is on **PDF page 80** [V].

Datasets: `benchmark_assets/Test{1..6} dataset 2010/` [V]. The May-2010 EA distribution is tracked in git.

| Test | Module / recipe | Physics | Reference used | Gates (from the harness spec) [V] | Effort | pytest |
|---|---|---|---|---|---|---|
| **EA 1** Disconnected water body | `disconnected_water_body.py` / `just benchmark-water-body` | A level (`Stage`) boundary fills and drains a depression; wetting and drying over a sill | Report text (peak ≈ 10.35 m, packages end up to 0.01 m above the sill) plus the sill computed from the bed | Peak ±0.01 m; final 0.005 m below to 0.01 m above the sill; two points agree to 2 mm; sill vs the report's 10.25 m within 5 mm; balance 1e-6; positivity; bit-identical repeats | 38 | Harness-logic, 7 tests |
| **EA 2** Floodplain depressions | `floodplain_depressions.py` / `just benchmark-depressions` | Slow inflow over a 16-depression "egg box"; disconnected ponds; wetting and drying | **Terrain-derived bounds only** (sill, storage capacity). Package results are not compared | Volume ≤ 2e-4; above sill ≤ 0.03 m; capacity ratio ≤ 1.0; ponded fraction ≥ 0.90; far column dry ≤ 0.05 m; determinism 1e-4 | 15 | Harness-logic |
| **EA 3** Momentum over an obstruction | `momentum_obstruction.py` / `just benchmark-obstruction` | Inertia: a bore overtops the crest | **Qualitative**, against a paired still-water control (decision "Momentum-obstruction benchmark") | Volume 5e-5; Point 1 ponded ≥ 0.05 m; ponds below the crest by ≥ 5 mm; Point 2 ≥ 0.02 m; control Point 2 ≤ 0.005 m; determinism 2e-3 | 16 | Harness-logic |
| **EA 4** Flood propagation | `flood_propagation.py` / `just benchmark-propagation` | Front celerity over a flat dry plain, with friction | **Another model**: a 1D axisymmetric radial-inflow solve (`common.solve_radial_inflow`) | Arrival rel ≤ 0.15; depth L1 ≤ 0.10; speed L1 ≤ 0.25 (points 2–6 at 2 h); isotropy ≤ 0.02 m; volume 5e-5; determinism 1e-4 | 18, 19 | Harness-logic |
| **EA 5** Valley flooding | `valley_flooding.py` / `just benchmark-valley` | Dam-failure wave down a 17 km real DEM (7 643 cells at 50 m) | **Report prose ranges**: arrival at P5 "almost 3 h"; peak speed 1.5–2.2 m/s at P4 and 1.2–1.6 m/s at P7 | P5 arrival 2.5–3.5 h; speed P4 1.36–2.42 and P7 1.09–1.76 m/s (the report ranges widened by 10 %); volume 1e-6; pond speed < 0.01 m/s; bit-identical. **Peak and final levels are not gated** | 39 | Harness-logic, 7 tests |
| **EA 6A / 6B** Dam break past a building | `dambreak_building.py` / `just benchmark-dambreak-building` | Soares-Frazão and Zech (2002) isolated building: shock, hydraulic jump, wake | Values **read off Figure 4.25** (G6 level at 7 times; arrival and first peak at G5). Optional RMS against digitised lab levels at G2, G4 and G5, **not gated** | 6A: G6 level ±0.02 m; G5 arrival 3–5 s; G5 first peak 0.08–0.125 m; volume 1e-6; bit-identical. 6B: volume, positivity and repeats only | 40 | Harness-logic, 7 tests. 1 skipped: `benchmark_assets/Test6 dataset 2010/digitised/` is gitignored and **absent on this machine** [V], so the lab RMS scoring cannot run here |
| EA 7 River–floodplain linking | none | 1D–2D linking | | | | **Not implemented, not planned in the roadmap** [V] |
| EA 8A Rain plus point source, urban | none | Direct rain, buildings, point source | | | | **Not implemented** [V] |
| EA 8B Surcharging sewer | none | Sewer–surface exchange | | | | **Not implemented** [V] |

Every EA harness runs at first order and at MUSCL (`--reconstructions`), except Tests 2, 3 and 4. Those have no switch, per effort 34 [D].

### 1.3 Feature checks that are not scientific benchmarks

These are verified against analytical relations or float64 references in GPU tests, or against field data on real sites. They are not recognised benchmark datasets.

- **Culvert links (effort 35):**
  - `test_gpu_links.py`, 11 tests: steps against a float64 reference; levels equalise; a flap holds back reverse flow; a drowned pipe runs at its barrel rate.
  - Fixture: `tests/unit/assets/embankment/` [V].
  - Field check: Cronenberg (no observation, and the diameter is a placeholder) [D].
- **Infiltration and Horton decay (36, 37):** checked against a float64 reference to 2e-6 m and against the closed form within 0.2 % [D].
  - Cronenberg pond volume compared with the city's 43 869 m³ and the state map's 42 957 m³ [D]. That is a field comparison, not a benchmark.
- **Atmospheric forcing (46):**
  - wind setup at 1.0001 of τ/(ρ g h)
  - pressure gradient at 0.9993 of g dψ/dx
  - the inverse-barometer level holds still to under 8e-7 m

  These are in `test_gpu_atmosphere.py`, 8 tests [D/V names].
- **Level rise (41), roof rain (47), source dt bound (48):** volume balance and bit-identity checks only [D].
- **Nysa, Świnoujście, Szczecin and Cronenberg runs:** performance, stability and mass balance on real terrain. They have **no observations** (stated explicitly in 34 for Nysa) [D].

---

## 2. Status of each item, and where docs and code disagree

### 2.1 Status (all **[D]**: from the ledger and `results.md`, on MoltenVK on an M1)

| Item | Ledger status | Headline numbers from the docs |
|---|---|---|
| Lake at rest | passing | max \|u\| 4.7e-5 to 9.0e-5 m/s (`00-…/results.md`); effort 24 says about 5× lower since |
| Stoker / Ritter | passing | L1 0.0077 / 0.0086; Ritter front 0.129 (13.9 % after effort 24, against the 0.15 gate: **little headroom**). MUSCL L1 0.15 % / 0.20 %, but the front is still 13.4 % |
| Radial | passing | L1 0.051; front 0.017; isotropy 0.000; drift 3.8e-8 |
| Parabolic bowl | (no ledger row) passing | Depth L1 mean 17.3 % first order against the 18 % gate (**very little headroom**); 3.1 % MUSCL |
| SWASHES | passing, 16 of 16 runs (2 backends) | Bumps depth L1 7.4e-4 to 4.9e-3; MacDonald 3.0e-3 to 6.1e-3; Thacker 1D 3.5e-2, 2D 0.23 (resolution-limited: 0.43, 0.24 and 0.13 at 50², 100² and 200²) |
| Open-boundary suite | done, passing at first order | Uniform 0.38 %; M2 1.32 % against the 1.5 % gate; basins 0.67 %. **With MUSCL, 2 gates fail**: uniform order 0.78 < 0.9; Stoker reflection 5.9 % > 5 % (`34-muscl/results.md`) |
| EA 1 | passing | Final level 1.6 mm (first order) and 8.4 mm (MUSCL; 1.8 mm since commit `64d9f40`) above the sill, against the 10 mm gate |
| EA 2 | passing | 11/16 ponded; above sill 0.007 m; drift now 3.1e-9 (effort 24) |
| EA 3 | passing | Point 2 0.047 m; control 0.000 m |
| EA 4 | passing | Arrival err 0.063 (0.059 after effort 24); depth L1 0.026; speed L1 0.013. The front is 4–6 % early; convergence shows this is discretisation error |
| EA 5 | passing | P5 arrival 3.33 h, at the late end of "almost 3 h ±30 min"; P4 1.71 m/s; P7 1.53 m/s |
| EA 6A / 6B | **second order passes; first order fails one gate** | 6A first order G5 first peak 0.071 m < 0.08 m. Lab RMS G2/G4/G5: 0.039/0.020/0.013 m (first order), 0.049/0.025/0.014 m (MUSCL). The G2 hydraulic jump is mistimed: 10 s (first order) and 27 s (MUSCL) against 14–18 s in the lab |
| Grid convergence | done | Order 0.65–0.85 on discontinuous cases, about 1–1.5 on Test 4 |
| NVIDIA production path | **not run** | Roadmap priority 1: "Run the unit and gate suites on the NVIDIA production path". Effort 24 says "NVIDIA still to run". Effort 44 ran the gate suite on a GTX 1660 SUPER, but only as a "same verdicts" regression check [D] |
| MUSCL as default | undecided | Roadmap priority 2; `decisions.md` "MUSCL is an option…" |

There are no `xfail` markers anywhere in `tests/` [V]. The `skip` markers are only environmental:

- `requires_vulkan`
- `requires_ea_dataset`
- the swashes extra
- `importorskip` for pyarrow, shapely, geopandas and hilbertcurve
- the digitised-data skip in `test_bench_dambreak_building.py:149`

There are no TODO or FIXME markers in `inundation/` or `tests/` [V].

### 2.2 Places where the docs and the code or other docs disagree [V]

1. **`inundation/bench/dambreak.md`** documents `just benchmark-dambreak`. **There is no such recipe in `justfile`.** The case runs only via `python -m inundation.bench.dambreak` or `benchmark-report`.
2. **`21-open-boundaries/results.md`** quotes `just benchmark-open-channel`. **No such recipe and no such module exist.**
3. **`grid_convergence.py`** has no just recipe, so it can only be run by hand.
4. **`momentum_obstruction.md`** still says that "on the current solver the control leaks over the crest … the case honestly FAILs with a `well_balance_leak` reason until that scheme change lands". This is stale: effort 17 landed and `16-…/results.md` reports a pass.
5. **`flood_propagation.md`, `floodplain_depressions.md` and `momentum_obstruction.md`** all say "this solver has no open boundaries". This is stale since effort 29: they still inject inflow as volume sources, which is still a valid choice.
6. **`dambreak.md`, `radial_dambreak.md`, `floodplain_depressions.md` and `momentum_obstruction.md`** say that determinism is tolerance-based because of float `atomicAdd`. This is stale: since effort 23 (`decisions.md` "Deterministic accumulation by default"), `gpu_resident_batch` is bit-identical by default.
7. **`lake_at_rest.py:321`** really does default to `--backend fixed_dt_batch_barrier`, and its `.md` agrees. Every other harness and the architecture use `gpu_resident_batch`. So the doc and the code agree, but the lake-at-rest check exercises a different default path than production. `README.md` shows it run with `--backend gpu_resident_batch`.
8. **The results of `38-…`, `39-…` and `40-…`** say "passing, not committed … on the working tree over `f7d6fee`". They **are committed now** (`ac6a400 feat: EA Tests 1, 5 and 6 as benchmark suites…`).
9. **`40-…/results.md`** says the digitised files are "in `benchmark_assets/Test6 dataset 2010/digitised/`". That path is gitignored (`.gitignore:48`) and absent here, so the lab RMS numbers cannot be reproduced from the repo.
10. **The ledger has two "Open boundaries" efforts**: `21-open-boundaries` ("Open-boundary forcing", passing) and `29-open-boundaries` (done). The number 21 is used twice (`21-open-boundaries`, `21-resident-clock-and-batch-loop`).
11. **The parabolic bowl has no `implementation/` folder or ledger row**, although it is a gated suite in `report.py`. Its numbers live only in effort 24 and 34 tables. SWASHES Thacker cases partly cover the same ground.
12. **The roadmap's "Current evidence"** says "All retained analytical and EA gates pass with the MoltenVK reference". That contradicts EA 6A first order failing one gate (effort 40).
13. **`bench-report/…html` is stale** (2026-09-09): 5 suites and 211 unit tests, against 11 suites in `report.py` today. `README.md` says the report goes to `.tmp/bench-report/report.html`, which is gitignored. So the checked-in HTML is a one-off snapshot.
14. **`decisions.md` "Float32 mass floor"** still calls the float32 drift "a hypothesis until a float64 state comparison". Effort 24 resolved it with compensated depth. The log is append-only, so this is expected, but the "1e-3 mass gate" it mentions does not match the current Test 4 gate of 5e-5.
15. **`lake_at_rest.py:97`** references `LAKE_AT_REST_BASELINE_RESULTS.md`, which I did not find in the repo [I: likely archived].

---

## 3. What is failing right now

### 3.1 Environment [V]

- `docker compose ps`: no container running.
- `docker images deceris-inundation`: **image not built**. `just up` would fail, and the instructions say not to build. I did **not** start or stop any container.
- Host: no `.venv` in the repo, so the macOS MoltenVK path is not set up (`kp` not built). Homebrew `glslangValidator` and `uv` are present.

### 3.2 What I ran [V]

A CPU-only pytest in a throwaway venv **outside the repo**:

- `UV_PROJECT_ENVIRONMENT=<venv outside the repo> uv sync --frozen --all-extras --no-install-project`
- then `python -m pytest -p no:cacheprovider --continue-on-collection-errors tests`, with `PYTHONDONTWRITEBYTECODE=1`.

The log was not kept.

Result: **1 failed, 489 passed, 259 skipped, 4 warnings, 2 errors in 26.5 s.**

- **The 2 collection errors** are `tests/unit/test_gpu_open_ghost.py` and `tests/unit/test_push_constants.py`. Both import `inundation.vulkan.*` at module level, which raises `ModuleNotFoundError: kp`.
  - They are not guarded by `requires_vulkan` or `importorskip`, so they error instead of skipping on a machine without `kp`.
  - This is a **minor test-hygiene issue, not a solver failure**. In the dev image `kp` is installed, so it would not show there.
- **The 1 failure** is `tests/unit/test_backends.py::test_host_driven_backends_keep_a_lower_cfl`. It does `from inundation.vulkan.gpu_resident_batch import …`, which needs `kp`, and it has no skip marker. Same cause, environmental.
- **The 259 skips**: 257 are `requires_vulkan` (all `test_gpu_*`), 1 is `test_gpu_pass_timing.py` (`kp` importorskip) and 1 is the Test 6 digitised data.
- **All `test_bench_*` files pass**, including `test_bench_swashes.py`: the extra was installed, so the SWASHES binary references were evaluated.

### 3.3 What I did not run, and why

| Item | Why not |
|---|---|
| Every `just benchmark-*` recipe and `benchmark-report` | All need a Vulkan device (`kp.Manager()`). The image is not built; see `local-run.md` for the native MoltenVK run |
| All 257 `test_gpu_*` tests: bowl, MUSCL order, step parity, links, infiltration, atmosphere, open boundaries | Need Vulkan |
| `grid_convergence.py` | GPU, and it runs several minutes per level |
| `just lint / typecheck / mdlint` | Not asked for, and they need the container |

**So every solver-accuracy number in this report is quoted from the docs and was not re-measured.** The only fresh, verified facts are that the CPU-side reference and gate code passes its tests, and the import-guard issue above.

---

## 4. Solver capabilities relevant to choosing benchmarks

Sources: `docs/architecture/overview.md`, `README.md`, `inundation/workflow.py`, `decisions.md` [V by reading; behaviour D].

| Capability | What exists | Benchmark coverage |
|---|---|---|
| **Mesh** | Unstructured polygon cells (any n-gon; "building cells with up to 267 edges"). Loaded from GPKG, Shapefile, (Geo)Parquet or OBJ. Hilbert reorder; cached geometry artifacts; per-cell Manning column; local origin in float64 | All benchmarks use **regular quad grids** or raster-derived quads (Test 6 uses 2-pixel cells). **No benchmark on an irregular or triangular mesh.** Effort 34 says the "Green-Gauss gradient is exact on regular cells, not on every pavé cell… not measured" |
| **Scheme** | Finite volume with HLLC flux (Roe speeds; Toro dry-bed speeds), SSP-RK2 (Heun). First order by default; optional MUSCL (`reconstruction="muscl"`, Green-Gauss gradient, a 25 % face-depth fallback) on `gpu_resident_batch` only. Boundaries stay first order. CFL 0.8 by default on the resident backend. Float32 state with a compensated depth pair | Order measured: first order 0.86–1.16, MUSCL about 2 (smooth wave). Dam breaks, SWASHES and EA cover both orders, except EA 2, 3 and 4, which have no MUSCL switch |
| **Wet/dry** | Audusse hydrostatic reconstruction from per-edge bed steps; positivity clamp (mass tracked); dry cells carry zero momentum; thin-film damping; `dry_tol` | Ritter, the Thacker bowl (2D) and SWASHES Thacker 1D/2D; EA 1, 2, 4 and 5 |
| **Friction** | Manning, semi-implicit; uniform or per cell | MacDonald (SWASHES), the open-boundary uniform flow and backwater curves, EA 4 and 5. **No Chezy or Darcy alternatives; no per-cell roughness benchmark** |
| **Boundaries** | Wall (reflective) by default. Named open stretches per phase: `FreeOutflow`, `NormalDepth(slope)`, `Stage` (lets go when supercritical), `Inflow` (discharge, split by conveyance). One-way basin coupling via `inflow_phases`. Stage ramps | The open-boundary suite, SWASHES and EA 1 (Stage). **EA 2, 3, 4 and 5 still inject inflow as volume sources, not an `Inflow` boundary.** No two-way coupling (roadmap). Depth boundaries partly reflect (effort 21 limit) |
| **Sources and rain** | `PointSource` and `PolygonSource` (volume, no momentum); per-phase uniform `rain_m_per_s` on all cells; roof rain routed to the ground beside buildings | **No rain benchmark at all** (e.g. EA 8A or a SWASHES rain case; SWASHES has none in 1.05, so [I] a tilted-plane rainfall-runoff analytical/kinematic case would fill it). Sources are exercised only as inflow surrogates |
| **Infiltration** | Constant per-cell rate (`infiltration_mm_h`), or Horton-type decay written on cumulative depth; buildings excluded | Only float64 and closed-form unit checks plus a field comparison (Cronenberg). **No recognised benchmark** |
| **Structures** | Buildings: either cells removed from the mesh (walls; EA 6) or flagged `building_id` cells (no infiltration; roof rain). Culvert links (`<mesh>.links.csv`): weir or orifice inlet control plus barrel losses, circular or box, flap gates. **No 2D weir or bridge structure type**; embankments come from the mesh | Buildings as holes: **EA 6A/6B only**. Culverts: unit tests only. **No published culvert benchmark** (e.g. EA 8B or the culvert cases of other suites) |
| **1D links** | Culvert links only (point-to-point pipes). **No 1D river channel or sewer network**, so a 1D–2D coupling test (EA 7, EA 8B) is impossible without new code [I] | none |
| **Forcing** | Phased hydrographs (piecewise-constant phases); stage time series; wind stress and air pressure per cell, ramped within a phase; Holland storm-track helper; storm surge (stage ramp) | Atmosphere: analytical unit tests only (wind setup, inverse barometer). **No surge or tide benchmark** |
| **Outputs** | `WorkflowResult`: full-field depth snapshots at `output_interval_s` or `output_every_steps`; optional `hu`/`hv` snapshots (resident backend); final h, hu and hv; volumes (final, injected); clamp mass; per-stretch boundary volumes; per-link volumes and peaks; infiltrated volume and depth; step count. Level-rise frames written to disk | **No built-in gauge time series and no max-envelope (h_max, v_max, hazard) output** [V: grep found none in `workflow.py`/`mesh`]. Harnesses get gauges by nearest-cell sampling of snapshots (`common.nearest_cell_indices`), and h_max from snapshots in effort reports. EA spec outputs not written: Test 5 and 6 peak rasters, level rasters at set times (efforts 39 and 40, "Not done"); Test 6 velocities ("computed, not reported") |
| **Backends** | `gpu_resident_batch` (default: deterministic, compensated, active set); `fixed_dt_batch_barrier` (host-driven reference); `baseline` | SWASHES ran on two backends. Effort 13 says `fixed_dt_batch_barrier` "did not develop the wave under MoltenVK" |

### 4.1 Capabilities that exist but have no benchmark

| Capability | Missing benchmark |
|---|---|
| Rain on the surface | No benchmark (EA 8A; rain-on-plane analytical cases) |
| Infiltration and Horton decay | None |
| Culvert links | None (EA 8B is sewer–surface; other suites have culvert cases) |
| Buildings as `building_id` cells and roof-rain routing | None |
| `Inflow` and `NormalDepth` boundaries on a 2D field case | Only 1D or channel analytical cases |
| Wind and pressure, storm surge | Only analytical unit relations |
| Per-cell Manning | None |
| Irregular, unstructured or triangular meshes | Every benchmark is on quads |
| Velocity outputs against data | EA 4 is gated on speed against a model; EA 5 on peak speed ranges; Test 6 velocities are not reported |
| Production NVIDIA path | Gate suite only regression-checked |

---

## 5. Paths

| What | Where |
|---|---|
| Ledger | `docs/implementation/benchmark.md` |
| Per-effort docs | `docs/implementation/NN-*/{plan,results}.md` |
| Harnesses and specs | `inundation/bench/*.py`, `*.md`; shared code in `inundation/bench/common.py` |
| Report runner | `inundation/bench/report.py` (SUITES: dambreak, radial_dambreak, disconnected_water_body, floodplain_depressions, momentum_obstruction, flood_propagation, valley_flooding, dambreak_building, parabolic_bowl, open_boundary, swashes) |
| Tests | `tests/unit/test_bench_*.py` (CPU), `tests/unit/test_gpu_*.py` (Vulkan); fixtures in `tests/unit/_fixtures.py` |
| EA data | `benchmark_assets/Test{1..6} dataset 2010/` |
| EA report and RD-51 | `docs/*.pdf` (untracked) |
