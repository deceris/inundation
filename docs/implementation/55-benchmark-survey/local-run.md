# Local Run on the Mac GPU (MoltenVK)

HEAD
`70a6cd4860d2c417e0e14a3f04e83a94d68dc8b5` ("perf: the source's dt bound takes the depth above each face").
Run 2026-12-22. No tracked file edited, nothing committed.

Tags: **[M]** measured in this run; **[D]** quoted from repo docs; **[I]** inference.

## 0. Headline

- **pytest, full suite on the GPU: 826 passed, 1 skipped, 0 failed (12 m 37 s)** [M]. The 1 skip is the digitised
  Test 6 lab data. The three kp-import problems from the CPU-only run (see `inventory.md`) are gone.
- **Every gate the docs say passes, passes; the one documented failure fails exactly as documented**: EA 6A first
  order, G5 first peak 0.0714 m against 0.08–0.125 m, its only fail reason [M].
- MUSCL (via a throwaway MUSCL-default copy, as effort 34 did) **fails exactly the two documented open-boundary gates**:
  uniform order 0.775 < 0.9 and Stoker free-outflow reflection 5.88 % > 5 % [M]. Everything else passes with MUSCL.
- Fresh numbers agree with the docs to the quoted digits almost everywhere. Real differences found:
  1. **`flood_propagation.md` lists the wrong EA 4 gates.** The code (`flood_propagation.py:149–166`) gates volume
     drift ≤ **1e-3** (doc: 5e-5), arrival ≤ **0.10** (doc 0.15), depth L1 ≤ **0.05** (doc 0.10), speed L1 ≤ **0.05**
     (doc 0.25). `inventory.md` quoted the doc values; this corrects it. Measured drift 2.29e-8, arrival 0.0588 (59 % of
     its real gate, not 39 %).
  2. **Ritter front error does not converge under refinement** [M, grid convergence]: 0.112, 0.127, 0.139, 0.138, 0.127
     at dx 8→0.5 m (non-monotone, fitted p = −0.05). Effort 19 tabulated only Ritter L1 (order 0.65, reproduced exactly).
     The 0.139 at the gated resolution therefore is not a "discretisation error that shrinks"; it is a front-position floor.
  3. MUSCL radial isotropy spread 0.047 (gate 0.08) vs 0.000 first order; MUSCL Ritter-through-a-cut difference
     8.7e-4 m vs 1e-3 m gate (both pass, thin, not in the docs).
  4. EA 6A volume change is 1.0e-8 (first order) and 9.4e-9 (MUSCL), not "0" as `40-…/results.md` says (gate 1e-6).
  5. EA 2 settled depths differ from effort 15's printout by ±0.01 m in the 2nd decimal (current code, see §4).

## 1. Machine, driver, setup

| Item | Value [M] |
|---|---|
| Machine | Apple M1 Max (32-core GPU), macOS 27.2.1 (26B131) |
| Vulkan | MoltenVK 1.4.2 (`driverName MoltenVK`, `driverVersion 0.2.2210`), Vulkan API 1.4.357, loader/headers 1.4.363 |
| Python | 3.12.16 (`.venv` from `uv sync --all-extras --frozen`, 46 packages) |
| kp | 0.9.0, patched, built by `inundation/scripts/build-kp-macos.sh`; `kp.Manager()` → `Apple M1 Max`, timestamps supported |
| Fast math | solver sets `MVK_CONFIG_FAST_MATH_ENABLED=0` itself (README) |

Setup, exactly per README "macOS development":

```sh
# brew: uv, cmake, molten-vk, vulkan-headers, vulkan-loader, glslang already present
brew install vulkan-tools                  # the only package installed (was missing)
uv sync --all-extras --frozen
inundation/scripts/build-kp-macos.sh "$PWD/.venv"
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
export IN_CONTAINER=1
```

Finding: **`build-kp-macos.sh` defaults its venv to `REPO_ROOT/.venv` with `REPO_ROOT=$SCRIPT_DIR/../../..`, which is
the repo's *parent* directory** (`…/flumo/.venv`), not the repo's `.venv` the README implies. I passed the venv path
explicitly. Running the README line verbatim (no argument) would fail ("create the venv first") or install into the
wrong venv [I from reading lines 28–29; not executed].

Every GPU job ran alone, one at a time. Logs and `summary.json` files were not kept in the repo.

### MUSCL method

Only EA 1, 5, 6 have `--reconstructions` (default `first_order,muscl`; run as is). For the others I did what effort 34
did: a throwaway copy of the package outside the repo with two defaults flipped
(`WorkflowConfig.reconstruction="muscl"`, `SWESolverGpuResidentBatch(muscl=True)` so the bowl, which builds the
solver directly, uses it too), `benchmark_assets` symlinked beside it, run from that directory with `PYTHONPATH` set.

## 2. Commands and wall times [M]

| Job | Command | Wall | Exit | Log |
|---|---|---|---|---|
| pytest | `just test` (= `uv run pytest`) | 12 m 38 s | 0 | `pytest-gpu.log` |
| dambreak | `-m inundation.bench.dambreak --repeats 2 --warmup 1` | 13 s | 0 | `bench-dambreak.log` |
| radial | `-m inundation.bench.radial_dambreak --repeats 2 --warmup 1` | 8 s | 0 | `bench-radial.log` |
| EA 1 | `-m inundation.bench.disconnected_water_body --repeats 2 --warmup 0` (both orders) | 361 s | 0 | `bench-ea1.log` |
| EA 2 | `-m inundation.bench.floodplain_depressions --repeats 2 --warmup 0` | 70 s | 0 | `bench-ea2.log` |
| EA 3 | `-m inundation.bench.momentum_obstruction --repeats 2 --warmup 0` | 13 s | 0 | `bench-ea3.log` |
| EA 4 | `-m inundation.bench.flood_propagation --repeats 2 --warmup 0` | 96 s | 0 | `bench-ea4.log` |
| EA 5 | `-m inundation.bench.valley_flooding --repeats 2 --warmup 0` (both orders) | 472 s | 0 | `bench-ea5.log` |
| EA 6A/6B | `-m inundation.bench.dambreak_building --repeats 2 --warmup 0` (both orders) | 770 s | **1** (6A first order) | `bench-ea6.log` |
| bowl | `-m inundation.bench.parabolic_bowl --repeats 2 --warmup 0` | 4 s | 0 | `bench-bowl.log` |
| open boundary | `-m inundation.bench.open_boundary --repeats 2 --warmup 0` | 410 s | 0 | `bench-openbc.log` |
| SWASHES | `-m inundation.bench.swashes --backends gpu_resident_batch,baseline --warmup 0` | 1 934 s | 0 | `bench-swashes.log` |
| lake at rest | `-m inundation.bench.lake_at_rest --backend gpu_resident_batch` | 1 022 s | 0 | `bench-lake-resident.log` |
| MUSCL batch | `muscl-batch.sh`: dambreak, radial, bowl, EA 2, EA 3, EA 4, open boundary, same args | 11 / 6 / 7 / 81 / 15 / 111 / 461 s | 0 except open boundary **1** | `bench-muscl-batch.log` |
| grid convergence | `-m inundation.bench.grid_convergence` (all levels) | 376 s | 0 | `bench-gridconv.log` |
| benchmark-report | `just benchmark-report --skip-unit-tests` | see §6 | | `bench-report.log` |

Wall times are whole-process including repeats, mesh build and shader compile; nothing else used the GPU.

## 3. Gate table — measured vs threshold vs docs

"Docs" = latest figure in the ledger / `results.md` (effort number in brackets). Δ flags any difference beyond the
docs' printed rounding. FO = first order, M = MUSCL.

### 3.1 Analytical

| Suite / gate | Measured FO [M] | Measured M [M] | Threshold | Pass | Docs | Δ |
|---|---|---|---|---|---|---|
| Stoker L1 rel | 0.0077 | 0.0015 | ≤ 0.05 | ✓/✓ | 0.0077 (13); M 0.15 % (34) | — |
| Stoker volume drift | 1.75e-11 | 6.6e-11 | ≤ 1e-5 | ✓/✓ | 1.4e-7 (13), ~2e-11 after 24 | — |
| Ritter L1 rel | 0.0086 | 0.0020 | ≤ 0.05 | ✓/✓ | 0.0086; M 0.20 % | — |
| Ritter front rel | **0.1393** | 0.1342 | ≤ 0.15 | ✓/✓ | 13.9 % (24); M 13.4 % (34) | — (margin 1.1 pt) |
| Ritter volume drift | 1.53e-11 | 7.5e-12 | ≤ 1e-5 | ✓/✓ | 1.7e-11 (24) | — |
| Dam break determinism | bit-identical (2 repeats) | identical | ≤ 1e-5 | ✓ | | — |
| Radial L1 rel | 0.0511 | 0.0073 | ≤ 0.10 | ✓/✓ | 0.051; M 0.73 % | — |
| Radial front rel | 0.0169 | 0.0064 | ≤ 0.05 | ✓/✓ | 0.017; M 0.64 % | — |
| Radial isotropy | 0.000 | **0.047** | ≤ 0.08 | ✓/✓ | 0.000 (14); M not quoted | new: M isotropy not in docs |
| Radial volume drift | 1.99e-11 | 1.43e-11 | ≤ 1e-5 | ✓/✓ | 2.0e-11 (24) | — |
| Bowl depth L1 mean (nx 200, 3 periods) | **0.1727** | 0.0309 | < 0.18 | ✓/✓ | 17.3 % / 3.1 % (34) | — (margin 0.7 pt) |
| Bowl film speed max | 0.674 m/s | 0.799 m/s | < 1.0 | ✓/✓ | not quoted | — |
| Bowl volume drift | 3.10e-9 | 1.41e-9 | < 1e-7 | ✓/✓ | 3.1e-9 / 1.4e-9 (34) | — |
| Bowl speed L1 final (reported) | 0.374 | 0.058 | – | | 37.4 % / 5.8 % (34) | — |
| Lake at rest max \|u\|, A minimal / A prod / B minimal / B prod (`gpu_resident_batch`) | 1.24e-5 / 1.24e-5 / 8.38e-6 / 8.16e-6 m/s, drift 0 | – | escalation flag only if > 0.01 m/s | ✓ | 7.6e-5 / 9.0e-5 / 5.0e-5 / 4.7e-5 (00, `fixed_dt_batch_barrier`, pre-24); "about 5× lower" (24) | consistent (different backend and later code) |

### 3.2 SWASHES (`gpu_resident_batch` / `baseline`) [M]

| Case | Depth L1 | Discharge L1 | Mass | Gates (depth, q, mass) | Pass | Docs (31) | Δ |
|---|---|---|---|---|---|---|---|
| Bump subcritical | 7.37e-4 / 7.61e-4 | 5.36e-4 / 6.56e-4 | 2.8e-8 / 1.46e-4 | 2e-3, 2e-3, 5e-4 | ✓✓ | 7.4–7.6e-4; 5.4–6.6e-4; 2.8e-8 / 1.5e-4 | — |
| Bump transcritical | 3.86e-3 / 3.95e-3 | 5.56e-4 / 6.54e-4 | 3.2e-9 / 1.30e-4 | 1e-2, 2e-3, 5e-4 | ✓✓ | 3.9e-3; 5.6–6.5e-4 | — |
| Bump shock | 4.87e-3 / 4.90e-3 | 3.42e-3 / 3.52e-3 | 1.9e-8 / 1.06e-4 | 1.5e-2, 1e-2, 5e-4 | ✓✓ | 4.9e-3; 3.4–3.5e-3 | — |
| Lake, emerged bump | 1.68e-8 / 1.55e-8 | 5.9e-9 / 7.6e-9 (max \|hu\|) | 1.4e-8 / 1.4e-8 | 1e-5 ×3 | ✓✓ | 1.5–1.7e-8; 5.9–7.6e-9 | — |
| MacDonald long | 6.11e-3 / 5.47e-3 | 4.82e-3 / 4.84e-3 | 1.9e-9 / 1.04e-4 | 1.5e-2, 1.5e-2, 5e-4 | ✓✓ | 5.5–6.1e-3; 4.8e-3 | — |
| MacDonald short | 3.04e-3 / 3.03e-3 | 2.80e-3 | 4.5e-8 / **3.8e-6** | 1e-2, 1e-2, 5e-4 | ✓✓ | 3.0e-3; 2.8e-3; 4.5e-8 / 8.2e-6 | baseline mass 3.8e-6 vs 8.2e-6 |
| Thacker 1D | 3.55e-2 / 3.55e-2 | – | 1.6e-8 / **1.27e-7** | 7e-2, –, 1e-5 | ✓✓ | 3.5e-2; 1.6e-8 / 6.8e-8 | baseline mass ~2× docs |
| Thacker 2D planar | 0.2347 / 0.2347 | – | 4.9e-9 / **8.8e-8** | 0.35, –, 1e-5 | ✓✓ | 2.3e-1; 4.9e-9 / 7.8e-8 | baseline mass slightly higher |

16/16 runs pass. Resident 0.5–25 s per case, baseline 4–513 s (10–30×). Baseline differences are float-atomic
round-off (baseline is not deterministic, per decisions); all far below gates.

### 3.3 Open-boundary suite [M]

| Case / gate | FO | M | Threshold | Pass FO / M | Docs (29; M from 34) | Δ |
|---|---|---|---|---|---|---|
| Uniform 200 depth err | 0.847 % | 0.540 % | < 1 % | ✓/✓ | 0.85 % | — |
| Uniform 400 depth err | 0.375 % | 0.315 % | < 1 % | ✓/✓ | 0.38 % / 0.32 % | — |
| Uniform order | 1.174 | **0.775** | ≥ 0.9 | ✓/**✗** | 1.17 / 0.78 | — |
| Uniform discharge err | 6.3e-10–8.7e-9 | | < 1e-3 | ✓ | 8.7e-9 | — |
| Ritter through cut | 0.0 m | **8.7e-4 m** | < 1e-3 m | ✓/✓ | 0.0 m; M not quoted | new thin M margin |
| Ritter wall control | 0.651 m | | ≥ 0.1 m | ✓ | 0.65 m | — |
| Stoker free reflection | 1.15 % | **5.88 %** | < 5 % | ✓/**✗** | 1.1 % / 5.9 % | — |
| Stoker normal / stage reflection (reported) | 51.6 % / 137.6 % | 53.7 % / 140.1 % | – | | 52 % / 138 % | — |
| Lake level err / max speed | 6.39e-7 m / 3.33e-6 m/s | 6.83e-7 / 4.69e-6 | < 1e-4 m / < 1e-3 m/s | ✓/✓ | 6.4e-7 / 3.3e-6 | — |
| M1 backwater | 0.430 % | 0.261 % | < 1.5 % | ✓/✓ | 0.43 % | — |
| M2 backwater | **1.323 %** | 1.129 % | < 1.5 % | ✓/✓ | 1.32 % | — (margin 0.18 pt) |
| Basins passed vs received | 1.6e-9 | 1.5e-9 | < 1e-6 | ✓/✓ | 1.6e-9 | — |
| Basins depth / outflow | 0.673 % / 0.793 % | 0.484 % / 0.597 % | < 1 % / < 2 % | ✓/✓ | 0.67 % / 0.79 % | — |
| Balance (worst) / clamp | 2.5e-9 / 0 | 2.7e-9 / 0 | < 1e-7 / < 1e-9 | ✓/✓ | ≤ 2.5e-9 / 0 | — |

### 3.4 EA SC120002

| Test / gate | FO [M] | M [M] | Threshold (code) | Pass FO/M | Docs | Δ |
|---|---|---|---|---|---|---|
| **EA 1** peak level P1 / P2 | 10.3514 / 10.3515 m | 10.3517 / 10.3519 | 10.35 ± 0.01 | ✓/✓ | identical (38) | — |
| EA 1 final above sill (both points) | 1.59 mm | 8.36 mm | −5 to +10 mm | ✓/✓ | 1.6 / 8.4 mm | — |
| EA 1 points agree | ~0.001 mm | ~0 | < 2 mm | ✓/✓ | 0.001 / 0.00003 mm | — |
| EA 1 sill vs report | 10.24926 vs 10.25 (0.7 mm) | | < 5 mm | ✓ | 0.7 mm | — |
| EA 1 balance / clamp / repeats | 1.89e-9 / 0 / bit-identical | 1.33e-9 / 0 / identical | < 1e-6 | ✓/✓ | 1.9e-9 / 1.3e-9 | — |
| EA 1 steps | 86 708 | 87 510 | | | 86 708 / 87 510 | — |
| **EA 2** volume drift | 4.39e-9 | 2.57e-9 | ≤ 2e-4 | ✓/✓ | 3.1e-9 (24) | — |
| EA 2 above sill (max) | 0.006 m | **0.011 m** | ≤ 0.03 m | ✓/✓ | 0.007 m (15) | M not in docs |
| EA 2 full-basin capacity ratio | 0.835 | 0.835 | ≤ 1.0 | ✓/✓ | 0.835 | — |
| EA 2 ponded storage fraction | 0.999 | 0.997 | ≥ 0.90 | ✓/✓ | 0.999 | — |
| EA 2 far column max depth | 0.000 m | 0.000 | ≤ 0.05 m | ✓/✓ | 0.000 | — |
| EA 2 ponded points | 11/16 | **10/16** (P10 0.041 m < 0.05 wet threshold) | (reported) | | 11/16 | M not in docs |
| EA 2 determinism / steps | identical / 112 549 | identical / 113 583 | ≤ 1e-4 | ✓/✓ | 112 550 (24) | ±1 step |
| **EA 3** volume drift | 2.6e-8 | 2.4e-8 | ≤ 5e-5 | ✓/✓ | 2.5e-8 (24) | — |
| EA 3 P1 depth (ponded) | 0.2414 m (WSE 9.9916) | 0.2379 (9.9881) | ≥ 0.05 m | ✓/✓ | 0.241 m | — |
| EA 3 ponds below crest (9.9998) | 8.2 mm margin | 11.7 mm | ≥ 5 mm | ✓/✓ | "~9 mm below" | — |
| EA 3 P2 depth | 0.0474 m (WSE 9.7979) | **0.0578 m (WSE 9.8083)** | ≥ 0.02 m | ✓/✓ | 0.04736 (24) | M not in docs |
| EA 3 control P2 | 0.000 m | 0.000 | ≤ 0.005 m | ✓/✓ | 0.000 | — |
| EA 3 steps | 4 130 | 4 151 | | | 8 710 (16, pre-CFL 0.8) | consistent with CFL 0.8 |
| **EA 4** volume drift | 2.29e-8 | 2.11e-8 | **≤ 1e-3 (code)**; doc says 5e-5 | ✓/✓ | 2.9e-4 (18) → 2.3e-8 (24) | **doc gate wrong** |
| EA 4 max arrival err | 0.0588 | 0.0616 | **≤ 0.10 (code)**; doc 0.15 | ✓/✓ | 0.063 (18) → 0.0588 (24) | doc gate wrong |
| EA 4 depth L1 (P2–6, 2 h) | 0.0247 | 0.0040 | **≤ 0.05 (code)**; doc 0.10 | ✓/✓ | 0.026 (18) | doc gate wrong |
| EA 4 speed L1 | 0.0140 | 0.0080 | **≤ 0.05 (code)**; doc 0.25 | ✓/✓ | 0.013 (18) | doc gate wrong |
| EA 4 isotropy | −0.0012 m | +0.001 m | ≤ 0.02 m | ✓/✓ | −0.001 m | — |
| EA 4 min h / determinism / steps | 0.128 / identical / 76 221 | 0.095 / identical / 78 609 | | ✓/✓ | 76 221 (24) | — |
| EA 4 arrivals P1–P6 [min] | 10, 16, 28, 43, 58, 61 | 10, 17, 31, 46, 62, 66 | | | 10, 15, 28, 42, 58, 61 (18; pre-24) | P2, P4 +1 min (post-24 code) |
| EA 4 depth at 2 h P1–P6 [m] | .315 .264 .212 .178 .150 .143 | .319 .269 .217 .184 .155 .149 | ref .321 .269 .217 .183 .154 .148 | | .314 .263 .212 .178 .149 .143 | ≤ 1 mm |
| **EA 5** P5 arrival | 3.333 h | 3.317 h | 2.5–3.5 h | ✓/✓ | 3.33 / 3.32 h (39) | — |
| EA 5 peak speed P4 | 1.713 m/s | 1.841 | 1.36–2.42 | ✓/✓ | 1.71 / 1.84 | — |
| EA 5 peak speed P7 | 1.527 m/s | 1.427 | 1.09–1.76 | ✓/✓ | 1.53 / 1.43 | — |
| EA 5 volume short (of 9.45e6 m³) | 0.250 m³ | 0.224 m³ | rel ≤ 1e-6 | ✓/✓ | 0.26 / 0.25 m³ | ~0.01–0.03 m³ (effort 48 dt bound, [I]) |
| EA 5 pond speed at 30 h | 0.0005 m/s | 0.0005 | < 0.01 | ✓/✓ | 0.0005 | — |
| EA 5 clamp / repeats / steps | 0 / identical / 105 725 | 0 / identical / 106 549 | | ✓/✓ | 105 729 / 106 559 | −4 / −10 steps [I: effort 48 changed the source dt bound after effort 39] |
| **EA 6A** G6 level max error | 0.0166 m | 0.0119 | ≤ 0.02 m | ✓/✓ | 0.017 / 0.012 (40) | — |
| EA 6A G5 arrival | 3.70 s | 3.60 s | 3–5 s | ✓/✓ | 3.7 / 3.6 s | — |
| EA 6A G5 first peak | **0.0714 m** | 0.0891 m | 0.08–0.125 m | **✗**/✓ | 0.071 / 0.089 | — |
| EA 6A volume rel | **1.02e-8** | **9.4e-9** | ≤ 1e-6 | ✓/✓ | "0", "volume exact" | docs say 0 |
| EA 6B (lab scale) G6 max error / G5 arrival / G5 peak | 0.023 m / 4.02 s / 0.0846 m | 0.020 / 4.47 / 0.0906 | volume, positivity, repeats only | ✓/✓ | 0.023/4.0/0.085; 0.020/4.5/0.091 | — |
| EA 6B field scale G5 arrival / first peak | 18.0 s / **1.6914 m** | 20.0 s / 1.8123 m | not gated | | 18 / 20 s; 1.69 / 1.81 m | — |
| EA 6B volume rel | 7.4e-11 | 2.9e-10 | ≤ 1e-6 | ✓/✓ | 0 | — |
| EA 6 repeats / steps | identical; 8 807, 9 317, 19 540, 20 014 | | bit-identical | ✓ | same steps (40) | — |
| EA 6A lab RMS G2/G4/G5 | **not computed** (digitised files absent) | | not gated | | 0.039/0.020/0.013 and 0.049/0.025/0.014 | cannot verify |

### 3.5 Grid convergence (first order) [M] vs effort 19 [D]

| Case / metric | Errors coarse → fine [M] | Order [M] | Monotone | Effort 19 |
|---|---|---|---|---|
| Stoker L1 | 2.19e-2, 1.35e-2, 7.69e-3, 4.38e-3, 2.52e-3 | 0.79 | yes | identical |
| Ritter L1 | 1.90e-2, 1.36e-2, 8.64e-3, 5.32e-3, 3.18e-3 | 0.65 | yes | identical |
| **Ritter front rel** | 0.112, 0.127, 0.139, 0.138, 0.127 | **−0.05** | **no** | not reported |
| Radial L1 | 8.66e-2, 5.11e-2, 2.84e-2, 1.47e-2 | 0.85 | yes | identical |
| Radial front rel | 5.3e-3, 1.7e-2, 1.1e-2, 2.3e-3 | 0.41 | no | not reported |
| EA 4 depth L1 | 1.02e-1, 5.37e-2, 2.47e-2, 9.48e-3 | 1.14 | yes | 1.06e-1…1.03e-2, 1.12 |
| EA 4 speed L1 | 9.18e-2, 3.80e-2, 1.40e-2, 3.90e-3 | 1.51 | yes | 1.51 |
| EA 4 arrival | 2.08e-1, 1.05e-1, 5.88e-2, 2.18e-2 | 1.06 | yes | 0.208…0.0252, 0.99 |
| Volume drifts (all) | 5e-12 … 5e-8 | – | no (round-off) | effort 19's float32 drift (+5.8 … +120 m³) is gone after effort 24 |

## 4. Claims check

| Claim | Verdict | Fresh evidence [M] |
|---|---|---|
| EA 6A first order fails only the G5 first-peak gate (0.071 m vs 0.08–0.125) | **Confirmed** | `fail_reasons: ["g5 peak level 0.071 m"]`, value 0.07144 m; G6 0.0166 m, arrival 3.70 s, volume 1.0e-8, repeats identical all pass. Harness exits 1. |
| MUSCL fails two open-boundary gates (uniform order 0.78, Stoker reflection 5.9 %) | **Confirmed** | order 0.7754 (`uniform-400`), reflection 0.05876 (`stoker-free`); the other 8 cases pass. Caveat: only reachable via a MUSCL-default copy — `open_boundary.py` has no switch. New thin margin: MUSCL Ritter-cut 8.7e-4 m vs 1e-3. |
| Thin margin Ritter front 13.9 % vs 15 % | **Confirmed, and worse than "thin"** | 0.1393. Grid sweep shows it does **not** shrink with refinement (0.112 → 0.139 → 0.127, p ≈ 0), and MUSCL barely moves it (0.1342). |
| Thin margin Thacker bowl 17.3 % vs 18 % | **Confirmed** | 0.17270 (margin 0.73 pt). MUSCL 3.09 %. |
| Thin margin M2 backwater 1.32 % vs 1.5 % | **Confirmed** | 1.323 % (MUSCL 1.129 %). |
| EA 6B first-order G5 first peak ≈ 1.69 m field scale | **Confirmed** | 1.6914 m field (0.0846 m lab); MUSCL 1.8123 m. Arrival 18.0 / 20.0 s. |
| EA 5 arrivals P1–P7 and P5 3.33 h | **Confirmed** | FO 0.450, 0.717, 0.950, 1.533, 3.333, 0.517, 1.033 h (docs 0.45, 0.72, 0.95, 1.53, 3.33, 0.52, 1.03); MUSCL 0.450, 0.717, 0.933, 1.500, 3.317, 0.517, 1.017 (docs 0.45, 0.72, 0.93, 1.50, 3.32, 0.52, 1.02). Peak levels/depths/speeds also match to the docs' digits. |
| EA 2 settled depths as quoted in rd51.md (0.38 0.33 0.33 0.33 0.28 0.33 0.33 0.33 0.00 0.06 0.17 0.18 0 0 0 0) | **Mostly confirmed; small corrections** | FO now 0.375 0.327 0.326 0.325 **0.286** 0.327 0.326 0.325 0.000 **0.055** 0.174 0.185 0 0 0 0. P1 0.375 rounds to 0.38 (the harness itself prints 0.37); P5 0.29 not 0.28; P10 0.055 (0.05/0.06 boundary). Dry set identical. rd51.md's "P11 0.17 vs HEC ≈0.136 (3 cm gap)" holds (0.174). MUSCL: 0.379 0.334 0.329 0.326 0.266 0.334 0.329 0.326 0 **0.041** **0.147** 0.178 0 0 0 0 — MUSCL moves P11 to 0.147, closer to HEC 0.136, and P10 to 0.041 (HEC ≈0.048–0.055). |
| EA 3 point depths as quoted in rd51.md (P1 0.241 m, P2 0.047 m ≈ 9.797 m WSE) | **Confirmed** | P1 0.2414 m (WSE 9.9916), P2 0.0474 m (WSE **9.7979** m). Package band for P2 final WSE 9.79–9.835 (RD-51): FO at the low end; **MUSCL P2 0.0578 m, WSE 9.8083 m**, mid-band and closer to HEC-RAS 9.829. |
| EA 4 volume drift vs its 5e-5 gate | **Corrected** | Drift 2.29e-8 (MUSCL 2.11e-8). **The code's gate is 1e-3, not 5e-5** (`flood_propagation.py:149`); `flood_propagation.md` is stale on all four accuracy gates (arrival 0.10, depth 0.05, speed 0.05 in code). Passes either way by 4+ orders. |
| Every other gate passes | **Confirmed** | All gates in §3 pass at first order. With MUSCL everything passes except the two open-boundary gates. Lake at rest has no hard gate (max \|u\| ≤ 1.24e-5 m/s, far below the 0.01 escalation). |
| The three kp-import test failures disappear once kp is installed | **Confirmed** | `test_backends.py` 5 passed, `test_gpu_open_ghost.py` 20 passed, `test_push_constants.py` 38 passed, `test_gpu_pass_timing.py` 8 passed (was importorskip). Suite: 826 passed, 1 skipped, 0 failed. They still lack a skip guard, so they still fail on a machine without kp. |
| The 6A lab RMS cannot run because the digitised files are absent | **Confirmed** | `benchmark_assets/Test6 dataset 2010/digitised/` absent; summary.json has no RMS fields; `test_the_digitised_laboratory_levels_are_what_the_figure_shows` is the suite's only skip ("the digitised laboratory levels are kept out of the repo"). |

Other observations:

- pytest warnings (4): pyogrio "crs not provided" and `mesh/geometry.py:377–378` "invalid value encountered in
  divide" (two RuntimeWarnings) — the latter worth a look [I: probably a degenerate-cell test].
- Effort 13/14 docs quote per-run times 1.5–3.6 s; current 2.0–2.1 s (dam break) and 2.0 s (radial) [M].
- Effort 16 quotes 8 710 steps for EA 3; now 4 130 — CFL 0.8 default (decisions "Courant number 0.8") [I].

## 5. Not run, and why

| Item | Why |
|---|---|
| `lake_at_rest` on its own default backend `fixed_dt_batch_barrier` | The resident run alone took 17 min; the host-driven backend is slower and effort 13 says it "did not develop the wave under MoltenVK". Its effort-00 numbers are therefore not re-verified. |
| MUSCL for SWASHES, lake at rest, grid convergence | Not in the claims and no harness switch; would need the same throwaway copy. |
| Grid convergence with MUSCL | Same; effort 34's MUSCL order (2.02/1.92/2.05) is covered by `test_gpu_muscl.py::test_a_smooth_wave_converges_at_the_scheme_s_order`, which passed. |
| `--gif` animations in the individual runs | Visual only; `benchmark-report` renders them (§6). |
| EA 6A lab RMS (G2/G4/G5) | Digitised data not on this machine (gitignored). |
| NVIDIA production path | No NVIDIA GPU here (roadmap priority 1 remains open). |
| Docker `just` recipes | Image not built; native path used instead (README says Docker can't see the Apple GPU anyway). |

## 6. `just benchmark-report`

Run with `--skip-unit-tests` (pytest already run above) and output outside the repo: it re-runs the
11 `SUITES` with `--repeats 2 --warmup 1` plus GIF runs and writes `report.html`. It adds no new metrics (same
harness code and summary.json) — only a fresh HTML with animations to replace the stale
`bench-report/deceris-inundation-benchmark_report.html` (2026-09-09, 5 suites).

Result [M], 3 635 s total, `RESULT: FAIL`, `report.html` kept outside the repo (36.4 MB, 21 GIFs):

| Suite | Status | Wall (with repeats 2, warmup 1, GIF run) |
|---|---|---|
| dambreak | PASS | 33 s |
| radial_dambreak | PASS | 54 s |
| disconnected_water_body | PASS | 590 s |
| floodplain_depressions | PASS | 137 s |
| momentum_obstruction | PASS | 44 s |
| flood_propagation | PASS | 301 s |
| valley_flooding | PASS | 747 s |
| dambreak_building | **FAIL** (6A first order, `g5 peak level 0.071 m`, only reason) | 1 126 s |
| parabolic_bowl | PASS | 6 s |
| open_boundary | PASS | 368 s |
| swashes | PASS (resident backend only, its default) | 229 s |

The report's numeric correctness fields for EA 2, 3, 4, 5 and 6 are **bit-identical** to the individual runs in §3
(checked by script), so determinism holds across processes and warm-up counts too. The report still marks the whole
run FAIL because `dambreak_building` exits 1 by design while its first-order row misses the figure's band; the
roadmap's "All retained analytical and EA gates pass" is therefore not what `just benchmark-report` prints today.
