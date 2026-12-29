# 58 — EA Tests 8A and 8B (Glasgow, 2 m urban) — Plan

**Status: in progress, see [results.md](results.md).** Adds Tests 8A and 8B of the UK
Environment Agency's 2D benchmark set (Néelz and Pender, 2013, report SC120002): rain and a
point source over 2 m urban terrain, then the same street fed by a surcharging pipe through
one manhole. Specification and package spread:
[ea-sc120002.md](../55-benchmark-survey/ea-sc120002.md); HEC-RAS values:
[rd51.md](../55-benchmark-survey/rd51.md); data and what 8B needs:
[drainage-literature.md](../55-benchmark-survey/drainage-literature.md) section 1 and
[rerun-bffcf5f.md](../55-benchmark-survey/rerun-bffcf5f.md) section 3.6.

## Data

Zenodo record 15256842 holds `Test8A_dataset_2010.zip` and `Test8B_dataset_2010.zip`, byte
for byte the Environment Agency's 2010 archive (MD5 checked in the survey). No licence is
stated and the road and building outlines may be Ordnance Survey data, so the files stay out
of git:

- `benchmark_assets/_external/manifest.json` (tracked) lists each file's URL, size and
  SHA-256.
- `just benchmark-data ea-test8` (`inundation/bench/external_data.py`) downloads into
  `benchmark_assets/_external/ea-test8/` (ignored), refuses a wrong size or checksum, and
  unpacks.
- A harness without the data exits with one line naming that recipe; the tests that read
  the data skip.
- A new dataset is a new manifest entry.

Contents used: `Test8DEM.asc` (0.5 m, 1931 × 803), `Test8RoadPavement.asc`,
`Test8Buildings.asc`, `Test8Output.csv` (9 points), `Test8A-rainfall.csv`,
`Test8A-point-inflow.csv`, `Test8A-inflow-location.csv`, `Test8B-pipe-inflow.csv` and
`Test8BPipeGeometry.xls` (read once by hand; its numbers are constants in the 8B harness).

## Test 8A — how it runs

Harness `inundation/bench/urban_rain_source.py`, in the style of `valley_flooding.py`.

- Mesh: 2 m quads, each the mean of its 16 DEM pixels; a cell with a pixel of no data is
  left out. That gives 95 719 cells, the count HEC-RAS used.
- Roughness: n 0.02 where at least half the cell's pixels are road or pavement, else 0.05,
  as the mesh's `manning_n` column.
- Rain: 400 mm/h from minute 1 to minute 4 on every cell (20 mm).
- Point source: the published hydrograph at the published point, spread over the cells
  whose centres lie within 1.5 m (the point is on a cell edge, so two cells).
- Both tables are piecewise linear with whole-minute breakpoints and run as 60 s phases at
  mid-phase values, which holds their volumes exactly; then one phase to 5 h.
- Closed boundaries, dry bed, no infiltration, 5 h, output every 30 s.
- Output points: the cell holding the point; a point on an edge goes to the cell east or
  north of it. All nine published points lie on a vertical cell edge at 2 m.
- First order and MUSCL, two runs each.

### Hard gates

| Gate | Threshold |
|---|---|
| Balance | final volume within 1e-6 of what went in (closed, dry start) |
| Injected volume | within 1e-6 of rain depth × area + the hydrograph's 4 291.9 m³ |
| Positivity and finite state | min h ≥ 0 |
| Repeat runs | bit-identical |

### Report-only comparison (bands fixed here, before the first run)

The report gives no measurement. These bands are compared and stored in `summary.json`; they
never fail the harness. "Rain" is the first 20 min, "source" 20 min to 2 h, "final" the
output at 5 h. A peak level is taken over outputs with at least 1 cm of water.

Package envelope (Figs 4.42 and 4.43 as read in `rd51.md`, App. A pp. 135–137, and
`ea-sc120002.md`):

| Point | Quantity | Band |
|---|---|---|
| 1 | peak level, rain | 27.60–27.67 m |
| 1 | peak level, source | 27.64–27.78 m |
| 1 | final level | 27.52–27.58 m |
| 2 | peak level, source | 28.71–28.82 m |
| 2 | final level | 28.53–28.59 m |
| 2 | peak speed, rain | 0.45–0.82 m/s |
| 2 | peak speed, source | 0.60–1.00 m/s |
| 3 | final level | 24.34–24.42 m |
| 6 | final level | 26.87–27.03 m |
| 6 | peak speed, whole run | 0.5–2.0 m/s |

HEC-RAS 5.0.4 full momentum at 2 m (RD-51 Figs 162–167, read in `rd51.md`). At points 2
and 4, where the report puts the packages' peak levels within 0.04 m of each other, the
band is HEC-RAS ± 0.04 m; elsewhere the difference alone is reported:

| Point | Rain peak | Source peak | Final | Speed peaks |
|---|---|---|---|---|
| 1 | 27.62 | 27.655 | — | — |
| 2 | 28.723 ± 0.04 | 28.806 ± 0.04 | 28.55 | 0.56 (rain), 0.85 (source) |
| 3 | — | — | 24.39 | — |
| 4 | 24.54 ± 0.04 | 24.585 ± 0.04 | 24.395 | — |
| 5 | 24.306 | — | 24.39 | — |
| 6 | 27.02 | 27.056 | 26.947 | 1.10 (whole run) |

## Test 8B — how it runs

Harness `inundation/bench/urban_surcharge.py`, on the 8A mesh and roughness.

- Buildings: a cell where at least half the pixels are building is left out of the mesh
  (a wall). The specification lets the modeller choose roofs at least 1 m high.
- Pipe, from `Test8BPipeGeometry.xls`: circular, 1.4 m, Manning n 0.017, 1 340 m long
  (the specification's text says about 1 070 m; the spreadsheet is used), with eight nodes
  at chainages 0, 467, 571, 677, 877, 991, 1 145 and 1 340 m, inverts 39.17 to 23.49 m. The
  manhole is the node at 467 m: 1 m², rim 31.46 m (invert + 2 m), on the published point.
  The other nodes are sealed (rim far above any head) and sit on cells along a line from the
  manhole; the specification calls the pipe's course irrelevant. The last node is a free
  outfall.
- Inflow: `Test8B-pipe-inflow.csv` into the top node, 60 s phases at mid-phase values.
- Spin-up: phases of constant 1.6 m³/s before t = 0 until the outfall passes 1.6 m³/s; the
  street must still be dry at t = 0. Times are reported from the end of the spin-up.
- Manhole discharge every 30 s: the change in the network's `returned` volume between
  outputs (one manhole).
- No rain, closed boundaries, dry street, 5 h after the spin-up.

### Workflow change

`SimulationPhase` gets a per-phase network inflow, keyed by the network file's node number,
in m³/s, the way a phase carries its rain and sources. The workflow passes it to the
solver's existing `set_network_inflow` at the start of each phase. No kernel or numerics
change. A run whose phases give no network inflow takes exactly the old code path, so runs
without it stay bit-identical; a phase with an inflow and no network raises.

### Known deviation: two-way manhole

The specification says the street does not affect the manhole's outflow. The network's
exchange is two-way: once the hollow over the manhole (top 31.46 m, spills at about
31.86 m) holds water, the manhole stands at the street's level and its outflow falls. The
run is two-way, and the depth over the manhole's cell is reported as the measure of the
deviation.

### Hard gates

| Gate | Threshold |
|---|---|
| Street balance | street volume at the end within 1e-6 of the manhole's returned volume |
| Network balance | inflow = held + outfall + returned − taken, within 1e-6 of the inflow |
| Dry street after spin-up | no water returned before t = 0 |
| Positivity and finite state | min h ≥ 0 |
| Repeat runs | bit-identical |

### Report-only comparison (bands fixed here, before the first run)

| Quantity | Band | Source |
|---|---|---|
| Manhole volume | 4 954–5 840 m³ | Table 4.11 |
| Manhole peak discharge | 2.0–2.2 m³/s | Fig. 4.46 text |
| Manhole start of outflow | 80–88 min | Fig. 4.46 text |
| Manhole peak time, end of outflow | about 120 min, about 155 min (difference only) | Fig. 4.46 text |
| Point 1 peak level | 27.61–27.645 m | Fig. 4.47 text |
| Point 2 peak level | 28.72–28.755 m | Fig. 4.47 text |
| Point 3 final level | 24.20–24.28 m | Fig. 4.47 text |
| Point 3 peak speed | 0.35–0.75 m/s | Fig. 4.48 text |

## Band files

After the first 8A run the bands moved, unchanged, into the shared band shape of
`bench/common.py` (effort 57): `benchmark_assets/Test8 envelope/Test8Aenvelope.csv` and
`Test8Benvelope.csv`, tracked, since they are readings of the report and RD-51, not
Environment Agency data. In 8A each HEC-RAS value became the `reference` of the package row
with the same point, quantity and window; at point 2's source peak this replaces the
separate HEC-RAS ± 0.04 m row (28.766–28.846 m) by the package band (28.71–28.82 m), which
lies within it except above 28.82 m. 8B's start and end of outflow are seconds from the end
of the spin-up.

## Dry-street step

While no cell is wet the resident solver steps at `dt_init`. 8B sets it to 0.5 s (the
workflow's default 0.01 s took 540 000 steps for the spin-up and the dry first half hour);
the network's own bound shortens the step where the pipe needs it. 8A keeps the default.

## One-way reference

Added after the first full 8B run, with the bands unchanged. The same pipe and phases run
in the float64 reference network with no street, so the specification's one-way manhole
gives its own volume and discharge. These are stored and reported next to the two-way run
as a measure of the deviation. They are not a gate.

## Not in scope

- One-way coupling (needs a network change).
- The merged 8A + 8B run the report suggests.
- Peak rasters against the packages (the report shows them as maps only).

## Deliverables

- `inundation/bench/external_data.py`, the manifest, `just benchmark-data`.
- `inundation/bench/urban_rain_source.py` + `.md`, `inundation/bench/urban_surcharge.py` +
  `.md`, CPU tests in `tests/unit/test_bench_urban_*.py`.
- `SimulationPhase.network_inflow_m3s` with tests (`tests/unit/test_gpu_network_inflow.py`).
- [results.md](results.md).
