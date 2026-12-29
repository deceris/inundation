# Shared Benchmark Helpers — Plan

**Status: proposal (design review). No code has changed. See [results.md](results.md).**

## Why

`AGENTS.md` puts shared benchmark code in `inundation/bench/common.py` and forbids local
copies. Two groups of harnesses derive their results from full-field snapshots:

- measured floods: `coruna.py`, `liege.py`, `klodzko2024.py`, `klodzko2024_extend.py`,
  `nysa2024_lower.py`;
- scientific: the EA tests (`disconnected_water_body.py` Test 1,
  `floodplain_depressions.py` Test 2, `momentum_obstruction.py` Test 3,
  `flood_propagation.py` Test 4, `valley_flooding.py` Test 5, `dambreak_building.py`
  Test 6A/6B), `swashes.py`, `open_boundary.py`, and three in progress: rain
  (`rain_runoff.py`, worktree `rain`, uncommitted), EA envelopes (branch
  `vb/ea-envelopes`), EA Test 8 (`urban_rain_source.py` and `urban_surcharge.py`,
  worktree `ea-test8`, uncommitted; `external_data.py` committed on `vb/ea-test8`).

The survey ([55-benchmark-survey/results.md](../55-benchmark-survey/results.md), "Shared
code") said the measured-flood helpers should move to `common.py` first. This review
lists every piece of logic that exists more than once or that both groups will need,
how the copies differ, and an order of extraction in which every harness's numbers stay
bit-identical.

Line numbers are at `f7b70e0` (`validation-benchmarks`), or at the head of `vb/ea-envelopes`
where that branch is named. Files still uncommitted in the `rain` and `ea-test8` worktrees
change while they are written, so they are cited by function name. Nothing was run on
the GPU for this review; the CPU checks that were run are in section 12.

## 1. Summary of findings

- Much is already shared: `nearest_cell_indices`, `water_surface_elevation`,
  `speed_from_momentum`, `l1_relative_error`, `volume_drift_rel`, `check_state_health`,
  the plot helpers and the order-comparison rows. The measured-flood harnesses use almost
  none of it. They have their own nearest-cell, level, discharge, extent and summary
  code, and `nysa2024_lower.py` imports seven helpers from `klodzko2024.py` (L52-61), so
  one harness depends on another.
- The same idea has different rules in different files. There are seven arrival or
  crossing-time rules, four speed rules, three rules for dropping repeated snapshot
  times (keep first, keep last, keep later) and five window conventions for a peak.
  None of these differences is a bug in itself, but a shared helper that picks one rule
  silently changes the others' numbers. Every helper below therefore takes the rule as
  an argument and each caller passes the rule it has today.
- Three report-only layouts are being written at the same time: `"envelope"`
  (`vb/ea-envelopes`), `"envelope_report_only"` (`ea-test8`) and `"report_only_bands"`
  (`rain`). A common shape is proposed in section 11, before those branches merge.
- One merge conflict is already on its way: `rain` and `ea-test8` each add a
  `manning_n` argument to `write_mesh_parquet` (`common.py:893`), with different shape
  checks (`shape[0]` against `shape == (n,)`).
- Kłodzko holds every snapshot of the run as float64 in host memory when it scores. Its
  6-hour segments limit what one solver process holds, not what the scoring holds
  (section 13).

## 2. Sampling a gauge series at a point

| Where | Rule |
|---|---|
| `common.py:129` `nearest_cell_indices` | `argmin((cx-px)**2 + (cy-py)**2)` in float64, per point; ties go to the lowest solver index |
| `coruna.py:512-516` | `argmin(hypot(cx-x, cy-y))` per gauge, then `np.stack([snap[cells] for k in keep]).astype(float64)` |
| `klodzko2024.py:623-624` | `argmin(hypot(...))` for the one gauge; `depth[:, gauge]` from the float64 stack |
| `urban_surcharge.py` `nearest_open_centre` (ea-test8) | `argmin` of squared distance over open grid centres (bed raster, not solver cells) |
| `valley_flooding.py:235-241`, `dambreak_building.py:249-255`, `disconnected_water_body.py:210-213`, `urban_rain_source.py` `run_workflow` and `point_series` (ea-test8) | `nearest_cell_indices`, then `np.stack([snap[cells] ...]).astype(np.float64)` for h, and for hu and hv where captured |
| `flood_propagation.py:441`, `floodplain_depressions.py:434`, `momentum_obstruction.py:506` | `nearest_cell_indices` wrapped in a local `_gauge_cells` / `_nearest_cell` (three copies of the same three lines) |

Interpolation in space: none anywhere. In time: `dambreak_building.py:185-190` and `:320`
interpolate the model onto the laboratory's or the figure's times (`np.interp`); the
envelope `series_value` (`vb/ea-envelopes` common.py:1660) interpolates `level_m` and
`depth_m` at a band's time; `coruna.py:554` bins to whole seconds and takes a 5 s running
mean; `klodzko2024.py:625` keeps only snapshots on the hour; `nysa2024_lower.py:240-247`
averages the snapshots of each date (an unweighted mean of samples, not a time
integral).

Behaviour differences: `hypot` against squared distance can choose a different cell only
when two centroids are equally far to rounding. Checked on the CPU for Coruña (section
12): nearest and second nearest differ by at least 2.26 cm at every gauge, so it is the
same cell. Kłodzko is not checked (its geometry is only on the machine that ran it).
EA Test 1's two points, (400, 50) and (600, 50), sit exactly on a corner shared by four
cells at dx 10, 5 and 2 m, so the gauge cell is decided by the tie rule and the solver's
cell order.

Proposed helpers:

```python
def nearest_cell_indices(cx, cy, points) -> NDArray[np.int64]   # unchanged, tie rule pinned by a test
def sample_cells(snapshots: Sequence[NDArray], cells: NDArray[np.int64],
                 keep: NDArray[np.int64] | None = None) -> NDArray[np.float64]  # (T, P)
```

`sample_cells` indexes each float32 snapshot, then casts, as every caller does now, so it
is bit-identical by construction. Callers: Coruña, Kłodzko (the gauge column), Tests 1, 5,
6, 8A, 8B, rain V-catchment points if added.

Gates that could move if the cell choice changed: Test 1 peak and final level, pond level
and sill gates (four-way tie); Test 4 arrival, depth and speed L1 and isotropy; Test 2
sill and ponding gates; Test 3 point depths; 6A G5 arrival and peak level, G6 level;
Test 5 point 5 arrival and peak speeds at points 4 and 7; Kłodzko level peak (gated
run).

## 3. Level from depth and bed

| Where | Rule |
|---|---|
| `common.py:646` `water_surface_elevation` | stacks every snapshot whole as float64, then takes the gauge columns and adds `bed[cells]`: every cell of every snapshot is copied before indexing (memory, section 13) |
| `valley_flooding.py:258`, `dambreak_building.py:277`, `urban_rain_source.py` `point_series` (ea-test8) | `bed[cells] + depth`, float64 |
| `disconnected_water_body.py:214` | `where(depth > 1e-3, bed + depth, nan)`: dry samples are NaN |
| `momentum_obstruction.py:546-547` | `zb[c] + h_final[c]` in **float32** (both arrays float32) |
| `klodzko2024.py:624` | `(zb + depth - GAUGE_ZERO_M) * 100`: centimetres on the gauge's scale |

Proposed: `point_level(depth: (T, P) float64, bed: (P,), *, dry_depth: float | None = None)
-> float64`, NaN where `depth <= dry_depth` if given. `water_surface_elevation` becomes
`point_level(sample_cells(...), bed[cells])`, which also stops it stacking whole fields.
Kłodzko keeps its gauge-zero and centimetre conversion. Test 3 stays as it is: moving its
float32 sum to float64 changes `point1_wse_m` and `point2_wse_m` in the last bits and so
the `ponds_disconnected` gate (`max(wse) <= crest - 0.005`) could flip at its edge.

## 4. Speed from momentum

| Where | Rule |
|---|---|
| `common.py:656` `speed_from_momentum` | `hypot(hu, hv) / max(h, 1e-9)`, no wet mask |
| `vb/ea-envelopes` common.py `speed_from_momentum` | adds `wet_depth=0.0`: `where(h >= wet_depth, ..., 0)`. With the default, a cell with negative round-off depth now gets 0 where it got `hypot/1e-9` (plots of Tests 3 and 4 only, no gate) |
| `flood_propagation.py:491-493` | the same as common, inline, on the probe's final state |
| `valley_flooding.py:243` | `where(depth >= 0.05, hypot / max(depth, 0.05), 0)` |
| `dambreak_building.py:256` | `where(depth > 1e-4, hypot / max(depth, 1e-4), 0)`: strict `>` |
| `urban_rain_source.py` `point_series` (ea-test8) | `where(depth >= WET_DEPTH_M, ...)` |
| `valley_flooding.py:248-251` | largest final speed over cells deeper than 0.1 m |
| `open_boundary.py:438`, `parabolic_bowl.py:150-155` | a bound (`max hypot / min h`) and an exact-solution error; different quantities, leave them |

Proposed: `speed(hu, hv, h, *, floor: float, wet_depth: float = 0.0, wet_inclusive: bool
= True) -> float64`, the expression `hypot(hu, hv) / maximum(h, floor)` kept in that
order. `speed_from_momentum` becomes a wrapper. Callers: Tests 4, 5, 6, 8A, 8B, Kłodzko
if it ever reports speed. Gates: Test 5 peak speed at points 4 and 7 and pond speed at
point 5; Test 4 speed L1.

## 5. Discharge through a section, and repeated snapshot times

| Where | Rule |
|---|---|
| `klodzko2024.py:458` `transect_lengths` + `:618-622` | chord length of a horizontal line inside each mesh polygon (shapely), permuted to solver order; `q = hv @ lengths` on the (T, N) float64 stack. Cell-centre `hv` over the whole cell, north positive |
| `nysa2024_lower.py:234-238` | the same, the line limited to ± half width around the gauge |
| `coruna.py:519-524` | per open stretch, `diff(out - in) / diff(t)` of the cumulative boundary volumes, after `_unique_times` |
| `liege.py:355-362` | net outflow of each outlet over the last 30 s and the 30 s before, from cumulative volumes |
| `rain_runoff.py` `_simulate` (rain) | outlet out-volume only, a zero prepended at t = 0, `diff / diff(t)` |
| `urban_surcharge.py` `manhole_discharge` (ea-test8) | `diff(returned) / diff(t)`, at the interval's end |

Repeated times (a phase end on an output tick, a segment's first snapshot repeating the
last one's):

| Where | Keeps |
|---|---|
| `coruna.py:457` `_unique_times` | the **last** snapshot at each time |
| `klodzko2024.py:404-412` | the **first**, also across segments |
| `rain_runoff.py` `_simulate` (rain) | the later one (same as Coruña) |

Proposed:

```python
def unique_times(times, *, keep: Literal["first", "last"]) -> NDArray[np.int64]
def rate_from_cumulative(times, cumulative, *, net: bool = True,
                         start_at_zero: bool = False) -> tuple[times, rate]
def section_lengths(polygons, a: xy, b: xy) -> NDArray[np.float64]       # any straight line
def section_discharge(hu, hv, lengths, normal: xy) -> NDArray[np.float64]
```

`section_discharge` with an axis normal must use the component directly (`hv @ lengths`),
not `hu * 0 + hv * 1`, to stay bit-identical. Liège's window rate stays local (one
caller). Gates: Kłodzko Q peak (gated run), Liège split, steady and balance, Coruña inlet
shares and rise and fall times, rain plane hydrograph L1 and t50 gates.

## 6. Arrival, crossing times and peaks

Arrival and crossing rules:

| Where | Series | Rule | Never reached | Unit |
|---|---|---|---|---|
| `flood_propagation.py:450` `_arrival_times` | depth, float32, all cells' snapshots | `> 0.01` (compared in float32) | `inf` | s |
| `valley_flooding.py:178` `first_arrival_h` | depth, float64 | `>= 0.05` | NaN | h |
| `dambreak_building.py:200` `first_arrival` | level | `> still + 0.01` | NaN | s |
| `vb/ea-envelopes` common.py:1660 `series_value` (`arrival_s`) | level | `>= level[0] + rise_m` | NaN | s |
| `coruna.py:584` `response` | per-second 5 s mean | first `>= half` after rain on; first `<= half` after rain off | NaN | s |
| `rain_runoff.py` `_t_cross` (rain) | interval means at midpoints | linear interpolation between samples | NaN | s |
| `urban_surcharge.py` `crossing_min` (ea-test8) | discharge | `>= FLOWING_M3S`, first or last | NaN | min |

Peak and window rules:

| Where | Rule |
|---|---|
| `klodzko2024.py:572` `peak` | `nanargmax` over on-the-hour samples, returns value and ISO time |
| `nysa2024_lower.py:239` | `argmax` over every snapshot |
| `valley_flooding.py:296` | `max` over the whole run |
| `dambreak_building.py:314-315` | `max` over `t <= window * sqrt(scale)` |
| `coruna.py:398` `window_mean` | mean over `[start, end)` |
| `urban_rain_source.py` `window_index` and `point_value` (ea-test8) | `[a, b]`; a zero-length window is the last output; `peak_level` counts wet samples only |
| `vb/ea-envelopes` `series_value` | `t <= t_s + 1e-9`, all samples |

Proposed:

```python
def first_crossing(times, values, threshold, *, rising: bool = True,
                   inclusive: bool = True, after: float | None = None,
                   last: bool = False) -> NDArray[np.float64]   # per column, NaN if never
def window_mask(times, t_from, t_to, *, closed: Literal["both", "left"]) -> NDArray[np.bool_]
def peak(times, values, mask=None) -> tuple[float, float]       # value, time; nanargmax
```

The helper compares in the dtype it is given and never casts. Test 4 compares float32
depth with 0.01; `float32(0.01)` lies below 0.01, so float32 and float64 comparisons agree
for that threshold, but not for every threshold, so the caller keeps the dtype. Units
(hours, minutes) and Test 4's `inf` stay at the caller. The interpolated crossing of the
rain harness stays local until a second caller needs it. Tie-breaking is the first
sample in every copy (the first index of `flatnonzero`, `argmax`, `nanargmax`); the helper keeps
that. Nysa's `argmax` and `nanargmax` agree because the simulated series has no NaN.

Gates: Test 4 arrival (0.10), Test 5 point 5 arrival, 6A G5 arrival and peak, Coruña
inlet rise and fall (±15 s), Kłodzko level and Q peak value and hour.

## 7. Maximum depth over a run

| Where | Rule |
|---|---|
| `klodzko2024.py:652`, `nysa2024_lower.py:278` | `depth.max(axis=0)` on the full (T, N) float64 stack |
| `urban_rain_source.py` `point_series` (ea-test8) | running `np.maximum` over float32 snapshots, one field kept |

Proposed: `running_max(snapshots) -> float32`. The maximum is exact, so float32 then cast
equals cast then max: bit-identical. Callers: Kłodzko traces and late maps, Nysa's
`h_max`, Test 8, the EA peak-depth rasters the survey lists as not done (Tests 5, 6).
Gates: none gated today (Kłodzko traces and late maps are reported).

## 8. Goodness of fit

- Nash-Sutcliffe: `klodzko2024.py:454` only. No NaN handling inside (the caller masks,
  L630-634), no guard for a flat observed series.
- RMSE: `dambreak_building.py:185` `laboratory_rms` (model interpolated onto the
  laboratory times, then RMS). No other copy.
- Relative L1: `common.py:181` already shared; the rain plane's hydrograph L1
  (`rain_runoff.py` `plane_metrics`) weights by interval length, a different norm.

Proposed: move `nse(sim, obs)` unchanged, add `rmse(sim, obs)`; interpolation stays at the
caller. Both groups need them (Kłodzko and Nysa gauges, Coruña series, Test 6A
laboratory, Test 8 HEC-RAS comparisons). Gates: none (Kłodzko NSE and 6A RMS are
reported).

## 9. Extent scores, rasterisation and masks

| Where | What |
|---|---|
| `klodzko2024.py:438` `contingency` | hit rate, false alarm ratio, CSI and both areas, weighted by cell area; NaN on an empty denominator |
| `nysa2024_lower.py:262` | imports it; scores "all" and "without town" |
| `klodzko2024.py:645-656` | wet-at-start mask (`> 0.05` at START), AoI ∩ footprint mask, trace hit rate (no false side) |
| `klodzko2024.py:659-678` | late maps: snapshot if reached, else maximum depth |
| `nysa2024_lower.py:250-265` | the same masks, wet-at-start at a different time (`START_WET_AT`) |
| `klodzko2024.py:464` `union_shp` | shapefile union in EPSG:2180, imported by Nysa |
| `klodzko2024.py:504` `dlr_flood` | raster sampled at cell centroids (rasterio, one caller) |

Rasterisation is "centroid inside polygon" (`shapely.contains_xy`) everywhere, the cell
counted whole with its area. The same rule builds the Coruña street mask
(`coruna.py:221`) and the Test 5 active area (`valley_flooding.py:152`); Liège has its
own even-odd test (`liege.py:255`). An area-overlap rule would change the Kłodzko S1 hit
rate (gated at 0.75, measured 0.92), so the shared helper keeps the centroid rule.

Proposed:

```python
def contingency(sim, obs, area) -> dict[str, float]            # moved unchanged
def extent_scores(h, flooded, scored, area, depths) -> dict[str, dict[str, float]]
def cells_inside(geometry, xy) -> NDArray[np.bool_]           # contains_xy at centroids
def union_shapefile(path, where=None, crs=2180) -> Geometry
```

Callers: Kłodzko, Nysa, later the EA peak-extent comparisons and any further event.
Gates: Kłodzko S1 hit rate at 0.10 m.

## 10. Datasets, loaders and schedules

Download and checksum:

- `coruna.py:173` `_sha256` and `:207-209`: SHA-256 of the raw Zenodo files, checked
  before building the assets. 1 MiB chunks.
- `external_data.py:92` `sha256_of` (`vb/ea-test8`): the same algorithm and chunk size,
  plus a manifest with size and URL, download to a `.part` file, unpack.
- `klodzko2024.py` and `nysa2024_lower.py`: `PROVENANCE.txt` lists SHA-256 per file; no
  code checks it. `liege.py:8-9`: truncated hashes in the docstring only.

Proposed: `sha256_of` in `common.py`; Coruña and `external_data.py` import it. A
`verify_provenance(data_dir)` for the Nysa 2024 data, reading `PROVENANCE.txt`, is worth
adding but is new behaviour, so it comes after the moves.

IMGW readers: `klodzko2024.py:203` `imgw_daily` and `nysa2024_lower.py:157` `daily_obs`
parse the same `codz` CSV row the same way (hydrological year to calendar year), one at
noon and one at midnight. One row reader, two callers.

EA tables and phase schedules (scientific only, but copies):

| Where | Difference |
|---|---|
| `flood_propagation.py:286`, `floodplain_depressions.py:280` `_load_hydrograph` | identical: minutes to seconds, checks |
| `momentum_obstruction.py:301` | the same checks, times already in **seconds** |
| `valley_flooding.py:109`, `disconnected_water_body.py:116` | minutes, no checks |
| `flood_propagation.py:322` `_hydrograph_phases` | active end clipped to `t_end`; settle phase only if longer than 0 |
| `floodplain_depressions.py:311`, `momentum_obstruction.py:318` | no clip; raise if `t_end` is short; settle phase appended even at length 0 |
| `valley_flooding.py:115`, `urban_rain_source.py` `schedule_8a` and `urban_surcharge.py` `schedule_8b` (ea-test8) | (duration, value) tuples; Test 8B appends the table's last value |
| `*_injected_volume` in Tests 2, 3, 4 | identical |
| `_safe_gif_frames` in Tests 2, 3, 4, `radial_dambreak.py:442`, `dambreak.py:344` | five identical copies (checked, section 12) |
| `valley_flooding.py:131` and `urban_rain_source.py` `block_mean` (ea-test8) | identical copies |

A zero-length settle phase can add a snapshot at a phase end, so it changes the snapshot
list and the determinism hashes; the shared schedule takes `clip_to_end` and
`keep_empty_settle` and each caller passes its present rule. Gates: Tests 2, 3, 4 volume
drift (the injected volume), the repeat-run hashes.

Grid index of a point: `coruna.py:499-500`, `dambreak_building.py:262-263` and
`urban_rain_source.py` `grid_cell_of` (ea-test8) use `floor((x - x0) / dx)`; `floodplain_depressions.py:451-452`
truncates and clips; `disconnected_water_body.py:246` and `floodplain_depressions.py:479`
use Python's `//`. Python `//` on floats is not always `floor(x / dx)` (`1 // 0.1` is
9.0, `floor(1 / 0.1)` is 10). At the default grids the two agree for every Test 1 and
Test 2 point (section 12). Proposed: `grid_index(x, y, x0, y0, dx, dy)` with floor; Tests 1
and 2 keep `//` or are moved only with that check as a test. Gates: Test 1 and Test 2
sill gates.

## 11. Report-only band checks and `summary.json`

The present layouts:

| Harness | Top-level keys | Pass logic |
|---|---|---|
| `coruna.py:751` | gates, correctness, performance, passed | rows with `gated`; passed over gated rows |
| `liege.py:582` | gates, deterministic, stats, correctness | no `passed` key; exit code only |
| `dambreak_building.py:548`, `valley_flooding.py:484` | gates, correctness, performance, comparison, (fail_reasons), passed | all rows |
| `flood_propagation.py:874` (and Tests 2, 3: `:785`, `:872`) | gates, injected volume, probe time, correctness, performance | no `passed` key |
| `swashes.py:452`, `open_boundary.py:618`, `parabolic_bowl.py:219` | gates, correctness, (performance) | no `passed` key |
| `klodzko2024.py:710`, `nysa2024_lower.py:267` | `<tag>.json`, not `summary.json`; `gates` holds booleans | not in `report.py` |
| `vb/ea-envelopes` | adds envelope, envelope_counts, envelope_comparison | rows carry `report_only: true`, `verdict` |
| ea-test8 `urban_surcharge.py` `main` | adds envelope_report_only | rows carry `inside`, `off_by` |
| rain `rain_runoff.py` `main` | adds report_only_bands (name to limit) | ungated rows set `passed: True` even when out of band |

The rain layout makes `report.py` count an out-of-band row as passed
(`report.py:588`). The envelope branch's shape is the furthest along and is the base.

Proposed common shape:

- **Band record**, one CSV per test beside its dataset, `#` comment header naming the
  figure, page, document and the commit or date it was fixed on (the
  `vb/ea-envelopes` format, `ENVELOPE_COLUMNS`), with two additions: `t_from_s` (window
  start; empty means the run's start) so Test 8's windows fit, and `wet_only` (a peak
  over wet samples only, Test 8's rule). Columns: `point, quantity, t_from_s, t_s, low,
  high, uncertainty, rise_m, wet_only, reference, reference_name, figure, page`.
  `hec_ras` becomes `reference` with `reference_name` (HEC-RAS RD-51, LISFLOOD-FP, a
  measurement), so measured-flood checks fit too.
- **Quantities**: `peak_level_m, level_m, depth_m, final_level_m, arrival_s,
  peak_speed_ms`, and for the measured floods `peak_discharge_m3s, peak_time_s,
  hit_rate, false_alarm_ratio, csi`.
- **Row**: `point, quantity, window, value, low, high, uncertainty, verdict
  (inside | below | above | no value), position, off_by, reference, minus_reference,
  source, report_only: true`. No `passed` key, so `report.py` does not count it.
- **Summary**: one key `"report_only": {"rows": [...], "counts": {run: {...}},
  "comparison": [...]}`. The exit code never reads it.
- **`summary.json` writer**: `write_summary(out_dir, *, gates, correctness, performance,
  report_only=None, extra=None) -> int` that always writes `passed` (over rows with
  `gated` not false) and returns the exit code. Coruña's and Liège's per-row tolerances
  (measured value ± allowed error) are already bands and can use the same row for their
  ungated rows (Coruña Set 2 and other n; Liège tests above 2.5 % mass-balance gap).
  Kłodzko and Nysa then write `summary.json` and can join `report.py`.

Changing the layout moves no gate value but changes `report.py`'s tables, so it comes
after the numerical steps.

## 12. CPU checks made for this review

- `_safe_gif_frames` bodies in `flood_propagation.py`, `floodplain_depressions.py`,
  `momentum_obstruction.py`, `radial_dambreak.py`, `dambreak.py`: identical (same md5
  of the six body lines).
- Test 1 points (400, 50) and (600, 50): `//` and `floor` give the same cell at dx 10, 5
  and 2 m; both points are on a four-cell corner (exact tie for nearest-cell).
- Test 2's 16 points at dx 20 m: `//` and `floor` agree; none is on a cell edge.
- Coruña's nine gauges on the `free` mesh (original cell order): `hypot` and squared
  distance pick the same cell; the second-nearest centre is 2.26 to 4.25 cm further.

## 13. Snapshots in host memory

`WorkflowResult.snapshots` is a list of float32 full fields, one per output tick and one
per phase end (`workflow.py:1357-1432`); `capture_momentum_snapshots` adds hu and hv
(12 bytes per cell per snapshot). The solver keeps no maximum and no gauge series
(survey, inventory.md).

Kłodzko, extended box, gated run: 876 480 cells, 82 h (12 Sep 06:00 to 15 Sep 16:00),
output every 30 min, hourly phases plus the S1 cut. Estimates from the code, not
measured:

- One field is 3.5 MB in float32. A 6-hour segment holds about 13 output ticks plus up to
  6 phase-end repeats, with hu and hv: up to about 200 MB in the solver process.
- `run_segments` (`klodzko2024.py:338`) writes each segment's h and hv (float32,
  uncompressed `np.savez`, hu dropped): about 130 MB per segment, 14 segments, about
  1.9 GB on disk.
- Scoring joins them (`:402-419`) into float64 (T, N) arrays for depth and hv: about 165
  unique snapshots, 1.16 GB each, plus the float32 concatenations on the way: about 3 GB
  at peak.

So the segments bound the solver process and make a dropped run resumable; they do not
bound the scoring, which still holds the whole run, in float64, twice. Lower Nysa runs
180 h at the same 30-min output (about 363 unique snapshots): 5.8 GB per million cells
for depth and hv together. Its cell count is not recorded in the repo. Doubling the
output rate or the cells doubles these figures.

What every score above needs per snapshot is small: gauge samples (P values), section
discharges (one value per section), the running maximum (one field), and full fields
only at the image times. A streaming reducer that reads one snapshot (or one segment) at
a time and keeps float32 would cut the Kłodzko scoring from about 3 GB to a few fields.
It is **not bit-identical by construction**: `hv @ lengths` on the (T, N) stack calls a
matrix-vector product, a per-snapshot dot product may sum in a different order, so the
discharge can change in the last bits. That step is therefore last and separate (step 10
below), and its differences are reported, not assumed away. Keeping the maximum or the
gauges on the GPU would be a solver change and is out of scope here.

## 14. Order of extraction

Each step is one commit, moves one family, and is checked before the next. The rule for
"bit-identical": before a local copy is deleted, a CPU test calls the old and the new
function on the same inputs (recorded series and edge cases: ties, NaN, zero length,
values exactly on a threshold) and compares the bytes. The test stays, with the old
copy's output frozen as a fixture.

Re-scoring without the GPU, after a step, where the harness saves what it scores:
Kłodzko and Nysa re-score from their saved segments (rerunning the harness skips saved
segments), Coruña from its per-run npz (times, gauge depths, flows), Liège from its
cached child rows (`<job>.json`). The JSON before and after must be byte-equal. The EA
harnesses save no series; their gate values are compared metric by metric in the one
full suite run after the branches merge, as in
[rerun-bffcf5f.md](../55-benchmark-survey/rerun-bffcf5f.md).

0. **Before the in-progress branches merge**: settle `write_mesh_parquet(manning_n=...)`
   once (one shape check), and agree the band record and row of section 11 so `rain` and
   `ea-test8` adopt the `vb/ea-envelopes` loader instead of their own `Band`.
1. **Pure moves from `klodzko2024.py`**: `contingency`, `nse`, `transect_lengths`,
   `union_shp`, `split_segments`, `Segmented`, `run_segments`, `peak`. Code unchanged;
   `klodzko2024.py` keeps the names as imports (its tests use `k.split_segments`);
   `nysa2024_lower.py` imports from `common.py`. Add the missing CPU tests for
   `contingency`, `nse` and `transect_lengths`. Gates touched: none. Check: Kłodzko and
   Nysa re-score byte-equal.
2. **`sha256_of`** into `common.py`; Coruña and `external_data.py` use it. No numbers.
3. **`sample_cells` and `point_level`** for Tests 1, 5, 6, 8 and Coruña;
   `water_surface_elevation` re-expressed on them (also cuts its memory). Test 3 not
   touched. Gates at risk: none if the test passes (index then cast is unchanged).
4. **`speed`**, with `speed_from_momentum` as a wrapper; Tests 4, 5, 6, 8 pass their
   floor, wet depth and `>` or `>=`. Decide here whether the envelope branch's
   `wet_depth` default should stay 0.0.
5. **Nearest cell everywhere**: Coruña and Kłodzko switch from `hypot` to
   `nearest_cell_indices`; the three `_gauge_cells` wrappers go. Pin the tie rule
   (lowest solver index) in a test. Before switching Kłodzko, compute both indices from
   its saved `geometry.npz`; switch only if equal.
6. **Crossings and peaks**: `first_crossing`, `window_mask`, `peak` for Tests 4, 5, 6,
   the envelope `series_value`, Coruña `response`, Test 8B; each caller passes its rule.
   Gates at risk: the arrival and peak gates of section 6, held by the old-against-new
   test on recorded series.
7. **Discharge and repeated times**: `unique_times(keep=...)`,
   `rate_from_cumulative`, `section_lengths`, `section_discharge` for Coruña, Kłodzko,
   Nysa, rain, Test 8B. Kłodzko and Nysa keep `hv @ lengths` on the stack in this step.
8. **Extent, maximum, fit**: `extent_scores`, `cells_inside`, `running_max`, `rmse`;
   the IMGW `codz` row reader shared by `imgw_daily` and `daily_obs`.
9. **EA tables and schedules, small copies**: `load_table(minutes=...)`,
   `midpoint_phases(clip_to_end=..., keep_empty_settle=...)`, `injected_volume`,
   `safe_gif_frames`, `block_mean`, `grid_index` (Tests 1 and 2 only with the `//`
   check as a test). Then `write_summary` and the report-only key of section 11, with
   `report.py` reading `report_only`; Kłodzko and Nysa write `summary.json`. Plot
   boilerplate (`coruna.py:679-682`, `liege.py:477-480` repeat `_plot_imports`) last;
   plots move no numbers.
10. **Streaming scores** (separate, not bit-identical): Kłodzko and Nysa score segment by
    segment with `sample_cells`, `section_discharge`, `running_max` and fields kept at
    the image times only. Report the before and after of every gate and score, and the
    peak host memory of the scoring, measured.

## 15. Out of scope

- Any change to the solver, shaders or step loop, including GPU-side maxima or gauges.
- Changing a gate, a threshold or a tie rule. Where two harnesses use different rules
  for the same idea, this plan keeps both; choosing one is a separate decision for
  `planning/decisions.md`.
- `klodzko2024_extend.py` beyond noting that it has nothing to share with the scoring:
  it builds a mesh and boundaries (raster masks, pavé call) and has no checksums.
