# Urban surcharge benchmark (EA Test 8B)

UK Environment Agency "Benchmarking the latest generation of 2D hydraulic modelling
packages" (Néelz and Pender, 2013), **Test 8B, surface flow from a surcharging sewer in an
urban area**, run from the published May-2010 dataset with the drainage network of effort
49 as the pipe. Harness: [urban_surcharge.py](urban_surcharge.py). Effort:
[docs/implementation/58-ea-test8/](../../../docs/implementation/58-ea-test8/).

## What it validates

Water rising through one manhole from a pipe that cannot carry its peak, then spreading
between buildings over real 2 m terrain to the low streets: the network's flooding onto the
street, flow around many building walls, and the pond at 5 h. It is the first case where
the network's exchange with the street is compared with anything outside the repo.

## Dataset

As Test 8A: `just benchmark-data ea-test8`, then
`benchmark_assets/_external/ea-test8/Test8B dataset 2010/` (`--dataset-dir` to override).
Without it the harness exits with code 2 and a one-line hint; its data tests skip.

| File | Use |
| --- | --- |
| `Test8DEM.asc`, `Test8RoadPavement.asc`, `Test8Output.csv` | as Test 8A |
| `Test8Buildings.asc` | 1 under buildings, no data elsewhere |
| `Test8B-pipe-inflow.csv` | 1.6 m³/s base, 6.28 m³/s at minute 118 |
| `Test8BPipeGeometry.xls` | chainages, inverts, diameter, n, manhole; constants in the harness |

## Setup

| Parameter | Value | Meaning |
| --- | --- | --- |
| Grid | the 8A grid less 8 575 building cells: 87 144 cells | a cell is a building when half its pixels are; buildings are holes (walls) |
| Manning `n` | 0.02 on roads and pavements, 0.05 elsewhere | as 8A |
| Pipe | circular 1.4 m, n 0.017, 1 340 m, 8 nodes, inverts 39.17 to 23.49 m | the spreadsheet |
| Manhole | node 1 at 467 m: 1 m², rim 31.46 m, on the cell east of the published point (bed 31.26 m) | the spreadsheet |
| Other nodes | sealed (rim 100 m above the invert), on cells along a line west of the manhole | the specification calls the course irrelevant |
| Outfall | free, the last node | specification |
| Inflow | the table into node 0 through `SimulationPhase.network_inflow_m3s`, 60 s phases at mid-phase values, equal ones merged | specification |
| Spin-up | 3 600 s at 1.6 m³/s before t = 0 | the specification's baseflow |
| Initial street, boundaries, rain | dry, closed, none | specification |
| End, output | 18 000 s after the spin-up, every 30 s | specification |
| Dry-street step | 0.5 s (`dt_init`), shortened by the network's bound | |

The manhole's discharge is the change of the network's `returned` volume over each 30 s
output interval (there is one manhole and no inlet, so nothing is taken back).

## Known deviation: two-way coupling

The specification says the street does not affect the manhole's outflow. The network's
exchange is two-way: once water stands over the manhole's rim, the manhole stands at the
street's level. The harness records how far the street stood over the rim while the
manhole flowed.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark;
a known failure carries its written explanation in the harness and still fails
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
They are built in `run_checks`, the same 13 at each order.

| Check | Limit | Basis |
| --- | --- | --- |
| street balance | street volume at the end within 1e-6 of the manhole's returned volume | dry start, closed boundaries |
| network balance | inflow + taken = held + outfall + returned, within 1e-6 of the inflow | the network counts every volume |
| network inflow | equal to the phases' volume within 1e-6 | the published table |
| dry spin-up | nothing returned onto the street before t = 0 | specification |
| steady baseflow | outfall within 1 % of 1.6 m³/s over the spin-up's last 10 min | effort 58 |
| depth finite, not negative | min h ≥ 0 | |
| repeat runs | bit-identical | only with `--repeats` of 2 or more; one run is "not checked" |
| manhole volume | 4 954 to 5 840 m³ | Table 4.11, the nine packages |
| manhole peak discharge | 2.0 to 2.2 m³/s | Figure 4.46 |
| peak level at points 1 and 2 | 27.61 to 27.645 m, 28.72 to 28.755 m | Figure 4.47 |
| final level and peak speed at point 3 | 24.20 to 24.28 m, 0.35 to 0.75 m/s | Figures 4.47 and 4.48 |

The ranges are in `benchmark_assets/Test8 envelope/Test8Benvelope.csv`, in the shared band
shape of `bench/common.py`, and were fixed before the first run; see the effort's
`plan.md`. The manhole's volume is the network's own returned volume.

Known failure: at first order the manhole puts 4 929 m³ on the street at up to
1.99 m³/s, below every package. The cause is the two-way coupling above; the explanation
stands at the check (`TWO_WAY_MANHOLE`) with the values of 2026-12-28, and the check
reports "moved" if the volume changes by more than 5 m³. Second order is just inside
(4 974 m³, 2.02 m³/s).

### Shown without a verdict

- The start of the outflow (80 to 88 min), its peak time (about 120 min) and its end
  (about 155 min). The report gives them in sentences only, two as one value without a
  spread, and the harness reads them on 30 s outputs with its own threshold of
  0.01 m³/s.
- The one-way reference. To size the two-way deviation, `one_way_reference` runs the same
  pipe and phases in the float64 reference network (`inundation/network.py`) with no
  street, so the manhole spills whatever is over it. It is not a result of the model: its
  manhole values are listed as run `one_way_reference` beside the packages, and the only
  check on it is that they are finite. Its volume, and the two-way volume minus it, are
  under `two_way_deviation`. Its discharge is the dashed line in `test8b-manhole.png`.
  Outputs at a shared phase boundary count once.

`summary.json` holds the check list under `checks` and the verdict under `passed`; the
street over the rim while the manhole flows is under `two_way_deviation` and the manhole
series under `manhole_series`.

## Running

```sh
just benchmark-data ea-test8
just benchmark-urban-surcharge --gif
```

Outputs in `--output-dir` (default `.tmp/urban-surcharge-bench`): `summary.json`,
`test8b-manhole.png` (discharge and street over the rim), `test8b-levels.png`,
`test8b-speeds.png`, peak-depth maps and, with `--gif`, depth animations.
