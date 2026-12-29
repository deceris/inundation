# A Coruña street with its sewer

Measured case for the drainage network (effort 49). Harness:
[coruna_network.py](coruna_network.py). Effort:
[docs/implementation/61-coruna-network/](../../docs/implementation/61-coruna-network/).

## What it validates

The A Coruña rain street of [coruna.py](coruna.py) (Zenodo 7941067, CC BY 4.0), with
the four kerb inlets as street inlets of the drainage network instead of holes. Each
inlet takes the smaller of a weir over its open perimeter and an orifice through its
area, with the solver's generic coefficients, and feeds the dataset's own sewer. The
measured inlet and outfall hydrographs test the inlet rating, the network's routing and
the exchange between street and network. Nothing in the network was compared with a
measurement before.

## Setup

| Item | Value | Source |
| --- | --- | --- |
| Street, rain, n, grate, manhole covers | as `coruna.py`, Set 1 (T01 to T03) | dataset |
| Inlet cell | the 40 DEM cells of each 0.5 m × 0.2 m grating merged into one | dataset geometry |
| Inlet rating | perimeter 0.9 m (three sides; the fourth against the kerb), area 0.1 m², `C_w` 0.4, `C_o` 0.6 | solver defaults |
| Manholes | MH1 to MH4 on their inlet's cell, inverts from Table 3, shaft 0.2643 m² (the cover's area) | dataset; shaft assumed |
| Pipes | six circular, 0.24 m and 0.194 m, n 0.005, lengths and offsets | SWMM shapefiles |
| Outfall | free, on the last street cell | dataset |
| Lateral inflow | roofs (measured, plateau held after 230 s), and the covers' sinks | dataset |

Lengthening of short conduits is off, so the pipes hold their real volume.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the harness
(the rule: [effort 72](../../docs/implementation/72-checks-and-explanations/plan.md)).
A known failure carries its written explanation at the check, in `coruna_network.py`,
and still fails. All limits are those
[plan.md](../../docs/implementation/61-coruna-network/plan.md) fixed before the first run.

Health, in every run (`network` and `balance`):

| Check | Limit |
| --- | --- |
| finite, no negative depth | min h ≥ 0 |
| network tally at every snapshot | within 1e-6 of the water moved |
| street and network balance | within 1e-4 of the rain volume |
| repeat runs | bit-identical (depths and node volumes); "not checked" after a single run |

The `balance` runs close to 1e-9 m³. The `network` runs fail the balance by 6.6, 12.9 and
17.3 L: the water the cover sinks asked for and did not get. It is the explained failure
of `coruna.py`'s free runs, with the same explanation.

Against the laboratory, in the `network` runs (18 checks a run):

| Check | Limit |
| --- | --- |
| each inlet's time to half rise and to half fall | ±15 s of the measured time |
| each inlet's share of the total steady inlet flow | measured closure error + 5 points |
| total steady inlet flow, model over measured | 1 ± (closure + 0.05) |
| grate steady flow, model over measured | 1 ± (closure + 0.05) |
| outfall steady flow and outfall volume, model over measured | 1 ± (closure + 0.05) |
| outfall time to half rise and to half fall | ±15 s |

Failures that carry an explanation (values of 2026-12-28):

| Check | T01 | T02 | T03 | Explanation |
| --- | --- | --- | --- | --- |
| inlet 3 rise | 19 s early | passes | passes | no initial losses, no gully pot storage |
| inlet 4 share | −13.5 points | −11.1 | −7.7 | no capture efficiency |
| grate flow | +19 % | +16 % | +17 % | the water inlet 4 lets past |
| outfall rise | 27 s early | 19 s early | passes (15 s) | no storage downstream of the inlets |
| outfall fall | 22 s early | 22 s early | 22 s early | the same |

Details: [results.md](../../docs/implementation/61-coruna-network/results.md).

## Context, without a verdict

- The depths at the gauges: the measured rises are below the DEM's accuracy
  (as in `coruna.py`).
- Per inlet, the weir coefficient the measured flow would need at the model's depth: a
  diagnostic, not a measurement.
- Every comparison of the `balance` runs with the laboratory: that variant has no cover
  sinks, so the measured flows are not what it predicts. It is run for the balance.

## Running

```sh
# once: the sewer, outfall and roof series from the downloaded record
.venv/bin/python -m inundation.bench.coruna_network --build-assets <dir with 02_ and 06_ zips>
# T01 to T03, network twice and balance once each: about 6 min a run on an M1 Max
.venv/bin/python -m inundation.bench.coruna_network
```

Outputs go to `.tmp/coruna-network-bench/`: `summary.json`, one `.npz` per run and one
plot per test.
