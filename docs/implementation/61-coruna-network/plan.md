# A Coruña Street with the Drainage Network — Plan

**Status: done, see [results.md](results.md).** Bands fixed before the first run.

## Why

`inundation/bench/coruna.py` runs the A Coruña rain street (Zenodo 7941067, CC BY 4.0)
with the inlets as holes (`free`: each inlet takes all the water that reaches it) or as
prescribed sinks. Its findings: inlets 2 and 3 take 5 to 11 points too much of the total
and inlet 4 too little, because a hole has no capture efficiency; and at 30 mm/h the
inlets rise 17 to 24 s early, because the model has no initial losses.

The drainage network of effort 49 takes street water through inlets with a weir or
orifice rating and carries it through pipes to an outfall. Its street exchange has been
checked only against the repo's own float64 reference
([rerun-bffcf5f.md](../55-benchmark-survey/rerun-bffcf5f.md) section 3.5). The A Coruña
dataset measures the inlets, the manhole covers, the grate and the outfall of a real
sewer under the street, so it is the first measured case for the network
([drainage-literature.md](../55-benchmark-survey/drainage-literature.md) section 3, row
3.10).

## What the dataset gives

Read from the downloaded record (00 to 07) before anything was built.

- `02_Geometries.zip`: the sewer as SWMM shapefiles (`ud_network_SWMM_junctions`,
  `_conduits`, `_outfalls`). Four manholes MH1 to MH4 with invert and maximum depth, two
  pipe heads PI1 and PI2, one free outfall, six circular conduits (0.24 m main line, 0.194 m
  side pipe) with length, Manning n 0.005 and offsets. The same numbers are in Table 3 of
  `01_Physical_model_description.pdf`. The rims (invert plus maximum depth) lie within
  2 mm of the DEM's road surface at MH1, MH2 and MH4, and 8 mm above it at MH3.
- Table 2 of the same PDF: each 0.5 m by 0.2 m inlet is "directly connected to the
  nearest manhole"; the grate and the four roof gullies drain to the manholes through
  90 mm PVC pipes (roof 1 to MH1, 2 to MH4, 3 to MH3, 4 to MH2; grate to MH4).
- `06_Hydraulic_tests_database.zip`: per test, at 0.2 s, the four inlets, the outfall,
  the four roof outlets and nine surface depths; the manhole covers and the grate as one
  steady value each (Set 1 only).

What it does not give:

- **Manhole shaft size.** Not in the shapefiles or the PDFs. The covers in the surface
  geometry are 0.2643 m² (0.58 m across); that area is taken as the shaft's.
- **Gully pots and their lead pipes.** The inlet flow is measured at a triangular weir
  at each gully pot's outlet. The pot's size and the lead pipe to the manhole are not
  given, so each inlet sits on its manhole node and the pot's storage is not modelled.
- **Pipe depths.** `05_Experimental_procedure.pdf` says depths were measured "at
  different points of the road surface and pipes", but the database holds only the nine
  surface gauges. Nothing in the network is compared with a measured depth.
- **The roofs after about 235 s.** In every block test the four roof series rise at 120
  to 150 s, hold a plateau, and fall to zero from about 240 s, while the rain runs to
  360 s. The roofs keep draining into the sewer: the measured outfall minus inlets,
  covers and grate over 300 to 350 s equals the sum of the roofs' 180 to 230 s plateaus
  to within 1 % (T01 0.305 against 0.311 L/s, T02 0.528 against 0.525, T03 0.843 against
  0.847). The roof series after 230 s are a recording artefact, not flow.

## Model

The street is `coruna.py`'s, unchanged: 5 cm cells on the dataset's DEM, the measured rain
maps, Manning's n 0.016, the grate as an overfall, the manhole covers as sinks of their
measured steady flow shaped by the measured total inlet flow. Set 1 only (T01, T02, T03),
because only Set 1 has cover and grate data.

The new harness, `inundation/bench/coruna_network.py`, imports `coruna.py`'s loaders, mesh,
phases and scoring, and adds:

- **Inlet cells.** Each inlet's 40 DEM cells become one cell, the 0.5 m by 0.2 m grating,
  with the mean of their beds. Its edges keep every 5 cm vertex, so it meets its
  neighbours edge for edge. A node takes water from one cell only; a node on one of 40
  cells would only see a 5 cm square of the inlet.
- **Nodes.** MH1 to MH4 on their inlet's cell, invert from the dataset, rim the cell's bed
  (the inlet's grating), shaft 0.2643 m², inlet perimeter 0.9 m (the three sides open to
  the road; the fourth lies against the kerb, as in the usual grate-inlet weir), inlet
  area 0.1 m² (the gross grating: the dataset gives no open area). Coefficients are the
  solver's `NETWORK_INLET_WEIR` 0.4 and `NETWORK_INLET_ORIFICE` 0.6, not changed. The
  weir governs below 1.5 A / P = 0.17 m of water, so every inlet here is a weir. PI1, PI2
  and the outfall lie beyond the street polygon; they go on the nearest street cell, the
  pipe heads with no inlet and a shaft of their pipe's cross-section, the outfall free.
- **Conduits.** The six from the shapefile: lengths, diameters, n 0.005, offsets. No
  entry or exit losses (none given). Lengthening is off (`network_lengthen_step_s` 0), so
  the pipes hold their real volume.
- **Lateral inflow** into each manhole, per 5 s phase: its roof's measured outlet flow,
  and the water its cover's sink takes off the street. Roofs: the measured series up to
  230 s; after that each roof's 180 to 230 s plateau times the shape of the same roof in
  the roof-only test of the same rain (R01, R02, R03, normalised by their 300 to 350 s
  mean), which holds through 360 s and then falls.
- **Grate.** The grate stays the overfall of `coruna.py`; its modelled flow is added to the
  network's outfall without routing (the 90 mm pipe to MH4 and 2.4 m of pipe to the
  outfall are not modelled for it).
- **Readout.** The workflow keeps only network totals per snapshot. The harness wraps the
  solver's `download_network`, which the solver calls at every 1 s snapshot, and keeps
  each node's taken and outfall volumes and depths; it wraps the solver's `run` to set the
  lateral inflow at each phase. No solver or workflow code changes.

## Variants

- `network`: the model above. Run twice for the repeat gate.
- `balance`: the same without the cover sinks and their lateral inflow, so every volume in
  and out is known: the hard balance gate runs on it.
- `coruna.py`'s `free` variant at n 0.016 on the same machine, for the side-by-side.

## Bands, fixed before the first run

Report-only, stored in `summary.json` with their bands, never failing the harness:

| Check | Band |
| --- | --- |
| Inlet share of the total steady inlet flow (300 to 350 s), each inlet | measured closure error + 5 points |
| Inlet time to half rise and half fall, each inlet | ±15 s |
| Total steady inlet flow, model over measured | 1 ± (closure + 0.05) |
| Outfall steady flow (300 to 350 s, above its 60 to 115 s base), model over measured | 1 ± (closure + 0.05) |
| Outfall time to half rise and half fall | ±15 s |
| Outfall volume over 0 to 600 s above its base, model over measured | 1 ± (closure + 0.05) |

The closure error is `coruna.measured_closure`: |(inlets + covers + grate) / rain on the
street − 1| over 300 to 350 s. The first two rows are `coruna.py`'s own gates, so the
`network` and `free` runs are scored alike. The model's outfall is the network's outfall
plus the modelled grate; the measured one includes the roofs, which enter the model as
lateral inflow from the measured series.

Hard gates (the harness fails on them):

1. Every run finite, no negative depth.
2. Repeat runs bit-identical: the final depths and every node's final taken and outfall
   volumes.
3. The network's own tally at every snapshot: |held − (lateral + taken − returned − out)|
   ≤ 1e-6 of (lateral + taken), or 1e-9 m³ when that is smaller.
4. In the `balance` run, street and network together: |street + held + network out + open
   out − open in − rain − lateral − clamp| ≤ 1e-4 of the rain volume.
5. In the `network` run, the same residual not below −1e-4 of the rain volume (no water
   lost); its positive part is the cover sinks' shortfall, reported.

## Reported beside the bands

- Per inlet, the steady depth on the inlet cell `H`, the model's weir coefficient
  `Q / (P H sqrt(2 g H))` (0.4 if the inlet is not capped) and the coefficient that would
  give the measured flow at the same depth. This is the rating the measurement asks for,
  to first order: a different coefficient would change `H` too. Nothing is tuned.
- The same inlet numbers from the `free` run, the grate's steady flow against its
  measurement, the node depths and pipe fills (no measurement to compare).

## Out of scope

Tuning any coefficient; Set 2; Manning's n other than 0.016; gully pot storage; changes to
the solver, its shaders or the step loop.
