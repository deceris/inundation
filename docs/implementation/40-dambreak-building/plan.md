# 40 — EA Tests 6A and 6B Dam Break Past a Building — Plan

**Status: implemented, see [results.md](results.md).** Adds Tests 6A and 6B of the UK Environment Agency's 2D benchmark set
(Néelz and Pender, 2013, report SC120002), adapted from the laboratory experiment of
Soares-Frazão and Zech (2002).

## The test

A reservoir behind a dam with a 1 m wide opening, and one building in the flume below it.
Vertical walls on every side; no boundary condition.

| | 6A (laboratory scale) | 6B (20 times larger) |
|---|---|---|
| Depth above the dam (x < 0) | 0.4 m | 8 m |
| Depth below the dam | 0.02 m | 0.4 m |
| Manning's n | 0.01 | 0.05 |
| Grid | 0.1 m (about 36 000 cells) | 2 m |
| End | 2 min | 30 min |
| Output at G1 to G6 | every 0.1 s | every 1 s |

It tests hydraulic jumps and the wake behind the building. 6A is the only test of the set
with measurements from a physical model.

## Data

`Test6 dataset 2010` from the Environment Agency's published archive: two rasters
(0.05 m and 1 m, 2.4 MB each) and the output points. Whether the dam and the building are
raised cells in the raster or have to be cut out is read from the data before coding and
recorded.

## How it runs

- Mesh: the raster block-averaged by two to the stated grid; cells of the dam, the
  building and the outside are left out of the mesh, so their faces are walls.
- Initial state from the two depths; no sources, no open boundary.
- Both reconstructions: first order (the default) and `reconstruction="muscl"` of
  [effort 34](../34-muscl/results.md), since shocks and a wake are where they differ.
- Levels and speeds at G1 to G6; rasters of peak level and speed and of the level at the
  stated times.

## What it is compared with

The published archive holds inputs only. The laboratory series at G1 to G6 are plotted in
the report; whether the measurements can still be obtained as numbers is checked first
(the original project site is cited in the specification). If they cannot, the comparison
is with values read from the report's figures, stated as such with the reading error.

## Gates

As built (the measurements could not be obtained as numbers, so the comparison values
were read from the report's Figure 4.25):

| Gate | Threshold |
|---|---|
| Balance | volume constant to 1e-6 (closed domain) |
| 6A, level at G6 | within 0.02 m of the figure at seven times in the first minute |
| 6A, front at G5 | arrives between 3 and 5 s; first peak between 0.08 and 0.125 m |
| 6A against 6B | 6B read at the laboratory's lengths and times; reported, not gated |
| Positivity, finite state, repeat-run agreement | as in Test 2 |

The gate on a level surface at the end, proposed first, was dropped: the water is still
moving when the specified run ends.

## Deliverables

`inundation/bench/dambreak_building.py` and `.md`, a `just` recipe, results in
`results.md`, a ledger row.
