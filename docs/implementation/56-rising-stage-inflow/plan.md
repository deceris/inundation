# Rising Stage Inflow — Plan

**Status: implemented, see [results.md](results.md).**

## Why

A run on the Szczecin L4 lower-Odra mesh (2.85 M cells, MUSCL, warm start) ramped the
`Stage` at its Trzebież edge from 0.176 m to 1.2 m over 2 h. From 660 s on, dt fell from
0.05 s to 0.01 s. Cells on the edge drew water in at 61 to 68 m/s, and by 1800 s the
level near the edge was -1.96 to +2.08 m where the stage asked for 0.43 m. The run
failed the same way on the cluster (GTX 1660) and on the Mac.

## Cause

A `Stage` ghost had the stage's depth `H` whatever the flow did, and took its normal
velocity from the outgoing characteristic, `un = unL + 2 (cL - sqrt(g H))`. The
Riemann state at the edge then has depth `H` exactly. For water drawn in, the edge
gives every cubic metre the stage plus its velocity head `un^2 / 2g`: energy that the
water beyond the edge does not have. The faster the inflow, the more energy the edge
gives. First-order fluxes take that energy out as numerical dissipation. With MUSCL,
over a sill (a bed that drops inside the edge) nothing takes it out, and the inflow
speeds up without bound.

The evidence (see [results.md](results.md)):

- On L4 the inflow at the worst edge cell grew as `dv/dt ~ v^2`: `1/v` fell by about
  0.6 s/m per minute, from 2.44 at 420 s to 0.51 at 600 s, which puts the blow-up near
  650 s. Cells 10 to 50 m inside stood 1 to 3 cm above the stage while the inflow sped
  up. Both show energy that comes in at the edge.
- First-order on the same L4 window stays stable.
- A small basin reproduces it: a 1 km by 400 m triangle mesh whose bed drops from
  -1.1 m to -2.5 m in the first 25 m inside the edge. It blows up with MUSCL. It stays
  stable with first order, with a flat bed, and when the same water comes through an
  `Inflow` edge instead of a `Stage`.

## Fix

Water drawn in through a `Stage` edge comes from water at rest at the stage. The ghost
keeps the outgoing characteristic and keeps the stage's head:

```text
un + 2 sqrt(g hG) = unL + 2 cL
hG + un^2 / 2g    = H
```

With `s = sqrt(g hG)` and `R = unL + 2 cL` this is
`s = (2 R + sqrt(12 g H - 2 R^2)) / 6`. When `R` falls below the critical value
`sqrt(2 g H / 3)`, the ghost is critical: `hG = 2 H / 3`, `un = -sqrt(g hG)`. That is
the most a level at rest can feed. Water at rest has no velocity along the edge, so the
inflowing ghost has none either. A ghost that copied the cell's velocity along the edge
gave inflowing water that velocity's head too: on L4, after 1 h, edge cells beside the
fairway ran at 6.7 m/s along the edge with the level 0.6 m below the stage. Outflow, rest and supercritical outflow are as
before. The level of inflowing water at the edge now stands below the stage by its
velocity head. A dry cell under a stage now fills at critical depth, not as a Ritter
dam break.
