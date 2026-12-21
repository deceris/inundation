# Drainage Network in the Resident Solver (1D + 2D) — Results

**Status: phase 1 done: the reader and the float64 reference, checked against SWMM.**
Phases 2 to 4 (GPU kernels, street exchange, cost) not started. See [plan.md](plan.md).

## Phase 1: reader and reference

`inundation/network.py` reads `<name>.nodes.csv` and `<name>.conduits.csv` onto
solver cells, and holds the network's equations in float64. The cell lookup of the
links reader moved into `CellLookup` in `inundation/links.py`, shared by both readers;
a node may name its cell by id, by point or by both. Constants are in `tuning.py`
(`NETWORK_*`).

Each step, in the order the kernels will take:

1. **Conduits**: SWMM's momentum equation, once, from the heads at the step's start.
   It has semi-implicit friction and local losses, partial inertial damping, SWMM's
   upstream area weighting and its normal flow limit. A conduit end above its node's
   water takes the lower of its critical and normal depths, as SWMM's free fall does.
2. **Limit**: a node whose conduits would take more than `NETWORK_HELD_FRACTION` of its
   water and this step's inflow has all its outflows scaled down alike, so no volume
   goes below zero.
3. **Nodes**: each node's volume changes by its lateral inflow and its conduit flows.
   Water above the rim floods out; an outfall passes on what its conduit brings.
4. **Depths**: each node's depth comes from its volume through its storage: the
   shaft (`area_m2`), plus half of each conduit it ends, filled to its head. Guarded
   Newton from the last depth finds it to 1e-13 of the node's volume.

The step carries volumes, not depths, so the network's volume closes to float64
rounding whatever the depth search does. Stepping at `network_dt_bound` (0.9 of the
time a wave crosses the conduit) is stable in every case below.

## Against SWMM

SWMM 5.3 (`epaswmm` 5.3.0.dev9) ran the same networks, written out by the tests, with
dynamic wave routing at 0.5 s, the slot surcharge method, partial inertial damping,
normal flow limited at both, no lengthening and SWMM's minimum node area. Both were
compared once a minute over an hour. The figures are the largest difference over the
hour, and the largest difference of the peaks, each as a share of SWMM's largest value.

| Case | Flow, worst | Depth, worst | Flow, peak | Depth, peak | Flooded m³ | Volume gap m³ |
| --- | --- | --- | --- | --- | --- | --- |
| Chain: 3 × 100 m, 0.5 m, 0.5 %, 0.15 m³/s pulse | 2.2 % | 2.6 % | 0.1 % | 0.0 % | 0 | 2.9e-12 |
| Surcharge: 0.4 m pipes at twice their capacity | 3.9 % | 3.4 % | 1.0 % | 1.2 % | 121.7 | 2.0e-12 |
| Tree: two branches dropping into a box trunk, losses | 4.3 % | 6.5 % | 0.2 % | 0.1 % | 0 | −1.1e-12 |
| Backwater: stage 0.9 m above the outfall invert | 8.4 % | 4.3 % | 0.1 % | 0.5 % | 0 | −1.3e-12 |
| Backwater with a flap | 3.8 % | 2.2 % | 0.1 % | 0.5 % | 0 | −1.2e-12 |

The peaks agree to about 1 %. The worst differences come from three things:

- **Empty conduits wetting.** The first wave down a dry chain reaches each node a little
  earlier in the reference (node 0 at 120 s: 0.087 m against 0.099 m). Steady and
  falling flow agree to millimetres.
- **SWMM at a Froude number of 1.** In the tree, the 0.6 m conduit runs right at critical
  flow. SWMM's iterations average the normal flow limit on and off, and its upstream
  node stands 8 mm above normal depth during the recession. The reference stands at
  normal depth.
- **Sloshing.** Still water at the stage sloshes by 1 to 4 cm in both once the pulse
  starts and after it ends, out of phase. Between 5 and 30 minutes the two agree within
  6 mm and 1.5 l/s.

Two rules first matched SWMM less well and were changed:

- With the free-fall depth applied whenever an end is shallower than critical, the
  chain's wetting front ran 4 % ahead. It now applies only when the node's water is
  below the end's invert, a real drop.
- A free outfall at critical depth alone, and a free-falling end left empty, put the
  tree's branch nodes 3 to 4 cm deep. With the lower of critical and normal depth at
  both, the branch nodes match SWMM to the millimetre at steady flow.

## Tests

`tests/unit/test_network.py`, 38 tests:

- The reader: 23. They cover the sidecar paths, cells by id, point or both, rims,
  defaults, the report, and every refused row by name.
- The reference on its own: 10. They cover the slot, depth from volume, storage, a
  box's textbook critical and normal depths, lengthening and the dt bound. They also
  check steady flow at normal depth, still water staying still, volume closing through
  floods, nodes never going below empty, and a flap keeping a high stage out.
- Against SWMM: 5, the five cases above. They skip without `epaswmm`, which is not a
  project dependency; in the dev container they skip.

The network tests take 6 s without SWMM and 46 s with it on the M1. The full suite in the
container: 565 passed, 297 skipped. The links and cache tests on the M1's GPU: 77 passed.

## Left for later phases

- Lengthening is in (`lengthened`) but untested against SWMM's.
- The critical and normal depths are bisections: fine in float64, too slow for a
  kernel. Phase 2 needs a few Newton steps or SWMM's closed forms.
- Street inlets (`inlet_perimeter_m`, `inlet_area_m2`) are read but not used until
  phase 3. Cell outfalls take the cell's level as a stage given by the caller.
