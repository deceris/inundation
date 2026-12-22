# Drainage Network in the Resident Solver (1D + 2D) — Results

**Status: phases 1 to 3 done: the reader, the float64 reference checked against SWMM,
the kernels in the resident step, and the street exchange with its volume balance and
outputs, all checked against the reference, then a review that fixed eight things
([Review fixes](#review-fixes)).** The cost is about 0.32 ms per step on the M1: +11 %
when first measured, +9.5 % of the longer step since effort 48
([Bound on the face depth](#bound-on-the-face-depth)). The NVIDIA timings of phase 4 not started. See [plan.md](plan.md).

## Phase 1: reader and reference

`inundation/network.py` reads `<name>.nodes.csv` and `<name>.conduits.csv` onto
solver cells, and holds the network's equations in float64. The cell lookup of the
links reader moved into `CellLookup` in `inundation/links.py`, shared by both readers;
a node may name its cell by id, by point or by both. Constants are in `tuning.py`
(`NETWORK_*`).

Each step, in the order the kernels will take:

1. **Conduits**: SWMM's momentum equation, once, from the heads at the step's start.
   It has semi-implicit friction and local losses, partial inertial damping, upstream
   area weighting toward the end the flow comes from, and SWMM's normal flow limit. A conduit end above its node's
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

## Phase 2: kernels

Phase 3 reworked these kernels (see [Phase 3](#phase-3-street-exchange)); this section
records them as phase 2 built and measured them.

The pipes run inside the resident step (`gpu_resident_batch`), after the links, as six
kernels in `inundation/vulkan/shaders/resident.py` (`NETWORK_*_GLSL`). Each takes the
step's dt from the device and does nothing on a no-op step:

| Kernel | Threads | Does |
| --- | --- | --- |
| `network_conduit` | conduit | the momentum equation; writes the unscaled flow and the mid area |
| `network_scale` | node | the outflow limit: the factor every outflow of the node takes |
| `network_node` | node | the compensated volume pair, from the lateral inflow and the scaled flows gathered in a fixed order (CSR); floods above the rim, tallies in, flooded and out |
| `network_finish` | conduit | the scaled flow, and the free-fall depth for the next step |
| `network_depth` | node | depth from volume (Newton kept in a halving bracket); an outfall's level |
| `network_bound` | conduit | the next step's bound, into its own dt slot |

The host packs the tables into words once (`network_words` in `network.py`).
`set_network`, `set_network_inflow` and `download_network` are the solver's API; a fresh
run, or `reset`, starts the network from its initial state. The critical and normal
depths stay 24 bisections: they run once per conduit and step, and dispatch overhead
dominates the cost (below).

The network's dt bound goes to word 3 of the dt buffer, not into the surface's
`atomicMin`. The step control applies it after the surface's bound and after the dry
fallback (`dt_init` when no cell is wet), so it only ever shortens a step. Folded into
the surface's minimum, a dry mesh with a wet network would have taken the network's
bound as the surface's own and run at many times `dt_init`. The first step of
a run came before any network bound until the [review fixes](#review-fixes).

The network does not touch the surface yet (phase 3): its inflow is a per-node rate the
caller sets.

### Against the reference

The GPU and `network_step` ran side by side at 0.5 s steps, from empty, with the same
float32 inflow:

| Case | Steps | Depth, worst | Flow, worst | Volume, worst | Flooded m³ | Out m³ | GPU tally gap m³ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chain, 0.15 m³/s | 1 200 | 2.4e-7 m | 1.8e-6 | 8.0e-6 | 0 | 62.25 | 1.1e-13 |
| Surcharged, 0.35 m³/s | 600 | 1.3e-6 m | 6.1e-7 | 2.8e-6 | 37.38 | 48.44 | 8.5e-14 |
| Tree, drops, losses, flap | 1 200 | 9.9e-7 m | 1.8e-6 | 1.3e-5 | 0 | 93.37 | 0 |

Flow is as a share of the inflow. Flooded and out volumes agree to the digits shown. The
GPU's own tally (in = held + flooded + out) closes to float64 rounding of its
compensated pairs.

### Cost

`just benchmark-network-cost` (`inundation/bench/network_cost.py`). It puts 30 minutes
of 50 mm/h rain on the Kłodzko mesh (491,111 cells, M1 Pro, MoltenVK). It runs once
without a network and once with a synthetic grid tree: 3,026 manholes 50 m apart,
3,025 pipes of 0.3 to 2 m sized by Manning for 5 l/s into every manhole, and one free
outfall. Inverts lie 2 m under the bed, so some pipes run uphill and surcharge. Best of
two repeats:

| Network | Steps | Per step | Wall | Cost |
| --- | --- | --- | --- | --- |
| none | 13,871 | 2.911 ms | 40.4 s | |
| 3,026 nodes | 13,871 | 3.198 ms | 44.4 s | +9.9 % |
| 5 nodes (10 min) | 2,754 | 3.147 ms | 8.7 s | +9.6 % |

The cost is the six dispatches and their barriers, about 0.28 ms a step on MoltenVK.
The network's size barely shows: 5 nodes cost as much as 3,026. It is just under the
plan's 10 % target here. Each kernel reads what the one before it wrote across threads,
so they cannot simply merge. Fewer dispatches would need different work per thread
(say, the scale folded into the conduit pass at the price of a second momentum
evaluation). The NVIDIA cards dispatch more cheaply; phase 4 measures them. The network
did not shorten the steps: its bound stayed above the surface's.

### Tests

`tests/unit/test_gpu_network.py`, 12 tests on the GPU (they skip without Vulkan):

- The three cases above against the reference, within 2e-5 m of depth.
- Surcharge floods at the rim and the tally closes.
- Still water at a stage stays still.
- Repeat runs are bit-identical.
- The network's bound sets the step on a dry mesh: the GPU takes the reference's
  adaptive steps, within one.
- An empty network and a network that moves no surface water leave the surface bit for
  bit as it was.
- Bad inflow is refused.

They take 40 s on the M1.

## Phase 3: street exchange

The network now takes water from the street and gives it back, and the workflow reads it
beside the mesh.

### Exchange

- **Inlets.** A manhole with `inlet_perimeter_m` or `inlet_area_m2` takes water from its
  cell. A weir over the perimeter passes `C_w P H sqrt(2 g dH)`; a drowned orifice through
  the area passes `C_o A sqrt(2 g dH)`. The smaller passes, or the one the inlet has
  (`NETWORK_INLET_WEIR` 0.4, `NETWORK_INLET_ORIFICE` 0.6). `H` is the street's water
  over the rim. `dH` is the street's level over the node's head or the rim, whichever is
  higher.
- **Caps.** An inlet takes at most `NETWORK_HELD_FRACTION` of the water its cell holds
  over its rim. Inlets on one cell are scaled down alike when together they ask for more
  than the cell holds over the lowest of their rims.
- **Back onto the street.** A node floods above its rim, or above the street's level where
  the street stands over the rim. Under water its shaft goes on to the street's level, so
  its head reaches the street's and still water stays still. Water crossing between a
  node and a street over its rim moves both levels, so a step moves at most the volume
  that makes the two meet (`network.street_exchange`), each of a cell's nodes counting on
  an equal share of the cell. The tally records the net per node and step. The water in
  a drowned node's shaft counts as held in the network.
- **Cell outfalls.** A `cell` outfall passes its water onto its cell and stands at the
  cell's level. When the cell is higher it backs water up the network, at most
  `NETWORK_HELD_FRACTION` of the cell's water above the outfall's invert per step. The
  reader refuses a cell outfall that shares its cell with an inlet or another cell
  outfall, since nothing would share out that cell's water between them. It also refuses
  an inlet on an outfall.

`network.street_inflow` and `network_step(..., street=Street(depth, area))` hold this
in float64. `StepVolumes` gains `taken`, `returned` and the street's depths after the
step.

### Kernels

Five kernels after the links, down from phase 2's six, although the step now also
changes the surface. Dispatches cost the time (phase 2), so the work was regrouped into
fewer passes:

| Kernel | Threads | Does |
| --- | --- | --- |
| `network_conduit` | conduit | momentum; the new flow goes to a word of its own, so the old one stays until `settle` |
| `network_scale` | node | what the inlet takes (the cell's nodes recomputed in node order), then the outflow limit |
| `network_node` | node | volume from lateral inflow and scaled flows, then the exchange with the street; flooding time |
| `network_settle` | cell, then conduit, then storage node | the cell's depth from its nodes (fixed order, compensated); the scaled flow, free fall and peak flow; the node's depth and peak depth |
| `network_bound` | conduit, then cell | an outfall's depth from its single conduit; the conduit's dt bound; a cell the network wetted marks its block, and one that gained water bounds the surface's dt |

The three jobs in `settle` read nothing the others write. A node and its cell change by
the same float. The static tables are packed into one buffer (binding 19), so the
kernels stay under the 35 bindings MoltenVK has run so far (bindings 0 to 33).

### Against the reference

Each node on a walled 20 m cell of its own: still water there stays still, so the
reference with a `Street` follows the coupled run exactly. Steps of 0.5 s:

| Case | Steps | Depth, worst | Flow, worst m³/s | Street, worst | Taken m³ | Returned m³ | Out m³ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chain, 0.15 m³/s, dry streets | 1,200 | 2.4e-7 m | 2.7e-7 | 0 | 0 | 0 | 62.25 |
| Surcharged, floods onto its cell | 600 | 5.4e-7 m | 5.9e-8 | 1.7e-8 m | 0 | 36.38 | 49.19 |
| Tree, dry streets | 1,200 | 9.9e-7 m | 2.2e-7 | 0 | 0 | 0 | 93.37 |
| Three inlets: weir and orifice, weir, orifice | 600 | 3.8e-8 m | 4.5e-8 | 6.3e-9 m | 66.29 | 0 | 42.95 |
| A node under 1 m of street | 600 | 1.9e-7 m | 3.6e-8 | 7.4e-9 m | 92.48 | 13.72 | 58.10 |
| Chain into a cell outfall | 1,200 | 6.8e-7 m | 1.4e-7 | 8.2e-9 m | 0 | 32.61 | 0 |
| Cell outfall under 2.5 m, backing up | 600 | 4.9e-7 m | 7.5e-8 | 1.1e-7 m | 144.54 | 83.19 | 0 |

The volumes agree with the reference to the digits shown. Street and network together
close to 1e-6 of the volume moved, and the network's own tally closes to its
compensated pairs.

### Workflow

`WorkflowConfig.network_source` and `use_network` work like the links options. By
default the run reads `<mesh>.nodes.csv` and `<mesh>.conduits.csv` beside the mesh when
they are there, and refuses one without the other. `WorkflowResult` gains:

- `network_volumes_m3`: per snapshot, the volumes named in `NETWORK_VOLUME_COLUMNS`: held
  then, and lateral inflow, taken, returned and out since the start;
- per node: peak depth, taken, returned, outfall volume, seconds spent flooding (more
  than `NETWORK_FLOODING_M3S`) and when it first flooded;
- per conduit: peak flow and peak fill;
- the node and conduit ids.

Conduits whose own step limit, running full, is under `network_lengthen_step_s` (0.2 s)
run as longer ones with the same friction loss and normal flow, and the log says how
many. A 0.5 m pipe is affected under 4.4 m. A longer conduit holds more water; 0 turns
this off.

A run's balance: the water at the start, rain and sources plus lateral inflow equal the
street, plus the water
held in the network, plus what left through outfalls, open edges and the ground.

### Cost

`just benchmark-network-cost` on the same Kłodzko setup as phase 2, with a street inlet
on every manhole (1 m perimeter, 0.1 m²). After 30 minutes of rain the network holds
7,470 m³, having taken 9,963 m³ and given back 2,493 m³.

The baseline alone varies by several percent between runs, more than the difference
between versions, so one or two repeats do not settle the cost. The figures here are
medians of 12 pairs of 10-minute runs per version, the two versions taking turns:

| Version | No network | With it | Added | Cost, median of pairs (range) |
| --- | --- | --- | --- | --- |
| Phase 3 as first committed (9ec544a) | 2.956 ms | 3.269 ms | 0.313 ms | +10.5 % (7.0 % to 12.0 %) |
| After the review fixes | 2.961 ms | 3.286 ms | 0.325 ms | +11.2 % (7.4 % to 13.8 %) |

The plan's target of 10 % is narrowly missed on the M1. Phase 3 first reported +9.5 %
from two repeats, which the longer comparison does not support. Regrouping seven
kernels into five did help: single sessions gave +13.8 % and +12.4 % for seven. The time
is dispatches and barriers, not arithmetic (phase 2).

### Tests

- `tests/unit/test_gpu_network.py`, 26 on the GPU: the seven cases above, with peak fill
  and flooding time; a flood landing on its cell; still water at a stage; a still lake
  over grates of different rims and a cell outfall; a lake filling an empty network and
  coming to rest; nodes sharing a shallow cell; bit-identical repeats of four setups; the
  dt bound, on the first step and in a later phase; runs without a network, or with one
  that neither takes nor floods (bit for bit); bad inflow. Three go through the workflow:
  the sidecars read and the balance closing at every snapshot of two phases;
  `use_network=False` and a missing pair; short conduits and the final volumes.
- `tests/unit/test_network.py`: 52 on the host, 5 of them against SWMM. For the street:
  the inlet formulas, a dry street, a full node, the cell cap, inlets sharing a cell,
  the street and network closing together to 1e-13, a still lake on cells from 1 m to
  100 m, water never running from a lower street to a higher one.

The full container suite: 579 passed, 323 skipped. On the M1's GPU, every GPU, cache and
network test: 367 passed, 5 skipped (the SWMM comparisons, which pass when run with
`epaswmm`).

## Review fixes

A review after phase 3 found these, all fixed:

1. **A node's head stopped at its rim whatever stood over it.** A still 1 m lake over two
   grates with rims 0.5 m apart drove 0.55 m³/s through their pipe for good, and water
   ran from a street at 13.1 m to one at 14.0 m. The plan asked for still water to stay
   still with a network present; phase 3 had not tested it under water.
2. **Flows depended on how a conduit was drawn.** The upstream weighting served flow from
   `from` to `to` only. SWMM turns every conduit downhill first. Turning a chain's
   conduits round changed its flow by up to 28 % of the peak; now by nothing.
3. **An outfall whose pipe ends at or above its cell's bed was refused.**
4. **Short conduits slowed the whole run.** `lengthened` was not used, and used the open
   channel's wave speed, not the slot's, which is nine times faster and sets the bound. A
   full 2 m pipe held every step to 0.09 s.
5. **The first step of a run and of each phase ignored the network's bound.**
6. **The last network volumes could be stale.** A run ending between output times added
   its final snapshot only if the surface had changed, so a network still draining under
   a still surface lost its final row.
7. **Outputs the plan asked for were missing**: flooding time and duration, peak fill.
8. **Claims.** The cost (above); the balance was tested at the last snapshot only, and
   bit-identical repeats for one setup only.

The comparison with SWMM is unchanged to the digits of its table.

Sixty random networks on cells of 0.7 m to 5 m, half with three manholes on one cell,
stayed finite and never went below empty, and closed to 2e-13 m³. Some still sloshed after
800 s, by up to 0.3 m in short wide pipes. The swing decays and hardly changes at a fifth
of the step, so it is water swinging with little friction, not the scheme.

## Bound on the face depth

Effort 48 made the source's and the links' dt bound take the wave speed from the depth
above each face. `network_bound` had copied the older form, from a cell's whole depth, for
a cell that gained water from the network. It now uses the same rule as theirs.

A manhole flooding into a 2 m pit with 1.5 m of water in it: 2,329 steps a minute before,
under a quarter of the whole-depth bound's now. Water filling a pit over its rim from a
manhole still creates no clamp mass. While no cell has water above a face, the step
control runs at `dt_init`, as on a dry mesh.

On the Kłodzko setup above it changes nothing measurable: 10,569 steps over 30 minutes
before and after, and the same volumes. There the cells that gain water from the network
do not set the step. The cost again, on top of effort 48, medians of 4 pairs of 30-minute
runs per version:

| Version | No network | With it | Added | Cost, median of pairs (range) |
| --- | --- | --- | --- | --- |
| Whole depth | 3.448 ms | 3.764 ms | 0.329 ms | +9.6 % (9.1 % to 11.0 %) |
| Face depth | 3.453 ms | 3.773 ms | 0.320 ms | +9.3 % (8.8 % to 9.8 %) |

The network adds the same time per step as before effort 48. The share is smaller because
the step without it takes longer, not because the network got cheaper.

`tests/unit/test_gpu_source_bound.py` holds the two pit cases; the first fails on the old
kernel.

## Left for later phases

- `lengthened` differs from SWMM's, which uses the open channel's wave speed.
- The critical and normal depths are bisections, in the kernels too (24). Dispatches,
  not arithmetic, cost the time today; revisit if profiling on NVIDIA says otherwise.
- The inlet coefficients are generic; HEC-22 curb and grate ratings would need inlet
  types from the tool that writes the network.
- A manhole with no inlet lets water out under a flooded street but none in.
- SWMM's comparison covers the pipes with dry streets only.
