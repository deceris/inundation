# Drainage Network in the Resident Solver (1D + 2D) — Results

**Status: phases 1 and 2 done: the reader, the float64 reference checked against SWMM,
and the pipe kernels in the resident step, checked against the reference.** Phase 3
(street exchange) and the NVIDIA timings of phase 4 not started. See [plan.md](plan.md).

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

## Phase 2: kernels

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
bound as the surface's own and run at many times `dt_init`. As for the links, the first
step of a run comes before any network bound.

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

## Left for later phases

- Lengthening is in (`lengthened`) but untested against SWMM's.
- The critical and normal depths are bisections, in the kernels too (24). Dispatches,
  not arithmetic, cost the time today; revisit if profiling on NVIDIA says otherwise.
- The network's volumes are not in the run's snapshots or the workflow yet.
- Street inlets (`inlet_perimeter_m`, `inlet_area_m2`) are read but not used until
  phase 3. Cell outfalls take the cell's level as a stage given by the caller.
