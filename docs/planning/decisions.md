# Decisions

Settled engineering choices and their rationale. Open work belongs in
`roadmap.md`; measurements belong under `../implementation/`.

## Vulkan reference implementation

`fixed_dt_batch_barrier` is the validated barrier reference. The older
`fixed_dt_batch` path omitted a compute barrier between dependent dispatches,
causing a read-after-write race, rapid divergence, and nondeterminism.
`gpu_resident_batch` independently confirms the corrected results.

## Mesh representation

Flux and update stages retain CSR adjacency with packed signed edge
orientation. Fixed per-cell gather order supports deterministic accumulation;
int32 CSR offsets fail explicitly before overflow.

## Simulated-time precision

Long-horizon simulated time must use float64 or integer representation. Float32
resolution becomes too coarse for ordinary timesteps at production horizons.

## Momentum state

Initial depth and both momentum components are preserved across workflow
preparation and phase resets. Final momentum downloads are part of the retained
warm-start and velocity-scoring contract.

## Hydrostatic interface correction

The Audusse source correction is part of both Vulkan GLSL flux variants. Each
cell uses its own actual and reconstructed depth along its own outward normal.
This reduces lake-at-rest velocity from roughly 0.3–0.5 m/s to below 1e-4 m/s.

## Momentum-obstruction benchmark

The published Test 3 dataset is accepted only with a paired equal-volume
still-water control. After the hydrostatic correction, the release ponds
0.047 m beyond the obstruction while the control remains exactly dry. This
makes the far pond a momentum signature rather than numerical leakage.

## Float32 mass floor

Flood-propagation drift worsened under timestep and grid refinement and then
saturated. This is consistent with small `dt * dh` increments being absorbed
by float32 state, but remains a hypothesis until a float64 state comparison.
The 1e-3 mass gate applies only to the measured Test 4 configuration.

## Mesh-sourced Manning roughness

A mesh file may carry a per-cell `manning_n` column (GeoParquet, GeoPackage).
When present it defines roughness per cell; otherwise `config.manning_n` applies
uniformly. Precedence is initial-state `n_mann`, then the mesh column, then the
config value, so a restart keeps the roughness its saved state was calibrated
with. The column must be finite and positive — rejected rather than clamped —
and it follows its source cell through `hilbert_reorder` into solver order.
Absent roughness round-trips through the geometry cache as `None` (stored as an
empty array), so a reloaded geometry is indistinguishable from one built
without the column.
Evidence: [`20-mesh-cache-artifacts/`](../implementation/20-mesh-cache-artifacts/plan.md).

## Geometry cache artifacts: explicit path

A cache-only job gets its geometry from an explicit artifact path
(`WorkflowConfig.geometry_cache_source`), not from a manifest lookup or a
content hash of the built arrays: callers that preprocess meshes in an earlier
pipeline stage own naming and versioning in their own storage layout, and the
accepted tradeoff is that a mismatched artifact is the caller's problem. The
one hazard the caller cannot see is checked — the artifact records the cache
format version and refuses to load under a different `GEOMETRY_CACHE_VERSION`,
and its build-time reorder mode must match `WorkflowConfig.use_hilbert_reorder`
(a mismatch is rejected) so cell ordering can never disagree with the caller's
intent.
When set, the artifact takes precedence over `geometry_cache_dir` and
`mesh_source`, which are then never read; `mesh_source` may be `None`.
Evidence: [`20-mesh-cache-artifacts/`](../implementation/20-mesh-cache-artifacts/results.md).

## Resident simulated clock: integer ticks

`gpu_resident_batch` keeps simulated time on device as a `uint64_t` count of
2⁻²⁰ s ticks, and quantizes each step's dt down to whole ticks so the clock
advances by exactly the dt the physics used. A float64 clock was rejected:
Apple GPUs under MoltenVK have no `shaderFloat64`, so the reference platform
could not run it, and even float64 would leave the clock only approximately
equal to the summed dt. A compensated float32 pair was rejected because it
depends on the shader compiler not reassociating floating-point arithmetic.
Evidence: [`21-resident-clock-and-batch-loop/`](../implementation/21-resident-clock-and-batch-loop/plan.md).

## Nysa volume deficit: not the clock or the clamp

With the integer tick clock the Nysa 24 h run still loses 1.26 % of injected
volume, growing with the wet area, with zero clamp volume. The remaining
suspect is float32 state arithmetic; it is handled by the float64 or
compensated-state work, not by further clock changes. Evidence:
[`21-resident-clock-and-batch-loop/results.md`](../implementation/21-resident-clock-and-batch-loop/results.md).

## Active set: exact block skipping

`gpu_resident_batch` skips 256-cell blocks outside the two-ring of blocks that
hold water or momentum, recomputed every step. Two cell rings bound what one
Heun step can change, so results match the full step; there is no
approximate threshold to tune. Compacted lists were rejected because Kompute
has no indirect dispatch. Evidence:
[`22-active-set/results.md`](../implementation/22-active-set/results.md).

## Deterministic accumulation by default

`gpu_resident_batch` sums fluxes and CFL terms per cell in the fixed order of
the mesh CSR instead of with float `atomicAdd`, so repeated runs are
bit-identical on one device and driver. This restores the roadmap invariant
that kernel restructuring preserves per-cell gather order. It is the default
because it costs nothing: dry edges write nothing and cells with no live edge
skip the sum, so it is as fast as the atomics on a fully wet mesh and faster
on Nysa. The atomic path stays behind `deterministic = False` as a fallback.
Bit-identity across devices or drivers is not claimed. Evidence:
[`23-deterministic-accumulation/results.md`](../implementation/23-deterministic-accumulation/results.md).

## Dry cells carry no momentum

A cell whose Heun-averaged depth is below `dry_tol` ends the step with zero
momentum. Before, the corrector blended the start-of-step momentum into the
average while the stage result had zeroed it, so a drying cell kept half its
momentum, halved it for ~150 steps, and fed it back on rewetting. The
active-set wet test is now depth alone. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## HLLC dry-bed wave speeds and a flux-consistent CFL bound

A face with a dry side uses Toro's dry-bed estimates (`u ∓ 2c`); the Roe
average gave about 0.7c there. The CFL bound is the largest wave speed the
flux assumed on each edge — the resident corrector takes it from the flux
itself, the prologue and host-driven CFL kernels reconstruct the face states
the same way — rather than `|u| + c` of the raw states, so it covers the
dry-bed speeds and is tighter on wet-wet faces. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Face depths from per-edge bed steps

The kernels reconstruct the face depth as `h - dz` with `dz = z_face - zb`
precomputed per edge in float64 from the float32 bed, instead of
`h + zb - z_face` in float32, which at a bed hundreds of metres above the
datum loses the low bits of the surface elevation. The device no longer reads
the bed; binding 3 carries the `(dzL, dzR)` pairs. Geometry cache format
version 5. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Compensated depth on the resident backend

`gpu_resident_batch` keeps each depth as an exact float32 pair `(h, h_lo)`
and adds every increment with Knuth's two-sum, so nothing below half an ulp
is rounded away; the flux kernels read `h` alone. This replaces the float64
state reference the roadmap called for: on a closed valley the volume change
net of clamp mass and sources is ~5e-10 relative over several thousand steps,
against ~1e-6 for the plain update, and the plain drift has one sign and
grows with the step count, as the Nysa deficit did. A float64 state was
rejected for the same reason as a float64 clock (no `shaderFloat64` on the
MoltenVK reference platform). The earlier worry that a compensated pair
depends on the shader compiler proved real and is handled: MoltenVK's default
fast math reassociates the two-sum away, so the solver sets
`MVK_CONFIG_FAST_MATH_ENABLED=0` before creating the instance (no measurable
cost). A wall edge passes exactly zero mass flux for the same reason. Default
on; `compensated = False` keeps the plain update. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Resident backend is the default; the unbarriered batch is closed

`WorkflowConfig.solver_impl` defaults to `gpu_resident_batch`, the backend
every gate runs on. `fixed_dt_batch` refuses to run; its barrier subclass
remains the host-driven reference. Element counts reach the shaders as
`uint` bit patterns (a float value is exact only to 2^24), and
`build_geometry` rejects cells at or below the CFL kernels' area floor.
Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Courant number 0.8 on the resident backend

`gpu_resident_batch` recomputes the CFL bound every step from the wave
speeds the flux assumed, so the 0.8 safety factor it inherited from the
batch backends (which reuse one dt for several steps) is gone and the CFL
number is its only knob. In the solver's perimeter-sum form the HLL
positivity limit is 1.0. A sweep of the five gate suites passes at 0.45,
0.6, 0.8 and 1.0 with accuracy metrics flat within the gates' resolution and
step counts falling in proportion. `CFL_DEFAULT` is 0.8, 1.9x fewer steps
than the previous effective 0.36, keeping a margin below the limit for
terrain the sweep did not cover; 1.0 remains a configuration choice. The
sweep exposed that the next dt was planned before the sources added their
water; the source kernel now bounds it by each source cell's post-source
state, so a point source into a thin cell cannot drive it negative.
Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Thin-film damping and continuous dry-bed speeds

The dry-bed wave speeds blend in over one to two `dry_tol`, and velocity below
four `dry_tol` uses the Kurganov-Petrova desingularised form, with the stored
momentum damped to match. Abrupt speeds let rounding shift a front between runs,
and undamped films reached 26 000 m/s and stalled the CFL bound on the parabolic
bowl, a case no gate reached. This replaces the plain dry-bed estimates of the
earlier entry. Removing the speeds also stopped the crashes but gave no accuracy
gain; damping improved bowl errors by about 7 to 12 %. The accepted cost is a
slower thin front tip: Ritter front error 12.9 % to 13.9 %. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Cost of compensated depth

The earlier claim that disabling MoltenVK fast math has no measurable cost was
wrong: interleaved runs show about 7 %, and the compensated update with the
`precise` qualifier cost about 100 %. `precise` is now dropped on macOS, where
fast math off already protects the arithmetic. It stays on other platforms, so
the cost there is unmeasured until the update runs on NVIDIA. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Nysa deficit resolved; CFL 0.8 confirmed on real terrain

The 1.26 % Nysa deficit was float32 rounding of depth increments: with the
compensated depth it reads 0.0000 % with no clamp contribution. Depths at CFL 0.8
stay within 2.1 cm of a CFL 0.4 run at every checked time, at about half the wall
time of effort 23, so 0.8 stays the default. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## CFL default per backend, film damping as a rate

`CFL_DEFAULT` 0.8 applies only to `gpu_resident_batch`, which recomputes its
bound every step; backends that reuse one dt keep `CFL_HOST_DRIVEN` 0.45. Film
momentum decays at a rate, semi-implicit like friction, because a fixed factor
per stage made results depend on the tick size. This gives back a little of the
bowl gain and removes the dependence. Evidence:
[`24-solver-accuracy-fixes/`](../implementation/24-solver-accuracy-fixes/results.md).

## Momentum snapshots fail loudly

Requesting momentum on a backend that cannot provide it now raises, naming the
backend, instead of returning `None`. Support is an explicit list rather than a
signature check, because most backends accept the flag and ignore it. Benches
ask only where it is supported, so they keep working on the barrier backend.
Evidence:
[`26-momentum-snapshots/`](../implementation/26-momentum-snapshots/results.md).

## Mesh build stays bit-identical

The numpy mesh build reproduces the Python one exactly, so
`GEOMETRY_CACHE_VERSION` stays at 5 and no new baseline is needed. The one
exception to doing the simplest thing is that cells are summed per degree rather
than with `np.bincount`, whose rounding differs. The old build stays in the tests
as the oracle. `hilbertcurve` is now only used by tests. Evidence:
[`27-fast-mesh-build/`](../implementation/27-fast-mesh-build/results.md).

## Mesh coordinates are local to an origin

Every coordinate on `MeshGeometry` is relative to the mesh's lower-left corner,
stored as `origin`. Geometry is computed in float64 from those local coordinates and
only the results are cast to `float32`, rather than casting local vertices and
computing from them, so accuracy no longer depends on the map position at all.
Real-world coordinates stay at the edge: `PointSource` takes them, and benches read
`world_centroid`. Lower-left was chosen over a centred origin, which would gain one
bit on values that no longer feed the solver. The change sets a new baseline for
real meshes and leaves meshes at zero untouched. Evidence:
[`28-coordinate-origin/`](../implementation/28-coordinate-origin/results.md).

## Open boundaries: one-way exchange first, no stretch-wide rating curve

Basins exchange water one way in effort 29, upstream first, with measured outflow becoming
the next basin's inflow. Volume passes exactly and the meshes need not match along a cut.
Backwater cannot cross a cut until the two-way effort that follows. A stretch-wide
`Q(stage)` rating curve is left out, because `NormalDepth` covers the common outlet and the
full curve needs a new reduction on the device. Stretches are lines in the run config, so
nothing waits on the mesher. Design:
[`29-open-boundaries/`](../implementation/29-open-boundaries/plan.md).

## Open boundaries: direct discharge flux, runtime masks

A prescribed-discharge edge sets the mass flux to the requested value instead
of constructing a ghost state for HLLC: HLLC does not return an exact mass
flux, so a ghost state would break the boundary mass balance. Outflow is capped
at the cell's stage volume, so the positivity clamp never creates mass.
Prescribed depth is a fixed-depth ghost state with interior velocity. It is
accepted as partially reflective; a characteristic condition is deferred.
Edge masks are runtime arguments to `SWEWorkflow.run()`, not
`WorkflowConfig` fields or geometry/cache fields, because Hilbert reordering
permutes edges and masks can only be built against the prepared geometry.
Evidence: [`21-open-boundaries/`](../implementation/21-open-boundaries/results.md).

## Open boundaries: named stretches replace edge masks; baseline supported

Effort 29's named stretches with per-phase conditions replace effort 21's
static edge masks (`inundation/boundary.py`, the discharge/depth/free kinds and
the `open-channel` bench are removed). Stretches survive remeshing and Hilbert
reordering, change per phase, and report volume per stretch, which basin
exchange needs. Effort 21's own entry above stays as history. The one thing
effort 21 had that 29 lacked, a second backend, is ported: `baseline` builds
the same ghost state in its host kernels, so SWASHES cross-checks the resident
boundary kernels against an independent implementation. Other host backends
still refuse open boundaries. SWASHES is compared against the reference
binary, not a port of its formulas: the binary is the published reference, so
a port would add code that itself needs validating. Evidence:
[`31-swashes/results.md`](../implementation/31-swashes/results.md).

## Backends: three kept, four deleted

`solver_impl` is `gpu_resident_batch`, `fixed_dt_batch_barrier` or `baseline`.
`batched_submit`, `async_sync_window` and `device_cfl` gave wrong answers on
every radial dam-break run (no compute barriers between dependent dispatches)
and nothing depended on them; `fixed_dt_batch` only refused to run. Repairing
them was rejected: `gpu_resident_batch` already does device CFL and batched
submission correctly, and the barrier and baseline backends are the two
independent references. Their dtbuf and CFL-resolve shaders went with them.
Evidence: [`32-backend-pruning/`](../implementation/32-backend-pruning/results.md).

## MUSCL is an option, and first order stays the default

`reconstruction="muscl"` gives measured order 2 on smooth flow, errors 4 to 7 times lower
on the dam breaks and 5.6 times on the parabolic bowl, at about 1.15 to 1.6 times the wall
time. It stays opt-in: two `open_boundary` gates fail with it because boundaries stay first
order, and a new default needs a new baseline. A face more
than 25 % from its cell's depth keeps the cell's state, because the unlimited scheme
created 29 % of the volume on a steep bed. Evidence:
[`34-muscl/`](../implementation/34-muscl/results.md).

## Culvert links are read from the mesh's sidecar, and low cover is skipped

A links file beside the mesh (`<name>.links.csv`, where pavé writes it) is used without
being named, so a mesh that has links cannot be run without them by oversight;
`use_links = False` is the way to do that on purpose. Rows with under 0.3 m of cover are
skipped by default because the terrain already has the open path, and counted in the log.
A link does not limit the time step; two volume caps
keep it stable at any step. The rating is a weir and orifice at the entrance against the
barrel's losses, not HDS-5's fitted curves, and its coefficients were not checked at the
source. Design and results:
[`35-culvert-links/`](../implementation/35-culvert-links/results.md).

## Infiltration is a constant rate per cell from the mesh file, wet means any water, buildings never infiltrate

A cell loses water at the rate of the mesh's `infiltration_mm_h` column for as long as it
holds any, from rain and run-on alike. The rate is constant: a capped total (a storage in
millimetres) is the next step and was left out because one hour at 15 to 30 mm/h stays
inside what a soil stores. "Wet" is any water, not `dry_tol`, so that rain below the rate
leaves a cell dry. A cell with a `building_id` is set to zero. The column is read from
the mesh in every `prepare()` and not stored in the geometry cache, whose key already
hashes the mesh file. `use_infiltration = False` runs without it. Design and results:
[`36-infiltration/`](../implementation/36-infiltration/results.md).

## Infiltration can decay: Horton's curve written on the depth a cell has taken

A cell's rate falls from `infiltration_mm_h` toward `infiltration_final_mm_h` as
`exp(-taken / scale)`, with `taken` the depth that cell has infiltrated and the scale from
`infiltration_scale_mm`. The curve is written on the water taken and not on time, so a
cell that is still dry keeps its full rate until water reaches it, and no clock has to
start anywhere. It replaces the capped total that the constant-rate entry above named as
the next step: on Wuppertal-Cronenberg a constant 15 mm/h matched the city's total while
the soil map's saturated rate is about 6 mm/h, which a decaying rate can hold together
and a cap cannot. A mesh without the two columns runs as before, bit for bit. Green-Ampt
stays out: the soil map gives no suction head or moisture deficit. Design and results:
[`37-decaying-infiltration/`](../implementation/37-decaying-infiltration/results.md).

## The open-boundary tally is kept per edge and summed per stretch on the host

The volume through each open stretch was summed on the GPU by one thread per stretch,
looping over its edges: a chain of dependent read-modify-writes that took 83 % of a step
on the Szczecin meshes and made a step cost the same on an M1 Max, a GTX 1660 and an
RTX 2060. Each open edge now keeps its own compensated pair, and
`download_open_volumes` adds a stretch's edges in float64 when it is read. The price is
four words per open edge instead of per stretch, and stretch volumes that differ from
the old ones in the ninth digit; the state of a single-mesh run is bit-identical, since
no physics kernel reads the tally, and nothing on `main` reads it back. The two-way
basin coupling (effort 33, not on `main`) passes these volumes between basins, so there
the difference can reach the state at that level; its gate cases came out the same.
Pass timing stays in the solver as a debug mode (`INUNDATION_GPU_TIMESTAMPS=1`), off by
default and recording the same graph when off.
Design and results: [`42-parallel-open-tally/`](../implementation/42-parallel-open-tally/results.md).

## A level-rise run is triggered by the mean level over the source cells, and its discharge follows the wet area

A run read by water level writes a frame each time the area-weighted mean water surface
over the source cells passes a multiple of the step. A mean over a fixed body of water
follows the volume in it, so sloshing barely moves it; the mean level of the wet cells
jumps whenever high ground gets wet, and a single gauge cell was ruled out by the user,
who picks the point after the run. The discharge of each window is the wanted rise rate
times the area wet at its start, set from the state and not by feedback on the measured
rise, so a wave cannot set it swinging. The price: ground that fills from behind a sill
rises faster than the step between two frames. Frames for that are an option
(`local_rise_m`), off by default because their number is not known beforehand. Design and
results: [`41-level-rise/`](../implementation/41-level-rise/results.md).

## Level-rise source groups split the inflow by the volume each needs to the next level

River systems that a level-rise mesh cuts apart, connected only outside it, are source
groups. Before each climb of one level step every cell the climb covers (wet, or with
its bed below the next multiple of the step) goes to the group nearest to it through
such cells, and each group gets the volume its cells need to reach that multiple,
spread over its source cells by area. Counting only the wet cells, as the offline rule
did, left the group with more ground to flood 2.5 to 3 cm behind on every step of the
test basins; counting that ground cut it to under 0.6 cm. Shared by area alone, the
system with more floodplain lagged up to 0.4 m on Wyspa Pucka. Rejected: falling back to
shares by area once the water of two groups touches, which left the east 0.8 m behind
when the two met through a narrow channel; per-cell source weights set by the caller
through a callback each step, which puts the rule in every caller and on Pucka meant
legs that each made a new solver, until the NVIDIA driver refused new Vulkan instances
after about 26; and feedback on each group's measured level, which can swing like
feedback on the total. Water far below a group's river level, a polder filling through
an outlet, can be left out of its need with an optional band (`group_band_m`); off by
default, since the closed run kept its rivers within about 1 cm without it. The split is set once per step, from the state, so it
cannot swing, and the reference level stays the mean over all source cells. Design and
results: [`41-level-rise/`](../implementation/41-level-rise/results.md).

## Air pressure is reconstructed with the bed, and the forcing is per-cell fields per phase

The pressure gradient enters as part of the bed in the hydrostatic reconstruction, on
`z + psi` with `psi` the pressure head, and not as a cell-centred source. This way still
water under a low stays at the inverse-barometer level, which a cell-centred gradient would
let drift. Wind stress is a cell source before friction. Both are per-cell fields that ramp
linearly within a phase on the stage ramp's clock. They are not a parametric vortex
evaluated in the shader, so a Holland storm, a reanalysis grid or a coupled model all feed
the same buffer, and the resident backend still needs the host once per phase only. A moving
storm is a run of short phases. Coriolis is left out for now. Design and results:
[`46-atmospheric-forcing/`](../implementation/46-atmospheric-forcing/results.md).

## A stage is the level in calm air, and shallow water takes a share of the wind

Under forcing, a `Stage` boundary stands at the inverse-barometer level of the cell inside
it, `stage - psi`, and not at the bare stage level. The bare level made still water under a
low flow through the edge, and a stage series from tides and wind setup does not hold the
local barometric lift. A series that already holds it must have it taken out. Water under
0.1 m takes the wind stress in proportion to its depth, so a film near the dry tolerance
does not gain `dt tau / h` of speed every step. Evidence:
[`46-atmospheric-forcing/`](../implementation/46-atmospheric-forcing/results.md#review-fixes).

## A run from a geometry cache reads per-cell columns from its mesh file, and roof rain is a config option

A run from a geometry cache lost the mesh's per-cell columns. Rather than carry them in
the cache (a new cache version that invalidates every cache already built), the
workflow takes `mesh_source` beside `geometry_cache_source` and reads only the columns
from it. It first checks that the mesh's cells are the cache's, cell for cell by
centroid, because a wrong mesh would put links, rates and roofs on the wrong cells while
the run still completes. Roof rain moves from a caller-side override of the phase
source into `WorkflowConfig.route_roof_rain`, off by default so every other run is
unchanged. Design and results:
[`47-roof-rain-beside-cache/`](../implementation/47-roof-rain-beside-cache/results.md).

## The source's dt bound takes the depth above each face

The source kernel and the culvert links bound the next dt from a cell's state after
its water arrived, because that dt was planned before. The bound took the wave speed
from the cell's whole depth, where the flux sees only the depth above each face, so
small pits of still water set the step of every rain run. It now uses the face depth,
and tests the neighbour for the dry-bed speed at the face too, as the flux does: with
the old test the bound would have been up to two times looser than the flux bound
where water runs down a step. Rain runs take 1.66 to 2.23 times fewer steps and 1.49
to 2.04 times less wall time, with depths within 0.1 mm RMS of before. The bound's
loop now costs more per step. A bound with no loop, from the depth a source adds in a
step, was worked out and left for a later effort. Design and results:
[`48-source-dt-bound/`](../implementation/48-source-dt-bound/results.md).

## The drainage network carries node volumes, steps once per solver step, and keeps a constant slot

The in-house network (effort 49) follows SWMM's node-link dynamic wave, with three
departures. Each node carries its volume, and its depth follows through its storage, so
the network's volume closes exactly. SWMM carries depths and reports a continuity error.
Each solver step updates the conduits once, explicitly from the heads at its start, under a
wave-speed bound. SWMM instead iterates each 0.5 to 1 s step to convergence, which on the
GPU would cost a sync or a fixed number of extra passes. The Preissmann slot is a
constant 1 % of the width, not Sjöberg's, which narrows with the head and lets the area
fall as depth rises. On five test networks the peaks match SWMM to about 1 % and the
hydrographs to 2 % to 8 %. Evidence:
[`49-drainage-network/`](../implementation/49-drainage-network/results.md).

## The drainage network's dt bound only shortens the surface's step

The network's kernels write their dt bound to a slot of their own, which the step control
applies after the surface's CFL bound and after the dry fallback. Folded into the
surface's minimum, a dry mesh with a wet network would have run at the network's
bound, many times `dt_init`, because the step control reads any bound under the sentinel
as wet cells. The first step of a run still comes before any network bound, as for the
links. Evidence:
[`49-drainage-network/`](../implementation/49-drainage-network/results.md#phase-2-kernels).

## Street water enters the network through inlets and leaves it only over the rim

In the drainage network's street exchange (effort 49), an inlet takes water from its
cell as the smaller of a weir and a drowned orifice, and water reaches the street only
by flooding over a node's rim, in the same step. A node's head never passes its rim, so
no flow runs back through an inlet, and the plan's level-fraction cap is dropped. A full
node under a deep street takes what its pipes carry and floods the rest back, and the
tally keeps the net per step. A cell outfall has its cell to itself. The step runs five
network kernels, not seven, because dispatches are what cost the time on the M1: +9.5 %
per step on Kłodzko with 3,026 manholes with inlets, against +12.4 % for seven. Evidence:
[`49-drainage-network/`](../implementation/49-drainage-network/results.md#phase-3-street-exchange).

## A drowned manhole stands at the street's level, not at its rim

This replaces the rule above that a node's head never passes its rim. That rule made a
still lake over manholes of different rims circulate, and pushed water from a lower
street to a higher one, which rules it out for flood runs. A node now floods above its
rim or the street's level over it, whichever is higher, and a step moves at most the
volume that brings the two levels together. Water still leaves a node only over its rim,
and never through the inlet's rating.

Three smaller decisions came with it. Upstream weighting follows the flow, whichever way
a conduit is drawn; SWMM turns conduits downhill instead. The workflow lengthens conduits
that would limit the step to under 0.2 s when full. The network bounds a run's first step
too, which replaces the exception noted when its bound got its own slot.

The cost is about +11 % per step on the M1 over 12 paired runs, not the +9.5 % given
above from two. Evidence:
[`49-drainage-network/`](../implementation/49-drainage-network/results.md#review-fixes).

## The solver runs only a mesh with an OK pavé verdict

pavé printed its quality verdict only to stdout, so nothing stopped a mesh with broken
rules from reaching a run. pavé now writes the verdict into the mesh's GeoParquet
metadata, and the solver refuses a mesh without an OK verdict. The verdict travels in
the mesh file because deceris moves the mesh alone. A geometry cache keeps a copy,
because a run from a cache never opens the mesh. Formats without metadata (`.gpkg`,
`.shp`, `.obj`) are refused. An explicit override (`allow_unverified_mesh`, or
`INUNDATION_ALLOW_UNVERIFIED_MESH=1`) runs an unverified mesh with a warning. It is for
synthetic and benchmark meshes. Design and results:
[`50-mesh-verdict-gate/`](../implementation/50-mesh-verdict-gate/results.md).

## Speed work keeps Heun's results bit for bit; Euler and local time stepping are not merged

Robert asked for the solver 100 times faster, with results the same. On the 0.81 M
Szczecin rain run (RTX 2060) the cost is spread over Heun's two flux and update passes
and the source pass, and the global dt is set by hundreds of small cells in pits. Two
bit-identical changes went in: a workgroup minimum for the next dt
([`51-workgroup-dt-reduction/`](../implementation/51-workgroup-dt-reduction/results.md))
and a skip of the source bound's row where it cannot set dt
([`54-source-bound-skip/`](../implementation/54-source-bound-skip/results.md)):
49.7 → 40.4 s together. A forward-Euler step
([`52-single-stage-step/`](../implementation/52-single-stage-step/results.md), 1.5x)
passed every gate but bends the radial dam-break front to the grid, and Robert had
seen Euler water flow oddly before. Local time stepping on it
([`53-local-time-stepping/`](../implementation/53-local-time-stepping/results.md),
3.1x, mass exact) moves peak depths 12 times more than Heun's own dt sensitivity,
with 0.4 % less outflow. Both are kept as a patch, not merged. A multirate scheme with
Heun's two stages per level is the open route to a large gain.
