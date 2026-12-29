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

## The rain plane is gated at 0.25 m cells; 1 m stays as a report-only warning

Decided 2026-12-22. The kinematic plane of effort 56 was planned at dx = 1 m, where one of
its eight gated runs passed. The miss is a known resolution limit, not a rain error: the
cell-centred bed drops S0·dx per cell, and where that drop nears the film depth H0 the
hydrostatic reconstruction turns each face into an overfall. At dx = 0.25 m all six
S0 = 0.01 runs (three cases, both orders) are inside every band, so those three cases are
gated there. The 1 m runs stay in the harness as report-only warnings, shown in its output
and in `summary.json`, never failing it. `plane_s5_i100` (S0 = 0.05) still misses at
0.25 m at first order (S0·dx/H0 = 1.4; MUSCL is inside) and is report-only at both cell sizes. No band changed. Evidence:
[`56-rain-analytical/`](../implementation/56-rain-analytical/results.md#what-limits-the-match-the-bed-step-per-cell).

## The Ritter dam break is gated on its tip volume; its front positions are report-only

Decided 2026-12-22. The dry-bed dam break was gated on the position of its 1 mm front,
13.9 % of travel against 15 %. Effort 59 showed that number does not converge under
refinement (fitted order −0.01), that an independent textbook first-order code without any
tolerance scores 11.9 % on it, and that the 15 % band's attribution to Liang & Marche (2009)
and Brufau et al. (2002) could not be verified. The gate is now the water beyond the exact
0.1 h_up contour, numerical against exact: |error| ≤ 0.08 at the default grid and observed
order ≥ 0.7 in `grid_convergence.py`. Measured −4.9 % (first order) and −2.2 % (MUSCL),
order 0.99 over dx 8 to 0.5 m. The 0.1 m matched contour and the 1 mm front are report-only,
each against its own documented value ± 0.005; the 1 mm front stays as a regression check of
the dry-front treatment. Stoker's gates did not change. Evidence:
[`59-ritter-front/`](../implementation/59-ritter-front/results.md#8-applied).

## The validation report runs each case once, without animations, unless full depth is asked for

Decided 2026-12-28. The last full report took 218 minutes for the unit tests and 17 of
the now 22 suites. `--repeats 2 --warmup 1` solved most cases three times, an animation
cost about as much as a simulation in EA Tests 8A and 8B, and in `coruna` 3 of 36 cases
carry the accuracy gates (129 s of 3 382 s). The report's default is therefore the
`standard` depth: one run per case, no animations, `coruna` kept to the free variant at
n 0.016 of T01 to T03, and `rain_runoff` kept to its three gated planes. No duration or
resolution is shortened, because the gates are tied to the published setups. `--depth
full` is the old behaviour with all cases, and is the only depth that checks bit-identical
repeats. With no selection the report runs the four tiers and the unit tests that need no
GPU (`smoke`); the whole unit suite (`unit`) is asked for by name. Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#tiers-and-what-they-cost).

## A unit test is slow from 2 s; the quick level leaves those out

Decided 2026-12-28. One run of every unit test with a GPU on the merged code took 820.6 s,
and 83 tests of 2 s or more were 568 s of it. Those carry the `slow` marker, so
`pytest -m "not slow"` is about 4 minutes of summed durations and still runs at least one
test of every file. The marker comes from a list, `tests/unit/slow_tests.txt`, because most
slow cases are single parameter ids of shared parametrize lists. One test above the
threshold stays unmarked so that `test_gpu_level_rise.py` is represented. Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#pytest-levels-and-the-slow-marker).

## Liège runs its second measurements at full depth only

Decided 2026-12-28. Twenty of the 42 district tests of `liege` are the laboratory's
second measurement of a condition that is already run, named `(P2)` in the data. At
standard depth the report now passes the harness `--first-measurements-only`, which runs
the 22 others; full depth and a run by hand keep all 42. The gates do not change. They
are judged on 21 gated tests instead of 40, so a failure at standard depth is a failure
at full depth, and a pass would not prove one. Measured on the merged code: 954 s for the
22 tests against 2 596 s for the 42 before the merge, the same 16 gated tests failing on
the outflow split, and every final depth field bit-identical to the earlier run.
Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#liège-and-the-lane-without-a-gpu-measured).

## A suite that needs no GPU runs beside the GPU suites, and network_stress stays whole

Decided 2026-12-28. `network_stress` was the most expensive suite at standard depth
(816 s) and uses no GPU. Its cases were not cut. The report instead runs the suites that
need the GPU one at a time, as before, because two GPU jobs at once stall the machine,
and runs a suite declared `needs_gpu=False` beside them, `--cpu-jobs` at a time (default
1; 0 is one run after another). The declaration is general, not tied to one suite: a test
compares it with what each harness imports, and a run without the GPU cannot import the
Vulkan binding. The pytest level `smoke` stays in the GPU lane, since collecting the
tests opens a device once. A wall time measured beside another run is marked `beside
<run>`, and each invocation's elapsed time is kept next to the sum of its runs. Measured:
`network_stress` 828 s beside `liege` against 816 s alone; the two together 955 s elapsed
for 1 782 s of run time. Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#lanes-suites-that-need-no-gpu-run-beside-the-others).

## Every comparison with a reference is a check, and a known failure is explained, not hidden

Decided 2026-12-28 by the owner. It replaces the rule of 2026-12-22, "new comparisons
with a published envelope or a measurement are report-only", which was recorded only in
[`decisions-for-review.md`](../implementation/55-benchmark-survey/decisions-for-review.md)
and without a reason. An audit found what that rule had led to: of 185 benchmark runs, 54
could not fail at all and 47 only on internal health, and four benchmarks failed
permanently for known reasons, so a new failure in them could not be seen.

The owner's reason: "I don't want to create false presentation. I'd rather allow writing
something like justification or explanation to a failing testcase and still have it as
failed. This way we can work it out with the team instead of looking for things like
disabled tests without any comment."

The rule now:

- a comparison with an exact solution, other packages or a measurement passes or fails,
  and a failure fails the benchmark;
- a failed check may carry a written explanation, which does not change the verdict. It
  is written in the harness at the check, not in a separate file, so the check, its
  limit, the basis of the limit and the explanation are read together;
- the report keeps apart failures that are explained and unchanged, explained but moved
  since, and unexplained, and flags an explanation on a check that passes as stale;
- a comparison is shown without a verdict only with a written reason that the reference
  cannot judge the solver;
- health checks (finite, no negative depth, volume balance, identical repeats when more
  than one run was made) decide every run;
- a limit comes from the reference and its basis is written beside it; it is never
  chosen because today's value passes it.

Rejected: counting a known failure as a pass while it does not get worse (a regression
limit), and disabling or loosening a check that fails.

With it, `coruna` at standard depth runs its six judged runs (T01 to T03 and T07 to T09,
free inlets, n 0.016) instead of three. The rule, the shared code and the guide for the
remaining benchmarks:
[`72-checks-and-explanations/`](../implementation/72-checks-and-explanations/plan.md).

## The `slow` marker is written at the tests, not in a list of ids

Decided 2026-12-28. The list `tests/unit/slow_tests.txt` and the collection code that read
it are gone: a slow test carries `@pytest.mark.slow`, a single slow case
`pytest.param(..., marks=pytest.mark.slow)`, each with its measured time in a comment, so
the reason is read where the test is. Where a parameter list is shared and only some
cases are slow in one test, `slow_cases` of `tests/unit/_fixtures.py` marks the named
cases and refuses a name the list does not have. The 2 s threshold and the selected tests
are unchanged. Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#pytest-levels-and-the-slow-marker).

## Second order falls back to first order on water thinner than the bed drop

Recorded 2026-12-28. Commit `64d9f40` (2026-12-23, merged from `main`) makes the MUSCL
gradient skip a face where the lower water surface is less than ten dry tolerances (1 mm)
above the higher bed. It removes jets in ponds under banks, for which it was written. Its
side effect: a continuous film on a slope that is thinner than the bed drop per cell plus
1 mm is computed at first order. The fix is kept. The second-order results it changed are
recorded where they were written: the rain planes and the V-catchment
([effort 56](../implementation/56-rain-analytical/results.md#second-order-after-commit-64d9f40)),
EA Test 1's final level
([effort 38](../implementation/38-disconnected-water-body/results.md#second-order-after-commit-64d9f40))
and Thacker's order ([effort 67](../implementation/67-exact-solutions/results.md)).
No limit was moved: the second-order 50 mm/h plane passes at 0.042 of 0.05. Whether a
film was meant to count as not connected is an open question for the commit's author
([review list](../implementation/55-benchmark-survey/decisions-for-review.md)); it bears
on whether second order becomes the default.

## All 22 benchmarks judge every comparison

Decided 2026-12-28, applying
[the rule above](#every-comparison-with-a-reference-is-a-check-and-a-known-failure-is-explained-not-hidden)
to the 20 benchmarks after the two pilots. The choices made on the way, each of which a
later entry may reverse:

- **Second order is judged wherever the reference can judge it**, on the limits fixed for
  the benchmark: the exact solutions, EA Test 7 at 20 m, Malpasset, and a second-order
  run of Liège's judged setup (1 cm grid, wall friction, stage outlets). An explanation
  written for first order is not applied to it, so its failures show without one until
  somebody writes theirs.
- **A run on another grid, with another roughness or with a diagnostic option is
  context**, with that reason, and is still judged on its health: Malpasset and EA Test 7
  at 10 m, Liège at 2 cm, the roughness runs of A Coruña and Liège, the diagnostic
  pressurisation runs of the sewer stress cases.
- **The A Coruña sewer network's volume balance is two-sided**, as on the street alone.
  The plan of effort 61 checked only that no water is lost. It fails in the three network
  runs, with the explanation that the cover sinks drop water no ledger counts.
- **Trajkovic's Figure 4 is context** and Figure 3 is judged: Figure 4's slope and inflow
  are not in the source, so a difference may be the setup's.
- **EA Test 4 holds its volume to 1e-6** of the injected volume. The limit of 1e-3 dated
  from before the compensated update of
  [effort 24](../implementation/24-solver-accuracy-fixes/results.md), which brought the
  drift from 2.6e-4 to 2e-8. 1e-6 is the limit EA Tests 1, 5 and 8 use on the same
  update. It is a rounding limit taken from those plans, not from today's 2.3e-8.
- **A single HEC-RAS value in EA Test 8A is judged within 0.04 m**, the spread the report
  states for the packages' peak levels at points 2 and 4 of the test. The audit's 0.03 m
  had no source.
- **Every rain run is judged.** The steep plane and the 1 m planes fail with the bed-step
  explanation; the free-outlet plane, the plane near the limit of the kinematic wave and
  the spread of the published models are context. The standard run still takes the three
  planes at 0.25 m. This replaces the report-only rows of
  [the rain plane is gated at 0.25 m cells](#the-rain-plane-is-gated-at-025-m-cells-1-m-stays-as-a-report-only-warning).
- **The SWASHES supercritical channel with rain is a failing check with its
  explanation**, and the two sloshing cases lost a discharge check that compared 0 with
  0.
- **The radial dam break reads its front per direction** with bins of one cell and an
  interpolated crossing. Read from coarse bins, every direction fell into the same bin
  and the spread between directions could not fail.
- **Limits that come from this repository's own earlier measurement stay**, with a basis
  that says so: the dam break's 5 %, the radial dam break's 10 %, the bowl's 18 %, the
  SWASHES limits of effort 31, EA Test 4's arrival and profile limits. None was tightened
  to today's value, which the rule forbids as much as loosening.
- **Checks that could not fail were removed** rather than kept as passes: EA Test 5's
  three sentence ranges, wider than the figure ranges at the same points, and the dam
  break past a building's score of laboratory levels from files no checkout has.

Evidence and the result of the first run of all 22:
[`72-checks-and-explanations/results.md`](../implementation/72-checks-and-explanations/results.md).

## The report is as full as possible at every depth: animations are drawn at standard depth too

Decided 2026-12-28 by the owner, in his words: "I want reports to be as full as possible
regardless of level." This reverses the part of
[the standard-depth decision](#the-validation-report-runs-each-case-once-without-animations-unless-full-depth-is-asked-for)
that left the animations out at standard depth. The depth now decides only which
simulations run: repeats, warm-up, which cases, extra resolutions. Every plot and
animation a harness can draw from the simulations that ran is made at both depths;
`--no-gif` remains as the explicit way to leave the animations out. The reason for the
earlier default was cost, an animation taking about as long as a simulation in EA Tests
8A and 8B; that cost is gone, since an animation is now drawn once and each frame is a
lookup of the pixel's cell (103 s to 1.3 s for the EA Test 8A mesh). Evidence:
[`71-test-levels/`](../implementation/71-test-levels/results.md#animations-at-both-depths-and-what-they-cost).

## A benchmark whose failures are all explained is KNOWN FAILURES, not FAIL

Decided 2026-12-29 by the owner. It replaces one part of
[every comparison is a check](#every-comparison-with-a-reference-is-a-check-and-a-known-failure-is-explained-not-hidden):
that an explanation does not change the verdict of the benchmark. The rest stands: the
check still fails, counts as failed, and shows its explanation.

- `KNOWN FAILURES`: checks failed, and every one is explained, unchanged since the
  explanation was written, and of a known cause. The report's exit code is 0.
- `FAIL`: any failed check is unexplained, has moved in either direction, or carries an
  explanation with `cause_known=False`. The exit code is 1.
- It is never `PASS`, and the report states the number of known failures at the top.

Reason: with 10 of 19 benchmarks at FAIL, most of them only for explained failures, the
verdict and the exit code could not show a new failure.

Accepted cost: a well-explained solver defect no longer turns the exit code. Rejected:
showing explained failures as passed, which would say the solver agrees with a reference
it misses. Rule and code:
[`72-checks-and-explanations/`](../implementation/72-checks-and-explanations/plan.md#the-rule).

## The validation report is written to validation/, and source PDFs are linked

Decided 2026-12-29 by the owner.

- `just validate` writes to `validation/` in the repo root, ignored by git; the page is
  `validation/report.html`. It was `.tmp/bench-report/`, which was hard to find. The page
  is about 50 MB, so it is sent as a file and not committed; the old tracked
  `bench-report/` page is removed.
- Reports by others are linked, not committed: SC120002 is all rights reserved, and the
  two PDFs would have added 19 MB to every clone.
- The branch behind efforts 55 to 72 was condensed to a few commits before it was pushed.
  Commit ids that those efforts, the recorded test assets and the reports name from
  2026-12-21 to 2026-12-29 can therefore be missing from this repository's history.

## A missing dataset stops just validate before any run

Decided 2026-12-29 by the owner. Before, a suite without its dataset was skipped or checked
less, and the exit code could still be 0. Now `just validate` exits with 2 and prints the
`just benchmark-data` command; `--allow-missing-data` gives the old behaviour. Tests and
benchmarks still never download, so a run does not depend on the network, and unit tests
that need a dataset still skip. Details:
[`71-test-levels/`](../implementation/71-test-levels/results.md#external-datasets).

## Eddy viscosity is an option, off by default

Decided 2026-12-29 by the owner. `WorkflowConfig.eddy_alpha` adds a depth-averaged eddy
viscosity `ν_t = α u* h` to the first-order resident solver; 0, the default, leaves the
shaders as they were.

- Reason for having it: with α = 1 the Liège split stops growing under refinement and the
  district's outlet 2 error falls from −3.7 to −0.5 points, which shows that the missing
  mixing was a cause.
- Reason for off: part of the Liège tests get worse, other benchmarks do not gain, and it
  costs about 15 % on a million cells of 2 m.
- α comes from the literature (1, Dewals et al. 2023) and is not tuned to a benchmark.

Evidence: [`73-eddy-viscosity/`](../implementation/73-eddy-viscosity/results.md).
