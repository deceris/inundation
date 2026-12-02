# Infiltration — Plan

**Status: implemented, see [results.md](results.md).** Adds a per-cell loss to `gpu_resident_batch`: a wet cell loses
water into the ground at a rate the mesh file states. It stands beside the rain in the
source step and before the culvert links of
[effort 35](../35-culvert-links/plan.md).

## Why

On Wuppertal-Cronenberg (90 mm in one hour) our run holds more water behind the old
railway embankment than the city's and the state's maps do. The three data sets store
water in the same basin: each one's volume sits within 150 m³ of the terrain's
stage-volume curve at its own level. The terrain catchment of that pond is 74 ha and
receives 66 700 m³ of rain; the references hold about 43 500 m³, so they lose about a
third of the rain before it arrives. The city's model is published as having "a moderate
infiltration approach" and a simplified sewer; ours had neither.

## Goal

A cell with a loss rate loses exactly `rate x time` while it is wet, never more than it
holds, with the lost volume counted so the balance closes as it does today, and with no
change at all to a run whose mesh has no rate.

## Input

One optional column in the mesh file, read by name: `infiltration_mm_h`, the loss rate
of each cell in millimetres per hour.

- A mesh without the column, or a cell whose value is empty (null or NaN), has no loss.
- A negative or infinite value is refused, naming the first row that holds one.
- A building cell never infiltrates. A cell is a building when the mesh has a
  `building_id` column and the cell's value is not empty; its rate is set to zero and
  the cells changed are counted in the log.
- OBJ meshes have no columns, so they have no loss.

`WorkflowConfig.use_infiltration = False` runs without the loss on a mesh that has the
column. The column is read in `prepare()` from `mesh_source`. A run from a geometry cache
artifact without `mesh_source` has no mesh file to read and therefore no loss; the log
says so nothing is assumed.

## Constant rate now, a capped total next

Proposed: a constant rate only. The cell loses water at its rate for as long as it is
wet, during the rain and after it, from rain and run-on alike.

A capped total (a storage in millimetres per cell, after which the loss stops) is the
next step and is not built here. The reasons to leave it out now:

- The question this effort answers is whether a loss of 15 to 30 mm/h closes the gap at
  one pond in a two-hour run. In one hour of rain a constant rate takes at most 15 to
  30 mm, which is inside what a soil can store, so the cap would not bind during the rain.
- The cap matters where water stands: a pond on vegetated ground keeps losing at the full
  rate for the whole run. In a two-hour run that is at most twice the hourly rate at the
  pond floor. `results.md` reports how much of the infiltrated volume left after the rain
  stopped, which is the part a cap would reduce.
- A cap needs a second per-cell value in the file and a per-cell state on the device. The
  per-cell tally this effort adds (below) is that state, so the cap is a comparison
  against it in the same kernel.

No Green-Ampt: the rate does not depend on depth, on time or on what the cell has taken.

## The kernel

`INFILTRATION_RESIDENT_GLSL` in `inundation/vulkan/shaders/resident.py`, modelled on
`SOURCE_RESIDENT_GLSL`. It runs over a list of the cells with a rate above zero, one
entry per cell: `(cell, rate in m/s)`. Each step it is dispatched after the source
kernel and before the link kernels, so the order within a step is: fluxes, rain and
point sources, infiltration, links.

For entry `k` with cell `i` and this step's `dt`:

```text
want = rate * dt
held = h[i] + h_lo[i]                 (the compensated pair; h_lo is zero when off)
if held <= 0: nothing
if want >= held:   take everything: h = 0, h_lo = 0, hu = 0, hv = 0
else:              (h, h_lo) = (h, h_lo) - want     through add_compensated
                   hu, hv scaled by h_new / h_old   (the velocity stays)
                   hu = hv = 0 when h_new < dry_tol
tally[k] += the depth taken                         as a compensated pair
```

- **Wet means holding any water.** The test is `held > 0`, not `h > dry_tol`. Rain adds
  to a cell below `dry_tol`, and a rain below the rate must leave the cell dry, so the
  film below `dry_tol` has to infiltrate as well.
- **Never negative.** The take is the smaller of `want` and what the cell holds, and the
  branch that empties a cell writes zero, not a difference.
- **Momentum.** Water leaves with the velocity it had, as in the link kernel: momentum
  scales with depth.
- **Time step.** Infiltration only lowers depth and speed, so it cannot make the bound of
  the next step too large. It sets no bound of its own.
- **Deterministic.** One writer per cell and per tally entry; no atomics.
- **Active set.** The kernel visits every listed cell whatever its block's flag. A block
  is inactive when all its cells are under `dry_tol`; the rain reaches those cells in the
  source kernel in the same way.

The tally is one compensated float32 pair per listed cell: the depth [m] it has taken
since the start of the run. The host multiplies by the float64 cell areas and sums. A
single running total on the device would need an atomic add and would round against a
total a million times a step's take.

A run with no listed cell records no infiltration kernel and builds no buffer, so it is
the run without infiltration, bit for bit.

## Workflow

- `mesh/loader.py`, `load_mesh_infiltration(path)`: the rates in mm/h in file order, with
  empties as zero and building cells set to zero, plus the count of building cells
  changed; `None` when the file has no such column.
- `prepare()` maps file rows to solver cells through `perm`, converts to m/s, logs
  `[prepare] infiltration: ...` (cells with a rate, their area, the smallest and largest
  rate, building cells set to zero) and calls `solver.set_infiltration(rate)`. A backend
  other than `gpu_resident_batch` refuses a mesh with a rate above zero, naming
  `use_infiltration = False` as the way out.
- `WorkflowResult` gains `infiltrated_m3` (the total), `infiltrated_snapshots_m3`
  (cumulative, aligned with `snap_times`) and `infiltrated_depth_m` (per cell, solver
  order). They are `None` when no cell has a rate.
- `volume_injected_m3` stays what the sources put in. The balance of a run is
  `injected = stored + left through open edges + infiltrated`.

## The geometry cache

The cache key is a hash of the mesh file's bytes, so a mesh with a changed or added
`infiltration_mm_h` column already has another key. The cache stores nothing derived
from the column: the rates are read from the mesh file in every `prepare()`, as the
mesh ids are for the links.

## The reference

`tests/unit/_cpu_step.py`, `infiltration_step`: the kernel in float64. There is no CPU
solver in the package; the float64 step in the tests is what the Vulkan kernel is
compared with, as for the links.

## Tests, written first

Host (`tests/unit/test_infiltration.py`):

- the column is read by name, in file order, and reaches the solver in solver order;
- empty values are zero; a mesh without the column gives no rates;
- a negative value and an infinite value are refused with the row;
- building cells are set to zero and counted;
- `use_infiltration = False` hands the solver nothing;
- a backend without the kernel refuses a mesh with a rate.

GPU (`tests/unit/test_gpu_infiltration.py`):

- a flat wet basin loses exactly `rate x time` per cell, the tally says the same, and
  the run on to dryness ends at exactly zero with the whole initial volume in the tally;
- rain below the rate leaves every cell dry and the tally equals the rain;
- rain above the rate: stored equals rain less infiltrated, and both match the rates;
- a mesh with the column all zero, and one with rates and `use_infiltration = False`,
  are bit-identical to the mesh without the column;
- building cells keep their water;
- GPU against the float64 reference on a state with a surge, uneven rates and a cell
  that runs dry mid-step, and once more with a link in the same mesh;
- two phases (rain, then none): the tally carries across the resume;
- a repeated run is bit-identical.

## The storm runs

Wuppertal-Cronenberg, 90 mm in one hour and one hour more, on pavé's 1 m mesh
`infil1m_r025` (3 620 110 cells, thin cells merged, roughness per land-use class, and
`infiltration_mm_h` of 15 or 30 on the classes pavé's land-use table takes as vegetated,
248 ha of the 400). The column is pavé's; the solver side writes none. Links off.

Each of three cases (no infiltration with the column ignored, 15 mm/h, 30 mm/h) runs
twice: on a cut-out of pond 1's terrain catchment, which answers the question for that
pond in under an hour, and on the whole window.

The rates and the list of vegetated classes are a bracket, not a calibration.

Reported per run: pond 1 at the end of the rain and at the end of the run against both
references, the infiltrated share of the rain and how much of it left after the rain
stopped, the balance, the time step and the wall time.
