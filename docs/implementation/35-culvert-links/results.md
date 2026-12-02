# Culvert Links — Results

**Status: implemented, not committed.** `gpu_resident_batch` moves water through the
links of a pavé `<name>.links.csv`. The design is in [plan.md](plan.md). All figures are
from MoltenVK on the local machine, on the working tree over `f7d6fee`.

## What was built

- `inundation/links.py`: the reader, the rating in float64, the end-cell lists and the
  device words.
- `LINK_FLOW_GLSL`, `LINK_GATHER_GLSL`, `LINK_BOUND_GLSL` in
  `inundation/vulkan/shaders/resident.py`, beside the source kernel, and `set_links`,
  `download_link_tally` on `SWESolverGpuResidentBatch`.
- `WorkflowConfig.links_source`, `use_links`, `links_run_low_cover`;
  `WorkflowResult.link_ids`, `link_volumes_m3`, `link_peak_m3s`, `link_limited_steps`.
- `load_mesh_ids` in the loader and the links file in `geometry_cache_key`.
- Constants in `tuning.py`: `LINK_MIN_COVER_M`, `LINK_MANNING_N_DEFAULT`,
  `LINK_KE_DEFAULT`, `LINK_WEIR_CB`, `LINK_ORIFICE_CH`, `LINK_HELD_FRACTION`,
  `LINK_LEVEL_FRACTION`, `LINK_POINT_TOLERANCE_M`, `LINK_BACKENDS`.

One change from the first draft of the plan, made while the tests were written: the
held-water limit is applied after the cell's scale, not per link before it. Applied
first it levelled two links of different size to the same volume, and the ask is that a
cell's outflows are scaled together.

## Tests

`tests/unit/test_links.py`, 33 tests, no GPU: the rating against hand-written weir,
orifice and barrel formulas for both shapes and both directions, no jump where the
entrance drowns, the reader's refusals by name, low cover skipped and counted, the
defaults counted, columns by name, the cache key, and the backends that refuse.

`tests/unit/test_gpu_links.py`, 16 tests on MoltenVK:

| Case | Result |
| --- | --- |
| Eight fixed steps against the float64 reference: water sloshing in the upper basin, two links into one cell with a third leaving it, an inlet cell asked for more than it holds, a moving cell under a link with a raised invert, a long drowned pipe, flow from outlet to inlet | Depth within 2e-6 m, momentum within 2e-5 m²/s, link volumes within 2e-5 |
| First step, 1 m of head on a 0.5 m pipe | The drowned-entrance formula to 1e-5 |
| Two closed basins, one link, 600 s | Levels within 2 mm, volume kept to 1e-7, clamp mass 0, the upper basin's loss equals the link's tally to 1e-5 |
| One-cell inlet under two links asking for 1.8 times what it holds | Depth ends at 1e-4 of the start, never below zero, the two volumes keep their 2:1 ratio, both counted as limited |
| A link with its invert half way up a cell that two links drain | It leaves the water below its invert, and the cell keeps its velocity |
| 200 m of drowned pipe on a level bed | The barrel formula to 1e-5 |
| Flap | No flow back and the depth unchanged bit for bit; without it water runs back |
| pavé's synthetic embankment, 2 m³/s for 900 s then 900 s | Without links 1 800 m³ stays north and nothing leaves; with them under 50 m³ stays, over 1 500 m³ leaves south, the links' volume equals the pond's loss to 1e-5, the balance closes to 1e-6 |
| Empty links file, and `use_links = False` beside a full one | Bit-identical to a run with no file |
| The same run twice with links | Bit-identical, tallies included |
| Links with the float-atomic kernels | Match the reference |

pavé's embankment files are copied in as `tests/unit/assets/embankment/`, written by
`pave --synth embankment --spacing 10 --vector-format parquet --culvert
embankment-culverts.geojson` at pavé `culvert-links` on `d2ad206`, uncommitted.
`.gitignore` excludes `*.parquet`, so it gains an exception for that folder.

**Mutation check.** Nine changes to the kernels, one at a time: the orifice's head, the
weir coefficient, the barrel's friction dropped, the cell scale dropped, inflows not
scaled, the own-crest limit dropped, momentum left behind by outflow, the flap ignored,
the level cap dropped. The first twelve tests caught six. The raised-invert and long-pipe
cases were added for the other three, and all nine now fail a test.

The whole suite on MoltenVK was run three times before those four tests were
added. Two runs passed in full (659 passed, 14 skipped). The first had two failures:
`test_gpu_compensated.py::TestConservation::test_volume_change_is_exactly_the_clamp_and_the_sources[wetting-atomic]`,
which this effort does not touch, and the embankment test here. Its output was not kept,
so which assertion failed is not known. Both files pass alone, and the embankment tests
passed eight more times in a row. Nothing else was on the GPU. This is an open point, not
an explained one. `ruff check`, `ruff format --check`, `pyright` and
`pymarkdown` are clean. They were run from the native `.venv`, not through `just`: the dev
image is not built on this machine.

Not run: the benchmark gate suites. No kernel they use changed, and a run without links
records the commands it did before, which the bit-identity test covers on one mesh.

## Cronenberg, 90 mm in 1 h and 1 h more, 2 m mesh, nine links

`~/.cache/deceris/starkregen/wuppertal-cronenberg/run2m_links/` holds the run, its driver
(`run_rain_links.py`, the baseline's `run_rain.py` with a links file), `analyse.py` and
`route.py`. The baseline is `run2m_frames/`. The run used a copy of the package with
`flux.py` as committed, not the uncommitted change in the working tree.

The nine ids join to `mesh2m/rough.parquet`: its `id` column equals `dgm.parquet`'s, every
point lies in its cell, and each row's bed and area match the mesh to the file's
millimetre. All nine ran: none has low cover, all took the default `manning_n` and `ke`,
and all 18 inverts are the cell's bed.

| | Baseline | With links |
| --- | --- | --- |
| Steps | 344 802 | 346 539 |
| Wall time | 2 919 s | 2 997 s |
| Per step | 8.47 ms | 8.65 ms |
| Rain | 360 000 m³ | 360 000 m³ |
| Left through the edge | 274 385 m³ | 318 133 m³ |
| Still on the ground | 85 615 m³ | 41 867 m³ |
| Balance gap | −0.000 % | −0.012 m³, 3e-8 of the rain |
| Largest depth anywhere | 10.03 m | 8.32 m |

The baseline ran on 27 November on a patched copy of an older package, so the 0.5 % more
steps and 2.7 % more wall time are not a clean cost of the kernels. No link was limited
in any step: neither cap ever bound.

### The pond at E 368721, N 5673341

The footprint is the 3 354 cells (13 413 m²) the baseline floods to its level of 182.02 m.

| | Baseline | With links |
| --- | --- | --- |
| Largest depth | 10.03 m | 8.32 m |
| Level at that depth | 182.02 m | 180.31 m |
| Mean depth over the footprint, at each cell's largest | 4.35 m | 2.81 m |
| Volume at largest depths | 58 338 m³ | 37 698 m³ |
| Time of the largest depth | 4 080 s | 4 440 s |
| Volume at the end | 52 756 m³ | 17 900 m³ |

The city's model holds about 3.2 m on average there; ours now holds 2.81 m on the same
measure, against 4.35 m. The pond still fills to 8.3 m because about 21 m³/s reaches it
for the second half of the rain hour and the two pipes together carry 11 m³/s at that
head. It no longer spills over the embankment, and it is still draining at 9.7 m³/s when
the run ends.

The baseline's deepest cell is the inlet of link 7. With links its largest depth is
8.19 m against 8.32 m in a cell beside it at the same bed, which is the drawdown the plan
expected in place of a limit.

### The nine links

| Link | `source_id` | Volume | Peak flow |
| --- | --- | --- | --- |
| 0 | 1 | 1 613 m³ | 0.30 m³/s |
| 1 | 2 | 31 568 m³ | 5.60 m³/s |
| 2 | 4 | 15 585 m³ | 3.49 m³/s |
| 3 | 5 | 2 210 m³ | 0.69 m³/s |
| 4 | 6 | 10 714 m³ | 3.00 m³/s |
| 5 | 7 | 22 790 m³ | 4.92 m³/s |
| 6 | 8 | 14 394 m³ | 3.84 m³/s |
| 7 | 9 | 32 982 m³ | 5.77 m³/s |
| 8 | 10 | 4 215 m³ | 1.04 m³/s |

No link ran backwards. Links 1 and 7 together passed 64 550 m³.

### Where the water goes

Below the two outlets, in the 29 390 cells within 250 m of either and west of the
embankment:

| | Baseline | With links |
| --- | --- | --- |
| Outlet cell of link 1 | 0.40 m | 1.28 m |
| Outlet cell of link 7 | 0.70 m | 1.46 m |
| Largest depth within 30 m of the outlets | 1.23 m | 1.46 m |
| Largest depth in the zone | 1.81 m | 1.85 m, the same cell, E 368541 N 5673261 |
| Mean of largest depths over the zone | 0.050 m | 0.049 m |

The largest rise anywhere outside the pond is the outlet cell of link 1, 0.88 m. Over the
whole window 307 cells are more than 10 cm deeper at their largest and 6 141 shallower.
The water does not pond again below the embankment: 43 748 m³ more leaves the window.

The two outlet cells take 5.6 and 5.8 m³/s into 3.9 m² each with no momentum, so the
depth there is a mound over the pipe's mouth, not a flood depth to read off a map.

## How much the answer depends on the diameter

Not run again in the solver: two more runs are 50 minutes each. Instead the pond was
routed as a reservoir (`route.py`): inflow from the 1 m run (the pond's volume change
plus what the two links carried, per 120 s), the stage-volume curve from the two runs'
frames, the two links' flow from the solver's own rating, and a spill over the embankment
fitted to the baseline. It reproduces both solver runs: 10.03 m with no pipes (fitted) and
8.30 m and 64 617 m³ at 1 m, against 8.32 m and 64 550 m³.

| Diameter of links 1 and 7 | Largest depth | Depth at the end | Through the two links |
| --- | --- | --- | --- |
| None | 10.03 m | 9.62 m | 0 |
| 0.5 m | 9.9 m | 9.4 m | 18 500 m³ |
| 0.8 m | 9.3 m | 8.3 m | 45 300 m³ |
| 1.0 m | 8.3 m | 5.9 m | 64 600 m³ |
| 1.5 m | 5.5 m | 0.5 m | 81 700 m³ |
| 2.0 m | 3.1 m | 0.5 m | 81 800 m³ |

So the answer depends strongly on the guess. At 0.5 m the pond is within 13 cm of the
run without links and still spills; at 1.5 m it peaks 2.8 m lower than at 1 m and is
empty by the end. Capacity goes with the square of the diameter and the inflow peak of
21 m³/s sits between what two 1 m pipes carry (11 m³/s) and what two 1.5 m pipes do
(about 20 m³/s).

What the estimate leaves out: the inflow is taken as the same for every diameter, and it
includes what the upstream links deliver; the tailwater is held at 1.3 m. To run it in
the solver:
`run_rain_links.py <mesh> <links> <out> --diameter 0.5 --sources 2,9 --no-frames`.

## Known limits

- **`diameter_m` is 1.0 in every row**, a placeholder. No source gives a size. The table
  above is the size of that uncertainty for the pond.
- **Link 0 passes under a building** (`under_building = 1`). The solver does not read the
  column; the link ran and carried 1 613 m³.
- **No inverts are declared**, so every invert is the cell's bed.
- **The rating's coefficients were not checked at the source** (see the plan). `C_b`,
  `C_h`, `ke` and `manning_n` are from memory.
- **Mounds at outlets.** Water arrives in one small cell with no momentum.
- **Upstream links feed the pond.** In the links run the pond's inflow at 16 min is
  14.5 m³/s against 8.3 m³/s in the baseline, so part of what links 1 and 7 carry is water
  the other links released. A pond's depth cannot be judged from its own links alone.
- **Backends**: `gpu_resident_batch` only.
- **Artifacts**: with `geometry_cache_source` links need `mesh_source` too, for the ids.

## Awkward in the links file

For pavé, which is not committed yet:

- **The file's name follows the mesh, and the run's mesh has another name.** The links
  are `dgm.links.csv`; the run reads `rough.parquet`, the same cells with roughness. The
  sidecar rule cannot find them, so the run names the file. A links file that states
  which mesh it belongs to (a digest or the cell count) would let the solver refuse a
  wrong pairing; today only the point check catches one.
- **On this mesh `id` equals the row**, so the real file does not exercise the id column.
  The tests shuffle the ids for that reason.
- **Points are rounded to a millimetre**, so a declared end on a cell's edge can land
  outside the cell. The reader allows 1 mm.
- **The synthetic culverts file is `embankment-culverts.geojson`**, not
  `embankment.culverts.geojson` as the brief has it.
- **The low-cover row of the synthetic file has no size.** It reads only because low
  cover is tested before size. With `links_run_low_cover` the file is refused.
- **`shape` is empty when no size is declared**, and `barrels` and `flap` are always
  filled. A reader has to treat "empty" differently per column.
- **`inlet_z_mean` and `inlet_area_m2` repeat the mesh.** The solver ignores them and
  uses its own bed and area. They agree here; nothing checks that they do.
- **`link` must be dense for pavé.** The reader asks only
  that it rises down the file.
