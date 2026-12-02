# Culvert Links — Plan

**Status: implemented, see [results.md](results.md).** Adds a link term to
`gpu_resident_batch`: water moves between two cells that share no edge, through a pipe the
mesh does not show. pavé writes the links (`<name>.links.csv`, its
`docs/dev/PLAN-LINKS.md` and `docs/MESH-FORMATS.md` § *The links sidecar*); this effort
reads them and moves the water.

## Goal

A culvert under an embankment drains the pond behind it at a rate a standard culvert
rating gives, with exact volume, the same result run to run, and no change at all to a
run without links.

## Input

One row per link, columns read by name. The ones used: `link`, `kind`, `source_id`,
`inlet_id`, `inlet_x`, `inlet_y`, `outlet_id`, `outlet_x`, `outlet_y`, `invert_in`,
`invert_out`, `length_m`, `cover_m`, `shape`, `diameter_m`, `width_m`, `height_m`,
`barrels`, `manning_n`, `ke`, `flap`. A column this list does not name is ignored, so a
file with columns added at the end still reads. A file without one of the optional
columns (`under_building`, or the hydraulic ones) reads as if the field were empty.

`WorkflowConfig.links_source` names the file. Left at `None`, the workflow uses
`<mesh stem>.links.csv` beside the mesh when it exists, which is where pavé writes it.
`use_links = False` runs without them. The Cronenberg run needs the explicit path: its
links are named after `dgm.parquet` and the run uses `rough.parquet`.

## Reading

`inundation/links.py`, on the host, once in `prepare()`:

1. The mesh's `id` column is read (`mesh/loader.py`, `load_mesh_ids`). Ids must be unique.
   `inlet_id` and `outlet_id` go through it to a file row, and through the inverse of
   `perm` to a solver cell. A mesh with no `id` column (OBJ) cannot take links.
2. A row is refused, by `link` and `source_id`, when: its `kind` is not `culvert`; an id
   is not in the mesh; both ends are one cell; its point lies outside its cell; it has no
   size (`diameter_m`, or `width_m` and `height_m`); a size, length or barrel count is not
   positive. The point may sit up to 1 mm outside, because the file rounds it to a
   millimetre.
3. Rows with `cover_m` under 0.3 m (`LINK_MIN_COVER_M`) are skipped before any of those
   checks except the id and point: the terrain already has an open path there. They are
   counted in the log. `links_run_low_cover = True` runs them. A skipped row need not
   have a size, so pavé's synthetic file, whose low-cover row has none, reads as it is.
4. Each invert is the higher of the declared invert and the cell's bed. An empty
   `manning_n` becomes `LINK_MANNING_N_DEFAULT = 0.013` and an empty `ke`
   `LINK_KE_DEFAULT = 0.5`, a concrete pipe with a square-edged headwall. The `[prepare]`
   log says how many rows were read, run and skipped, how many took each default, and how
   many inverts are the bed.
5. The links file's bytes go into the geometry cache key. The cache stores nothing derived
   from links, so today this only costs a rebuild when the file changes; it is there so
   that a link table cached later cannot go stale. With `geometry_cache_source` (no mesh
   file) links need `mesh_source` as well, for the ids.

## The flow law

Levels at the two ends, `e = bed + h`. The end with the higher level is upstream. With a
flap, flow from outlet to inlet is zero. Inverts are `z_up`, `z_dn`, and the crest
`z_c = max(z_up, z_dn)` is what water must rise above to pass, in either direction.
`H = e_up - z_c` is the head; no flow at or below `dry_tol`. `D` is the diameter, or the
height of a box of width `B`. Per barrel:

**Inlet control.** The entrance is a weir while it is open to the air and an orifice once
it is drowned, as FHWA HDS-5 describes it (*Hydraulic Design of Highway Culverts*, 3rd
ed. 2012, § 3.1.1) and Henderson writes it (*Open Channel Flow*, 1966, § 7.5).

- Weir: critical flow at the entrance at specific energy `H`,
  `Q_w = C_b sqrt(g A(y)^3 / T(y))` at `y = 2H/3`, with `A` the flow area and `T` the
  surface width of the section at depth `y`. For a box this is Henderson's
  `(2/3) C_b B H sqrt((2/3) g H)` exactly. For a circle `y = 2H/3` is an approximation of
  the critical depth; against the circular fit I remember from Henderson
  (`0.432 sqrt(g) H^1.9 D^0.6`) it is within 3 % at `H = 0.5 D` and `H = D`.
- Orifice: `Q_o = C_h A_full sqrt(2 g (H - C_h D))`, Henderson's drowned box entrance,
  used for both shapes.
- `H <= D`: the weir. Above, the smaller of the two, which is the weir up to about
  `1.2 D` and the orifice beyond, with no jump.
- `C_b = 0.9` and `C_h = 0.6` (`LINK_WEIR_CB`, `LINK_ORIFICE_CH`), Henderson's values for
  a square-edged entrance.

**Outlet control.** The barrel's energy loss, HDS-5's full-flow equation:
`dE = (1 + ke + 2 g n^2 L / R^(4/3)) V^2 / 2g`, so
`Q_b = A sqrt(2 g dE / (1 + ke + 2 g n^2 L / R^(4/3)))`. `A` and `R` are those of the
barrel at depth `y_b = min(D, max(H, tailwater depth over z_dn))`, so a barrel that is
not full is rated on the section that flows. `dE = e_up - max(e_dn, z_dn + y_b / 2)`.

**The flow** is `barrels * min(inlet, outlet)`, from the upstream end to the other.

Where this departs from the sources, and what was not checked:

- HDS-5 rates inlet control with fitted polynomials per entrance type. They need the
  critical head or an iteration, and tables of constants; the weir and orifice forms are
  the physics those fits describe and are explicit. The difference is well inside the
  uncertainty of a pipe whose diameter is a guess.
- HDS-5 takes the outlet's level as the larger of the tailwater and `(d_c + D) / 2`. That
  needs the critical depth, so this uses the middle of the flowing section, `y_b / 2`.
  For a full barrel that is the low end of HDS-5's range, so outlet-control flow is
  overstated by at most `sqrt(dE / (dE - D / 2))`.
- The pipe's jet carries no momentum into the outlet cell. Water arrives at rest.
- **Not checked at the source.** Henderson's formulas and coefficients, HDS-5's `ke` of
  0.5 and the Manning value are from memory: HDS-5 would not download (over the fetch
  limit) and a search did not return Henderson's text. The outlet equation is Manning's
  formula rearranged and needs no source.

## The kernel

Three small kernels after the Heun step and the source kernel, in `resident.py` beside
`SOURCE_RESIDENT_GLSL`. They are recorded only when there is a link to run, so a run
without links, or with an empty links file, records exactly the commands it does today.

1. **Flow**, one thread per link. Reads the two depths as the Heun step and the sources
   left them, and writes the link's volume for this step, signed, and the volume its
   upstream cell holds above the crest, into a per-link buffer. One limit applies here:
   the volume is at most half of what would level the two cells
   (`LINK_LEVEL_FRACTION = 0.5`).
2. **Gather**, one thread per cell that holds a link end. It sums the cell's outflows in
   `link` order, and if they exceed the water the cell holds above its lowest crest, one
   factor scales them all, so they keep their proportions. No link then takes more than
   its upstream cell holds above that link's own crest. "Holds" is
   `LINK_HELD_FRACTION = 0.9999` of the water, so float32 rounding cannot reach zero.
   An inflow is scaled by the factor of the cell it leaves, which this thread recomputes
   from the same buffer, so both ends move the same float. The depth changes through the
   compensated pair, as the source kernel's does. A cell that loses water keeps its
   velocity (momentum scales with depth); a cell that gains water gains no momentum. The
   cell upstream of a link also writes the link's tally: volume each way as a
   compensated pair, the largest flow each way, and how many steps a limit or the scale
   held it back.
3. **Bound**, one thread per such cell, after a barrier: marks the cell's block wet and,
   for a cell that gained water, lowers the next step's dt as the source kernel does.

No thread reads a depth another thread writes, and every sum has a fixed order, so
repeat runs are bit-identical (effort 23's rule). Levels are never formed from the bed:
the kernel works in depths and the bed difference of the two ends, as the flux kernels
work in bed steps.

**"Start-of-step state", read closely.** pavé's ask says start-of-kernel state, the brief
says start-of-step. This uses the state at the start of the link kernels, which is after
this step's fluxes and sources. A cap computed before the fluxes could ask a cell for
water the fluxes have since taken, and a clamp at zero would then create water. What the
ask protects is kept: every link reads the same state, none sees another link's change.

**CPU reference.** `link_step` in `tests/unit/_cpu_step.py` is the same three passes in
float64, on the rating in `inundation/links.py`. GPU tests compare fixed-dt steps against
it. The rating itself is tested against formulas written out by hand.

## The time step

A link does not limit dt. Its two caps hold at any dt: the held-water cap keeps every cell
above zero, the level cap keeps the two levels from crossing, which the `sqrt` of a small
level difference would otherwise make them do. So no dt bound is needed for stability.

A small inlet cell under a large pipe: a 1 m pipe under 1 m of head takes about
1.3 m³/s, and a 4 m² cell at that depth has a CFL step near 0.06 s, so one step takes
0.08 m³ of the 4 m³ it holds. The held-water cap does not come near binding; what limits
the pipe is how fast the surface flow refills the cell, which is the drawdown a real
inlet has. The rating also falls to zero with the head, faster than the held volume does.
The tally counts limited steps per link, so a run shows if this argument fails.

What a link can do to dt is indirect: water arriving in a dry outlet cell raises its wave
speed, and the bound kernel covers that the way the source kernel does.

## Mass balance

Links move water inside the mesh, so they add nothing to `volume_injected_m3` and the
total closes as it does today. `WorkflowResult` gains `link_volumes_m3`
(snapshots, links, 2: cumulative volume inlet to outlet, and back), `link_peak_m3s`
(links, 2), `link_limited_steps` and `link_ids`. Tests check a closed basin's loss
against the tally.

## Departures from pavé's asks

| Ask | What this does |
|---|---|
| Read by column name | As asked. |
| Map ids through `id`, then `perm`; refuse a point outside its cell | As asked, with 1 mm of tolerance for the file's rounding. |
| Skip `cover_m` under 0.3 by default | As asked. A skipped row is not checked for a size. |
| Links file in the geometry cache key | As asked; it protects nothing yet (see Reading, 5). |
| Higher of invert and bed; empty size is an error | As asked. |
| Flows from the start-of-kernel state, gathered in `link` order, outflows scaled together | As asked. The scale uses the cell's lowest crest; each link is also held to the water above its own. One addition: the level cap. |
| Link volumes in the mass balance | Reported per link and per direction. They are not in the in/out totals, because they are neither. |

## Tests

Written first, in `tests/unit/test_links.py` (host) and `tests/unit/test_gpu_links.py`:

- Rating against hand-written weir, orifice and barrel formulas at fixed heads, both
  shapes, both directions.
- Reader: ids through a shuffled `id` column and `perm`; a row with no size refused; a
  point outside its cell refused; low cover skipped and counted; defaults counted;
  columns in another order and extra columns; the cache key changes with the file.
- Two basins with no surface path and one link: levels equalise, volume conserved, the
  first step's flow is the rating's.
- pavé's synthetic embankment: the pond drains with the links and stays without.
- Two links ending in one cell; an inlet cell that runs dry in one step; flap on and off.
- An empty links file is bit-identical to no links file. Repeat runs are bit-identical.
- GPU against `link_step` on those cases.

## The real check

Cronenberg, 90 mm in 1 h and 1 h more, 2 m mesh, the nine links, against
`run2m_frames/`. Then the pond's two links at 0.5 m and 1.5 m.

## Known limits

- `diameter_m` is 1.0 in every Cronenberg row, a placeholder.
- Link 0 passes under a building.
- No inverts are declared, so every invert is the cell's bed.
- Only `gpu_resident_batch` runs links; the other backends refuse a links file.
- No momentum through the pipe, no storage in it, no travel time.
