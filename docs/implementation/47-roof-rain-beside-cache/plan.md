# Mesh Columns Beside a Geometry Cache, and Roof Rain — Plan

**Status: implemented and validated, see [results.md](results.md).**

## Why

An application can run the solver in two steps: build a geometry cache from the mesh,
then run from that cache alone (`mesh_source=None`). Such a run had no culvert links,
which name cells by the mesh's `id` column, and no infiltration, which comes from the
`infiltration_mm_h` column. Rain also fell on roofs. A run made from the mesh file can
have all three, with roof rain moved to the ground by a caller-side override of the
phase source. A cache run needs the same, with no override.

## Mesh file beside the cache

`WorkflowConfig` takes `mesh_source` together with `geometry_cache_source`. The
geometry still comes from the cache, and the mesh file is never loaded as geometry. It
is read only for its per-cell columns: `id` (links), `infiltration_mm_h` with its decay
columns, and `building_id` (roof rain). Those columns are permuted with the cache's
`perm`. A mesh that is not the cache's would put them on the wrong cells while the run
still completes, so `prepare()` first checks the mesh against the cache: the same cell
count, and every cell's centroid within `MESH_CACHE_CENTROID_TOL_M` (1 cm) of the
cache's centroid for that cell. A missing mesh file is refused. The cache format is
unchanged, so existing caches stay valid.

Rejected: putting the ids, rates and building flags into the cache. That needs a new
cache version, which would invalidate every cache already built. It would also need a
second set of loaders.

## Roof rain

`WorkflowConfig.route_roof_rain` (default off) makes every cell rain over its
catchment area instead of its own area (`inundation/mesh/roof_rain.py`):

- a building cell (non-empty `building_id`) gets zero;
- a ground cell gets its own area, plus a share of every roof whose outline lies within
  `ROOF_DRAIN_REACH_M` (2 m) of its centroid, the roof shared over those ground cells
  by their area;
- a roof with no ground centroid in reach gives all its area to the ground centroid
  nearest its outline. On a tie it goes to the first cell in file order.

The catchment areas add up to the mesh's area, so the volume of rain is unchanged; only
where it falls moves. `volume_injected_m3` counts the rain over the catchment areas.
The option needs `mesh_source`. A mesh without `building_id` rains on every cell, as
before.
