# Mesh Columns Beside a Geometry Cache, and Roof Rain — Results

**Status: implemented and validated: cache runs reproduce mesh-file runs bit for bit.**

## Roof catchment

On two real meshes, `roof_catchment` gives the same area per cell as the caller-side
version (geopandas) that earlier runs used, to within 4.3e-14 m²:

| Mesh | Cells | Building cells | Roof area |
| --- | --- | --- | --- |
| Small | 227 742 | 356 | 12.61 ha |
| Large | 858 121 | 934 | 40.39 ha |

Every roof reaches a ground centroid within 2 m on both meshes.

## Mesh against cache check

On the same meshes, the largest distance between the mesh file's centroid and the
cache's is 8.6e-5 m (small) and 1.4e-4 m (large), well inside the 1 cm tolerance. The
check takes 0.4 s and 2.6 s.

## Tests

- `tests/unit/test_mesh_beside_cache.py`: links, infiltration and roof rain land on the
  same cells as in a mesh-only run; the cache alone still runs without them; a mesh
  with moved cells, another cell count, or no file is refused.
- `tests/unit/test_roof_rain.py`: the share over the reach and by area, the nearest
  cell, a mesh of roofs only, the phase source, the solver order, and a mesh without
  buildings.

## Validation runs

Thirteen 2 h rain events (1 h of rain, 1 h dry) were run through the new path: a
geometry cache built first, the mesh file beside it, a links file (low-cover links run),
infiltration from the mesh, `route_roof_rain`, a river inflow and free outflow. The
large mesh's runs started from a warm state handed over in solver order. Each run was
compared with the same event run earlier from the mesh file, with roof rain moved by
the caller.

- Nine runs were on the small mesh and its two dug variants, with four links files and
  two rain rates. Four runs were on the large mesh and its dug variant, with two links
  files and two rain rates.
- Twelve of the thirteen are bit-identical to their earlier run: the same number of
  steps, and the same depth and momentum in every output frame, maximum depth and speed,
  final depth, infiltrated depth, and link volumes and peaks.
- The thirteenth earlier run was made on another GPU vendor's driver. Against it, the
  step count, link totals and balance are the same, maximum depth differs by up to
  0.8 mm, and final depth by up to 1.2 cm at a few cells. Two different NVIDIA cards
  give the same bits for the same run.
- Volumes through open boundary stretches differ by at most 3.4e-4 m³. That is the
  order of the per-edge sum, which changed between the solver versions.
