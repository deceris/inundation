# Mesh Verdict Gate — Plan

**Status: implemented, see [results.md](results.md).**

## Why

pavé judges every mesh it writes against its quality rules and prints `verdict: OK`
or `verdict: BAD` with the broken rules. The verdict went only to stdout, so a mesh
with broken rules could reach the solver, and deceris moves meshes as files with no
stdout beside them. The rule "run only a mesh with an OK verdict" was not enforced
anywhere.

## Producer: pavé

pavé writes the verdict into the GeoParquet file's key-value metadata, under the key
`pave:verdict`, as JSON:

```json
{"verdict": "OK", "breaks": [], "cells": 227742, "pave": "<version>+<git sha>"}
```

`breaks` lists the rule text of each broken rule. A mesh written before this change
has no key. The key is in the file footer only. pavé writes the file through GDAL,
and GDAL's embedded `ARROW:schema` has only `geo`. pyarrow rebuilds the schema
metadata from `ARROW:schema`, so `pq.read_schema(path).metadata` does not show the
key. The solver reads it with `pq.read_metadata(path).metadata`. The pavé side is on its branch `feat/mesh-verdict-metadata`.

## Solver: one check, three paths

`check_mesh_verdict` (`inundation/mesh/loader.py`) refuses a mesh whose verdict is
missing, unreadable or not `OK`. The `ValueError` names the mesh and lists the broken
rules. Three paths reach a mesh:

1. `load_mesh_file` checks the file before it reads the cells. This covers
   `SWEWorkflow.prepare()` on a cache miss and `build_geometry_cache`.
2. `build_geometry_cache` copies the verdict JSON into the artifact's metadata
   (`GeometryCacheMeta.mesh_verdict`). `load_geometry_cache_artifact` checks that copy,
   because a run from the artifact never opens the mesh. An artifact from before the
   gate has no copy and counts as unverified. The cache version does not change: the
   geometry arrays are the same.
3. A hit in the directory cache (`geometry_cache_dir`) skips `load_mesh_file`, so
   `prepare()` checks the mesh file's metadata on a hit. Only the parquet footer is
   read.

`.gpkg`, `.shp` and `.obj` carry no metadata, so they count as unverified.

## Override

`WorkflowConfig.allow_unverified_mesh`, `load_mesh_file(..., allow_unverified=True)`,
`build_geometry_cache(..., allow_unverified_mesh=True)` and
`load_geometry_cache_artifact(..., allow_unverified_mesh=True)` let an unverified mesh
through. The environment variable `INUNDATION_ALLOW_UNVERIFIED_MESH=1` does the same
for every call. Each use writes a warning to stderr, every time, not once per process.

The benchmark and bring-up scripts set `allow_unverified_mesh=True`: they write
synthetic meshes that pavé never judged. The unit tests set the environment variable
in `tests/unit/conftest.py`. `tests/unit/test_mesh_verdict.py` removes it to test the
gate.

Rejected: a `.verdict.json` file beside the mesh. deceris moves the mesh alone, so a
second file would be lost.
