# Mesh Verdict Gate — Results

**Status: implemented. The gate refuses unverified meshes on all three paths.**

## Tests

`tests/unit/test_mesh_verdict.py`, 13 tests, no GPU (the workflow tests stub the
solver backends):

- A mesh with an OK verdict loads. This includes a verdict that is only in the file
  footer and not in the Arrow schema, as pavé writes it. This test fails with a
  reader that uses `pq.read_schema`.
- A mesh with no verdict, a `BAD` verdict, unreadable verdict JSON, or an `.obj` mesh
  is refused. The `BAD` error lists both broken rules.
- `allow_unverified=True` and `INUNDATION_ALLOW_UNVERIFIED_MESH=1` let the mesh
  through, with a warning on each of two loads.
- An artifact built from an OK mesh carries the verdict. An artifact built with the
  override from a `BAD` mesh is refused on load, and loads with the override.
- `SWEWorkflow.prepare()` refuses a `BAD` mesh, a `BAD` artifact and a directory cache
  hit for a `BAD` mesh. Each passes with `allow_unverified_mesh=True`.

With the directory cache check removed, the directory cache test fails: the gate
needs that check.

The 28 unit test files without a GPU or benchmark run pass on the Mac: 377 tests.
ruff and pyright (strict) are clean. The GPU and benchmark tests were not run. Their
change is only the override flag on synthetic meshes.

## pavé's own output

pavé wrote two 400-cell meshes with its real pipeline on its branch
`feat/mesh-verdict-metadata`. The OK mesh loads, and a geometry cache built from it
loads with the verdict copied. The BAD mesh is refused with its two broken rules:

```text
pavé's verdict is BAD with 2 rule break(s):
  - 1 cell(s) with a vertex pair under 3 m (min 1.000 m)
  - 1 hanging node(s)
```

The first version of the gate read `pq.read_schema` and refused both meshes as
having no verdict.

## Effect on existing data

Every mesh written before pavé added the key, and every geometry cache built before
this change, is refused until pavé writes the mesh again or the run sets the override.
