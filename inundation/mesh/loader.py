"""Mesh I/O helpers for the mesh-based SWE GPU solver.

Supports loading meshes (triangles, quads, or mixed polygons) from
GeoPackage (.gpkg), Shapefile (.shp), GeoParquet (.parquet / .geoparquet),
and Wavefront OBJ (.obj) formats.

Usage
-----
    verts, faces, face_offsets, zb_from_file, manning_n_from_file = load_mesh_file(
        "path/to/mesh.gpkg"
    )
"""

import json
import os
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..tuning import (
    ALLOW_UNVERIFIED_MESH_ENV,
    INFILTRATION_COLUMN,
    INFILTRATION_FINAL_COLUMN,
    INFILTRATION_SCALE_COLUMN,
    MESH_VERDICT_KEY,
    MESH_VERDICT_OK,
    MIN_POLYGON_VERTICES,
)

# shapely.GeometryType.POLYGON
_POLYGON_TYPE_ID = 3


def _load_optional_manning_n(values: object) -> NDArray[np.float32]:
    """Return finite-positive per-cell Manning roughness from a source column."""
    try:
        manning_n = np.asarray(values, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("manning_n must contain finite positive values") from exc
    if not np.isfinite(manning_n).all() or not (manning_n > 0.0).all():
        raise ValueError("manning_n must contain finite positive values")
    return manning_n


def _weld_polygons(
    geoms: NDArray[Any],
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    """Vertices and flat faces of polygons, numbering vertices as they are first met.

    Vertices weld on their exact float64 coordinates. Interior rings are ignored.
    """
    import shapely

    wrong_type = np.flatnonzero(shapely.get_type_id(geoms) != _POLYGON_TYPE_ID)
    if wrong_type.size:
        raise ValueError(
            f"{wrong_type.size} geometries are not polygons (first: row {int(wrong_type[0])})"
        )
    ring_xy, ring_of = shapely.get_coordinates(shapely.get_exterior_ring(geoms), return_index=True)
    # A closed ring repeats its first point last.
    n_cells = geoms.size
    degrees = np.maximum(np.bincount(ring_of, minlength=n_cells) - 1, 0)
    short = np.flatnonzero(degrees < MIN_POLYGON_VERTICES)
    if short.size:
        raise ValueError(f"Geometry has {degrees[short[0]]} vertices — need at least 3.")
    total = int(degrees.sum())
    if total >= 2**31:
        raise ValueError(f"mesh too large for int32 face offsets: {total} polygon vertices")
    offsets = np.zeros(n_cells + 1, dtype=np.int32)
    np.cumsum(degrees, out=offsets[1:])
    keep = np.ones(ring_xy.shape[0], dtype=bool)
    keep[offsets[1:].astype(np.int64) + np.arange(n_cells)] = False
    xy = ring_xy[keep]
    del ring_xy, ring_of, keep

    # lexsort is stable, so each run of equal points starts at its first use.
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    ordered = xy[order]
    new_point = np.r_[True, (ordered[1:] != ordered[:-1]).any(axis=1)]
    del ordered
    first_use = order[new_point]
    id_by_first_use = np.empty(first_use.size, dtype=np.int32)
    by_use = np.argsort(first_use)
    id_by_first_use[by_use] = np.arange(first_use.size, dtype=np.int32)
    faces = np.empty(total, dtype=np.int32)
    faces[order] = id_by_first_use[np.cumsum(new_point) - 1]
    return xy[first_use[by_use]], faces, offsets


def load_mesh_ids(path: str) -> NDArray[np.int64]:
    """The mesh file's ``id`` column, one per cell in the order ``load_mesh_file`` keeps.

    Links name cells by this column, never by row: pavé writes rows in key order, and
    the id equals the row only on a run without a session prior.
    """
    import os as _os

    ext = _os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".geoparquet"):
        import pyarrow.parquet as pq

        if "id" not in pq.read_schema(path).names:
            raise ValueError(f"Mesh file '{path}' has no 'id' column, so links cannot name cells")
        table = pq.read_table(path, columns=["id", "geometry"])
        not_null = ~table.column("geometry").is_null().to_numpy(zero_copy_only=False)
        values = table.column("id").to_numpy(zero_copy_only=False)[not_null]
    elif ext in (".gpkg", ".shp"):
        import geopandas as gpd

        gdf = gpd.read_file(path)
        if "id" not in gdf.columns:
            raise ValueError(f"Mesh file '{path}' has no 'id' column, so links cannot name cells")
        values = gdf.loc[gdf.geometry.notna(), "id"].to_numpy()
    else:
        raise ValueError(f"Mesh file '{path}' has no 'id' column, so links cannot name cells")
    ids = np.asarray(values, dtype=np.float64)
    if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
        raise ValueError(f"Mesh file '{path}' has an 'id' that is not a whole number")
    return ids.astype(np.int64)


def load_mesh_cells(path: str) -> tuple[NDArray[Any], NDArray[np.bool_] | None]:
    """The mesh file's cell polygons (shapely) in the order ``load_mesh_file`` keeps, and
    which of them carry a ``building_id`` (``None`` when the file has no such column).

    GIS formats only: the per-cell columns read beside a geometry cache live there.
    """
    import os as _os

    ext = _os.path.splitext(path)[1].lower()
    if not _os.path.isfile(path):
        raise FileNotFoundError(f"Mesh file not found: {path}")
    if ext in (".parquet", ".geoparquet"):
        import pyarrow.parquet as pq
        from shapely import from_wkb, is_missing

        names = pq.read_schema(path).names
        has_buildings = "building_id" in names
        table = pq.read_table(
            path, columns=["geometry", *(["building_id"] if has_buildings else [])]
        )
        geoms = from_wkb(table.column("geometry").to_numpy(zero_copy_only=False))
        not_null = ~is_missing(geoms)
        building = (
            ~table.column("building_id").is_null().to_numpy(zero_copy_only=False)[not_null]
            if has_buildings
            else None
        )
        return np.asarray(geoms[not_null]), building
    if ext in (".gpkg", ".shp"):
        import geopandas as gpd

        gdf = gpd.read_file(path)
        valid = gdf.geometry.notna()
        building = (
            gdf.loc[valid, "building_id"].notna().to_numpy()
            if "building_id" in gdf.columns
            else None
        )
        return np.asarray(gdf.geometry[valid]), building
    raise ValueError(
        f"Mesh file '{path}': per-cell columns are read from .parquet, .geoparquet, .gpkg "
        "or .shp only"
    )


def _read_number_column(
    path: str, name: str
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None] | None:
    """One optional per-cell column of numbers in the order ``load_mesh_file`` keeps, with
    NaN for an empty value, and which cells carry a ``building_id`` (``None`` when the
    file has no such column). ``None`` when the file has no column of that name.
    """
    import os as _os

    ext = _os.path.splitext(path)[1].lower()
    building: NDArray[np.bool_] | None = None
    if ext in (".parquet", ".geoparquet"):
        import pyarrow.parquet as pq

        names = pq.read_schema(path).names
        if name not in names:
            return None
        has_buildings = "building_id" in names
        table = pq.read_table(
            path, columns=[name, "geometry", *(["building_id"] if has_buildings else [])]
        )
        not_null = ~table.column("geometry").is_null().to_numpy(zero_copy_only=False)
        column = table.column(name)
        values = column.to_numpy(zero_copy_only=False)[not_null]
        empty = column.is_null().to_numpy(zero_copy_only=False)[not_null]
        if has_buildings:
            is_building = ~table.column("building_id").is_null().to_numpy(zero_copy_only=False)
            building = is_building[not_null]
    elif ext in (".gpkg", ".shp"):
        import geopandas as gpd

        gdf = gpd.read_file(path)
        if name not in gdf.columns:
            return None
        valid = gdf.geometry.notna()
        values = gdf.loc[valid, name].to_numpy()
        empty = gdf.loc[valid, name].isna().to_numpy()
        if "building_id" in gdf.columns:
            building = gdf.loc[valid, "building_id"].notna().to_numpy()
    else:
        return None
    try:
        numbers = np.array(
            [
                np.nan if blank or value is None else value
                for value, blank in zip(values, empty, strict=True)
            ],
            dtype=np.float64,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mesh file '{path}': {name} must hold numbers") from exc
    return numbers, building


def _refuse_first(path: str, name: str, bad: NDArray[np.bool_], what: str) -> None:
    rows = np.flatnonzero(bad)
    if rows.size:
        raise ValueError(f"Mesh file '{path}': {name} {what}, row {int(rows[0])} is not")


def load_mesh_infiltration(path: str) -> tuple[NDArray[np.float64], int] | None:
    """The mesh file's ``infiltration_mm_h`` column, one loss rate [mm/h] per cell in the
    order ``load_mesh_file`` keeps, and how many building cells were set to zero.

    ``None`` when the file has no such column. An empty value (null or NaN) is no loss.
    A cell with a ``building_id`` never infiltrates. See
    ``docs/implementation/36-infiltration/plan.md``.
    """
    name = INFILTRATION_COLUMN
    read = _read_number_column(path, name)
    if read is None:
        return None
    rates, building = read
    rates[np.isnan(rates)] = 0.0
    _refuse_first(path, name, ~np.isfinite(rates), "must be finite")
    negative = np.flatnonzero(rates < 0.0)
    if negative.size:
        raise ValueError(
            f"Mesh file '{path}': {name} is negative in row {int(negative[0])} "
            f"({rates[negative[0]]:g})"
        )
    changed = 0
    if building is not None:
        changed = int((building & (rates > 0.0)).sum())
        rates[building] = 0.0
    return rates, changed


def load_mesh_infiltration_decay(
    path: str, rates_mm_h: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The final rate [mm/h] and the depth scale [mm] of a decaying infiltration rate.

    ``rates_mm_h`` is what ``load_mesh_infiltration`` returned: the initial rates, with
    building cells at zero. An empty final rate is the initial rate, so that cell does
    not decay. The scale is read only where the rate decays, and must be above zero
    there. ``None`` when no cell decays. See
    ``docs/implementation/37-decaying-infiltration/plan.md``.
    """
    name = INFILTRATION_FINAL_COLUMN
    read = _read_number_column(path, name)
    if read is None:
        return None
    final, building = read
    final = np.where(np.isnan(final), rates_mm_h, final)
    if building is not None:
        final[building] = 0.0
    _refuse_first(path, name, ~np.isfinite(final), "must be finite")
    _refuse_first(path, name, final < 0.0, "must not be negative")
    _refuse_first(path, name, final > rates_mm_h, f"must not be above {INFILTRATION_COLUMN}")
    decays = final < rates_mm_h
    if not decays.any():
        return None
    name = INFILTRATION_SCALE_COLUMN
    read_scale = _read_number_column(path, name)
    if read_scale is None:
        raise ValueError(
            f"Mesh file '{path}': {INFILTRATION_FINAL_COLUMN} is below {INFILTRATION_COLUMN} "
            f"in row {int(np.flatnonzero(decays)[0])}, which needs a {name} column"
        )
    scale = np.where(decays, read_scale[0], 0.0)
    _refuse_first(path, name, np.isinf(scale), "must be finite")
    _refuse_first(path, name, decays & ~(scale > 0.0), "must be above zero where the rate decays")
    return final, scale


def read_mesh_verdict(path: str) -> str | None:
    """The pavé verdict JSON a GeoParquet mesh carries, or None when it has none.

    Only .parquet / .geoparquet files carry one; other formats have no metadata for it.
    """
    if os.path.splitext(path)[1].lower() not in (".parquet", ".geoparquet"):
        return None
    import pyarrow.parquet as pq

    # The file footer, not the Arrow schema: pyarrow rebuilds schema metadata from the
    # embedded ARROW:schema, which pavé (through GDAL) writes with only 'geo' in it.
    metadata = pq.read_metadata(path).metadata or {}
    raw = metadata.get(MESH_VERDICT_KEY.encode())
    return None if raw is None else raw.decode()


def _verdict_problem(verdict_json: str | None) -> str | None:
    """Why ``verdict_json`` is not an OK verdict, or None when it is one."""
    if verdict_json is None:
        return f"it has no '{MESH_VERDICT_KEY}' metadata (only a pavé GeoParquet mesh has one)"
    try:
        verdict = json.loads(verdict_json)
        status = verdict["verdict"]
        breaks = [str(rule) for rule in verdict.get("breaks", [])]
    except (ValueError, TypeError, KeyError, AttributeError):
        return f"its '{MESH_VERDICT_KEY}' metadata is unreadable: {verdict_json!r}"
    if status == MESH_VERDICT_OK:
        return None
    listed = "".join(f"\n  - {rule}" for rule in breaks)
    return f"pavé's verdict is {status} with {len(breaks)} rule break(s):{listed}"


def check_mesh_verdict(mesh: str, verdict_json: str | None, *, allow_unverified: bool) -> None:
    """Refuse a mesh without an OK pavé quality verdict.

    ``verdict_json`` is the mesh's ``pave:verdict`` metadata (``read_mesh_verdict``).
    With ``allow_unverified`` or ``INUNDATION_ALLOW_UNVERIFIED_MESH=1`` the mesh is let
    through with a warning on stderr instead.
    """
    problem = _verdict_problem(verdict_json)
    if problem is None:
        return
    if allow_unverified or os.environ.get(ALLOW_UNVERIFIED_MESH_ENV) == "1":
        sys.stderr.write(f"[mesh] WARNING: running unverified mesh {mesh}: {problem}\n")
        return
    raise ValueError(
        f"Mesh {mesh} has no OK quality verdict: {problem}\n"
        "Fix the mesh in pavé, or pass allow_unverified_mesh=True (or set "
        f"{ALLOW_UNVERIFIED_MESH_ENV}=1) to run it anyway."
    )


def load_mesh_file(
    path: str,
    *,
    allow_unverified: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.float32] | None,
]:
    """Load a polygonal mesh with required bed elevations, plus optional roughness.

    Accepts triangles, quads, and arbitrary convex polygons.

    .gpkg / .shp / .parquet / .geoparquet :
                   each feature must be a simple polygon (convex recommended).
                   .parquet / .geoparquet use pyarrow + shapely only (no geopandas).
                   .gpkg / .shp require geopandas (pip install geopandas).
                   All GIS formats require a ``z_mean`` bed-elevation column;
                   the optional ``manning_n`` column must be finite and positive.
    .obj         : Wavefront OBJ; every ``v`` record must include Z. Face
                   vertex elevations are averaged into per-cell bed elevations.

    Returns
    -------
    verts               : (V, 2) float64   vertex (x, y) coordinates, as in the file
    faces               : (sum_of_degrees,) int32  flat vertex indices for all faces
    face_offsets        : (N+1,) int32  face i has verts faces[face_offsets[i]:face_offsets[i+1]]
    zb_from_file        : (N,) float32  required per-cell bed elevations
    manning_n_from_file : (N,) float32 or None  per-cell Manning roughness attribute

    A mesh without an OK pavé verdict is refused (``check_mesh_verdict``) unless
    ``allow_unverified`` is set. Only GeoParquet carries a verdict, so the other
    formats need ``allow_unverified``.

    """
    check_mesh_verdict(path, read_mesh_verdict(path), allow_unverified=allow_unverified)
    ext = os.path.splitext(path)[1].lower()

    if ext in (".parquet", ".geoparquet"):
        # pyarrow + shapely only — no geopandas needed for the parquet path.
        # Both real GeoParquet (written with 'geo' metadata) and plain parquet
        # (e.g. produced by a DuckDB Query clip node) store geometry as a WKB
        # binary column, so reading it with pyarrow and decoding via
        # shapely.from_wkb works uniformly for both.
        import pyarrow.parquet as pq
        from shapely import from_wkb, is_missing

        table = pq.read_table(path)
        geometry_wkb = table.column("geometry").to_numpy(zero_copy_only=False)
        geoms = from_wkb(geometry_wkb)
        not_null = ~is_missing(geoms)

        if not not_null.any():
            raise ValueError(
                f"Mesh file '{path}' contains no valid polygon geometries "
                f"({table.num_rows} rows, {int(not_null.sum())} non-null geometries)."
            )
        verts, faces_flat, offsets = _weld_polygons(geoms[not_null])
        if "z_mean" not in table.column_names:
            raise ValueError(f"Mesh file '{path}' is missing required 'z_mean' bed elevations")
        zb_vals = table.column("z_mean").to_numpy(zero_copy_only=False)[not_null].astype(np.float32)
        if not np.isfinite(zb_vals).all():
            raise ValueError(f"Mesh file '{path}' contains non-finite 'z_mean' elevations")
        manning_n_vals = (
            _load_optional_manning_n(
                table.column("manning_n").to_numpy(zero_copy_only=False)[not_null]
            )
            if "manning_n" in table.column_names
            else None
        )

        return verts, faces_flat, offsets, zb_vals, manning_n_vals

    if ext in (".gpkg", ".shp"):
        import geopandas as gpd

        gdf = gpd.read_file(path)
        valid_geometry = gdf.geometry.notna()
        if not valid_geometry.any():
            n_rows = len(gdf)
            n_valid = valid_geometry.sum()
            raise ValueError(
                f"Mesh file '{path}' contains no valid polygon geometries "
                f"({n_rows} rows, {n_valid} non-null geometries)."
            )
        verts, faces_flat, offsets = _weld_polygons(np.asarray(gdf.geometry[valid_geometry]))
        if "z_mean" not in gdf.columns:
            raise ValueError(f"Mesh file '{path}' is missing required 'z_mean' bed elevations")
        zb_vals = gdf.loc[valid_geometry, "z_mean"].to_numpy(dtype=np.float32)
        if not np.isfinite(zb_vals).all():
            raise ValueError(f"Mesh file '{path}' contains non-finite 'z_mean' elevations")
        manning_n_vals = (
            _load_optional_manning_n(gdf.loc[valid_geometry, "manning_n"].to_numpy())
            if "manning_n" in gdf.columns
            else None
        )

        return verts, faces_flat, offsets, zb_vals, manning_n_vals

    if ext == ".obj":
        vert_list: list[list[float]] = []
        vert_z: list[float] = []
        faces_list: list[list[int]] = []
        with open(path) as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts or parts[0].startswith("#"):
                    continue
                if parts[0] == "v":
                    if len(parts) < 4:
                        raise ValueError(
                            f"OBJ file '{path}' has a vertex without required Z elevation"
                        )
                    vert_list.append([float(parts[1]), float(parts[2])])
                    vert_z.append(float(parts[3]))
                elif parts[0] == "f":
                    idx = [int(p.split("/")[0]) - 1 for p in parts[1:]]
                    if len(idx) < MIN_POLYGON_VERTICES:
                        raise ValueError(f"OBJ face has {len(idx)} vertices — need at least 3.")
                    faces_list.append(idx)

        if not faces_list:
            raise ValueError(f"OBJ file '{path}' contains no face ('f') records.")
        vertex_z = np.asarray(vert_z, dtype=np.float32)
        if not np.isfinite(vertex_z).all():
            raise ValueError(f"OBJ file '{path}' contains non-finite vertex elevations")

        verts = np.array(vert_list, dtype=np.float64)
        faces_flat = np.concatenate([np.array(f, dtype=np.int32) for f in faces_list])
        offsets = np.zeros(len(faces_list) + 1, dtype=np.int32)
        for i, f in enumerate(faces_list):
            offsets[i + 1] = offsets[i] + len(f)
        zb_vals = np.asarray([vertex_z[f].mean() for f in faces_list], dtype=np.float32)

        return verts, faces_flat, offsets, zb_vals, None

    raise ValueError(
        f"Unsupported format: '{ext}'. Supported: .gpkg, .shp, .parquet, .geoparquet, .obj"
    )
