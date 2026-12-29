"""Build the extended Kłodzko box: the app's box run 3.5 km north, past the Ścinawka mouth.

On the app's box (x 329500-335000, y 280700-289000, EPSG:2180) the outlet is a normal-depth
edge 230 m below the Kłodzko gauge, so that boundary sets the simulated gauge level. This
box keeps the app box's domain south of y = 289000 and adds the valley floor up to
y = 292500 (610 m below the Ścinawka mouth at 333670, 291889), where the Nysa leaves through
a normal-depth edge, and the Ścinawka enters across the west edge at y ≈ 292258 with the
Gorzuchów gauge's water.

The app box's domain is a valley-floor corridor whose rim stands a median 10.7 m (p10
9.3 m) above the nearest river bed, measured on the 1 m DEM along its rim. The added strip
takes the same rule: DEM cells at most RIM_ABOVE_BED_M above the nearest bed point, the bed
being the lowest DEM cell within 15 m of the BDOT centre lines every 20 m, kept only where
connected to the Nysa. Everything else is NoData, which pavé meshes as a wall.

Writes ``<data>/derived/klodzko-extended/``: ``mesh.tif`` (the masked DEM), ``mesh.parquet``
(pavé, with ``--pave``) and ``boundaries.geojson`` (the app's inflow edges and point sources,
the Ścinawka inflow and the new outlet).

Run::

    .venv/bin/python -m inundation.bench.klodzko2024_extend --pave ../pave/target/release/pave
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

if TYPE_CHECKING:
    from numpy.typing import NDArray

BOX = (329500.0, 280700.0, 335000.0, 292500.0)
APP_NORTH = 289000.0
OUTLET_Y = 292500.0
SCINAWKA_X = 329500.0
RIM_ABOVE_BED_M = 10.0
SMOOTH_M = 3.0
MIN_HOLE_M2 = 2500.0
BED_STEP_M = 20.0
BED_RADIUS_PX = 15
SLOPE_REACH_M = 800.0
RIVERS = ("Nysa Kłodzka", "Biała Lądecka", "Bystrzyca Dusznicka", "Ścinawka", "Jaszkówka")

# pavé settings of the app's box as pavé's notes give them (2026-11-10/11: a 2 m band,
# cells 1.5..5 m, the 1 m rule) with the MPHP survey carve and its roughness codes.
PAVE_ARGS = (
    "--adapt --adapt-min 1.5 --adapt-max 5 --band-across 2 --band-ds 2 --bl-near 2 "
    "--min-vertex-dist 1 --manning-n 0.045 --min-cell-area 1 "
    "--cross-section-cols ID,odl,rzedna,kod,x,y --cross-section-channel-codes "
    "K01,K02,K03,K04,K05,K06,K07 --vector-format parquet --timing --no-stamp --no-cells-csv"
)


def bed_points(
    centrelines: Any, dem: NDArray[np.float32], to_rc: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Points every BED_STEP_M along the rivers inside BOX, and the bed under each."""
    xy: list[tuple[float, float]] = []
    bed: list[float] = []
    for line in shapely.get_parts(centrelines):
        for d in np.arange(0.0, line.length, BED_STEP_M):
            p = line.interpolate(d)
            if not (BOX[0] <= p.x < BOX[2] and BOX[1] <= p.y < BOX[3]):
                continue
            r, c = to_rc(p.x, p.y)
            win = dem[
                max(r - BED_RADIUS_PX, 0) : r + BED_RADIUS_PX + 1,
                max(c - BED_RADIUS_PX, 0) : c + BED_RADIUS_PX + 1,
            ]
            if np.isfinite(win).any():
                xy.append((p.x, p.y))
                bed.append(float(np.nanmin(win)))
    return np.asarray(xy), np.asarray(bed)


def strip_mask(
    dem: NDArray[np.float32],
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    bxy: NDArray[np.float64],
    bed: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Cells at most RIM_ABOVE_BED_M above their nearest bed point (found on a 10 m grid)."""
    tree = shapely.STRtree(np.asarray(shapely.points(bxy)))
    step = 10
    cx, cy = np.meshgrid(gx[::step], gy[::step])
    nearest = tree.query_nearest(shapely.points(cx.ravel(), cy.ravel()), all_matches=False)[1]
    coarse = bed[nearest].reshape(cx.shape)
    fine = np.repeat(np.repeat(coarse, step, axis=0), step, axis=1)[: dem.shape[0], : dem.shape[1]]
    return (dem - fine) <= RIM_ABOVE_BED_M


def edge_run(valid: NDArray[np.bool_], at: int) -> tuple[int, int]:
    """The contiguous run of True in the 1-D ``valid`` that holds index ``at``."""
    if not valid[at]:
        raise ValueError("the river's crossing is outside the domain")
    lo, hi = at, at
    while lo > 0 and valid[lo - 1]:
        lo -= 1
    while hi < valid.size - 1 and valid[hi + 1]:
        hi += 1
    return lo, hi


def bed_slope(
    bxy: NDArray[np.float64], bed: NDArray[np.float64], line: Any, at: tuple[float, float]
) -> float:
    """Bed slope over the SLOPE_REACH_M of ``line`` next to ``at``: a straight fit to its bed points."""
    points = shapely.points(bxy)
    s = shapely.line_locate_point(line, points)
    near = np.abs(s - line.project(shapely.Point(at))) <= SLOPE_REACH_M
    on = (shapely.distance(line, points) < 1.0) & near
    return float(abs(np.polyfit(s[on], bed[on], 1)[0]))


def main() -> int:
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize, shapes
    from rasterio.windows import from_bounds

    parser = argparse.ArgumentParser(description="Build the extended Kłodzko box")
    parser.add_argument(
        "--data", type=Path, default=Path.home() / ".cache/deceris/benchmarks/nysa2024"
    )
    parser.add_argument(
        "--pave-input", type=Path, default=Path.home() / "projects/deceris/pave/input/klodzko"
    )
    parser.add_argument("--pave", type=Path, help="pavé binary: also mesh the box")
    parser.add_argument("--seed", type=int, default=1, help="pavé's jitter seed")
    args = parser.parse_args()
    out = args.data / "derived" / "klodzko-extended"
    out.mkdir(parents=True, exist_ok=True)
    raw = args.data / "raw" / "s3-powodz-2024"

    with rasterio.open(args.pave_input / "klodzko-dem.tif") as src:
        win = from_bounds(*BOX, src.transform)
        dem = src.read(1, window=win).astype(np.float32)
        tr = src.window_transform(win)
        profile = src.profile | {
            "height": dem.shape[0],
            "width": dem.shape[1],
            "transform": tr,
            "nodata": np.nan,
            "dtype": "float32",
            "compress": "deflate",
        }
        if src.nodata is not None:
            dem[dem == src.nodata] = np.nan
    rows, cols = dem.shape
    gx = tr.c + (np.arange(cols) + 0.5) * tr.a
    gy = tr.f + (np.arange(rows) + 0.5) * tr.e
    gyy = np.meshgrid(gx, gy)[1]

    def to_rc(x: float, y: float) -> tuple[int, int]:
        return int((y - tr.f) / tr.e), int((x - tr.c) / tr.a)

    cl = gpd.read_file(args.pave_input / "vectors-xs.gpkg", layer="centerlines").set_index("nazwa")
    lines = {n: cl.loc[n].geometry for n in RIVERS}
    bxy, bed = bed_points(shapely.union_all(list(lines.values())), dem, to_rc)

    import pyarrow.parquet as pq

    wkb = pq.read_table(raw / "klodzko-box_mesh.parquet", columns=["geometry"]).column(0)
    mesh_cells = shapely.from_wkb(wkb.to_pylist())
    app = shapely.union_all(mesh_cells, grid_size=0.01)
    in_app = np.asarray(rasterize([app], out_shape=dem.shape, transform=tr), dtype=bool)
    strip = (gyy >= APP_NORTH) & strip_mask(dem, gx, gy, bxy, bed)
    # Only the part connected to the Nysa's exit: polygonize, keep the piece holding it.
    wet = (strip | (in_app & (gyy < APP_NORTH))) & np.isfinite(dem)
    exit_point = shapely.Point(333855.0, OUTLET_Y - 1.0)
    piece = next(
        shapely.geometry.shape(g)
        for g, v in shapes(wet.astype(np.uint8), mask=wet, transform=tr)
        if v and shapely.geometry.shape(g).contains(exit_point)
    )
    # The strip's edge is a pixel staircase that pavé breaks on (slivers, a hanging node):
    # close and open it by SMOOTH_M, keep the part holding the exit, fill small holes.
    smooth = piece.buffer(SMOOTH_M).buffer(-2 * SMOOTH_M).buffer(SMOOTH_M)
    smooth = next(g for g in getattr(smooth, "geoms", [smooth]) if g.contains(exit_point))
    smooth = shapely.Polygon(
        smooth.exterior, [r for r in smooth.interiors if shapely.Polygon(r).area > MIN_HOLE_M2]
    )
    # The app's part stays as it was; only the strip north of APP_NORTH is smoothed.
    keep = np.asarray(rasterize([smooth], out_shape=dem.shape, transform=tr), dtype=bool)
    keep = np.where(gyy < APP_NORTH, wet & in_app, keep) & np.isfinite(dem)
    masked = np.where(keep, dem, np.nan).astype(np.float32)
    with rasterio.open(out / "mesh.tif", "w", **profile) as dst:
        dst.write(masked, 1)
    print(f"domain {keep.sum() / 1e4:.1f} ha ({in_app.sum() / 1e4:.1f} ha the app box's)")

    # Boundaries: the app's inflow edges and point sources, the Ścinawka in, the Nysa out.
    feats = json.loads((raw / "klodzko-box_boundaries.geojson").read_text(encoding="utf-8"))
    kept = [f for f in feats["features"] if f["properties"]["kind"] in ("Inflow", "PointSource")]
    r_out = to_rc(333855.0, OUTLET_Y - 0.5)[0]
    lo, hi = edge_run(keep[r_out], to_rc(333855.0, OUTLET_Y - 0.5)[1])
    c_sc = to_rc(SCINAWKA_X + 0.5, 292258.0)[1]
    s_lo, s_hi = edge_run(keep[:, c_sc], to_rc(SCINAWKA_X + 0.5, 292258.0)[0])

    def stretch(
        name: str, kind: str, a: tuple[float, float], b: tuple[float, float], extra: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [a, b]},
            "properties": {
                "name": name,
                "kind": kind,
                "line_midpoints": [a, b],
                "tolerance_m": 0.5,
                **extra,
            },
        }

    nysa_slope = bed_slope(bxy, bed, lines["Nysa Kłodzka"], (333855.0, OUTLET_Y))
    sc_slope = bed_slope(bxy, bed, lines["Ścinawka"], (SCINAWKA_X, 292258.0))
    kept.append(
        stretch(
            "outlet",
            "NormalDepth",
            (float(gx[lo]) - 1, OUTLET_Y),
            (float(gx[hi]) + 1, OUTLET_Y),
            {"slope": nysa_slope},
        )
    )
    kept.append(
        stretch(
            "Ścinawka",
            "Inflow",
            (SCINAWKA_X, float(gy[s_hi]) - 1),
            (SCINAWKA_X, float(gy[s_lo]) + 1),
            {"energy_slope": sc_slope, "column": "Ścinawka"},
        )
    )
    (out / "boundaries.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": kept}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"outlet x {gx[lo]:.0f}-{gx[hi]:.0f} slope {nysa_slope:.5f}; Ścinawka y {gy[s_hi]:.0f}-{gy[s_lo]:.0f} slope {sc_slope:.5f}"
    )

    if args.pave:
        vec = args.pave_input / "vectors-xs.gpkg"
        cmd = [
            str(args.pave),
            "--dem",
            str(out / "mesh.tif"),
            "--bbox",
            ",".join(f"{v:.0f}" for v in BOX),
            "--band-centreline",
            f"{vec}#centerlines",
            "--band-corridor",
            f"{vec}#corridors",
            "--breakline",
            f"{vec}#corridors",
            "--cross-section",
            str(args.pave_input / "sections.txt"),
            "--manning-n-codes",
            str(args.pave_input / "n-codes.csv"),
            "--out",
            str(out),
            *PAVE_ARGS.split(),
            "--seed",
            str(args.seed),
        ]
        print(" ".join(cmd), flush=True)
        return subprocess.run(cmd, check=False).returncode  # noqa: S603 - our own pavé binary
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
