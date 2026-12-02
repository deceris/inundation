# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Meshes and links files for the culvert-link tests.

A mesh here is a few separate rectangular basins of square cells, with walls all round
each, so water passes from one basin to another only through a link. The ``id`` column
is shuffled, as a pavé mesh built from a session prior has it: a reader that took the
row for the id would resolve the wrong cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

X0, Y0 = 368_000.0, 5_673_000.0

COLUMNS = (
    "link,kind,source_id,inlet_id,inlet_key,inlet_x,inlet_y,inlet_z_mean,inlet_z_min,"
    "inlet_area_m2,inlet_snap_m,outlet_id,outlet_key,outlet_x,outlet_y,outlet_z_mean,"
    "outlet_z_min,outlet_area_m2,outlet_snap_m,invert_in,invert_out,length_m,cover_m,shape,"
    "diameter_m,width_m,height_m,barrels,manning_n,ke,flap,node,under_building"
).split(",")


@dataclass(frozen=True)
class Basin:
    """``nx`` by ``ny`` square cells of side ``dx`` from ``(x, y)``, at one bed level."""

    x: float
    y: float
    nx: int
    ny: int
    dx: float
    bed: float


@dataclass(frozen=True)
class Mesh:
    path: Path
    ids: NDArray[np.int64]
    centre: NDArray[np.float64]
    basin: NDArray[np.int64]
    area: NDArray[np.float64]
    bed: NDArray[np.float64]


def write_mesh(
    path: Path,
    basins: list[Basin],
    *,
    seed: int = 7,
    columns: Mapping[str, Any] | None = None,
) -> Mesh:
    """Write the basins as one mesh file; ``columns`` adds per-cell columns in file order."""
    cells, centre, basin, area, bed = [], [], [], [], []
    for k, b in enumerate(basins):
        for j in range(b.ny):
            for i in range(b.nx):
                x, y = X0 + b.x + i * b.dx, Y0 + b.y + j * b.dx
                cells.append(shapely.box(x, y, x + b.dx, y + b.dx))
                centre.append((x + 0.5 * b.dx, y + 0.5 * b.dx))
                basin.append(k)
                area.append(b.dx * b.dx)
                bed.append(b.bed)
    ids = np.random.default_rng(seed).permutation(len(cells)).astype(np.int64) + 1000
    table = pa.table(
        {
            "id": pa.array(ids, pa.int32()),
            "z_mean": pa.array(bed, pa.float64()),
            "geometry": pa.array([bytes(shapely.to_wkb(cell)) for cell in cells], pa.binary()),
            **(columns or {}),
        }
    )
    pq.write_table(table, path)
    return Mesh(path, ids, np.array(centre), np.array(basin), np.array(area), np.array(bed))


def first_row(mesh: Mesh, basin: int, offset: int = 0) -> int:
    """File row of the ``offset``-th cell of a basin."""
    return int(np.flatnonzero(mesh.basin == basin)[offset])


def link_row(mesh: Mesh, link: int, inlet: int, outlet: int, **fields: object) -> dict[str, object]:
    """One links-file row between two file rows, a 0.5 m pipe unless ``fields`` say otherwise."""
    row: dict[str, object] = dict.fromkeys(COLUMNS, "")
    row.update(
        link=link,
        kind="culvert",
        source_id=link + 1,
        inlet_id=int(mesh.ids[inlet]),
        inlet_x=f"{mesh.centre[inlet, 0]:.3f}",
        inlet_y=f"{mesh.centre[inlet, 1]:.3f}",
        inlet_z_mean=f"{mesh.bed[inlet]:.3f}",
        outlet_id=int(mesh.ids[outlet]),
        outlet_x=f"{mesh.centre[outlet, 0]:.3f}",
        outlet_y=f"{mesh.centre[outlet, 1]:.3f}",
        outlet_z_mean=f"{mesh.bed[outlet]:.3f}",
        length_m=20.0,
        cover_m=2.0,
        shape="circular",
        diameter_m=0.5,
        barrels=1,
        flap=0,
        under_building=0,
    )
    row.update(fields)
    return row


def write_links(
    path: Path, rows: list[dict[str, object]], columns: list[str] | None = None
) -> Path:
    names = COLUMNS if columns is None else columns
    lines = [",".join(names)]
    lines += [",".join(str(row.get(name, "")) for name in names) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def depth_by_basin(mesh: Mesh, depths: list[float]) -> NDArray[np.float32]:
    """Initial depth per file row: one value per basin."""
    return np.asarray(depths, dtype=np.float32)[mesh.basin]
