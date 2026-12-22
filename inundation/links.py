"""Culvert links: water between two cells that share no edge, through a pipe.

pavé writes one row per link to ``<name>.links.csv`` beside the mesh. This module reads
the rows, resolves each end to a solver cell, and holds the culvert rating in float64.
The resident kernels in ``vulkan/shaders/resident.py`` (``LINK_*_GLSL``) are the same
rating in float32. See ``docs/implementation/35-culvert-links/plan.md``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .tuning import (
    LINK_KE_DEFAULT,
    LINK_MANNING_N_DEFAULT,
    LINK_MIN_COVER_M,
    LINK_ORIFICE_CH,
    LINK_POINT_TOLERANCE_M,
    LINK_WEIR_CB,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable

    from numpy.typing import NDArray

    from .mesh.geometry import MeshGeometry

F64 = np.float64
LINKS_SUFFIX = ".links.csv"
SHAPE_CIRCULAR = 0
SHAPE_BOX = 1
# Static words per link on the device (LINK_WORDS in the shaders): inlet cell, outlet
# cell, their end indices, flags, then eight floats.
LINK_WORDS = 13
_FLAG_BOX = 1
_FLAG_FLAP = 2
_FLOAT32_EPS = float(np.finfo(np.float32).eps)


@dataclass(frozen=True)
class LinkTable:
    """The links a run moves water through, in summation order, on solver cells."""

    link: NDArray[np.int64]
    source_id: NDArray[np.int64]
    cell_in: NDArray[np.int64]
    cell_out: NDArray[np.int64]
    bed_in: NDArray[np.float64]
    bed_out: NDArray[np.float64]
    # Each invert is the higher of the declared one and the cell's bed.
    invert_in: NDArray[np.float64]
    invert_out: NDArray[np.float64]
    shape: NDArray[np.int64]
    # Diameter of a circular barrel, height of a box.
    rise: NDArray[np.float64]
    # Width of a box; the diameter of a circular barrel.
    width: NDArray[np.float64]
    barrels: NDArray[np.float64]
    length: NDArray[np.float64]
    manning_n: NDArray[np.float64]
    ke: NDArray[np.float64]
    flap: NDArray[np.bool_]

    @property
    def n(self) -> int:
        return int(self.link.size)


@dataclass(frozen=True)
class LinkReport:
    """What reading a links file did, for the log."""

    path: str
    rows: int
    run: int
    low_cover: int
    low_cover_run: bool
    default_manning_n: int
    default_ke: int
    bed_inverts: int
    raised_inverts: int

    def summary(self) -> str:
        skipped = (
            f"{self.low_cover} with cover under {LINK_MIN_COVER_M} m run as asked"
            if self.low_cover_run
            else f"{self.low_cover} skipped with cover under {LINK_MIN_COVER_M} m"
        )
        return (
            f"links: {self.rows} rows in {self.path}; {self.run} run, {skipped}; "
            f"manning_n default {LINK_MANNING_N_DEFAULT} in {self.default_manning_n}, "
            f"ke default {LINK_KE_DEFAULT} in {self.default_ke}; of {2 * self.run} inverts "
            f"{self.bed_inverts} are the cell's bed for want of a declared one and "
            f"{self.raised_inverts} were declared below it and raised to it"
        )


def links_sidecar(mesh_path: str | os.PathLike[str]) -> Path:
    """Where pavé writes the links of a mesh: ``<name>.links.csv`` beside it."""
    path = Path(mesh_path)
    return path.with_name(path.stem + LINKS_SUFFIX)


def empty_links() -> LinkTable:
    none_i = np.empty(0, dtype=np.int64)
    none_f = np.empty(0, dtype=F64)
    return LinkTable(
        link=none_i,
        source_id=none_i,
        cell_in=none_i,
        cell_out=none_i,
        bed_in=none_f,
        bed_out=none_f,
        invert_in=none_f,
        invert_out=none_f,
        shape=none_i,
        rise=none_f,
        width=none_f,
        barrels=none_f,
        length=none_f,
        manning_n=none_f,
        ke=none_f,
        flap=np.empty(0, dtype=bool),
    )


# ── The rating ────────────────────────────────────────────────────────────────


def section(
    shape: NDArray[np.int64],
    rise: NDArray[np.float64],
    width: NDArray[np.float64],
    depth: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Flow area, surface width and hydraulic radius of a barrel at a depth up to its rise."""
    y = np.clip(depth, 0.0, rise)
    full = y >= rise
    box_area = width * y
    box_wetted = width + 2.0 * y + np.where(full, width, 0.0)
    theta = 2.0 * np.arccos(np.clip(1.0 - 2.0 * y / rise, -1.0, 1.0))
    circle_area = 0.125 * rise * rise * (theta - np.sin(theta))
    circle_wetted = 0.5 * rise * theta
    box = shape == SHAPE_BOX
    area = np.where(box, box_area, circle_area)
    top = np.where(box, width, rise * np.sin(0.5 * theta))
    wetted = np.where(box, box_wetted, circle_wetted)
    radius = np.where(wetted > 0.0, area / np.where(wetted > 0.0, wetted, 1.0), 0.0)
    return area, top, radius


def rating(
    table: LinkTable,
    level_up: NDArray[np.float64],
    level_dn: NDArray[np.float64],
    invert_up: NDArray[np.float64],
    invert_dn: NDArray[np.float64],
    *,
    g: float,
    dry_tol: float,
) -> NDArray[np.float64]:
    """Discharge [m^3/s] of each link from its upstream end, all barrels, never negative.

    The smaller of inlet control (a weir, then an orifice) and outlet control (entrance
    loss, friction and the velocity head of the barrel). ``level_up >= level_dn``.
    """
    rise, width, shape = table.rise, table.width, table.shape
    crest = np.maximum(invert_up, invert_dn)
    head = level_up - crest
    wet = head > dry_tol
    head = np.where(wet, head, 1.0)

    # Outlet control, on the section that flows.
    tail_depth = np.maximum(level_dn - invert_dn, 0.0)
    barrel_depth = np.minimum(rise, np.maximum(head, tail_depth))
    tail = np.maximum(level_dn, invert_dn + 0.5 * barrel_depth)
    drop = np.where(wet, level_up - tail, 0.0)
    area, _, radius = section(shape, rise, width, barrel_depth)
    friction = 2.0 * g * table.manning_n**2 * table.length
    ok = (radius > 0.0) & (drop > 0.0)
    loss = 1.0 + table.ke + friction / np.where(ok, radius, 1.0) ** (4.0 / 3.0)
    q_outlet = np.where(ok, area * np.sqrt(2.0 * g * np.maximum(drop, 0.0) / loss), 0.0)

    # Inlet control: critical flow at the entrance, then a drowned orifice.
    full_area, _, _ = section(shape, rise, width, rise)
    over = np.maximum(head - LINK_ORIFICE_CH * rise, 0.0)
    orifice = LINK_ORIFICE_CH * full_area * np.sqrt(2.0 * g * over)
    critical = 2.0 * head / 3.0
    open_top = critical < rise
    area_c, top_c, _ = section(shape, rise, width, np.where(open_top, critical, 0.5 * rise))
    weir_ok = open_top & (top_c > 0.0)
    weir = np.where(
        weir_ok,
        LINK_WEIR_CB * np.sqrt(g * area_c**3 / np.where(weir_ok, top_c, 1.0)),
        np.inf,
    )
    q_inlet = np.where(head <= rise, weir, np.minimum(weir, orifice))
    q_inlet = np.where(np.isfinite(q_inlet), q_inlet, orifice)

    return np.where(wet, table.barrels * np.minimum(q_inlet, q_outlet), 0.0)


def link_flow(
    table: LinkTable,
    depth_in: NDArray[np.float64],
    depth_out: NDArray[np.float64],
    *,
    g: float,
    dry_tol: float,
) -> NDArray[np.float64]:
    """Signed discharge of each link, inlet to outlet positive, from its two end depths."""
    level_in = table.bed_in + depth_in
    level_out = table.bed_out + depth_out
    forward = level_in >= level_out
    q = rating(
        table,
        np.where(forward, level_in, level_out),
        np.where(forward, level_out, level_in),
        np.where(forward, table.invert_in, table.invert_out),
        np.where(forward, table.invert_out, table.invert_in),
        g=g,
        dry_tol=dry_tol,
    )
    q = np.where(table.flap & ~forward, 0.0, q)
    return np.where(forward, q, -q)


# ── End cells ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LinkEnds:
    """The cells that hold a link end, each with its links in summation order.

    ``entries[ptr[e]:ptr[e + 1]]`` are ``2 * k + side`` for end cell ``cells[e]``: link
    ``k``, ``side`` 0 where the cell is the link's inlet and 1 where it is its outlet.
    """

    cells: NDArray[np.int64]
    ptr: NDArray[np.int64]
    entries: NDArray[np.int64]
    end_in: NDArray[np.int64]
    end_out: NDArray[np.int64]


def link_ends(table: LinkTable) -> LinkEnds:
    both = np.concatenate([table.cell_in, table.cell_out])
    cells: NDArray[np.int64] = np.unique(both)
    inverse = np.searchsorted(cells, both).astype(np.int64)
    end_in, end_out = inverse[: table.n], inverse[table.n :]
    owner = np.r_[end_in, end_out]
    entry = np.r_[2 * np.arange(table.n), 2 * np.arange(table.n) + 1]
    # Stable on the entry, which rises with the link number.
    order = np.lexsort((entry, owner))
    ptr = np.r_[0, np.cumsum(np.bincount(owner, minlength=cells.size))]
    return LinkEnds(cells, ptr.astype(np.int64), entry[order], end_in, end_out)


def link_words(table: LinkTable, ends: LinkEnds, *, g: float) -> NDArray[np.uint32]:
    """Each link's static words for the kernels. Heights are relative to the inlet's bed."""
    words = np.zeros((table.n, LINK_WORDS), dtype=np.uint32)
    words[:, 0] = table.cell_in
    words[:, 1] = table.cell_out
    words[:, 2] = ends.end_in
    words[:, 3] = ends.end_out
    words[:, 4] = np.where(table.shape == SHAPE_BOX, _FLAG_BOX, 0) | np.where(
        table.flap, _FLAG_FLAP, 0
    )
    floats = np.column_stack(
        [
            table.invert_in - table.bed_in,
            table.invert_out - table.bed_in,
            table.bed_out - table.bed_in,
            table.rise,
            table.width,
            table.barrels,
            1.0 + table.ke,
            2.0 * g * table.manning_n**2 * table.length,
        ]
    ).astype(np.float32)
    words[:, 5:] = floats.view(np.uint32)
    return words.ravel()


# ── Reading ───────────────────────────────────────────────────────────────────


def _outside_by(point: NDArray[np.float64], polygon: NDArray[np.float64]) -> float:
    """How far a point lies outside a polygon [m]; zero inside it."""
    x, y = float(point[0]), float(point[1])
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    crossing = (a[:, 1] > y) != (b[:, 1] > y)
    rise = np.where(crossing, b[:, 1] - a[:, 1], 1.0)
    at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / rise
    if int(np.count_nonzero(crossing & (x < at))) % 2 == 1:
        return 0.0
    edge = b - a
    length2 = np.maximum((edge * edge).sum(axis=1), 1e-300)
    along = np.clip(((point - a) * edge).sum(axis=1) / length2, 0.0, 1.0)
    nearest = a + along[:, None] * edge
    return float(np.hypot(nearest[:, 0] - x, nearest[:, 1] - y).min())


class CellLookup:
    """Solver cells by the mesh file's ``id`` column, by a point inside them, or both.

    ``cell_ids`` is the ``id`` column in file row order and ``perm`` the file row of each
    solver cell. A function in place of ``cell_ids`` is called on the first lookup by id,
    so a file that names cells by point alone needs no ids. Shared by the readers of files
    that name cells: links and the drainage network.
    """

    def __init__(
        self,
        cell_ids: NDArray[np.int64] | Callable[[], NDArray[np.int64]],
        perm: NDArray[np.int32],
        geom: MeshGeometry,
        what: str,
    ) -> None:
        if perm.size != geom.N:
            raise ValueError(
                f"the cell order has {perm.size} rows for {geom.N} cells, so {what} cannot be "
                "resolved"
            )
        self._what = what
        self._load_ids = cell_ids if callable(cell_ids) else None
        # The ids in rising order and the file row of each; None until they are loaded.
        self._ids: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None
        if not callable(cell_ids):
            self._ids = self._sorted(cell_ids, geom.N)
        self._solver_of_row = np.empty(geom.N, dtype=np.int64)
        self._solver_of_row[perm] = np.arange(geom.N)
        self._geom = geom
        self._origin = np.asarray(geom.origin, dtype=F64)
        extent = float(np.abs(geom.cell_bbox).max(initial=1.0))
        self.tolerance = LINK_POINT_TOLERANCE_M + 4.0 * _FLOAT32_EPS * extent
        # Built on the first lookup by point: cells by the left edge of their box.
        self._x_order: NDArray[np.int64] | None = None
        self._x_sorted: NDArray[np.float64] = np.empty(0, dtype=F64)
        self._widest = 0.0

    def _sorted(
        self, cell_ids: NDArray[np.int64], n: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        if cell_ids.size != n:
            raise ValueError(
                f"the mesh has {cell_ids.size} ids for {n} cells, so {self._what} cannot be "
                "resolved"
            )
        rows = np.argsort(cell_ids, kind="stable")
        ids = cell_ids[rows]
        if np.any(ids[1:] == ids[:-1]):
            raise ValueError(
                f"the mesh's id column repeats a value, so {self._what} cannot be resolved"
            )
        return ids, rows

    def outside_by(self, cell: int, x: float, y: float) -> float:
        """How far a world point lies outside a solver cell [m]; zero inside it."""
        geom = self._geom
        start, end = int(geom.cell_vertex_ptr[cell]), int(geom.cell_vertex_ptr[cell + 1])
        polygon = np.asarray(geom.cell_vertices[start:end], dtype=F64)
        return _outside_by(np.array([x, y]) - self._origin, polygon)

    def by_id(self, cell_id: float) -> int:
        if self._ids is None:
            if self._load_ids is None:
                raise RuntimeError("no ids and nothing to load them with")
            self._ids = self._sorted(self._load_ids(), self._geom.N)
        ids, rows = self._ids
        at = int(np.searchsorted(ids, int(cell_id)))
        if at >= ids.size or int(ids[at]) != int(cell_id):
            raise ValueError(f"id {int(cell_id)} is not in the mesh's id column")
        return int(self._solver_of_row[rows[at]])

    def by_point(self, x: float, y: float) -> int:
        """The cell a world point lies in, within the tolerance; the lowest cell on a tie."""
        if self._x_order is None:
            box = self._geom.cell_bbox.astype(F64)
            self._x_order = np.argsort(box[:, 0], kind="stable")
            self._x_sorted = box[self._x_order, 0]
            self._widest = float((box[:, 1] - box[:, 0]).max(initial=0.0))
        px, py = x - float(self._origin[0]), y - float(self._origin[1])
        tol = self.tolerance
        lo = int(np.searchsorted(self._x_sorted, px - self._widest - tol, side="left"))
        hi = int(np.searchsorted(self._x_sorted, px + tol, side="right"))
        near = self._x_order[lo:hi]
        box = self._geom.cell_bbox[near].astype(F64)
        hit = (
            (box[:, 0] - tol <= px)
            & (px <= box[:, 1] + tol)
            & (box[:, 2] - tol <= py)
            & (py <= box[:, 3] + tol)
        )
        for cell in np.sort(near[hit]):
            if self.outside_by(int(cell), x, y) <= tol:
                return int(cell)
        raise ValueError(f"point ({x}, {y}) is in no cell of the mesh")

    def cell(self, cell_id: float | None, x: float | None, y: float | None) -> int:
        """By id when there is one, checked against the point when there is one too."""
        if cell_id is None:
            if x is None or y is None:
                raise ValueError("no id and no point")
            return self.by_point(x, y)
        cell = self.by_id(cell_id)
        if x is not None and y is not None:
            outside = self.outside_by(cell, x, y)
            if outside > self.tolerance:
                raise ValueError(
                    f"point ({x}, {y}) lies {outside:.3f} m outside cell id {int(cell_id)}"
                )
        return cell


def row_number(row: dict[str, str], column: str) -> float | None:
    """A row's number in ``column``, ``None`` when empty; ``ValueError`` when not a finite one."""
    text = (row.get(column) or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{column} is not a number: {text!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"{column} is not finite: {text!r}")
    return value


def read_link_rows(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """The rows of a links file, by column name. A file with no rows is no links."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_links(
    path: str | os.PathLike[str],
    cell_ids: NDArray[np.int64],
    perm: NDArray[np.int32],
    geom: MeshGeometry,
    *,
    run_low_cover: bool = False,
) -> tuple[LinkTable, LinkReport]:
    """Read a links file onto the solver's cells.

    ``cell_ids`` is the mesh file's ``id`` column in file row order and ``perm`` the
    file row of each solver cell. Raises ``ValueError`` naming the link for a row that
    cannot be run; rows with low cover are skipped unless ``run_low_cover``.
    """
    rows = read_link_rows(path)
    lookup = CellLookup(cell_ids, perm, geom, "links")

    def cell_of(row: dict[str, str], side: str) -> int:
        cell_id = row_number(row, f"{side}_id")
        x, y = row_number(row, f"{side}_x"), row_number(row, f"{side}_y")
        if cell_id is None or x is None or y is None:
            raise ValueError(f"{side} has no id or no point")
        try:
            return lookup.cell(cell_id, x, y)
        except ValueError as exc:
            raise ValueError(
                f"{side}_{exc}" if str(exc).startswith("id ") else f"{side} {exc}"
            ) from exc

    kept: list[dict[str, float]] = []
    low_cover = default_n = default_ke = bed_inverts = raised = 0
    last_link = -1
    for row in rows:
        name = f"link {row.get('link', '?')} (source_id {row.get('source_id', '?')})"
        try:
            link = row_number(row, "link")
            if link is None or int(link) <= last_link:
                raise ValueError("link numbers must rise down the file: they are the sum order")
            last_link = int(link)
            kind = (row.get("kind") or "").strip()
            if kind != "culvert":
                raise ValueError(f"kind {kind!r} is not supported, only 'culvert'")
            cell_in, cell_out = cell_of(row, "inlet"), cell_of(row, "outlet")
            if cell_in == cell_out:
                raise ValueError("both ends are in one cell")
            cover = row_number(row, "cover_m")
            if cover is not None and cover < LINK_MIN_COVER_M:
                low_cover += 1
                if not run_low_cover:
                    continue
            diameter = row_number(row, "diameter_m")
            width, height = row_number(row, "width_m"), row_number(row, "height_m")
            shape_name = (row.get("shape") or "").strip()
            if shape_name not in ("", "circular", "box"):
                raise ValueError(f"shape {shape_name!r} is not 'circular' or 'box'")
            if shape_name != "box" and diameter is not None:
                shape, rise, span = SHAPE_CIRCULAR, diameter, diameter
            elif shape_name != "circular" and width is not None and height is not None:
                shape, rise, span = SHAPE_BOX, height, width
            else:
                raise ValueError(
                    "no size: a circular link needs diameter_m, a box width_m and height_m"
                )
            barrels = row_number(row, "barrels")
            barrels = 1.0 if barrels is None else barrels
            length = row_number(row, "length_m")
            if length is None:
                raise ValueError("no length_m")
            manning_n, ke = row_number(row, "manning_n"), row_number(row, "ke")
            default_n += manning_n is None
            default_ke += ke is None
            manning_n = LINK_MANNING_N_DEFAULT if manning_n is None else manning_n
            ke = LINK_KE_DEFAULT if ke is None else ke
            if min(rise, span, barrels, length, manning_n) <= 0.0 or ke < 0.0:
                raise ValueError(
                    "sizes, barrels, length_m and manning_n must be positive and ke not negative"
                )
            if barrels != int(barrels):
                raise ValueError(f"barrels must be a whole number, got {barrels}")
            inverts: list[float] = []
            for side, cell in (("in", cell_in), ("out", cell_out)):
                bed = float(geom.zb[cell])
                declared = row_number(row, f"invert_{side}")
                bed_inverts += declared is None
                raised += declared is not None and declared < bed
                inverts.append(bed if declared is None else max(declared, bed))
            source_id = row_number(row, "source_id")
            kept.append(
                {
                    "link": link,
                    "source_id": -1.0 if source_id is None else source_id,
                    "cell_in": cell_in,
                    "cell_out": cell_out,
                    "bed_in": float(geom.zb[cell_in]),
                    "bed_out": float(geom.zb[cell_out]),
                    "invert_in": inverts[0],
                    "invert_out": inverts[1],
                    "shape": shape,
                    "rise": rise,
                    "width": span,
                    "barrels": barrels,
                    "length": length,
                    "manning_n": manning_n,
                    "ke": ke,
                    "flap": float((row.get("flap") or "").strip() == "1"),
                }
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {name}: {exc}") from exc

    def ints(key: str) -> NDArray[np.int64]:
        return np.array([row[key] for row in kept], dtype=np.int64)

    def floats(key: str) -> NDArray[np.float64]:
        return np.array([row[key] for row in kept], dtype=F64)

    table = LinkTable(
        link=ints("link"),
        source_id=ints("source_id"),
        cell_in=ints("cell_in"),
        cell_out=ints("cell_out"),
        bed_in=floats("bed_in"),
        bed_out=floats("bed_out"),
        invert_in=floats("invert_in"),
        invert_out=floats("invert_out"),
        shape=ints("shape"),
        rise=floats("rise"),
        width=floats("width"),
        barrels=floats("barrels"),
        length=floats("length"),
        manning_n=floats("manning_n"),
        ke=floats("ke"),
        flap=floats("flap") > 0.5,
    )
    report = LinkReport(
        path=str(path),
        rows=len(rows),
        run=table.n,
        low_cover=low_cover,
        low_cover_run=run_low_cover,
        default_manning_n=default_n,
        default_ke=default_ke,
        bed_inverts=bed_inverts,
        raised_inverts=raised,
    )
    return table, report


__all__ = [
    "LINKS_SUFFIX",
    "LINK_WORDS",
    "SHAPE_BOX",
    "SHAPE_CIRCULAR",
    "CellLookup",
    "LinkEnds",
    "LinkReport",
    "LinkTable",
    "empty_links",
    "link_ends",
    "link_flow",
    "link_words",
    "links_sidecar",
    "rating",
    "read_link_rows",
    "read_links",
    "row_number",
    "section",
]
