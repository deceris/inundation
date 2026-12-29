"""Malpasset dam break (2 December 1959): a field case against measurements and published models.

The arch dam on the Reyran above Fréjus failed suddenly at its first filling. The wave
crossed 12 km of dry valley and plain to the sea in about 21 minutes. The case is the
standard field validation for shallow-water codes (Hervouet and Petitjean 1999; Goutal
1999; Valiani, Caleffi and Zanni 2002; George 2011). Three kinds of measurement exist:

- the shutdown times of three electric transformers (A, B, C) that the wave destroyed;
- 17 high-water marks surveyed by the Fréjus police (P1 to P17), at the flood's edges;
- maximum levels and arrival times at gauges S6 to S14 of the EDF/LNH 1:400 physical
  model of 1964, given at prototype scale.

Terrain: the openTELEMAC example mesh ``geo_malpasset-small.slf`` (GPL-3.0, fetched by
``just benchmark-data malpasset``, not in git). Its 13 541 nodes are the LNH
digitisation of the 1931 IGN 1:20 000 map; its 26 000 triangles are the TIN this module
interpolates linearly to a regular grid (``SUBSAMPLES`` by ``SUBSAMPLES`` points per cell,
averaged). A cell is part of the model when its centre lies inside the TIN; outside is a
wall, as TELEMAC's closed boundary. Setup as the TELEMAC example and the papers:
instantaneous total breach along the dam line (4701.18, 4143.41)-(4655.55, 4392.10),
reservoir level 100 m upstream of it (except the 200 m circle around (4500, 5350), which
is not reservoir), sea at 0 m (every cell below 0 m starts at level 0), valley dry,
no inflow, closed boundary, Manning n = 1/K for Strickler K 30 (TELEMAC, most papers)
and 40 (the top of the 30-40 range the physical model gave), 4000 s.

Measured and published values are in ``benchmark_assets/malpasset/published.csv`` with
their table and page; the bands in ``bands.csv`` are the envelope of the published
depth-averaged models with one uncalibrated roughness (see the CSV header), with the
measurement as the reference.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.

- Every run: volume balance in the closed domain within 1e-5, depth finite and not
  negative, and bit-identical repeat runs when more than one was made.
- The 20 m run at Strickler 30, the setup of TELEMAC and the papers:
  - arrival at the transformers A, B and C and the travel times B-A and C-A inside the
    envelope of the published models;
  - the root-mean-square error of the peak level over the police marks, and over the
    gauges, no larger than the worst published model's;
  - arrival at each gauge no further from the measured one than the worse of the two
    published runs, plus the 1 s between samples. Seven of the nine fail: one roughness
    cannot fit the field and the physical model (results.md of effort 69, section 5).

Shown as context, each with its reason in the code: the peak level at a single mark or
gauge, and every comparison of the 10 m run and of the Strickler 40 run.

Every run records the depth at every cell each ``OUTPUT_INTERVAL_S``: the maximum level
and the arrival time (first sample deeper than ``ARRIVAL_DEPTH_M``) are taken from those
samples, so peaks between samples are missed and arrivals are late by up to one interval.

Run::

    python -m inundation.bench.malpasset            # 20 m and 10 m, K 30 and 40
    python -m inundation.bench.malpasset --dx 20 --strickler 30 --repeats 1
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inundation.bench.common import (
    BAND_COLUMNS,
    Band,
    CheckItem,
    Explanation,
    add_flux_argument,
    band_check,
    band_context,
    band_rows,
    band_value,
    check_near,
    checks_summary,
    error_band,
    format_band_rows,
    format_checks,
    hash_array,
    health_checks,
    hillshade,
    load_bands,
    order_suffix,
    parse_schemes,
    resample_snapshots_uniform,
    save_raster_depth_gif,
    water_colormap,
    write_mesh_parquet,
)
from inundation.bench.external_data import MissingDataError, require
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from numpy.typing import NDArray

DATASET = "malpasset"
MESH_FILENAME = "geo_malpasset-small.slf"
ASSET_DIR = Path(__file__).resolve().parents[2] / "benchmark_assets" / "malpasset"
PUBLISHED_PATH = ASSET_DIR / "published.csv"
BANDS_PATH = ASSET_DIR / "bands.csv"

# Dam line and initial condition, from the TELEMAC example's user_condin_h.f90.
DAM_LINE = ((4701.183, 4143.407), (4655.553, 4392.104))
RESERVOIR_LEVEL_M = 100.0
SEA_LEVEL_M = 0.0
NOT_RESERVOIR_CENTRE = (4500.0, 5350.0)
NOT_RESERVOIR_RADIUS_M = 200.0

DX_DEFAULT_M = (20.0, 10.0)
STRICKLER_DEFAULT = (30.0, 40.0)
SUBSAMPLES = 4
T_END_S = 4000.0
# Samples of the whole depth field; the phases bound how many are held at once.
OUTPUT_INTERVAL_S = 1.0
PHASE_S = 50.0
DT_MAX_S = 1.0
ARRIVAL_DEPTH_M = 0.01
# A peak is read only where the water was at least this deep; a dry mark takes the
# highest wet neighbour (one cell around) instead, flagged in the row.
PEAK_WET_DEPTH_M = 0.01

GATE_VOLUME_REL = 1e-5
BENCHMARK = "malpasset"
# The setup judged against the measurements and the published models: TELEMAC's and the
# papers'. The other grid and the other roughness are sensitivity runs.
JUDGED_DX_M = 20.0
JUDGED_STRICKLER = 30.0

# --gif: the first run of the first case keeps a copy of the depth every GIF_SAMPLE_S up
# to GIF_T_END_S (the wave is at the sea by about 1300 s); the animation resamples them
# to GIF_FRAMES. Copies only: the solver and its outputs are the same with or without.
GIF_SAMPLE_S = 10.0
GIF_T_END_S = 2400.0
GIF_FRAMES = 160
GIF_VMAX_M = 20.0
CONTOUR_STEP_M = 25.0


# ── Terrain ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tin:
    """A triangulated surface: node coordinates, bottom and 0-based triangles."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    triangles: NDArray[np.int64]  # (n, 3)


def _records(data: bytes) -> Iterator[bytes]:
    pos = 0
    while pos + 4 <= len(data):
        (size,) = struct.unpack(">i", data[pos : pos + 4])
        yield data[pos + 4 : pos + 4 + size]
        pos += size + 8


def read_selafin(path: Path, variable: str = "BOTTOM") -> Tin:
    """The mesh and one variable (first record) of a big-endian Selafin file."""
    records = _records(path.read_bytes())
    next(records)  # title
    nbv1, nbv2 = struct.unpack(">2i", next(records))
    names = [next(records).decode("latin-1")[:16].strip() for _ in range(nbv1 + nbv2)]
    iparam = struct.unpack(">10i", next(records))
    if iparam[9] == 1:
        next(records)  # date
    nelem, npoin, ndp, _ = struct.unpack(">4i", next(records))
    if ndp != 3:
        raise ValueError(f"{path.name}: {ndp} nodes per element, expected triangles")
    ikle = np.frombuffer(next(records), dtype=">i4").astype(np.int64).reshape(nelem, ndp) - 1
    next(records)  # ipobo
    raw_x = next(records)
    dtype = ">f4" if len(raw_x) == 4 * npoin else ">f8"
    x = np.frombuffer(raw_x, dtype=dtype).astype(np.float64)
    y = np.frombuffer(next(records), dtype=dtype).astype(np.float64)
    if variable not in names:
        raise ValueError(f"{path.name}: no {variable} among {names}")
    next(records)  # time of the first record
    values: NDArray[np.float64] | None = None
    for name in names:
        data = np.frombuffer(next(records), dtype=dtype).astype(np.float64)
        if name == variable:
            values = data
    if values is None or values.shape != (npoin,):
        raise ValueError(f"{path.name}: {variable} has no {npoin} values")
    return Tin(x, y, values, ikle)


def rasterise_tin(
    tin: Tin, x0: float, y0: float, nx: int, ny: int, step: float
) -> NDArray[np.float64]:
    """Linear interpolation of the TIN at points ``x0 + (i + 0.5) step``; NaN outside it.

    Returns ``(ny, nx)``. A point on a shared edge takes the value of the last triangle
    listed, which is the same value.
    """
    out = np.full((ny, nx), np.nan)
    tri = tin.triangles
    xa, ya = tin.x[tri], tin.y[tri]
    i_lo = np.clip(np.ceil((xa.min(axis=1) - x0) / step - 0.5), 0, nx).astype(np.int64)
    i_hi = np.clip(np.floor((xa.max(axis=1) - x0) / step - 0.5), -1, nx - 1).astype(np.int64)
    j_lo = np.clip(np.ceil((ya.min(axis=1) - y0) / step - 0.5), 0, ny).astype(np.int64)
    j_hi = np.clip(np.floor((ya.max(axis=1) - y0) / step - 0.5), -1, ny - 1).astype(np.int64)
    for k in range(tri.shape[0]):
        if i_hi[k] < i_lo[k] or j_hi[k] < j_lo[k]:
            continue
        ii = np.arange(i_lo[k], i_hi[k] + 1)
        jj = np.arange(j_lo[k], j_hi[k] + 1)
        px = x0 + (ii[None, :] + 0.5) * step
        py = y0 + (jj[:, None] + 0.5) * step
        (x1, x2, x3), (y1, y2, y3) = xa[k], ya[k]
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if det == 0.0:
            continue
        l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / det
        l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / det
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-12) & (l2 >= -1e-12) & (l3 >= -1e-12)
        if not inside.any():
            continue
        z1, z2, z3 = tin.z[tri[k]]
        value = l1 * z1 + l2 * z2 + l3 * z3
        block = out[j_lo[k] : j_hi[k] + 1, i_lo[k] : i_hi[k] + 1]
        block[inside] = value[inside]
    return out


@dataclass(frozen=True)
class Grid:
    """The model grid: bed per cell, NaN outside the TIN, row-major from the south-west."""

    x0: float
    y0: float
    dx: float
    bed: NDArray[np.float64]  # (ny, nx)

    @property
    def ny(self) -> int:
        return int(self.bed.shape[0])

    @property
    def nx(self) -> int:
        return int(self.bed.shape[1])

    @property
    def active(self) -> NDArray[np.bool_]:
        return np.isfinite(self.bed)

    def centres(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.dx
        cx, cy = np.meshgrid(xs, ys, indexing="xy")
        return cx, cy

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """(row, column) of the cell holding a point; raises outside the grid."""
        i = int(np.floor((x - self.x0) / self.dx))
        j = int(np.floor((y - self.y0) / self.dx))
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise ValueError(f"({x}, {y}) is outside the grid")
        return j, i


def build_grid(tin: Tin, dx: float, subsamples: int = SUBSAMPLES) -> Grid:
    """The TIN on a ``dx`` grid aligned to whole metres: cell mean of sub-samples.

    A cell is active when its centre is inside the TIN; its bed is the mean of its
    sub-samples that are inside (the centre one at least).
    """
    x0 = float(np.floor(tin.x.min() / dx) * dx)
    y0 = float(np.floor(tin.y.min() / dx) * dx)
    nx = int(np.ceil((tin.x.max() - x0) / dx))
    ny = int(np.ceil((tin.y.max() - y0) / dx))
    centre = rasterise_tin(tin, x0, y0, nx, ny, dx)
    fine = rasterise_tin(tin, x0, y0, nx * subsamples, ny * subsamples, dx / subsamples)
    blocks = fine.reshape(ny, subsamples, nx, subsamples)
    inside = np.isfinite(blocks)
    total = np.where(inside, blocks, 0.0).sum(axis=(1, 3))
    count = inside.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    bed = np.where(np.isfinite(centre) & (count > 0), mean, np.nan)
    return Grid(x0, y0, dx, bed)


def dam_side(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """TELEMAC's ``distan``: signed distance from the dam line, positive upstream."""
    (x1, y1), (x2, y2) = DAM_LINE
    a1, b1, c1 = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    return (a1 * x + b1 * y + c1) / np.hypot(a1, b1)


def initial_depth(grid: Grid) -> NDArray[np.float64]:
    """Reservoir at 100 m upstream of the dam line, the sea at 0 m, the rest dry."""
    cx, cy = grid.centres()
    level = np.full(grid.bed.shape, SEA_LEVEL_M)
    reservoir = dam_side(cx, cy) > 0.001
    reservoir &= np.hypot(cx - NOT_RESERVOIR_CENTRE[0], cy - NOT_RESERVOIR_CENTRE[1]) >= (
        NOT_RESERVOIR_RADIUS_M
    )
    level[reservoir] = RESERVOIR_LEVEL_M
    depth = np.maximum(level - grid.bed, 0.0)
    return np.where(grid.active, depth, 0.0)


def grid_mesh(grid: Grid) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.int64]]:
    """Vertices (local coordinates, origin at the grid's corner), quads, flat cell index."""
    xs = np.arange(grid.nx + 1) * grid.dx
    ys = np.arange(grid.ny + 1) * grid.dx
    xv, yv = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([xv.ravel(), yv.ravel()]).astype(np.float32)
    flat = np.flatnonzero(grid.active.ravel())
    j, i = np.divmod(flat, grid.nx)
    base = j * (grid.nx + 1) + i
    quads = np.column_stack([base, base + 1, base + grid.nx + 2, base + grid.nx + 1])
    return verts, quads.astype(np.int32), flat


# ── Published values and bands ──────────────────────────────────────────────


@dataclass(frozen=True)
class Published:
    point: str
    kind: str
    x: float
    y: float
    quantity: str
    source: str
    value: float
    citation: str
    envelope: bool


def load_published(path: Path = PUBLISHED_PATH) -> list[Published]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    return [
        Published(
            row["point"],
            row["kind"],
            float(row["x_m"]) if row["x_m"] else float("nan"),
            float(row["y_m"]) if row["y_m"] else float("nan"),
            row["quantity"],
            row["source"],
            float(row["value"]),
            row["citation"],
            row["envelope"] == "1",
        )
        for row in csv.DictReader(lines)
    ]


def points_of(published: Sequence[Published]) -> dict[str, tuple[str, float, float]]:
    """Every located point once: name to (kind, x, y), in file order."""
    points: dict[str, tuple[str, float, float]] = {}
    for row in published:
        if np.isfinite(row.x) and row.point not in points:
            points[row.point] = (row.kind, row.x, row.y)
    return points


def envelope(published: Sequence[Published], point: str, quantity: str) -> tuple[float, float]:
    values = [r.value for r in published if (r.point, r.quantity) == (point, quantity)]
    inside = [
        r.value for r in published if (r.point, r.quantity) == (point, quantity) and r.envelope
    ]
    if not values or len(inside) < 2:
        raise ValueError(f"{point} {quantity}: fewer than two published models in the envelope")
    return min(inside), max(inside)


def measured(published: Sequence[Published], point: str, quantity: str) -> float:
    for row in published:
        if (row.point, row.quantity, row.source) == (point, quantity, "measured"):
            return row.value
    raise KeyError(f"{point} {quantity}: no measured value")


BAND_QUANTITIES = (
    ("gauge", "peak_level_m"),
    ("gauge", "arrival_s"),
    ("police", "peak_level_m"),
    ("transformer", "arrival_s"),
    ("transformer", "interval_s"),
)
_NAN = float("nan")
# The arrival rule as a band: first sample ARRIVAL_DEPTH_M above the dry bed.
ARRIVAL = Band("", "arrival_s", _NAN, _NAN, 0.0, 0.0, 0.0, ARRIVAL_DEPTH_M, _NAN, _NAN, "", "", "")


def make_bands(published: Sequence[Published]) -> list[Band]:
    """The report-only bands: envelope of the published models, measured as reference."""
    bands: list[Band] = []
    for kind, quantity in BAND_QUANTITIES:
        names = dict.fromkeys(
            r.point for r in published if (r.kind, r.quantity) == (kind, quantity)
        )
        for name in names:
            low, high = envelope(published, name, quantity)
            sources = sorted(
                {
                    r.source
                    for r in published
                    if (r.point, r.quantity) == (name, quantity) and r.envelope
                }
            )
            peak = quantity == "peak_level_m"
            bands.append(
                Band(
                    name,
                    quantity,
                    _NAN,
                    _NAN,
                    low,
                    high,
                    0.0,
                    ARRIVAL_DEPTH_M if quantity == "arrival_s" else _NAN,
                    PEAK_WET_DEPTH_M if peak else _NAN,
                    measured(published, name, quantity),
                    "measured",
                    "envelope of " + " ".join(sources),
                    "published.csv",
                )
            )
    return bands + rmse_bands(published)


def write_bands(bands: Sequence[Band], path: Path) -> None:
    def text(v: float) -> str:
        return "" if not np.isfinite(v) else f"{v:g}"

    lines = [
        "# Malpasset report-only bands, written by `python -m inundation.bench.malpasset "
        "--write-bands` from published.csv",
        "# before the first run (2026-12-23) and not adjusted after it. low/high: the envelope "
        "of the published models;",
        "# reference: the measurement. RMSE rows: 0 to the worst envelope model's RMSE.",
        ",".join(BAND_COLUMNS),
    ]
    for b in bands:
        lines.append(
            ",".join(
                [
                    b.point,
                    b.quantity,
                    text(b.t_from_s),
                    text(b.t_s),
                    text(b.low),
                    text(b.high),
                    text(b.uncertainty),
                    text(b.rise_m),
                    text(b.wet_only),
                    text(b.reference),
                    b.reference_name,
                    b.figure,
                    b.page,
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rmse(errors: Sequence[float]) -> float:
    values = np.asarray([e for e in errors if np.isfinite(e)], dtype=np.float64)
    return float(np.sqrt(np.mean(values**2))) if values.size else float("nan")


def published_rmse(published: Sequence[Published], kind: str, source: str) -> float:
    """RMSE of one source's peak levels against the measured ones, over one kind of point."""
    rows = [r for r in published if r.kind == kind and r.quantity == "peak_level_m"]
    by_point = {r.point: r.value for r in rows if r.source == source}
    return rmse([v - measured(rows, p, "peak_level_m") for p, v in by_point.items()])


def rmse_bands(published: Sequence[Published]) -> list[Band]:
    """Report-only limits on the run's RMSE: the worst envelope model's, per kind."""
    bands: list[Band] = []
    for kind, point in (("gauge", "S6-S14"), ("police", "P1-P17")):
        sources = sorted(
            {
                r.source
                for r in published
                if r.kind == kind and r.quantity == "peak_level_m" and r.envelope
            }
        )
        worst = max(published_rmse(published, kind, s) for s in sources)
        bands.append(
            error_band(
                point,
                "peak_level_rmse_m",
                round(worst, 2),
                f"worst RMSE of {' '.join(sources)} in published.csv",
            )
        )
    return bands


# ── The run ─────────────────────────────────────────────────────────────────


@dataclass
class Recorder:
    """Folds the depth samples of a run into per-cell peaks and arrivals.

    Wraps the solver so the workflow's ``run`` hands each phase's samples here and
    keeps none of them; every other attribute is the solver's.
    """

    inner: Any
    point_cells: NDArray[np.int64]
    peak_h: NDArray[np.float32]
    arrival_s: NDArray[np.float64]
    times: list[float] = field(default_factory=list[float])
    point_h: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    # 0: keep no frames; else a copy of the depth at every multiple of this up to frame_end_s.
    frame_every_s: float = 0.0
    frame_end_s: float = 0.0
    frames: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    frame_times: list[float] = field(default_factory=list[float])

    def fold(self, snapshots: Sequence[NDArray[np.float32]], times: Sequence[float]) -> None:
        for snap, t in zip(snapshots, times, strict=True):
            np.maximum(self.peak_h, snap, out=self.peak_h)
            new = (snap > ARRIVAL_DEPTH_M) & ~np.isfinite(self.arrival_s)
            self.arrival_s[new] = t
            self.times.append(float(t))
            self.point_h.append(snap[self.point_cells].copy())
            if self.keeps_frame(float(t)):
                self.frames.append(np.array(snap, dtype=np.float32, copy=True))
                self.frame_times.append(float(t))

    def keeps_frame(self, t: float) -> bool:
        if self.frame_every_s <= 0.0 or t > self.frame_end_s + 1e-6:
            return False
        k = t / self.frame_every_s
        return abs(k - round(k)) < 1e-6 and (not self.frame_times or t > self.frame_times[-1])

    def run(self, **kwargs: Any) -> tuple[list[NDArray[np.float32]], list[float]]:
        result = self.inner.run(**kwargs)
        self.fold(result[0], result[1])
        return [], []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass(frozen=True)
class RunSpec:
    dx: float
    strickler: float
    scheme: str

    @property
    def label(self) -> str:
        order = order_suffix(self.scheme)
        return f"dx{self.dx:g}-K{self.strickler:g}{order}"


def run_case(
    grid: Grid,
    spec: RunSpec,
    points: Mapping[str, tuple[str, float, float]],
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None = None,
    flux: str = "hllc",
    frame_every_s: float = 0.0,
) -> dict[str, Any]:
    """One run; ``frame_every_s`` > 0 keeps depth frames up to ``GIF_T_END_S`` for --gif."""
    work_dir.mkdir(parents=True, exist_ok=True)
    verts, quads, flat = grid_mesh(grid)
    mesh_path = work_dir / f"malpasset-dx{grid.dx:g}.parquet"
    bed_flat = grid.bed.ravel()[flat]
    if not mesh_path.exists():
        write_mesh_parquet(mesh_path, verts, quads, bed_flat.astype(np.float32))
    depth0 = initial_depth(grid).ravel()[flat].astype(np.float32)
    zeros = np.zeros_like(depth0)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # A grid made here from the TELEMAC mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=1.0 / spec.strickler,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=DT_MAX_S,
            cfl_interval=1,
            cfl=cfl,
            scheme=spec.scheme,
            flux=flux,
            progress=False,
            track_clamp_mass=True,
            initial_state_source={"h": depth0, "hu": zeros, "hv": zeros},
            initial_state_order="original",
        )
    )
    workflow.prepare()
    geom = workflow.geom
    if geom is None or workflow.solver is None:
        raise RuntimeError("workflow not prepared")
    centroid = np.asarray(geom.world_centroid, dtype=np.float64)
    col = np.floor(centroid[:, 0] / grid.dx).astype(np.int64)
    row = np.floor(centroid[:, 1] / grid.dx).astype(np.int64)
    solver_flat = row * grid.nx + col  # solver order to the grid's flat index
    if np.unique(solver_flat).size != flat.size or not grid.active.ravel()[solver_flat].all():
        raise RuntimeError("solver cells do not map one-to-one onto the active grid cells")
    where = np.full(grid.nx * grid.ny, -1, dtype=np.int64)
    where[solver_flat] = np.arange(solver_flat.size)
    cells = np.array(
        [nearest_active(grid, where, x, y) for _kind, x, y in points.values()], dtype=np.int64
    )
    n = solver_flat.size
    recorder = Recorder(
        workflow.solver,
        cells,
        np.zeros(n, dtype=np.float32),
        np.full(n, np.inf),
        frame_every_s=frame_every_s,
        frame_end_s=GIF_T_END_S,
    )
    cast("Any", workflow).solver = recorder
    phases = [SimulationPhase(PHASE_S, []) for _ in range(round(t_end_s / PHASE_S))]
    start = time.perf_counter()
    result = workflow.run(phases)
    wall_s = time.perf_counter() - start

    cell_area = grid.dx * grid.dx
    volume0 = float(depth0.astype(np.float64).sum() * cell_area)
    clamp = float(result.clamp_mass_m3 or 0.0)
    bed_solver = np.asarray(geom.zb, dtype=np.float64)
    peak_map = np.full(grid.nx * grid.ny, np.nan)
    peak_map[solver_flat] = recorder.peak_h
    arrival_map = np.full(grid.nx * grid.ny, np.nan)
    arrival_map[solver_flat] = recorder.arrival_s
    return {
        "spec": spec,
        "times_s": np.asarray(recorder.times, dtype=np.float64),
        "point_depth_m": np.stack(recorder.point_h).astype(np.float64),
        "point_bed_m": bed_solver[cells],
        "point_cells": cells,
        "peak_depth_map": peak_map.reshape(grid.ny, grid.nx),
        "arrival_map": arrival_map.reshape(grid.ny, grid.nx),
        "h_final": result.h_final,
        "volume_initial_m3": volume0,
        "volume_final_m3": result.volume_final_m3,
        "clamp_m3": clamp,
        "steps": result.steps_total,
        "wall_s": wall_s,
        "cells": n,
        "frames": recorder.frames,
        "frame_times_s": recorder.frame_times,
        "solver_flat": solver_flat,
    }


def nearest_active(grid: Grid, where: NDArray[np.int64], x: float, y: float) -> int:
    """Solver index of the cell holding a point; the nearest active cell when it is a wall."""
    j, i = grid.cell_of(x, y)
    flat = j * grid.nx + i
    if where[flat] >= 0:
        return int(where[flat])
    cx, cy = grid.centres()
    d2 = np.where(grid.active, (cx - x) ** 2 + (cy - y) ** 2, np.inf)
    return int(where[int(np.argmin(d2))])


def peak_level_at(
    grid: Grid, peak_depth: NDArray[np.float64], x: float, y: float
) -> tuple[float, bool]:
    """Peak level at a point's cell, or the highest wet neighbour's; (NaN, False) if none.

    The flag says the value came from a neighbour.
    """
    j, i = grid.cell_of(x, y)
    if grid.active[j, i] and peak_depth[j, i] >= PEAK_WET_DEPTH_M:
        return float(grid.bed[j, i] + peak_depth[j, i]), False
    best = float("nan")
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            jj, ii = j + dj, i + di
            if not (0 <= jj < grid.ny and 0 <= ii < grid.nx) or not grid.active[jj, ii]:
                continue
            if peak_depth[jj, ii] >= PEAK_WET_DEPTH_M:
                level = float(grid.bed[jj, ii] + peak_depth[jj, ii])
                best = level if not np.isfinite(best) else max(best, level)
    return best, bool(np.isfinite(best))


# ── Checks ──────────────────────────────────────────────────────────────────

_DOC_69 = "docs/implementation/69-malpasset/results.md"

SINGLE_POINT_REASON = (
    "one mark or gauge cannot judge a run: four police marks lie below the ground of the "
    "1931 map, and every published model misses three other marks by 5 to 6 m and two "
    "gauges by 5 to 8 m; the error over all marks, and over all gauges, is the check"
)
GRID_REASON = (
    "a sensitivity run on the 10 m grid, not the judged setup: it moves rows out of the "
    "published models' envelope without being less accurate against the measurements, "
    "and the two grids differ less from each other than both do from the measurements"
)
ROUGHNESS_REASON = (
    "a sensitivity run at another Strickler coefficient than the 30 of TELEMAC and the "
    "papers, made to show what the roughness moves; a miss here says nothing about the "
    "solver"
)

# The wave reaches the physical model's gauges late from S8 on, by 25 % at S8 and 27 %
# at S14, while it reaches the field transformers on time. The values are the run's
# arrival times [s] at 20 m, Strickler 30, first order.
LATE_AT_THE_GAUGES = Explanation(
    what="The wave arrives at the gauge of the 1:400 physical model later than measured, "
    "by more than the published runs miss it (S8 to S14: 43 to 308 s late).",
    why="One roughness cannot fit both data sets on this terrain: the physical model's "
    "wave is faster than the field's (it reaches S14 290 s before the field reaches "
    "transformer C in the same reach). Strickler 40 brings the gauges closer and makes "
    "the transformers 11 to 13 % early. The benchmark keeps Strickler 30, which fits the "
    "field.",
    documented_in=_DOC_69 + "#5-physical-model-gauges-s6s14-1400-model",
    value_when_written=225.0,
    written_on="2026-12-28",
    tolerance=2.0,  # arrivals are read from samples 1 s apart
)
EXPLAINED_GAUGE_ARRIVAL = {
    "S8": LATE_AT_THE_GAUGES,
    "S9": LATE_AT_THE_GAUGES.at(313.0),
    "S10": LATE_AT_THE_GAUGES.at(496.0),
    "S11": LATE_AT_THE_GAUGES.at(703.0),
    "S12": LATE_AT_THE_GAUGES.at(973.0),
    "S13": LATE_AT_THE_GAUGES.at(1130.0),
    "S14": LATE_AT_THE_GAUGES.at(1438.0),
}


def is_judged(spec: RunSpec) -> bool:
    """Whether a run is the setup the measurements and published models can judge."""
    return spec.dx == JUDGED_DX_M and spec.strickler == JUDGED_STRICKLER


def gauge_arrival_tolerance(published: Sequence[Published], point: str) -> float:
    """How far the worse published run lies from the measured arrival, plus one sample."""
    reference = measured(published, point, "arrival_s")
    others = [
        r.value
        for r in published
        if (r.point, r.quantity) == (point, "arrival_s") and r.source != "measured"
    ]
    if not others:
        raise ValueError(f"{point}: no published arrival to take the tolerance from")
    return max(abs(v - reference) for v in others) + OUTPUT_INTERVAL_S


def run_checks(
    spec: RunSpec,
    scored: Mapping[str, Any],
    bands: Sequence[Band],
    published: Sequence[Published],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run, from ``evaluate``'s result.

    No solver: ``scored`` holds the run's values per (point, quantity) and its health
    numbers, so the list can be built from recorded values.
    """
    label = spec.label
    values = cast("Mapping[tuple[str, str], float]", scored["values"])
    items = health_checks(
        label,
        finite=bool(scored["finite"]),
        min_depth_m=float(scored["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(scored["volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-5 of the initial volume, fixed in the plan before the first run: "
        "the domain is closed and has no source",
    )
    judged = is_judged(spec)
    sensitivity = GRID_REASON if spec.dx != JUDGED_DX_M else ROUGHNESS_REASON
    # The explanations were written for the first-order run.
    explained = EXPLAINED_GAUGE_ARRIVAL if spec.scheme == "fv1_heun" else {}
    for band in bands:
        value = values.get((band.point, band.quantity), float("nan"))
        if not judged:
            items.append(band_context(band, value, reason=sensitivity, run=label))
        elif band.quantity == "peak_level_m":
            items.append(band_context(band, value, reason=SINGLE_POINT_REASON, run=label))
        elif band.quantity == "peak_level_rmse_m":
            items.append(
                band_check(
                    band,
                    value,
                    run=label,
                    basis=f"no larger than the {band.figure}; fixed before the first run",
                )
            )
        elif band.quantity == "arrival_s" and band.point.startswith("S"):
            # Against the measurement, not the two published runs' range: at S7 the run
            # equals the measured 100 s and lies outside that range.
            tolerance = gauge_arrival_tolerance(published, band.point)
            items.append(
                check_near(
                    f"{label}/{band.point}/arrival_s",
                    f"{band.point} arrival at the physical model's gauge",
                    value,
                    band.reference,
                    tolerance,
                    basis="no further from the measured arrival than the worse of the two "
                    f"published runs ({tolerance - OUTPUT_INTERVAL_S:.4g} s; Qiao 2022, "
                    f"published.csv) plus the {OUTPUT_INTERVAL_S:g} s between samples",
                    reference_name="measured, 1:400 model",
                    run=label,
                    unit="s",
                    explained=explained.get(band.point),
                )
            )
        else:
            # Transformers: arrivals and the travel times between them.
            items.append(
                band_check(
                    band,
                    value,
                    run=label,
                    basis=f"{band.figure} ({band.page}): published depth-averaged models "
                    "with one uncalibrated roughness; fixed before the first run",
                )
            )
    return items


def evaluate(
    grid: Grid,
    run: Mapping[str, Any],
    points: Mapping[str, tuple[str, float, float]],
    published: Sequence[Published],
) -> dict[str, Any]:
    """The run's value per (point, quantity), its health numbers and the per-point table."""
    label = cast("RunSpec", run["spec"]).label
    times = cast("NDArray[np.float64]", run["times_s"])
    depth = cast("NDArray[np.float64]", run["point_depth_m"])
    bed = cast("NDArray[np.float64]", run["point_bed_m"])
    names = list(points)
    values: dict[tuple[str, str], float] = {}
    table: list[dict[str, Any]] = []
    for k, name in enumerate(names):
        kind, x, y = points[name]
        level = bed[k] + depth[:, k]
        arrival = band_value(ARRIVAL, times, level=level)
        peak, from_neighbour = peak_level_at(grid, run["peak_depth_map"], x, y)
        values[(name, "arrival_s")] = arrival
        values[(name, "peak_level_m")] = peak
        table.append(
            {
                "run": label,
                "point": name,
                "kind": kind,
                "bed_m": float(bed[k]),
                "peak_level_m": peak,
                "peak_from_neighbour": from_neighbour,
                "arrival_s": arrival,
            }
        )
    a = values.get(("A", "arrival_s"), float("nan"))
    for other in ("B", "C"):
        values[(f"{other}-A", "interval_s")] = values.get((other, "arrival_s"), np.nan) - a
    for kind, point in (("gauge", "S6-S14"), ("police", "P1-P17")):
        errors = [
            values[(name, "peak_level_m")] - measured(published, name, "peak_level_m")
            for name in names
            if points[name][0] == kind
        ]
        values[(point, "peak_level_rmse_m")] = rmse(errors)

    h_final = np.asarray(run["h_final"], dtype=np.float64)
    balance = abs(run["volume_final_m3"] - run["volume_initial_m3"] - run["clamp_m3"])
    balance_rel = balance / run["volume_initial_m3"]
    correctness = {
        "case": label,
        "volume_initial_m3": run["volume_initial_m3"],
        "volume_final_m3": run["volume_final_m3"],
        "clamp_m3": run["clamp_m3"],
        "volume_balance_rel": balance_rel,
        "min_depth_m": float(h_final.min()),
    }
    return {
        "correctness": correctness,
        "values": values,
        "finite": bool(np.isfinite(h_final).all()),
        "min_depth_m": float(h_final.min()),
        "volume_balance_rel": balance_rel,
        "points": table,
    }


# ── Plots ───────────────────────────────────────────────────────────────────


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_points(
    published: Sequence[Published],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
) -> None:
    """Peak levels (gauges, police) and arrivals (gauges, transformers): runs over references."""
    plt = _pyplot()
    panels = (
        ("gauge", "peak_level_m", "Gauges S6-S14: peak level [m]"),
        ("police", "peak_level_m", "Police marks P1-P17: peak level [m]"),
        ("gauge", "arrival_s", "Gauges S6-S14: arrival [s]"),
        ("transformer", "arrival_s", "Transformers: arrival [s]"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (kind, quantity, title) in zip(axes.ravel(), panels, strict=True):
        rows = [r for r in published if r.kind == kind and r.quantity == quantity]
        names = list(dict.fromkeys(r.point for r in rows))
        xs = np.arange(len(names))
        for source in dict.fromkeys(r.source for r in rows):
            ys = [
                next((r.value for r in rows if r.point == n and r.source == source), np.nan)
                for n in names
            ]
            if source == "measured":
                ax.plot(xs, ys, "ks", ms=8, label="measured", zorder=5)
            else:
                ax.plot(xs, ys, ".", ms=7, alpha=0.6, label=source)
        for label, table in tables.items():
            by_point = {r["point"]: r[quantity] for r in table}
            ax.plot(xs, [by_point.get(n, np.nan) for n in names], "x-", lw=1, label=label)
        ax.set_xticks(xs, names, fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_maps(
    grid: Grid,
    run: Mapping[str, Any],
    points: Mapping[str, tuple[str, float, float]],
    out_path: Path,
) -> None:
    """Peak depth and arrival time over the grid, with the points."""
    plt = _pyplot()
    extent = (grid.x0, grid.x0 + grid.nx * grid.dx, grid.y0, grid.y0 + grid.ny * grid.dx)
    peak = np.where(run["peak_depth_map"] >= PEAK_WET_DEPTH_M, run["peak_depth_map"], np.nan)
    fig, axes = plt.subplots(2, 1, figsize=(13, 11))
    for ax, data, title, cmap in (
        (axes[0], peak, "peak depth [m]", "Blues"),
        (axes[1], run["arrival_map"], "arrival (first depth > 1 cm) [s]", "viridis"),
    ):
        ax.imshow(np.where(grid.active, grid.bed, np.nan), origin="lower", extent=extent,
                  cmap="Greys", alpha=0.5)  # fmt: skip
        image = ax.imshow(data, origin="lower", extent=extent, cmap=cmap)
        fig.colorbar(image, ax=ax, shrink=0.7, label=title)
        for name, (_kind, x, y) in points.items():
            ax.plot(x, y, "r.", ms=4)
            ax.annotate(name, (x, y), fontsize=6, color="r")
        ax.set_title(f"Malpasset {cast('RunSpec', run['spec']).label}: {title}")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def grid_extent(grid: Grid) -> tuple[float, float, float, float]:
    return (grid.x0, grid.x0 + grid.nx * grid.dx, grid.y0, grid.y0 + grid.ny * grid.dx)


def to_raster(
    grid: Grid, solver_flat: NDArray[np.int64], values: NDArray[Any]
) -> NDArray[np.float32]:
    """Solver-order cell values onto the (ny, nx) grid; NaN outside the model."""
    raster = np.full(grid.nx * grid.ny, np.nan, dtype=np.float32)
    raster[solver_flat] = values
    return raster.reshape(grid.ny, grid.nx)


# Marker style per point kind: (marker, face colour, size).
MARKERS = {
    "transformer": ("^", "gold", 9.0),
    "gauge": ("o", "white", 5.0),
    "police": ("s", "orangered", 5.0),
}


def marker_decorator(
    points: Mapping[str, tuple[str, float, float]], kinds: Sequence[str]
) -> Callable[[Any], None]:
    """``decorate(ax)``: the dam line and the named kinds of point, labelled."""

    def decorate(ax: Any) -> None:
        (x1, y1), (x2, y2) = DAM_LINE
        ax.plot([x1, x2], [y1, y2], color="red", lw=3, solid_capstyle="butt", label="dam")
        for kind in kinds:
            marker, colour, size = MARKERS[kind]
            named = [(n, x, y) for n, (k, x, y) in points.items() if k == kind]
            if not named:
                continue
            ax.plot([x for _n, x, _y in named], [y for _n, _x, y in named], marker, ms=size,
                    mfc=colour, mec="black", mew=0.7, ls="none", label=kind)  # fmt: skip
            for name, x, y in named:
                ax.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points",
                            fontsize=7, color="black",
                            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "alpha": 0.6,
                                  "lw": 0})  # fmt: skip
        ax.legend(loc="lower left", fontsize=7)

    return decorate


def save_animation(
    grid: Grid,
    run: Mapping[str, Any],
    points: Mapping[str, tuple[str, float, float]],
    out_path: Path,
) -> None:
    """The depth animation of the kept frames (``run_case(frame_every_s=...)``)."""
    frames, times = resample_snapshots_uniform(run["frames"], run["frame_times_s"], GIF_FRAMES)
    rasters = [to_raster(grid, run["solver_flat"], np.asarray(f)) for f in frames]
    save_raster_depth_gif(
        rasters,
        times,
        grid.bed,
        out_path,
        extent=grid_extent(grid),
        vmax=GIF_VMAX_M,
        title_prefix=f"Malpasset {cast('RunSpec', run['spec']).label}: depth, ",
        contour_step_m=CONTOUR_STEP_M,
        decorate=marker_decorator(points, ("transformer", "gauge")),
    )


def save_peak_png(
    grid: Grid,
    run: Mapping[str, Any],
    points: Mapping[str, tuple[str, float, float]],
    out_path: Path,
) -> None:
    """Maximum depth over the hillshade with the dam, transformers, gauges and police marks."""
    plt = _pyplot()
    extent = grid_extent(grid)
    peak = np.asarray(run["peak_depth_map"], dtype=np.float64)
    shown = np.ma.masked_where(~np.isfinite(peak) | (peak < PEAK_WET_DEPTH_M), peak)
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.imshow(hillshade(grid.bed, grid.dx), origin="lower", extent=extent, cmap="gray",
              vmin=0.0, vmax=1.0)  # fmt: skip
    image = ax.imshow(shown, origin="lower", extent=extent, cmap=water_colormap(), vmin=0.0,
                      vmax=GIF_VMAX_M, alpha=0.9, interpolation="nearest")  # fmt: skip
    fig.colorbar(image, ax=ax, label="Maximum depth [m]", shrink=0.8, extend="max")
    marker_decorator(points, ("transformer", "gauge", "police"))(ax)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    t_end = float(run["times_s"][-1])
    ax.set_title(f"Malpasset {cast('RunSpec', run['spec']).label}: maximum depth to {t_end:.0f} s "
                 f"(samples every {OUTPUT_INTERVAL_S:g} s)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ── Driver ──────────────────────────────────────────────────────────────────


def run_specs(
    dxs: Sequence[float], stricklers: Sequence[float], schemes: Sequence[str]
) -> list[RunSpec]:
    """One factor at a time around the first of each: every dx, every K, every order."""
    base = RunSpec(dxs[0], stricklers[0], schemes[0])
    specs = [base]
    specs += [RunSpec(dx, base.strickler, base.scheme) for dx in dxs[1:]]
    specs += [RunSpec(base.dx, k, base.scheme) for k in stricklers[1:]]
    specs += [RunSpec(base.dx, base.strickler, r) for r in schemes[1:]]
    return specs


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/malpasset-bench"))
    parser.add_argument("--dx", default=",".join(f"{v:g}" for v in DX_DEFAULT_M))
    parser.add_argument("--strickler", default=",".join(f"{v:g}" for v in STRICKLER_DEFAULT))
    parser.add_argument("--schemes", default="fv1_heun")
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--cfl", type=float, default=None)
    add_flux_argument(parser)
    parser.add_argument("--repeats", type=int, default=2, help="runs of the first case")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument(
        "--gif",
        action="store_true",
        help="depth animation and maximum-depth map of the first case (its first timed run)",
    )
    parser.add_argument(
        "--write-bands", action="store_true", help="write bands.csv from published.csv and stop"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.write_bands:
        write_bands(make_bands(load_published()), BANDS_PATH)
        print(f"wrote {BANDS_PATH}")
        return 0
    try:
        mesh_path = require(DATASET, MESH_FILENAME)
    except MissingDataError as exc:
        print(exc, file=sys.stderr)
        return 2
    tin = read_selafin(mesh_path)
    published = load_published()
    points = points_of(published)
    bands = load_bands(BANDS_PATH)
    schemes = parse_schemes(args.schemes)
    specs = run_specs(_floats(args.dx), _floats(args.strickler), schemes)
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    grids: dict[float, Grid] = {}
    summary: dict[str, Any] = {"correctness": [], "performance": []}
    items: list[CheckItem] = []
    tables: dict[str, list[dict[str, Any]]] = {}
    for n, spec in enumerate(specs):
        if spec.dx not in grids:
            grids[spec.dx] = build_grid(tin, spec.dx)
        grid = grids[spec.dx]
        count = (max(0, args.warmup) + max(1, args.repeats)) if n == 0 else 1
        skip = max(0, args.warmup) if n == 0 else 0
        runs = [
            run_case(grid, spec, points, out, t_end_s=args.t_end, cfl=args.cfl, flux=args.flux,
                     frame_every_s=GIF_SAMPLE_S if args.gif and n == 0 and k == skip else 0.0)
            for k in range(count)
        ][skip:]  # fmt: skip
        one = evaluate(grid, runs[0], points, published)
        summary["correctness"].append(one["correctness"] | {"runs": len(runs)})
        identical = len({hash_array(r["h_final"]) for r in runs}) == 1 if len(runs) > 1 else None
        items += run_checks(
            spec, one, bands, published, repeats=len(runs), repeats_identical=identical
        )
        summary["performance"].append(
            {
                "case": spec.label,
                "solver_impl": "gpu_resident_batch",
                "cells": runs[0]["cells"],
                "steps": runs[0]["steps"],
                "wall_s": runs[0]["wall_s"],
            }
        )
        tables[spec.label] = one["points"]
        plot_maps(grid, runs[0], points, out / f"maps-{spec.label}.png")
        if runs[0]["frames"]:
            save_animation(grid, runs[0], points, out / f"malpasset-{spec.label}-depth.gif")
            save_peak_png(grid, runs[0], points, out / f"malpasset-{spec.label}-max-depth.png")
        for run in runs:
            run["frames"] = []
        print(f"{spec.label}: {runs[0]['cells']} cells, {runs[0]['steps']} steps, "
              f"{runs[0]['wall_s']:.1f} s")  # fmt: skip
    checks = checks_summary(BENCHMARK, items)
    summary["checks"] = checks
    summary["passed"] = checks["passed"]
    summary["grid"] = {f"{dx:g}": {"nx": g.nx, "ny": g.ny, "x0": g.x0, "y0": g.y0,
                                   "active": int(g.active.sum())} for dx, g in grids.items()}  # fmt: skip
    summary["points"] = tables
    plot_points(published, tables, out / "points.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(format_band_rows(band_rows(items))))
    print(json.dumps({k: summary[k] for k in ("correctness", "performance")}, indent=2))
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
