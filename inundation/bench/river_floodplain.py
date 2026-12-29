"""EA SC120002 Test 7: the River Severn and its floodplains at Upton-upon-Severn, fully 2D.

The test (Néelz and Pender 2013, §4.8 pp. 83-99 and App. A.7; the May 2010 specification
``EA2DTest7 - May2010.pdf``) floods three floodplains (FP1 to FP3) by bank and embankment
overtopping from a 1D river model of about 20 km (cross-sections M013 to M054), with the
Pool Brook culvert, a 10 m sluice opening at M030 and a 40 m opening under the A4104
causeway. This solver has no 1D river, so the river is 2D here, as SOBEK did for most of
the reach (App. C.3, p. 181):

- One regular grid (``dx``: 20 m as the specification asks, or 10 m) holds the river and
  the floodplains. Each cross-section is trimmed to its bank tops (the highest point
  each side of the thalweg; the M030 and M031 extensions to the hillside are left out)
  and resampled from the left bank top to the thalweg and on to the right bank top, so
  that blending pairs thalweg with thalweg. The river bed is interpolated between
  sections along a centreline from each section's middle to the next: a Catmull-Rom
  curve snapped onto the gap the 1 m LiDAR leaves over the water (``centre_paths``).
  Each section's points keep their offset from its middle, blended in length and angle
  between two sections. A strip one cell wide along the thalweg is burned in where it
  is deeper (``THALWEG_STRIP_CELLS``), so the deep channel stays 4-connected. The river
  runs on straight past M013 and M054 for ``EXTEND_CELLS`` cells with the end section's
  shape, and its open boundaries close those extensions.
- Floodplain cells (inside the outer polylines closed by the bank breaklines, and the
  strip between FP1 and FP3 at M030/M031) take the mean of the 1 m LiDAR DEM where it
  covers at least half the cell; the others take the nearest river bed.
- A cell that a bank or floodplain breakline crosses is raised to the line's elevation
  at the line point nearest its centre (never lowered). Where a bank line lies over a
  river cell more than ``KEEP_DEPTH_M`` below it (the line and the interpolated channel
  a cell apart), the river cell is kept and its floodplain neighbours are raised
  instead. The EA's request, quoted by SOBEK, to omit the breakline 7 point (385068,
  240140, 13.211) is followed.
- Openings: the A4104 opening (40 m centred on the bridge point, along breakline 7) is
  set to its 11.4 m invert; the sluice cell on breakline 2 to 10 m, with a drain one cell
  wide from it to the river bed at M030 (as SOBEK and TUFLOW describe, App. C pp.
  181-183). Pool Brook is a culvert link (``inundation.links``): circular, 5 m, 10 m
  long, invert 6.25 m, from the nearest river cell to the nearest floodplain-3 cell
  across the bank.
- Where no floodplain is modelled the river's edge is a wall (the "glass wall").
- Manning n 0.028 on river cells, 0.04 on floodplain cells; uniform level 9.8 m at the
  start; 72 h.
- Upstream: the inflow hydrograph (``Test7-USInflow.csv``) on an ``Inflow`` open
  boundary at the end of the extension past M013, each phase at the mean of the linearly interpolated hydrograph
  over the phase (so the volume is exact).
- Downstream: the rating curve (``Test7-DSRatingCurve.csv``, an Excel sheet) past M054.
  The solver has no stage-discharge boundary, so a ``Stage`` boundary carries it: at the
  start of every phase the harness measures the discharge that left through M054 over
  the previous phase and ramps the stage, over the new phase, half way
  (``RATING_RELAXATION``) from where it is to the rating's level for that discharge.
  The rating is therefore met with a lag of about two phases (``PHASE_S``); the run
  records the boundary's level against the rating's level of the measured flow.

Outputs (the specification's section 5): level and speed every 60 s at the 18 points of
``Test7-Output.csv`` and at M015, M025, M035, M045 (the section's thalweg cell,
``thalweg_cells``); floodplain rasters of peak level, depth and speed and of level and depth at
72 h; the river's long section at every cross-section against a steady 1D backwater
through the same sections (``standard_step``). Bands (``benchmark_assets/ea_test7/bands.csv``,
written before the first run): the envelope of the six full-SWE packages read from
SC120002 Figs 4.32-4.36 with the text values of pp. 94-96, and the HEC-RAS 2D values of
RD-51 Figs 104-140 as the reference; the final wet area of each floodplain and its
critical success index against the packages' final-depth maps (Fig 4.39, read from the
pinned SC120002 PDF of ``ea-test6a-lab`` by ``read_extent_maps``).

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.

- Every run: volume balance through the open edges and the culvert, the inflow volume
  against the hydrograph, depth finite and not negative, bit-identical repeat runs when
  more than one was made.
- A run on the 20 m grid of the specification, at either order: every band is a check.
  The river levels and the floodplain peaks fail, 1 to 4 m high, with their explanation:
  a regular grid cannot carry the channel. The end state of floodplains 2 and 3 and the
  final extent are what this harness can show, and they pass or fail on their own.
- A run on another grid is a sensitivity run: its bands are context, its health is
  checked.
- Context in every run: the peak at point 1, known from one package only.

Data: ``just benchmark-data ea-test7`` (no licence stated; not in git).

Run::

    python -m inundation.bench.river_floodplain              # 20 m, 72 h, two runs
    python -m inundation.bench.river_floodplain --dx 20,10 --schemes fv1_heun,muscl_heun --gif
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import struct
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inundation.bench.common import (
    Band,
    Explanation,
    NotChecked,
    add_flux_argument,
    band_check,
    band_context,
    band_rows,
    band_value,
    check_range,
    checks_summary,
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
from inundation.tuning import OPEN_STAGE
from inundation.workflow import (
    Inflow,
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.bench.common import CheckItem

BENCHMARK = "river_floodplain"
DATASET = "ea-test7"
INNER_ZIP = "Test7_dataset_2010.zip"
UNPACKED = "Test7"
ASSET_DIR = Path(__file__).resolve().parents[2] / "benchmark_assets" / "ea_test7"
BANDS_PATH = ASSET_DIR / "bands.csv"

DEM_FILE = "Test7DEM.asc"
XS_FILE = "Test7-1DXS.txt"
LOC_FILE = "Test7-1DLoc-Spacing.csv"
BANK_FILE = "Test7-Bank-bklines.csv"
FP_FILE = "Test7-FP-bklines.csv"
OUTER_FILE = "Test7-FP-OuterBoundaries_polyline.shp"
OUTPUT_FILE = "Test7-Output.csv"
INFLOW_FILE = "Test7-USInflow.csv"
RATING_FILE = "Test7-DSRatingCurve.csv"
CULVERT_FILE = "Test7-PoolBrookCulvert.xls"
BRIDGE_FILE = "Test7-A4104bridge.xls"
DATA_FILES = (
    DEM_FILE,
    XS_FILE,
    LOC_FILE,
    BANK_FILE,
    FP_FILE,
    OUTER_FILE,
    OUTPUT_FILE,
    INFLOW_FILE,
    RATING_FILE,
    CULVERT_FILE,
    BRIDGE_FILE,
    "EA2DTest7 - May2010.pdf",
)

# Specification values (May 2010, sections 2-4).
N_RIVER = 0.028
N_FLOODPLAIN = 0.04
INITIAL_LEVEL_M = 9.8
T_END_S = 72.0 * 3600.0
SLUICE_POINT = (384606.0, 242489.0)
SLUICE_INVERT_M = 10.0
SLUICE_WIDTH_M = 10.0
# The breakline-7 point the EA asked to omit (SC120002 App. C.3, p. 181).
OMITTED_POINT = (385068.1, 240140.2)
OUTPUT_SECTIONS = ("M015", "M025", "M035", "M045")

DX_DEFAULT_M = (20.0,)
# The grid the specification asks for: a run on it is judged, another grid is a
# sensitivity run.
JUDGED_DX_M = 20.0
# Each phase runs at the mean of the hydrograph over the phase, so the inflow volume is
# the hydrograph's; the same 1e-6 as the inflow checks of EA Tests 5 and 8A.
INFLOW_VOLUME_RTOL = 1e-6
# Phase length: the inflow's step and the rating boundary's update interval.
PHASE_S = 300.0
OUTPUT_INTERVAL_S = 60.0
DT_MAX_S = 5.0
# Energy slope that splits the M013 inflow over its edges by conveyance: the bed falls
# about 2.6 m over the 20 km reach (M013 4.6 m, M054 2.0 m at the thalweg).
INFLOW_SLOPE = 1.3e-4
# Culvert barrel roughness (SOBEK used 0.025 for the masonry pipe, App. C.3) and the
# entrance loss of a square-edged headwall.
CULVERT_N = 0.025
CULVERT_KE = 0.5
# Cells along a section between interpolated sections: dx / SECTION_STEPS apart.
SECTION_STEPS = 4
SECTION_SAMPLES = 240
# A bank breakline over river bed deeper than this below it raises the floodplain cells
# beside that cell instead (the line and the interpolated channel disagree by a cell).
KEEP_DEPTH_M = 1.0
# Width of the thalweg strip burned into the river, in cells (0 leaves it out).
THALWEG_STRIP_CELLS = 1.0
# The river runs on straight past M013 and M054 for this many cells, with the end
# section's shape; its open boundaries are the outward faces of its last cell's width.
EXTEND_CELLS = 3
WET_DEPTH_M = 0.01
GATE_VOLUME_REL = 1e-5

# --gif: a frame of the depth every GIF_SAMPLE_S, resampled to GIF_FRAMES.
GIF_SAMPLE_S = 1800.0
GIF_FRAMES = 145
GIF_VMAX_M = 4.0


# ── Data ────────────────────────────────────────────────────────────────────


def dataset_folder(root: Path | None = None) -> Path:
    """The unpacked Test 7 files; unpacks the inner zip on first use."""
    inner = require(DATASET, INNER_ZIP) if root is None else root / INNER_ZIP
    folder = inner.parent / UNPACKED
    if all((folder / name).exists() for name in DATA_FILES):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(inner) as z:
        for name in z.namelist():
            if Path(name).name != name or name.startswith("."):
                raise ValueError(f"{inner.name}: member {name!r} is not a plain file name")
        z.extractall(folder)
    missing = [name for name in DATA_FILES if not (folder / name).exists()]
    if missing:
        raise MissingDataError(f"{inner.name} lacks {', '.join(missing)}")
    return folder


@dataclass(frozen=True)
class Section:
    """One cross-section: chainage [m] from its first point, bed [m], plan position."""

    name: str
    chainage: NDArray[np.float64]
    z: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    # Points the file gave coordinates for (the others are put on the section's line).
    located: NDArray[np.bool_]


def read_sections(path: Path) -> dict[str, Section]:
    """The ISIS-style section file: chainage and elevation, then X and Y of each point.

    Points written with X = Y = 0 (the M030 and M031 extensions) are put on the line of
    the section's located points at their chainage.
    """
    lines = path.read_text(encoding="latin-1").splitlines()
    sections: dict[str, Section] = {}
    k = 0
    while k < len(lines):
        if lines[k].strip() != "SECTION":
            k += 1
            continue
        name = lines[k + 1].strip()
        count = int(lines[k + 3].split()[0])
        rows = [line.split() for line in lines[k + 4 : k + 4 + count]]
        k += 4 + count
        c = np.array([float(r[0]) for r in rows])
        z = np.array([float(r[1]) for r in rows])
        x = np.array([float(r[-2]) for r in rows])
        y = np.array([float(r[-1]) for r in rows])
        located = (x != 0.0) | (y != 0.0)
        if located.sum() < 2:
            raise ValueError(f"{path.name}: {name} has fewer than two located points")
        first, last = np.flatnonzero(located)[[0, -1]]
        span = c[last] - c[first]
        ux, uy = (x[last] - x[first]) / span, (y[last] - y[first]) / span
        x = np.where(located, x, x[first] + (c - c[first]) * ux)
        y = np.where(located, y, y[first] + (c - c[first]) * uy)
        sections[name] = Section(name, c, z, x, y, located)
    return sections


def read_locations(path: Path) -> list[tuple[str, float, float]]:
    """Section name and location, upstream (north) to downstream."""
    with path.open(encoding="latin-1", newline="") as f:
        return [(r["XS_ID"].strip(), float(r["X"]), float(r["Y"])) for r in csv.DictReader(f)]


def read_spacing(path: Path) -> dict[str, float]:
    """The 1D model's distance from each section to the next downstream [m]."""
    with path.open(encoding="latin-1", newline="") as f:
        return {r["XS_ID"].strip(): float(r["Distance to next"] or 0.0) for r in csv.DictReader(f)}


@dataclass(frozen=True)
class Breakline:
    name: str
    xyz: NDArray[np.float64]  # (points, 3)


def read_breaklines(path: Path) -> list[Breakline]:
    """A breakline file: a name row, then X, Y, elevation rows with an empty first field."""
    lines: list[Breakline] = []
    name: str | None = None
    points: list[tuple[float, float, float]] = []
    with path.open(encoding="latin-1", newline="") as f:
        for row in csv.reader(f):
            if not row or not any(cell.strip() for cell in row):
                continue
            if row[0].strip():
                if name is not None:
                    lines.append(Breakline(name, np.array(points, dtype=np.float64)))
                name, points = row[0].strip(), []
            elif name is not None and len(row) >= 4 and row[1].strip():
                points.append((float(row[1]), float(row[2]), float(row[3])))
    if name is not None:
        lines.append(Breakline(name, np.array(points, dtype=np.float64)))
    return lines


def read_polylines(path: Path) -> list[NDArray[np.float64]]:
    """The parts of an ESRI shapefile of polylines (shape type 3), as (points, 2)."""
    data = path.read_bytes()
    if struct.unpack(">i", data[:4])[0] != 9994:
        raise ValueError(f"{path.name} is not a shapefile")
    parts_out: list[NDArray[np.float64]] = []
    pos = 100
    while pos + 8 <= len(data):
        _number, words = struct.unpack(">ii", data[pos : pos + 8])
        record = data[pos + 8 : pos + 8 + 2 * words]
        pos += 8 + 2 * words
        shape_type = struct.unpack("<i", record[:4])[0]
        if shape_type == 0:
            continue
        if shape_type != 3:
            raise ValueError(f"{path.name}: shape type {shape_type} is not a polyline")
        n_parts, n_points = struct.unpack("<ii", record[36:44])
        starts = list(struct.unpack(f"<{n_parts}i", record[44 : 44 + 4 * n_parts]))
        at = 44 + 4 * n_parts
        xy = np.frombuffer(record[at : at + 16 * n_points], dtype="<f8").reshape(-1, 2)
        for s, e in zip(starts, [*starts[1:], n_points], strict=True):
            parts_out.append(xy[s:e].astype(np.float64))
    return parts_out


def read_points(path: Path) -> dict[str, tuple[float, float]]:
    with path.open(encoding="latin-1", newline="") as f:
        return {f"P{r['ID'].strip()}": (float(r["X"]), float(r["Y"])) for r in csv.DictReader(f)}


def read_inflow(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Times [s] and flows [m^3/s] of the upstream hydrograph."""
    with path.open(encoding="latin-1", newline="") as f:
        rows = [r for r in csv.reader(f) if r and r[0].strip()][1:]
    t = np.array([float(r[0]) * 3600.0 for r in rows])
    q = np.array([float(r[1]) for r in rows])
    if not (np.diff(t) > 0.0).all():
        raise ValueError(f"{path.name}: times must rise")
    return t, q


# ── Excel 97 sheets (BIFF8 in an OLE2 compound file) ────────────────────────

_OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
_END_OF_CHAIN = 0xFFFFFFFE
_FREE = 0xFFFFFFFF


def _ole_stream(data: bytes, wanted: str) -> bytes:
    """One stream of an OLE2 compound file, by directory name."""
    if data[:8] != _OLE_MAGIC:
        raise ValueError("not an OLE2 compound file")
    sector = 1 << struct.unpack("<H", data[30:32])[0]
    mini = 1 << struct.unpack("<H", data[32:34])[0]
    n_fat, dir_start = struct.unpack("<I", data[44:48])[0], struct.unpack("<I", data[48:52])[0]
    cutoff = struct.unpack("<I", data[56:60])[0]
    minifat_start, n_minifat = struct.unpack("<II", data[60:68])
    if struct.unpack("<I", data[72:76])[0] != 0:
        raise ValueError("compound files with a DIFAT chain are not supported")
    difat = struct.unpack("<109I", data[76:512])[:n_fat]

    def sector_bytes(k: int) -> bytes:
        return data[(k + 1) * sector : (k + 2) * sector]

    fat: list[int] = []
    for k in difat:
        fat += struct.unpack(f"<{sector // 4}I", sector_bytes(k))

    def chain(start: int, table: Sequence[int]) -> list[int]:
        out: list[int] = []
        k = start
        while k not in (_END_OF_CHAIN, _FREE):
            if len(out) > len(table):
                raise ValueError("sector chain loops")
            out.append(k)
            k = table[k]
        return out

    directory = b"".join(sector_bytes(k) for k in chain(dir_start, fat))
    entries: dict[str, tuple[int, int]] = {}
    root_start = 0
    for at in range(0, len(directory), 128):
        entry = directory[at : at + 128]
        name_len = struct.unpack("<H", entry[64:66])[0]
        name = entry[: max(0, name_len - 2)].decode("utf-16-le")
        kind = entry[66]
        start, size = struct.unpack("<II", entry[116:124])
        if kind == 5:
            root_start = start
        entries[name] = (start, size)
    if wanted not in entries:
        raise ValueError(f"no {wanted!r} stream")
    start, size = entries[wanted]
    if size >= cutoff:
        return b"".join(sector_bytes(k) for k in chain(start, fat))[:size]
    minifat: list[int] = []
    for k in chain(minifat_start, fat)[:n_minifat]:
        minifat += struct.unpack(f"<{sector // 4}I", sector_bytes(k))
    ministream = b"".join(sector_bytes(k) for k in chain(root_start, fat))
    return b"".join(ministream[k * mini : (k + 1) * mini] for k in chain(start, minifat))[:size]


def _rk_number(rk: int) -> float:
    """An RK cell: a 30-bit signed integer or the top of a double, optionally over 100."""
    if rk & 2:
        signed = rk - (1 << 32) if rk & 0x80000000 else rk
        value = float(signed >> 2)
    else:
        value = float(struct.unpack("<d", struct.pack("<Q", (rk & 0xFFFFFFFC) << 32))[0])
    return value / 100.0 if rk & 1 else value


def _sst_strings(payload: bytes) -> list[str]:
    total = struct.unpack("<I", payload[4:8])[0]
    strings: list[str] = []
    at = 8
    for _ in range(total):
        n, flags = struct.unpack("<HB", payload[at : at + 3])
        at += 3
        runs = ext = 0
        if flags & 0x08:
            runs = struct.unpack("<H", payload[at : at + 2])[0]
            at += 2
        if flags & 0x04:
            ext = struct.unpack("<I", payload[at : at + 4])[0]
            at += 4
        width = 2 if flags & 0x01 else 1
        raw = payload[at : at + n * width]
        strings.append(raw.decode("utf-16-le" if width == 2 else "latin-1"))
        at += n * width + 4 * runs + ext
    return strings


def read_xls_cells(path: Path, sheet: int = 0) -> dict[tuple[int, int], float | str]:
    """The numbers and strings of one sheet of an Excel 97-2003 workbook, by (row, col)."""
    stream = _ole_stream(path.read_bytes(), "Workbook")
    cells: dict[tuple[int, int], float | str] = {}
    strings: list[str] = []
    sheet_index = -1
    at = 0
    while at + 4 <= len(stream):
        kind, size = struct.unpack("<HH", stream[at : at + 4])
        payload = stream[at + 4 : at + 4 + size]
        at += 4 + size
        if kind == 0x0809 and struct.unpack("<H", payload[2:4])[0] == 0x0010:
            sheet_index += 1
        elif kind == 0x00FC:
            strings = _sst_strings(payload)
        if sheet_index != sheet:
            continue
        if kind == 0x0203:
            row, col = struct.unpack("<HH", payload[:4])
            cells[(row, col)] = struct.unpack("<d", payload[6:14])[0]
        elif kind == 0x027E:
            row, col = struct.unpack("<HH", payload[:4])
            cells[(row, col)] = _rk_number(struct.unpack("<I", payload[6:10])[0])
        elif kind == 0x00BD:
            row, first = struct.unpack("<HH", payload[:4])
            for j in range((size - 6) // 6):
                rk = struct.unpack("<I", payload[4 + 6 * j + 2 : 4 + 6 * j + 6])[0]
                cells[(row, first + j)] = _rk_number(rk)
        elif kind == 0x00FD:
            row, col, _xf, index = struct.unpack("<HHHI", payload[:10])
            cells[(row, col)] = strings[index]
    return cells


def read_rating(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Flows [m^3/s] and levels [m] of the downstream rating curve, flow rising."""
    cells = read_xls_cells(path)
    rows = sorted({r for r, _c in cells if r > 0})
    pairs = [(cells.get((r, 0)), cells.get((r, 1))) for r in rows]
    q = np.array([float(a) for a, b in pairs if isinstance(a, float) and isinstance(b, float)])
    h = np.array([float(b) for a, b in pairs if isinstance(a, float) and isinstance(b, float)])
    if q.size < 2 or not (np.diff(q) > 0.0).all() or not (np.diff(h) > 0.0).all():
        raise ValueError(f"{path.name}: the rating must rise in flow and level")
    return q, h


def sheet_value(cells: Mapping[tuple[int, int], float | str], label: str) -> list[float]:
    """The numbers on the first row with a number below the cell starting with ``label``."""
    for (row, col), value in sorted(cells.items()):
        if col == 0 and isinstance(value, str) and value.lower().startswith(label.lower()):
            for below in range(row + 1, row + 4):
                numbers = [v for (r, _c), v in sorted(cells.items()) if r == below]
                floats = [float(v) for v in numbers if isinstance(v, float)]
                if floats:
                    return floats
    raise ValueError(f"no number under {label!r}")


@dataclass(frozen=True)
class Structures:
    culvert_xy: tuple[float, float]
    culvert_diameter_m: float
    culvert_length_m: float
    culvert_invert_m: float
    bridge_xy: tuple[float, float]
    bridge_width_m: float
    bridge_invert_m: float


def read_structures(folder: Path) -> Structures:
    culvert = read_xls_cells(folder / CULVERT_FILE)
    bridge = read_xls_cells(folder / BRIDGE_FILE)
    cx, cy = sheet_value(culvert, "X")[:2]
    bx, by = sheet_value(bridge, "X")[:2]
    return Structures(
        culvert_xy=(cx, cy),
        culvert_diameter_m=sheet_value(culvert, "Diametre")[0],
        culvert_length_m=sheet_value(culvert, "length")[0],
        culvert_invert_m=sheet_value(culvert, "Invert")[0],
        bridge_xy=(bx, by),
        bridge_width_m=sheet_value(bridge, "Total width")[0],
        bridge_invert_m=sheet_value(bridge, "Invert")[0],
    )


@dataclass(frozen=True)
class Raster:
    """A raster with ascending axes: ``z[j, i]`` is the cell whose lower-left corner is
    ``(x0 + i * cell, y0 + j * cell)``; NODATA is NaN."""

    x0: float
    y0: float
    cell: float
    z: NDArray[np.float32]


def read_dem(path: Path, cache: Path | None = None) -> Raster:
    """An ESRI ASCII raster, read once and kept as ``.npy`` beside ``cache``."""
    header: dict[str, float] = {}
    with path.open("rb") as f:
        for _ in range(6):
            key, value = f.readline().split()
            header[key.decode().lower()] = float(value)
        body_at = f.tell()
    nx, ny = int(header["ncols"]), int(header["nrows"])
    if cache is not None and cache.exists():
        z = np.load(cache)
    else:
        with path.open("rb") as f:
            f.seek(body_at)
            values = np.fromstring(f.read().decode("ascii"), dtype=np.float32, sep=" ")
        if values.size != nx * ny:
            raise ValueError(f"{path.name}: {values.size} values for {ny} x {nx}")
        z = np.flipud(values.reshape(ny, nx)).copy()
        z[z == np.float32(header["nodata_value"])] = np.nan
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, z)
    return Raster(header["xllcorner"], header["yllcorner"], header["cellsize"], z)


@dataclass(frozen=True)
class Test7Data:
    sections: dict[str, Section]
    locations: list[tuple[str, float, float]]
    banks: list[Breakline]
    embankments: list[Breakline]
    outlines: list[NDArray[np.float64]]
    points: dict[str, tuple[float, float]]
    inflow: tuple[NDArray[np.float64], NDArray[np.float64]]
    rating: tuple[NDArray[np.float64], NDArray[np.float64]]
    structures: Structures
    spacing: dict[str, float] = field(default_factory=dict[str, float])


def read_data(folder: Path) -> Test7Data:
    embankments = [
        Breakline(b.name, drop_point(b.xyz, OMITTED_POINT))
        for b in read_breaklines(folder / FP_FILE)
    ]
    return Test7Data(
        sections=read_sections(folder / XS_FILE),
        locations=read_locations(folder / LOC_FILE),
        banks=read_breaklines(folder / BANK_FILE),
        embankments=embankments,
        outlines=read_polylines(folder / OUTER_FILE),
        points=read_points(folder / OUTPUT_FILE),
        inflow=read_inflow(folder / INFLOW_FILE),
        rating=read_rating(folder / RATING_FILE),
        structures=read_structures(folder),
        spacing=read_spacing(folder / LOC_FILE),
    )


def drop_point(xyz: NDArray[np.float64], xy: tuple[float, float]) -> NDArray[np.float64]:
    """``xyz`` without the vertex within 0.5 m of ``xy`` (unchanged when none is)."""
    keep = np.hypot(xyz[:, 0] - xy[0], xyz[:, 1] - xy[1]) > 0.5
    return xyz[keep]


# ── Geometry ────────────────────────────────────────────────────────────────


def catmull_rom(points: NDArray[np.float64], k: int, t: NDArray[np.float64]) -> NDArray[np.float64]:
    """The centripetal-free (uniform) Catmull-Rom curve between ``points[k]`` and
    ``points[k + 1]`` at parameters ``t`` in [0, 1]; the ends repeat their point."""
    p0 = points[max(k - 1, 0)]
    p1, p2 = points[k], points[k + 1]
    p3 = points[min(k + 2, len(points) - 1)]
    t = t[:, None]
    return 0.5 * (
        2.0 * p1
        + (p2 - p0) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t**2
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t**3
    )


def bank_tops(section: Section) -> tuple[int, int]:
    """Indices of the highest located point on each side of the thalweg.

    The extensions without coordinates (M030, M031) are not banks: they reach across the
    strip of floodplain to the hillside, which the DEM holds.
    """
    located = np.flatnonzero(np.isin(np.arange(section.z.size), section_located(section)))
    deepest = int(located[np.argmin(section.z[located])])
    left = located[located <= deepest]
    right = located[located >= deepest]
    return int(left[np.argmax(section.z[left])]), int(right[np.argmax(section.z[right])])


def section_located(section: Section) -> NDArray[np.int64]:
    """Indices of the points the file gave coordinates for: up to the last chainage on the
    line between the first and last of them (``read_sections`` fills the others)."""
    return np.flatnonzero(section.located)


def bank_width(section: Section) -> float:
    """Chainage between the section's bank tops [m]."""
    a, b = bank_tops(section)
    return float(section.chainage[b] - section.chainage[a])


def section_middle(section: Section) -> tuple[float, float]:
    """Halfway between the section's bank tops."""
    a, b = bank_tops(section)
    return (0.5 * float(section.x[a] + section.x[b]), 0.5 * float(section.y[a] + section.y[b]))


def section_offsets(
    section: Section, centre: tuple[float, float], samples: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The section between its bank tops, resampled at ``samples`` points: the first half
    from the left bank top to the deepest point, the second half on to the right bank
    top, so that blending two sections pairs thalweg with thalweg. Offset length and
    angle from ``centre``, and bed."""
    a, b = bank_tops(section)
    m = a + int(np.argmin(section.z[a : b + 1]))
    c = section.chainage
    s = np.linspace(0.0, 1.0, samples)
    at = np.where(
        s <= 0.5, c[a] + (c[m] - c[a]) * (2.0 * s), c[m] + (c[b] - c[m]) * (2.0 * s - 1.0)
    )
    span = slice(a, b + 1)
    x = np.interp(at, c[span], section.x[span]) - centre[0]
    y = np.interp(at, c[span], section.y[span]) - centre[1]
    z = np.interp(at, c[span], section.z[span])
    return np.hypot(x, y), np.arctan2(y, x), z


# The river's centreline follows the water the LiDAR left out: every SNAP_STEP_M along
# the Catmull-Rom curve, a line across it out to SNAP_REACH_M each side finds the gaps
# (NODATA) of the 1 m DEM; the middle of the gap nearest the curve, at least
# SNAP_MIN_RUN_M long and at most SNAP_MAX_RUN_WIDTHS times the wider of the two
# sections' bank-top widths, its middle at most SNAP_MAX_SHIFT_WIDTHS of that width from
# the curve, is the centre there. The points are then smoothed over
# SNAP_SMOOTH of them. Where the DEM has no such gap (it holds a water level at M030 and
# M031, ends at y 237 000, and joins the marina between M044 and M045 to the river) the
# curve stays.
SNAP_STEP_M = 20.0
SNAP_REACH_M = 120.0
SNAP_MIN_RUN_M = 15.0
SNAP_MAX_RUN_WIDTHS = 1.5
SNAP_MAX_SHIFT_WIDTHS = 0.6
SNAP_SMOOTH = 5


def dem_at(dem: Raster, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """The DEM's value at points (NaN outside it or on NODATA)."""
    i = np.floor((x - dem.x0) / dem.cell).astype(np.int64)
    j = np.floor((y - dem.y0) / dem.cell).astype(np.int64)
    ok = (i >= 0) & (i < dem.z.shape[1]) & (j >= 0) & (j < dem.z.shape[0])
    out = np.full(x.shape, np.nan)
    out[ok] = dem.z[j[ok], i[ok]]
    return out


def gap_middle(
    offsets: NDArray[np.float64],
    missing: NDArray[np.bool_],
    min_run: float,
    max_run: float = np.inf,
    max_shift: float = np.inf,
) -> float | None:
    """The middle offset of the run of ``missing`` nearest offset 0 that is ``min_run`` to
    ``max_run`` long and has its middle within ``max_shift`` of 0; None when there is
    none."""
    edges = np.diff(np.concatenate([[0], missing.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    best: float | None = None
    for a, b in zip(starts, ends, strict=True):
        middle = 0.5 * float(offsets[a] + offsets[b])
        if not min_run <= offsets[b] - offsets[a] <= max_run or abs(middle) > max_shift:
            continue
        if a <= int(np.argmin(np.abs(offsets))) <= b:
            return middle
        if best is None or abs(middle) < abs(best):
            best = middle
    return best


def centre_paths(
    sections: Mapping[str, Section],
    locations: Sequence[tuple[str, float, float]],
    dem: Raster | None = None,
) -> list[NDArray[np.float64]]:
    """The centreline between each pair of consecutive sections, as a polyline from one
    section's anchor to the next's: the Catmull-Rom curve through the sections' middles,
    snapped onto the DEM's gap along the river when ``dem`` is given.

    The snap moves the sections' own points too (all but M013 and M054), so a section
    whose surveyed line lies beside the channel the LiDAR shows is moved across onto it;
    ``blended_sections`` places each section's shape around its anchor.
    """
    centres = np.array([section_middle(sections[name]) for name, _x, _y in locations])
    pieces: list[NDArray[np.float64]] = []
    limits: list[float] = []
    for k in range(len(locations) - 1):
        length = float(np.hypot(*(centres[k + 1] - centres[k])))
        t = np.linspace(0.0, 1.0, max(3, int(np.ceil(length / SNAP_STEP_M)) + 1))
        pieces.append(catmull_rom(centres, k, t))
        width = max(bank_width(sections[locations[k + d][0]]) for d in (0, 1))
        limits.append(width)
    if dem is None:
        return pieces
    # One polyline, the sections' points shared: section k is point starts[k].
    starts = np.concatenate([[0], np.cumsum([p.shape[0] - 1 for p in pieces])])
    line = np.vstack([pieces[0], *[p[1:] for p in pieces[1:]]])
    width_at = np.concatenate([np.repeat(limits, [p.shape[0] - 1 for p in pieces]), [limits[-1]]])
    tangent = np.gradient(line, axis=0)
    tangent /= np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    offsets = np.arange(-SNAP_REACH_M, SNAP_REACH_M + 0.5, 1.0)
    snapped = line.copy()
    for j in range(1, line.shape[0] - 1):
        nx, ny = -tangent[j, 1], tangent[j, 0]
        z = dem_at(dem, line[j, 0] + offsets * nx, line[j, 1] + offsets * ny)
        middle = gap_middle(
            offsets,
            np.isnan(z),
            SNAP_MIN_RUN_M,
            SNAP_MAX_RUN_WIDTHS * float(width_at[j]),
            SNAP_MAX_SHIFT_WIDTHS * float(width_at[j]),
        )
        if middle is not None:
            snapped[j] = line[j] + middle * np.array([nx, ny])
    smooth = snapped.copy()
    half = SNAP_SMOOTH // 2
    for j in range(1, line.shape[0] - 1):
        lo, hi = max(0, j - half), min(line.shape[0], j + half + 1)
        smooth[j] = snapped[lo:hi].mean(axis=0)
    return [smooth[starts[k] : starts[k + 1] + 1] for k in range(len(pieces))]


def along_path(path: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points of a polyline at fractions ``t`` of its length."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    u = s / s[-1]
    return np.column_stack([np.interp(t, u, path[:, 0]), np.interp(t, u, path[:, 1])])


def blended_sections(
    sections: Mapping[str, Section],
    locations: Sequence[tuple[str, float, float]],
    spacing: float,
    samples: int = SECTION_SAMPLES,
    extend: float = 0.0,
    paths: Sequence[NDArray[np.float64]] | None = None,
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
    """The river's sections between consecutive cross-sections, as x, y, z each.

    The centreline is ``paths`` (``centre_paths``; by default the Catmull-Rom curve
    through the sections' middles, halfway between the bank tops). Sections ``spacing``
    apart or closer along it are each the blend of
    their two neighbours: offsets from the middle in length and (unwrapped) angle, bed in
    elevation, all linear in the curve's parameter. Past M013 and M054 the end section
    continues straight for ``extend`` metres, so the open boundaries lie clear of it.
    """
    centres = np.array([section_middle(sections[name]) for name, _x, _y in locations])
    if paths is None:
        paths = centre_paths(sections, locations)
    for k in range(len(locations) - 1):
        a = section_offsets(sections[locations[k][0]], tuple(centres[k]), samples)
        b = section_offsets(sections[locations[k + 1][0]], tuple(centres[k + 1]), samples)
        angle_b = a[1] + np.angle(np.exp(1j * (b[1] - a[1])))
        length = float(np.sum(np.hypot(*np.diff(paths[k], axis=0).T)))
        steps = max(2, int(np.ceil(length / spacing)) + 1)
        t = np.linspace(0.0, 1.0, steps)
        if k < len(locations) - 2:
            t = t[:-1]
        curve = along_path(paths[k], t)
        for j, tj in enumerate(t):
            r = (1.0 - tj) * a[0] + tj * b[0]
            phi = (1.0 - tj) * a[1] + tj * angle_b
            yield (
                curve[j, 0] + r * np.cos(phi),
                curve[j, 1] + r * np.sin(phi),
                (1.0 - tj) * a[2] + tj * b[2],
            )
    for k in (0, len(locations) - 1):
        section = sections[locations[k][0]]
        r, phi, z = section_offsets(section, tuple(centres[k]), samples)
        out = end_direction(sections, locations, at_end=k > 0)
        for e in np.arange(spacing, extend + 0.5 * spacing, spacing):
            yield (
                centres[k, 0] + out[0] * e + r * np.cos(phi),
                centres[k, 1] + out[1] * e + r * np.sin(phi),
                z,
            )


def river_samples(
    sections: Mapping[str, Section],
    locations: Sequence[tuple[str, float, float]],
    spacing: float,
    samples: int = SECTION_SAMPLES,
    extend: float = 0.0,
    paths: Sequence[NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Every bed point of ``blended_sections``: x, y, z."""
    parts = list(blended_sections(sections, locations, spacing, samples, extend, paths))
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    z = np.concatenate([p[2] for p in parts])
    return x, y, z


def thalweg_strip(
    sections: Mapping[str, Section],
    locations: Sequence[tuple[str, float, float]],
    spacing: float,
    half_width: float,
    samples: int = SECTION_SAMPLES,
    extend: float = 0.0,
    paths: Sequence[NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The bed points of ``blended_sections`` within ``half_width`` (along the section)
    of each section's deepest point: a strip along the thalweg."""
    xs: list[NDArray[np.float64]] = []
    ys: list[NDArray[np.float64]] = []
    zs: list[NDArray[np.float64]] = []
    for x, y, z in blended_sections(sections, locations, spacing, samples, extend, paths):
        along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        keep = np.abs(along - along[int(np.argmin(z))]) <= half_width
        xs.append(x[keep])
        ys.append(y[keep])
        zs.append(z[keep])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)


def end_direction(
    sections: Mapping[str, Section],
    locations: Sequence[tuple[str, float, float]],
    *,
    at_end: bool,
) -> tuple[float, float]:
    """Unit vector out of the river at its upstream end (M013) or downstream end (M054)."""
    a, b = (locations[-1][0], locations[-2][0]) if at_end else (locations[0][0], locations[1][0])
    (ax, ay), (bx, by) = section_middle(sections[a]), section_middle(sections[b])
    norm = float(np.hypot(ax - bx, ay - by))
    return ((ax - bx) / norm, (ay - by) / norm)


def floodplain_polygons(
    outlines: Sequence[NDArray[np.float64]],
    banks: Sequence[Breakline],
    sections: Mapping[str, Section],
) -> list[NDArray[np.float64]]:
    """FP1, FP2, FP3 (each outer polyline closed along the nearest bank breakline) and the
    strip between FP1 and FP3 that the M030 and M031 sections reach across."""
    polygons: list[NDArray[np.float64]] = []
    for outline in outlines:
        bank = min(banks, key=lambda b: _end_gap(outline, b.xyz[:, :2]))
        line = bank.xyz[:, :2]
        if np.hypot(*(line[0] - outline[-1])) > np.hypot(*(line[-1] - outline[-1])):
            line = line[::-1]
        polygons.append(np.vstack([outline, line]))
    fp1 = min(outlines, key=lambda o: -float(o[:, 1].max()))
    fp3 = min(outlines, key=lambda o: float(o[:, 1].min()))
    ring: list[tuple[float, float]] = [tuple(fp3[1]), tuple(fp3[0])]
    for name in ("M031", "M030"):
        section = sections[name]
        top = bank_tops(section)[1]
        ring.append((float(section.x[top]), float(section.y[top])))
    ring += [tuple(p) for p in fp1[-3:-1][::-1]]
    ring += [(float(sections[n].x[-1]), float(sections[n].y[-1])) for n in ("M030", "M031")]
    strip = np.array(ring, dtype=np.float64)
    polygons.append(strip)
    return polygons


def _end_gap(outline: NDArray[np.float64], line: NDArray[np.float64]) -> float:
    """How far the ends of ``line`` are from the ends of ``outline`` (either way round)."""
    a, b = outline[0], outline[-1]
    straight = np.hypot(*(a - line[0])) + np.hypot(*(b - line[-1]))
    crossed = np.hypot(*(a - line[-1])) + np.hypot(*(b - line[0]))
    return float(min(straight, crossed))


def inside_polygon(
    x: NDArray[np.float64], y: NDArray[np.float64], polygon: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Even-odd test of points against a closed polygon (the last vertex joins the first)."""
    inside = np.zeros(x.shape, dtype=np.bool_)
    px, py = polygon[:, 0], polygon[:, 1]
    qx, qy = np.roll(px, 1), np.roll(py, 1)
    for k in range(polygon.shape[0]):
        crosses = (py[k] > y) != (qy[k] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = (qx[k] - px[k]) * (y - py[k]) / (qy[k] - py[k]) + px[k]
        inside ^= crosses & (x < at)
    return inside


def densify(xyz: NDArray[np.float64], step: float) -> NDArray[np.float64]:
    """Points of a 3D polyline no more than ``step`` apart, elevation linear along it."""
    out: list[NDArray[np.float64]] = []
    for a, b in itertools.pairwise(xyz):
        n = max(1, int(np.ceil(float(np.hypot(*(b[:2] - a[:2]))) / step)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(a + (b - a) * t)
    out.append(xyz[-1:])
    return np.vstack(out)


@dataclass(frozen=True)
class Grid:
    """The model grid: bed per cell, NaN outside the model; row-major from the south-west.

    ``river`` marks cells whose bed came from the cross-sections (Manning 0.028);
    ``floodplain`` the cells of the floodplain polygons and the M030 strip with DEM data.
    """

    x0: float
    y0: float
    dx: float
    bed: NDArray[np.float64]
    river: NDArray[np.bool_]
    floodplain: NDArray[np.bool_]
    # Cells a breakline raised, and the openings and drain cut afterwards.
    crest: NDArray[np.bool_]
    cut: NDArray[np.bool_]
    # Which floodplain polygon (1, 2, 3; 4 the M030 strip) each cell is in, 0 for none.
    zone: NDArray[np.int8]
    # Where each section's middle lies in the model (``centre_paths`` may move it across
    # onto the channel); empty: where the section file puts it.
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict[str, tuple[float, float]])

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
        i = int(np.floor((x - self.x0) / self.dx))
        j = int(np.floor((y - self.y0) / self.dx))
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise ValueError(f"({x}, {y}) is outside the grid")
        return j, i

    def contains(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which points lie on the grid (``flat_of`` wraps the others into other rows)."""
        i = np.floor((x - self.x0) / self.dx)
        j = np.floor((y - self.y0) / self.dx)
        return (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)

    def flat_of(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.int64]:
        i = np.floor((x - self.x0) / self.dx).astype(np.int64)
        j = np.floor((y - self.y0) / self.dx).astype(np.int64)
        return j * self.nx + i


def block_mean(
    dem: Raster, x0: float, y0: float, dx: float, nx: int, ny: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean of the DEM's finite pixels per grid cell, and the share of finite pixels."""
    factor = round(dx / dem.cell)
    if abs(factor * dem.cell - dx) > 1e-9:
        raise ValueError("the grid spacing must be a whole number of DEM pixels")
    i0 = round((x0 - dem.x0) / dem.cell)
    j0 = round((y0 - dem.y0) / dem.cell)
    big = np.full((ny * factor, nx * factor), np.nan, dtype=np.float32)
    src_j = slice(max(j0, 0), min(j0 + ny * factor, dem.z.shape[0]))
    src_i = slice(max(i0, 0), min(i0 + nx * factor, dem.z.shape[1]))
    big[src_j.start - j0 : src_j.stop - j0, src_i.start - i0 : src_i.stop - i0] = dem.z[
        src_j, src_i
    ]
    blocks = big.reshape(ny, factor, nx, factor)
    finite = np.isfinite(blocks)
    count = finite.sum(axis=(1, 3))
    total = np.where(finite, blocks, 0.0).astype(np.float64).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    return np.where(count > 0, mean, np.nan), count / float(factor * factor)


def build_grid(data: Test7Data, dem: Raster, dx: float) -> Grid:
    """River from the sections, floodplains from the DEM, breaklines and openings on top."""
    paths = centre_paths(data.sections, data.locations, dem)
    rx, ry, rz = river_samples(
        data.sections, data.locations, dx / SECTION_STEPS, extend=EXTEND_CELLS * dx, paths=paths
    )
    polygons = floodplain_polygons(data.outlines, data.banks, data.sections)
    all_x = np.concatenate([rx, *[p[:, 0] for p in polygons]])
    all_y = np.concatenate([ry, *[p[:, 1] for p in polygons]])
    x0 = float(np.floor(all_x.min() / dx) * dx) - dx
    y0 = float(np.floor(all_y.min() / dx) * dx) - dx
    nx = int(np.ceil((all_x.max() - x0) / dx)) + 1
    ny = int(np.ceil((all_y.max() - y0) / dx)) + 1
    shell = Grid(
        x0,
        y0,
        dx,
        np.zeros((ny, nx)),
        np.zeros((ny, nx), np.bool_),
        np.zeros((ny, nx), np.bool_),
        np.zeros((ny, nx), np.bool_),
        np.zeros((ny, nx), np.bool_),
        np.zeros((ny, nx), np.int8),
    )

    # River: the mean of the section samples in each cell.
    flat = shell.flat_of(rx, ry)
    count = np.bincount(flat, minlength=nx * ny)
    total = np.bincount(flat, weights=rz, minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        river_bed = np.where(count > 0, total / count, np.nan).reshape(ny, nx)

    dem_bed, dem_share = block_mean(dem, x0, y0, dx, nx, ny)
    cx, cy = shell.centres()
    zone = np.zeros((ny, nx), dtype=np.int8)
    for k, polygon in enumerate(polygons):
        zone[(zone == 0) & inside_polygon(cx, cy, polygon)] = k + 1
    floodplain = (zone > 0) & (dem_share >= 0.5)
    # In a polygon but without DEM: river the sections did not reach (a bend's outer
    # bank); it takes the nearest river cell's bed.
    gap = (zone > 0) & ~floodplain
    bed = np.where(floodplain, dem_bed, river_bed)
    river = np.isfinite(river_bed) & ~floodplain
    if gap.any():
        bed[gap] = nearest_value(river_bed, gap, dx)
        river |= gap
    # Thalweg: a strip one cell wide along each section's deepest point, its mean bed per
    # cell where that is lower. A face takes the higher bed of its two cells, so a deep
    # thread one cell wide that runs diagonally has no deep face; the strip keeps it
    # 4-connected (THALWEG_STRIP_CELLS).
    if THALWEG_STRIP_CELLS > 0.0:
        tx, ty, tz = thalweg_strip(
            data.sections,
            data.locations,
            dx / SECTION_STEPS,
            0.5 * THALWEG_STRIP_CELLS * dx,
            extend=EXTEND_CELLS * dx,
            paths=paths,
        )
        tflat = shell.flat_of(tx, ty)
        tcount = np.bincount(tflat, minlength=nx * ny)
        ttotal = np.bincount(tflat, weights=tz, minlength=nx * ny)
        with np.errstate(invalid="ignore", divide="ignore"):
            strip = np.where(tcount > 0, ttotal / tcount, np.nan).reshape(ny, nx)
        lower = np.isfinite(strip) & ~(bed <= strip)
        bed[lower] = strip[lower]
        river |= lower
        floodplain &= ~lower
    crest = np.zeros((ny, nx), dtype=np.bool_)
    # A bank cell that neither the sections nor a polygon reached joins the model: the
    # bank is where river and floodplain meet.
    fallback = np.where(np.isfinite(dem_bed), dem_bed, river_bed)
    for line in data.banks:
        raise_cells(bed, crest, shell, line.xyz, fallback=fallback, keep=river, beside=floodplain)
    for line in data.embankments:
        raise_cells(bed, crest, shell, line.xyz)
    holes = fill_holes(bed, river | crest)
    if holes.any():
        bed[holes] = np.where(
            np.isfinite(dem_bed[holes]), dem_bed[holes], nearest_value(river_bed, holes, dx)
        )
        river |= holes & ~np.isfinite(dem_bed)
        floodplain |= holes & np.isfinite(dem_bed)
    cut = np.zeros((ny, nx), dtype=np.bool_)
    anchors = {
        name: (float(p[0, 0]), float(p[0, 1]))
        for (name, _x, _y), p in zip(data.locations, paths, strict=False)
    }
    anchors[data.locations[-1][0]] = (float(paths[-1][-1, 0]), float(paths[-1][-1, 1]))
    grid = Grid(x0, y0, dx, bed, river, floodplain, crest, cut, zone, anchors)
    carve_openings(grid, data)
    return grid


def nearest_value(
    values: NDArray[np.float64], where: NDArray[np.bool_], dx: float
) -> NDArray[np.float64]:
    """For each ``where`` cell, the finite ``values`` cell nearest to it."""
    jj, ii = np.nonzero(np.isfinite(values))
    tj, ti = np.nonzero(where)
    out = np.empty(tj.size)
    for k in range(tj.size):
        d2 = (jj - tj[k]) ** 2 + (ii - ti[k]) ** 2
        best = int(np.argmin(d2))
        out[k] = values[jj[best], ii[best]]
    del dx
    return out


def raise_cells(
    bed: NDArray[np.float64],
    crest: NDArray[np.bool_],
    grid: Grid,
    xyz: NDArray[np.float64],
    *,
    fallback: NDArray[np.float64] | None = None,
    keep: NDArray[np.bool_] | None = None,
    beside: NDArray[np.bool_] | None = None,
) -> None:
    """Raise every cell a breakline crosses to the line's elevation nearest its centre.

    Inactive cells stay out, unless ``fallback`` gives them a bed: then they join at the
    higher of it and the line. A ``keep`` cell more than ``KEEP_DEPTH_M`` below the line
    (river bed the line lies over, a cell off) is left as it is, and its ``beside``
    4-neighbours (floodplain) are raised in its place, so the crest has no gap.
    """
    dense = densify(xyz, grid.dx / 20.0)
    dense = dense[grid.contains(dense[:, 0], dense[:, 1])]
    flat = grid.flat_of(dense[:, 0], dense[:, 1])
    cx, cy = grid.centres()
    d2 = (dense[:, 0] - cx.ravel()[flat]) ** 2 + (dense[:, 1] - cy.ravel()[flat]) ** 2
    order = np.lexsort((d2, flat))
    first = np.ones(order.size, dtype=np.bool_)
    first[1:] = flat[order][1:] != flat[order][:-1]
    cells = flat[order][first]
    z = dense[order][first, 2]
    view = bed.reshape(-1)
    if fallback is not None:
        spare = fallback.reshape(-1)[cells]
        join = ~np.isfinite(view[cells])
        view[cells[join]] = np.where(np.isfinite(spare[join]), spare[join], z[join])
    if keep is not None and beside is not None:
        deep = keep.reshape(-1)[cells] & (view[cells] < z - KEEP_DEPTH_M)
        moved: list[tuple[int, float]] = []
        for cell, level in zip(cells[deep], z[deep], strict=True):
            j, i = divmod(int(cell), grid.nx)
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c, d = j + dj, i + di
                if 0 <= c < grid.ny and 0 <= d < grid.nx and beside[c, d]:
                    moved.append((c * grid.nx + d, float(level)))
        cells, z = cells[~deep], z[~deep]
        if moved:
            cells = np.concatenate([cells, np.array([m[0] for m in moved], dtype=np.int64)])
            z = np.concatenate([z, np.array([m[1] for m in moved])])
    ok = np.isfinite(view[cells])
    np.maximum.at(view, cells[ok], z[ok])
    crest.reshape(-1)[cells[ok]] = True


def fill_holes(bed: NDArray[np.float64], wet_side: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Inactive cells with two or more 4-neighbours in ``wet_side`` (river or crest cells):
    the gaps a staircase leaves between the river and its bank."""
    pad = np.pad(wet_side, 1)
    neighbours = pad[:-2, 1:-1].astype(np.int8) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
    return ~np.isfinite(bed) & (neighbours >= 2)


def carve_openings(grid: Grid, data: Test7Data) -> None:
    """The A4104 opening, the sluice and its drain to the river (in place)."""
    s = data.structures
    bed = grid.bed
    line = next(b for b in data.embankments if b.name.endswith(" 7")).xyz
    dense = densify(line, grid.dx / 20.0)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense[:, :2], axis=0).T))])
    at = along[int(np.argmin(np.hypot(dense[:, 0] - s.bridge_xy[0], dense[:, 1] - s.bridge_xy[1])))]
    span = np.abs(along - at) <= 0.5 * s.bridge_width_m
    for f in np.unique(grid.flat_of(dense[span, 0], dense[span, 1])):
        j, i = divmod(int(f), grid.nx)
        if np.isfinite(bed[j, i]):
            bed[j, i] = s.bridge_invert_m
            grid.cut[j, i] = True
    # Sluice: its cell, then a straight drain to the deepest river cell of M030.
    m030 = data.sections["M030"]
    deepest = int(np.argmin(m030.z))
    target = (float(m030.x[deepest]), float(m030.y[deepest]))
    n = 200
    xs = np.linspace(SLUICE_POINT[0], target[0], n)
    ys = np.linspace(SLUICE_POINT[1], target[1], n)
    for f in np.unique(grid.flat_of(xs, ys)):
        j, i = divmod(int(f), grid.nx)
        # The drain joins cells no polygon or section reached: it is the path itself.
        if not np.isfinite(bed[j, i]) or bed[j, i] > SLUICE_INVERT_M or grid.crest[j, i]:
            bed[j, i] = SLUICE_INVERT_M
            grid.cut[j, i] = True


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


# ── Boundaries, culvert, phases ─────────────────────────────────────────────

# An open stretch takes the boundary edges whose midpoints lie this many cells from a
# line through the midpoints of the faces it should take; the next face is half a cell
# or more away.
OPEN_TOLERANCE_CELLS = 0.05
INFLOW = "inflow"
OUTLET = "outlet"


def section_line(section: Section) -> list[tuple[float, float]]:
    """The section's line from bank top to bank top."""
    a, b = bank_tops(section)
    return [(float(section.x[a]), float(section.y[a])), (float(section.x[b]), float(section.y[b]))]


def boundary_faces(
    grid: Grid,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """World midpoints (x, y) and outward unit normals (nx, ny) of the faces between an
    active cell and the outside."""
    act = np.pad(grid.active, 1)
    core = act[1:-1, 1:-1]
    cx, cy = grid.centres()
    half = 0.5 * grid.dx
    parts: list[tuple[NDArray[np.float64], ...]] = []
    for dj, di in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        outside = core & ~act[1 + dj : act.shape[0] - 1 + dj, 1 + di : act.shape[1] - 1 + di]
        n = int(outside.sum())
        parts.append(
            (
                cx[outside] + di * half,
                cy[outside] + dj * half,
                np.full(n, float(di)),
                np.full(n, float(dj)),
            )
        )
    mx, my, nx, ny = (np.concatenate([p[k] for p in parts]) for k in range(4))
    return mx, my, nx, ny


def distance_to_line(
    x: NDArray[np.float64], y: NDArray[np.float64], line: Sequence[tuple[float, float]]
) -> NDArray[np.float64]:
    best = np.full(x.shape, np.inf)
    for (ax, ay), (bx, by) in itertools.pairwise(line):
        vx, vy = bx - ax, by - ay
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - ax - t * vx, y - ay - t * vy))
    return best


def end_faces(grid: Grid, data: Test7Data, *, at_end: bool) -> NDArray[np.float64]:
    """Midpoints (k, 2) of the faces that close the river's extension past M013 or M054,
    ordered across the river: outward faces (normal along the river's way out) whose
    midpoints lie in the extension's last cell of length."""
    name = data.locations[-1 if at_end else 0][0]
    centre = np.array(section_middle(data.sections[name]))
    out = np.array(end_direction(data.sections, data.locations, at_end=at_end))
    mx, my, nx, ny = boundary_faces(grid)
    along = (mx - centre[0]) * out[0] + (my - centre[1]) * out[1]
    across = -(mx - centre[0]) * out[1] + (my - centre[1]) * out[0]
    half_width = 0.5 * float(np.ptp(np.array(section_line(data.sections[name])), axis=0).max())
    pick = (
        (nx * out[0] + ny * out[1] > 0.1)
        & (along > (EXTEND_CELLS - 1.5) * grid.dx)
        & (np.abs(across) <= half_width + 2.0 * grid.dx)
    )
    order = np.argsort(across[pick])
    return np.column_stack([mx[pick][order], my[pick][order]])


def open_boundaries(grid: Grid, data: Test7Data) -> list[OpenBoundary]:
    """The inflow past M013 and the outlet past M054, in the mesh's local coordinates: a
    line through the midpoints of the faces ``end_faces`` picks, with a tolerance that
    takes those faces and no others."""
    out: list[OpenBoundary] = []
    for name, at_end in ((INFLOW, False), (OUTLET, True)):
        faces = end_faces(grid, data, at_end=at_end)
        if faces.shape[0] == 0:
            raise ValueError(f"no boundary faces close the river for the {name}")
        if faces.shape[0] == 1:
            faces = np.vstack([faces, faces + 1e-3])
        local = [(float(x - grid.x0), float(y - grid.y0)) for x, y in faces]
        out.append(OpenBoundary(name, local, OPEN_TOLERANCE_CELLS * grid.dx))
    return out


def open_face_counts(grid: Grid, data: Test7Data) -> dict[str, int]:
    """How many boundary faces each open stretch takes (the workflow's rule: midpoint
    within the tolerance of the line)."""
    mx, my, _nx, _ny = boundary_faces(grid)
    counts: dict[str, int] = {}
    for boundary in open_boundaries(grid, data):
        line = [(x + grid.x0, y + grid.y0) for x, y in boundary.line]
        counts[boundary.name] = int((distance_to_line(mx, my, line) <= boundary.tolerance_m).sum())
    return counts


def culvert_row(grid: Grid, data: Test7Data, ids: Mapping[int, int]) -> dict[str, str]:
    """The Pool Brook links-file row: from the river cell nearest the culvert to the
    nearest floodplain-3 cell that is not a crest, in local coordinates."""
    s = data.structures
    cx, cy = grid.centres()
    d2 = (cx - s.culvert_xy[0]) ** 2 + (cy - s.culvert_xy[1]) ** 2
    ends: list[tuple[int, float, float]] = []
    for allowed in (grid.river & ~grid.crest, grid.floodplain & (grid.zone == 3) & ~grid.crest):
        flat = int(np.argmin(np.where(allowed, d2, np.inf)))
        j, i = divmod(flat, grid.nx)
        ends.append((ids[flat], float(cx[j, i] - grid.x0), float(cy[j, i] - grid.y0)))
    (inlet, ix, iy), (outlet, ox, oy) = ends
    return {
        "link": "0",
        "kind": "culvert",
        "source_id": "1",
        "inlet_id": str(inlet),
        "inlet_x": f"{ix:.3f}",
        "inlet_y": f"{iy:.3f}",
        "outlet_id": str(outlet),
        "outlet_x": f"{ox:.3f}",
        "outlet_y": f"{oy:.3f}",
        "invert_in": f"{s.culvert_invert_m:g}",
        "invert_out": f"{s.culvert_invert_m:g}",
        "length_m": f"{s.culvert_length_m:g}",
        "shape": "circular",
        "diameter_m": f"{s.culvert_diameter_m:g}",
        "barrels": "1",
        "manning_n": f"{CULVERT_N:g}",
        "ke": f"{CULVERT_KE:g}",
        "flap": "0",
    }


def phase_means(
    t: NDArray[np.float64], q: NDArray[np.float64], edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Mean of the linear interpolation of (t, q) over each interval of ``edges``."""
    knots = np.union1d(edges, t[(t > edges[0]) & (t < edges[-1])])
    values = np.interp(knots, t, q)
    cumulative = np.concatenate(
        [[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(knots))]
    )
    at_edges = np.interp(edges, knots, cumulative)
    return np.diff(at_edges) / np.diff(edges)


def build_phases(data: Test7Data, t_end_s: float, phase_s: float) -> list[SimulationPhase]:
    """One phase per ``phase_s``: the inflow's mean over it, the outlet stage a placeholder
    that ``Controller`` replaces from the rating."""
    n = round(t_end_s / phase_s)
    if n < 1 or abs(n * phase_s - t_end_s) > 1e-6:
        raise ValueError("the run's end must be a whole number of phases")
    edges = np.arange(n + 1, dtype=np.float64) * phase_s
    flows = phase_means(*data.inflow, edges)
    return [
        SimulationPhase(
            phase_s, [], {INFLOW: Inflow(float(q), INFLOW_SLOPE), OUTLET: Stage(INITIAL_LEVEL_M)}
        )
        for q in flows
    ]


def rating_level(q: float, rating: tuple[NDArray[np.float64], NDArray[np.float64]]) -> float:
    """The rating's level for a flow, linear between rows and beyond the last two."""
    flows, levels = rating
    if q <= flows[-1]:
        return float(np.interp(max(q, 0.0), flows, levels))
    slope = (levels[-1] - levels[-2]) / (flows[-1] - flows[-2])
    return float(levels[-1] + slope * (q - flows[-1]))


# The outlet stage moves this share of the way from where it is to the rating's level of
# the outflow just measured, each phase. With the full step (1.0) the 10 m run
# oscillated phase by phase between 17 and 27 h (8.3 to 12.2 m): the measured outflow
# answers a stage change by more than the rating's slope allows (loop gain about 1.2,
# results.md). A share s is stable for a gain below 2 / s - 1.
RATING_RELAXATION = 0.5


# ── Run ─────────────────────────────────────────────────────────────────────


@dataclass
class Controller:
    """Wraps the solver: imposes the rating at the outlet and folds the samples.

    Before each phase the workflow sets the open conditions (the outlet a placeholder
    ``Stage``); ``run`` measures the discharge out of the outlet over the previous phase,
    ramps the outlet's stage over this phase from where it ended towards the rating's
    level for that discharge (``relaxation`` of the way), and then runs the phase. Every other attribute is the solver's.
    """

    inner: Any
    rating: tuple[NDArray[np.float64], NDArray[np.float64]]
    outlet_index: int
    cells: NDArray[np.int64]
    n: int
    first_flow: float
    relaxation: float = RATING_RELAXATION
    frame_every_s: float = 0.0
    times: list[float] = field(default_factory=list[float])
    h: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    hu: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    hv: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    peak_h: NDArray[np.float32] = field(default_factory=lambda: np.zeros(0, np.float32))
    peak_speed: NDArray[np.float32] = field(default_factory=lambda: np.zeros(0, np.float32))
    arrival_s: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    frames: list[NDArray[np.float32]] = field(default_factory=list["NDArray[np.float32]"])
    frame_times: list[float] = field(default_factory=list[float])
    # Per phase: start [s], measured outflow of the previous phase [m^3/s], stage at the
    # start and at the end [m].
    rating_log: list[tuple[float, float, float, float]] = field(
        default_factory=list[tuple[float, float, float, float]]
    )
    _conditions: tuple[NDArray[np.uint32], NDArray[np.float32], NDArray[np.float32]] | None = None
    _last: tuple[float, float] = (0.0, 0.0)
    _stage_end: float = INITIAL_LEVEL_M

    def __post_init__(self) -> None:
        self.peak_h = np.zeros(self.n, np.float32)
        self.peak_speed = np.zeros(self.n, np.float32)
        self.arrival_s = np.full(self.n, np.inf)

    def set_open_conditions(
        self,
        kinds: NDArray[np.uint32],
        values: NDArray[np.float32],
        rates: NDArray[np.float32] | None = None,
    ) -> None:
        zero = np.zeros(kinds.size, np.float32)
        self._conditions = (kinds.copy(), values.copy(), zero if rates is None else rates.copy())

    def run(self, **kwargs: Any) -> tuple[list[Any], list[float], list[Any], list[Any]]:
        if self._conditions is None:
            raise RuntimeError("no open conditions were set before the phase")
        resume = bool(kwargs.get("resume", False))
        t0 = float(kwargs["t_start"]) if resume else 0.0
        t1 = float(kwargs["t_end"])
        start = self._stage_end
        if resume:
            out = float(self.inner.download_open_volumes()[self.outlet_index, 0])
            flow = (out - self._last[1]) / (t0 - self._last[0])
            target = start + self.relaxation * (rating_level(flow, self.rating) - start)
        else:
            # No outflow has been measured yet: the rating's level of the first inflow.
            out, flow = 0.0, float("nan")
            target = rating_level(self.first_flow, self.rating)
        kinds, values, rates = (a.copy() for a in self._conditions)
        stage = kinds == OPEN_STAGE
        bed = INITIAL_LEVEL_M - values[stage].astype(np.float64)
        values[stage] = (start - bed).astype(np.float32)
        rates[stage] = np.float32((target - start) / (t1 - t0))
        self.inner.set_open_conditions(kinds, values, rates)
        self.rating_log.append((t0, flow, start, target))
        result = self.inner.run(**kwargs)
        self.fold(result[0], result[1], result[2], result[3])
        self._last = (t0, out)
        self._stage_end = target
        return [], [], [], []

    def fold(
        self,
        snapshots: Sequence[NDArray[np.float32]],
        times: Sequence[float],
        hu: Sequence[NDArray[np.float32]],
        hv: Sequence[NDArray[np.float32]],
    ) -> None:
        for snap, t, u, v in zip(snapshots, times, hu, hv, strict=True):
            if self.times and float(t) <= self.times[-1] + 1e-9:
                continue
            np.maximum(self.peak_h, snap, out=self.peak_h)
            wet = snap > WET_DEPTH_M
            speed = np.where(wet, np.hypot(u, v) / np.maximum(snap, WET_DEPTH_M), 0.0)
            np.maximum(self.peak_speed, speed.astype(np.float32), out=self.peak_speed)
            new = wet & ~np.isfinite(self.arrival_s)
            self.arrival_s[new] = float(t)
            self.times.append(float(t))
            self.h.append(snap[self.cells].copy())
            self.hu.append(u[self.cells].copy())
            self.hv.append(v[self.cells].copy())
            if self.frame_every_s > 0.0:
                k = float(t) / self.frame_every_s
                if abs(k - round(k)) < 1e-6:
                    self.frames.append(np.array(snap, dtype=np.float32, copy=True))
                    self.frame_times.append(float(t))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass(frozen=True)
class Model:
    """A grid written out for the workflow: mesh, links file, solver-order maps."""

    grid: Grid
    mesh_path: Path
    links_path: Path
    flat: NDArray[np.int64]  # mesh file row -> grid flat index
    depth0: NDArray[np.float32]  # mesh file order
    locations: dict[str, tuple[float, float]]


def write_model(grid: Grid, data: Test7Data, work_dir: Path) -> Model:
    work_dir.mkdir(parents=True, exist_ok=True)
    verts, quads, flat = grid_mesh(grid)
    bed = grid.bed.ravel()[flat]
    manning = np.where(grid.river.ravel()[flat], N_RIVER, N_FLOODPLAIN)
    ids = np.arange(flat.size, dtype=np.int64)
    mesh_path = work_dir / f"test7-dx{grid.dx:g}.parquet"
    write_mesh_parquet(mesh_path, verts, quads, bed.astype(np.float32), manning, ids=ids)
    row = culvert_row(grid, data, {int(f): int(k) for k, f in enumerate(flat)})
    links_path = work_dir / f"test7-dx{grid.dx:g}.links.csv"
    with links_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    depth0 = np.maximum(INITIAL_LEVEL_M - bed, 0.0).astype(np.float32)
    locations = dict(data.points)
    # A section's level is read at its thalweg cell (the location point of the 1D file
    # can fall on the bank).
    cx, cy = grid.centres()
    cells = thalweg_cells(grid, data)
    locations.update(
        {
            name: (float(cx.ravel()[cells[name]]), float(cy.ravel()[cells[name]]))
            for name in OUTPUT_SECTIONS
        }
    )
    return Model(grid, mesh_path, links_path, flat, depth0, locations)


@dataclass(frozen=True)
class RunSpec:
    dx: float
    phase_s: float = PHASE_S
    scheme: str = "fv1_heun"

    @property
    def label(self) -> str:
        suffix = "" if self.phase_s == PHASE_S else f"-phase{self.phase_s:g}"
        order = order_suffix(self.scheme)
        return f"dx{self.dx:g}{order}{suffix}"


def run_specs(dxs: Sequence[float], schemes: Sequence[str], phase_s: float) -> list[RunSpec]:
    """The first of each list, then one factor varied at a time around it."""
    base = RunSpec(dxs[0], phase_s, schemes[0])
    specs = [base]
    specs += [RunSpec(dx, phase_s, base.scheme) for dx in dxs[1:]]
    specs += [RunSpec(base.dx, phase_s, r) for r in schemes[1:]]
    return specs


def run_case(
    model: Model,
    data: Test7Data,
    spec: RunSpec,
    *,
    t_end_s: float,
    cfl: float | None = None,
    flux: str = "hllc",
    frame_every_s: float = 0.0,
) -> dict[str, Any]:
    grid = model.grid
    zeros = np.zeros_like(model.depth0)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(model.mesh_path),
            # A grid made here from the EA data: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=N_FLOODPLAIN,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=DT_MAX_S,
            cfl_interval=1,
            cfl=cfl,
            progress=False,
            scheme=spec.scheme,
            flux=flux,
            track_clamp_mass=True,
            capture_momentum_snapshots=True,
            open_boundaries=open_boundaries(grid, data),
            links_source=str(model.links_path),
            initial_state_source={"h": model.depth0, "hu": zeros, "hv": zeros},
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
    solver_flat = row * grid.nx + col
    if np.unique(solver_flat).size != model.flat.size or not grid.active.ravel()[solver_flat].all():
        raise RuntimeError("solver cells do not map one-to-one onto the active grid cells")
    where = np.full(grid.nx * grid.ny, -1, dtype=np.int64)
    where[solver_flat] = np.arange(solver_flat.size)
    cells = np.array([nearest_active(grid, where, x, y) for x, y in model.locations.values()])
    controller = Controller(
        workflow.solver,
        data.rating,
        outlet_index=1,
        cells=cells,
        n=solver_flat.size,
        first_flow=float(data.inflow[1][0]),
        frame_every_s=frame_every_s,
    )
    cast("Any", workflow).solver = controller
    phases = build_phases(data, t_end_s, spec.phase_s)
    start = time.perf_counter()
    result = workflow.run(phases)
    wall_s = time.perf_counter() - start

    area = grid.dx * grid.dx
    volume0 = float(model.depth0.astype(np.float64).sum() * area)
    open_m3 = {k: v[-1].tolist() for k, v in result.boundary_volumes_m3.items()}
    links = None if result.link_volumes_m3 is None else result.link_volumes_m3[-1, 0].tolist()
    return {
        "spec": spec,
        "times_s": np.asarray(controller.times, dtype=np.float64),
        "h": np.stack(controller.h).astype(np.float64),
        "hu": np.stack(controller.hu).astype(np.float64),
        "hv": np.stack(controller.hv).astype(np.float64),
        "point_bed_m": np.asarray(geom.zb, dtype=np.float64)[cells],
        "point_cells": cells,
        "peak_h": controller.peak_h.copy(),
        "peak_speed": controller.peak_speed.copy(),
        "arrival_s": controller.arrival_s.copy(),
        "h_final": result.h_final,
        "bed_solver": np.asarray(geom.zb, dtype=np.float64),
        "solver_flat": solver_flat,
        "volume_initial_m3": volume0,
        "volume_final_m3": result.volume_final_m3,
        "open_m3": open_m3,
        "inflow_prescribed_m3": prescribed_inflow_m3(phases),
        "culvert_m3": links,
        "culvert_peak_m3s": None if result.link_peak_m3s is None else result.link_peak_m3s.tolist(),
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "steps": result.steps_total,
        "wall_s": wall_s,
        "cells": int(solver_flat.size),
        "rating_log": np.asarray(controller.rating_log, dtype=np.float64),
        "frames": controller.frames,
        "frame_times_s": controller.frame_times,
    }


def prescribed_inflow_m3(phases: Sequence[SimulationPhase]) -> float:
    """The volume the phases' inflows put in: discharge times duration, summed."""
    total = 0.0
    for phase in phases:
        condition = phase.boundaries[INFLOW]
        if isinstance(condition, Inflow):
            total += condition.discharge_m3s * phase.duration_s
    return total


def nearest_active(grid: Grid, where: NDArray[np.int64], x: float, y: float) -> int:
    """Solver index of the cell holding a point; the nearest active cell when it is a wall."""
    j, i = grid.cell_of(x, y)
    flat = j * grid.nx + i
    if where[flat] >= 0:
        return int(where[flat])
    cx, cy = grid.centres()
    d2 = np.where(grid.active, (cx - x) ** 2 + (cy - y) ** 2, np.inf)
    return int(where[int(np.argmin(d2))])


# ── The packages' final extent (SC120002 Fig 4.39) ─────────────────────────

EXTENT_DATASET = "ea-test6a-lab"
EXTENT_ZIP = "LIT_8570_a3d694.zip"
EXTENT_PDF = "SC120002 report.pdf"
# The six panels of Fig 4.39 (p. 93) in the pinned PDF, known by their pixel size (each
# size occurs once among its JPEG images): package, (width, height).
EXTENT_PANELS = (
    ("InfoWorks ICM", (301, 737)),
    ("ISIS 2D", (302, 738)),
    ("MIKE FLOOD", (300, 738)),
    ("TUFLOW", (300, 739)),
    ("XPSTORM", (302, 741)),
    ("SOBEK", (329, 883)),
)
# A pixel is water when its channels spread this much (the colour scale); the terrain
# and the river are grey. A marker dot is a 3 x 3 block of pixels darker than DARK.
COLOUR_SPREAD = 60
DARK = 90
# A marker matches an output point when it lies this many pixels from its place.
MATCH_PX = 6.0
EXTENT_DX_M = 20.0
EXTENT_MAJORITY = 4


def jpeg_streams(pdf: bytes) -> dict[tuple[int, int], list[bytes]]:
    """The raw bytes of a PDF's DCT (JPEG) image streams, by (width, height)."""
    out: dict[tuple[int, int], list[bytes]] = {}
    for match in re.finditer(rb"\d+ 0 obj\s*<<(.*?)>>\s*stream(?:\r\n|\n|\r)", pdf, re.S):
        head = match.group(1)
        width = re.search(rb"/Width (\d+)", head)
        height = re.search(rb"/Height (\d+)", head)
        if b"DCTDecode" not in head or width is None or height is None:
            continue
        size = (int(width.group(1)), int(height.group(1)))
        out.setdefault(size, []).append(pdf[match.end() : pdf.find(b"endstream", match.end())])
    return out


def marker_dots(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Centres (k, 2: column, row) of the black marker dots: blobs of 3 x 3 dark blocks."""
    dark = image.max(axis=2) < DARK
    pad = np.pad(dark, 1)
    core = np.ones(dark.shape, dtype=np.bool_)
    for dj in (0, 1, 2):
        for di in (0, 1, 2):
            core &= pad[dj : dj + dark.shape[0], di : di + dark.shape[1]]
    seen = np.zeros(core.shape, dtype=np.bool_)
    centres: list[tuple[float, float]] = []
    for j0, i0 in zip(*np.nonzero(core), strict=True):
        if seen[j0, i0]:
            continue
        stack = [(int(j0), int(i0))]
        seen[j0, i0] = True
        members: list[tuple[int, int]] = []
        while stack:
            j, i = stack.pop()
            members.append((j, i))
            for c in range(j - 1, j + 2):
                for d in range(i - 1, i + 2):
                    if (
                        0 <= c < core.shape[0]
                        and 0 <= d < core.shape[1]
                        and core[c, d]
                        and not seen[c, d]
                    ):
                        seen[c, d] = True
                        stack.append((c, d))
        if len(members) >= 2:
            rows, cols = zip(*members, strict=True)
            centres.append((float(np.mean(cols)), float(np.mean(rows))))
    return np.array(centres, dtype=np.float64).reshape(-1, 2)


def register_panel(
    dots: NDArray[np.float64], points: NDArray[np.float64]
) -> tuple[float, float, float, int, float]:
    """Pixel = (a + s X, c - s Y) fitted to the marker dots: (a, c, s, matched, rms px).

    Every pair of dots is tried as the first and last output point; the pair that puts
    the most points on dots seeds a least-squares fit over the points that match.
    """
    best = (-1, 0.0, 0.0, 0.0)
    first, last = points[0], points[-1]
    for u in range(dots.shape[0]):
        for v in range(dots.shape[0]):
            if dots[v, 1] <= dots[u, 1] + 50.0:
                continue
            s = (dots[v, 1] - dots[u, 1]) / (first[1] - last[1])
            a, c = dots[u, 0] - s * first[0], dots[u, 1] + s * first[1]
            pred = np.column_stack([a + s * points[:, 0], c - s * points[:, 1]])
            d2 = ((pred[:, None, :] - dots[None, :, :]) ** 2).sum(axis=2).min(axis=1)
            n = int((d2 < MATCH_PX**2).sum())
            if n > best[0]:
                best = (n, a, c, s)
    _n, a, c, s = best
    for _ in range(3):
        pred = np.column_stack([a + s * points[:, 0], c - s * points[:, 1]])
        d2 = ((pred[:, None, :] - dots[None, :, :]) ** 2).sum(axis=2)
        nearest = d2.argmin(axis=1)
        ok = np.sqrt(d2[np.arange(points.shape[0]), nearest]) < MATCH_PX
        rows = np.zeros((2 * int(ok.sum()), 3))
        rhs = np.zeros(2 * int(ok.sum()))
        rows[0::2, 0], rows[0::2, 2], rhs[0::2] = 1.0, points[ok, 0], dots[nearest[ok], 0]
        rows[1::2, 1], rows[1::2, 2], rhs[1::2] = 1.0, -points[ok, 1], dots[nearest[ok], 1]
        a, c, s = (float(v) for v in np.linalg.lstsq(rows, rhs, rcond=None)[0])
    pred = np.column_stack([a + s * points[:, 0], c - s * points[:, 1]])
    d2 = ((pred[:, None, :] - dots[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    ok = d2 < MATCH_PX**2
    return a, c, s, int(ok.sum()), float(np.sqrt(d2[ok].mean())) if ok.any() else float("nan")


def wet_cells(
    image: NDArray[np.uint8], transform: tuple[float, float, float], grid: Grid
) -> NDArray[np.bool_]:
    """Grid cells at least half of whose pixels are water, in floodplains 1 to 3."""
    a, c, s = transform
    wet = (image.max(axis=2).astype(np.int16) - image.min(axis=2)) > COLOUR_SPREAD
    jj, ii = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    x, y = (ii - a) / s, (c - jj) / s
    col = np.floor((x - grid.x0) / grid.dx).astype(np.int64)
    row = np.floor((y - grid.y0) / grid.dx).astype(np.int64)
    ok = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
    flat = (row * grid.nx + col)[ok]
    total = np.bincount(flat, minlength=grid.nx * grid.ny)
    water = np.bincount(flat, weights=wet[ok].astype(np.float64), minlength=grid.nx * grid.ny)
    cells = ((total > 0) & (water >= 0.5 * total)).reshape(grid.ny, grid.nx)
    return cells & (grid.zone >= 1) & (grid.zone <= 3)


@dataclass(frozen=True)
class ExtentMaps:
    """The packages' final wet cells on the 20 m comparison grid, and how they were read."""

    grid: Grid
    masks: dict[str, NDArray[np.bool_]]
    registration: dict[str, dict[str, float]]

    @property
    def majority(self) -> NDArray[np.bool_]:
        count = np.sum([m.astype(np.int8) for m in self.masks.values()], axis=0)
        return count >= EXTENT_MAJORITY


def read_extent_maps(
    pdf: bytes, grid: Grid, points: Mapping[str, tuple[float, float]]
) -> ExtentMaps:
    from io import BytesIO

    from PIL import Image

    xy = np.array([points[f"P{k}"] for k in range(1, len(points) + 1)], dtype=np.float64)
    streams = jpeg_streams(pdf)
    masks: dict[str, NDArray[np.bool_]] = {}
    registration: dict[str, dict[str, float]] = {}
    for name, size in EXTENT_PANELS:
        found = streams.get(size, [])
        if len(found) != 1:
            raise ValueError(
                f"the PDF has {len(found)} JPEG images of {size[0]} x {size[1]} ({name})"
            )
        image = np.asarray(Image.open(BytesIO(found[0])).convert("RGB"), dtype=np.uint8)
        a, c, s, matched, rms = register_panel(marker_dots(image), xy)
        if matched < xy.shape[0] - 2:
            raise ValueError(f"{name}: only {matched} of {xy.shape[0]} output points found")
        masks[name] = wet_cells(image, (a, c, s), grid)
        registration[name] = {"m_per_px": 1.0 / s, "matched": matched, "rms_px": rms}
    return ExtentMaps(grid, masks, registration)


def load_extent_maps(grid: Grid, points: Mapping[str, tuple[float, float]]) -> ExtentMaps | None:
    """The packages' maps from the pinned SC120002 PDF, None (with a note) when absent."""
    try:
        folder = require(EXTENT_DATASET, EXTENT_ZIP).parent
    except MissingDataError as exc:
        print(f"final extent not compared: {exc}", file=sys.stderr)
        return None
    pdf_path = folder / EXTENT_PDF
    if pdf_path.exists():
        pdf = pdf_path.read_bytes()
    else:
        with zipfile.ZipFile(folder / EXTENT_ZIP) as archive:
            pdf = archive.read(EXTENT_PDF)
    return read_extent_maps(pdf, grid, points)


def csi(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else float("nan")


def model_wet_on(compare: Grid, grid: Grid, depth: NDArray[np.float64]) -> NDArray[np.bool_]:
    """A (ny, nx) depth raster of ``grid`` as wet cells of the ``compare`` grid: wet where at
    least half of the model's cells inside are ``WET_DEPTH_M`` deep, floodplains 1-3."""
    cx, cy = grid.centres()
    active = np.isfinite(depth)
    inside = compare.contains(cx[active], cy[active])
    flat = compare.flat_of(cx[active], cy[active])
    total = np.bincount(flat[inside], minlength=compare.nx * compare.ny)
    wet = np.bincount(
        flat[inside],
        weights=(depth[active][inside] >= WET_DEPTH_M).astype(float),
        minlength=compare.nx * compare.ny,
    )
    cells = ((total > 0) & (wet >= 0.5 * total)).reshape(compare.ny, compare.nx)
    return cells & (compare.zone >= 1) & (compare.zone <= 3)


def extent_values(
    compare: Grid, wet: NDArray[np.bool_], majority: NDArray[np.bool_]
) -> dict[tuple[str, str], float]:
    area = compare.dx * compare.dx / 1e6
    values = {
        (f"FP{k}", "final_wet_area_km2"): float((wet & (compare.zone == k)).sum() * area)
        for k in (1, 2, 3)
    }
    values[("FP1-3", "final_csi")] = csi(wet, majority)
    return values


# ── The 1D check: steady backwater through the sections ────────────────────

GRAVITY = 9.81
STEP_SAMPLES = 3000


def section_props(section: Section, level: float, n: float = N_RIVER) -> tuple[float, float]:
    """Flow area [m^2] and Manning conveyance [m^3/s] of a section between its bank tops
    at ``level``, with the specification's glass walls above them."""
    a, b = bank_tops(section)
    c = np.linspace(section.chainage[a], section.chainage[b], STEP_SAMPLES)
    z = np.interp(c, section.chainage[a : b + 1], section.z[a : b + 1])
    depth = np.maximum(level - z, 0.0)
    step = c[1] - c[0]
    area = float(depth.sum() * step)
    # A segment wet at one end only counts its wet part (linear bed between samples).
    rise = np.abs(np.diff(z))
    deeper = np.maximum(depth[1:], depth[:-1])
    both = (depth[1:] > 0.0) & (depth[:-1] > 0.0)
    share = np.where(both, 1.0, np.minimum(deeper / np.maximum(rise, 1e-12), 1.0))
    wetted = float(np.sum(np.hypot(step, rise) * share))
    wetted += max(level - z[0], 0.0) + max(level - z[-1], 0.0)
    if area <= 0.0 or wetted <= 0.0:
        return 0.0, 0.0
    return area, area * (area / wetted) ** (2.0 / 3.0) / n


def standard_step(data: Test7Data, flow: float) -> dict[str, float]:
    """Steady 1D levels at every section for ``flow``, from the rating's level at M054
    upstream by the energy equation (mean conveyance of the two sections, no expansion
    losses), over the 1D model's section spacing. A check of the river data and the
    rating, independent of the 2D grid."""
    names = [name for name, _x, _y in data.locations]
    level = rating_level(flow, data.rating)
    levels = {names[-1]: level}
    for k in range(len(names) - 1, 0, -1):
        down, up = data.sections[names[k]], data.sections[names[k - 1]]
        length = data.spacing[names[k - 1]]
        area_d, conv_d = section_props(down, level)
        energy = level + (flow / area_d) ** 2 / (2.0 * GRAVITY)
        guess = level
        for _ in range(100):
            area_u, conv_u = section_props(up, guess)
            if area_u <= 0.0:
                guess += 0.5
                continue
            slope = (flow / (0.5 * (conv_u + conv_d))) ** 2
            new = energy + slope * length - (flow / area_u) ** 2 / (2.0 * GRAVITY)
            if abs(new - guess) < 1e-5:
                guess = new
                break
            guess = 0.5 * (guess + new)
        level = guess
        levels[names[k - 1]] = level
    return {name: levels[name] for name in names}


def thalweg_cells(grid: Grid, data: Test7Data) -> dict[str, int]:
    """Per section, the flat index of the lowest active cell within one cell of its
    deepest point (moved with the section's anchor): where the 2D river's level is read
    for the profile and the section gauges."""
    out: dict[str, int] = {}
    for name, _x, _y in data.locations:
        section = data.sections[name]
        deepest = int(np.argmin(section.z))
        middle = section_middle(section)
        ax, ay = grid.anchors.get(name, middle)
        x = float(section.x[deepest]) + ax - middle[0]
        y = float(section.y[deepest]) + ay - middle[1]
        j, i = grid.cell_of(x, y)
        best, where = np.inf, j * grid.nx + i
        for c in range(max(j - 1, 0), min(j + 2, grid.ny)):
            for d in range(max(i - 1, 0), min(i + 2, grid.nx)):
                if np.isfinite(grid.bed[c, d]) and grid.bed[c, d] < best:
                    best, where = float(grid.bed[c, d]), c * grid.nx + d
        out[name] = where
    return out


def river_profile(model: Model, data: Test7Data, run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Bed, peak and final level of the 2D river at every section, with the 1D steady
    level at the final inflow (the run ends at 200 m^3/s, nearly steady)."""
    grid = model.grid
    flat = cast("NDArray[np.int64]", run["solver_flat"])
    bed = to_raster(grid, flat, run["bed_solver"]).ravel()
    peak = to_raster(grid, flat, run["peak_h"]).ravel()
    final = to_raster(grid, flat, run["h_final"]).ravel()
    steady = standard_step(data, float(data.inflow[1][-1]))
    along = 0.0
    rows: list[dict[str, Any]] = []
    for name, cell in thalweg_cells(grid, data).items():
        rows.append(
            {
                "section": name,
                "distance_m": along,
                "bed_m": float(bed[cell]),
                "peak_level_m": float(bed[cell] + peak[cell]),
                "final_level_m": float(bed[cell] + final[cell]),
                "steady_1d_final_m": steady[name],
                "final_minus_1d_m": float(bed[cell] + final[cell] - steady[name]),
            }
        )
        along += data.spacing[name]
    return rows


def plot_profile(
    profiles: Mapping[str, Sequence[Mapping[str, Any]]], bands: Sequence[Band], out_path: Path
) -> None:
    """The river's long section: bed, 2D peak and final levels, 1D steady level."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(12, 5))
    first = next(iter(profiles.values()))
    km = np.array([r["distance_m"] for r in first]) / 1000.0
    ax.plot(km, [r["bed_m"] for r in first], color="0.5", lw=1, label="2D thalweg cell bed")
    ax.plot(
        km,
        [r["steady_1d_final_m"] for r in first],
        "k--",
        lw=1.2,
        label="1D steady, final inflow (standard step)",
    )
    for label, rows in profiles.items():
        line = ax.plot(km, [r["peak_level_m"] for r in rows], lw=1.2, label=f"{label} peak")[0]
        ax.plot(
            km,
            [r["final_level_m"] for r in rows],
            lw=1.0,
            ls=":",
            color=line.get_color(),
            label=f"{label} at the end",
        )
    where = {r["section"]: r["distance_m"] / 1000.0 for r in first}
    for band in bands:
        if band.point in where and band.quantity in ("peak_level_m", "level_m"):
            colour = "tab:green" if band.quantity == "peak_level_m" else "tab:olive"
            ax.plot([where[band.point]] * 2, [band.low, band.high], color=colour, lw=4)
    ax.set_xlabel("distance downstream of M013 [km]")
    ax.set_ylabel("level [m]")
    ax.set_title("EA Test 7 river; green: package peak envelope, olive: envelope at 40 h")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


# ── Evaluation ──────────────────────────────────────────────────────────────


def to_raster(
    grid: Grid, solver_flat: NDArray[np.int64], values: NDArray[Any]
) -> NDArray[np.float64]:
    raster = np.full(grid.nx * grid.ny, np.nan)
    raster[solver_flat] = values
    return raster.reshape(grid.ny, grid.nx)


def series(model: Model, run: Mapping[str, Any]) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Level, depth and speed every output interval at each output location."""
    h = cast("NDArray[np.float64]", run["h"])
    speed = np.where(
        h > WET_DEPTH_M, np.hypot(run["hu"], run["hv"]) / np.maximum(h, WET_DEPTH_M), 0.0
    )
    bed = cast("NDArray[np.float64]", run["point_bed_m"])
    return {
        name: {"level": bed[k] + h[:, k], "depth": h[:, k], "speed": speed[:, k]}
        for k, name in enumerate(model.locations)
    }


def rating_residual(
    run: Mapping[str, Any], rating: tuple[NDArray[np.float64], NDArray[np.float64]]
) -> dict[str, float]:
    """How far the outlet's stage over each phase was from the rating's level of the flow
    that left in that phase (measured at the next phase's start)."""
    log = cast("NDArray[np.float64]", run["rating_log"])
    if log.shape[0] < 3:
        return {"max_m": float("nan"), "rms_m": float("nan"), "after_6h_max_m": float("nan")}
    mean_stage = 0.5 * (log[1:-1, 2] + log[1:-1, 3])
    wanted = np.array([rating_level(q, rating) for q in log[2:, 1]])
    error = np.abs(mean_stage - wanted)
    late = log[1:-1, 0] >= 6 * 3600.0
    return {
        "max_m": float(error.max()),
        "rms_m": float(np.sqrt(np.mean(error**2))),
        "after_6h_max_m": float(error[late].max()) if late.any() else float("nan"),
    }


def evaluate(
    model: Model,
    data: Test7Data,
    run: Mapping[str, Any],
    bands: Sequence[Band],
    extent: ExtentMaps | None,
) -> dict[str, Any]:
    """The numbers of one run: its balance and health, its value for each band (NaN where
    it has none; the extent's are None without the packages' maps), the table of points,
    the long section and the rating's residual. No verdicts: those are in the checks."""
    label = cast("RunSpec", run["spec"]).label
    times = cast("NDArray[np.float64]", run["times_s"])
    by_name = series(model, run)
    extent_now: dict[tuple[str, str], float] = {}
    final_depth = to_raster(model.grid, run["solver_flat"], run["h_final"])
    if extent is not None:
        wet = model_wet_on(extent.grid, model.grid, final_depth)
        extent_now = extent_values(extent.grid, wet, extent.majority)
    values: list[float | None] = []
    for band in bands:
        if band.quantity in EXTENT_QUANTITIES:
            values.append(extent_now.get((band.point, band.quantity)))
        elif band.point in by_name:
            s = by_name[band.point]
            values.append(
                band_value(band, times, level=s["level"], depth=s["depth"], speed=s["speed"])
            )
        else:
            values.append(float("nan"))
    table = [
        {
            "run": label,
            "point": name,
            "bed_m": float(s["level"][0] - s["depth"][0]),
            "peak_level_m": float(s["level"].max()),
            "peak_time_h": float(times[int(np.argmax(s["level"]))] / 3600.0),
            "level_40h_m": float(np.interp(144000.0, times, s["level"])),
            "final_level_m": float(s["level"][-1]),
            "peak_speed_ms": float(s["speed"].max()),
        }
        for name, s in by_name.items()
    ]

    h_final = np.asarray(run["h_final"], dtype=np.float64)
    open_m3 = cast("dict[str, list[float]]", run["open_m3"])
    through = sum(v[1] - v[0] for v in open_m3.values())
    balance = run["volume_final_m3"] - run["volume_initial_m3"] - through - run["clamp_m3"]
    scale = run["volume_initial_m3"] + open_m3[INFLOW][1]
    inflow_rel = (open_m3[INFLOW][1] - run["inflow_prescribed_m3"]) / run["inflow_prescribed_m3"]
    correctness = {
        "case": label,
        "volume_initial_m3": run["volume_initial_m3"],
        "volume_final_m3": run["volume_final_m3"],
        "inflow_in_m3": open_m3[INFLOW][1],
        "inflow_prescribed_m3": run["inflow_prescribed_m3"],
        "inflow_rel_error": inflow_rel,
        "outlet_out_m3": open_m3[OUTLET][0],
        "outlet_in_m3": open_m3[OUTLET][1],
        "culvert_m3": run["culvert_m3"],
        "culvert_peak_m3s": run["culvert_peak_m3s"],
        "clamp_m3": run["clamp_m3"],
        "volume_balance_m3": balance,
        "volume_balance_rel": balance / scale,
        "min_depth_m": float(h_final.min()),
        "finite": bool(np.isfinite(h_final).all()),
    }
    return {
        "correctness": correctness,
        "values": values,
        "points": table,
        "profile": river_profile(model, data, run),
        "rating": rating_residual(run, data.rating),
    }


# ── Checks ──────────────────────────────────────────────────────────────────

EXTENT_QUANTITIES = ("final_wet_area_km2", "final_csi")
_DOC_70 = "docs/implementation/70-ea-test7/results.md"

# The river is 2D on a regular grid here and 1D in the test. The value is the peak level
# at section M015 [m] of the first-order run at 20 m.
RIVER_TOO_HIGH = Explanation(
    what="The river stands 1 to 4 m above every package, at its peak and at 40 h.",
    why="A regular grid without subgrid terrain cannot carry this channel: it is 50 to "
    "110 m wide, 2.5 to 5.5 cells at 20 m, and runs diagonally across the grid in long "
    "stretches, so it becomes a staircase of cells, each face at the higher bed of its "
    "two cells. The excess follows the grid (10 m takes off 1.2 m on average, the "
    "second-order scheme about 0.5 m), and a 1D standard step through the same sections "
    "with the same rating and roughness gives the packages' levels. The remedy is a 1D "
    "river linked to the 2D floodplain or subgrid face conveyance: deferred, it changes "
    "the solver.",
    documented_in=f"{_DOC_70}#43-the-fixed-geometry-did-not-lower-the-levels",
    value_when_written=18.960,
    written_on="2026-12-28",
    tolerance=0.05,  # the reading uncertainty of the level bands
)
# The value is the peak level at floodplain point 2 [m], first order at 20 m.
FLOODPLAIN_PEAK_TOO_HIGH = Explanation(
    what="The floodplain's peak level is 1.2 to 1.9 m above every package.",
    why="The floodplains fill from a river that runs 1 to 4 m too high, because a regular "
    "grid cannot carry the channel (see the river sections). Their end state is set by "
    "their spill crests, not by the river, and is checked on its own.",
    documented_in=f"{_DOC_70}#5-levels-against-the-packages-and-hec-ras-report-only",
    value_when_written=14.640,
    written_on="2026-12-28",
    tolerance=0.05,
)
FIRST_ORDER_20M = "dx20"
SECOND_ORDER_20M = "dx20-muscl_heun"
# run -> (point, quantity, time of a level or None) -> the run's value [m] when the
# explanation was written. First order: the validation run of 2026-12-28. Second order:
# the run of December 2026 on the code before the merge (scheme then named muscl), the
# only one there is; a value that has moved since shows as "moved".
RIVER_LEVELS: dict[str, dict[tuple[str, str, float | None], float]] = {
    FIRST_ORDER_20M: {
        ("M015", "peak_level_m", None): 18.960,
        ("M025", "peak_level_m", None): 14.670,
        ("M035", "peak_level_m", None): 14.472,
        ("M045", "peak_level_m", None): 13.744,
        ("M015", "level_m", 144000.0): 14.089,
        ("M025", "level_m", 144000.0): 13.252,
        ("M035", "level_m", 144000.0): 12.741,
        ("M045", "level_m", 144000.0): 12.022,
    },
    SECOND_ORDER_20M: {
        ("M015", "peak_level_m", None): 16.968,
        ("M025", "peak_level_m", None): 14.391,
        ("M035", "peak_level_m", None): 14.175,
        ("M045", "peak_level_m", None): 13.545,
        ("M015", "level_m", 144000.0): 13.546,
        ("M025", "level_m", 144000.0): 12.882,
        ("M035", "level_m", 144000.0): 12.188,
        ("M045", "level_m", 144000.0): 11.290,
    },
}
FLOODPLAIN_PEAKS: dict[str, dict[str, float]] = {
    FIRST_ORDER_20M: {
        "P2": 14.640, "P3": 14.635, "P4": 14.626, "P5": 14.622, "P6": 14.619, "P8": 14.536,
        "P9": 14.496, "P11": 14.491, "P12": 14.428, "P14": 14.451, "P17": 14.422,
    },
    SECOND_ORDER_20M: {
        "P2": 14.348, "P3": 14.343, "P4": 14.331, "P5": 14.324, "P6": 14.319, "P8": 14.233,
        "P9": 14.189, "P11": 14.191, "P12": 14.130, "P14": 14.155, "P17": 14.127,
    },
}  # fmt: skip
# Not explained, because no cause is recorded: the time of the peak at M045, the levels
# of the floodplain points while they drain (40 h and 70 h), and the final levels at
# points 1 and 7 (effort 70 names the one-cell sluice drain beside point 1's and says the
# cause was not isolated).
GRID_REASON = (
    "a sensitivity run on another grid than the 20 m the specification asks for, made to "
    "show what the cell size moves; the run at 20 m is the one judged"
)
ONE_PACKAGE_REASON = (
    "the peak at point 1 is known from HEC-RAS alone (RD-51 Fig 108; the report shows no "
    "plot of point 1), read with an error of 0.03 m: one package's value is no spread "
    "that a run can be inside or outside of"
)
EXTENT_NOT_READ = (
    "the packages' final-depth maps were not read: the SC120002 PDF of the dataset "
    f"`{EXTENT_DATASET}` is not fetched (`just benchmark-data {EXTENT_DATASET}`)"
)


def explanation_of(label: str, band: Band) -> Explanation | None:
    """The written explanation of a band's failure in a run, if there is one."""
    key = (band.point, band.quantity, band.t_s if np.isfinite(band.t_s) else None)
    river = RIVER_LEVELS.get(label, {}).get(key)
    if river is not None:
        return RIVER_TOO_HIGH.at(river)
    if band.quantity == "peak_level_m":
        peak = FLOODPLAIN_PEAKS.get(label, {}).get(band.point)
        if peak is not None:
            return FLOODPLAIN_PEAK_TOO_HIGH.at(peak)
    return None


def run_checks(
    label: str,
    dx: float,
    correctness: Mapping[str, Any],
    bands: Sequence[Band],
    values: Sequence[float | None],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run. No solver.

    ``correctness`` and ``values`` are ``evaluate``'s: a value of None is an extent value
    that could not be computed because the packages' maps were not read.
    """
    items = health_checks(
        label,
        finite=bool(correctness["finite"]),
        min_depth_m=float(correctness["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(correctness["volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-5 of the initial volume plus the inflow, the limit of effort 70: "
        "the change of volume equals what crossed the two open edges (the culvert moves "
        "water inside the mesh)",
    )
    prescribed = float(correctness["inflow_prescribed_m3"])
    tolerance = INFLOW_VOLUME_RTOL * prescribed
    items.append(
        check_range(
            f"{label}/inflow_volume_m3",
            "volume that entered through the upstream boundary",
            float(correctness["inflow_in_m3"]),
            prescribed - tolerance,
            prescribed + tolerance,
            basis="the volume under the published hydrograph (Test7-USInflow.csv), to "
            "1e-6: each phase runs at the hydrograph's mean over the phase, which holds "
            "the volume exactly; the same limit as the inflow of EA Tests 5 and 8A",
            run=label,
            unit="m³",
            reference=prescribed,
            reference_name="Test7-USInflow.csv",
            kind="health",
        )
    )
    judged = dx == JUDGED_DX_M
    for band, value in zip(bands, values, strict=True):
        if value is None:
            start, end = band.window
            window = (
                "" if end is None else f"@{end:g}s" if start is None else f"@{start:g}-{end:g}s"
            )
            items.append(
                NotChecked(
                    f"{label}/{band.point}/{band.quantity}{window}",
                    f"{band.point} {band.quantity}",
                    EXTENT_NOT_READ,
                    label,
                )
            )
        elif not judged:
            items.append(band_context(band, value, reason=GRID_REASON, run=label))
        elif (band.point, band.quantity) == ("P1", "peak_level_m"):
            items.append(band_context(band, value, reason=ONE_PACKAGE_REASON, run=label))
        else:
            items.append(
                band_check(
                    band,
                    value,
                    run=label,
                    basis=f"{band.figure} ({band.page}): the six full shallow-water "
                    "packages of the report, or the value its text gives, widened by the "
                    f"reading uncertainty of {band.uncertainty:g}; fixed on 2026-12-23 "
                    "before the first 72 h run and not changed after it",
                    explained=explanation_of(label, band),
                )
            )
    return items


# ── Outputs ─────────────────────────────────────────────────────────────────


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def grid_extent(grid: Grid) -> tuple[float, float, float, float]:
    return (grid.x0, grid.x0 + grid.nx * grid.dx, grid.y0, grid.y0 + grid.ny * grid.dx)


FLOODPLAIN_VIEW = (383900.0, 386700.0, 237600.0, 245100.0)


def write_ascii(path: Path, grid: Grid, raster: NDArray[np.float64]) -> None:
    """An ESRI ASCII raster of the grid (NODATA -9999), north row first."""
    body = np.where(np.isfinite(raster), raster, -9999.0)[::-1]
    header = (
        f"ncols {grid.nx}\nnrows {grid.ny}\nxllcorner {grid.x0:.3f}\nyllcorner {grid.y0:.3f}\n"
        f"cellsize {grid.dx:g}\nNODATA_value -9999\n"
    )
    with path.open("w", encoding="ascii") as f:
        f.write(header)
        np.savetxt(f, body, fmt="%.3f")


def save_rasters(model: Model, run: Mapping[str, Any], out_dir: Path) -> list[str]:
    """The specification's floodplain rasters: peak level, depth, speed; level, depth at the end."""
    grid = model.grid
    flat = cast("NDArray[np.int64]", run["solver_flat"])
    fp = grid.floodplain
    bed = to_raster(grid, flat, run["bed_solver"])
    peak_h = to_raster(grid, flat, run["peak_h"])
    final_h = to_raster(grid, flat, run["h_final"])
    rasters = {
        "peak_level": np.where(peak_h >= WET_DEPTH_M, bed + peak_h, np.nan),
        "peak_depth": peak_h,
        "peak_speed": to_raster(grid, flat, run["peak_speed"]),
        "final_level": np.where(final_h >= WET_DEPTH_M, bed + final_h, np.nan),
        "final_depth": final_h,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for name, raster in rasters.items():
        path = out_dir / f"{name}.asc"
        write_ascii(path, grid, np.where(fp, raster, np.nan))
        names.append(str(path))
    return names


def plot_series(
    model: Model,
    runs: Mapping[str, Mapping[str, Any]],
    bands: Sequence[Band],
    out_path: Path,
) -> None:
    """Level against time at the four sections and the 18 points, with the peak bands."""
    plt = _pyplot()
    names = list(model.locations)
    names = [*OUTPUT_SECTIONS, *[n for n in names if n not in OUTPUT_SECTIONS]]
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.0 * rows), squeeze=False)
    for ax, name in zip(axes.ravel(), names, strict=False):
        for label, run in runs.items():
            s = series(model, run)[name]
            ax.plot(run["times_s"] / 3600.0, s["level"], lw=1.0, label=label)
        for band in bands:
            if band.point != name:
                continue
            if band.quantity == "peak_level_m":
                ax.axhspan(
                    band.low - band.uncertainty,
                    band.high + band.uncertainty,
                    color="tab:green",
                    alpha=0.2,
                )
                if np.isfinite(band.reference):
                    ax.axhline(band.reference, color="k", ls="--", lw=0.8)
            elif band.quantity in ("level_m", "final_level_m"):
                t = band.t_s / 3600.0 if np.isfinite(band.t_s) else 72.0
                ax.plot(
                    [t, t],
                    [band.low - band.uncertainty, band.high + band.uncertainty],
                    color="tab:green",
                    lw=3,
                )
        ax.set_title(name, fontsize=9)
        ax.set_xlim(0.0, 72.0)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("time [h]")
    fig.supylabel("level [m]")
    fig.suptitle("EA Test 7: level; green: package envelope (SC120002), dashed: HEC-RAS (RD-51)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _points_decorator(model: Model) -> Callable[[Any], None]:
    def decorate(ax: Any) -> None:
        for name, (x, y) in model.locations.items():
            ax.plot(x, y, "o", ms=3.5, mfc="white", mec="black", mew=0.6)
            ax.annotate(name, (x, y), xytext=(2, 2), textcoords="offset points", fontsize=6)

    return decorate


def plot_maps(
    model: Model, run: Mapping[str, Any], extent: ExtentMaps | None, out_path: Path
) -> None:
    """Peak depth, final depth (with the packages' majority outline) and peak speed."""
    plt = _pyplot()
    grid = model.grid
    flat = cast("NDArray[np.int64]", run["solver_flat"])
    bed = to_raster(grid, flat, run["bed_solver"])
    shade = hillshade(bed, grid.dx)
    panels = (
        ("peak depth [m]", to_raster(grid, flat, run["peak_h"]), water_colormap(), 6.0),
        ("depth at the end [m]", to_raster(grid, flat, run["h_final"]), water_colormap(), 4.0),
        ("peak speed [m/s]", to_raster(grid, flat, run["peak_speed"]), "magma_r", 1.5),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 13))
    ext = grid_extent(grid)
    for ax, (title, raster, cmap, vmax) in zip(axes, panels, strict=True):
        ax.imshow(shade, origin="lower", extent=ext, cmap="gray", vmin=0.0, vmax=1.0)
        shown = np.ma.masked_where(~np.isfinite(raster) | (raster < WET_DEPTH_M), raster)
        image = ax.imshow(
            shown,
            origin="lower",
            extent=ext,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        fig.colorbar(image, ax=ax, shrink=0.5, label=title)
        if extent is not None and title.startswith("depth"):
            e = extent.grid
            ax.contour(
                extent.majority.astype(float),
                levels=[0.5],
                origin="lower",
                extent=grid_extent(e),
                colors="red",
                linewidths=0.6,
            )
        _points_decorator(model)(ax)
        ax.set_xlim(FLOODPLAIN_VIEW[0], FLOODPLAIN_VIEW[1])
        ax.set_ylim(FLOODPLAIN_VIEW[2], FLOODPLAIN_VIEW[3])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
    label = cast("RunSpec", run["spec"]).label
    fig.suptitle(
        f"EA Test 7 {label}; red: wet in at least 4 of the 6 packages at the end (Fig 4.39)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def plot_rating(run: Mapping[str, Any], data: Test7Data, out_path: Path) -> None:
    """The outlet stage the harness imposed against the rating's level of the measured flow."""
    plt = _pyplot()
    log = cast("NDArray[np.float64]", run["rating_log"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5))
    t = log[:, 0] / 3600.0
    left.plot(t, log[:, 2], label="stage at the phase's start")
    flows = log[1:, 1]
    left.plot(
        t[:-1],
        [rating_level(q, data.rating) for q in flows],
        ".",
        ms=2,
        label="rating level of the flow out",
    )
    left.set_xlabel("time [h]")
    left.set_ylabel("level at M054 [m]")
    left.legend(fontsize=8)
    left.grid(alpha=0.3)
    right.plot(*data.rating, "k-", label="rating (Test7-DSRatingCurve)")
    right.plot(flows, log[:-1, 3], ".", ms=2, label="imposed (flow of the phase before)")
    right.set_xlim(0.0, 1100.0)
    right.set_ylim(5.0, 13.0)
    right.set_xlabel("flow [m^3/s]")
    right.set_ylabel("level [m]")
    right.legend(fontsize=8)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def save_animation(model: Model, run: Mapping[str, Any], out_path: Path) -> None:
    """Depth over the floodplains' hillshade every GIF_SAMPLE_S over the run."""
    grid = model.grid
    flat = cast("NDArray[np.int64]", run["solver_flat"])
    frames, times = resample_snapshots_uniform(run["frames"], run["frame_times_s"], GIF_FRAMES)
    x0, x1, y0, y1 = FLOODPLAIN_VIEW
    i0, i1 = int((x0 - grid.x0) // grid.dx), int((x1 - grid.x0) // grid.dx)
    j0, j1 = int((y0 - grid.y0) // grid.dx), int((y1 - grid.y0) // grid.dx)
    crop = (slice(max(j0, 0), j1), slice(max(i0, 0), i1))
    bed = to_raster(grid, flat, run["bed_solver"])[crop]
    rasters = [to_raster(grid, flat, np.asarray(f))[crop] for f in frames]
    extent = (
        grid.x0 + crop[1].start * grid.dx,
        grid.x0 + crop[1].stop * grid.dx,
        grid.y0 + crop[0].start * grid.dx,
        grid.y0 + crop[0].stop * grid.dx,
    )
    save_raster_depth_gif(
        rasters,
        times,
        bed,
        out_path,
        extent=extent,
        vmax=GIF_VMAX_M,
        title_prefix=f"EA Test 7 {cast('RunSpec', run['spec']).label}: depth, ",
        decorate=_points_decorator(model),
        figsize=(6.5, 12.0),
        fps=10,
    )


# ── Driver ──────────────────────────────────────────────────────────────────


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/river-floodplain-bench"))
    parser.add_argument("--dx", default=",".join(f"{v:g}" for v in DX_DEFAULT_M))
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument(
        "--phase", type=float, default=PHASE_S, help="inflow step and rating update [s]"
    )
    parser.add_argument(
        "--schemes",
        default="fv1_heun",
        help="fv1_heun, muscl_heun and/or muscl_hancock, comma-separated",
    )
    parser.add_argument("--cfl", type=float, default=None)
    add_flux_argument(parser)
    parser.add_argument("--repeats", type=int, default=2, help="runs of the first case")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--gif", action="store_true", help="depth animation of the first case")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        folder = dataset_folder()
    except MissingDataError as exc:
        print(exc, file=sys.stderr)
        return 2
    data = read_data(folder)
    dem = read_dem(folder / DEM_FILE, folder / "Test7DEM.npy")
    bands = load_bands(BANDS_PATH)
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    compare = build_grid(data, dem, EXTENT_DX_M)
    extent = load_extent_maps(compare, data.points)

    summary: dict[str, Any] = {"correctness": [], "performance": []}
    items: list[CheckItem] = []
    tables: dict[str, Any] = {}
    ratings: dict[str, Any] = {}
    profiles: dict[str, list[dict[str, Any]]] = {}
    plotted: dict[str, Mapping[str, Any]] = {}
    grids: dict[str, Any] = {}
    first_model: Model | None = None
    schemes = parse_schemes(args.schemes)
    grids_by_dx: dict[float, Grid] = {EXTENT_DX_M: compare}
    for n, spec in enumerate(run_specs(_floats(args.dx), schemes, args.phase)):
        if spec.dx not in grids_by_dx:
            grids_by_dx[spec.dx] = build_grid(data, dem, spec.dx)
        grid = grids_by_dx[spec.dx]
        model = write_model(grid, data, out / "work")
        first_model = first_model or model
        faces = open_face_counts(grid, data)
        grids[spec.label] = {
            "nx": grid.nx,
            "ny": grid.ny,
            "x0": grid.x0,
            "y0": grid.y0,
            "cells": int(grid.active.sum()),
            "river_cells": int(grid.river.sum()),
            "floodplain_cells": int(grid.floodplain.sum()),
            "crest_cells": int(grid.crest.sum()),
            "cut_cells": int(grid.cut.sum()),
            "open_faces": faces,
        }
        count = max(1, args.repeats) if n == 0 else 1
        for _ in range(args.warmup if n == 0 else 0):
            run_case(model, data, spec, t_end_s=args.t_end, cfl=args.cfl, flux=args.flux)
        runs = [
            run_case(
                model,
                data,
                spec,
                t_end_s=args.t_end,
                cfl=args.cfl,
                flux=args.flux,
                frame_every_s=GIF_SAMPLE_S if args.gif and n == 0 and k == 0 else 0.0,
            )
            for k in range(count)
        ]
        one = evaluate(model, data, runs[0], bands, extent)
        summary["correctness"].append(one["correctness"])
        identical: bool | None = None
        if len(runs) > 1:
            identical = (
                len({hash_array(r["h_final"]) for r in runs}) == 1
                and len({hash_array(r["h"]) for r in runs}) == 1
            )
            summary["correctness"].append(
                {
                    "case": f"{spec.label}: repeat runs",
                    "runs": len(runs),
                    "bit_identical": identical,
                }
            )
        items += run_checks(
            spec.label,
            spec.dx,
            one["correctness"],
            bands,
            one["values"],
            repeats=len(runs),
            repeats_identical=identical,
        )
        summary["performance"].append(
            {
                "case": spec.label,
                "solver_impl": "gpu_resident_batch",
                "cells": runs[0]["cells"],
                "steps": runs[0]["steps"],
                "wall_s": runs[0]["wall_s"],
                "simulated_s": float(runs[0]["times_s"][-1]),
            }
        )
        tables[spec.label] = one["points"]
        ratings[spec.label] = one["rating"]
        profiles[spec.label] = one["profile"]
        save_rasters(model, runs[0], out / "rasters" / spec.label)
        plot_maps(model, runs[0], extent, out / f"maps-{spec.label}.png")
        plot_rating(runs[0], data, out / f"rating-{spec.label}.png")
        if runs[0]["frames"]:
            save_animation(model, runs[0], out / f"river-floodplain-{spec.label}-depth.gif")
        plotted[spec.label] = {k: runs[0][k] for k in ("times_s", "h", "hu", "hv", "point_bed_m")}
        print(
            f"{spec.label}: {runs[0]['cells']} cells, {runs[0]['steps']} steps, "
            f"{runs[0]['wall_s']:.1f} s"
        )
    if first_model is not None:
        plot_series(first_model, plotted, bands, out / "levels.png")
        plot_profile(profiles, bands, out / "river-profile.png")
    checks = checks_summary(BENCHMARK, items)
    summary["checks"] = checks
    summary["passed"] = checks["passed"]
    summary["grid"] = grids
    summary["rating_residual"] = ratings
    summary["river_profile"] = profiles
    if extent is not None:
        summary["extent_registration"] = extent.registration
        summary["extent_package_csi"] = {
            name: csi(m, extent.majority) for name, m in extent.masks.items()
        }
    summary["points"] = tables
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(format_band_rows(band_rows(items))))
    print(
        json.dumps(
            {k: summary[k] for k in ("correctness", "performance", "rating_residual")},
            indent=2,
            default=float,
        )
    )
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
