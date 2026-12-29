"""Measured velocities of EA Test 6A (the UCL isolated-building flume), read from figures.

The laboratory series of Soares-Frazão and Zech's isolated-building experiment are not
published as numbers. Two documents plot them:

- the IMPACT benchmark paper (Soares-Frazão, Noël, Spinewine and Zech, "The isolated
  building test case: results from the IMPACT benchmark", IMPACT project, WP3), whose
  Figures 8, 14 and 17 draw the measured u and v at G4, G3 and G5 as vector lines
  (acoustic Doppler velocimeter, 3.6 cm above the bed, 0 to 30 s);
- the Environment Agency report SC120002 (Néelz and Pender, 2013), whose Figure 4.26
  draws the measured speed at G2 and G4 as magenta diamonds over the packages' lines.

Neither carries a licence that lets the repo hold the readings, so both documents are
fetched by ``just benchmark-data ea-test6a-lab`` (``benchmark_assets/_external``) and this
module reads them into ``ucl_velocity.csv`` beside them:

- the IMPACT lines straight from the PDF's drawing commands (no image), so the only
  reading error is the line width and the plot box: about 0.02 m/s and 0.03 s;
- the EA diamonds from the figure's pixels: a pixel is a diamond centre when the whole
  5-pixel diamond around it is magenta and at least three of the four corners of its
  5 x 5 box are not. The magenta line of ISIS 2D GPU is 2 to 4 pixels thick; at its
  bends it holds whole diamonds, but then it also fills two or more corners. One pixel
  is 0.0034 m/s (G2) or 0.0027 m/s (G4) and 0.064 s; the reading error is taken as
  0.01 m/s. The corner rule also drops diamonds packed against others (about half at
  G2 before 12 s), which leaves 14 to 47 per 2 s window.

Both files are pinned by checksum in the manifest; the plot boxes below were measured on
those files, and every chart is checked against its grid lines before it is read.

Run::

    python -m inundation.bench.ea6a_lab_velocity
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import re
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from inundation.bench.common import Band
from inundation.bench.external_data import EXTERNAL_ROOT, MissingDataError, hint

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

DATASET = "ea-test6a-lab"
IMPACT_PDF = "Isolated_building_benchmark.pdf"
EA_ZIP = "LIT_8570_a3d694.zip"
EA_PDF = "SC120002 report.pdf"
MEASURED_CSV = "ucl_velocity.csv"
MEASURED_COLUMNS = ("source", "gauge", "component", "t_s", "value_ms")

IMPACT_SOURCE = "IMPACT"
EA_SOURCE = "EA"
# Reading errors (m/s) of the two kinds of figure; see the module docstring.
IMPACT_UNCERTAINTY_MS = 0.02
EA_UNCERTAINTY_MS = 0.01


# --- PDF ---------------------------------------------------------------------------------


def pdf_streams(data: bytes) -> dict[int, tuple[bytes, bytes]]:
    """Every Flate-compressed stream of a PDF: object number -> (dictionary, inflated bytes).

    Enough for the two pinned files here (no object streams, no encryption); streams that
    do not inflate are left out.
    """
    streams: dict[int, tuple[bytes, bytes]] = {}
    for match in re.finditer(rb"(\d+) 0 obj\s*<<(.*?)>>\s*stream(?:\r\n|\n|\r)", data, re.S):
        head = match.group(2)
        if b"FlateDecode" not in head:
            continue
        end = data.find(b"endstream", match.end())
        try:
            body = zlib.decompressobj().decompress(data[match.end() : end])
        except zlib.error:
            continue
        streams[int(match.group(1))] = (head, body)
    return streams


Colour = tuple[float, float, float]
Polyline = list[tuple[float, float]]


def stroked_paths(content: bytes) -> list[tuple[Colour, list[Polyline]]]:
    """The stroked paths of a page's drawing commands, with their RGB stroke colour.

    Text blocks are skipped; filled paths are dropped; a curve keeps its end point.
    """
    paths: list[tuple[Colour, list[Polyline]]] = []
    colour: Colour = (0.0, 0.0, 0.0)
    operands: list[float] = []
    subpaths: list[Polyline] = []
    current: Polyline = []
    in_text = False
    for word in content.decode("latin-1").split():
        if in_text:
            in_text = word != "ET"
            continue
        if word == "BT":
            in_text = True
            operands = []
            continue
        try:
            operands.append(float(word))
            continue
        except ValueError:
            pass
        if word in ("RG", "SCN") and len(operands) >= 3:
            colour = (operands[-3], operands[-2], operands[-1])
        elif word == "G" and operands:
            colour = (operands[-1], operands[-1], operands[-1])
        elif word == "m" and len(operands) >= 2:
            if len(current) > 1:
                subpaths.append(current)
            current = [(operands[-2], operands[-1])]
        elif word in ("l", "c", "v", "y") and len(operands) >= 2 and current:
            current.append((operands[-2], operands[-1]))
        elif word in ("S", "s"):
            if len(current) > 1:
                subpaths.append(current)
            if subpaths:
                paths.append((colour, subpaths))
            subpaths, current = [], []
        elif word in ("f", "F", "f*", "B", "B*", "b", "b*", "n"):
            subpaths, current = [], []
        operands = []
    return paths


@dataclass(frozen=True)
class VectorChart:
    """One chart of the IMPACT paper: where its plot box lies on the page, in points."""

    gauge: str
    component: str  # "u" or "v"
    stream: int  # the page's content stream in the pinned PDF
    figure: str
    page: str
    x0: float  # t = 0 s
    x1: float  # t = 30 s
    y0: float  # -1 m/s
    y1: float  # 3 m/s
    # A rectangle (t0, t1, v0, v1) inside the box holding a legend line, left out.
    legend: tuple[float, float, float, float] | None = None

    t_range = (0.0, 30.0)
    v_range = (-1.0, 3.0)

    def to_data(self, x: float, y: float) -> tuple[float, float]:
        t = self.t_range[0] + (x - self.x0) / (self.x1 - self.x0) * (
            self.t_range[1] - self.t_range[0]
        )
        v = self.v_range[0] + (y - self.y0) / (self.y1 - self.y0) * (
            self.v_range[1] - self.v_range[0]
        )
        return t, v


# Measured on the pinned IMPACT PDF (sha256 in the manifest). The measurements are the
# blue lines ("EXP", "ADV"); every chart has five grid lines at -1, 0, 1, 2 and 3 m/s.
IMPACT_CHARTS = (
    VectorChart("G4", "u", 16, "Fig 8", "p. 6", 96.4, 290.56, 643.52, 748.28),
    VectorChart(
        "G4", "v", 16, "Fig 8", "p. 6", 322.12, 516.28, 643.52, 748.28, (5.0, 15.0, 2.2, 2.8)
    ),
    VectorChart("G3", "u", 30, "Fig 14", "p. 10", 104.68, 419.8, 136.52, 233.36),
    VectorChart("G3", "v", 33, "Fig 14 (continued)", "p. 11", 104.68, 419.8, 652.4, 748.76),
    VectorChart("G5", "u", 36, "Fig 17", "p. 12", 104.68, 420.28, 265.4, 362.36),
    VectorChart("G5", "v", 36, "Fig 17", "p. 12", 104.68, 420.28, 130.04, 227.0),
)
MEASURED_BLUE: Colour = (0.0, 0.0, 1.0)
GRID_BLACK: Colour = (0.0, 0.0, 0.0)
_BOX_TOL_PT = 0.6
# The grid lines of one chart are not spaced exactly evenly (rounded to 0.04 pt or so).
_GRID_TOL_PT = 0.15


def _has_grid(paths: Sequence[tuple[Colour, list[Polyline]]], chart: VectorChart) -> bool:
    """Whether the black grid of ``chart`` is drawn where its plot box says (pinned file)."""
    ys = [chart.y0 + k * (chart.y1 - chart.y0) / 4 for k in range(5)]
    xs = [chart.x0 + k * (chart.x1 - chart.x0) / 6 for k in range(7)]
    points = [
        point for colour, subs in paths if colour == GRID_BLACK for sub in subs for point in sub
    ]
    found_y = all(any(abs(py - y) < _GRID_TOL_PT for _, py in points) for y in ys)
    found_x = all(any(abs(px - x) < _GRID_TOL_PT for px, _ in points) for x in xs)
    return found_y and found_x


def chart_series(
    paths: Sequence[tuple[Colour, list[Polyline]]], chart: VectorChart
) -> NDArray[np.float64]:
    """The measured line of one chart: (n, 2) time and velocity, in drawing order."""
    if not _has_grid(paths, chart):
        raise ValueError(f"{chart.figure} {chart.gauge} {chart.component}: grid not found")
    lo_x, hi_x = min(chart.x0, chart.x1) - _BOX_TOL_PT, max(chart.x0, chart.x1) + _BOX_TOL_PT
    lo_y, hi_y = min(chart.y0, chart.y1) - _BOX_TOL_PT, max(chart.y0, chart.y1) + _BOX_TOL_PT
    rows: list[tuple[float, float]] = []
    for colour, subs in paths:
        if colour != MEASURED_BLUE:
            continue
        for sub in subs:
            for x, y in sub:
                if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                    continue
                t, v = chart.to_data(x, y)
                if chart.legend is not None:
                    t0, t1, v0, v1 = chart.legend
                    if t0 <= t <= t1 and v0 <= v <= v1:
                        continue
                rows.append((t, v))
    if not rows:
        raise ValueError(f"{chart.figure} {chart.gauge} {chart.component}: no measured line")
    series = np.array(rows, dtype=np.float64)
    # Consecutive subpaths repeat their joint; keep each time once, in order.
    order = np.argsort(series[:, 0], kind="stable")
    series = series[order]
    keep = np.concatenate([[True], np.diff(series[:, 0]) > 1e-9])
    return series[keep]


def impact_series(pdf: bytes) -> dict[tuple[str, str], NDArray[np.float64]]:
    """(gauge, component) -> measured series from the IMPACT paper."""
    streams = pdf_streams(pdf)
    by_stream: dict[int, list[tuple[Colour, list[Polyline]]]] = {}
    out: dict[tuple[str, str], NDArray[np.float64]] = {}
    for chart in IMPACT_CHARTS:
        if chart.stream not in streams:
            raise ValueError(f"stream {chart.stream} not in the IMPACT PDF")
        if chart.stream not in by_stream:
            by_stream[chart.stream] = stroked_paths(streams[chart.stream][1])
        out[(chart.gauge, chart.component)] = chart_series(by_stream[chart.stream], chart)
    return out


# --- EA raster figure --------------------------------------------------------------------


@dataclass(frozen=True)
class RasterChart:
    """One panel of EA Figure 4.26: a 1201 x 900 RGB image in the report."""

    gauge: str
    sha256: str  # of the decoded pixels
    v_max: float  # the top of the y axis, m/s

    figure = "Fig 4.26"
    page = "p. 71 (PDF 81)"
    width = 1201
    height = 900
    # Plot frame in pixels: t = 0 and 60 s, speed 0 and v_max.
    x0, x1 = 156, 1087
    y0, y1 = 801, 68
    # The legend box (diamonds of the "UCL measurements" key are inside it).
    legend_x = 700
    legend_y = 550
    # UCL measured the first 30 s only (report p. 72); later diamonds are false hits on
    # the ISIS 2D GPU line.
    t_max_s = 30.0

    def to_data(
        self, col: NDArray[np.float64], row: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        t = (col - self.x0) / (self.x1 - self.x0) * 60.0
        v = (self.y0 - row) / (self.y0 - self.y1) * self.v_max
        return t, v


EA_CHARTS = (
    RasterChart("G2", "de57d378a64c39564540234dd3f7b495b216793b4c9fd21e3f4c6b961b9890c3", 2.5),
    RasterChart("G4", "2027e57bfbd216b85b09c860c8a1f284e0f6939b9e57fa56c5814e29316b4c96", 2.0),
)
# The diamond marker: offsets (row, col) from its centre.
DIAMOND = tuple((dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if abs(dr) + abs(dc) <= 2)
DIAMOND_CORNERS = ((-2, -2), (-2, 2), (2, -2), (2, 2))
# Of the four corners of a diamond's 5 x 5 box, at least this many are not magenta.
MIN_EMPTY_CORNERS = 3


def rgb_images(pdf: bytes, width: int, height: int) -> list[NDArray[np.uint8]]:
    """Every 8-bit RGB image of the given size in a PDF, decoded."""
    images: list[NDArray[np.uint8]] = []
    for head, body in pdf_streams(pdf).values():
        if b"/Image" not in head or b"DeviceRGB" not in head:
            continue
        w = re.search(rb"/Width (\d+)", head)
        h = re.search(rb"/Height (\d+)", head)
        if w is None or h is None or int(w.group(1)) != width or int(h.group(1)) != height:
            continue
        if len(body) != width * height * 3:
            continue
        images.append(np.frombuffer(body, dtype=np.uint8).reshape(height, width, 3))
    return images


def magenta_mask(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
    rgb = image.astype(np.int32)
    return (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 80) & (rgb[:, :, 2] > 200)


def _shifted(mask: NDArray[np.bool_], dr: int, dc: int) -> NDArray[np.bool_]:
    """``out[r, c] = mask[r + dr, c + dc]``, False beyond the edges."""
    ny, nx = mask.shape
    out = np.zeros_like(mask)
    out[max(0, -dr) : ny - max(0, dr), max(0, -dc) : nx - max(0, dc)] = mask[
        max(0, dr) : ny - max(0, -dr), max(0, dc) : nx - max(0, -dc)
    ]
    return out


def diamond_centres(mask: NDArray[np.bool_]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """(rows, cols) of diamond centres in ``mask``: the whole diamond set, and at least
    MIN_EMPTY_CORNERS corners of its box clear (a thick line fills two or more)."""
    full = np.ones(mask.shape, dtype=np.bool_)
    for dr, dc in DIAMOND:
        full &= _shifted(mask, dr, dc)
    empty = np.zeros(mask.shape, dtype=np.int32)
    for dr, dc in DIAMOND_CORNERS:
        empty += ~_shifted(mask, dr, dc)
    rows, cols = np.nonzero(full & (empty >= MIN_EMPTY_CORNERS))
    return rows, cols


def _has_frame(image: NDArray[np.uint8], chart: RasterChart) -> bool:
    dark = image.astype(np.int32).sum(axis=2) < 100
    return bool(
        dark[chart.y0, chart.x0 : chart.x1].mean() > 0.95
        and dark[chart.y1, chart.x0 : chart.x1].mean() > 0.95
        and dark[chart.y1 : chart.y0, chart.x0].mean() > 0.95
        and dark[chart.y1 : chart.y0, chart.x1].mean() > 0.95
    )


def raster_series(image: NDArray[np.uint8], chart: RasterChart) -> NDArray[np.float64]:
    """The measured diamonds of one panel: (n, 2) time and speed, sorted by time."""
    if not _has_frame(image, chart):
        raise ValueError(f"{chart.figure} {chart.gauge}: plot frame not found")
    rows, cols = diamond_centres(magenta_mask(image))
    inside = (cols > chart.x0) & (cols < chart.x1) & (rows > chart.y1) & (rows < chart.y0)
    legend = (cols >= chart.legend_x) & (rows <= chart.legend_y)
    keep = inside & ~legend
    t, v = chart.to_data(cols[keep].astype(np.float64), rows[keep].astype(np.float64))
    t, v = t[t <= chart.t_max_s], v[t <= chart.t_max_s]
    order = np.argsort(t, kind="stable")
    return np.column_stack([t[order], v[order]])


def ea_series(pdf: bytes) -> dict[str, NDArray[np.float64]]:
    """gauge -> measured speed points from EA Figure 4.26."""
    by_hash = {
        hashlib.sha256(image.tobytes()).hexdigest(): image
        for image in rgb_images(pdf, RasterChart.width, RasterChart.height)
    }
    out: dict[str, NDArray[np.float64]] = {}
    for chart in EA_CHARTS:
        if chart.sha256 not in by_hash:
            raise ValueError(f"{chart.figure} {chart.gauge}: image not in the report")
        out[chart.gauge] = raster_series(by_hash[chart.sha256], chart)
    return out


# --- the measured file -------------------------------------------------------------------


@dataclass(frozen=True)
class Measured:
    """One measured series: points in time, a line (IMPACT) or scattered diamonds (EA)."""

    source: str
    gauge: str
    component: str  # u, v or speed
    t_s: NDArray[np.float64]
    value_ms: NDArray[np.float64]


def _header() -> list[str]:
    return [
        "# Measured velocities of EA Test 6A (UCL isolated-building flume), read from figures.",
        "# source IMPACT: Soares-Frazao, Noel, Spinewine and Zech, 'The isolated building test",
        "#   case: results from the IMPACT benchmark', IMPACT project WP3 (web.archive.org copy",
        "#   of impact-project.net). Figs 8 (G4, ADV), 14 (G3) and 17 (G5): u and v, read from",
        "#   the PDF's vector lines; reading error 0.02 m/s and 0.03 s. ADV 3.6 cm above bed.",
        "# source EA: Neelz and Pender (2013), Environment Agency SC120002, Fig 4.26 p. 71 (PDF",
        "#   81): speed at G2 and G4, magenta diamonds read from the figure's pixels; reading",
        "#   error 0.01 m/s and 0.07 s.",
        "# Axes as in the EA dataset: x along the flume, downstream positive; y across.",
        "# Written by inundation/bench/ea6a_lab_velocity.py. No licence; kept out of git.",
    ]


def write_measured(path: Path, series: Iterable[Measured]) -> None:
    lines = _header()
    lines.append(",".join(MEASURED_COLUMNS))
    for s in series:
        for t, value in zip(s.t_s, s.value_ms, strict=True):
            lines.append(f"{s.source},{s.gauge},{s.component},{t:.4f},{value:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_measured(path: Path) -> list[Measured]:
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    ]
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != MEASURED_COLUMNS:
        raise ValueError(f"{path.name}: columns must be {', '.join(MEASURED_COLUMNS)}")
    grouped: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for row in reader:
        key = (row["source"], row["gauge"], row["component"])
        grouped.setdefault(key, []).append((float(row["t_s"]), float(row["value_ms"])))
    return [
        Measured(src, gauge, comp, np.array([t for t, _ in pts]), np.array([v for _, v in pts]))
        for (src, gauge, comp), pts in grouped.items()
    ]


def extract(impact_pdf: bytes, ea_pdf: bytes) -> list[Measured]:
    """Every measured series of both documents, IMPACT u and v first, then EA speed."""
    series = [
        Measured(IMPACT_SOURCE, gauge, comp, s[:, 0], s[:, 1])
        for (gauge, comp), s in impact_series(impact_pdf).items()
    ]
    series += [
        Measured(EA_SOURCE, gauge, "speed", s[:, 0], s[:, 1])
        for gauge, s in ea_series(ea_pdf).items()
    ]
    return series


def dataset_dir(root: Path = EXTERNAL_ROOT) -> Path:
    return root / DATASET


def ensure_measured(root: Path = EXTERNAL_ROOT) -> Path:
    """The measured file, written from the fetched documents when it is not there yet.

    Raises MissingDataError (with the fetch hint) when the documents are absent.
    """
    folder = dataset_dir(root)
    out = folder / MEASURED_CSV
    if out.exists():
        return out
    impact = folder / IMPACT_PDF
    ea_zip = folder / EA_ZIP
    ea_pdf = folder / EA_PDF
    if not impact.exists() or not (ea_pdf.exists() or ea_zip.exists()):
        raise MissingDataError(hint(DATASET))
    if ea_pdf.exists():
        ea_bytes = ea_pdf.read_bytes()
    else:
        with zipfile.ZipFile(ea_zip) as archive:
            ea_bytes = archive.read(EA_PDF)
    write_measured(out, extract(impact.read_bytes(), ea_bytes))
    return out


# --- bands -------------------------------------------------------------------------------

# Fixed before the first run (plan.md): the measured series are cut into 2 s windows from
# 2 to 30 s; a window is used when the measurement covers MIN_COVERAGE of it (IMPACT lines)
# or holds MIN_POINTS diamonds (EA). The band is the 10th to 90th percentile of the
# measured values in the window, which takes in the measured oscillation (about 0.2 m/s,
# report p. 72); the run's value is its mean over the window.
WINDOW_S = 2.0
WINDOWS_FROM_TO_S = (2.0, 30.0)
PERCENTILES = (10.0, 90.0)
RESAMPLE_S = 0.05
MAX_GAP_S = 0.5
MIN_COVERAGE = 0.8
MIN_POINTS = 10
QUANTITY = {"u": "mean_u_ms", "v": "mean_v_ms", "speed": "mean_speed_ms"}


def resample_line(
    t: NDArray[np.float64], value: NDArray[np.float64], step: float = RESAMPLE_S
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A line on a uniform time grid, leaving out samples that fall in gaps over MAX_GAP_S."""
    if t.size < 2:
        return t.copy(), value.copy()
    grid = np.arange(np.ceil(t[0] / step) * step, t[-1] + 1e-9, step)
    out = np.interp(grid, t, value)
    after = np.clip(np.searchsorted(t, grid, side="right"), 1, t.size - 1)
    gap = (t[after] - t[after - 1]) > MAX_GAP_S
    return grid[~gap], out[~gap]


def speed_from_components(
    u: Measured, v: Measured
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Measured speed where both u and v lines are drawn, on the uniform grid."""
    tu, uu = resample_line(u.t_s, u.value_ms)
    tv, vv = resample_line(v.t_s, v.value_ms)
    common, iu, iv = np.intersect1d(np.round(tu, 6), np.round(tv, 6), return_indices=True)
    return common, np.hypot(uu[iu], vv[iv])


def lab_point(source: str, gauge: str) -> str:
    """The band's point name: the gauge and the document (they share gauges and windows)."""
    return f"{gauge} {source}"


def gauge_of(point: str) -> str:
    return point.split()[0]


def _window_band(
    point: str,
    quantity: str,
    t0: float,
    t1: float,
    values: NDArray[np.float64],
    uncertainty: float,
    figure: str,
    page: str,
) -> Band:
    low, high = (float(p) for p in np.percentile(values, PERCENTILES))
    return Band(
        point=point,
        quantity=quantity,
        t_from_s=t0,
        t_s=t1,
        low=low,
        high=high,
        uncertainty=uncertainty,
        rise_m=float("nan"),
        wet_only=float("nan"),
        reference=float(np.median(values)),
        reference_name="UCL median",
        figure=figure,
        page=page,
    )


def _windows() -> list[tuple[float, float]]:
    start, end = WINDOWS_FROM_TO_S
    edges = np.arange(start, end + 1e-9, WINDOW_S)
    return [(float(a), float(b)) for a, b in itertools.pairwise(edges)]


def measured_bands(series: Sequence[Measured]) -> list[Band]:
    """Report-only bands from the measured series: one per gauge, quantity and window."""
    figures = {(c.gauge, c.component): (c.figure, c.page) for c in IMPACT_CHARTS}
    by_key = {(s.source, s.gauge, s.component): s for s in series}
    bands: list[Band] = []
    lines: list[tuple[str, str, str, NDArray[np.float64], NDArray[np.float64]]] = []
    for (source, gauge, comp), s in by_key.items():
        if source != IMPACT_SOURCE:
            continue
        t, value = resample_line(s.t_s, s.value_ms)
        lines.append((gauge, comp, QUANTITY[comp], t, value))
        if comp == "u" and (source, gauge, "v") in by_key:
            ts, speed = speed_from_components(s, by_key[(source, gauge, "v")])
            lines.append((gauge, "speed", QUANTITY["speed"], ts, speed))
    for gauge, comp, quantity, t, value in sorted(lines, key=lambda x: (x[0], x[1])):
        figure, page = figures[(gauge, "u" if comp == "speed" else comp)]
        for t0, t1 in _windows():
            inside = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
            covered = inside.sum() * RESAMPLE_S
            if covered < MIN_COVERAGE * (t1 - t0):
                continue
            bands.append(
                _window_band(
                    lab_point(IMPACT_SOURCE, gauge),
                    quantity,
                    t0,
                    t1,
                    value[inside],
                    IMPACT_UNCERTAINTY_MS,
                    figure,
                    page,
                )
            )
    for chart in EA_CHARTS:
        s = by_key.get((EA_SOURCE, chart.gauge, "speed"))
        if s is None:
            continue
        for t0, t1 in _windows():
            inside = (s.t_s >= t0) & (s.t_s < t1)
            if inside.sum() < MIN_POINTS:
                continue
            bands.append(
                _window_band(
                    lab_point(EA_SOURCE, chart.gauge),
                    QUANTITY["speed"],
                    t0,
                    t1,
                    s.value_ms[inside],
                    EA_UNCERTAINTY_MS,
                    chart.figure,
                    chart.page,
                )
            )
    return bands


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_ROOT)
    parser.add_argument("--force", action="store_true", help="rewrite the measured file")
    args = parser.parse_args(argv)
    out = dataset_dir(args.root) / MEASURED_CSV
    if args.force and out.exists():
        out.unlink()
    try:
        path = ensure_measured(args.root)
    except MissingDataError as exc:
        print(exc, file=sys.stderr)
        return 2
    series = load_measured(path)
    for s in series:
        print(
            f"{s.source:<7} {s.gauge} {s.component:<5} {s.t_s.size:>5} points "
            f"{s.t_s.min():6.2f}-{s.t_s.max():6.2f} s  "
            f"{s.value_ms.min():6.2f} to {s.value_ms.max():5.2f} m/s"
        )
    print(f"{len(measured_bands(series))} bands; written {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
