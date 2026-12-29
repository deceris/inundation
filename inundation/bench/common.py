"""Shared data, plotting, fingerprint, and invariant helpers for benchmarks."""

from __future__ import annotations

import csv
import datetime
import hashlib
import heapq
import json
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..mesh.loader import load_mesh_file
from ..tuning import (
    FINAL_TIME_TOLERANCE_S,
    FLUXES,
    MIN_DEPTH_THRESHOLD_M,
    MIN_REPEATS_FOR_DETERMINISM,
    MIN_SNAPSHOTS,
    MIN_VALID_CELLS,
    MIN_VOLUME_RATIO,
    MIN_WET_CELLS,
    SCHEMES,
    WET_CELL_THRESHOLD,
)
from ..workflow import (
    PointSource,
    SimulationPhase,
    SWEWorkflow,
    WorkflowResult,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


# Deterministic two-phase threat-run schedule.
_PHASE1_FLOW_RATES: tuple[float, float] = (300.0, 306.0)
_PHASE2_FLOW_RATES: tuple[float, float] = (320.0, 314.5)


@dataclass(frozen=True)
class RunFingerprint:
    """Stable fingerprint + invariants for one simulation run.

    ``steps_total`` is populated for both backends — ``WorkflowResult.steps_total``
    is sourced from ``getattr(self.solver, "steps_total", 0)`` and the Vulkan
    ``SWESolver`` base class maintains the counter (see ``swe_gpu.py``).
    """

    run_index: int
    solver_impl: str
    snap_count: int
    snap_times: list[float]
    snap_times_hash: str
    snapshot_hashes: list[str]
    h_final_hash: str
    volume_final_bits: int
    volume_injected_bits: int
    max_depth: float
    wet_cells_final: int
    wall_seconds: float
    steps_total: int
    invariant_ok: bool
    invariant_reason: str


def add_scheme_argument(parser: argparse.ArgumentParser) -> None:
    """``--scheme``: the scheme every run of a harness uses."""
    parser.add_argument(
        "--scheme",
        choices=SCHEMES,
        default="fv1_heun",
        help="scheme for every run (WorkflowConfig.scheme)",
    )


def add_flux_argument(parser: argparse.ArgumentParser) -> None:
    """``--flux``: the face flux (Riemann solver) every run uses."""
    parser.add_argument(
        "--flux",
        choices=FLUXES,
        default="hllc",
        help="face flux for every run (WorkflowConfig.flux)",
    )


def add_schemes_argument(parser: argparse.ArgumentParser) -> None:
    """``--schemes``: several schemes in one run of a harness that otherwise runs ``--scheme``."""
    parser.add_argument(
        "--schemes",
        default=None,
        help=f"CSV of {SCHEMES}, one run each, in place of --scheme (the second-order ones "
        "need gpu_resident_batch)",
    )


def parse_schemes(text: str) -> list[str]:
    """``--schemes``: a comma-separated list of SCHEMES, in its order, each once."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in SCHEMES]
    if unknown or not names:
        raise ValueError(f"unsupported scheme(s) {text!r}; use {SCHEMES}")
    return list(dict.fromkeys(names))


def second_order(schemes: Sequence[str]) -> str:
    """The scheme a harness compares with first order: the first other one it ran."""
    return next((name for name in schemes if name != "fv1_heun"), "muscl_heun")


def hash_array(arr: NDArray[np.floating[Any]]) -> str:
    a = np.ascontiguousarray(arr)
    data = a.view(np.uint8).tobytes()
    return hashlib.blake2b(data, digest_size=32).hexdigest()


def float64_bits(value: float) -> int:
    return int(np.asarray([value], dtype=np.float64).view(np.uint64)[0])


def validate_run_invariants(
    snap_times: NDArray[np.floating[Any]],
    snapshots: Sequence[NDArray[np.floating[Any]]],
    h_final: NDArray[np.floating[Any]],
    volume_final: float,
    volume_injected: float,
    expected_final_time_s: float,
    *,
    min_snapshots: int = MIN_SNAPSHOTS,
) -> tuple[bool, str]:
    """Validate production-like correctness invariants for one run.

    The ``min_snapshots`` kwarg lets shorter warm-start half-runs use a lower
    bar without weakening the full-duration determinism/parity checks.
    """
    if len(snapshots) < min_snapshots:
        return False, f"too_few_snapshots:{len(snapshots)}"
    if not np.all(np.diff(snap_times) >= 0.0):
        return False, "non_monotonic_snap_times"
    if abs(snap_times[-1] - expected_final_time_s) > FINAL_TIME_TOLERANCE_S:
        return False, f"unexpected_final_time:{snap_times[-1]:.3f}"
    if not np.isfinite(h_final).all():
        return False, "h_final_non_finite"
    max_depth = float(np.max(h_final))
    if max_depth <= MIN_DEPTH_THRESHOLD_M:
        return False, f"max_depth_too_small:{max_depth:.6f}"
    wet_cells_final = int(np.count_nonzero(h_final > WET_CELL_THRESHOLD))
    if wet_cells_final < MIN_WET_CELLS:
        return False, f"too_few_wet_cells:{wet_cells_final}"
    if volume_injected <= 0.0:
        return False, f"invalid_volume_injected:{volume_injected:.3f}"
    vol_ratio = volume_final / volume_injected
    if not np.isfinite(vol_ratio):
        return False, "volume_ratio_non_finite"
    if vol_ratio < MIN_VOLUME_RATIO:
        return False, f"volume_ratio_too_small:{vol_ratio:.6f}"
    return True, "ok"


# ── Gate primitives (pure: arrays and scalars only, no solver objects) ──────
# The harnesses' _evaluate_case functions take a live SWEWorkflow, so they can
# only run behind a GPU and cannot be unit-tested. These are the pieces that
# every harness repeats; keeping them free of solver objects is what makes the
# scoring logic testable on a clean checkout.


def nearest_cell_indices(
    cx: NDArray[np.floating[Any]],
    cy: NDArray[np.floating[Any]],
    points: NDArray[np.floating[Any]],
) -> NDArray[np.int64]:
    """Index of the cell centroid nearest each ``(x, y)`` in ``points``."""
    cx64 = np.asarray(cx, dtype=np.float64)
    cy64 = np.asarray(cy, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if cx64.shape != cy64.shape:
        raise ValueError(f"cx and cy must match, got {cx64.shape} and {cy64.shape}")
    if cx64.size == 0:
        raise ValueError("no cell centroids given")
    nearest = np.empty(pts.shape[0], dtype=np.int64)
    for k, (px, py) in enumerate(pts):
        nearest[k] = int(np.argmin((cx64 - px) ** 2 + (cy64 - py) ** 2))
    return nearest


def volume_drift_rel(volume_final_m3: float, volume_reference_m3: float) -> float:
    """Relative volume drift; ``inf`` when the reference is non-positive.

    The guard matters: a case whose reference volume is zero (nothing injected,
    nothing initially present) must fail its mass gate rather than divide by
    zero and report a spurious pass.
    """
    if not volume_reference_m3 > 0.0:
        return float("inf")
    return abs(volume_final_m3 - volume_reference_m3) / volume_reference_m3


def check_state_health(
    h_final: NDArray[np.floating[Any]], *, min_depth_tol: float = 0.0
) -> tuple[bool, float, list[str]]:
    """Finiteness + positivity of a final depth field.

    Returns ``(finite, min_depth, fail_reasons)``. ``min_depth_tol`` is the
    most negative depth tolerated: 0.0 for the frictionless analytical cases,
    a small negative for the wetting/drying ones where the clamp can leave
    round-off below zero.
    """
    h = np.asarray(h_final)
    finite = bool(np.isfinite(h).all())
    min_depth = float(h.min()) if h.size else 0.0
    reasons: list[str] = []
    if not finite:
        reasons.append("h_final_non_finite")
    if min_depth < min_depth_tol:
        reasons.append(f"negative_depth:{min_depth:.3e}")
    return finite, min_depth, reasons


def l1_relative_error(
    actual: NDArray[np.floating[Any]], reference: NDArray[np.floating[Any]]
) -> float:
    """``sum|actual - reference| / sum|reference|``; ``inf`` if the reference is zero."""
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {r.shape}")
    denom = float(np.abs(r).sum())
    if denom <= 0.0:
        return float("inf")
    return float(np.abs(a - r).sum() / denom)


def max_relative_error(
    actual: NDArray[np.floating[Any]], reference: NDArray[np.floating[Any]]
) -> float:
    """Largest relative error where both values are finite and the reference positive.

    Entries the simulation never reached (``inf``) are skipped rather than
    poisoning the reduction; ``inf`` is returned only when nothing is
    comparable at all.
    """
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {r.shape}")
    usable = np.isfinite(a) & np.isfinite(r) & (r > 0.0)
    if not bool(usable.any()):
        return float("inf")
    return float((np.abs(a[usable] - r[usable]) / r[usable]).max())


@dataclass(frozen=True)
class ConvergenceFit:
    """Observed order of accuracy of an error metric under mesh refinement."""

    order: float
    pairwise_orders: list[float]
    monotone: bool


def observed_order(dx: Sequence[float], error: Sequence[float]) -> ConvergenceFit:
    """Fit ``error ~ dx**p`` over a refinement sequence given coarse-to-fine.

    ``order`` is the least-squares slope of ``log(error)`` against ``log(dx)``;
    ``pairwise_orders`` is the same ratio taken between consecutive levels, which
    is what exposes a curve that starts at the scheme's order and then flattens.
    ``monotone`` is the load-bearing one: truncation error must fall under
    refinement, so a level where it does not is evidence of a non-discretisation
    error floor regardless of what the fitted slope says.
    """
    h = np.asarray(dx, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    if h.shape != e.shape:
        raise ValueError(f"shape mismatch: {h.shape} vs {e.shape}")
    if h.size < 2:
        raise ValueError("need at least two refinement levels")
    if not bool(np.all(np.diff(h) < 0.0)):
        raise ValueError("dx must be strictly decreasing (coarse to fine)")
    if not bool(np.all(np.isfinite(e) & (e > 0.0))):
        raise ValueError("errors must be finite and positive to fit an order")
    log_h, log_e = np.log(h), np.log(e)
    pairwise = np.diff(log_e) / np.diff(log_h)
    slope = float(np.polyfit(log_h, log_e, 1)[0])
    return ConvergenceFit(
        order=slope,
        pairwise_orders=[float(p) for p in pairwise],
        monotone=bool(np.all(np.diff(e) < 0.0)),
    )


def build_fingerprint(
    run_index: int,
    solver_impl: str,
    result: WorkflowResult,
    expected_final_time_s: float,
    *,
    min_snapshots: int = MIN_SNAPSHOTS,
) -> RunFingerprint:
    """Build a RunFingerprint from a completed WorkflowResult."""
    snap_times = np.asarray(result.snap_times, dtype=np.float64)
    snapshots = [np.asarray(s, dtype=np.float32) for s in result.snapshots]
    h_final = np.asarray(result.h_final, dtype=np.float32)
    invariant_ok, invariant_reason = validate_run_invariants(
        snap_times=snap_times,
        snapshots=snapshots,
        h_final=h_final,
        volume_final=float(result.volume_final_m3),
        volume_injected=float(result.volume_injected_m3),
        expected_final_time_s=expected_final_time_s,
        min_snapshots=min_snapshots,
    )
    return RunFingerprint(
        run_index=run_index,
        solver_impl=solver_impl,
        snap_count=len(snapshots),
        snap_times=[float(t) for t in snap_times],
        snap_times_hash=hash_array(snap_times),
        snapshot_hashes=[hash_array(s) for s in snapshots],
        h_final_hash=hash_array(h_final),
        volume_final_bits=float64_bits(result.volume_final_m3),
        volume_injected_bits=float64_bits(result.volume_injected_m3),
        max_depth=float(np.max(h_final)) if h_final.size else 0.0,
        wet_cells_final=int(np.count_nonzero(h_final > WET_CELL_THRESHOLD)),
        wall_seconds=float(result.wall_seconds),
        steps_total=int(result.steps_total),
        invariant_ok=invariant_ok,
        invariant_reason=invariant_reason,
    )


def _mesh_vertices_for_plot(
    workflow: SWEWorkflow,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    """Raw (verts, faces, face_offsets) for plotting, re-reading the mesh if needed.

    ``prepare()`` only populates these on the mesh-file path — a geometry-cache
    hit stores geom+perm alone — so the mesh is re-read here for plotting. A
    cache-only workflow has no mesh file to fall back on.
    """
    verts = workflow.verts
    faces_flat = workflow.faces_flat
    face_offsets = workflow.face_offsets
    if verts is not None and faces_flat is not None and face_offsets is not None:
        return verts, faces_flat, face_offsets

    mesh_source = workflow.config.mesh_source
    if mesh_source is None:
        raise RuntimeError(
            "plotting needs the original mesh file, but this workflow was prepared "
            "from a geometry cache artifact (config.mesh_source is None)"
        )
    sys.stdout.write(f"[plot] re-loading mesh for plotting: {mesh_source}\n")
    sys.stdout.flush()
    verts, faces_flat, face_offsets, _zb, _manning_n = load_mesh_file(
        mesh_source, allow_unverified=workflow.config.allow_unverified_mesh
    )
    return verts, faces_flat, face_offsets


def save_depth_png(
    workflow: SWEWorkflow,
    h_final: NDArray[np.float32],
    t_final_s: float,
    out_path: Path,
) -> None:
    """Save a water-depth PNG. Requires matplotlib (--viz extra)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.colors import LinearSegmentedColormap, Normalize
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for --plot[/-dir]. Install with: "
            'uv pip install -e ".[viz]" (or pip install -r requirements.txt)'
        ) from exc

    if workflow.geom is None or workflow.perm is None:
        raise RuntimeError("Workflow must be prepared before plotting depth")

    verts, faces_flat, face_offsets = _mesh_vertices_for_plot(workflow)

    perm = workflow.perm
    n_cells = workflow.geom.area.shape[0]

    polygons_reordered: list[NDArray[np.float64]] = []
    for new_i in range(n_cells):
        old_i = int(perm[new_i])
        idx = faces_flat[face_offsets[old_i] : face_offsets[old_i + 1]]
        polygons_reordered.append(verts[idx])

    water_cmap_offset = 0.28
    water_base: NDArray[np.floating[Any]] = cast(
        "NDArray[np.floating[Any]]",
        cast("Any", plt.cm.Blues)(np.linspace(water_cmap_offset, 1.0, 256)),
    )
    water_cmap = LinearSegmentedColormap.from_list("BluesOffset", water_base)

    _plt: Any = plt
    fig_ax: tuple[Figure, Axes] = cast("tuple[Figure, Axes]", _plt.subplots(1, 1, figsize=(13, 5)))
    fig, ax = fig_ax
    pc = PolyCollection(
        polygons_reordered,
        array=h_final,
        cmap=water_cmap,
        edgecolors="face",
        linewidths=0.1,
        norm=Normalize(vmin=0.0, vmax=4.0),
    )
    ax.add_collection(pc)
    ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
    ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
    cast("Any", fig).colorbar(pc, ax=ax, label="h [m]")
    ax.set_aspect("equal")
    cast("Any", ax).set_title(f"Water depth at t={t_final_s:.1f}s")
    cast("Any", ax).set_xlabel("x")
    cast("Any", ax).set_ylabel("y")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    cast("Any", fig).savefig(out_path, dpi=300)
    plt.close(fig)
    sys.stdout.write(f"[plot] water-depth PNG saved: {out_path}\n")
    sys.stdout.flush()


def _reordered_polygons(
    workflow: SWEWorkflow,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Build per-cell polygons (solver order) + vertex array for plotting."""
    if workflow.geom is None or workflow.perm is None:
        raise RuntimeError("Workflow must be prepared before plotting depth")
    verts, faces_flat, face_offsets = _mesh_vertices_for_plot(workflow)
    perm = workflow.perm
    n_cells = workflow.geom.area.shape[0]
    polygons: list[NDArray[np.float64]] = []
    for new_i in range(n_cells):
        old_i = int(perm[new_i])
        idx = faces_flat[face_offsets[old_i] : face_offsets[old_i + 1]]
        polygons.append(verts[idx])
    return polygons, verts


def resample_snapshots_uniform(
    snapshots: Sequence[NDArray[np.floating[Any]]],
    snap_times: Sequence[float],
    n_frames: int,
) -> tuple[list[NDArray[np.floating[Any]]], list[float]]:
    """Pick the snapshot nearest each of ``n_frames`` evenly spaced sim times.

    Solvers emit a snapshot at every phase boundary as well as on the output
    interval, so a run whose hydrograph is chopped into many short phases
    returns frames bunched into the inflow window — an animation that races
    once the phases end. Resampling on simulated time restores constant
    playback speed; repeated frames where nothing new was captured are
    intentional.
    """
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    times = np.asarray(snap_times, dtype=np.float64)
    if times.shape[0] != len(snapshots):
        raise ValueError("snapshots and snap_times must have equal length")
    targets = np.linspace(float(times[0]), float(times[-1]), n_frames)
    right = np.clip(np.searchsorted(times, targets), 1, times.shape[0] - 1)
    left = right - 1
    nearest = np.where(targets - times[left] <= times[right] - targets, left, right)
    return [snapshots[int(i)] for i in nearest], [float(t) for t in targets]


# Animations are embedded in the report, so their size is capped: the longer side of the
# image and the number of frames (thinned evenly over the given ones).
GIF_MAX_SIDE_PX = 900
GIF_MAX_FRAMES = 120
_GIF_DPI = 100.0


def thin_frames[T](
    frames: Sequence[T], times: Sequence[float], limit: int = GIF_MAX_FRAMES
) -> tuple[list[T], list[float]]:
    """At most ``limit`` frames, evenly spaced over the given ones (first and last kept)."""
    if len(frames) != len(times):
        raise ValueError("need one time per frame")
    if len(frames) <= limit:
        return list(frames), [float(t) for t in times]
    keep = np.unique(np.linspace(0, len(frames) - 1, limit).round().astype(np.int64))
    return [frames[int(i)] for i in keep], [float(times[int(i)]) for i in keep]


def gif_dpi(figsize: tuple[float, float]) -> float:
    """The resolution that keeps the longer side of a figure within ``GIF_MAX_SIDE_PX``."""
    return min(_GIF_DPI, GIF_MAX_SIDE_PX / max(figsize))


def rasterise_cells(
    polygons: Sequence[NDArray[np.floating[Any]]],
    x_cols: NDArray[np.float64],
    y_rows: NDArray[np.float64],
) -> NDArray[np.int32]:
    """The polygon each pixel belongs to, -1 where none: shape ``(len(y_rows), len(x_cols))``.

    ``x_cols`` and ``y_rows`` are the evenly spaced coordinates of the pixel centres (rows
    from the top, so ``y_rows`` usually falls). A pixel on a shared edge goes to the later
    polygon. Done once per mesh; every frame is then a lookup through this array.
    """
    from PIL import Image, ImageDraw

    width, height = int(x_cols.shape[0]), int(y_rows.shape[0])
    sx = float(x_cols[1] - x_cols[0]) if width > 1 else 1.0
    sy = float(y_rows[1] - y_rows[0]) if height > 1 else -1.0
    image = Image.new("I", (width, height), -1)
    draw = ImageDraw.Draw(image)
    for index, polygon in enumerate(polygons):
        xy = np.empty((polygon.shape[0], 2), np.float64)
        xy[:, 0] = (polygon[:, 0] - x_cols[0]) / sx
        xy[:, 1] = (polygon[:, 1] - y_rows[0]) / sy
        draw.polygon(xy.ravel().tolist(), fill=index)
    return np.asarray(image, dtype=np.int32)


def _figure_rgb(fig: Any) -> NDArray[np.uint8]:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()


def write_depth_gif(
    fig: Any,
    ax: Any,
    element_of_pixel: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.int32]],
    depths: Sequence[NDArray[np.floating[Any]]],
    titles: Sequence[str],
    out_path: Path,
    *,
    vmax: float,
    water_alpha: float = 1.0,
    element_rgb: NDArray[np.uint8] | None = None,
    decorate: Callable[[Any], None] | None = None,
    cmap: Any | None = None,
    dry_m: float | None = None,
    fps: int = 12,
) -> None:
    """Write a depth animation whose frames are array lookups over a figure drawn once.

    ``fig``/``ax`` hold everything that does not change (axes, labels, colour bars, and
    any background drawn in the axes); matplotlib renders them once. ``element_of_pixel(
    x, y)`` gives, for the pixel centres of the axes, the element (mesh cell, raster cell)
    under each pixel or -1; it is called once. Each entry of ``depths`` is one depth per
    element. A frame is the drawn figure with, inside the axes, ``element_rgb`` (one
    colour per element, the terrain; None keeps what matplotlib drew) and over it the
    water colour of every wet element, blended at ``water_alpha``. Dry is a depth not above
    ``dry_m`` (by default 0.1 % of ``vmax``, at least 0.1 mm) or not finite. ``cmap`` is the
    colour scale from 0 to ``vmax`` (by default ``water_colormap()``); the caller draws the
    matching colour bar. ``decorate(ax)`` draws markers that
    stay on top of the water. The title of each frame is written with Pillow in the
    place and font of the axes title. All frames share one colour table.
    """
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    if len(depths) != len(titles) or not depths:
        raise ValueError("need one title per frame and at least one frame")
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    title = ax.set_title("Xg")
    fig.tight_layout()
    fig.canvas.draw()
    height = int(fig.canvas.get_width_height()[1])
    title_box = title.get_window_extent()
    title_xy = (0.5 * (title_box.x0 + title_box.x1), height - 0.5 * (title_box.y0 + title_box.y1))
    font = ImageFont.truetype(
        font_manager.findfont(title.get_fontproperties()),
        max(round(float(title.get_fontsize()) * float(fig.dpi) / 72.0), 6),
    )
    title.set_text("")
    base = _figure_rgb(fig)
    marks: NDArray[np.bool_] | None = None
    top = base
    if decorate is not None:
        decorate(ax)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        top = _figure_rgb(fig)
        marks = np.any(top != base, axis=2)

    # The pixels strictly inside the axes frame, and the data coordinates of their centres.
    box = ax.get_window_extent()
    c0, c1 = int(np.ceil(box.x0)) + 1, int(np.floor(box.x1))
    r0, r1 = int(np.ceil(height - box.y1)) + 1, int(np.floor(height - box.y0))
    to_data = ax.transData.inverted()
    cols = np.arange(c0, c1, dtype=np.float64) + 0.5
    rows = np.arange(r0, r1, dtype=np.float64) + 0.5
    x_cols = np.asarray(
        to_data.transform(np.column_stack([cols, np.zeros_like(cols)])), np.float64
    )[:, 0]
    y_rows = np.asarray(
        to_data.transform(np.column_stack([np.zeros_like(rows), height - rows])), np.float64
    )[:, 1]
    element = np.asarray(element_of_pixel(x_cols, y_rows), dtype=np.int64)
    inside = element >= 0
    flat = element[inside]

    region = base[r0:r1, c0:c1].copy()
    if element_rgb is not None:
        region[inside] = element_rgb[flat]
    base[r0:r1, c0:c1] = region
    ground = region[inside].astype(np.float32)

    scale_cmap = water_colormap() if cmap is None else cmap
    lut = np.asarray(scale_cmap(np.linspace(0.0, 1.0, 256)), np.float64)[:, :3]
    lut8 = np.round(lut * 255.0).astype(np.uint8)
    dry = max(1e-4, 1e-3 * vmax) if dry_m is None else dry_m

    def frame_rgb(k: int) -> NDArray[np.uint8]:
        h = np.asarray(depths[k], dtype=np.float32).ravel()[flat]
        wet = np.isfinite(h) & (h > dry)
        level = np.clip(np.nan_to_num(h[wet]) * (255.0 / vmax), 0.0, 255.0).astype(np.uint8)
        colours = lut8[level]
        if water_alpha < 1.0:
            mixed = water_alpha * colours + (1.0 - water_alpha) * ground[wet]
            colours = np.round(mixed).astype(np.uint8)
        pixels = region[inside]
        pixels[wet] = colours
        image = base.copy()
        view = image[r0:r1, c0:c1]
        view[inside] = pixels
        if marks is not None:
            image[marks] = top[marks]
        return image

    # One colour table for every frame: the drawn figure, the terrain, and the whole water
    # scale (over mid-grey when it is blended), so no frame needs its own.
    scale = np.repeat(lut8[None, :, :], max(base.shape[0] // 6, 1), axis=0)
    if water_alpha < 1.0:
        scale = np.round(water_alpha * scale + (1.0 - water_alpha) * 128.0).astype(np.uint8)
    scale = np.resize(scale, (scale.shape[0], base.shape[1], 3))
    sample = np.concatenate([top, base, frame_rgb(len(depths) - 1), scale], axis=0)
    palette = Image.fromarray(sample).quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    images: list[Any] = []
    for k, text in enumerate(titles):
        image = Image.fromarray(frame_rgb(k))
        ImageDraw.Draw(image).text(title_xy, text, fill=(0, 0, 0), font=font, anchor="mm")
        images.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=False,
    )


def grid_cells(
    extent: tuple[float, float, float, float], nx: int, ny: int
) -> Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.int32]]:
    """``element_of_pixel`` of ``write_depth_gif`` for a regular grid.

    The grid has ``ny`` rows (south first) of ``nx`` cells over ``extent`` (x0, x1, y0,
    y1); the element is the row-major index, -1 outside the grid.
    """
    dx = (extent[1] - extent[0]) / nx
    dy = (extent[3] - extent[2]) / ny

    def cell(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.int32]:
        col = np.floor((x - extent[0]) / dx).astype(np.int64)
        row = np.floor((y - extent[2]) / dy).astype(np.int64)
        outside = ((row < 0) | (row >= ny))[:, None] | ((col < 0) | (col >= nx))[None, :]
        return np.where(outside, -1, row[:, None] * nx + col[None, :]).astype(np.int32)

    return cell


_TERRAIN_GREENS = ["#14532d", "#3f6212", "#65a30d", "#a3b18a", "#dcedc8"]


def save_depth_gif(
    workflow: SWEWorkflow,
    snapshots: Sequence[NDArray[np.floating[Any]]],
    snap_times: Sequence[float],
    out_path: Path,
    *,
    vmax: float,
    title_prefix: str = "",
    fps: int = 12,
) -> None:
    """Save a top-down water-depth animation (gif). Requires matplotlib + pillow (viz extra).

    The mesh is rasterised once (``rasterise_cells``); a frame is then a lookup of each
    pixel's cell (``write_depth_gif``), not a redraw of the cells. At most
    ``GIF_MAX_FRAMES`` frames are written.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, Normalize
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib (+ pillow for the gif writer) is required for the 2D gif. "
            'Install with: uv pip install -e ".[viz]"'
        ) from exc

    frames = [
        (float(t), np.asarray(s, np.float32))
        for s, t in zip(snapshots, snap_times, strict=True)
        if t > 0.0
    ]
    if not frames:
        raise RuntimeError("gif run produced no usable snapshots")
    depths, times = thin_frames([h for _, h in frames], [t for t, _ in frames])

    polygons, verts = _reordered_polygons(workflow)
    if workflow.geom is None:
        raise RuntimeError("Workflow must be prepared before plotting depth")
    zb = np.asarray(workflow.geom.zb, np.float32)

    # Terrain background: green gradient by bed elevation (low -> high).
    terrain_cmap: Any = LinearSegmentedColormap.from_list("TerrainGreens", _TERRAIN_GREENS)
    z_lo = float(zb.min())
    z_hi = float(zb.max())
    if z_hi - z_lo < 1e-6:  # flat bed -> uniform terrain color
        z_hi = z_lo + 1.0
    terrain_norm = Normalize(vmin=z_lo, vmax=z_hi)
    terrain_rgb = np.round(
        np.asarray(terrain_cmap(terrain_norm(zb)), np.float64)[:, :3] * 255.0
    ).astype(np.uint8)

    _plt: Any = plt
    fig: Any
    ax: Any
    figsize = (6.0, 5.0)
    fig, ax = _plt.subplots(figsize=figsize, dpi=gif_dpi(figsize))
    ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
    ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    terrain_sm: Any = _plt.cm.ScalarMappable(norm=terrain_norm, cmap=terrain_cmap)
    water_sm: Any = _plt.cm.ScalarMappable(
        norm=Normalize(vmin=0.0, vmax=vmax), cmap=water_colormap()
    )
    fig.colorbar(terrain_sm, ax=ax, label="bed z [m]")
    fig.colorbar(water_sm, ax=ax, label="h [m]")
    try:
        write_depth_gif(
            fig,
            ax,
            lambda x, y: rasterise_cells(polygons, x, y),
            depths,
            [f"{title_prefix}t={t:.2f}s" for t in times],
            out_path,
            vmax=vmax,
            element_rgb=terrain_rgb,
            fps=fps,
        )
    finally:
        _plt.close(fig)
    sys.stdout.write(f"[gif] top-down depth animation saved: {out_path} ({len(depths)} frames)\n")
    sys.stdout.flush()


def hillshade(
    bed: NDArray[np.floating[Any]],
    dx: float,
    *,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> NDArray[np.float64]:
    """Lambertian hillshade in [0, 1] of a row-major (south row first) bed raster; NaN stays NaN.

    Light from ``azimuth_deg`` (clockwise from north) at ``altitude_deg`` above the horizon.
    """
    z = np.asarray(bed, dtype=np.float64)
    filled = np.where(np.isfinite(z), z, np.nanmean(z))
    dz_dy, dz_dx = np.gradient(filled, dx)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    # Unit normal (-dz/dx, -dz/dy, 1) against the unit vector toward the light.
    lx, ly, lz = np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)
    shade = (-dz_dx * lx - dz_dy * ly + lz) / np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
    return np.where(np.isfinite(z), np.clip(shade, 0.0, 1.0), np.nan)


def water_colormap() -> Any:
    """Blues without its near-white end, so shallow water shows over terrain."""
    plt, _ = _plot_imports()
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "BluesOffset", plt.get_cmap("Blues")(np.linspace(0.28, 1.0, 256))
    )


def save_raster_depth_gif(
    frames: Sequence[NDArray[np.floating[Any]]],
    frame_times: Sequence[float],
    bed: NDArray[np.floating[Any]],
    out_path: Path,
    *,
    extent: tuple[float, float, float, float],
    vmax: float,
    title_prefix: str = "",
    contour_step_m: float | None = None,
    decorate: Callable[[Any], None] | None = None,
    figsize: tuple[float, float] = (12.0, 6.0),
    fps: int = 12,
) -> None:
    """Depth over a hillshade for a regular grid (frames and bed are row-major rasters).

    Dry cells (depth not above 0.1 % of ``vmax``, at least 0.1 mm) and NaN cells show the
    terrain. ``contour_step_m`` adds bed contours; ``decorate(ax)`` draws markers once.
    The title carries the time of each frame. The hillshade, contours, axes and markers
    are drawn once; a frame is a lookup of each pixel's grid cell (``write_depth_gif``).
    The longer side is at most ``GIF_MAX_SIDE_PX`` and at most ``GIF_MAX_FRAMES`` frames
    are written. Requires matplotlib + pillow (viz extra).
    """
    plt, _ = _plot_imports()
    from matplotlib.colors import Normalize

    if len(frames) != len(frame_times) or not frames:
        raise ValueError("need one time per frame and at least one frame")
    shown, times = thin_frames(frames, frame_times)
    z = np.asarray(bed, dtype=np.float64)
    ny, nx = z.shape
    dx = (extent[1] - extent[0]) / nx
    fig, ax = plt.subplots(figsize=figsize, dpi=gif_dpi(figsize))
    ax.imshow(hillshade(z, dx), origin="lower", extent=extent, cmap="gray", vmin=0.0, vmax=1.0)
    if contour_step_m is not None and np.isfinite(z).any():
        levels = np.arange(
            np.ceil(np.nanmin(z) / contour_step_m) * contour_step_m, np.nanmax(z), contour_step_m
        )
        if levels.size:
            ax.contour(z, levels=levels, origin="lower", extent=extent, colors="saddlebrown",
                       linewidths=0.3, alpha=0.6)  # fmt: skip
    water_sm = plt.cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax), cmap=water_colormap())
    fig.colorbar(water_sm, ax=ax, label="Depth [m]", shrink=0.8)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    try:
        write_depth_gif(
            fig,
            ax,
            grid_cells(extent, nx, ny),
            shown,
            [f"{title_prefix}t = {t:.0f} s" for t in times],
            out_path,
            vmax=vmax,
            water_alpha=0.9,
            decorate=decorate,
            fps=fps,
        )
    finally:
        plt.close(fig)
    sys.stdout.write(f"[gif] raster depth animation saved: {out_path} ({len(shown)} frames)\n")
    sys.stdout.flush()


def save_profile_gif(
    workflow: SWEWorkflow,
    snapshots: Sequence[NDArray[np.floating[Any]]],
    snap_times: Sequence[float],
    out_path: Path,
    *,
    vmax: float,
    title_prefix: str = "",
    fps: int = 12,
) -> None:
    """Save a longitudinal side-view (bed + water surface vs x) animation (gif).

    Cells are aggregated into along-channel (x) bins and averaged across the
    width, so this is meaningful for prismatic (y-independent) beds such as
    the momentum-obstruction case. Requires matplotlib + pillow (viz extra).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.animation as manimation
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib (+ pillow for the gif writer) is required for the profile gif. "
            'Install with: uv pip install -e ".[viz]"'
        ) from exc

    if workflow.geom is None:
        raise RuntimeError("Workflow must be prepared before plotting a profile")

    frames = [
        (float(t), np.asarray(s, np.float32))
        for s, t in zip(snapshots, snap_times, strict=True)
        if t > 0.0
    ]
    if not frames:
        raise RuntimeError("gif run produced no usable snapshots")

    cx = workflow.geom.world_centroid[:, 0]
    zb = np.asarray(workflow.geom.zb, np.float64)

    # Aggregate into along-channel bins (average across the width per x).
    xs, inv = np.unique(np.round(cx, 6), return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    zb_prof = np.bincount(inv, weights=zb) / counts
    order = np.argsort(xs)
    xs = xs[order]
    zb_prof = zb_prof[order]

    def _profile(h: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        h_prof = np.bincount(inv, weights=np.asarray(h, np.float64)) / counts
        return h_prof[order]

    dry_thresh = max(1e-4, 1e-3 * vmax)
    wse_max = max(float((zb_prof + _profile(h)).max()) for _t, h in frames)
    z_lo = float(zb_prof.min())
    z_hi = max(float(zb_prof.max()), wse_max)
    pad = 0.08 * max(z_hi - z_lo, 1.0)

    _plt: Any = plt
    _manim: Any = manimation
    fig: Any
    ax: Any
    fig, ax = _plt.subplots(figsize=(8, 4))
    ax.fill_between(xs, z_lo - pad, zb_prof, color="#6b4f2a", zorder=1)
    ax.plot(xs, zb_prof, color="#3f2d16", linewidth=1.2, zorder=3)
    water_artists: list[Any] = []

    def _draw(frame: int) -> None:
        t_snap, h = frames[frame]
        for art in water_artists:
            art.remove()
        water_artists.clear()
        prof = _profile(h)
        wse = zb_prof + prof
        wet = prof > dry_thresh
        fill = ax.fill_between(xs, zb_prof, wse, where=wet, color="#2563eb", alpha=0.75, zorder=2)
        water_artists.append(fill)
        (line,) = ax.plot(
            np.where(wet, xs, np.nan),
            np.where(wet, wse, np.nan),
            color="#1e3a8a",
            linewidth=1.0,
            zorder=4,
        )
        water_artists.append(line)
        ax.set_title(f"{title_prefix}t={t_snap:.2f}s (side view)")

    ax.set_xlim(float(xs.min()), float(xs.max()))
    ax.set_ylim(z_lo - pad, z_hi + pad)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("elevation [m]")
    _draw(0)

    anim: Any = _manim.FuncAnimation(fig, _draw, frames=len(frames), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=_manim.PillowWriter(fps=fps))
    _plt.close(fig)
    sys.stdout.write(
        f"[gif] side-view profile animation saved: {out_path} ({len(frames)} frames)\n"
    )
    sys.stdout.flush()


def water_surface_elevation(
    snapshots: Sequence[NDArray[np.floating[Any]]],
    bed: NDArray[np.floating[Any]],
    cells: NDArray[np.integer[Any]],
) -> NDArray[np.float64]:
    """Return WSE [m] for ordered gauge cells across snapshot times."""
    h = np.asarray(snapshots, dtype=np.float64)[:, np.asarray(cells, dtype=np.int64)]
    return h + np.asarray(bed, dtype=np.float64)[np.asarray(cells, dtype=np.int64)]


def speed_from_momentum(
    hu_snapshots: Sequence[NDArray[np.floating[Any]]] | None,
    hv_snapshots: Sequence[NDArray[np.floating[Any]]] | None,
    depth_snapshots: Sequence[NDArray[np.floating[Any]]],
    cells: NDArray[np.integer[Any]] | None = None,
    *,
    dry_floor: float = 1e-9,
    wet_depth: float = 0.0,
) -> NDArray[np.float64] | None:
    """Return speed [m/s], or None when momentum snapshots are unavailable.

    Speed is 0 where the depth is below ``wet_depth``.
    """
    if hu_snapshots is None or hv_snapshots is None:
        return None
    hu = np.asarray(hu_snapshots, dtype=np.float64)
    hv = np.asarray(hv_snapshots, dtype=np.float64)
    h = np.asarray(depth_snapshots, dtype=np.float64)
    speed = np.where(h >= wet_depth, np.hypot(hu, hv) / np.maximum(h, dry_floor), 0.0)
    return speed if cells is None else speed[:, np.asarray(cells, dtype=np.int64)]


def _plot_imports() -> tuple[Any, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for --plot[/-dir]. Install with: "
            'uv pip install -e ".[viz]" (or pip install -r requirements.txt)'
        ) from exc
    return plt, plt


def save_line_plot(
    times_s: Sequence[float],
    series: Sequence[NDArray[np.floating[Any]]],
    labels: Sequence[str],
    out_path: Path,
    *,
    ylabel: str,
    title: str,
    annotation: str | None = None,
) -> None:
    """Write a labeled multi-series line plot."""
    plt, _ = _plot_imports()
    fig, ax = plt.subplots(figsize=(9, 5))
    for values, label in zip(series, labels, strict=True):
        ax.plot(np.asarray(times_s) / 3600.0, values, label=label)
    if annotation:
        ax.axhline(float(annotation), color="black", linestyle="--", label="crest")
    ax.set_xlabel("Time [hours]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_faceted_line_plot(
    times_s: Sequence[float],
    values: NDArray[np.floating[Any]],
    labels: Sequence[str],
    out_path: Path,
    *,
    ylabel: str,
    title: str,
) -> None:
    """Write one small-multiple axis per ordered point."""
    plt, _ = _plot_imports()
    data = np.asarray(values, dtype=np.float64)
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, max(3, 2.0 * len(labels))), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, row, label in zip(axes, data.T, labels, strict=True):
        ax.plot(np.asarray(times_s) / 3600.0, row)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Point {label}", loc="left")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time [hours]")
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_depth_contours(
    grids: Sequence[NDArray[np.floating[Any]]],
    times_s: Sequence[float],
    out_path: Path,
    *,
    extent: tuple[float, float, float, float],
    level: float = 0.15,
) -> None:
    """Write depth maps with the requested wet-depth contour level."""
    plt, _ = _plot_imports()
    fig, axes = plt.subplots(1, len(grids), figsize=(6 * len(grids), 5), squeeze=False)
    for ax, grid, time_s in zip(axes[0], grids, times_s, strict=True):
        image = ax.imshow(grid, origin="lower", extent=extent)
        ax.contour(grid, levels=[level], origin="lower", extent=extent, colors="black")
        ax.set_title(f"t={time_s / 3600.0:g} h")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.colorbar(image, ax=ax, label="Depth [m]")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_cross_section(
    distance_m: NDArray[np.floating[Any]],
    values: NDArray[np.floating[Any]],
    out_path: Path,
    *,
    ylabel: str,
    title: str,
) -> None:
    """Write a longitudinal cross-section."""
    plt, _ = _plot_imports()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(distance_m, values)
    ax.set_xlabel("Distance west to east [m]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_pipeline_like_phases(
    workflow: SWEWorkflow,
    phase_duration_s: float,
) -> list[SimulationPhase]:
    """Return a deterministic two-phase schedule resembling production threat runs.

    Centers and radii derive from the mesh geometry.
    """
    if workflow.geom is None:
        raise RuntimeError("Workflow must be prepared before building benchmark phases")
    valid = workflow.geom.area > workflow.config.area_tol
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size < MIN_VALID_CELLS:
        raise RuntimeError("Benchmark mesh must contain at least two valid cells")
    world = workflow.geom.world_centroid
    sorted_indices = valid_indices[np.argsort(world[valid_indices, 0])]
    source_a = int(sorted_indices[sorted_indices.size // 3])
    source_b = int(sorted_indices[(sorted_indices.size * 2) // 3])
    radius_a = max(1.0, float(np.sqrt(workflow.geom.area[source_a] / np.pi)))
    radius_b = max(1.0, float(np.sqrt(workflow.geom.area[source_b] / np.pi)))
    center_a = (float(world[source_a, 0]), float(world[source_a, 1]))
    center_b = (float(world[source_b, 0]), float(world[source_b, 1]))

    def _phase(flow_rates: tuple[float, float]) -> SimulationPhase:
        return SimulationPhase(
            duration_s=phase_duration_s,
            sources=[
                PointSource(flow_rates[0], center_a, radius_a),
                PointSource(flow_rates[1], center_b, radius_b),
            ],
        )

    return [_phase(_PHASE1_FLOW_RATES), _phase(_PHASE2_FLOW_RATES)]


def compare_fingerprints_exact(a: RunFingerprint, b: RunFingerprint) -> tuple[bool, str]:
    """Bit-exact comparison — only valid for repeats of the *same* solver_impl."""
    if a.snap_count != b.snap_count:
        return False, f"snap_count mismatch: {a.snap_count} != {b.snap_count}"
    if a.snap_times_hash != b.snap_times_hash:
        return False, "snap_times_hash mismatch"
    if a.snapshot_hashes != b.snapshot_hashes:
        return False, "snapshot_hashes mismatch"
    if a.h_final_hash != b.h_final_hash:
        return False, "h_final_hash mismatch"
    if a.volume_final_bits != b.volume_final_bits:
        return False, "volume_final_bits mismatch"
    if a.volume_injected_bits != b.volume_injected_bits:
        return False, "volume_injected_bits mismatch"
    return True, "ok"


def assert_deterministic(runs: list[RunFingerprint]) -> tuple[bool | None, str]:
    if len(runs) < MIN_REPEATS_FOR_DETERMINISM:
        return None, "skipped (repeats=1)"
    reference = runs[0]
    for index, run in enumerate(runs[1:], start=1):
        ok, reason = compare_fingerprints_exact(reference, run)
        if not ok:
            return False, f"run0 vs run{index}: {reason}"
    return True, "ok"


def all_invariants_ok(runs: list[RunFingerprint]) -> tuple[bool, str]:
    for run in runs:
        if not run.invariant_ok:
            return False, f"run{run.run_index}:{run.invariant_reason}"
    return True, "ok"


def write_fingerprint_json(fingerprint: RunFingerprint, out_path: Path) -> None:
    out_path.write_text(json.dumps(asdict(fingerprint), indent=2), encoding="utf-8")


def median_wall(runs: list[RunFingerprint]) -> float:
    return statistics.median(fp.wall_seconds for fp in runs)


# ── Analytical dam-break test cases (validation-plan.md §1 Tier 1) ──────────


def build_channel_mesh(
    nx: int, ny: int, length: float, width: float
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Regular quad grid on a [0, length] x [0, width] channel (verts, quads)."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, width, ny + 1)
    xv, yv = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([xv.ravel(), yv.ravel()]).astype(np.float32)

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    quads = np.array(
        [
            [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
            for j in range(ny)
            for i in range(nx)
        ],
        dtype=np.int32,
    )
    return verts, quads


def write_mesh_parquet(
    out_path: Path,
    verts: NDArray[np.floating[Any]],
    faces: NDArray[np.int32] | Sequence[NDArray[np.int64]],
    zb: NDArray[np.float32],
    manning_n: NDArray[np.floating[Any]] | None = None,
    ids: NDArray[np.integer[Any]] | None = None,
) -> None:
    """Write a polygon mesh + per-cell ``z_mean`` bed as a parquet mesh file.

    ``faces`` is ``(N, degree)``, or one vertex index array per cell for cells of
    different degrees.

    Produces the same WKB-geometry + ``z_mean`` layout ``load_mesh_file``
    reads back. Callers provide zeros for flat-bed cases or explicit terrain
    elevations for terrain cases. ``manning_n`` adds the per-cell roughness
    column; ``ids`` the ``id`` column that culvert links name cells by. Requires the
    ``mesh-parquet`` extra.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        import shapely
        from shapely import Polygon
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pyarrow + shapely are required to write a synthetic benchmark mesh. "
            'Install with: uv pip install -e ".[mesh-parquet]"'
        ) from exc

    if isinstance(faces, np.ndarray) and faces.ndim != 2:
        raise ValueError(f"faces must be (N, degree), got shape {faces.shape}")
    if zb.shape[0] != len(faces):
        raise ValueError(f"zb has {zb.shape[0]} rows, expected {len(faces)}")

    # shapely + pyarrow inference is patchy under strict pyright (see the
    # executionEnvironments note in pyproject.toml) — go through Any aliases
    # (shapely.to_wkb's overloads are partially unknown even at import).
    _pq: Any = cast("Any", pq)
    _to_wkb: Any = cast("Any", shapely).to_wkb
    wkb_list: list[bytes] = [cast("bytes", _to_wkb(Polygon(verts[face]))) for face in faces]
    _pa: Any = pa
    columns: dict[str, Any] = {
        "geometry": _pa.array(wkb_list, type=_pa.binary()),
        "z_mean": _pa.array(zb.astype(np.float64), type=_pa.float64()),
    }
    if manning_n is not None:
        if manning_n.shape != (len(faces),):
            raise ValueError(f"manning_n has shape {manning_n.shape}, expected ({len(faces)},)")
        columns["manning_n"] = _pa.array(manning_n.astype(np.float64), type=_pa.float64())
    if ids is not None:
        if ids.shape != (len(faces),):
            raise ValueError(f"ids has shape {ids.shape}, expected ({len(faces)},)")
        columns["id"] = _pa.array(ids.astype(np.int64), type=_pa.int64())
    table: Any = _pa.table(columns)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _pq.write_table(table, out_path)


def ritter_solution(
    x: NDArray[np.floating[Any]],
    t: float,
    *,
    h_up: float,
    dam_x: float,
    g: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact Ritter (1892) dry-bed dam-break depth/velocity profile at time t.

    Instantaneous dam removal at ``dam_x`` over a flat frictionless bed,
    upstream depth ``h_up``, downstream dry. Wet front advances at
    ``2*sqrt(g*h_up)``.
    """
    if t <= 0.0:
        raise ValueError(f"t must be positive, got {t}")
    xi = (np.asarray(x, dtype=np.float64) - dam_x) / t
    c0 = float(np.sqrt(g * h_up))

    h = np.zeros_like(xi)
    u = np.zeros_like(xi)

    upstream = xi <= -c0
    h[upstream] = h_up

    fan = (~upstream) & (xi < 2.0 * c0)
    h[fan] = (2.0 * c0 - xi[fan]) ** 2 / (9.0 * g)
    u[fan] = 2.0 * (xi[fan] + c0) / 3.0
    return h, u


# ── Ritter tip metrics (docs/implementation/59-ritter-front/results.md) ──────
# Near the tip a first-order scheme's depth error is of order u dx / (9 g t), about 2 cm
# at dx 2 m, so the position of any contour shallower than that is set by the error and
# converges at half order at best. The tip volume beyond a deep contour, and the position
# of a contour compared with the same contour of the exact solution, converge at the
# scheme's order. Profiles are column means at cell centres ``x`` (ascending, uniform).


def ritter_contour_x(depth: float, t: float, *, h_up: float, dam_x: float, g: float) -> float:
    """Where the exact Ritter depth equals ``depth`` (0 < depth <= h_up) at time t."""
    if not 0.0 < depth <= h_up:
        raise ValueError(f"need 0 < depth <= h_up, got {depth}")
    if t <= 0.0:
        raise ValueError(f"t must be positive, got {t}")
    return dam_x + (2.0 * float(np.sqrt(g * h_up)) - 3.0 * float(np.sqrt(g * depth))) * t


def wet_front_x(x: NDArray[np.floating[Any]], h: NDArray[np.floating[Any]], depth: float) -> float:
    """Linearly interpolated position where ``h`` falls through ``depth`` past its last wet cell.

    NaN when no cell is deeper than ``depth``; the last centre when the last cell is wet.
    """
    xs = np.asarray(x, dtype=np.float64)
    hs = np.asarray(h, dtype=np.float64)
    wet = np.flatnonzero(hs > depth)
    if not wet.size:
        return float("nan")
    k = int(wet[-1])
    if k + 1 >= xs.size:
        return float(xs[k])
    return float(xs[k] + (hs[k] - depth) / (hs[k] - hs[k + 1]) * (xs[k + 1] - xs[k]))


def ritter_contour_lag_rel(
    x: NDArray[np.floating[Any]],
    h: NDArray[np.floating[Any]],
    t: float,
    *,
    depth: float,
    h_up: float,
    dam_x: float,
    g: float,
) -> float:
    """How far the numerical ``depth`` contour lags the exact one, over the travel 2 c0 t.

    Positive when the numerical contour is behind (upstream of) the exact one.
    """
    travel = 2.0 * float(np.sqrt(g * h_up)) * t
    exact = ritter_contour_x(depth, t, h_up=h_up, dam_x=dam_x, g=g)
    return (exact - wet_front_x(x, h, depth)) / travel


def ritter_tip_volume_rel(
    x: NDArray[np.floating[Any]],
    h: NDArray[np.floating[Any]],
    t: float,
    *,
    h_up: float,
    dam_x: float,
    g: float,
    fraction: float = 0.1,
) -> float:
    """Water in the cells beyond the exact ``fraction * h_up`` contour, numerical against exact.

    Signed relative difference of the two sums over the same cells (centre past the
    contour), the exact depth taken at the cell centres; negative when the numerical tip
    holds less water.
    """
    xs = np.asarray(x, dtype=np.float64)
    hs = np.asarray(h, dtype=np.float64)
    beyond = xs > ritter_contour_x(fraction * h_up, t, h_up=h_up, dam_x=dam_x, g=g)
    h_exact, _ = ritter_solution(xs[beyond], t, h_up=h_up, dam_x=dam_x, g=g)
    exact = float(h_exact.sum())
    if exact <= 0.0:
        raise ValueError("no exact water beyond the contour on this grid")
    return (float(hs[beyond].sum()) - exact) / exact


def stoker_middle_depth(h_up: float, h_down: float, g: float) -> float:
    """Constant-state depth h_m of the Stoker (1957) wet-bed dam-break.

    Root of the rarefaction/shock matching condition, solved by bisection
    on (h_down, h_up) — no scipy dependency.
    """
    if not 0.0 < h_down < h_up:
        raise ValueError(f"need 0 < h_down < h_up, got h_down={h_down}, h_up={h_up}")
    c0 = float(np.sqrt(g * h_up))

    def f(hm: float) -> float:
        # u_m from the rarefaction (left) minus u_m from the shock jump (right).
        cm = float(np.sqrt(g * hm))
        u_rarefaction = 2.0 * (c0 - cm)
        u_shock = (hm - h_down) * float(np.sqrt(g * (hm + h_down) / (2.0 * hm * h_down)))
        return u_rarefaction - u_shock

    lo, hi = h_down, h_up
    if f(lo) <= 0.0 or f(hi) >= 0.0:
        raise ValueError(f"bisection bracket invalid for h_up={h_up}, h_down={h_down}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def stoker_solution(
    x: NDArray[np.floating[Any]],
    t: float,
    *,
    h_up: float,
    h_down: float,
    dam_x: float,
    g: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact Stoker (1957) wet-bed dam-break depth/velocity profile at time t.

    Four regions: undisturbed upstream, rarefaction fan, constant state
    (h_m, u_m), and undisturbed downstream behind the bore front.
    """
    if t <= 0.0:
        raise ValueError(f"t must be positive, got {t}")
    xi = (np.asarray(x, dtype=np.float64) - dam_x) / t
    c0 = float(np.sqrt(g * h_up))

    hm = stoker_middle_depth(h_up, h_down, g)
    cm = float(np.sqrt(g * hm))
    um = 2.0 * (c0 - cm)
    shock_speed = um * hm / (hm - h_down)

    h = np.full_like(xi, h_down)
    u = np.zeros_like(xi)

    upstream = xi <= -c0
    h[upstream] = h_up

    fan = (~upstream) & (xi < um - cm)
    h[fan] = (2.0 * c0 - xi[fan]) ** 2 / (9.0 * g)
    u[fan] = 2.0 * (xi[fan] + c0) / 3.0

    plateau = (xi >= um - cm) & (xi < shock_speed)
    h[plateau] = hm
    u[plateau] = um
    return h, u


def _radial_hll_flux(
    hL: NDArray[np.float64],
    mL: NDArray[np.float64],
    hR: NDArray[np.float64],
    mR: NDArray[np.float64],
    g: float,
    dry_tol: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """HLL mass/momentum flux for the planar SWE part of the radial system."""
    uL = np.where(hL > dry_tol, mL / np.maximum(hL, dry_tol), 0.0)
    uR = np.where(hR > dry_tol, mR / np.maximum(hR, dry_tol), 0.0)
    cL = np.sqrt(g * np.maximum(hL, 0.0))
    cR = np.sqrt(g * np.maximum(hR, 0.0))

    fh_l, fh_r = mL, mR
    fm_l = mL * uL + 0.5 * g * hL * hL
    fm_r = mR * uR + 0.5 * g * hR * hR

    s_l = np.minimum(uL - cL, uR - cR)
    s_r = np.maximum(uL + cL, uR + cR)
    denom = np.where(s_r - s_l != 0.0, s_r - s_l, 1.0)
    fh_hll = (s_r * fh_l - s_l * fh_r + s_l * s_r * (hR - hL)) / denom
    fm_hll = (s_r * fm_l - s_l * fm_r + s_l * s_r * (mR - mL)) / denom

    fh = np.where(s_l >= 0.0, fh_l, np.where(s_r <= 0.0, fh_r, fh_hll))
    fm = np.where(s_l >= 0.0, fm_l, np.where(s_r <= 0.0, fm_r, fm_hll))
    return fh, fm


def solve_radial_dambreak(
    t: float,
    *,
    h_in: float,
    h_out: float,
    r_dam: float,
    g: float,
    r_max: float,
    n_cells: int = 2000,
    cfl: float = 0.9,
    dry_tol: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fine-grid 1D radial finite-volume reference for the circular dam-break.

    Solves the axisymmetric shallow-water equations (no closed form exists)

        d(r h)/dt   + d(r h u)/dr            = 0
        d(r h u)/dt + d(r (h u^2 + g h^2/2))/dr = g h^2 / 2

    with a first-order HLL flux and SSP-RK2 (Heun) time stepping on
    ``n_cells`` cells over ``[0, r_max]``. The ``r``-weighting makes the
    inner (r=0) face flux vanish by construction (radial symmetry) and
    conserves annular mass to round-off. Returns ``(r_centers, h, u)`` at
    time ``t``; use it as the quasi-exact reference for a much coarser 2D
    solver whose depth is radially binned onto the same radii.
    """
    if t <= 0.0:
        raise ValueError(f"t must be positive, got {t}")
    if not 0.0 < r_dam < r_max:
        raise ValueError(f"need 0 < r_dam < r_max, got r_dam={r_dam}, r_max={r_max}")

    dr = r_max / n_cells
    r_c = (np.arange(n_cells, dtype=np.float64) + 0.5) * dr
    r_f = np.arange(n_cells + 1, dtype=np.float64) * dr

    h = np.where(r_c < r_dam, h_in, h_out).astype(np.float64)
    m = np.zeros(n_cells, dtype=np.float64)

    def rhs(
        hs: NDArray[np.float64], ms: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        us = np.where(hs > dry_tol, ms / np.maximum(hs, dry_tol), 0.0)
        fh_int, fm_int = _radial_hll_flux(hs[:-1], ms[:-1], hs[1:], ms[1:], g, dry_tol)
        fh_face = np.empty(n_cells + 1, dtype=np.float64)
        fm_face = np.empty(n_cells + 1, dtype=np.float64)
        fh_face[1:-1] = fh_int
        fm_face[1:-1] = fm_int
        # Inner face at r=0: r-weight is 0, so mass contribution vanishes and
        # radial symmetry (u=0) is enforced automatically.
        fh_face[0] = 0.0
        fm_face[0] = 0.5 * g * hs[0] * hs[0]
        # Outer face: transmissive (the wave never reaches r_max here).
        fh_face[-1] = ms[-1]
        fm_face[-1] = ms[-1] * us[-1] + 0.5 * g * hs[-1] * hs[-1]

        rf_h = r_f * fh_face
        rf_m = r_f * fm_face
        dh = -(rf_h[1:] - rf_h[:-1]) / (dr * r_c)
        dm = (-(rf_m[1:] - rf_m[:-1]) / dr + 0.5 * g * hs * hs) / r_c
        return dh, dm

    elapsed = 0.0
    max_steps = 1_000_000
    for _ in range(max_steps):
        if elapsed >= t:
            break
        u = np.where(h > dry_tol, m / np.maximum(h, dry_tol), 0.0)
        wave = np.abs(u) + np.sqrt(g * np.maximum(h, 0.0))
        max_wave = float(wave.max())
        dt = cfl * dr / max_wave if max_wave > 0.0 else t - elapsed
        dt = min(dt, t - elapsed)

        dh1, dm1 = rhs(h, m)
        h1 = np.maximum(h + dt * dh1, 0.0)
        m1 = np.where(h1 > dry_tol, m + dt * dm1, 0.0)
        dh2, dm2 = rhs(h1, m1)
        h = np.maximum(h + 0.5 * dt * (dh1 + dh2), 0.0)
        m = np.where(h > dry_tol, m + 0.5 * dt * (dm1 + dm2), 0.0)
        elapsed += dt

    u_final = np.where(h > dry_tol, m / np.maximum(h, dry_tol), 0.0)
    return r_c, h, u_final


def radial_dambreak_reference(
    r_eval: NDArray[np.floating[Any]],
    t: float,
    *,
    h_in: float,
    h_out: float,
    r_dam: float,
    g: float,
    r_max: float,
    n_cells: int = 2000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reference (h, u) of the circular dam-break sampled at radii ``r_eval``.

    Thin wrapper over :func:`solve_radial_dambreak` that linearly
    interpolates the fine radial grid onto the coarse evaluation radii.
    """
    r_c, h, u = solve_radial_dambreak(
        t, h_in=h_in, h_out=h_out, r_dam=r_dam, g=g, r_max=r_max, n_cells=n_cells
    )
    r_eval64 = np.asarray(r_eval, dtype=np.float64)
    return np.interp(r_eval64, r_c, h), np.interp(r_eval64, r_c, u)


# ── Published EA dataset rasters + terrain-derived depression storage ───────


@dataclass(frozen=True)
class AsciiGrid:
    """An ESRI ASCII raster with both axes ascending.

    ``z[j, i]`` is the elevation of the cell centred on ``(x[i], y[j])``. The
    file's north→south row order is flipped on load so ``y`` ascends like
    ``x``, matching the benchmark meshes' cell ordering (row-major, y up).
    NODATA cells are NaN.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    cellsize: float


def load_ascii_grid(path: Path) -> AsciiGrid:
    """Parse a 6-header-line ESRI ASCII raster (the EA benchmark DEM format)."""
    header: dict[str, float] = {}
    with path.open(encoding="ascii") as f:
        for _ in range(6):
            key, value = f.readline().split()
            header[key.lower()] = float(value)
        rows = np.loadtxt(f, dtype=np.float64)
    ncols, nrows = int(header["ncols"]), int(header["nrows"])
    if rows.shape != (nrows, ncols):
        raise ValueError(f"raster shape {rows.shape} != header ({nrows}, {ncols})")
    cell = header["cellsize"]
    z = np.flipud(rows).copy()
    z[z == header["nodata_value"]] = np.nan
    return AsciiGrid(
        x=header["xllcorner"] + (np.arange(ncols, dtype=np.float64) + 0.5) * cell,
        y=header["yllcorner"] + (np.arange(nrows, dtype=np.float64) + 0.5) * cell,
        z=z,
        cellsize=cell,
    )


def block_average_grid(
    grid: AsciiGrid,
    *,
    x_edges: NDArray[np.float64],
    y_edges: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Average a raster onto the coarser mesh cells defined by the edge arrays.

    Cell-average (rather than point-sampled) bed elevation is the
    finite-volume-consistent way to take a fine published DEM to the coarser
    modelling resolution the EA specs prescribe. Raster cells outside the
    mesh extent (the DEM apron) are ignored; every mesh cell must receive at
    least one raster cell, and NODATA inside the mesh extent is an error.
    """
    nx = x_edges.shape[0] - 1
    ny = y_edges.shape[0] - 1
    if nx < 1 or ny < 1:
        raise ValueError("x_edges and y_edges must each have at least two entries")
    xi = np.searchsorted(x_edges, grid.x, side="right") - 1
    yj = np.searchsorted(y_edges, grid.y, side="right") - 1
    keep_x = (xi >= 0) & (xi < nx)
    keep_y = (yj >= 0) & (yj < ny)
    z = grid.z[np.ix_(keep_y, keep_x)]
    if not bool(np.isfinite(z).all()):
        raise ValueError("raster has NODATA cells inside the mesh extent")
    flat = (yj[keep_y][:, None] * nx + xi[keep_x][None, :]).ravel()
    count = np.bincount(flat, minlength=nx * ny)
    if bool(np.any(count == 0)):
        raise ValueError("mesh extends beyond the raster coverage (empty mesh cells)")
    total = np.bincount(flat, weights=z.ravel(), minlength=nx * ny)
    return (total / count).reshape(ny, nx)


_NEIGHBOUR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _descend(w: NDArray[np.float64], flat: int) -> int:
    """Walk from ``flat`` to a local minimum of surface ``w`` (4-connected)."""
    ny, nx = w.shape
    while True:
        j, i = divmod(flat, nx)
        best, best_w = flat, w[j, i]
        for dj, di in _NEIGHBOUR_OFFSETS:
            nj, ni = j + dj, i + di
            if 0 <= nj < ny and 0 <= ni < nx and w[nj, ni] < best_w:
                best, best_w = nj * nx + ni, w[nj, ni]
        if best == flat:
            return flat
        flat = best


def _flood_to_sill(
    w: NDArray[np.float64], seed: int
) -> tuple[float, NDArray[np.int64], int | None]:
    """Rise the level from ``seed`` until the pool finds a lower outlet.

    Returns ``(sill level, pool cell indices, outlet index)``; the outlet is
    ``None`` when the whole domain floods without one.
    """
    ny, nx = w.shape
    visited = np.zeros(ny * nx, dtype=np.bool_)
    frontier: list[tuple[float, int]] = [(float(w.flat[seed]), seed)]
    visited[seed] = True
    pool: list[int] = []
    level = float(w.flat[seed])
    while frontier:
        wc, flat = heapq.heappop(frontier)
        if wc < level:
            return level, np.array(pool, dtype=np.int64), flat
        level = wc
        pool.append(flat)
        j, i = divmod(flat, nx)
        for dj, di in _NEIGHBOUR_OFFSETS:
            nj, ni = j + dj, i + di
            if 0 <= nj < ny and 0 <= ni < nx:
                nflat = nj * nx + ni
                if not visited[nflat]:
                    visited[nflat] = True
                    heapq.heappush(frontier, (float(w[nj, ni]), nflat))
    return level, np.array(pool, dtype=np.int64), None


def _pool_capacity(surface: NDArray[np.float64], cell_area: float, level: float) -> float:
    """Volume needed to raise the pool cells ``surface`` to ``level``."""
    return float(np.clip(level - surface, 0.0, None).sum()) * cell_area


def depression_basin(
    zb: NDArray[np.float64], cell: tuple[int, int], *, cell_area: float
) -> tuple[float, NDArray[np.int64], float]:
    """The depression draining ``cell``: (sill elevation, pool cells, capacity).

    Walks downhill from ``cell`` to the basin floor, then raises a water level
    until the pool finds a lower outlet — the sill it would spill over. Water
    at rest cannot stand above that sill, and the basin cannot hold more than
    the returned capacity, so both are terrain-derived bounds a settled
    shallow-water solution must respect.

    ``cell`` is a ``(row, col)`` index into the ``(ny, nx)`` bed. A basin with
    no outlet (the whole domain) comes back with the domain maximum as its
    sill.
    """
    if cell_area <= 0.0:
        raise ValueError(f"cell_area must be positive, got {cell_area}")
    ny, nx = zb.shape
    flat = int(cell[0]) * nx + int(cell[1])
    if not 0 <= flat < ny * nx:
        raise ValueError(f"cell {cell} is outside the ({ny}, {nx}) bed")
    level, pool, _outlet = _flood_to_sill(zb, _descend(zb, flat))
    return level, pool, _pool_capacity(zb.reshape(-1)[pool], cell_area, level)


# ── EA Test 4: radial spread of a source inflow over a flat frictional plain ─


@dataclass(frozen=True)
class RadialInflowSolution:
    """Axisymmetric reference for a source-fed flood spreading over a plain."""

    r_m: NDArray[np.float64]  # (n_cells,) cell centres
    times_s: NDArray[np.float64]  # (n_times,) requested sample times
    h_m: NDArray[np.float64]  # (n_times, n_cells)
    speed_ms: NDArray[np.float64]  # (n_times, n_cells) |u|
    arrival_s: NDArray[np.float64]  # (n_cells,) first wet time, inf if never

    def depth_at(self, time_index: int, radii: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        return np.interp(np.asarray(radii, dtype=np.float64), self.r_m, self.h_m[time_index])

    def speed_at(self, time_index: int, radii: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        return np.interp(np.asarray(radii, dtype=np.float64), self.r_m, self.speed_ms[time_index])

    def arrival_at(self, radii: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        return np.interp(np.asarray(radii, dtype=np.float64), self.r_m, self.arrival_s)


def solve_radial_inflow(
    sample_times_s: Sequence[float],
    *,
    hydrograph_t_s: NDArray[np.float64],
    hydrograph_q_m3s: NDArray[np.float64],
    source_radius_m: float,
    manning_n: float,
    g: float,
    r_max: float,
    wet_tol_m: float = 0.01,
    n_cells: int = 1400,
    cfl: float = 0.9,
    dt_max: float = 2.0,
    dry_tol: float = 1e-8,
) -> RadialInflowSolution:
    """Fine-grid 1D axisymmetric reference for a hydrograph poured onto a plain.

    Solves the axisymmetric shallow-water equations with Manning friction

        d(r h)/dt   + d(r h u)/dr               = r S(t)
        d(r h u)/dt + d(r (h u^2 + g h^2/2))/dr = g h^2 / 2 - r g n^2 u|u| h^(-1/3)

    over a flat bed, using the same first-order HLL flux and SSP-RK2 stepping
    as :func:`solve_radial_dambreak` with the friction applied implicitly. The
    inflow ``S`` is spread uniformly over a disc of ``source_radius_m``.

    For an inflow entering along a *closed wall*, reflection makes the
    half-plane problem identical to this full-plane one with twice the
    discharge — pass the doubled hydrograph. Valid only while the front stays
    clear of every domain boundary; past that the 2D solution sees walls this
    reference does not.

    ``arrival_s`` records when each radius first exceeds ``wet_tol_m``, which
    is what a flood-propagation-speed benchmark actually scores.
    """
    times = np.asarray(sample_times_s, dtype=np.float64)
    if times.size == 0 or bool(np.any(np.diff(times) <= 0.0)):
        raise ValueError("sample_times_s must be non-empty and strictly increasing")
    if float(times[0]) <= 0.0:
        raise ValueError(f"sample times must be positive, got {times[0]}")
    if source_radius_m <= 0.0 or source_radius_m >= r_max:
        raise ValueError(f"need 0 < source_radius_m < r_max, got {source_radius_m}, {r_max}")

    dr = r_max / n_cells
    r_c = (np.arange(n_cells, dtype=np.float64) + 0.5) * dr
    r_f = np.arange(n_cells + 1, dtype=np.float64) * dr
    in_source = r_c < source_radius_m
    source_area = float(np.pi * source_radius_m**2)

    h = np.zeros(n_cells, dtype=np.float64)
    m = np.zeros(n_cells, dtype=np.float64)
    arrival = np.full(n_cells, np.inf, dtype=np.float64)
    h_out = np.zeros((times.size, n_cells), dtype=np.float64)
    speed_out = np.zeros((times.size, n_cells), dtype=np.float64)

    def rhs(
        hs: NDArray[np.float64], ms: NDArray[np.float64], t_mid: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        us = np.where(hs > dry_tol, ms / np.maximum(hs, dry_tol), 0.0)
        fh_int, fm_int = _radial_hll_flux(hs[:-1], ms[:-1], hs[1:], ms[1:], g, dry_tol)
        fh_face = np.empty(n_cells + 1, dtype=np.float64)
        fm_face = np.empty(n_cells + 1, dtype=np.float64)
        fh_face[1:-1] = fh_int
        fm_face[1:-1] = fm_int
        fh_face[0] = 0.0
        fm_face[0] = 0.5 * g * hs[0] * hs[0]
        fh_face[-1] = ms[-1]
        fm_face[-1] = ms[-1] * us[-1] + 0.5 * g * hs[-1] * hs[-1]

        rf_h = r_f * fh_face
        rf_m = r_f * fm_face
        dh = -(rf_h[1:] - rf_h[:-1]) / (dr * r_c)
        dm = (-(rf_m[1:] - rf_m[:-1]) / dr + 0.5 * g * hs * hs) / r_c
        q = float(np.interp(t_mid, hydrograph_t_s, hydrograph_q_m3s))
        return dh + np.where(in_source, q / source_area, 0.0), dm

    t = 0.0
    t_end = float(times[-1])
    next_sample = 0
    max_steps = 10_000_000
    for _ in range(max_steps):
        if t >= t_end:
            break
        u = np.where(h > dry_tol, m / np.maximum(h, dry_tol), 0.0)
        wave = float((np.abs(u) + np.sqrt(g * np.maximum(h, 0.0))).max())
        dt = min(cfl * dr / wave if wave > 0.0 else dt_max, dt_max, t_end - t)
        if next_sample < times.size:
            dt = min(dt, float(times[next_sample]) - t)

        dh1, dm1 = rhs(h, m, t + 0.5 * dt)
        h1 = np.maximum(h + dt * dh1, 0.0)
        m1 = np.where(h1 > dry_tol, m + dt * dm1, 0.0)
        dh2, dm2 = rhs(h1, m1, t + 0.5 * dt)
        h = np.maximum(h + 0.5 * dt * (dh1 + dh2), 0.0)
        m = np.where(h > dry_tol, m + 0.5 * dt * (dm1 + dm2), 0.0)

        # Manning friction, implicit so it cannot reverse the flow.
        u = np.where(h > dry_tol, m / np.maximum(h, dry_tol), 0.0)
        friction = 1.0 + dt * g * manning_n**2 * np.abs(u) / np.maximum(h, dry_tol) ** (4.0 / 3.0)
        m = np.where(h > dry_tol, m / friction, 0.0)
        t += dt

        newly_wet = (h > wet_tol_m) & ~np.isfinite(arrival)
        arrival[newly_wet] = t
        while next_sample < times.size and t >= float(times[next_sample]) - 1e-9:
            h_out[next_sample] = h
            speed_out[next_sample] = np.abs(np.where(h > dry_tol, m / np.maximum(h, dry_tol), 0.0))
            next_sample += 1
    else:
        raise RuntimeError(f"radial inflow solve did not reach {t_end} s in {max_steps} steps")

    return RadialInflowSolution(
        r_m=r_c, times_s=times, h_m=h_out, speed_ms=speed_out, arrival_s=arrival
    )


# ── EA Test 3: sloping channel, obstruction between two depressions ─────────


def sloping_obstruction_bed(
    cx: NDArray[np.floating[Any]],
    *,
    control_x: Sequence[float],
    control_z: Sequence[float],
    smoothing_m: float = 0.0,
) -> NDArray[np.float32]:
    """Prismatic (y-independent) bed for the EA Test 3 momentum case.

    The bed elevation is the linear interpolation of the ``(control_x,
    control_z)`` control points along ``x`` and is uniform across ``y``. The
    momentum-obstruction harness traces the published Test 3 long profile: a
    reservoir shelf, a uniform approach slope, two cosine depressions
    (Points 1 and 2) separated by a rounded hump (the obstruction), and a
    rise back up to the right boundary. ``control_x`` must
    be strictly increasing and span the mesh's ``x`` range so no cell falls
    outside the interpolation.

    ``smoothing_m`` (Gaussian sigma, in x-units) rounds the piecewise-linear
    slope breaks: the profile is evaluated on a dense internal grid, convolved
    with a truncated Gaussian (edge-padded so the flat end segments are
    preserved), then resampled at ``cx``. ``0.0`` (default) is the exact
    piecewise-linear bed; wide flat regions stay flat in their interior and
    only the corners round.
    """
    xs = np.asarray(control_x, dtype=np.float64)
    zs = np.asarray(control_z, dtype=np.float64)
    if xs.ndim != 1 or xs.shape != zs.shape:
        raise ValueError("control_x and control_z must be 1-D arrays of equal length")
    if np.any(np.diff(xs) <= 0.0):
        raise ValueError("control_x must be strictly increasing")
    cx64 = np.asarray(cx, dtype=np.float64)
    if smoothing_m <= 0.0:
        return np.interp(cx64, xs, zs).astype(np.float32)

    x_lo = float(xs[0])
    x_hi = float(xs[-1])
    step = smoothing_m / 8.0
    n_dense = max(int(np.ceil((x_hi - x_lo) / step)) + 1, 2)
    dense_x: NDArray[np.float64] = np.linspace(x_lo, x_hi, n_dense)
    dense_z: NDArray[np.float64] = np.interp(dense_x, xs, zs)
    sigma_cells = smoothing_m / float(dense_x[1] - dense_x[0])
    radius = int(np.ceil(3.0 * sigma_cells))
    offsets: NDArray[np.float64] = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel: NDArray[np.float64] = np.exp(-0.5 * (offsets / sigma_cells) ** 2)
    kernel = kernel / float(kernel.sum())
    padded: NDArray[np.float64] = np.pad(dense_z, radius, mode="edge")
    smoothed: NDArray[np.float64] = np.convolve(padded, kernel, mode="valid")
    return np.interp(cx64, dense_x, smoothed).astype(np.float32)


# ── First order against second order, for the suites that run both ───────────

FIRST_ORDER = "first order"
SECOND_ORDER = "second order"


def order_suffix(scheme: str) -> str:
    """``""`` for first order, so its labels and file names stay as they were; else ``-<scheme>``."""
    return "" if scheme == "fv1_heun" else f"-{scheme}"


def closer_to_target(first: float, second: float, target: float, *, tie: float) -> str:
    """Which of two results lies nearer ``target``; a difference under ``tie`` is a tie."""
    a, b = abs(first - target), abs(second - target)
    if abs(a - b) < tie:
        return "no difference"
    return FIRST_ORDER if a < b else SECOND_ORDER


def closer_to_range(first: float, second: float, low: float, high: float) -> str:
    """Which of two results lies inside ``[low, high]``; nearer its edge when neither does."""
    in_first, in_second = low <= first <= high, low <= second <= high
    if in_first and in_second:
        return "both inside"
    if in_first != in_second:
        return FIRST_ORDER if in_first else SECOND_ORDER
    a = min(abs(first - low), abs(first - high))
    b = min(abs(second - low), abs(second - high))
    return f"neither inside; {FIRST_ORDER if a < b else SECOND_ORDER} nearer"


def comparison_row(
    quantity: str, reference: str, first: float, second: float, closer: str
) -> dict[str, Any]:
    return {
        "quantity": quantity,
        "reference": reference,
        "first_order": first,
        "second_order": second,
        "closer": closer,
    }


def comparison_verdict(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The count of quantities each order is closer on, as one more row."""
    first = sum(1 for row in rows if row["closer"] == FIRST_ORDER)
    second = sum(1 for row in rows if row["closer"] == SECOND_ORDER)
    if first == second:
        word = "neither"
    else:
        word = FIRST_ORDER if first > second else SECOND_ORDER
    return {
        "quantity": "closer on more quantities",
        "reference": f"{first} to {second} of {len(rows)}",
        "first_order": first,
        "second_order": second,
        "closer": word,
    }


# ── Bands ────────────────────────────────────────────────────────────────────
# A band is the range a published reference gives for one quantity at one point: the
# spread of the packages on a report's figure, a measurement with its error, a value from
# another code. A run's value is placed in each band (``band_placement``) and judged by
# ``band_check``, or shown with its reason by ``band_context``.
#
# Band files are CSV with BAND_COLUMNS, one band per row, beside the test's dataset, with
# a "#" comment header that names the document, figure and page, which packages or
# measurements are in the band, and the commit or date the bands were fixed on.
BAND_COLUMNS = (
    "point",
    "quantity",
    "t_from_s",
    "t_s",
    "low",
    "high",
    "uncertainty",
    "rise_m",
    "wet_only",
    "reference",
    "reference_name",
    "figure",
    "page",
)
# Quantities taken from a time series at one point: (series, operation). The series are
# passed to band_value by name; a band whose series is missing has no value.
#   max: largest sample in the window; at: interpolated at t_s; last: last sample in the
#   window; arrival: first time the series stands rise_m above its first sample;
#   time_of_max: time of the largest sample; total: time integral over the window
#   (trapezoids), e.g. a hydrograph's volume; mean: that integral divided by the
#   window's span, e.g. a model's mean speed against a noisy measured series.
SERIES_QUANTITIES: dict[str, tuple[str, str]] = {
    "peak_level_m": ("level", "max"),
    "level_m": ("level", "at"),
    "final_level_m": ("level", "last"),
    "peak_level_time_s": ("level", "time_of_max"),
    "arrival_s": ("level", "arrival"),
    "peak_depth_m": ("depth", "max"),
    "depth_m": ("depth", "at"),
    "peak_speed_ms": ("speed", "max"),
    "speed_ms": ("speed", "at"),
    "mean_speed_ms": ("speed", "mean"),
    "mean_u_ms": ("u", "mean"),
    "mean_v_ms": ("v", "mean"),
    "discharge_m3s": ("discharge", "at"),
    "peak_discharge_m3s": ("discharge", "max"),
    "peak_discharge_time_s": ("discharge", "time_of_max"),
    "volume_m3": ("discharge", "total"),
}
VERDICTS: tuple[str, ...] = ("inside", "below", "above", "no value")


@dataclass(frozen=True)
class Band:
    """One band: where a reference puts one quantity at one point.

    ``t_from_s`` and ``t_s`` bound the window a peak, last value or total is taken over
    (NaN: the run's start or end); a level or depth is read at ``t_s``. ``rise_m`` is
    used by arrivals only. ``wet_only`` is a depth: when set, a peak, last value or
    total uses only samples at least that deep. ``reference`` is one value from a
    single named source (``reference_name``), NaN when there is none. Quantities that
    are not in SERIES_QUANTITIES (a cross-section maximum, an extent score) are
    computed by the harness and passed to ``band_check`` or ``band_context``.
    """

    point: str
    quantity: str
    t_from_s: float
    t_s: float
    low: float
    high: float
    uncertainty: float
    rise_m: float
    wet_only: float
    reference: float
    reference_name: str
    figure: str
    page: str

    @property
    def widened(self) -> tuple[float, float]:
        """The band widened on both sides by its uncertainty."""
        return self.low - self.uncertainty, self.high + self.uncertainty

    @property
    def window(self) -> list[float | None]:
        """[from, to] in seconds; None for the run's start or end."""
        return [
            None if not np.isfinite(self.t_from_s) else self.t_from_s,
            None if not np.isfinite(self.t_s) else self.t_s,
        ]


def error_band(point: str, quantity: str, limit: float, source: str) -> Band:
    """A band on an error metric: 0 to ``limit``, no window, no reference.

    For report-only checks of a harness's own error measures (a hydrograph L1, a
    relative peak error) against limits fixed in its plan rather than read from a
    published figure; ``source`` names where the limit was written down.
    """
    nan = float("nan")
    return Band(point, quantity, nan, nan, 0.0, limit, 0.0, nan, nan, nan, "", source, "")


def regression_band(
    point: str,
    quantity: str,
    documented: float,
    half_width: float,
    source: str,
    *,
    reference: float = float("nan"),
    reference_name: str = "",
) -> Band:
    """A band on a harness's own documented value: ``documented`` ± ``half_width``.

    For report-only regression checks of a metric that is not an accuracy measure (a
    value that moves with a tolerance or a damping, not with resolution). ``source``
    names where the documented value was measured; ``reference``, when given, is one
    value from another code at the same setup.
    """
    if half_width < 0.0:
        raise ValueError(f"half_width must be >= 0, got {half_width}")
    if np.isfinite(reference) and not reference_name:
        raise ValueError("a reference needs reference_name")
    nan = float("nan")
    return Band(
        point,
        quantity,
        nan,
        nan,
        documented - half_width,
        documented + half_width,
        0.0,
        nan,
        nan,
        reference,
        reference_name,
        source,
        "",
    )


def _band_float(text: str | None) -> float:
    return float(text) if text is not None and text.strip() else float("nan")


def load_bands(path: Path) -> list[Band]:
    """The bands of a band file: CSV with ``#`` comment lines, one band per row."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != BAND_COLUMNS:
        raise ValueError(f"{path.name}: columns must be {', '.join(BAND_COLUMNS)}")
    bands: list[Band] = []
    for row in reader:
        band = Band(
            point=row["point"].strip(),
            quantity=row["quantity"].strip(),
            t_from_s=_band_float(row["t_from_s"]),
            t_s=_band_float(row["t_s"]),
            low=float(row["low"]),
            high=float(row["high"]),
            uncertainty=float(row["uncertainty"]),
            rise_m=_band_float(row["rise_m"]),
            wet_only=_band_float(row["wet_only"]),
            reference=_band_float(row["reference"]),
            reference_name=row["reference_name"].strip(),
            figure=row["figure"].strip(),
            page=row["page"].strip(),
        )
        where = f"{path.name}: {band.point} {band.quantity}"
        if not band.low <= band.high or not band.uncertainty >= 0.0:
            raise ValueError(f"{where}: needs low <= high and uncertainty >= 0")
        if band.t_from_s > band.t_s:
            raise ValueError(f"{where}: the window ends before it starts")
        kind = SERIES_QUANTITIES.get(band.quantity, ("", ""))[1]
        if kind == "arrival" and not np.isfinite(band.rise_m):
            raise ValueError(f"{where}: an arrival needs rise_m")
        if kind == "at" and not np.isfinite(band.t_s):
            raise ValueError(f"{where}: a value at a time needs t_s")
        if np.isfinite(band.reference) and not band.reference_name:
            raise ValueError(f"{where}: a reference needs reference_name")
        bands.append(band)
    return bands


def band_value(
    band: Band,
    times_s: NDArray[np.float64],
    *,
    level: NDArray[np.float64] | None = None,
    depth: NDArray[np.float64] | None = None,
    speed: NDArray[np.float64] | None = None,
    discharge: NDArray[np.float64] | None = None,
    u: NDArray[np.float64] | None = None,
    v: NDArray[np.float64] | None = None,
) -> float:
    """The quantity of ``band`` from one point's series; NaN when they cannot give it.

    ``u`` and ``v`` are the depth-averaged velocity components. ``wet_only`` needs
    ``depth``. Raises for a quantity not in SERIES_QUANTITIES.
    """
    if band.quantity not in SERIES_QUANTITIES:
        raise ValueError(f"{band.quantity} is not taken from a series")
    name, op = SERIES_QUANTITIES[band.quantity]
    series = {
        "level": level,
        "depth": depth,
        "speed": speed,
        "discharge": discharge,
        "u": u,
        "v": v,
    }[name]
    if series is None:
        return float("nan")
    if op == "at":
        return float(np.interp(band.t_s, times_s, series))
    if op == "arrival":
        risen = np.flatnonzero(series >= series[0] + band.rise_m)
        return float(times_s[risen[0]]) if risen.size else float("nan")
    keep = np.ones(times_s.shape, dtype=np.bool_)
    if np.isfinite(band.t_from_s):
        keep &= times_s >= band.t_from_s - 1e-9
    if np.isfinite(band.t_s):
        keep &= times_s <= band.t_s + 1e-9
    if np.isfinite(band.wet_only):
        if depth is None:
            return float("nan")
        keep &= depth >= band.wet_only
    if not keep.any():
        return float("nan")
    t, w = times_s[keep], series[keep]
    if op == "max":
        return float(w.max())
    if op == "last":
        return float(w[-1])
    if op == "time_of_max":
        return float(t[int(np.argmax(w))])
    if op == "mean":
        span = float(t[-1] - t[0])
        if span <= 0.0:
            return float(w.mean())
        return float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(t)) / span)
    return float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(t))) if t.size > 1 else 0.0


def band_placement(band: Band, value: float, *, run: str = "") -> dict[str, Any]:
    """Where ``value`` sits in ``band`` widened by its uncertainty. No verdict of its own.

    ``verdict`` is inside, below, above or "no value"; ``off_by`` is how far outside the
    widened band the value lies (0 inside); ``position`` is 0 at the band's low edge and
    1 at its high edge (not widened). There is no "passed" key.
    """
    low, high = band.widened
    finite = bool(np.isfinite(value))
    if not finite:
        verdict, off_by = "no value", None
    elif value < low:
        verdict, off_by = "below", low - value
    elif value > high:
        verdict, off_by = "above", value - high
    else:
        verdict, off_by = "inside", 0.0
    span = band.high - band.low
    has_reference = bool(np.isfinite(band.reference))
    return {
        "run": run,
        "point": band.point,
        "quantity": band.quantity,
        "window": band.window,
        "value": value if finite else None,
        "low": band.low,
        "high": band.high,
        "uncertainty": band.uncertainty,
        "verdict": verdict,
        "position": (value - band.low) / span if span > 0.0 and finite else None,
        "off_by": off_by,
        "reference": band.reference if has_reference else None,
        "reference_name": band.reference_name if has_reference else None,
        "minus_reference": value - band.reference if has_reference and finite else None,
        "source": f"{band.figure}, {band.page}",
    }


def band_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many rows lie inside, below and above their bands, and how many have no value."""
    counts = dict.fromkeys(VERDICTS, 0)
    for row in rows:
        counts[str(row["verdict"])] += 1
    return counts


def band_comparison(
    first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]], label: str = ""
) -> list[dict[str, Any]]:
    """First order against second order on every band both runs have a value for."""

    def key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (row["point"], row["quantity"], tuple(row["window"]))

    by_key = {key(row): row for row in second}
    rows: list[dict[str, Any]] = []
    for a in first:
        b = by_key.get(key(a))
        if b is None or a["value"] is None or b["value"] is None:
            continue
        low, high = a["low"] - a["uncertainty"], a["high"] + a["uncertainty"]
        start, end = a["window"]
        when = "" if end is None else f" at {end:g} s" if start is None else f" {start:g}-{end:g} s"
        rows.append(
            comparison_row(
                f"{label}{a['point']}, {a['quantity']}{when}",
                f"{a['low']:g} to {a['high']:g} ± {a['uncertainty']:g} ({a['source']})",
                a["value"],
                b["value"],
                closer_to_range(a["value"], b["value"], low, high),
            )
        )
    return rows


def run_band_comparison(
    rows: Sequence[Mapping[str, Any]], first_run: str, second_run: str, label: str = ""
) -> list[dict[str, Any]]:
    """``band_comparison`` of two runs' rows plus its verdict; empty unless both ran."""
    first = [row for row in rows if row["run"] == first_run]
    second = [row for row in rows if row["run"] == second_run]
    if not first or not second:
        return []
    compared = band_comparison(first, second, label)
    return [*compared, comparison_verdict(compared)] if compared else []


def format_band_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """One printable line per row: value, band, verdict and the reference."""
    lines: list[str] = []
    for row in rows:
        start, end = row["window"]
        when = "" if end is None else f" @{end:g}s" if start is None else f" {start:g}-{end:g}s"
        value = "no value" if row["value"] is None else f"{row['value']:.3f}"
        ref = "" if row["reference"] is None else f"  {row['reference_name']} {row['reference']:g}"
        lines.append(
            f"  {row['run']:<12} {row['point']:>4} {row['quantity'] + when:<26} {value:>10}  "
            f"[{row['low']:g}, {row['high']:g}] ±{row['uncertainty']:g}  {row['verdict']}{ref}"
        )
    return lines


# ── Checks, context comparisons and explanations ─────────────────────────────
# The rule (docs/implementation/72-checks-and-explanations/plan.md):
#
# - Every comparison with a reference (an exact solution, other packages' range, a
#   laboratory or field measurement) is a Check: it passes or fails, and a failed check
#   fails the benchmark. So do the health checks of every run.
# - A failed check can carry a written Explanation, given where the harness declares the
#   check (``explained=``). It still fails, and the harness still exits 1; the report
#   gives a benchmark whose failures are all explained, unchanged and of a known cause
#   the verdict KNOWN FAILURES instead of FAIL. The summary separates
#   failed-and-explained-and-unchanged, failed-and-explained-but-moved and
#   failed-without-explanation, and flags an explanation on a check that passes as stale.
# - A comparison is left without a verdict only as a Context, which needs the written
#   reason the reference cannot judge the solver. There is no third kind: checks_summary
#   takes Check, Context and NotChecked and nothing else.
# - A limit comes from the reference and its basis is written beside it; a Check without
#   a basis cannot be made.
#
# A harness builds its items with the functions below, writes checks_summary() under
# "checks" in summary.json and exits 0 only when that block's "passed" is true.

CHECKS_VERSION = 1
CHECK_KINDS = ("reference", "health")
REPO_ROOT = Path(__file__).resolve().parents[2]
# A failed check has moved when its value differs from the one its explanation was
# written for by more than the explanation's own tolerance or, without one, this share
# of that value.
MOVED_RTOL = 0.01
NO_VALUE = "no value"
# States of a check in the summary block.
STATE_PASSED = "passed"
STATE_EXPLAINED = "explained"
STATE_MOVED = "moved"
STATE_UNEXPLAINED = "unexplained"

CheckValue = float | bool | None


def _number(value: float | None) -> float | None:
    """A finite float, or None: NaN and infinity are "no value" in summary.json."""
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _in_range(value: CheckValue, low: float | None, high: float | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return (low is None or value >= low) and (high is None or value <= high)


def _check_id(item_id: str, run: str) -> None:
    if not item_id or any(c.isspace() for c in item_id):
        raise ValueError(f"an id must be non-empty and without spaces, got {item_id!r}")
    if run and not item_id.startswith(f"{run}/"):
        raise ValueError(f"the id {item_id!r} must start with its run, {run + '/'!r}")


@dataclass(frozen=True)
class Explanation:
    """Why a check fails, written by a person where the check is declared.

    The check still fails; the explanation is shown beside it. ``what`` says what is
    wrong, ``why`` gives the cause as far as it is recorded (or plainly "cause not
    investigated"), ``documented_in`` is a path in the repository where it is written
    up (an ``#anchor`` may follow), ``value_when_written`` is the check's value on
    ``written_on`` (ISO date). ``tolerance`` is how far the value may differ, either way,
    before the failure counts as moved; None means ``MOVED_RTOL`` of the value.
    ``cause_known`` is False when ``why`` does not establish the cause (not investigated,
    or candidates that cannot be told apart): such a failure keeps its benchmark at FAIL.

    Every field is checked when the explanation is made, the path included, so a wrong
    one stops the harness and the unit test that builds its checks.
    """

    what: str
    why: str
    documented_in: str
    value_when_written: CheckValue
    written_on: str
    tolerance: float | None = None
    cause_known: bool = True

    def __post_init__(self) -> None:
        for name in ("what", "why", "documented_in"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"an explanation needs a non-empty {name}")
        path = self.documented_in.split("#", 1)[0]
        if Path(path).is_absolute() or not (REPO_ROOT / path).exists():
            raise ValueError(
                f"documented_in must be a path in the repository that exists, got {path!r}"
            )
        try:
            datetime.date.fromisoformat(self.written_on)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"written_on must be a date like 2026-12-28: {exc}") from exc
        value = self.value_when_written
        if value is not None and not isinstance(value, bool) and not np.isfinite(value):
            raise ValueError("value_when_written must be finite, or None for no value")
        if self.tolerance is not None and not self.tolerance >= 0.0:
            raise ValueError("tolerance must be 0 or more")

    def at(self, value_when_written: CheckValue, tolerance: float | None = None) -> Explanation:
        """The same explanation for another check of the same cause, with its own value."""
        return replace(
            self,
            value_when_written=value_when_written,
            tolerance=self.tolerance if tolerance is None else tolerance,
        )

    def moved(self, value: CheckValue) -> bool:
        """Whether ``value`` has left the one this explanation was written for."""
        written = self.value_when_written
        if isinstance(value, bool) or isinstance(written, bool) or value is None or written is None:
            return value is not written and value != written
        tolerance = MOVED_RTOL * abs(written) if self.tolerance is None else self.tolerance
        return abs(value - written) > tolerance


@dataclass(frozen=True)
class Check:
    """One quantity against its limit: passes or fails, and reaches the verdict.

    Make one with ``check_range``, ``check_limit``, ``check_near``, ``check_true`` or
    ``band_check``; they compute ``passed``. ``id`` is stable across runs and unique in
    the benchmark, and starts with ``run`` when the check belongs to one run of several
    (``"dx20-K30/A/arrival_s"``). ``low`` and ``high`` are the limits applied (None:
    open); ``basis`` says where they come from and is mandatory. A value that is not
    finite is stored as None and fails. ``kind`` is ``reference`` (a comparison with a
    reference) or ``health`` (finite, no negative depth, volume balance, repeats).
    ``explained`` is the written explanation of a failure; it never changes ``passed``.
    """

    id: str
    quantity: str
    value: CheckValue
    low: float | None
    high: float | None
    basis: str
    passed: bool
    run: str = ""
    kind: str = "reference"
    unit: str = ""
    reference: float | None = None
    reference_name: str = ""
    explained: Explanation | None = None
    band: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _check_id(self.id, self.run)
        if not self.basis.strip():
            raise ValueError(f"{self.id}: a check needs the basis of its limit")
        if self.kind not in CHECK_KINDS:
            raise ValueError(f"{self.id}: kind must be one of {CHECK_KINDS}")
        if not isinstance(self.value, bool) and self.low is None and self.high is None:
            raise ValueError(f"{self.id}: a check needs a limit")
        if self.passed != _in_range(self.value, self.low, self.high):
            raise ValueError(f"{self.id}: passed does not follow from the value and its limits")

    @property
    def state(self) -> str:
        if self.passed:
            return STATE_PASSED
        if self.explained is None:
            return STATE_UNEXPLAINED
        return STATE_MOVED if self.explained.moved(self.value) else STATE_EXPLAINED

    def to_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run": self.run,
            "kind": self.kind,
            "quantity": self.quantity,
            "value": self.value,
            "low": self.low,
            "high": self.high,
            "unit": self.unit,
            "reference": self.reference,
            "reference_name": self.reference_name,
            "basis": self.basis,
            "passed": self.passed,
            "state": self.state,
            "explanation": None if self.explained is None else asdict(self.explained),
            # An explanation on a check that passes no longer matches anything.
            "stale_explanation": self.passed and self.explained is not None,
            "band": None if self.band is None else dict(self.band),
        }


@dataclass(frozen=True)
class Context:
    """A comparison shown without a verdict, with the reason it cannot have one.

    ``reason`` says why the reference cannot judge the solver here (the measured rise is
    below the survey's accuracy, the published models all miss the point) and is
    mandatory: a comparison without a verdict and without a reason cannot be written.
    """

    id: str
    quantity: str
    value: float | None
    reason: str
    run: str = ""
    low: float | None = None
    high: float | None = None
    unit: str = ""
    reference: float | None = None
    reference_name: str = ""
    band: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _check_id(self.id, self.run)
        if not self.reason.strip():
            raise ValueError(
                f"{self.id}: a comparison without a verdict needs the reason the reference "
                "cannot judge the solver; without one it is a check"
            )

    def to_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run": self.run,
            "quantity": self.quantity,
            "value": self.value,
            "low": self.low,
            "high": self.high,
            "unit": self.unit,
            "reference": self.reference,
            "reference_name": self.reference_name,
            "reason": self.reason,
            "band": None if self.band is None else dict(self.band),
        }


@dataclass(frozen=True)
class NotChecked:
    """A health check this run could not make, with why: repeats after a single run."""

    id: str
    quantity: str
    reason: str
    run: str = ""

    def __post_init__(self) -> None:
        _check_id(self.id, self.run)
        if not self.reason.strip():
            raise ValueError(f"{self.id}: say why it was not checked")

    def to_row(self) -> dict[str, Any]:
        return {"id": self.id, "run": self.run, "quantity": self.quantity, "reason": self.reason}


CheckItem = Check | Context | NotChecked


def check_range(
    check_id: str,
    quantity: str,
    value: float,
    low: float | None,
    high: float | None,
    *,
    basis: str,
    run: str = "",
    unit: str = "",
    reference: float | None = None,
    reference_name: str = "",
    kind: str = "reference",
    explained: Explanation | None = None,
) -> Check:
    """``low <= value <= high``; one of the two may be None. Not finite fails."""
    number = _number(value)
    return Check(
        check_id,
        quantity,
        number,
        low,
        high,
        basis,
        _in_range(number, low, high),
        run=run,
        kind=kind,
        unit=unit,
        reference=_number(reference),
        reference_name=reference_name,
        explained=explained,
    )


def check_limit(
    check_id: str,
    quantity: str,
    value: float,
    limit: float,
    *,
    basis: str,
    run: str = "",
    unit: str = "",
    kind: str = "reference",
    explained: Explanation | None = None,
) -> Check:
    """``value <= limit``: an error measure against the largest error allowed."""
    return check_range(
        check_id,
        quantity,
        value,
        None,
        limit,
        basis=basis,
        run=run,
        unit=unit,
        kind=kind,
        explained=explained,
    )


def check_near(
    check_id: str,
    quantity: str,
    value: float,
    reference: float,
    tolerance: float,
    *,
    basis: str,
    reference_name: str,
    run: str = "",
    unit: str = "",
    explained: Explanation | None = None,
) -> Check:
    """``|value - reference| <= tolerance``: a result against a measured or exact value."""
    if not tolerance >= 0.0:
        raise ValueError(f"{check_id}: the tolerance must be 0 or more")
    return check_range(
        check_id,
        quantity,
        value,
        reference - tolerance,
        reference + tolerance,
        basis=basis,
        run=run,
        unit=unit,
        reference=reference,
        reference_name=reference_name,
        explained=explained,
    )


def check_true(
    check_id: str,
    quantity: str,
    ok: bool,
    *,
    basis: str,
    run: str = "",
    kind: str = "reference",
    explained: Explanation | None = None,
) -> Check:
    """A yes-or-no check: every depth finite, repeat runs identical, a point stayed dry."""
    return Check(
        check_id, quantity, bool(ok), None, None, basis, bool(ok), run=run, kind=kind,
        explained=explained,
    )  # fmt: skip


def _band_id(band: Band, run: str) -> str:
    start, end = band.window
    window = "" if end is None else f"@{end:g}s" if start is None else f"@{start:g}-{end:g}s"
    parts = [run, band.point.replace(" ", "_"), band.quantity + window]
    return "/".join(p for p in parts if p)


def band_check(
    band: Band,
    value: float,
    *,
    run: str = "",
    check_id: str | None = None,
    basis: str = "",
    explained: Explanation | None = None,
) -> Check:
    """``value`` against ``band`` widened by its uncertainty, as a check.

    The id defaults to ``run/point/quantity`` with the band's window; the basis to the
    band's figure and page plus its uncertainty. ``band`` on the check is the row of
    ``band_placement`` plus ``passed``, for ``band_rows``.
    """
    row = band_placement(band, value, run=run)
    low, high = band.widened
    source = ", ".join(s for s in (band.figure, band.page) if s)
    widened = f"; widened by its uncertainty of {band.uncertainty:g}" if band.uncertainty else ""
    has_reference = bool(np.isfinite(band.reference))
    check = check_range(
        check_id or _band_id(band, run),
        f"{band.point} {band.quantity}".strip(),
        value,
        low,
        high,
        basis=basis or (source + widened if source else ""),
        run=run,
        reference=band.reference if has_reference else None,
        reference_name=band.reference_name if has_reference else "",
        explained=explained,
    )
    return replace(check, band=row | {"passed": check.passed})


def context(
    context_id: str,
    quantity: str,
    value: float,
    *,
    reason: str,
    run: str = "",
    low: float | None = None,
    high: float | None = None,
    unit: str = "",
    reference: float | None = None,
    reference_name: str = "",
) -> Context:
    """A comparison shown as context; ``reason`` is why the reference cannot judge it."""
    return Context(
        context_id,
        quantity,
        _number(value),
        reason,
        run=run,
        low=low,
        high=high,
        unit=unit,
        reference=_number(reference),
        reference_name=reference_name,
    )


def band_context(
    band: Band, value: float, *, reason: str, run: str = "", context_id: str | None = None
) -> Context:
    """``value`` placed in ``band`` without a verdict; ``reason`` is mandatory."""
    low, high = band.widened
    has_reference = bool(np.isfinite(band.reference))
    return Context(
        context_id or _band_id(band, run),
        f"{band.point} {band.quantity}".strip(),
        _number(value),
        reason,
        run=run,
        low=low,
        high=high,
        reference=band.reference if has_reference else None,
        reference_name=band.reference_name if has_reference else "",
        band=band_placement(band, value, run=run),
    )


def band_rows(items: Sequence[CheckItem]) -> list[dict[str, Any]]:
    """The band rows of the items made from a band, for the band tables and comparisons."""
    return [dict(i.band) for i in items if not isinstance(i, NotChecked) and i.band is not None]


HEALTH_PARTS = ("finite", "min_depth_m", "volume_balance", "repeats")


def health_checks(
    run: str,
    *,
    finite: bool,
    min_depth_m: float,
    repeats: int,
    repeats_identical: bool | None,
    volume_error: float | None,
    volume_limit: float | None = None,
    volume_basis: str = "",
    volume_unit: str = "",
    volume_not_checked: str = "",
    min_depth_tol: float = 0.0,
    explained: Mapping[str, Explanation] | None = None,
) -> list[CheckItem]:
    """The health checks of one run; every run of every benchmark carries them.

    - ``<run>/health/finite``: every final depth finite;
    - ``<run>/health/min_depth_m``: no depth below ``-min_depth_tol`` (0 unless the
      harness documents a round-off);
    - ``<run>/health/volume_balance``: ``|volume_error| <= volume_limit``, with the basis
      of that limit. A harness that cannot compute a balance passes ``volume_error=None``
      and says why in ``volume_not_checked``;
    - ``<run>/health/repeats``: repeat runs identical, only when ``repeats`` is 2 or
      more. With one run the row says "not checked": one result is always identical to
      itself.

    ``explained`` maps a part (``HEALTH_PARTS``) to the explanation of its failure.
    """
    explained = explained or {}
    unknown = set(explained) - set(HEALTH_PARTS)
    if unknown:
        raise ValueError(f"explained: {sorted(unknown)} are not among {HEALTH_PARTS}")
    prefix = f"{run}/health" if run else "health"
    items: list[CheckItem] = [
        check_true(
            f"{prefix}/finite",
            "every final depth is a finite number",
            finite,
            basis="a result that is not finite is no result",
            run=run,
            kind="health",
            explained=explained.get("finite"),
        ),
        check_range(
            f"{prefix}/min_depth_m",
            "smallest final depth",
            min_depth_m,
            -min_depth_tol,
            None,
            basis="water depth is not negative"
            + (f"; round-off of {min_depth_tol:g} m is allowed" if min_depth_tol else ""),
            run=run,
            unit="m",
            kind="health",
            explained=explained.get("min_depth_m"),
        ),
    ]
    if volume_error is None:
        if not volume_not_checked.strip():
            raise ValueError(f"{prefix}: give the volume error, or why it is not checked")
        items.append(
            NotChecked(f"{prefix}/volume_balance", "volume balance", volume_not_checked, run)
        )
    else:
        if volume_limit is None or not volume_limit >= 0.0:
            raise ValueError(f"{prefix}: the volume balance needs a limit of 0 or more")
        items.append(
            check_range(
                f"{prefix}/volume_balance",
                "volume balance error",
                volume_error,
                -volume_limit,
                volume_limit,
                basis=volume_basis,
                run=run,
                unit=volume_unit,
                kind="health",
                explained=explained.get("volume_balance"),
            )
        )
    if repeats < MIN_REPEATS_FOR_DETERMINISM:
        items.append(
            NotChecked(
                f"{prefix}/repeats",
                "repeat runs identical",
                f"{repeats} run was made; identical repeats need two or more",
                run,
            )
        )
    else:
        if repeats_identical is None:
            raise ValueError(f"{prefix}: {repeats} runs were made, say whether they were identical")
        items.append(
            check_true(
                f"{prefix}/repeats",
                f"{repeats} repeat runs identical",
                repeats_identical,
                basis="the solver is deterministic: the same run gives the same bits",
                run=run,
                kind="health",
                explained=explained.get("repeats"),
            )
        )
    return items


def _checks_block(
    benchmark: str,
    checks: Sequence[Mapping[str, Any]],
    contexts: Sequence[Mapping[str, Any]],
    not_checked: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not checks:
        raise ValueError(f"{benchmark}: no check was made, so the benchmark could not fail")
    ids = [str(row["id"]) for row in (*checks, *contexts, *not_checked)]
    doubled = sorted({i for i in ids if ids.count(i) > 1})
    if doubled:
        raise ValueError(f"{benchmark}: ids used more than once: {doubled}")
    states = [row["state"] for row in checks]
    counts = {
        "checks": len(checks),
        "passed": states.count(STATE_PASSED),
        "failed": len(checks) - states.count(STATE_PASSED),
        "explained": states.count(STATE_EXPLAINED),
        "moved": states.count(STATE_MOVED),
        "unexplained": states.count(STATE_UNEXPLAINED),
        "stale": sum(1 for row in checks if row["stale_explanation"]),
        "context": len(contexts),
        "not_checked": len(not_checked),
    }
    return {
        "version": CHECKS_VERSION,
        "benchmark": benchmark,
        "passed": counts["failed"] == 0,
        "counts": counts,
        "checks": [dict(row) for row in checks],
        "context": [dict(row) for row in contexts],
        "not_checked": [dict(row) for row in not_checked],
        "moved_rtol": MOVED_RTOL,
    }


def aborted_run_checks(name: str) -> list[CheckItem]:
    """The one failing check of a run whose process ended without a summary."""
    return [
        check_true(
            f"{name}/health/finished",
            f"{name}: the run finished and wrote its results",
            False,
            basis="a run that aborts has no result",
            run=name,
            kind="health",
        )
    ]


def checks_summary(benchmark: str, items: Sequence[CheckItem]) -> dict[str, Any]:
    """The verdict of a benchmark and its ``summary.json`` block, under "checks".

    ``passed`` is true only when every check passed; an explanation never changes it.
    Each check row gets a ``state``: ``passed``, or for a failed one ``explained`` (an
    explanation is attached and the value is the one it was written for), ``moved``
    (explained, but the value differs by more than the tolerance, in either direction)
    or ``unexplained``. A check that passes with an explanation attached is flagged
    ``stale_explanation``. Raises for anything that is not a Check, Context or
    NotChecked, for a repeated id, and when there is no check at all.
    """
    checks = [i for i in items if isinstance(i, Check)]
    contexts = [i for i in items if isinstance(i, Context)]
    not_checked = [i for i in items if isinstance(i, NotChecked)]
    if len(checks) + len(contexts) + len(not_checked) != len(items):
        raise TypeError(
            "checks_summary takes Check, Context and NotChecked only: a comparison is a "
            "check, or context with its reason"
        )
    return _checks_block(
        benchmark,
        [c.to_row() for c in checks],
        [c.to_row() for c in contexts],
        [n.to_row() for n in not_checked],
    )


def merge_check_blocks(benchmark: str, blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One block from the blocks of a harness that runs its cases in separate processes."""
    return _checks_block(
        benchmark,
        [row for block in blocks for row in block["checks"]],
        [row for block in blocks for row in block["context"]],
        [row for block in blocks for row in block["not_checked"]],
    )


def checks_line(counts: Mapping[str, int]) -> str:
    """One line of counts: passed, and the failed ones by state."""
    line = f"checks: {counts['passed']} of {counts['checks']} passed"
    if counts["failed"]:
        line += (
            f"; {counts['failed']} failed: {counts['explained']} explained and unchanged, "
            f"{counts['moved']} explained but moved, {counts['unexplained']} without explanation"
        )
    if counts["stale"]:
        line += f"; {counts['stale']} stale explanation(s)"
    return line + f"; {counts['context']} context, {counts['not_checked']} not checked"


def format_limit(row: Mapping[str, Any]) -> str:
    """A check row's limits as text: a range, one bound, or yes for a yes-or-no check."""
    low, high, unit = row.get("low"), row.get("high"), row.get("unit") or ""
    suffix = f" {unit}" if unit else ""
    if low is None and high is None:
        return "yes"
    if low is None:
        return f"at most {high:.6g}{suffix}"
    if high is None:
        return f"at least {low:.6g}{suffix}"
    return f"{low:.6g} to {high:.6g}{suffix}"


def format_value(value: object, unit: str = "") -> str:
    if value is None:
        return NO_VALUE
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return f"{text} {unit}" if unit else text


STATE_WORDS = {
    STATE_EXPLAINED: "explained, unchanged",
    STATE_MOVED: "explained, but moved",
    STATE_UNEXPLAINED: "no explanation",
}


def format_checks(block: Mapping[str, Any]) -> list[str]:
    """Printable lines: each failed check with its state, stale explanations, the counts."""
    lines: list[str] = []
    for row in block["checks"]:
        unit = row.get("unit") or ""
        explanation = row.get("explanation")
        if row["stale_explanation"]:
            lines.append(f"  STALE explanation on {row['id']}: the check passes now")
        if row["passed"]:
            continue
        lines.append(
            f"  FAILED ({STATE_WORDS[row['state']]}) {row['id']}: "
            f"{format_value(row['value'], unit)}, limit {format_limit(row)}"
        )
        if explanation is not None:
            was = format_value(explanation["value_when_written"], unit)
            lines.append(
                f"      {explanation['what']} [{explanation['documented_in']}; was {was} on "
                f"{explanation['written_on']}]"
            )
    lines.append(checks_line(block["counts"]))
    return lines
