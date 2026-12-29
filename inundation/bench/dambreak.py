"""Tier 1 analytical dam-break benchmark.

Two closed-form 1D test cases run on a synthetic rectangular channel mesh
(no external data files):

- ``stoker``: wet-bed dam-break — exact Stoker (1957) solution. Validates
  shock (bore) speed, rarefaction fan, and the constant middle state.
- ``ritter``: dry-bed dam-break — exact Ritter (1892) solution. The moving
  wet front makes this the wet-dry-boundary correctness test: the water in
  the tip, no negative depths, and depth error across the fan are checked; the
  front positions are context (docs/implementation/59-ritter-front/).

Checks (``case_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every run: finite, no negative depth, volume conserved, repeat runs within the
reproducibility tolerance when more than one was made. Against the exact solution: the L1
depth error of both cases and the Ritter tip volume. Context, with the reason at the
declaration: the L2 norm of the same profiles and the two Ritter front positions.

Backends are configurable via ``--backends``; the retained Vulkan family runs
on macOS/MoltenVK. Error tolerances are printed in the report and recorded in
the benchmark documentation rather than left implicit.

Performance: each timed run reports wall seconds / steps/s / cell-steps/s;
``--warmup`` runs are excluded. With ``--repeats >= 2`` bit-exact run-to-run
determinism is also checked. ``--gif`` renders an *untimed* extra run into a
depth-profile animation (numerical vs analytical) — never sourced from the
timed runs, so perf numbers stay clean.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from inundation.bench.common import (
    CheckItem,
    NotChecked,
    add_flux_argument,
    add_scheme_argument,
    band_context,
    band_rows,
    build_channel_mesh,
    check_limit,
    check_range,
    check_state_health,
    checks_summary,
    context,
    format_band_rows,
    format_checks,
    health_checks,
    l1_relative_error,
    regression_band,
    ritter_contour_lag_rel,
    ritter_solution,
    ritter_tip_volume_rel,
    stoker_solution,
    volume_drift_rel,
    write_mesh_parquet,
)
from inundation.tuning import GRAVITY_G
from inundation.workflow import (
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from inundation.workflow import WorkflowResult

# ── Case geometry / physics (defaults; see _build_parser for overrides) ─────
CHANNEL_LENGTH_M = 1000.0
CHANNEL_WIDTH_M = 10.0
DAM_X_M = 500.0
H_UP_M = 10.0
H_DOWN_STOKER_M = 1.0
T_END_S = 20.0
NX_DEFAULT = 500
NY_DEFAULT = 5

# Frictionless analytical solutions; 1e-4 is the solver-wide Manning floor
# (workflow._load_initial_state clamps n_mann to >= 1e-4).
MANNING_N_MINIMAL = 1e-4

DT_MAX_DEFAULT = 0.02
DT_INIT_DEFAULT = 1e-3
CFL_INTERVAL_DEFAULT = 5

# Wet threshold for locating the Ritter front in the numerical solution (nearest
# cell centre, compared with the analytical tip x0 + 2 c0 t). The analytical fan
# reaches h=1e-3 m 5.9 m (~3 cells at dx 2 m) behind the tip.
FRONT_WET_THRESHOLD_M = 1e-3
# Ritter tip metrics, as fractions of h_up (docs/implementation/59-ritter-front/):
# the checked tip volume is the water beyond the exact 0.1 h_up (1 m) contour; the
# matched contour (context) compares the numerical 0.01 h_up (0.1 m) contour with
# the exact one.
TIP_VOLUME_FRACTION = 0.1
MATCHED_CONTOUR_FRACTION = 0.01

# ── Limits of the checks (validation-plan.md §1: documented, not implicit) ──
# L1 tolerance: first-order finite-volume schemes on 1D dam-break at
# dx/L = 1/500 typically land at 1-3% relative L1 depth error (e.g. Toro,
# "Shock-Capturing Methods for Free-Surface Shallow Flows", ch. 10 test
# cases); 5% gives regression headroom without masking real defects.
GATE_L1_REL = 0.05
# Ritter tip volume: |water beyond the exact 1 m contour, numerical against exact|.
# Effort 59 measured -4.9% first order and -2.2% MUSCL at nx 500, converging at order
# 0.96 and 1.07, unchanged by dry_tol (1e-8 to 1e-4), the film damping and the CFL.
# The 1 mm front it replaces as the gate did not converge (fitted order -0.01): an
# independent textbook first-order HLL code without any tolerance scores 11.9% on it
# at this grid, and SWASHES (Delestre et al. 2013, sec. 6.2.3) reports 11 to 13.5% of
# travel for a second-order code at the same dx / (c0 t). No published front-position
# acceptance band was found. grid_convergence.py gates the order of this metric.
GATE_TIP_VOLUME_REL = 0.08
# The two Ritter front positions at the documented grid (nx 500, t 20 s, effort 59):
# scheme -> (documented value, independent textbook code at the same grid). They are
# context, shown beside the documented value ± 0.005 (FRONT_1MM_REASON and
# CONTOUR_REASON say why neither is a check). The 1 mm front moves about 1 point with
# dry_tol or the film damping, so a row outside that range shows a change in the
# dry-front treatment; float32 and float64 agree to 4 decimals. The matched contour
# does not see either.
REGRESSION_HALF_WIDTH = 0.005
REGRESSION_SOURCE = "docs/implementation/59-ritter-front/results.md"
FRONT_1MM_DOCUMENTED: dict[str, tuple[float, float]] = {
    "fv1_heun": (0.1393, 0.1191),
    "muscl_heun": (0.1342, 0.1090),
}
MATCHED_CONTOUR_DOCUMENTED: dict[str, tuple[float, float]] = {
    "fv1_heun": (0.0604, 0.0599),
    "muscl_heun": (0.0266, 0.0141),
}
FRONT_1MM_REASON = (
    "the position of the 1 mm front cannot be judged against the exact tip: it does not "
    "converge with grid refinement in this solver (fitted order -0.01) or in an independent "
    "textbook code (-0.05), it is set by the dry tolerance and the film damping, and no "
    "published acceptance band for a front position was found (effort 59, sections 4 to 6; "
    "decision 'The Ritter dam break is gated on its tip volume'). The range shown is the "
    "value documented in effort 59 ± 0.005, the reference the textbook code at the same grid"
)
CONTOUR_REASON = (
    "the exact solution gives the position of the 0.1 m contour, but no document gives a "
    "limit for the lag: at this grid the error is pre-asymptotic (effort 59, section 4), "
    "and the only other number is an independent textbook code at the same grid, shown as "
    "the reference. The range shown is the solver's own value documented in effort 59 "
    "± 0.005, which is a regression limit and not a comparison with a reference"
)
L2_REASON = (
    "a second norm of the profile the L1 check judges against the same exact solution; no "
    "document gives a limit for it"
)
OFF_GRID_REASON = " (off the documented grid, flux or scheme: no documented value to show)"
# Zero-source runs must conserve volume to float32 accumulation error.
GATE_VOLUME_DRIFT_REL = 1e-5
# Repeat-to-repeat reproducibility tolerance (relative to peak depth). The
# Vulkan flux kernel scatters edge contributions into cells with floating-
# point atomicAdd, whose summation order is not fixed across GPU dispatches,
# so bit-exact state hashes are unachievable by construction. A healthy run
# reproduces to ~4e-7 relative (measured); 1e-5 flags genuine divergence
# (e.g. a real race) while tolerating benign atomic-ordering noise.
GATE_DETERMINISM_REL = 1e-5

BENCHMARK = "dambreak"
DEFAULT_OUTPUT_ROOT = ".tmp/dambreak-bench"
# Default to the fully GPU-resident Vulkan backend. The host-CFL-readback
# fixed_dt_batch_barrier does not develop the dam-break wave under MoltenVK,
# so it is opt-in via --backends where that environment supports it.
DEFAULT_BACKENDS = ("gpu_resident_batch",)
BackendImpl = Literal[
    "fixed_dt_batch_barrier",
    "gpu_resident_batch",
]
AVAILABLE_BACKENDS: tuple[BackendImpl, ...] = (
    "fixed_dt_batch_barrier",
    "gpu_resident_batch",
)
CASES = ("stoker", "ritter")
GIF_FRAMES_DEFAULT = 60


@dataclass(frozen=True)
class CaseSpec:
    """Geometry + initial condition parameters for one analytical case."""

    name: str
    nx: int
    ny: int
    length_m: float
    width_m: float
    dam_x_m: float
    h_up_m: float
    h_down_m: float  # 0.0 for ritter (dry bed)
    t_end_s: float

    def analytical(
        self, x: NDArray[np.float64], t: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Exact (h, u) profile at time t."""
        if self.name == "ritter":
            return ritter_solution(x, t, h_up=self.h_up_m, dam_x=self.dam_x_m, g=GRAVITY_G)
        return stoker_solution(
            x,
            t,
            h_up=self.h_up_m,
            h_down=self.h_down_m,
            dam_x=self.dam_x_m,
            g=GRAVITY_G,
        )


@dataclass(frozen=True)
class CaseMetrics:
    """The numbers of one (case, backend) run; ``case_checks`` judges them."""

    case: str
    backend: str
    scheme: str
    l1_rel: float
    l2_rel: float
    # Ritter only: the checked tip volume (signed and absolute), the two fronts (context).
    tip_volume_rel: float | None
    tip_volume_err: float | None
    contour_lag_rel: float | None  # 0.1 m contour against the exact 0.1 m contour
    front_rel_err: float | None  # 1 mm front against the exact tip
    volume_drift_rel: float
    min_depth_m: float
    h_final_finite: bool


@dataclass(frozen=True)
class PerfMetrics:
    """Timing summary for one (case, backend) group of timed repeats."""

    case: str
    backend: str
    repeats: int
    median_wall_s: float
    steps_total: int
    steps_per_s: float
    cell_steps_per_s: float
    deterministic: bool | None  # None when repeats < 2
    determinism_detail: str
    # Largest difference between repeat runs over the peak depth; None with one run.
    repeat_max_rel_diff: float | None = None


def _build_case_spec(args: argparse.Namespace, case: str) -> CaseSpec:
    return CaseSpec(
        name=case,
        nx=args.nx,
        ny=args.ny,
        length_m=CHANNEL_LENGTH_M,
        width_m=CHANNEL_WIDTH_M,
        dam_x_m=DAM_X_M,
        h_up_m=H_UP_M,
        h_down_m=0.0 if case == "ritter" else H_DOWN_STOKER_M,
        t_end_s=args.t_end,
    )


def _ensure_mesh(spec: CaseSpec, output_dir: Path) -> Path:
    """Write the synthetic flat-bed channel mesh (idempotent per resolution)."""
    mesh_path = output_dir / f"channel-{spec.nx}x{spec.ny}.parquet"
    if not mesh_path.exists():
        verts, quads = build_channel_mesh(spec.nx, spec.ny, spec.length_m, spec.width_m)
        zb = np.zeros(spec.nx * spec.ny, dtype=np.float32)
        write_mesh_parquet(mesh_path, verts, quads, zb)
        print(f"[mesh] synthetic channel mesh written: {mesh_path} (N={spec.nx * spec.ny})")
    return mesh_path


def _initial_state(spec: CaseSpec) -> dict[str, object]:
    """Step initial condition in original (generation) cell order."""
    n = spec.nx * spec.ny
    dx = spec.length_m / spec.nx
    # Cell (i, j) has index j*nx + i and centroid x = (i + 0.5) * dx.
    cx = (np.arange(n, dtype=np.float64) % spec.nx + 0.5) * dx
    h0 = np.where(cx < spec.dam_x_m, spec.h_up_m, spec.h_down_m).astype(np.float32)
    zeros = np.zeros(n, dtype=np.float32)
    return {"h": h0, "hu": zeros, "hv": zeros}


def _make_workflow(
    spec: CaseSpec,
    mesh_path: Path,
    backend: BackendImpl,
    *,
    output_interval_s: float,
    dt_max: float,
    cfl_interval: int,
    cfl: float | None,
    scheme: str,
    flux: str,
    progress: bool,
) -> SWEWorkflow:
    config = WorkflowConfig(
        mesh_source=str(mesh_path),
        # A synthetic mesh: pavé never judged it.
        allow_unverified_mesh=True,
        manning_n=MANNING_N_MINIMAL,
        output_interval_s=output_interval_s,
        dt_max=dt_max,
        dt_init=DT_INIT_DEFAULT,
        cfl_interval=cfl_interval,
        cfl=cfl,
        scheme=scheme,
        flux=flux,
        progress=progress,
        initial_state_source=_initial_state(spec),
        initial_state_order="original",
        solver_impl=backend,
    )
    workflow = SWEWorkflow(config)
    workflow.prepare()
    return workflow


def _run_once(
    spec: CaseSpec,
    mesh_path: Path,
    backend: BackendImpl,
    *,
    output_interval_s: float,
    dt_max: float,
    cfl_interval: int,
    cfl: float | None,
    scheme: str,
    flux: str,
    progress: bool,
) -> tuple[SWEWorkflow, WorkflowResult]:
    workflow = _make_workflow(
        spec,
        mesh_path,
        backend,
        output_interval_s=output_interval_s,
        dt_max=dt_max,
        cfl_interval=cfl_interval,
        cfl=cfl,
        scheme=scheme,
        flux=flux,
        progress=progress,
    )
    result = workflow.run([SimulationPhase(duration_s=spec.t_end_s, sources=[])])
    return workflow, result


def _column_mean_depth(
    workflow: SWEWorkflow, h: NDArray[np.float32], spec: CaseSpec
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cross-channel-averaged depth per grid column (bin by centroid x)."""
    if workflow.geom is None:
        raise RuntimeError("workflow must be prepared")
    dx = spec.length_m / spec.nx
    col = np.clip((workflow.geom.world_centroid[:, 0] / dx).astype(np.int64), 0, spec.nx - 1)
    sums = np.bincount(col, weights=h.astype(np.float64), minlength=spec.nx)
    counts = np.bincount(col, minlength=spec.nx)
    x_centers = (np.arange(spec.nx, dtype=np.float64) + 0.5) * dx
    return x_centers, sums / np.maximum(counts, 1)


def _evaluate_case(
    spec: CaseSpec,
    backend: str,
    workflow: SWEWorkflow,
    result: WorkflowResult,
) -> CaseMetrics:
    if workflow.geom is None:
        raise RuntimeError("workflow must be prepared")

    h_final = np.asarray(result.h_final, dtype=np.float32)
    finite, min_depth, _ = check_state_health(h_final)

    x_centers, h_num = _column_mean_depth(workflow, h_final, spec)
    h_exact, _u_exact = spec.analytical(x_centers, spec.t_end_s)

    abs_err = np.abs(h_num - h_exact)
    l1_rel = l1_relative_error(h_num, h_exact)
    l2_rel = float(np.sqrt((abs_err**2).sum() / (h_exact**2).sum()))

    front_rel_err: float | None = None
    tip_volume_rel: float | None = None
    contour_lag_rel: float | None = None
    if spec.name == "ritter":
        wet_cols = x_centers[h_num > FRONT_WET_THRESHOLD_M]
        x_front_num = float(wet_cols.max()) if wet_cols.size else spec.dam_x_m
        travel = 2.0 * float(np.sqrt(GRAVITY_G * spec.h_up_m)) * spec.t_end_s
        x_front_exact = spec.dam_x_m + travel
        front_rel_err = abs(x_front_num - x_front_exact) / travel
        ritter = {"h_up": spec.h_up_m, "dam_x": spec.dam_x_m, "g": GRAVITY_G}
        tip_volume_rel = ritter_tip_volume_rel(
            x_centers, h_num, spec.t_end_s, fraction=TIP_VOLUME_FRACTION, **ritter
        )
        contour_lag_rel = ritter_contour_lag_rel(
            x_centers,
            h_num,
            spec.t_end_s,
            depth=MATCHED_CONTOUR_FRACTION * spec.h_up_m,
            **ritter,
        )
    tip_volume_err = None if tip_volume_rel is None else abs(tip_volume_rel)

    area = workflow.geom.area.astype(np.float64)
    h0_solver = np.asarray(
        np.where(workflow.geom.world_centroid[:, 0] < spec.dam_x_m, spec.h_up_m, spec.h_down_m),
        dtype=np.float64,
    )
    volume_initial = float((h0_solver * area).sum())
    drift_rel = volume_drift_rel(result.volume_final_m3, volume_initial)

    return CaseMetrics(
        case=spec.name,
        backend=backend,
        scheme=workflow.config.scheme,
        l1_rel=l1_rel,
        l2_rel=l2_rel,
        tip_volume_rel=tip_volume_rel,
        tip_volume_err=tip_volume_err,
        contour_lag_rel=contour_lag_rel,
        front_rel_err=front_rel_err,
        volume_drift_rel=drift_rel,
        min_depth_m=min_depth,
        h_final_finite=finite,
    )


def _at_documented_grid(spec: CaseSpec) -> bool:
    """The grid and time the regression bands were measured at (nx 500, 1000 m, t 20 s).

    The solution depends on dx / (c0 t) only, so ny does not matter.
    """
    return (
        spec.nx == NX_DEFAULT
        and spec.length_m == CHANNEL_LENGTH_M
        and spec.h_up_m == H_UP_M
        and spec.t_end_s == T_END_S
    )


def run_label(metrics: CaseMetrics) -> str:
    """The run a check belongs to: case and scheme, plus the backend when not the default."""
    label = f"{metrics.case}-{metrics.scheme}"
    return label if metrics.backend == DEFAULT_BACKENDS[0] else f"{label}-{metrics.backend}"


def front_contexts(spec: CaseSpec, metrics: CaseMetrics, *, flux: str = "hllc") -> list[CheckItem]:
    """The two Ritter front positions as context; empty for Stoker.

    At the documented grid, with the HLLC flux and a scheme that has a documented value,
    each is placed in that value ± 0.005 with the textbook code's value as the reference.
    """
    if spec.name != "ritter":
        return []
    run = run_label(metrics)
    documented_run = _at_documented_grid(spec) and flux == "hllc"
    items: list[CheckItem] = []
    for quantity, text, documented, value, reason in (
        (
            "front_1mm_rel",
            "1 mm front behind the exact tip, over the travel",
            FRONT_1MM_DOCUMENTED,
            metrics.front_rel_err,
            FRONT_1MM_REASON,
        ),
        (
            "contour_0.1m_lag_rel",
            "0.1 m contour behind the exact one, over the travel",
            MATCHED_CONTOUR_DOCUMENTED,
            metrics.contour_lag_rel,
            CONTOUR_REASON,
        ),
    ):
        number = float("nan") if value is None else value
        if documented_run and metrics.scheme in documented:
            own, textbook = documented[metrics.scheme]
            band = regression_band(
                spec.name,
                quantity,
                own,
                REGRESSION_HALF_WIDTH,
                REGRESSION_SOURCE,
                reference=textbook,
                reference_name="textbook HLL",
            )
            items.append(band_context(band, number, reason=reason, run=run))
        else:
            items.append(
                context(f"{run}/{quantity}", text, number, reason=reason + OFF_GRID_REASON, run=run)
            )
    return items


def case_checks(
    spec: CaseSpec,
    metrics: CaseMetrics,
    *,
    flux: str = "hllc",
    repeats: int = 1,
    repeat_max_rel_diff: float | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one run, from its numbers. No solver."""
    run = run_label(metrics)
    items: list[CheckItem] = [
        # The repeats row is replaced below: this harness compares repeats within a
        # tolerance, not bit for bit.
        item
        for item in health_checks(
            run,
            finite=metrics.h_final_finite,
            min_depth_m=metrics.min_depth_m,
            repeats=1,
            repeats_identical=None,
            volume_error=metrics.volume_drift_rel,
            volume_limit=GATE_VOLUME_DRIFT_REL,
            volume_basis="1e-5 of the initial volume: the channel is closed and has no "
            "source, so the volume changes by float32 accumulation error only",
        )
        if not item.id.endswith("/health/repeats")
    ]
    repeats_id = f"{run}/health/repeats"
    if repeats < 2 or repeat_max_rel_diff is None:
        items.append(
            NotChecked(
                repeats_id,
                "repeat runs reproduce",
                f"{repeats} run was made; comparing repeats needs two or more",
                run,
            )
        )
    else:
        items.append(
            check_limit(
                repeats_id,
                f"largest depth difference between {repeats} repeat runs, over the peak depth",
                repeat_max_rel_diff,
                GATE_DETERMINISM_REL,
                basis="1e-5 of the peak depth: the default backend is bit-identical, the "
                "fallback paths scatter with atomicAdd in no fixed order and reproduce to "
                "about 4e-7 (measured); 1e-5 flags a real divergence",
                run=run,
                kind="health",
            )
        )
    items.append(
        check_limit(
            f"{run}/l1_rel",
            f"{spec.name}: L1 depth error against the exact solution, relative",
            metrics.l1_rel,
            GATE_L1_REL,
            basis="5 %: first-order finite-volume schemes at dx/L = 1/500 land at 1 to 3 % "
            "on a 1D dam break (Toro, Shock-Capturing Methods for Free-Surface Shallow "
            "Flows, ch. 10); the limit of effort 13, fixed with headroom above that range",
            run=run,
        )
    )
    items.append(context(f"{run}/l2_rel", f"{spec.name}: L2 depth error against the exact "
                         "solution, relative", metrics.l2_rel, reason=L2_REASON, run=run))  # fmt: skip
    if metrics.tip_volume_rel is not None:
        items.append(
            check_range(
                f"{run}/tip_volume_rel",
                "ritter: water beyond the exact 1 m contour, numerical against exact",
                metrics.tip_volume_rel,
                -GATE_TIP_VOLUME_REL,
                GATE_TIP_VOLUME_REL,
                basis="±8 %, the limit of effort 59 (decision 'The Ritter dam break is gated "
                "on its tip volume'), written into the harness before its first run with "
                "this check; chosen after the effort's measurements of -4.9 % (first "
                "order) and -2.2 % (second order), not from a published band",
                run=run,
                reference=0.0,
                reference_name="Ritter exact solution",
            )
        )
    items.extend(front_contexts(spec, metrics, flux=flux))
    return items


def _safe_gif_frames(frames: int) -> int:
    """Nearest power of two >= 2, so t_end / frames is float32-exact."""
    n = max(2, frames)
    lo = 1 << (n.bit_length() - 1)
    hi = lo << 1
    return lo if (n - lo) <= (hi - n) else hi


def _save_gif(
    spec: CaseSpec,
    backend: str,
    workflow: SWEWorkflow,
    result: WorkflowResult,
    out_path: Path,
) -> None:
    """Depth-profile animation (numerical vs analytical). Requires viz extra."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.animation as manimation
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib (+ pillow for the gif writer) is required for --gif. "
            'Install with: uv pip install -e ".[viz]"'
        ) from exc

    profiles: list[tuple[float, NDArray[np.float64], NDArray[np.float64]]] = []
    x_centers = np.empty(0, dtype=np.float64)
    for snap, t_snap in zip(result.snapshots, result.snap_times, strict=True):
        if t_snap <= 0.0:
            continue
        x_centers, h_num = _column_mean_depth(workflow, np.asarray(snap, np.float32), spec)
        h_exact, _ = spec.analytical(x_centers, float(t_snap))
        profiles.append((float(t_snap), h_num, h_exact))
    if not profiles:
        raise RuntimeError("gif run produced no usable snapshots")

    # matplotlib inference is patchy under strict pyright — go through Any
    # aliases, same pattern as bench/common.py's save_depth_png.
    _plt: Any = plt
    _manimation: Any = manimation
    fig: Any
    ax: Any
    fig, ax = _plt.subplots(figsize=(9, 4))
    y_max = 1.15 * spec.h_up_m
    line_num: Any = ax.plot([], [], "b-", lw=1.5, label=f"{backend} (numerical)")[0]
    line_exact: Any = ax.plot([], [], "k--", lw=1.0, label="analytical")[0]
    ax.set_xlim(0.0, spec.length_m)
    ax.set_ylim(0.0, y_max)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("h [m]")
    ax.legend(loc="upper right")

    def _draw(frame: int) -> None:
        t_snap, h_num, h_exact = profiles[frame]
        line_num.set_data(x_centers, h_num)
        line_exact.set_data(x_centers, h_exact)
        ax.set_title(f"{spec.name} dam-break — t={t_snap:.2f}s")

    anim: Any = _manimation.FuncAnimation(fig, _draw, frames=len(profiles), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=_manimation.PillowWriter(fps=12))
    _plt.close(fig)
    print(f"[gif] depth-profile animation saved: {out_path} ({len(profiles)} frames)")


def _run_group(
    spec: CaseSpec,
    mesh_path: Path,
    backend: BackendImpl,
    args: argparse.Namespace,
) -> tuple[CaseMetrics, PerfMetrics]:
    n_cells = spec.nx * spec.ny
    output_interval_s = args.output_interval_s or spec.t_end_s

    for w in range(args.warmup):
        print(f"[{spec.name}/{backend}] warmup {w + 1}/{args.warmup}")
        _run_once(
            spec,
            mesh_path,
            backend,
            output_interval_s=output_interval_s,
            dt_max=args.dt_max,
            cfl_interval=args.cfl_interval,
            cfl=args.cfl,
            scheme=args.scheme,
            flux=args.flux,
            progress=args.solver_progress,
        )

    walls: list[float] = []
    final_states: list[NDArray[np.float64]] = []
    last: tuple[SWEWorkflow, WorkflowResult] | None = None
    for r in range(args.repeats):
        print(f"[{spec.name}/{backend}] timed run {r + 1}/{args.repeats}")
        t0 = time.perf_counter()
        workflow, result = _run_once(
            spec,
            mesh_path,
            backend,
            output_interval_s=output_interval_s,
            dt_max=args.dt_max,
            cfl_interval=args.cfl_interval,
            cfl=args.cfl,
            scheme=args.scheme,
            flux=args.flux,
            progress=args.solver_progress,
        )
        walls.append(time.perf_counter() - t0)
        final_states.append(np.asarray(result.h_final, dtype=np.float64))
        last = (workflow, result)

    if last is None:
        raise RuntimeError("--repeats must be >= 1")
    workflow, result = last

    case_metrics = _evaluate_case(spec, backend, workflow, result)

    deterministic: bool | None = None
    determinism_detail = "skipped (repeats=1)"
    max_rel_diff: float | None = None
    if len(final_states) >= 2:
        scale = max(float(np.abs(final_states[0]).max()), 1e-12)
        max_rel_diff = max(
            float(np.abs(state - final_states[0]).max()) / scale for state in final_states[1:]
        )
        deterministic = max_rel_diff <= GATE_DETERMINISM_REL
        determinism_detail = (
            f"max rel diff {max_rel_diff:.2e} <= {GATE_DETERMINISM_REL:.0e}"
            if deterministic
            else f"max rel diff {max_rel_diff:.2e} > {GATE_DETERMINISM_REL:.0e}"
        )

    median_wall_s = statistics.median(walls)
    steps_total = int(result.steps_total)
    perf = PerfMetrics(
        case=spec.name,
        backend=backend,
        repeats=args.repeats,
        median_wall_s=median_wall_s,
        steps_total=steps_total,
        steps_per_s=steps_total / median_wall_s if median_wall_s > 0 else 0.0,
        cell_steps_per_s=(steps_total * n_cells) / median_wall_s if median_wall_s > 0 else 0.0,
        deterministic=deterministic,
        determinism_detail=determinism_detail,
        repeat_max_rel_diff=max_rel_diff,
    )

    if args.gif and backend == args.gif_backend:
        # Snap frame count to a power of two so t_end / frames is exactly
        # representable in float32; gpu_resident_batch's device-side time
        # advance stalls on non-representable output intervals (e.g. 20/60).
        safe_frames = _safe_gif_frames(args.gif_frames)
        if safe_frames != args.gif_frames:
            print(
                f"[{spec.name}/{backend}] gif frames {args.gif_frames} -> {safe_frames} (float32-safe interval)"
            )
        print(f"[{spec.name}/{backend}] extra untimed gif run ({safe_frames} frames)")
        gif_workflow, gif_result = _run_once(
            spec,
            mesh_path,
            backend,
            output_interval_s=spec.t_end_s / safe_frames,
            dt_max=args.dt_max,
            cfl_interval=args.cfl_interval,
            cfl=args.cfl,
            scheme=args.scheme,
            flux=args.flux,
            progress=args.solver_progress,
        )
        _save_gif(
            spec,
            backend,
            gif_workflow,
            gif_result,
            Path(args.output_dir) / f"{spec.name}-{backend}.gif",
        )

    return case_metrics, perf


def _fmt(value: float | None, spec: str = ".4f") -> str:
    return "-" if value is None else format(value, spec)


def _print_report(
    all_metrics: list[CaseMetrics],
    all_perf: list[PerfMetrics],
    report_rows: list[dict[str, Any]],
) -> None:
    print()
    print(
        f"limits: l1_rel<={GATE_L1_REL} |tip_volume_rel|<={GATE_TIP_VOLUME_REL} "
        f"volume_drift<={GATE_VOLUME_DRIFT_REL:.0e} min_depth>=0 finite"
    )
    print(
        f"{'case':8} {'backend':24} {'recon':12} {'l1_rel':>8} {'l2_rel':>8} {'tip_vol':>8} "
        f"{'vol_drift':>10} {'min_h':>10}"
    )
    for m in all_metrics:
        print(
            f"{m.case:8} {m.backend:24} {m.scheme:12} {m.l1_rel:8.4f} {m.l2_rel:8.4f} "
            f"{_fmt(m.tip_volume_rel):>8} {m.volume_drift_rel:10.3e} {m.min_depth_m:10.3e}"
        )
    ritter = [m for m in all_metrics if m.case == "ritter"]
    if ritter:
        print()
        print("context: Ritter fronts (lag over the travel 2 c0 t)")
        print(f"{'backend':24} {'recon':12} {'front_1mm':>10} {'contour_0.1m':>13}")
        for m in ritter:
            print(
                f"{m.backend:24} {m.scheme:12} {_fmt(m.front_rel_err):>10} "
                f"{_fmt(m.contour_lag_rel):>13}"
            )
        if report_rows:
            print("  beside the documented values (effort 59), no verdict:")
            for line in format_band_rows(report_rows):
                print(line)
        else:
            print("  no documented values for this grid or scheme")
    print()
    print(
        f"{'case':8} {'backend':24} {'wall_s':>8} {'steps':>8} {'steps/s':>10} "
        f"{'cell-steps/s':>13} {'determ':>7}"
    )
    for p in all_perf:
        det = "-" if p.deterministic is None else str(p.deterministic)
        print(
            f"{p.case:8} {p.backend:24} {p.median_wall_s:8.3f} {p.steps_total:8d} "
            f"{p.steps_per_s:10.1f} {p.cell_steps_per_s:13.3e} {det:>7}"
        )
        if p.deterministic is False:
            print(f"  !! {p.determinism_detail}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tier 1 analytical dam-break benchmark")
    parser.add_argument("--cases", default="stoker,ritter", help=f"CSV of {CASES}")
    parser.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help=f"CSV of solver_impl names {AVAILABLE_BACKENDS} "
        f"(default: Vulkan references, runnable without a second backend)",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--nx", type=int, default=NX_DEFAULT)
    parser.add_argument("--ny", type=int, default=NY_DEFAULT)
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--dt-max", type=float, default=DT_MAX_DEFAULT)
    parser.add_argument("--cfl-interval", type=int, default=CFL_INTERVAL_DEFAULT)
    parser.add_argument("--cfl", type=float, default=None, help="CFL number")
    add_scheme_argument(parser)
    add_flux_argument(parser)
    parser.add_argument(
        "--output-interval-s",
        type=float,
        default=None,
        help="snapshot cadence for timed runs (default: t_end, i.e. one final snapshot)",
    )
    parser.add_argument("--repeats", type=int, default=2, help=">=2 enables determinism check")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--solver-progress", action="store_true")
    parser.add_argument("--gif", action="store_true", help="render untimed depth-profile gif")
    parser.add_argument(
        "--gif-backend", default=None, help="backend for the gif run (default: first of --backends)"
    )
    parser.add_argument("--gif-frames", type=int, default=GIF_FRAMES_DEFAULT)
    return parser


def main() -> int:
    args = _build_parser().parse_args()

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    raw_backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for case in cases:
        if case not in CASES:
            print(f"unknown case {case!r}; choose from {CASES}")
            return 2
    for backend_name in raw_backends:
        if backend_name not in AVAILABLE_BACKENDS:
            print(f"unknown backend {backend_name!r}; choose from {AVAILABLE_BACKENDS}")
            return 2
    backends: list[BackendImpl] = [cast("BackendImpl", b) for b in raw_backends]
    if args.gif_backend is None:
        args.gif_backend = backends[0]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: list[CaseMetrics] = []
    all_perf: list[PerfMetrics] = []
    items: list[CheckItem] = []
    for case in cases:
        spec = _build_case_spec(args, case)
        mesh_path = _ensure_mesh(spec, output_dir)
        for backend in backends:
            metrics, perf = _run_group(spec, mesh_path, backend, args)
            all_metrics.append(metrics)
            all_perf.append(perf)
            items += case_checks(
                spec,
                metrics,
                flux=args.flux,
                repeats=perf.repeats,
                repeat_max_rel_diff=perf.repeat_max_rel_diff,
            )

    _print_report(all_metrics, all_perf, band_rows(items))

    checks = checks_summary(BENCHMARK, items)
    summary = {
        "passed": checks["passed"],
        "gates": {
            "l1_rel": GATE_L1_REL,
            "tip_volume_rel": GATE_TIP_VOLUME_REL,
            "volume_drift_rel": GATE_VOLUME_DRIFT_REL,
            "determinism_rel": GATE_DETERMINISM_REL,
        },
        "correctness": [asdict(m) for m in all_metrics],
        "performance": [asdict(p) for p in all_perf],
        "checks": checks,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[summary] {summary_path}")

    print("\n".join(format_checks(checks)))
    print("RESULT: PASS" if checks["passed"] else "RESULT: FAIL")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
