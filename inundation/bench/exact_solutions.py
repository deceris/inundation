"""Exact and first-order solutions the other suites lack (effort 67).

Cases, each run on a refinement sequence at first order and with MUSCL:

- ``toro1`` to ``toro5``: Toro's (2001) shallow-water Riemann tests, judged against the
  exact Riemann solver in ``exact_reference``. Toro's transmissive ends are replaced by
  walls far enough out that nothing they reflect reaches the 50 m window by the end.
- ``dressler``: Ritter's dry-bed dam break with Manning friction, judged against
  Dressler's first-order correction in its corrected region only.
- ``thacker_radial``: Thacker's radially symmetric paraboloid (the bowl suite has the
  planar mode only), three periods.

Sampson's damped oscillation is not run: it needs a friction force linear in the
velocity, and the solver's only law is Manning's (``exact_solutions.md``).

Checks (``case_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md),
with the limits fixed in ``docs/implementation/67-exact-solutions/plan.md`` before the
first GPU run. Both orders: depth L1 at the finest grid within 1.5 times what a float64
textbook first-order HLL scheme scores there, the fitted order over the grids at least 0.8
(no dry state in the solution) or 0.5 (a dry or near-dry state), Dressler's friction
effect within 0.10; finite, non-negative depth, volume, and a bit-identical repeat at the
finest grid when one was made. The limits are the first-order ones for both orders: a
second-order scheme must do no worse. Two checks fail for a recorded reason and carry
their explanation (``EXPLAINED_ORDER``).

Run::

    ../py -m inundation.bench.exact_solutions --cases toro1,dressler
    ../py -m inundation.bench.exact_solutions --textbook   # CPU only: the gate anchors
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from inundation.bench.common import (
    CheckItem,
    Explanation,
    aborted_run_checks,
    add_flux_argument,
    build_channel_mesh,
    check_limit,
    check_range,
    check_state_health,
    checks_summary,
    format_checks,
    health_checks,
    observed_order,
    parse_schemes,
    ritter_solution,
)
from inundation.bench.exact_reference import (
    RiemannProblem,
    ThackerRadial,
    dressler_solution,
    riemann_solution,
    textbook_run,
)
from inundation.bench.parabolic_bowl import BOWL_RADIUS_M, CENTRE_DEPTH_M, DOMAIN_M, build_bowl
from inundation.tuning import CFL_DEFAULT, DRY_TOL_DEFAULT, GRAVITY_G, scheme_solver_args

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

Kind = Literal["riemann", "dressler", "thacker"]

# ── Case parameters ──────────────────────────────────────────────────────────
# Toro (2001), Shock-Capturing Methods for Free-Surface Shallow Flows, ch. 10: a 50 m
# channel, states (h, u) left and right of x0, output time t. Not checked against the
# book (not available here); these are the values the later literature quotes.
TORO_WINDOW_M = 50.0
TORO: dict[str, tuple[RiemannProblem, float, str]] = {
    "toro1": (
        RiemannProblem(1.0, 2.5, 0.1, 0.0, 10.0),
        7.0,
        "left critical rarefaction, right shock",
    ),
    "toro2": (
        RiemannProblem(1.0, -5.0, 1.0, 5.0, 25.0),
        2.5,
        "two rarefactions, nearly dry middle",
    ),
    "toro3": (RiemannProblem(1.0, 0.0, 0.0, 0.0, 20.0), 4.0, "dry bed on the right"),
    "toro4": (RiemannProblem(0.0, 0.0, 1.0, 0.0, 30.0), 4.0, "dry bed on the left"),
    "toro5": (RiemannProblem(0.1, -3.0, 0.1, 3.0, 25.0), 5.0, "two rarefactions, dry middle"),
}
TORO_NX = (100, 200, 400, 800)

# Dressler: SWASHES' geometry (6 m behind a dam at 1000 m in a 2000 m channel, 40 s)
# with Manning n 0.02 instead of Chézy 40: the solver has Manning only, and at n 0.02
# the first-order correction holds the friction effect to 5 % (exact_solutions.md).
DRESSLER_H_UP_M = 6.0
DRESSLER_DAM_X_M = 1000.0
DRESSLER_LENGTH_M = 2000.0
DRESSLER_T_S = 40.0
DRESSLER_MANNING_N = 0.02
DRESSLER_NX = (500, 1000, 2000, 4000)

# Thacker radial: SWASHES' a = 1 m, r0 = 0.8 m, h0 = 0.1 m, L = 4 m, three periods; the
# bowl suite's mesh has the same bed.
THACKER = ThackerRadial(h0=CENTRE_DEPTH_M, a=BOWL_RADIUS_M, r0=0.8)
THACKER_PERIODS = 3
THACKER_SNAPS_PER_PERIOD = 8
THACKER_NX = (50, 100, 200, 400)

# Frictionless cases run at the solver's Manning floor.
MANNING_FLOOR = 1e-4
DT_MAX_S = 0.05
DT_INIT_S = 1e-3

# ── Limits of the checks (plan.md, fixed before the first GPU run) ──────────
ORDER_MIN_WET = 0.8  # expected 1: shocks and rarefactions, no dry state
ORDER_MIN_DRY = 0.5  # a dry or near-dry state: textbook HLL 0.5 to 0.7, effort 19 Ritter 0.65
# Only Toro 1 has no dry or near-dry state; every other case is held to ORDER_MIN_DRY.
WET_CASES = frozenset({"toro1"})
L1_FACTOR = 1.5
# Depth L1 of the float64 textbook first-order HLL scheme at each case's finest grid
# (``--textbook``; Toro and Dressler at CFL 0.9, Thacker at 0.45 summed over both axes).
TEXTBOOK_L1: dict[str, float] = {
    "toro1": 0.003021,
    "toro2": 0.02489,
    "toro3": 0.008310,
    "toro4": 0.008310,
    "toro5": 0.03967,
    "dressler": 0.004287,
    "thacker_radial": 0.03729,
}
GATE_VOLUME_DRIFT_REL = 1e-6
# The friction effect (friction run minus frictionless run) against Dressler's
# (corrected minus Ritter), relative L1 at the finest grid. The textbook code scores
# 0.053 at 4000 cells and 0.055 at 16000: the expansion's own error at n 0.02.
FRICTION_EFFECT_LIMIT = 0.10
PLAN = "docs/implementation/67-exact-solutions/plan.md"
RESULTS = "docs/implementation/67-exact-solutions/results.md"
BENCHMARK = "exact_solutions"

# The two order checks that fail for a recorded reason, by (case, scheme). Each stands
# at the check it explains: ``case_checks`` passes it to the order check of that run.
EXPLAINED_ORDER: dict[tuple[str, str], Explanation] = {
    ("toro5", "fv1_heun"): Explanation(
        what="The fitted order of Toro's fifth test (two rarefactions, dry middle) at first "
        "order is 0.497, just under the limit of 0.5.",
        why="The limit sits at the edge of what a first-order HLL scheme reaches on this "
        "test at 100 to 800 cells: a float64 textbook HLL scheme without tolerances fits "
        "0.519 on the same grids, 0.511 with the solver's dry tolerance of 1e-4, and its "
        "pairwise orders are still rising. The remaining 0.014 is the rest of the solver's "
        "treatment (HLLC with Roe speeds, CFL 0.8, film drag). The depth error itself is "
        "within 5 % of the textbook scheme's on every grid.",
        documented_in=RESULTS + "#3-the-failing-gate-toro5-at-first-order",
        value_when_written=0.497,
        written_on="2026-12-28",
        tolerance=0.005,
    ),
    ("dressler", "muscl_heun"): Explanation(
        what="The fitted order of the second-order scheme on Dressler's dam break with "
        "friction is 0.31 against a limit of 0.5.",
        why="The reference, not the scheme: Dressler's first-order expansion holds the "
        "friction effect only to about 5 % at n 0.02, which is about 0.001 in this depth "
        "error. The second-order scheme reaches 0.0012 at 2000 cells and stops there, so "
        "its error no longer falls with the grid.",
        documented_in=RESULTS + "#2-muscl-report-only",
        value_when_written=0.310,
        written_on="2026-12-28",
        tolerance=0.01,
    ),
}

SKIPPED = {
    "sampson": (
        "needs friction linear in the velocity (S_f = tau u / g); the solver's only law is "
        "Manning's, g n^2 |u| u / h^(4/3), and a static per-cell n cannot follow h and |u|"
    )
}
CASES = (*TORO, "dressler", "thacker_radial")
DEFAULT_OUTPUT_ROOT = ".tmp/exact-solutions"


@dataclass(frozen=True)
class CaseSpec:
    name: str
    kind: Kind
    grids: tuple[int, ...]
    t_end_s: float
    order_min: float
    description: str


def case_spec(name: str) -> CaseSpec:
    if name in TORO:
        _problem, t_end, text = TORO[name]
        order = ORDER_MIN_WET if name in WET_CASES else ORDER_MIN_DRY
        return CaseSpec(name, "riemann", TORO_NX, t_end, order, text)
    if name == "dressler":
        return CaseSpec(
            name, "dressler", DRESSLER_NX, DRESSLER_T_S, ORDER_MIN_DRY, "dry-bed dam break, Manning"
        )
    if name == "thacker_radial":
        return CaseSpec(
            name,
            "thacker",
            THACKER_NX,
            THACKER_PERIODS * THACKER.period,
            ORDER_MIN_DRY,
            "radially symmetric paraboloid",
        )
    raise ValueError(f"unknown case {name!r}; choose from {CASES}")


def toro_pad_m(problem: RiemannProblem, t_end: float, g: float = GRAVITY_G) -> float:
    """Length of still or moving water added beyond each end of the 50 m window.

    Twice the distance the fastest initial characteristic covers by ``t_end``: a wave
    a wall sends back cannot reach the window first (checked in the CPU tests).
    """
    speeds = [abs(problem.u_left) + math.sqrt(g * problem.h_left)]
    speeds.append(abs(problem.u_right) + math.sqrt(g * problem.h_right))
    return float(math.ceil(2.0 * t_end * max(speeds)))


# ── Layouts: cell centres, initial state, evaluation ────────────────────────


@dataclass(frozen=True)
class Layout1D:
    """A row of square cells; ``x`` are centres, ``window`` the cells that are scored."""

    x: NDArray[np.float64]
    dx: float
    x_start: float
    window: NDArray[np.bool_]
    h0: NDArray[np.float64]
    u0: NDArray[np.float64]


def layout_1d(spec: CaseSpec, nx: int) -> Layout1D:
    if spec.kind == "riemann":
        problem = TORO[spec.name][0]
        dx = TORO_WINDOW_M / nx
        pad_cells = round(toro_pad_m(problem, spec.t_end_s) / dx)
        x_start = -pad_cells * dx
        x = x_start + (np.arange(nx + 2 * pad_cells, dtype=np.float64) + 0.5) * dx
        h0, u0 = problem.initial(x)
        window = (x > 0.0) & (x < TORO_WINDOW_M)
        return Layout1D(x, dx, x_start, window, h0, u0)
    dx = DRESSLER_LENGTH_M / nx
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    h0 = np.where(x < DRESSLER_DAM_X_M, DRESSLER_H_UP_M, 0.0)
    profile = dressler_solution(
        x,
        spec.t_end_s,
        h_up=DRESSLER_H_UP_M,
        dam_x=DRESSLER_DAM_X_M,
        law="manning",
        coefficient=DRESSLER_MANNING_N,
    )
    window = (x >= profile.x_a) & (x <= profile.x_t)
    return Layout1D(x, dx, 0.0, window, h0, np.zeros_like(x))


def exact_1d(
    spec: CaseSpec, x: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if spec.kind == "riemann":
        return riemann_solution(TORO[spec.name][0], x, spec.t_end_s)
    profile = dressler_solution(
        x,
        spec.t_end_s,
        h_up=DRESSLER_H_UP_M,
        dam_x=DRESSLER_DAM_X_M,
        law="manning",
        coefficient=DRESSLER_MANNING_N,
    )
    return profile.h, profile.u


def window_l1(
    h: NDArray[np.float64], h_exact: NDArray[np.float64], window: NDArray[np.bool_]
) -> float:
    """sum |h - exact| / sum exact over the scored cells."""
    return float(np.abs(h[window] - h_exact[window]).sum() / h_exact[window].sum())


def friction_effect_error(
    h_friction: NDArray[np.float64],
    h_frictionless: NDArray[np.float64],
    x: NDArray[np.float64],
    window: NDArray[np.bool_],
    t: float,
) -> float:
    """L1 of (run with friction - run without) against (Dressler - Ritter), relative.

    Discretisation errors common to both runs cancel, so this measures the friction
    the scheme applies against what the first-order correction says.
    """
    dressler = dressler_solution(
        x,
        t,
        h_up=DRESSLER_H_UP_M,
        dam_x=DRESSLER_DAM_X_M,
        law="manning",
        coefficient=DRESSLER_MANNING_N,
    ).h
    ritter, _ = ritter_solution(x, t, h_up=DRESSLER_H_UP_M, dam_x=DRESSLER_DAM_X_M, g=GRAVITY_G)
    exact = (dressler - ritter)[window]
    numerical = (h_friction - h_frictionless)[window]
    return float(np.abs(numerical - exact).sum() / np.abs(exact).sum())


def thacker_grid(nx: int) -> tuple[NDArray[np.float64], float]:
    dx = DOMAIN_M / nx
    return (np.arange(nx, dtype=np.float64) + 0.5) * dx - 0.5 * DOMAIN_M, dx


def thacker_output_times() -> tuple[float, ...]:
    count = THACKER_PERIODS * THACKER_SNAPS_PER_PERIOD
    return tuple(THACKER.period * (k + 1) / THACKER_SNAPS_PER_PERIOD for k in range(count))


def thacker_l1_mean(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    snapshots: list[tuple[float, NDArray[np.float64]]],
) -> float:
    """Mean over the snapshots of sum |h - exact| A / sum exact A."""
    errors: list[float] = []
    for t, h in snapshots:
        exact = THACKER.exact(x, y, t)[0]
        errors.append(float((np.abs(h - exact) * weights).sum() / (exact * weights).sum()))
    return float(np.mean(errors))


# ── Textbook anchors (CPU, float64) ──────────────────────────────────────────


@dataclass(frozen=True)
class TextbookRow:
    case: str
    nx: int
    l1: float
    steps: int
    friction_effect_error: float | None = None


def textbook_case(spec: CaseSpec, nx: int) -> TextbookRow:
    """Depth L1 of the float64 textbook scheme on one grid of one case."""
    if spec.kind == "thacker":
        c, dx = thacker_grid(nx)
        xg, yg = np.meshgrid(c, c, indexing="xy")
        h, u, v = THACKER.exact(xg, yg, 0.0)
        run = textbook_run(
            h,
            h * u,
            h * v,
            THACKER.bed(xg, yg),
            dx,
            spec.t_end_s,
            cfl=0.45,
            output_times=thacker_output_times(),
        )
        l1 = thacker_l1_mean(xg, yg, np.ones_like(xg), run.snapshots)
        return TextbookRow(spec.name, nx, l1, run.steps)
    lay = layout_1d(spec, nx)
    zero = np.zeros((1, lay.x.size))
    n = DRESSLER_MANNING_N if spec.kind == "dressler" else 0.0
    run = textbook_run(
        lay.h0[None],
        (lay.h0 * lay.u0)[None],
        zero,
        zero,
        lay.dx,
        spec.t_end_s,
        manning_n=n,
        cfl=0.9,
    )
    h_exact, _ = exact_1d(spec, lay.x)
    l1 = window_l1(run.h[0], h_exact, lay.window)
    effect = None
    if spec.kind == "dressler":
        still = textbook_run(lay.h0[None], zero, zero, zero, lay.dx, spec.t_end_s, cfl=0.9)
        effect = friction_effect_error(run.h[0], still.h[0], lay.x, lay.window, spec.t_end_s)
    return TextbookRow(spec.name, nx, l1, run.steps, effect)


# ── GPU runs ─────────────────────────────────────────────────────────────────


def channel_geometry(lay: Layout1D) -> MeshGeometry:
    from inundation.mesh.geometry import build_geometry, hilbert_reorder

    n = lay.x.size
    verts, quads = build_channel_mesh(n, 1, n * lay.dx, lay.dx)
    verts = verts.astype(np.float64)
    verts[:, 0] += lay.x_start
    zb = np.zeros(n, dtype=np.float32)
    return hilbert_reorder(build_geometry(verts, quads, zb_from_file=zb), verbose=False)[0]


@dataclass
class GridRun:
    """One run on one grid; arrays are in solver order."""

    nx: int
    dx: float
    l1: float
    steps: int
    wall_s: float
    volume_drift_rel: float
    clamp_rel: float
    min_depth_m: float
    finite: bool
    h: NDArray[np.float32]
    hu: NDArray[np.float32]
    hv: NDArray[np.float32]
    friction_effect_error: float | None = None


def _solve(
    geom: MeshGeometry,
    spv: dict[str, bytes],
    h0: NDArray[np.float64],
    hu0: NDArray[np.float64],
    hv0: NDArray[np.float64],
    manning_n: float,
    *,
    scheme: str,
    cfl: float,
    t_end: float,
    output_interval_s: float,
) -> tuple[Any, list[tuple[float, NDArray[np.float64]]], float]:
    from inundation.vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

    solver = SWESolverGpuResidentBatch(
        geom,
        spv,
        h0.astype(np.float32),
        hu0.astype(np.float32),
        hv0.astype(np.float32),
        np.full(geom.N, manning_n, np.float32),
        dry_tol=DRY_TOL_DEFAULT,
        cfl=cfl,
        **scheme_solver_args(scheme),
    )
    solver.track_clamp = True
    t0 = time.perf_counter()
    result = solver.run(
        t_end=t_end,
        output_interval_s=output_interval_s,
        dt_max=DT_MAX_S,
        dt_init=DT_INIT_S,
        cfl_interval=1,
        progress=False,
    )
    wall = time.perf_counter() - t0
    snaps = [
        (float(t), np.asarray(s, dtype=np.float64))
        for s, t in zip(result[0], result[1], strict=True)
        if t > 0.0
    ]
    return solver, snaps, wall


def _finish(
    solver: Any,
    geom: MeshGeometry,
    h0: NDArray[np.float64],
    nx: int,
    dx: float,
    l1: float,
    wall: float,
) -> GridRun:
    area = geom.area.astype(np.float64)
    h = np.asarray(solver.download_h(), dtype=np.float32)
    finite, min_depth, _ = check_state_health(h)
    v0 = float((h0.astype(np.float32).astype(np.float64) * area).sum())
    v1 = float((np.asarray(solver.download_h_precise(), dtype=np.float64) * area).sum())
    clamp = float(np.asarray(solver.download_clamp_mass(), dtype=np.float64).sum())
    return GridRun(
        nx=nx,
        dx=dx,
        l1=l1,
        steps=int(solver.steps_total),
        wall_s=wall,
        volume_drift_rel=abs(v1 - v0) / v0,
        clamp_rel=clamp / v0,
        min_depth_m=min_depth,
        finite=finite,
        h=h,
        hu=np.asarray(solver.download_hu(), dtype=np.float32),
        hv=np.asarray(solver.download_hv(), dtype=np.float32),
    )


def run_grid(spec: CaseSpec, nx: int, spv: dict[str, bytes], *, scheme: str, cfl: float) -> GridRun:
    if spec.kind == "thacker":
        geom = build_bowl(nx)
        x = geom.world_centroid[:, 0].astype(np.float64)
        y = geom.world_centroid[:, 1].astype(np.float64)
        h0, u0, v0 = THACKER.exact(x, y, 0.0)
        interval = THACKER.period / THACKER_SNAPS_PER_PERIOD
        solver, snaps, wall = _solve(
            geom,
            spv,
            h0,
            h0 * u0,
            h0 * v0,
            MANNING_FLOOR,
            scheme=scheme,
            cfl=cfl,
            t_end=spec.t_end_s,
            output_interval_s=interval,
        )
        l1 = thacker_l1_mean(x, y, geom.area.astype(np.float64), snaps)
        return _finish(solver, geom, h0, nx, DOMAIN_M / nx, l1, wall)

    lay = layout_1d(spec, nx)
    geom = channel_geometry(lay)
    order = np.clip(
        np.rint((geom.world_centroid[:, 0] - lay.x_start) / lay.dx - 0.5).astype(np.int64),
        0,
        lay.x.size - 1,
    )
    h0, hu0 = lay.h0[order], (lay.h0 * lay.u0)[order]
    n = DRESSLER_MANNING_N if spec.kind == "dressler" else MANNING_FLOOR
    zeros = np.zeros(geom.N)
    solver, _, wall = _solve(
        geom,
        spv,
        h0,
        hu0,
        zeros,
        n,
        scheme=scheme,
        cfl=cfl,
        t_end=spec.t_end_s,
        output_interval_s=spec.t_end_s,
    )
    h_cells = np.zeros(lay.x.size)
    h_cells[order] = np.asarray(solver.download_h(), dtype=np.float64)
    h_exact, _ = exact_1d(spec, lay.x)
    run = _finish(solver, geom, h0, nx, lay.dx, window_l1(h_cells, h_exact, lay.window), wall)
    if spec.kind == "dressler":
        still, _, _ = _solve(
            geom,
            spv,
            h0,
            hu0,
            zeros,
            MANNING_FLOOR,
            scheme=scheme,
            cfl=cfl,
            t_end=spec.t_end_s,
            output_interval_s=spec.t_end_s,
        )
        h_still = np.zeros(lay.x.size)
        h_still[order] = np.asarray(still.download_h(), dtype=np.float64)
        run.friction_effect_error = friction_effect_error(
            h_cells, h_still, lay.x, lay.window, spec.t_end_s
        )
    return run


# ── Evaluation ───────────────────────────────────────────────────────────────


@dataclass
class CaseResult:
    case: str
    scheme: str
    description: str
    nx: list[int]
    l1: list[float]
    order: float
    pairwise_orders: list[float]
    order_min: float
    l1_limit: float
    textbook_l1: float
    volume_drift_rel_max: float
    clamp_rel_max: float
    min_depth_m: float
    finite: bool
    deterministic: bool | None
    friction_effect_error: float | None
    steps: list[int]
    wall_s: list[float]


def l1_limit(case: str) -> float:
    return L1_FACTOR * TEXTBOOK_L1[case]


def evaluate(
    spec: CaseSpec, scheme: str, runs: list[GridRun], deterministic: bool | None
) -> CaseResult:
    """The numbers of one case at one order over its grids; ``case_checks`` judges them."""
    fit = observed_order([r.dx for r in runs], [r.l1 for r in runs])
    finest = runs[-1]
    return CaseResult(
        case=spec.name,
        scheme=scheme,
        description=spec.description,
        nx=[r.nx for r in runs],
        l1=[r.l1 for r in runs],
        order=fit.order,
        pairwise_orders=fit.pairwise_orders,
        order_min=spec.order_min,
        l1_limit=l1_limit(spec.name),
        textbook_l1=TEXTBOOK_L1[spec.name],
        volume_drift_rel_max=max(r.volume_drift_rel for r in runs),
        clamp_rel_max=max(r.clamp_rel for r in runs),
        min_depth_m=min(r.min_depth_m for r in runs),
        finite=all(r.finite for r in runs),
        deterministic=deterministic,
        friction_effect_error=finest.friction_effect_error,
        steps=[r.steps for r in runs],
        wall_s=[r.wall_s for r in runs],
    )


def case_checks(result: CaseResult) -> list[CheckItem]:
    """Every check of one case at one order, from its numbers. No solver.

    The limits are the first-order ones of the plan for both orders.
    """
    run = f"{result.case}-{result.scheme}"
    first_order = result.scheme == "fv1_heun"
    also = "" if first_order else "; a second-order scheme must do no worse than first order"
    repeats = 1 if result.deterministic is None else 2
    grids = f"{len(result.nx)} grids"
    items = health_checks(
        run,
        finite=result.finite,
        min_depth_m=result.min_depth_m,
        repeats=repeats,
        repeats_identical=result.deterministic,
        volume_error=result.volume_drift_rel_max,
        volume_limit=GATE_VOLUME_DRIFT_REL,
        volume_basis=f"1e-6 of the initial volume on each of the {grids}, fixed in the plan "
        "before the first GPU run: closed domain, no source",
    )
    items.append(
        check_limit(
            f"{run}/l1_finest",
            f"depth L1 error against the exact solution at nx {result.nx[-1]}, relative",
            result.l1[-1],
            result.l1_limit,
            basis=f"{L1_FACTOR:g} times the L1 of a float64 textbook first-order HLL scheme "
            f"at the same grid ({result.textbook_l1:.4g}), fixed in the plan before the "
            "first GPU run" + also,
            run=run,
        )
    )
    state = "no dry state" if result.case in WET_CASES else "a dry or near-dry state"
    items.append(
        check_range(
            f"{run}/order",
            f"order fitted to the depth error over the {grids}",
            result.order,
            result.order_min,
            None,
            basis=f"at least {result.order_min:g} for a first-order scheme on a solution with "
            f"{state} (textbook HLL 0.5 to 0.7 with one, 1 without), fixed in the plan before "
            "the first GPU run" + also,
            run=run,
            explained=EXPLAINED_ORDER.get((result.case, result.scheme)),
        )
    )
    if result.friction_effect_error is not None:
        items.append(
            check_limit(
                f"{run}/friction_effect_error",
                "friction effect (run with friction minus run without) against Dressler "
                "minus Ritter, relative L1 at the finest grid",
                result.friction_effect_error,
                FRICTION_EFFECT_LIMIT,
                basis="0.10, fixed in the plan before the first GPU run: the expansion's "
                "own error at n 0.02 is about 5 % (the textbook scheme scores 0.053 at "
                "4000 cells and 0.055 at 16 000)",
                run=run,
            )
        )
    return items


def run_case(
    spec: CaseSpec, spv: dict[str, bytes], scheme: str, args: argparse.Namespace
) -> CaseResult:
    if args.warmup > 0:
        run_grid(spec, spec.grids[0], spv, scheme=scheme, cfl=args.cfl)
    runs: list[GridRun] = []
    for nx in spec.grids:
        print(f"[{spec.name}/{scheme}] nx {nx}", flush=True)
        runs.append(run_grid(spec, nx, spv, scheme=scheme, cfl=args.cfl))
    deterministic: bool | None = None
    if args.repeats >= 2:
        again = run_grid(spec, spec.grids[-1], spv, scheme=scheme, cfl=args.cfl)
        last = runs[-1]
        deterministic = all(
            np.array_equal(a, b)
            for a, b in ((last.h, again.h), (last.hu, again.hu), (last.hv, again.hv))
        )
    return evaluate(spec, scheme, runs, deterministic)


def run_case_apart(name: str, scheme: str, args: argparse.Namespace) -> CaseResult | None:
    """``run_case`` in its own process; None if it ends without a result.

    On NVIDIA a process that creates more Vulkan instances than about a dozen runs'
    worth aborts, and every grid of every case is one.
    """
    path = args.output_dir / f"{name}-{scheme}.json"
    path.unlink(missing_ok=True)
    command = [
        *(sys.executable, "-m", "inundation.bench.exact_solutions", "--child", str(path)),
        *("--cases", name, "--schemes", scheme, "--flux", args.flux, "--cfl", str(args.cfl)),
        *("--repeats", str(args.repeats), "--warmup", str(args.warmup)),
    ]
    subprocess.run(command, check=False)  # noqa: S603 - fixed argv, no shell
    if not path.exists():
        return None
    return CaseResult(**json.loads(path.read_text(encoding="utf-8")))


def print_case(result: CaseResult) -> None:
    print(f"\n{result.case} / {result.scheme} ({result.description})")
    for nx, l1, steps in zip(result.nx, result.l1, result.steps, strict=True):
        print(f"  nx {nx:5d}  L1 {l1:.5f}  steps {steps}")
    pair = ", ".join(f"{p:.2f}" for p in result.pairwise_orders)
    print(
        f"  order {result.order:.3f} (pairwise {pair}) >= {result.order_min}; "
        f"L1 limit {result.l1_limit:.5f} (textbook {result.textbook_l1:.5f})"
    )
    if result.friction_effect_error is not None:
        print(
            f"  friction effect error {result.friction_effect_error:.4f} "
            f"(limit {FRICTION_EFFECT_LIMIT})"
        )
    print(
        f"  volume drift {result.volume_drift_rel_max:.2e}, clamp {result.clamp_rel_max:.2e}, "
        f"min h {result.min_depth_m:.2e}, deterministic {result.deterministic}"
    )


def textbook_table(cases: list[str]) -> int:
    """Print the textbook scheme's L1 and order per case: the anchors of the L1 limits."""
    for name in cases:
        spec = case_spec(name)
        rows = [textbook_case(spec, nx) for nx in spec.grids]
        fit = observed_order([1.0 / r.nx for r in rows], [r.l1 for r in rows])
        cells = "  ".join(f"{r.nx}: {r.l1:.4g}" for r in rows)
        extra = (
            ""
            if rows[-1].friction_effect_error is None
            else (f"  friction effect error {rows[-1].friction_effect_error:.4f}")
        )
        print(f"{name:15s} {cells}  order {fit.order:.3f}{extra}", flush=True)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exact-solution cases (effort 67)")
    parser.add_argument("--cases", default=",".join(CASES), help=f"CSV of {CASES}")
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--repeats", type=int, default=2, help=">=2 repeats the finest grid")
    parser.add_argument("--warmup", type=int, default=0, help="untimed run on the coarsest grid")
    parser.add_argument("--cfl", type=float, default=CFL_DEFAULT)
    parser.add_argument("--child", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--textbook", action="store_true", help="CPU textbook anchors only")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    for name in cases:
        if name not in CASES:
            print(f"unknown case {name!r}; choose from {CASES}")
            return 2
    if args.textbook:
        return textbook_table(cases)
    schemes = parse_schemes(args.schemes)

    if args.child is not None:
        from inundation.workflow import (
            _compile_solver_shaders,  # pyright: ignore[reportPrivateUsage]
        )

        spv = _compile_solver_shaders(args.flux)
        result = run_case(case_spec(cases[0]), spv, schemes[0], args)
        args.child.write_text(json.dumps(asdict(result)), encoding="utf-8")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[CaseResult] = []
    items: list[CheckItem] = []
    for name in cases:
        for scheme in schemes:
            result = run_case_apart(name, scheme, args)
            if result is None:
                items += aborted_run_checks(f"{name}-{scheme}")
                continue
            print_case(result)
            results.append(result)
            items += case_checks(result)
    for name, reason in SKIPPED.items():
        print(f"\nskipped {name}: {reason}")

    checks = checks_summary(BENCHMARK, items)
    summary = {
        "passed": checks["passed"],
        "gates": {
            "order_min_wet": ORDER_MIN_WET,
            "order_min_dry": ORDER_MIN_DRY,
            "l1_factor_on_textbook": L1_FACTOR,
            "textbook_l1": TEXTBOOK_L1,
            "friction_effect_error": FRICTION_EFFECT_LIMIT,
            "volume_drift_rel": GATE_VOLUME_DRIFT_REL,
        },
        "correctness": [dict(asdict(r).items()) for r in results],
        "performance": [
            {
                "case": f"{r.case}/{r.scheme}",
                "backend": "gpu_resident_batch",
                "median_wall_s": statistics.median(r.wall_s),
                "steps_total": sum(r.steps),
            }
            for r in results
        ],
        "checks": checks,
        "skipped": SKIPPED,
    }
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[summary] {path}")
    print("\n".join(format_checks(checks)))
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
