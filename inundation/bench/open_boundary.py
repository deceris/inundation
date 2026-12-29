"""Open boundaries against analytical solutions, and water passed between basins.

Six cases, each with an independently measured volume balance:

- ``uniform``: inflow and normal-depth outflow on a sloped channel, against the
  Manning normal depth, on two grids.
- ``ritter``: a dry-bed dam break leaving through free outflow, against a longer
  channel that does not end at the cut.
- ``stoker``: the subcritical case, a wet-bed dam break leaving a channel. Reports how
  much each condition reflects.
- ``lake``: still water over a bumpy bed, held by its own level at both ends.
- ``backwater``: steady M1 and M2 profiles below a set level, against the integrated
  gradually varied flow equation.
- ``basins``: one channel run whole, then cut in two and run upstream first.

Checks (``row_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every row: finite, no negative depth, the volume balance, nothing clamped, identical
repeats when more than one run was made. Against the exact solution or the uncut channel:
the measures listed in ``row_checks``, with the limits of effort 29. Context, with the
reason at the declaration: the reflection at a normal-depth and at a stage outlet, the
Ritter profile error and the depth in the backwater's outlet cell. Two checks fail at
second order for a recorded reason and carry their explanation (``EXPLAINED_MUSCL``).

Run::

    .venv/bin/python -m inundation.bench.open_boundary [--schemes fv1_heun,muscl_heun]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    CheckItem,
    Explanation,
    add_flux_argument,
    add_scheme_argument,
    add_schemes_argument,
    build_channel_mesh,
    check_limit,
    check_range,
    checks_summary,
    context,
    format_checks,
    health_checks,
    order_suffix,
    parse_schemes,
    ritter_solution,
    stoker_middle_depth,
    write_mesh_parquet,
)
from inundation.tuning import GRAVITY_G
from inundation.workflow import (
    FreeOutflow,
    Inflow,
    NormalDepth,
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    Wall,
    WorkflowConfig,
    WorkflowResult,
    inflow_phases,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.workflow import BoundaryCondition

BENCHMARK = "open_boundary"
EFFORT_29 = "docs/implementation/29-open-boundaries/results.md"
EFFORT_63 = "docs/implementation/63-muscl-open-boundary/results.md"

# Every case's balance closes to this fraction of the volume moved.
GATE_BALANCE = 1e-7
GATE_CLAMP = 1e-9

CHANNEL_WIDTH_M = 40.0
SLOPE = 1e-3
MANNING = 0.03
DISCHARGE_M3S = 10.0
FRICTIONLESS_MANNING = 1e-4
RUN_CELLS_ACROSS = 2

UNIFORM_LENGTH_M = 2000.0
UNIFORM_RUN_S = 4.0 * 3600.0
UNIFORM_GRIDS = (200, 400)
GATE_UNIFORM_DEPTH = 0.01
# The order is checked only while the coarse grid's error is at least this: a scheme that
# holds uniform flow exactly leaves rounding and the boundary's tail, which have no order.
# Both orders' errors today come from the time step as much as the grid
# (docs/implementation/63-muscl-open-boundary/results.md).
GATE_UNIFORM_ORDER = 0.9
UNIFORM_ORDER_FLOOR = 1e-3
GATE_STEADY_DISCHARGE = 1e-3

DAM_X_M = 500.0
DAM_CUT_X_M = 600.0
DAM_LONG_X_M = 2000.0
DAM_DX_M = 1.0
DAM_WIDTH_M = 2.0
DAM_RUN_S = 60.0
DAM_UP_M = 1.0
STOKER_DOWN_M = 0.3
GATE_RITTER_MATCH = 1e-3
GATE_RITTER_CONTROL = 0.1
# Set at first order, which reflects 1.1 %. A second-order scheme with a zero-gradient
# ghost reflects 4 to 6 % at every grid as the bore leaves, depending on its limiter, so
# MUSCL (5.9 %) fails this check (docs/implementation/63-muscl-open-boundary/results.md).
GATE_STOKER_FREE = 0.05

LAKE_LENGTH_M = 1000.0
LAKE_CELLS = 200
LAKE_LEVEL_M = 12.0
LAKE_RUN_S = 300.0
GATE_LAKE_LEVEL_M = 1e-4
GATE_LAKE_SPEED_MS = 1e-3

BACKWATER_LENGTH_M = 3000.0
BACKWATER_CELLS = 600
BACKWATER_RUN_S = 6.0 * 3600.0
BACKWATER_DEPTHS_M = {"m1": 0.8, "m2": 0.25}
# First order, largest in the M2 drawdown beside the outlet: 2.7, 1.3 and 0.6 % on
# 300, 600 and 1200 cells. The outlet's cell sets it; MUSCL leaves that cell first order
# (1.1 %). The friction's time-step error offsets part of it (effort 63).
GATE_BACKWATER = 0.015

WET_DEPTH_M = 0.01
BASIN_LENGTH_M = 4000.0
BASIN_CELLS = 400
BASIN_PHASE_S = 900.0
BASIN_DISCHARGES_M3S = (5.0, 10.0, 15.0, 20.0, 15.0, 10.0, 5.0, 5.0)
# The exchange holds discharge over each output window, and that sets the error at
# the cut: 2.4 % at 300 s, 0.7 % at 60 s.
BASIN_OUTPUT_S = 60.0
GATE_BASIN_VOLUME = 1e-6
GATE_BASIN_DEPTH = 0.01
GATE_BASIN_OUTFLOW = 0.02

REFLECTION_REASON = (
    "a normal-depth or a stage outlet imposes something the bore does not match, so a "
    "reflection is the correct answer and the uncut channel cannot judge it (effort 29, "
    "results, 'Analytical gates'). Free outflow is the condition that must not reflect, "
    "and it is checked"
)
RITTER_L1_REASON = (
    "the exact Ritter profile gives this error, but no document gives a limit for it on "
    "this grid: the case judges the boundary, through the difference from the uncut "
    "channel, and the dam-break suite judges the profile"
)
END_CELL_REASON = (
    "the depth in the cell at the stage outlet against the integrated profile; no limit "
    "was set for it. The profile check leaves the end cells out because the outlet's "
    "cell sits in the steepest part of the drawdown (effort 63, section 4)"
)
ORDER_FLOOR_REASON = (
    f"the coarse grid's depth error is below {UNIFORM_ORDER_FLOOR:g}: a scheme that holds "
    "uniform flow that well leaves rounding and the boundary's tail, which have no order "
    "(effort 63, section 6.1)"
)

# The two checks a second-order run fails for a recorded reason, by (row, check). The
# values are those of effort 63's GPU run of 2026-12-23, before the main branch was
# merged; the scheme was then called muscl.
EXPLAINED_MUSCL: dict[tuple[str, str], Explanation] = {
    ("uniform-400", "order"): Explanation(
        what="At second order the uniform-flow depth error falls with order 0.78 from "
        "200 to 400 cells, under the limit of 0.9.",
        why="A time-step error of the friction, not a spatial one: the second-order "
        "interior scheme holds uniform flow exactly, and the depth error is the steady "
        "state of friction taken with the post-flux velocity. It shrinks with the time "
        "step, which falls only 1.71 times when the cell size halves; against the time "
        "step the order is 1.0.",
        documented_in=EFFORT_63 + "#2-uniform-flow-the-order-is-a-time-step-order",
        value_when_written=0.7754,
        written_on="2026-12-28",
        tolerance=0.01,
    ),
    ("stoker-free", "reflection_rel"): Explanation(
        what="At second order the bore leaving through free outflow reflects 5.9 % of "
        "its height, over the limit of 5 %.",
        why="The limit was set at first order, which reflects 1.1 %. A second-order "
        "scheme with a zero-gradient ghost reflects 4 to 6 % at every grid: a textbook "
        "MUSCL-HLL code with Toro's transmissive ghosts gives 4.0 % (minmod), 5.2 % (van "
        "Leer) and 5.6 % (Barth-Jespersen).",
        documented_in=EFFORT_63 + "#3-stoker-the-bore-leaving-through-a-zero-gradient-ghost",
        value_when_written=0.05876,
        written_on="2026-12-28",
        tolerance=0.001,
    ),
}


@dataclass(frozen=True)
class Channel:
    """A straight channel from ``x0_m``, with its bed as a function of x."""

    length_m: float
    cells: int
    width_m: float
    bed: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    x0_m: float = 0.0
    across: int = RUN_CELLS_ACROSS

    @property
    def dx_m(self) -> float:
        return self.length_m / self.cells

    @property
    def centres(self) -> NDArray[np.float64]:
        """Cell centres along the channel, in original cell order."""
        x = self.x0_m + (np.arange(self.cells) + 0.5) * self.dx_m
        return np.tile(x, self.across)

    def end(self, x_m: float, name: str) -> OpenBoundary:
        return OpenBoundary(name, [(x_m, 0.0), (x_m, self.width_m)], 0.25 * self.dx_m)


@dataclass(frozen=True)
class Run:
    """A finished run, its depth by position along the channel."""

    result: WorkflowResult
    x: NDArray[np.float64]
    h: NDArray[np.float64]
    wall_s: float


def _write_mesh(channel: Channel, path: Path) -> None:
    verts, quads = build_channel_mesh(
        channel.cells, channel.across, channel.length_m, channel.width_m
    )
    world = verts.astype(np.float64)
    world[:, 0] += channel.x0_m
    write_mesh_parquet(path, world, quads, channel.bed(channel.centres).astype(np.float32))


@dataclass(frozen=True)
class RunOptions:
    """The CFL number (None: the solver's default), the scheme and the flux of every run."""

    cfl: float | None = None
    scheme: str = "fv1_heun"
    flux: str = "hllc"


DEFAULT_RUN_OPTIONS = RunOptions()


def _run(
    channel: Channel,
    work_dir: Path,
    name: str,
    boundaries: Sequence[OpenBoundary],
    phases: Sequence[SimulationPhase],
    *,
    output_interval_s: float,
    manning_n: float = MANNING,
    initial_depth: NDArray[np.float64] | None = None,
    options: RunOptions = DEFAULT_RUN_OPTIONS,
) -> Run:
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = work_dir / f"{name}.parquet"
    _write_mesh(channel, mesh_path)
    state: dict[str, object] | None = None
    if initial_depth is not None:
        zeros = np.zeros(initial_depth.size, dtype=np.float32)
        state = {"h": initial_depth.astype(np.float32), "hu": zeros, "hv": zeros}
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # A synthetic mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=manning_n,
            output_interval_s=output_interval_s,
            dt_max=5.0,
            cfl_interval=1,
            cfl=options.cfl,
            scheme=options.scheme,
            flux=options.flux,
            progress=False,
            track_clamp_mass=True,
            open_boundaries=boundaries,
            initial_state_source=state,
            initial_state_order="original",
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run(phases)
    wall_s = time.perf_counter() - start
    geom = workflow.geom
    if geom is None:
        raise RuntimeError("workflow lost its geometry")
    x = geom.world_centroid[:, 0]
    order = np.argsort(x, kind="stable")
    return Run(result, x[order], result.h_final[order].astype(np.float64), wall_s)


def _profile(run: Run) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Depth averaged across the channel, by position along it."""
    x, inverse = np.unique(np.round(run.x, 6), return_inverse=True)
    return x, np.bincount(inverse, weights=run.h) / np.bincount(inverse)


def _balance(run: Run, *, initial_m3: float = 0.0) -> dict[str, float]:
    """Volume in and out through the stretches, and how far they miss the final volume."""
    last = [volumes[-1] for volumes in run.result.boundary_volumes_m3.values()]
    out_m3 = float(sum(v[0] for v in last))
    in_m3 = float(sum(v[1] for v in last))
    moved = max(initial_m3 + in_m3, 1e-30)
    residual = initial_m3 + in_m3 - out_m3 - run.result.volume_final_m3
    return {
        "volume_in_m3": in_m3,
        "volume_out_m3": out_m3,
        "balance_rel": abs(residual) / moved,
        "clamp_rel": abs(run.result.clamp_mass_m3 or 0.0) / moved,
        "steps": run.result.steps_total,
        "wall_s": run.wall_s,
    }


def _health(*runs: Run) -> dict[str, Any]:
    """Whether every final depth of a row's runs is finite, and the smallest of them."""
    return {
        "finite": all(bool(np.isfinite(run.h).all()) for run in runs),
        "min_depth_m": min(float(run.h.min()) for run in runs),
    }


def _sloped(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 10.0 - SLOPE * x


def _flat(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.zeros_like(x)


def normal_depth(discharge_m3s: float, width_m: float, slope: float, manning: float) -> float:
    return float((discharge_m3s / width_m * manning / np.sqrt(slope)) ** 0.6)


def gradually_varied_profile(
    x: NDArray[np.float64], depth_at_end: float, unit_discharge: float
) -> NDArray[np.float64]:
    """Steady depth at ascending ``x``, integrated upstream from the channel's end.

    RK4 on ``dh/dx = (S - Sf) / (1 - Fr^2)``, in steps of at most 1 m.
    """

    def slope_of_depth(h: float) -> float:
        friction = MANNING**2 * unit_discharge**2 / h ** (10.0 / 3.0)
        froude2 = unit_discharge**2 / (GRAVITY_G * h**3)
        return (SLOPE - friction) / (1.0 - froude2)

    depths = np.empty(x.size)
    h = depth_at_end
    position = BACKWATER_LENGTH_M
    for k in range(x.size - 1, -1, -1):
        distance = position - float(x[k])
        steps = max(1, int(np.ceil(distance)))
        dx = -distance / steps
        for _ in range(steps):
            k1 = slope_of_depth(h)
            k2 = slope_of_depth(h + 0.5 * dx * k1)
            k3 = slope_of_depth(h + 0.5 * dx * k2)
            k4 = slope_of_depth(h + dx * k3)
            h += dx * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        depths[k] = h
        position = float(x[k])
    return depths


def _uniform_order(rows: list[dict[str, Any]]) -> None:
    """Order of the depth error from the coarse grid to the fine one, on the fine row."""
    coarse, fine = rows
    ratio = coarse["depth_error_rel"] / fine["depth_error_rel"]
    order = float(np.log2(ratio))
    fine["order"] = order
    # Report-only: the same ratio against the mean time step. The side walls keep dt
    # from halving with dx, so an error that is set by dt shows order 1 here only.
    fine["order_dt"] = float(np.log(ratio) / np.log(coarse["mean_dt_s"] / fine["mean_dt_s"]))
    # The order check needs the coarse grid's error: below the floor there is no order.
    fine["coarse_depth_error_rel"] = coarse["depth_error_rel"]


def case_uniform(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    target = normal_depth(DISCHARGE_M3S, CHANNEL_WIDTH_M, SLOPE, MANNING)
    rows: list[dict[str, Any]] = []
    for cells in UNIFORM_GRIDS:
        channel = Channel(UNIFORM_LENGTH_M, cells, CHANNEL_WIDTH_M, _sloped)
        boundaries = [channel.end(0.0, "up"), channel.end(UNIFORM_LENGTH_M, "down")]
        phase = SimulationPhase(
            UNIFORM_RUN_S,
            [],
            {"up": Inflow(DISCHARGE_M3S, SLOPE), "down": NormalDepth(SLOPE)},
        )
        run = _run(
            channel,
            work_dir,
            f"uniform-{cells}",
            boundaries,
            [phase],
            output_interval_s=UNIFORM_RUN_S / 8.0,
            options=options,
        )
        x, h = _profile(run)
        middle = (x > 0.4 * UNIFORM_LENGTH_M) & (x < 0.6 * UNIFORM_LENGTH_M)
        out = run.result.boundary_volumes_m3["down"][:, 0]
        last_window_s = UNIFORM_RUN_S / 8.0
        row: dict[str, Any] = {
            "case": f"uniform-{cells}",
            "normal_depth_m": target,
            "depth_error_rel": abs(float(h[middle].mean()) / target - 1.0),
            "depth_error_signed": float(h[middle].mean()) / target - 1.0,
            "mean_dt_s": UNIFORM_RUN_S / run.result.steps_total,
            "discharge_error_rel": abs((out[-1] - out[-2]) / last_window_s / DISCHARGE_M3S - 1.0),
            "inflow_error_rel": abs(
                run.result.boundary_volumes_m3["up"][-1, 1] / (DISCHARGE_M3S * UNIFORM_RUN_S) - 1.0
            ),
            **_balance(run),
            **_health(run),
        }
        rows.append(row)
    _uniform_order(rows)
    return rows


def _dam_run(
    work_dir: Path,
    name: str,
    h_down: float,
    end_x_m: float,
    condition: BoundaryCondition,
    options: RunOptions,
) -> Run:
    cells = round(end_x_m / DAM_DX_M)
    channel = Channel(end_x_m, cells, DAM_WIDTH_M, _flat)
    depth = np.where(channel.centres < DAM_X_M, DAM_UP_M, h_down)
    return _run(
        channel,
        work_dir,
        name,
        [channel.end(end_x_m, "cut")],
        [SimulationPhase(DAM_RUN_S, [], {"cut": condition})],
        output_interval_s=DAM_RUN_S,
        manning_n=FRICTIONLESS_MANNING,
        initial_depth=depth,
        options=options,
    )


def _shared_difference(short: Run, long: Run) -> float:
    x, h = _profile(short)
    x_long, h_long = _profile(long)
    return float(np.abs(h - h_long[np.searchsorted(x_long, x - 1e-6)]).max())


def case_ritter(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    long = _dam_run(work_dir, "ritter-long", 0.0, DAM_LONG_X_M, Wall(), options)
    free = _dam_run(work_dir, "ritter-free", 0.0, DAM_CUT_X_M, FreeOutflow(), options)
    closed = _dam_run(work_dir, "ritter-wall", 0.0, DAM_CUT_X_M, Wall(), options)
    x, h = _profile(free)
    exact, _ = ritter_solution(x, DAM_RUN_S, h_up=DAM_UP_M, dam_x=DAM_X_M, g=GRAVITY_G)
    row: dict[str, Any] = {
        "case": "ritter",
        "difference_from_long_m": _shared_difference(free, long),
        "wall_difference_m": _shared_difference(closed, long),
        "l1_error_rel": float(np.abs(h - exact).mean() / exact.mean()),
        **_balance(free, initial_m3=DAM_UP_M * DAM_X_M * DAM_WIDTH_M),
        **_health(long, free, closed),
    }
    return [row]


def case_stoker(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    h_mid = stoker_middle_depth(DAM_UP_M, STOKER_DOWN_M, GRAVITY_G)
    speed_mid = 2.0 * (np.sqrt(GRAVITY_G * DAM_UP_M) - np.sqrt(GRAVITY_G * h_mid))
    long = _dam_run(work_dir, "stoker-long", STOKER_DOWN_M, DAM_LONG_X_M, Wall(), options)
    jump = h_mid - STOKER_DOWN_M
    # NormalDepth is told the slope that carries the star state's velocity.
    star_slope = (speed_mid * FRICTIONLESS_MANNING / h_mid ** (2.0 / 3.0)) ** 2
    conditions: dict[str, BoundaryCondition] = {
        "free": FreeOutflow(),
        "normal": NormalDepth(star_slope),
        "stage": Stage(h_mid),
    }
    rows: list[dict[str, Any]] = []
    initial = (DAM_UP_M * DAM_X_M + STOKER_DOWN_M * (DAM_CUT_X_M - DAM_X_M)) * DAM_WIDTH_M
    for label, condition in conditions.items():
        run = _dam_run(work_dir, f"stoker-{label}", STOKER_DOWN_M, DAM_CUT_X_M, condition, options)
        row: dict[str, Any] = {
            "case": f"stoker-{label}",
            "reflection_rel": _shared_difference(run, long) / jump,
            **_balance(run, initial_m3=initial),
            **_health(run, long),
        }
        rows.append(row)
    return rows


def _bumpy(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 10.0 + np.sin(2.0 * np.pi * x / 200.0) + 0.5 * np.sin(2.0 * np.pi * x / 73.0)


def case_lake(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    channel = Channel(LAKE_LENGTH_M, LAKE_CELLS, CHANNEL_WIDTH_M, _bumpy)
    depth = np.maximum(LAKE_LEVEL_M - channel.bed(channel.centres), 0.0)
    run = _run(
        channel,
        work_dir,
        "lake",
        [channel.end(0.0, "up"), channel.end(LAKE_LENGTH_M, "down")],
        [SimulationPhase(LAKE_RUN_S, [], {"up": Stage(LAKE_LEVEL_M), "down": Stage(LAKE_LEVEL_M)})],
        output_interval_s=LAKE_RUN_S,
        initial_depth=depth,
        options=options,
    )
    x, h = _profile(run)
    level = _bumpy(x) + h
    hu, hv = run.result.hu_final, run.result.hv_final
    speed = float(np.hypot(hu, hv).max() / h.min()) if hu is not None and hv is not None else 0.0
    # The initial volume as the solver holds it: float32 depths on equal cells.
    cell_area = channel.dx_m * channel.width_m / channel.across
    initial_m3 = float(depth.astype(np.float32).astype(np.float64).sum() * cell_area)
    row: dict[str, Any] = {
        "case": "lake",
        "level_error_m": float(np.abs(level - LAKE_LEVEL_M).max()),
        "speed_max_ms": speed,
        **_balance(run, initial_m3=initial_m3),
        **_health(run),
    }
    return [row]


def case_backwater(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    channel = Channel(BACKWATER_LENGTH_M, BACKWATER_CELLS, CHANNEL_WIDTH_M, _sloped)
    level_bed = float(_sloped(np.array([BACKWATER_LENGTH_M]))[0])
    for label, end_depth in BACKWATER_DEPTHS_M.items():
        run = _run(
            channel,
            work_dir,
            f"backwater-{label}",
            [channel.end(0.0, "up"), channel.end(BACKWATER_LENGTH_M, "down")],
            [
                SimulationPhase(
                    BACKWATER_RUN_S,
                    [],
                    {"up": Inflow(DISCHARGE_M3S, SLOPE), "down": Stage(level_bed + end_depth)},
                )
            ],
            output_interval_s=BACKWATER_RUN_S / 6.0,
            options=options,
        )
        x, h = _profile(run)
        reference = gradually_varied_profile(x, end_depth, DISCHARGE_M3S / CHANNEL_WIDTH_M)
        out = run.result.boundary_volumes_m3["down"][:, 0]
        row: dict[str, Any] = {
            "case": f"backwater-{label}",
            "profile_error_rel": float((np.abs(h - reference) / reference)[1:-1].max()),
            "end_error_rel": float(abs(h[-1] - reference[-1]) / reference[-1]),
            "discharge_error_rel": abs(
                (out[-1] - out[-2]) / (BACKWATER_RUN_S / 6.0) / DISCHARGE_M3S - 1.0
            ),
            **_balance(run),
            **_health(run),
        }
        rows.append(row)
    return rows


def case_basins(work_dir: Path, options: RunOptions) -> list[dict[str, Any]]:
    whole = Channel(BASIN_LENGTH_M, BASIN_CELLS, CHANNEL_WIDTH_M, _sloped)
    cut = 0.5 * BASIN_LENGTH_M
    upper = Channel(cut, BASIN_CELLS // 2, CHANNEL_WIDTH_M, _sloped)
    lower = Channel(cut, BASIN_CELLS // 2, CHANNEL_WIDTH_M, _sloped, x0_m=cut)

    def hydrograph(down: str) -> list[SimulationPhase]:
        return [
            SimulationPhase(BASIN_PHASE_S, [], {"up": Inflow(q, SLOPE), down: NormalDepth(SLOPE)})
            for q in BASIN_DISCHARGES_M3S
        ]

    reference = _run(
        whole,
        work_dir,
        "basins-whole",
        [whole.end(0.0, "up"), whole.end(BASIN_LENGTH_M, "down")],
        hydrograph("down"),
        output_interval_s=BASIN_OUTPUT_S,
        options=options,
    )
    first = _run(
        upper,
        work_dir,
        "basins-upper",
        [upper.end(0.0, "up"), upper.end(cut, "cut")],
        hydrograph("cut"),
        output_interval_s=BASIN_OUTPUT_S,
        options=options,
    )
    second = _run(
        lower,
        work_dir,
        "basins-lower",
        [lower.end(cut, "from_upper"), lower.end(BASIN_LENGTH_M, "down")],
        inflow_phases(first.result, "cut", "from_upper", SLOPE, {"down": NormalDepth(SLOPE)}),
        output_interval_s=BASIN_OUTPUT_S,
        options=options,
    )
    passed = float(first.result.boundary_volumes_m3["cut"][-1, 0])
    received = float(second.result.boundary_volumes_m3["from_upper"][-1, 1])
    x_lower, h_lower = _profile(second)
    x_whole, h_whole = _profile(reference)
    h_shared = h_whole[np.searchsorted(x_whole, x_lower - 1e-6)]
    wet = h_shared > WET_DEPTH_M
    out_whole = float(reference.result.boundary_volumes_m3["down"][-1, 0])
    out_lower = float(second.result.boundary_volumes_m3["down"][-1, 0])
    row: dict[str, Any] = {
        "case": "basins",
        "volume_passed_m3": passed,
        "volume_received_m3": received,
        "passed_error_rel": abs(received / passed - 1.0),
        "depth_difference_rel": float((np.abs(h_lower - h_shared)[wet] / h_shared[wet]).max()),
        "outflow_difference_rel": abs(out_lower / out_whole - 1.0),
        "upper_balance_rel": _balance(first)["balance_rel"],
        **_balance(second),
        **_health(reference, first, second),
    }
    return [row]


CASES: dict[str, Callable[[Path, RunOptions], list[dict[str, Any]]]] = {
    "uniform": case_uniform,
    "ritter": case_ritter,
    "stoker": case_stoker,
    "lake": case_lake,
    "backwater": case_backwater,
    "basins": case_basins,
}


def row_checks(
    row: Mapping[str, Any],
    *,
    scheme: str = "fv1_heun",
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one row, from its numbers. No solver.

    ``row["case"]`` is the row's name as a case function returns it (``uniform-400``);
    the run a check belongs to is that name with the scheme's suffix.
    """
    name = str(row["case"])
    run = name + order_suffix(scheme)
    explained = EXPLAINED_MUSCL if scheme == "muscl_heun" else {}
    plan = "the limit of effort 29, written with the case"

    def limit(key: str, text: str, high: float, basis: str, unit: str = "") -> CheckItem:
        return check_limit(
            f"{run}/{key}", text, float(row[key]), high, basis=basis, run=run, unit=unit,
            explained=explained.get((name, key)),
        )  # fmt: skip

    def shown(key: str, text: str, reason: str) -> CheckItem:
        return context(f"{run}/{key}", text, float(row[key]), reason=reason, run=run)

    items = health_checks(
        run,
        finite=bool(row["finite"]),
        min_depth_m=float(row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(row["balance_rel"]),
        volume_limit=GATE_BALANCE,
        volume_basis="1e-7 of the volume moved, fixed in the plan of effort 29: the volume "
        "through each open stretch is measured independently of the cells",
    )
    items.append(
        check_limit(
            f"{run}/health/clamp_rel",
            "water removed by the positivity clamp, over the volume moved",
            float(row["clamp_rel"]),
            GATE_CLAMP,
            basis="1e-9 of the volume moved (rounding): the plan of effort 29 asserts that "
            "nothing is clamped, since clamped water breaks the balance by its amount",
            run=run,
            kind="health",
        )
    )
    if name == "basins":
        items.append(
            check_limit(
                f"{run}/health/upper_volume_balance",
                "volume balance error of the upstream basin",
                float(row["upper_balance_rel"]),
                GATE_BALANCE,
                basis="1e-7 of the volume moved, as for every run of this suite",
                run=run,
                kind="health",
            )
        )

    steady = (
        "discharge leaving over the last output window against the inflow, relative",
        GATE_STEADY_DISCHARGE,
        "0.1 %: a steady state passes on what enters; " + plan,
    )
    if name.startswith("uniform-"):
        items += [
            limit(
                "depth_error_rel",
                "mid-channel depth against the Manning normal depth, relative",
                GATE_UNIFORM_DEPTH,
                "1 %, " + plan + "; the first-order error is 1.95, 0.85, 0.38 and 0.17 % "
                "on 100 to 800 cells",
            ),
            limit("discharge_error_rel", *steady),
            limit(
                "inflow_error_rel",
                "volume that entered against the discharge asked for, relative",
                GATE_BALANCE,
                "1e-7: an imposed discharge enters in full",
            ),
        ]
        if "order" in row:
            text = "order of the depth error from 200 to 400 cells"
            if float(row["coarse_depth_error_rel"]) >= UNIFORM_ORDER_FLOOR:
                items.append(
                    check_range(
                        f"{run}/order",
                        text,
                        float(row["order"]),
                        GATE_UNIFORM_ORDER,
                        None,
                        basis="at least 0.9 where a first-order scheme gives 1; " + plan,
                        run=run,
                        explained=explained.get((name, "order")),
                    )
                )
            else:
                items.append(shown("order", text, ORDER_FLOOR_REASON))
    elif name == "ritter":
        items += [
            limit(
                "difference_from_long_m",
                "largest depth difference from the uncut channel over the shared part",
                GATE_RITTER_MATCH,
                "1 mm: free outflow of a supercritical flow must match the longer channel "
                "cell by cell; " + plan,
                "m",
            ),
            check_range(
                f"{run}/wall_difference_m",
                "the same difference with the cut closed by a wall (control)",
                float(row["wall_difference_m"]),
                GATE_RITTER_CONTROL,
                None,
                basis="at least 0.1 m: were a wall to match the uncut channel too, the "
                "comparison above would show nothing; " + plan,
                run=run,
                unit="m",
            ),
            shown(
                "l1_error_rel",
                "depth L1 error against the exact Ritter profile, relative",
                RITTER_L1_REASON,
            ),
        ]
    elif name.startswith("stoker-"):
        text = "largest depth difference from the uncut channel, over the bore's height"
        if name == "stoker-free":
            items.append(
                limit(
                    "reflection_rel",
                    text,
                    GATE_STOKER_FREE,
                    "5 % of the bore's height, " + plan + " and set at first order",
                )
            )
        else:
            items.append(shown("reflection_rel", text, REFLECTION_REASON))
    elif name == "lake":
        items += [
            limit(
                "level_error_m",
                "largest departure of the water level from the still level",
                GATE_LAKE_LEVEL_M,
                "0.1 mm: still water held by its own level does not move, to rounding; " + plan,
                "m",
            ),
            limit(
                "speed_max_ms",
                "largest speed",
                GATE_LAKE_SPEED_MS,
                "1 mm/s: still water held by its own level does not move, to rounding; " + plan,
                "m/s",
            ),
        ]
    elif name.startswith("backwater-"):
        items += [
            limit(
                "profile_error_rel",
                "largest depth difference from the integrated gradually varied profile, "
                "end cells excluded, relative",
                GATE_BACKWATER,
                "1.5 %, " + plan + ": set 13 % above the 600-cell value of that effort's "
                "first-order sweep (2.68, 1.32 and 0.63 % on 300, 600 and 1200 cells), not "
                "taken from a reference (effort 63)",
            ),
            limit("discharge_error_rel", *steady),
            shown(
                "end_error_rel",
                "depth in the outlet cell against the profile, relative",
                END_CELL_REASON,
            ),
        ]
    elif name == "basins":
        whole = "the channel run whole"
        items += [
            limit(
                "passed_error_rel",
                "volume received by the lower basin against the volume the upper one passed",
                GATE_BASIN_VOLUME,
                "1e-6: the volume must pass exactly; " + plan,
            ),
            limit(
                "depth_difference_rel",
                f"largest depth difference of the lower basin from {whole}, relative",
                GATE_BASIN_DEPTH,
                "1 %, " + plan + ": the exchange holds the discharge over each 60 s output "
                "window, which sets the error at the cut (2.4 % at 300 s, 0.7 % at 60 s)",
            ),
            limit(
                "outflow_difference_rel",
                f"volume leaving the far end against {whole}, relative",
                GATE_BASIN_OUTFLOW,
                "2 %, " + plan,
            ),
        ]
    else:
        raise ValueError(f"no checks are defined for the row {name!r}")
    return items


def _metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` without their wall time, the one figure repeat runs may differ in."""
    return [{k: v for k, v in row.items() if k != "wall_s"} for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Open boundaries against analytical solutions")
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    parser.add_argument("--cfl", type=float, default=None, help="CFL number")
    add_scheme_argument(parser)
    add_schemes_argument(parser)
    add_flux_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/open-boundary"))
    parser.add_argument("--repeats", type=int, default=2, help=">=2 enables determinism checks")
    parser.add_argument("--warmup", type=int, default=0, help="Runs of the lake case to discard")
    args = parser.parse_args()
    try:
        schemes = parse_schemes(args.schemes or args.scheme)
    except ValueError as exc:
        print(exc)
        return 2

    work_dir = args.output_dir / "meshes"
    for _ in range(args.warmup):
        case_lake(work_dir, RunOptions(args.cfl, schemes[0], args.flux))

    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    runs = [(name, scheme) for scheme in schemes for name in args.case or list(CASES)]
    for name, scheme in runs:
        options = RunOptions(args.cfl, scheme, args.flux)
        repeats = [CASES[name](work_dir, options) for _ in range(max(1, args.repeats))]
        deterministic = all(_metrics(rows) == _metrics(repeats[0]) for rows in repeats)
        for row, *others in zip(*repeats, strict=True):
            items += row_checks(
                row,
                scheme=scheme,
                repeats=len(repeats),
                repeats_identical=deterministic if len(repeats) > 1 else None,
            )
            row["case"] += order_suffix(scheme)
            row["scheme"] = scheme
            row["backend"] = "gpu_resident_batch"
            correctness.append(row)
            performance.append(
                {
                    "case": row["case"],
                    "backend": "gpu_resident_batch",
                    "repeats": len(repeats),
                    "median_wall_s": statistics.median(
                        r.get("wall_s", 0.0) for r in (row, *others)
                    ),
                    "steps_total": row.get("steps", 0),
                }
            )
    checks = checks_summary(BENCHMARK, items)
    summary = {
        "passed": checks["passed"],
        "gates": {
            "balance_rel_max": GATE_BALANCE,
            "clamp_rel_max": GATE_CLAMP,
            "uniform_depth_error_rel_max": GATE_UNIFORM_DEPTH,
            "uniform_order_min": GATE_UNIFORM_ORDER,
            "uniform_order_error_floor": UNIFORM_ORDER_FLOOR,
            "steady_discharge_error_rel_max": GATE_STEADY_DISCHARGE,
            "ritter_difference_m_max": GATE_RITTER_MATCH,
            "stoker_free_reflection_rel_max": GATE_STOKER_FREE,
            "lake_level_error_m_max": GATE_LAKE_LEVEL_M,
            "lake_speed_ms_max": GATE_LAKE_SPEED_MS,
            "backwater_profile_error_rel_max": GATE_BACKWATER,
            "basin_passed_error_rel_max": GATE_BASIN_VOLUME,
            "basin_depth_difference_rel_max": GATE_BASIN_DEPTH,
            "basin_outflow_difference_rel_max": GATE_BASIN_OUTFLOW,
        },
        "correctness": correctness,
        "performance": performance,
        "checks": checks,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(correctness, indent=2))
    print("\n".join(format_checks(checks)))
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
