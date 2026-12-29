"""SWASHES analytic benchmarks (Delestre et al. 2013, doi:10.1002/fld.3741).

The reference is the SWASHES program itself (``swashes`` extra, a prebuilt
binary), asked for the solution at exactly this mesh's cell centres, so the
comparison is cell by cell with no interpolation. Each case reproduces the
SWASHES setup: bed, initial state, boundaries and Manning coefficient.

Steady cases (bumps, MacDonald) start from the SWASHES initial condition and
run until the flow settles; they are checked on depth and discharge error and on
mass balance against the open-boundary flux and the rain. The MacDonald
channels with rain (SWASHES domain 4) rain on every cell at the rate that
carries the unit discharge from its inflow to its outflow value. Thacker's oscillations are
periodic: SWASHES reports them after a whole number of periods, so that same
state is both the initial condition and the reference. Lake at rest is checked
on staying at rest.

Checks (``case_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every case: finite, no negative depth, the mass balance, no source volume where the case
has no rain, identical repeats when more than one run was made on the resident backend;
against SWASHES the depth error and, where the reference has a discharge, the discharge
error. Context, with the reason at the declaration: the largest depth difference, and the
discharge left in the two Thacker cases. One check fails for a recorded reason and
carries its explanation (``EXPLAINED``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from inundation.bench.common import (
    CheckItem,
    Explanation,
    NotChecked,
    add_flux_argument,
    add_scheme_argument,
    build_channel_mesh,
    check_limit,
    check_range,
    checks_summary,
    context,
    format_checks,
    health_checks,
    l1_relative_error,
    order_suffix,
    write_mesh_parquet,
)
from inundation.workflow import (
    FreeOutflow,
    Inflow,
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    Wall,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from inundation.workflow import BoundaryCondition, WorkflowResult

# "inflow": discharge per unit width into the mesh [m^2/s]; "depth": water depth
# beyond the edge over the boundary cell's bed [m]; "free": zero-gradient outflow
# for a supercritical outlet (value unused).
BcKind = Literal["inflow", "depth", "free"]
# Inflow splits its discharge by Manning conveyance; every case's inflow section
# is level, so any positive slope gives the same uniform split.
INFLOW_ENERGY_SLOPE = 1e-3

# SWASHES output columns.
COLS_1D = {"x": 0, "h": 1, "u": 2, "z": 3, "q": 4}
COLS_2D = {"x": 0, "y": 1, "h": 2, "u": 3, "v": 4, "z": 6}


@dataclass(frozen=True)
class Case:
    """One SWASHES solution reproduced on a regular quad channel."""

    name: str
    swashes: tuple[int, int, int, int]  # dimension type domain choice
    length_m: float
    nx: int
    ny: int  # 1D: cells across the (inert) channel width; 2D: SWASHES cells in y
    manning_n: float
    t_end_s: float  # steady cases; periodic cases run `periods` periods instead
    west: tuple[BcKind, float] | None = None  # None = reflective wall
    east: tuple[BcKind, float] | None = None
    eta0_m: float | None = None  # initial free surface at rest; None = periodic case
    periods: int = 0  # periodic cases: whole periods to run
    gates: tuple[float, float, float] = (0.0, 0.0, 0.0)  # depth L1, q max rel, mass
    rain_m_per_s: float = 0.0  # on every cell for the whole run

    @property
    def periodic(self) -> bool:
        """Thacker: the reported state is the initial state a whole number of periods on."""
        return self.eta0_m is None

    @property
    def at_rest(self) -> bool:
        """A closed basin started at rest: the lake, whose exact discharge is zero."""
        return not self.periodic and self.west is None and self.east is None

    @property
    def two_d(self) -> bool:
        """SWASHES dimension 2: the reference is a full 2D field."""
        return self.swashes[0] == 2

    @property
    def width_m(self) -> float:
        """Square domain in 2D; one cell size per row across a 1D channel."""
        return self.length_m if self.two_d else self.ny * self.length_m / self.nx


# Gates: measured on MoltenVK (docs/implementation/31-swashes/results.md) with
# about 2-3x headroom, on both backends. Mass is relative to throughput (see
# score): ~1e5 float32 steps leave 0.4-2e-4 of it in the steady cases. Steady
# frictionless bumps take a few hundred seconds to shed the start-up waves.
CASES: tuple[Case, ...] = (
    Case(
        "bump_subcritical",
        (1, 1, 1, 1),
        25.0,
        200,
        2,
        1e-4,
        300.0,
        ("inflow", 4.42),
        ("depth", 2.0),
        eta0_m=2.0,
        gates=(2e-3, 2e-3, 5e-4),
    ),
    Case(
        "bump_transcritical",
        (1, 1, 1, 2),
        25.0,
        200,
        2,
        1e-4,
        300.0,
        ("inflow", 1.53),
        # SWASHES: h_out = 0.66 "while subcritical"; the depth edge lets go once
        # the outflow turns supercritical.
        ("depth", 0.66),
        eta0_m=0.66,
        gates=(1e-2, 2e-3, 5e-4),
    ),
    Case(
        "bump_shock",
        (1, 1, 1, 3),
        25.0,
        200,
        2,
        1e-4,
        600.0,
        ("inflow", 0.18),
        ("depth", 0.33),
        eta0_m=0.33,
        gates=(1.5e-2, 1e-2, 5e-4),
    ),
    Case(
        "lake_emerged_bump",
        (1, 1, 1, 5),
        25.0,
        200,
        2,
        1e-4,
        100.0,
        eta0_m=0.1,
        gates=(1e-5, 1e-5, 1e-5),  # q gate: max |hu| [m^2/s], must stay at rest
    ),
    Case(
        "macdonald_long_subcritical",
        (1, 2, 1, 2),
        1000.0,
        200,
        2,
        0.033,
        6000.0,
        ("inflow", 2.0),
        ("depth", 0.748324),
        eta0_m=-1e9,  # SWASHES starts dry
        gates=(1.5e-2, 1.5e-2, 5e-4),
    ),
    Case(
        "macdonald_short_shock",
        (1, 2, 2, 2),
        100.0,
        200,
        2,
        0.0328,
        1500.0,
        ("inflow", 2.0),
        ("depth", 2.87871),
        eta0_m=2.87871,
        gates=(1e-2, 1e-2, 5e-4),
    ),
    # Rain (docs/implementation/56-rain-analytical): 1e-3 m/s carries the unit
    # discharge from 1 to 2 (subcritical) and 2.5 to 3.5 m^2/s (supercritical)
    # over 1000 m. Gates fixed before the first run, copied from
    # macdonald_long_subcritical, the same channel length, resolution and run.
    Case(
        "macdonald_rain_subcritical",
        (1, 2, 4, 2),
        1000.0,
        200,
        2,
        0.033,
        6000.0,
        # SWASHES imposes 0.748324 m at both ends; with q = 1 m^2/s entering,
        # the inlet depth follows from the channel, as in its first iteration.
        ("inflow", 1.0),
        ("depth", 0.748324),
        eta0_m=-1e9,  # SWASHES starts dry
        gates=(1.5e-2, 1.5e-2, 5e-4),
        rain_m_per_s=1e-3,
    ),
    Case(
        "macdonald_rain_supercritical",
        (1, 2, 4, 4),
        1000.0,
        200,
        2,
        0.04,
        6000.0,
        # SWASHES imposes both q = 2.5 m^2/s and h = 0.741514 m at a supercritical
        # inlet; Inflow imposes the discharge only (its depth comes from the
        # interior characteristic), so the inlet stands at 0.96 m and the
        # supercritical profile keeps that offset downstream: depth L1 6.7e-2
        # against its 1.5e-2 gate, and 4.7e-2 for the same channel without rain
        # (SWASHES 1 2 1 4). The depth check fails with that explanation
        # (EXPLAINED) until an inflow can impose a depth.
        ("inflow", 2.5),
        ("free", 0.0),
        eta0_m=-1e9,
        gates=(1.5e-2, 1.5e-2, 5e-4),
        rain_m_per_s=1e-3,
    ),
    Case("thacker_1d", (1, 4, 1, 1), 4.0, 400, 2, 1e-4, 0.0, periods=1, gates=(7e-2, 0.0, 1e-5)),
    Case(
        "thacker_2d_planar",
        (2, 1, 1, 2),
        4.0,
        100,
        100,
        1e-4,
        0.0,
        periods=1,
        # One period on a 100^2 grid: first-order smearing of the moving
        # shoreline; halves per doubling of resolution (results.md).
        gates=(3.5e-1, 0.0, 1e-5),
    ),
)
CASE_NAMES = tuple(c.name for c in CASES)

SWASHES_TIME_PREFIX = "# Time value:"
# SWASHES reports Thacker after a whole number of periods: 5 in 1D, 3 in 2D.
SWASHES_PERIODS = {1: 5, 2: 3}

SOLVER_IMPLS = ("baseline", "gpu_resident_batch")
DEFAULT_SOLVER_IMPLS = ("gpu_resident_batch",)

BENCHMARK = "swashes"
EFFORT_31 = (
    "the limit of effort 31, set at about 2 to 3 times the value measured then; it is "
    "not taken from a reference"
)
EFFORT_56 = (
    "the limit of macdonald_long_subcritical (the same channel length, resolution and "
    "run), copied before the first run of this case (effort 56)"
)
DEPTH_MAX_REASON = (
    "the largest single depth difference from SWASHES; no limit was set for it. It is set "
    "by the one smeared cell at a shock or at the shoreline (effort 31, findings), and the "
    "L1 error of the same profile is the check"
)
THACKER_Q_REASON = (
    "SWASHES reports Thacker's solution after a whole number of periods, where the flow "
    "turns and the exact discharge is zero everywhere: a relative error has no scale, and "
    "no document gives a limit for the discharge left. Until effort 72 this error was set "
    "to 0 and compared with a limit of 0, which could not fail"
)
BASELINE_REPEATS_REASON = (
    "the baseline backend sums fluxes with float atomics in no fixed order; only "
    "gpu_resident_batch promises identical repeats"
)

# The checks that fail for a recorded reason, by (case, check, scheme).
EXPLAINED: dict[tuple[str, str, str], Explanation] = {
    ("macdonald_rain_supercritical", "depth_l1_rel", "fv1_heun"): Explanation(
        what="The depth of the supercritical channel with rain is 6.7 % off SWASHES, "
        "against a limit of 1.5 %; the discharge and the mass balance are inside theirs.",
        why="SWASHES imposes both the discharge (2.5 m2/s) and the depth (0.7415 m) at the "
        "supercritical inlet. The solver's inflow imposes the discharge only and takes "
        "the depth from the interior, so the inlet cell stands at 0.958 m and the "
        "supercritical profile carries that offset downstream. The same channel without "
        "rain misses the same way (4.7 %).",
        documented_in="docs/implementation/56-rain-analytical/results.md",
        value_when_written=0.06727,
        written_on="2026-12-28",
        tolerance=0.001,
    ),
}


def swashes_executable() -> Path:
    """The prebuilt binary shipped by the ``swashes`` extra (as its wrapper finds it)."""
    try:
        files = importlib.metadata.files("swashes") or []
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            'SWASHES is required: uv pip install -e ".[swashes]" (or uv sync --all-extras)'
        ) from exc
    for f in files:
        if str(f).startswith("swashes/data/bin/swashes"):
            return Path(str(f.locate())).resolve(strict=True)
    raise RuntimeError("the swashes package ships no swashes/data/bin/swashes binary")


def swashes_output(args: tuple[int, ...]) -> str:
    """Raw stdout of ``swashes *args``."""
    exe = swashes_executable()
    out = subprocess.run(  # noqa: S603 - fixed binary, integer arguments
        [str(exe), *map(str, args)], capture_output=True, text=True, check=True
    )
    if "USE:" in out.stdout:
        raise ValueError(f"swashes rejected arguments {args}")
    return out.stdout


def parse_swashes(text: str) -> tuple[NDArray[np.float64], float | None]:
    """Numeric rows of a SWASHES output, and its ``Time value`` if it has one."""
    rows: list[list[float]] = []
    t: float | None = None
    for line in text.splitlines():
        if line.startswith(SWASHES_TIME_PREFIX):
            t = float(line[len(SWASHES_TIME_PREFIX) :].split()[0])
        elif line.strip() and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    return np.array(rows, dtype=np.float64), t


@dataclass(frozen=True)
class Reference:
    """SWASHES fields in mesh (row-major, x fastest) cell order."""

    x: NDArray[np.float64]
    h: NDArray[np.float64]
    hu: NDArray[np.float64]
    hv: NDArray[np.float64]
    z: NDArray[np.float64]
    t_s: float | None


def reference(case: Case) -> Reference:
    """SWASHES solution at this case's cell centres, laid out like ``build_channel_mesh``."""
    if case.two_d:
        rows, t = parse_swashes(swashes_output((*case.swashes, case.nx, case.ny)))
        # SWASHES loops x outer, y inner; the mesh is y outer, x inner.
        grid = rows.reshape(case.nx, case.ny, -1).transpose(1, 0, 2).reshape(-1, rows.shape[1])
        c = COLS_2D
        h = grid[:, c["h"]]
        return Reference(
            grid[:, c["x"]], h, h * grid[:, c["u"]], h * grid[:, c["v"]], grid[:, c["z"]], t
        )
    rows, t = parse_swashes(swashes_output((*case.swashes, case.nx)))
    c = COLS_1D

    def tile(col: str) -> NDArray[np.float64]:  # same profile on every row
        return np.tile(rows[:, c[col]], case.ny)

    h = tile("h")
    return Reference(tile("x"), h, h * tile("u"), np.zeros_like(h), tile("z"), t)


def run_case(
    case: Case,
    solver_impl: str,
    workdir: Path,
    cfl: float | None = None,
    scheme: str = "fv1_heun",
    flux: str = "hllc",
) -> dict[str, float | bool | str | None]:
    """Run one case on one backend and score it against SWASHES."""
    ref = reference(case)
    if case.eta0_m is not None:  # steady: start at rest at the SWASHES free surface
        t_end = case.t_end_s
        h0 = np.maximum(case.eta0_m - ref.z, 0.0)
        hu0 = np.zeros_like(h0)
        hv0 = np.zeros_like(h0)
    else:  # periodic: the reported state is also the state at t = 0, T, 2T, ...
        if ref.t_s is None:
            raise RuntimeError(f"{case.name}: SWASHES gave no output time")
        t_end = ref.t_s * case.periods / SWASHES_PERIODS[case.swashes[0]]
        h0, hu0, hv0 = ref.h, ref.hu, ref.hv

    verts, quads = build_channel_mesh(case.nx, case.ny, case.length_m, case.width_m)
    mesh = workdir / f"{case.name}.parquet"
    write_mesh_parquet(mesh, verts, quads, ref.z.astype(np.float32))
    dx = case.length_m / case.nx
    edges = {"west": 0.0, "east": case.length_m}
    specs = {"west": case.west, "east": case.east}
    open_sides = [side for side, spec in specs.items() if spec is not None]
    boundaries = [
        OpenBoundary(side, [(edges[side], 0.0), (edges[side], case.width_m)], 0.25 * dx)
        for side in open_sides
    ]
    # Bed under each end: the reference profile's first and last cells.
    beds = {"west": float(ref.z[0]), "east": float(ref.z[case.nx - 1])}

    def condition(side: str) -> BoundaryCondition:
        spec = specs[side]
        if spec is None:
            return Wall()
        kind, value = spec
        if kind == "inflow":
            return Inflow(value * case.width_m, INFLOW_ENERGY_SLOPE)
        if kind == "free":
            return FreeOutflow()
        return Stage(beds[side] + value)

    wf = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh),
            # A synthetic mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=case.manning_n,
            output_interval_s=t_end / 10.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            solver_impl=solver_impl,  # pyright: ignore[reportArgumentType]
            cfl=cfl,
            scheme=scheme,
            flux=flux,
            initial_state_source={
                "h": h0.astype(np.float32),
                "hu": hu0.astype(np.float32),
                "hv": hv0.astype(np.float32),
            },
            initial_state_order="original",
            open_boundaries=boundaries,
        )
    )
    wf.prepare()
    if wf.perm is None:
        raise RuntimeError("prepare() did not set perm")
    t0 = time.perf_counter()
    phase = SimulationPhase(
        t_end,
        [],
        {side: condition(side) for side in open_sides},
        rain_m_per_s=case.rain_m_per_s,
    )
    result = wf.run([phase])
    wall = time.perf_counter() - t0
    return score(case, ref, result, wf.perm, wall, solver_impl)


def score(
    case: Case,
    ref: Reference,
    result: WorkflowResult,
    perm: NDArray[np.int32],
    wall_s: float,
    solver_impl: str,
) -> dict[str, float | bool | str | None]:
    """Depth, discharge, steadiness and mass metrics in mesh order; gate them."""

    def original(a: NDArray[np.float32]) -> NDArray[np.float64]:
        out = np.empty(a.shape[0], dtype=np.float64)
        out[perm] = a  # perm[solver_index] = original_index
        return out

    h = original(result.h_final)
    hu = original(np.asarray(result.hu_final))
    hv = np.zeros_like(hu) if result.hv_final is None else original(result.hv_final)
    area = (case.length_m / case.nx) * (case.width_m / case.ny)
    v0 = float((ref.h if case.eta0_m is None else np.maximum(case.eta0_m - ref.z, 0.0)).sum())
    v0 *= area
    # (out, in) through each stretch since the start of the run.
    net_out = sum(float(v[-1, 0] - v[-1, 1]) for v in result.boundary_volumes_m3.values())
    rain = result.volume_injected_m3
    balance = result.volume_final_m3 - v0 - rain + net_out
    # Relative to all the water the run held or moved: a steady case passes its
    # stored volume through many times, and the boundary volume is what is
    # being balanced (float32 state rounding scales with it).
    inflow = sum(float(v[-1, 1]) for v in result.boundary_volumes_m3.values()) + rain
    mass_err = abs(balance) / max(v0, result.volume_final_m3, inflow)
    depth_l1 = l1_relative_error(h, ref.h)
    q_err: float | None
    q_left: float | None = None
    if case.periodic:
        # Thacker: reported where the flow turns (u = 0), so there is no discharge
        # scale and no relative error; the discharge left is shown as context.
        q_err = None
        q_left = float(np.hypot(hu, hv).max())
    elif case.at_rest:  # lake at rest: absolute momentum
        q_err = float(np.abs(hu).max())
    else:  # L1, like depth: a max is set by the one smeared shock cell
        q_err = l1_relative_error(hu, ref.hu)
    # Change over the last output interval: how far from steady the run ended.
    snaps = result.snapshots
    settle = float(np.abs(snaps[-1] - snaps[-2]).max()) if len(snaps) > 1 else float("nan")
    return {
        "case": case.name,
        "solver_impl": solver_impl,
        "steps": result.steps_total,
        "wall_s": wall_s,
        "depth_l1_rel": depth_l1,
        "depth_max_abs_m": float(np.abs(h - ref.h).max()),
        "q_l1_rel": q_err,
        "mass_err_rel": mass_err,
        "settle_m": settle,
        "q_left_max_m2s": q_left,
        "volume_injected_m3": float(rain),
        "finite": bool(np.isfinite(h).all()),
        "min_depth_m": float(h.min()),
    }


def run_label(case: Case, solver_impl: str, scheme: str) -> str:
    """The run a check belongs to: the case, then the scheme and backend when not the defaults."""
    label = case.name + order_suffix(scheme)
    return label if solver_impl == DEFAULT_SOLVER_IMPLS[0] else f"{label}-{solver_impl}"


def case_checks(
    case: Case,
    row: Mapping[str, Any],
    *,
    scheme: str = "fv1_heun",
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one case, from ``score``'s row. No solver."""
    impl = str(row["solver_impl"])
    run = run_label(case, impl, scheme)
    g_depth, g_q, g_mass = case.gates
    resident = impl == "gpu_resident_batch"
    if case.periodic or case.at_rest:
        mass_basis = f"{g_mass:g} of the volume held: the basin is closed; " + EFFORT_31
    else:
        mass_basis = (
            f"{g_mass:g} of the volume passed through: about 1e5 float32 steps leave 0.4 to "
            "2e-4 of it on the baseline backend, and the resident backend 5e-8 (effort 31)"
        )
    items: list[CheckItem] = [
        item
        for item in health_checks(
            run,
            finite=bool(row["finite"]),
            min_depth_m=float(row["min_depth_m"]),
            repeats=repeats if resident else 1,
            repeats_identical=repeats_identical if resident else None,
            volume_error=float(row["mass_err_rel"]),
            volume_limit=g_mass,
            volume_basis=mass_basis,
        )
        if resident or repeats < 2 or not item.id.endswith("/health/repeats")
    ]
    if not resident and repeats >= 2:
        items.append(
            NotChecked(
                f"{run}/health/repeats", "repeat runs identical", BASELINE_REPEATS_REASON, run
            )
        )
    if case.rain_m_per_s == 0.0:
        items.append(
            check_range(
                f"{run}/health/volume_injected_m3",
                "volume added by sources",
                float(row["volume_injected_m3"]),
                0.0,
                0.0,
                basis="the case has no rain and no source, so nothing may be injected",
                run=run,
                unit="m3",
                kind="health",
            )
        )

    def explained(check: str) -> Explanation | None:
        return EXPLAINED.get((case.name, check, scheme))

    if case.at_rest:
        depth_basis = f"{g_depth:g}: still water stays at rest, to rounding"
    elif case.rain_m_per_s > 0.0:
        depth_basis = f"{g_depth:g}, " + EFFORT_56
    elif case.two_d:
        depth_basis = (
            f"{g_depth:g} at 100 by 100 cells, " + EFFORT_31 + ". The error is the "
            "first-order smearing of the moving shoreline: 0.43, 0.24 and 0.13 at 50, 100 "
            "and 200 cells a side"
        )
    else:
        depth_basis = f"{g_depth:g}, " + EFFORT_31
    items.append(
        check_limit(
            f"{run}/depth_l1_rel",
            "depth L1 error against SWASHES at the cell centres, relative",
            float(row["depth_l1_rel"]),
            g_depth,
            basis=depth_basis,
            run=run,
            explained=explained("depth_l1_rel"),
        )
    )
    items.append(
        context(
            f"{run}/depth_max_abs_m",
            "largest depth difference from SWASHES",
            float(row["depth_max_abs_m"]),
            reason=DEPTH_MAX_REASON,
            run=run,
            unit="m",
        )
    )
    if case.periodic:
        left = row["q_left_max_m2s"]
        items.append(
            context(
                f"{run}/q_left_max_m2s",
                "largest discharge per unit width left where the exact one is zero",
                float("nan") if left is None else float(left),
                reason=THACKER_Q_REASON,
                run=run,
                unit="m2/s",
                reference=0.0,
                reference_name="SWASHES",
            )
        )
    elif case.at_rest:
        items.append(
            check_limit(
                f"{run}/q_max_abs_m2s",
                "largest discharge per unit width",
                float(row["q_l1_rel"]),
                g_q,
                basis=f"{g_q:g} m2/s: still water stays at rest, to rounding",
                run=run,
                unit="m2/s",
                explained=explained("q_max_abs_m2s"),
            )
        )
    else:
        q_basis = f"{g_q:g}, " + (EFFORT_56 if case.rain_m_per_s > 0.0 else EFFORT_31)
        items.append(
            check_limit(
                f"{run}/q_l1_rel",
                "discharge L1 error against SWASHES at the cell centres, relative",
                float(row["q_l1_rel"]),
                g_q,
                basis=q_basis,
                run=run,
                explained=explained("q_l1_rel"),
            )
        )
    return items


def main() -> None:
    """CLI entry point; exits non-zero when any check fails."""
    parser = argparse.ArgumentParser(description="SWASHES analytic benchmarks")
    parser.add_argument("--cases", default=",".join(CASE_NAMES), help=f"CSV of {CASE_NAMES}")
    parser.add_argument("--backends", default=",".join(DEFAULT_SOLVER_IMPLS))
    parser.add_argument("--output-dir", help="write summary.json here (bench report)")
    parser.add_argument("--cfl", type=float, default=None, help="CFL number")
    add_scheme_argument(parser)
    add_flux_argument(parser)
    parser.add_argument(
        "--repeats", type=int, default=1, help=">=2 checks gpu_resident_batch repeats match"
    )
    parser.add_argument("--warmup", type=int, default=0, help="Runs of the first case to discard")
    args = parser.parse_args()
    names = args.cases.split(",")
    unknown = sorted(set(names) - set(CASE_NAMES))
    if unknown:
        parser.error(f"unknown cases: {unknown}")
    impls = args.backends.split(",")
    bad = sorted(set(impls) - set(SOLVER_IMPLS))
    if bad:
        parser.error(f"unsupported backends: {bad}")
    rows: list[dict[str, float | bool | str | None]] = []
    items: list[CheckItem] = []
    cases = [c for c in CASES if c.name in names]
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(args.warmup):
            run_case(cases[0], impls[0], Path(tmp), args.cfl, args.scheme, args.flux)
        for case in cases:
            for impl in impls:
                runs = [
                    run_case(case, impl, Path(tmp), args.cfl, args.scheme, args.flux)
                    for _ in range(max(1, args.repeats))
                ]
                row = runs[0]
                # Baseline sums fluxes with float atomics, so only the resident
                # backend promises bit-identical repeats.
                identical: bool | None = None
                if impl == "gpu_resident_batch" and len(runs) > 1:
                    metrics = [{k: v for k, v in r.items() if k != "wall_s"} for r in runs]
                    identical = all(m == metrics[0] for m in metrics)
                    row["deterministic"] = identical
                items += case_checks(
                    case, row, scheme=args.scheme, repeats=len(runs), repeats_identical=identical
                )
                print(
                    " ".join(
                        f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()
                    ),
                    flush=True,
                )
                rows.append(row)
    checks = checks_summary(BENCHMARK, items)
    print("\n".join(format_checks(checks)))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        gates = {
            f"{c.name}:{metric}": limit
            for c in CASES
            if c.name in names
            for metric, limit in zip(
                ("depth_l1_rel", "q_l1_rel", "mass_err_rel"), c.gates, strict=True
            )
            if not (metric == "q_l1_rel" and c.periodic)
        }
        summary = {
            "passed": checks["passed"],
            "gates": gates,
            "correctness": rows,
            "checks": checks,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    sys.exit(0 if checks["passed"] else 1)


if __name__ == "__main__":
    main()
