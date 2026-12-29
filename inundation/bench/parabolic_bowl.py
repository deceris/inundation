"""Thacker's planar surface in a parabolic bowl: repeated wetting and drying.

A flat water surface tilts and rotates in a frictionless paraboloid, so the
shoreline wets and dries every period, and the exact solution is known at every
time (Thacker 1981, J. Fluid Mech. 107). The velocity is uniform over the wet
region, which is what makes the case sensitive to momentum in cells at the
shoreline: the front fixes of effort 24 can only show up on a case like this.

Checks (``bowl_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md):
finite, no negative depth, volume conserved, nothing clamped, identical repeats when
more than one run was made; against the exact solution the mean depth error at nx 200
and the speed in thin films. The final-time depth and speed errors and the share of
wrongly wet cells are context: the exact solution gives them, no document gives a limit.

Run::

    .venv/bin/python -m inundation.bench.parabolic_bowl --nx 200 --periods 3
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from inundation.bench.common import (
    CheckItem,
    add_flux_argument,
    add_scheme_argument,
    check_limit,
    check_range,
    checks_summary,
    context,
    format_checks,
    health_checks,
)
from inundation.tuning import CFL_DEFAULT, GRAVITY_G, scheme_solver_args

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

BOWL_RADIUS_M = 1.0
CENTRE_DEPTH_M = 0.1
SWING_M = 0.5
DOMAIN_M = 4.0
MANNING_FLOOR = 1e-4
DRY_TOL = 1e-4
WET_THRESHOLD_M = 1e-3
FILM_DEPTH_M = 1e-3
GATE_NX = 200
GATE_DEPTH_L1 = 0.18
GATE_FILM_SPEED_MS = 1.0
GATE_VOLUME_DRIFT = 1e-7
BENCHMARK = "parabolic_bowl"
NO_LIMIT_REASON = (
    "the exact solution gives this error, but no document gives a limit for it. The error "
    "grows steadily over the three periods as the first-order scheme damps the sloshing "
    "mode (effort 63, section 5), so the final-time value is the mean depth error the "
    "check judges, at its largest"
)
OFF_GRID_REASON = f"the limit of the mean depth error is fixed at nx {GATE_NX} only"


def omega() -> float:
    """Angular frequency of the sloshing mode [rad/s]."""
    return math.sqrt(2.0 * GRAVITY_G * CENTRE_DEPTH_M) / BOWL_RADIUS_M


def period_s() -> float:
    return 2.0 * math.pi / omega()


def bed(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    return -CENTRE_DEPTH_M * (1.0 - (x * x + y * y) / BOWL_RADIUS_M**2)


def exact(
    x: NDArray[np.float64], y: NDArray[np.float64], t: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Exact depth and velocity components; velocity is zero where dry."""
    w = omega()
    c, s = math.cos(w * t), math.sin(w * t)
    scale = SWING_M * CENTRE_DEPTH_M / BOWL_RADIUS_M**2
    surface = scale * (2.0 * x * c + 2.0 * y * s - SWING_M)
    h = np.maximum(surface - bed(x, y), 0.0)
    wet = h > 0.0
    return h, np.where(wet, -SWING_M * w * s, 0.0), np.where(wet, SWING_M * w * c, 0.0)


def build_bowl(nx: int) -> MeshGeometry:
    from inundation.mesh.geometry import build_geometry, hilbert_reorder

    edges = np.linspace(-DOMAIN_M / 2, DOMAIN_M / 2, nx + 1)
    xv, yv = np.meshgrid(edges, edges, indexing="xy")
    verts = np.column_stack([xv.ravel(), yv.ravel()]).astype(np.float32)
    i, j = np.meshgrid(np.arange(nx), np.arange(nx), indexing="xy")
    a = (j * (nx + 1) + i).ravel()
    faces = np.column_stack([a, a + 1, a + nx + 2, a + nx + 1]).astype(np.int32)
    centres = 0.5 * (edges[:-1] + edges[1:])
    cx, cy = np.meshgrid(centres, centres, indexing="xy")
    zb = bed(cx.ravel(), cy.ravel()).astype(np.float32)
    return hilbert_reorder(build_geometry(verts, faces, zb_from_file=zb), verbose=False)[0]


@dataclass(frozen=True)
class BowlMetrics:
    """Errors against the exact solution; lower is better except ``steps``."""

    nx: int
    cfl: float
    periods: int
    steps: int
    depth_l1_rel_mean: float
    depth_l1_rel_final: float
    wet_cells_wrong_mean: float
    speed_l1_rel_final: float
    film_speed_max_ms: float
    volume_drift_rel: float
    clamp_rel: float
    finite: bool = True
    min_depth_m: float = 0.0


def run_case(
    spv: dict[str, bytes],
    nx: int,
    cfl: float,
    periods: int,
    *,
    compensated: bool = True,
    scheme: str = "fv1_heun",
) -> BowlMetrics:
    from inundation.vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

    geom = build_bowl(nx)
    x, y = geom.world_centroid[:, 0].astype(np.float64), geom.world_centroid[:, 1]
    area = geom.area.astype(np.float64)
    h0, u0, v0 = exact(x, y, 0.0)
    solver = SWESolverGpuResidentBatch(
        geom,
        spv,
        h0.astype(np.float32),
        (h0 * u0).astype(np.float32),
        (h0 * v0).astype(np.float32),
        np.full(geom.N, MANNING_FLOOR, np.float32),
        dry_tol=DRY_TOL,
        cfl=cfl,
        **scheme_solver_args(scheme),
    )
    solver.compensated = compensated
    solver.track_clamp = True
    t_end = periods * period_s()
    result = solver.run(
        t_end=t_end,
        output_interval_s=t_end / (8 * periods),
        dt_max=0.05,
        dt_init=1e-3,
        cfl_interval=1,
        progress=False,
    )
    snaps, times = result[0], result[1]
    errors: list[float] = []
    wrong: list[float] = []
    for snap, t in zip(snaps[1:], times[1:], strict=True):
        he = exact(x, y, t)[0]
        hs = np.asarray(snap, dtype=np.float64)
        errors.append(float((np.abs(hs - he) * area).sum() / (he * area).sum()))
        wrong.append(float(np.mean((hs > WET_THRESHOLD_M) != (he > WET_THRESHOLD_M))))

    h = solver.download_h().astype(np.float64)
    qx, qy = solver.download_hu().astype(np.float64), solver.download_hv().astype(np.float64)
    he, ue, ve = exact(x, y, float(times[-1]))
    wet = h > FILM_DEPTH_M
    us, vs = np.zeros_like(h), np.zeros_like(h)
    us[wet], vs[wet] = qx[wet] / h[wet], qy[wet] / h[wet]
    speed_err = (np.hypot(us - ue, vs - ve) * he * area).sum()
    speed_ref = (np.hypot(ue, ve) * he * area).sum()
    film = (h >= DRY_TOL) & (h < FILM_DEPTH_M)
    film_speed = np.hypot(qx[film], qy[film]) / h[film] if film.any() else np.zeros(1)
    precise = getattr(solver, "download_h_precise", solver.download_h)
    v0_total = float((h0.astype(np.float32).astype(np.float64) * area).sum())
    v1_total = float((np.asarray(precise(), dtype=np.float64) * area).sum())
    clamp = float(np.asarray(solver.download_clamp_mass(), dtype=np.float64).sum())
    return BowlMetrics(
        nx=nx,
        cfl=cfl,
        periods=periods,
        steps=int(solver.steps_total),
        depth_l1_rel_mean=float(np.mean(errors)),
        depth_l1_rel_final=errors[-1],
        wet_cells_wrong_mean=float(np.mean(wrong)),
        speed_l1_rel_final=float(speed_err / speed_ref),
        film_speed_max_ms=float(film_speed.max()),
        volume_drift_rel=abs(v1_total - v0_total) / v0_total,
        clamp_rel=clamp / v0_total,
        finite=bool(np.isfinite(h).all()),
        min_depth_m=float(h.min()),
    )


def run_label(metrics: BowlMetrics, scheme: str) -> str:
    """The run a check belongs to: the scheme, plus the grid when it is not the judged one."""
    label = f"thacker-{scheme}"
    return label if metrics.nx == GATE_NX else f"{label}-nx{metrics.nx}"


def bowl_checks(
    metrics: BowlMetrics,
    *,
    scheme: str = "fv1_heun",
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one run, from its numbers. No solver."""
    run = run_label(metrics, scheme)
    items = health_checks(
        run,
        finite=metrics.finite,
        min_depth_m=metrics.min_depth_m,
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=metrics.volume_drift_rel,
        volume_limit=GATE_VOLUME_DRIFT,
        volume_basis="1e-7 of the initial volume, the limit of effort 24: the bowl is "
        "closed and has no source, and the depth is carried with a compensated sum",
    )
    items.append(
        check_range(
            f"{run}/health/clamp_rel",
            "water removed by the positivity clamp, over the initial volume",
            metrics.clamp_rel,
            0.0,
            0.0,
            basis="the update never has to clamp a negative depth on this case; any "
            "clamped water is volume created",
            run=run,
            kind="health",
        )
    )
    l1_text = "depth L1 error against the exact solution, mean over 24 times in 3 periods"
    if metrics.nx == GATE_NX:
        items.append(
            check_limit(
                f"{run}/depth_l1_rel_mean",
                l1_text,
                metrics.depth_l1_rel_mean,
                GATE_DEPTH_L1,
                basis=f"18 % at nx {GATE_NX}, the limit of effort 24. It was set on that "
                "effort's own first-order runs, not taken from a published range; the "
                "error is first order in dx (32, 17, 9 % at nx 100, 200, 400; effort 63, "
                "section 5)",
                run=run,
            )
        )
    else:
        items.append(
            context(
                f"{run}/depth_l1_rel_mean",
                l1_text,
                metrics.depth_l1_rel_mean,
                reason=OFF_GRID_REASON,
                run=run,
            )
        )
    items.append(
        check_limit(
            f"{run}/film_speed_max_ms",
            f"largest speed in cells shallower than {FILM_DEPTH_M * 1e3:g} mm at the end",
            metrics.film_speed_max_ms,
            GATE_FILM_SPEED_MS,
            basis="1 m/s, the limit of effort 24: the exact speed is 0.70 m/s wherever the "
            "bowl is wet, and without film damping the same runs reached 2.1 to 2.75 m/s "
            "(26 000 m/s before the fix)",
            run=run,
            unit="m/s",
        )
    )
    for name, text, value in (
        ("depth_l1_rel_final", "depth L1 error at the end of the third period", metrics.depth_l1_rel_final),
        ("speed_l1_rel_final", "depth-weighted speed error at the end of the third period", metrics.speed_l1_rel_final),
        ("wet_cells_wrong_mean", "share of cells wet where the exact solution is dry or the reverse, mean over 24 times", metrics.wet_cells_wrong_mean),
    ):  # fmt: skip
        items.append(
            context(
                f"{run}/{name}",
                text,
                value,
                reason=NO_LIMIT_REASON,
                run=run,
                reference=0.0,
                reference_name="Thacker exact solution",
            )
        )
    return items


def main() -> int:
    from inundation.workflow import (
        _compile_solver_shaders,  # pyright: ignore[reportPrivateUsage]
    )

    parser = argparse.ArgumentParser(description="Thacker planar surface in a parabolic bowl")
    parser.add_argument("--nx", type=int, default=GATE_NX)
    parser.add_argument("--periods", type=int, default=3)
    parser.add_argument("--cfl", type=float, default=None, help="CFL number")
    add_scheme_argument(parser)
    add_flux_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/parabolic-bowl"))
    parser.add_argument("--repeats", type=int, default=2, help=">=2 enables determinism checks")
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()

    spv = _compile_solver_shaders(args.flux)
    cfl = CFL_DEFAULT if args.cfl is None else float(args.cfl)
    for _ in range(args.warmup):
        run_case(spv, args.nx, cfl, args.periods, scheme=args.scheme)
    walls: list[float] = []
    runs: list[BowlMetrics] = []
    for _ in range(max(1, args.repeats)):
        t0 = time.perf_counter()
        runs.append(run_case(spv, args.nx, cfl, args.periods, scheme=args.scheme))
        walls.append(time.perf_counter() - t0)

    metrics = runs[0]
    deterministic = all(r == metrics for r in runs)
    checks = checks_summary(
        BENCHMARK,
        bowl_checks(
            metrics,
            scheme=args.scheme,
            repeats=len(runs),
            repeats_identical=deterministic if len(runs) > 1 else None,
        ),
    )
    summary = {
        "passed": checks["passed"],
        "gates": {
            "depth_l1_rel_mean_max": GATE_DEPTH_L1,
            "film_speed_max_ms_max": GATE_FILM_SPEED_MS,
            "volume_drift_rel_max": GATE_VOLUME_DRIFT,
            "clamp_rel_max": 0.0,
        },
        "correctness": [
            {
                "case": "thacker",
                "backend": "gpu_resident_batch",
                "scheme": args.scheme,
                **asdict(metrics),
            }
        ],
        "performance": [
            {
                "case": "thacker",
                "backend": "gpu_resident_batch",
                "repeats": len(walls),
                "median_wall_s": statistics.median(walls),
                "steps_total": metrics.steps,
            }
        ],
        "checks": checks,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["correctness"], indent=2))
    print("\n".join(format_checks(checks)))
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
