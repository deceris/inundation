# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""Wind stress and air pressure on a closed channel (needs Vulkan).

Checks against what the equations say, on every backend that takes forcing: still
water under a pressure gradient that already stands at the inverse-barometer level
stays there, next to a stage boundary too; water level at first accelerates down the
pressure gradient at g d(psi)/dx; a steady wind sets the surface up at
tau / (rho_w g h); and a film near the dry tolerance takes only a share of the wind.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from inundation.atmosphere import (
    Atmosphere,
    StormTrack,
    kinematic_wind_stress,
    pressure_head,
)
from inundation.bench.open_boundary import Channel, _write_mesh
from inundation.tuning import GRAVITY_G, PRESSURE_REFERENCE_PA, WIND_STRESS_FULL_DEPTH_M
from inundation.workflow import (
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
    WorkflowResult,
)

from ._fixtures import requires_vulkan, slow_cases

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

pytestmark = requires_vulkan

LENGTH_M = 3000.0
WIDTH_M = 100.0
CELLS = 150
ACROSS = 2
# A 20 hPa fall along the channel, far steeper than a storm's: about 0.2 m of head.
PRESSURE_DROP_PA = 2000.0
Variant = Literal["baseline", "gpu_resident_batch", "muscl"]
VARIANT_NAMES: tuple[Variant, ...] = ("gpu_resident_batch", "muscl", "baseline")
VARIANTS = pytest.mark.parametrize("variant", VARIANT_NAMES)


def _flat(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.zeros_like(x)


def _bumpy(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.6 * np.sin(2.0 * np.pi * x / 700.0) + 0.3 * np.cos(2.0 * np.pi * x / 230.0)


def _pressure(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return PRESSURE_REFERENCE_PA - PRESSURE_DROP_PA * x / LENGTH_M


def _workflow(
    tmp_path: Path,
    variant: Variant,
    bed: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    level: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    manning: float = 0.01,
    open_ends: Sequence[str] = (),
) -> SWEWorkflow:
    channel = Channel(LENGTH_M, CELLS, WIDTH_M, bed, across=ACROSS)
    ends: dict[str, OpenBoundary] = {
        "west": channel.end(0.0, "west"),
        "east": channel.end(LENGTH_M, "east"),
    }
    path = tmp_path / f"channel_{bed.__name__}.parquet"
    if not path.exists():
        _write_mesh(channel, path)
    x = channel.centres
    depth = np.maximum(level(x) - bed(x), 0.0).astype(np.float32)
    zeros = np.zeros(depth.size, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(path),
            manning_n=manning,
            output_interval_s=60.0,
            dt_max=2.0,
            cfl_interval=1,
            progress=False,
            solver_impl="baseline" if variant == "baseline" else "gpu_resident_batch",
            scheme="muscl_heun" if variant == "muscl" else "fv1_heun",
            capture_momentum_snapshots=True,
            initial_state_source={"h": depth, "hu": zeros, "hv": zeros},
            initial_state_order="original",
            open_boundaries=[ends[name] for name in open_ends],
            atmosphere=True,
        )
    )
    workflow.prepare()
    return workflow


def _x(workflow: SWEWorkflow) -> NDArray[np.float64]:
    assert workflow.geom is not None
    return workflow.geom.world_centroid[:, 0].astype(np.float64)


def _surface(workflow: SWEWorkflow, h: NDArray[np.float32]) -> NDArray[np.float64]:
    assert workflow.geom is not None
    return h.astype(np.float64) + workflow.geom.zb.astype(np.float64)


def _volume(workflow: SWEWorkflow, h: NDArray[np.float32]) -> float:
    assert workflow.geom is not None
    return float((h.astype(np.float64) * workflow.geom.area.astype(np.float64)).sum())


# baseline 7.7 s, muscl 2.6 s
@pytest.mark.parametrize("variant", slow_cases(VARIANT_NAMES, "baseline", "muscl"))
def test_still_water_at_the_inverse_barometer_level_stays_at_rest(
    tmp_path: Path, variant: Variant
) -> None:
    # The surface stands 3 m up where the pressure is the reference, and higher by
    # the head the pressure falls by: the balance a low reaches, over a bumpy bed.
    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return 3.0 - pressure_head(_pressure(x))

    workflow = _workflow(tmp_path, variant, _bumpy, level)
    x = _x(workflow)
    result = workflow.run(
        [SimulationPhase(1200.0, [], atmosphere=Atmosphere(0.0, 0.0, _pressure(x)))]
    )
    assert result.hu_snapshots is not None
    drift = np.abs(_surface(workflow, result.h_final) - level(x)).max()
    speed = max(float(np.abs(hu).max()) for hu in result.hu_snapshots)
    assert drift < 1e-4, f"the surface drifted {drift:.2e} m"
    assert speed < 1e-4, f"the water moved, unit discharge {speed:.2e} m^2/s"


@pytest.mark.parametrize("variant", slow_cases(VARIANT_NAMES, "baseline"))  # 7.5 s
def test_still_water_under_a_low_stays_at_rest_next_to_a_stage(
    tmp_path: Path, variant: Variant
) -> None:
    # The stage is the calm-air level: the edge's ghost stands at the inverse-barometer
    # level of the cell inside, as the water at rest does, so nothing comes in.
    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return 3.0 - pressure_head(_pressure(x))

    workflow = _workflow(tmp_path, variant, _bumpy, level, open_ends=("east",))
    x = _x(workflow)
    result = workflow.run(
        [
            SimulationPhase(
                1200.0,
                [],
                {"east": Stage(3.0)},
                atmosphere=Atmosphere(0.0, 0.0, _pressure(x)),
            )
        ]
    )
    assert result.hu_snapshots is not None
    drift = np.abs(_surface(workflow, result.h_final) - level(x)).max()
    speed = max(float(np.abs(hu).max()) for hu in result.hu_snapshots)
    assert drift < 1e-4, f"the surface drifted {drift:.2e} m"
    assert speed < 1e-4, f"the water moved, unit discharge {speed:.2e} m^2/s"


def _rising(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2.0 * x / LENGTH_M - 1.0


@pytest.mark.parametrize("variant", slow_cases(VARIANT_NAMES, "baseline"))  # 2.4 s
def test_a_held_stage_below_the_bed_stays_dry_under_a_low(tmp_path: Path, variant: Variant) -> None:
    # The bed rises from -1 m to +1 m eastwards; water stands at 0 in the west half.
    # The stage beyond the east end is 0.5 m below its bed, and a uniform 30 hPa low
    # (about 0.3 m of head, no gradient) lifts it to 0.2 m below: still dry, so
    # nothing comes in and the water at rest stays.
    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.zeros_like(x)

    workflow = _workflow(tmp_path, variant, _rising, level, open_ends=("east",))
    x = _x(workflow)
    low = PRESSURE_REFERENCE_PA - 3000.0
    assert float(pressure_head(low)) < -0.25
    h0 = np.maximum(level(x) - _rising(x), 0.0).astype(np.float32)
    result = workflow.run(
        [SimulationPhase(600.0, [], {"east": Stage(0.5)}, atmosphere=Atmosphere(0.0, 0.0, low))]
    )
    gained = _volume(workflow, result.h_final) - _volume(workflow, h0)
    east = x > 0.75 * LENGTH_M
    assert abs(gained) < 1.0, f"the stage brought in {gained:.3f} m^3"
    assert float(result.h_final[east].max()) < 1e-4


def test_without_the_low_the_same_water_does_not_stay(tmp_path: Path) -> None:
    """The check above can fail: the tilted surface alone runs downhill."""

    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return 3.0 - pressure_head(_pressure(x))

    workflow = _workflow(tmp_path, "gpu_resident_batch", _bumpy, level)
    result = workflow.run([SimulationPhase(300.0, [])])
    drift = np.abs(_surface(workflow, result.h_final) - level(_x(workflow))).max()
    assert drift > 0.01


@pytest.mark.parametrize("variant", ["gpu_resident_batch", "baseline"])
def test_a_pressure_gradient_accelerates_level_water(tmp_path: Path, variant: Variant) -> None:
    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(x, 2.0)

    workflow = _workflow(tmp_path, variant, _flat, level)
    x = _x(workflow)
    t = 60.0
    result = workflow.run([SimulationPhase(t, [], atmosphere=Atmosphere(0.0, 0.0, _pressure(x)))])
    # The wave from each wall has gone 2.6 t, under 200 m; the middle has not heard it.
    middle = np.abs(x - 0.5 * LENGTH_M) < 500.0
    slope = float(np.polyfit(x, pressure_head(_pressure(x)), 1)[0])
    assert result.hu_snapshots is not None
    u = result.hu_snapshots[-1][middle] / result.h_final[middle]
    assert u == pytest.approx(np.full(u.size, -GRAVITY_G * slope * t), rel=0.03)


def _wind_setup_run(tmp_path: Path, variant: Variant) -> tuple[SWEWorkflow, WorkflowResult]:
    depth = 3.0

    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(x, depth)

    # Heavy friction damps the seiche; it plays no part in the steady state.
    workflow = _workflow(tmp_path, variant, _flat, level, manning=0.1)
    calm, windy = Atmosphere(), Atmosphere(WIND_MS, 0.0)
    result = workflow.run(
        [
            SimulationPhase(1800.0, [], atmosphere=calm, end_atmosphere=windy),
            SimulationPhase(3.0 * 3600.0, [], atmosphere=windy),
        ]
    )
    return workflow, result


WIND_MS = 20.0


@VARIANTS
@pytest.mark.slow  # 7.2 to 74.5 s
def test_a_steady_wind_sets_the_surface_up(tmp_path: Path, variant: Variant) -> None:
    workflow, result = _wind_setup_run(tmp_path, variant)
    x = _x(workflow)
    tau_x, _ = kinematic_wind_stress(WIND_MS, 0.0)
    # Away from the walls' cells, d(eta)/dx = tau / (rho_w g h), with h the local depth.
    # The seiche the wind starts (period 2 L / sqrt(g h), about 1100 s) still swings
    # the slope by a few per cent, so the slope is averaged over its last two periods.
    inner = (x > 200.0) & (x < LENGTH_M - 200.0)
    times = np.asarray(result.snap_times)
    late = np.flatnonzero(times > times[-1] - 2200.0)
    ratios = [
        np.polyfit(x[inner], _surface(workflow, result.snapshots[k])[inner], 1)[0]
        * GRAVITY_G
        * float(result.snapshots[k][inner].mean())
        / float(tau_x)
        for k in late
    ]
    assert float(np.mean(ratios)) == pytest.approx(1.0, abs=0.02)
    # Wind moves water, never makes it. baseline keeps depth in plain float32, without
    # the resident backend's compensated pair, so its rounding alone reaches 1e-6.
    v0 = _volume(workflow, result.snapshots[0])
    rel = 1e-5 if variant == "baseline" else 1e-6
    assert _volume(workflow, result.h_final) == pytest.approx(v0, rel=rel)


@pytest.mark.slow  # 2.8 s
def test_a_passing_storm_keeps_the_volume(tmp_path: Path) -> None:
    """A Holland vortex crossing the channel, ramped between track samples."""

    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(x, 3.0)

    workflow = _workflow(tmp_path, "gpu_resident_batch", _bumpy, level, manning=0.03)
    assert workflow.geom is not None
    x, y = workflow.geom.world_centroid[:, 0], workflow.geom.world_centroid[:, 1]
    times = np.arange(0.0, 3601.0, 600.0)
    track = StormTrack(
        times_s=times,
        centre_x_m=np.linspace(-20e3, 23e3, times.size),
        centre_y_m=np.full(times.size, 8e3),
        central_pressure_pa=np.full(times.size, 95000.0),
        radius_max_wind_m=np.full(times.size, 10e3),
        holland_b=np.full(times.size, 1.4),
        latitude_deg=29.0,
    )
    fields = [track.atmosphere(float(t), x, y) for t in times]
    result = workflow.run(
        [
            SimulationPhase(float(times[k + 1] - times[k]), [], atmosphere=a, end_atmosphere=b)
            for k, (a, b) in enumerate(itertools.pairwise(fields))
        ]
    )
    assert all(np.isfinite(h).all() for h in result.snapshots)
    v0 = _volume(workflow, result.snapshots[0])
    assert _volume(workflow, result.h_final) == pytest.approx(v0, rel=1e-6)
    # The storm moved the water: some of the surface left 3 m.
    assert np.abs(_surface(workflow, result.h_final) - 3.0).max() > 1e-3


@pytest.mark.parametrize("variant", ["gpu_resident_batch", "baseline"])
def test_a_thin_film_takes_a_share_of_the_wind(tmp_path: Path, variant: Variant) -> None:
    """A film 1 cm deep takes a tenth of the stress, so a hurricane wind cannot fling it."""
    film = 0.01

    def level(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(x, film)

    workflow = _workflow(tmp_path, variant, _flat, level, manning=0.01)
    x = _x(workflow)
    t = 5.0
    wind = 50.0
    result = workflow.run([SimulationPhase(t, [], atmosphere=Atmosphere(wind, 0.0))])
    tau_x, _ = kinematic_wind_stress(wind, 0.0)
    middle = np.abs(x - 0.5 * LENGTH_M) < 500.0
    assert result.hu_snapshots is not None
    hu = result.hu_snapshots[-1][middle]
    # Friction takes some of it, so the momentum stays at or under the tapered stress
    # times t, and well above nothing.
    share = float(tau_x) * film / WIND_STRESS_FULL_DEPTH_M * t
    assert float(hu.max()) <= share * (1.0 + 1e-3)
    assert float(hu.min()) > 0.2 * share
