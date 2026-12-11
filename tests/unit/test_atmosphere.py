# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
"""Wind stress, pressure head and the Holland vortex, on the host (no Vulkan)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from inundation.atmosphere import (
    EARTH_ROTATION,
    Atmosphere,
    StormTrack,
    drag_coefficient,
    forcing_fields,
    holland_atmosphere,
    kinematic_wind_stress,
    pressure_head,
)
from inundation.tuning import (
    DRAG_COEFFICIENT_MAX,
    GRAVITY_G,
    PRESSURE_REFERENCE_PA,
    RHO_AIR,
    RHO_WATER,
)
from inundation.workflow import (
    SimulationPhase,
    Wall,
    WorkflowConfig,
    _build_phase_atmosphere,
    stage_phases,
)


def test_drag_follows_garratt_and_levels_off_in_hurricane_winds() -> None:
    assert drag_coefficient(10.0) == pytest.approx(1.42e-3)
    assert drag_coefficient(60.0) == pytest.approx(DRAG_COEFFICIENT_MAX)


def test_the_stress_goes_with_the_wind_as_its_square() -> None:
    tau_x, tau_y = kinematic_wind_stress(0.0, -10.0)
    assert tau_x == 0.0
    assert tau_y == pytest.approx(-RHO_AIR / RHO_WATER * 1.42e-3 * 100.0)


def test_a_low_of_one_hectopascal_lifts_still_water_a_centimetre() -> None:
    assert pressure_head(PRESSURE_REFERENCE_PA - 100.0) == pytest.approx(
        -100.0 / (RHO_WATER * GRAVITY_G)
    )
    assert -0.0105 < pressure_head(PRESSURE_REFERENCE_PA - 100.0) < -0.0095


def test_fields_take_one_value_or_one_per_cell() -> None:
    fields = forcing_fields(Atmosphere(np.array([0.0, 10.0]), 0.0), 2)
    assert fields.shape == (2, 3)
    assert fields[0, 0] == 0.0 and fields[1, 0] > 0.0
    np.testing.assert_allclose(fields[:, 2], 0.0)
    with pytest.raises(ValueError, match="wind_y_ms"):
        forcing_fields(Atmosphere(0.0, np.zeros(3)), 2)
    with pytest.raises(ValueError, match="non-finite"):
        forcing_fields(Atmosphere(np.nan), 2)
    with pytest.raises(ValueError, match="positive"):
        forcing_fields(Atmosphere(pressure_pa=0.0), 2)


def _storm(
    x: float,
    y: float,
    latitude: float = 29.0,
    *,
    inflow_deg: float = 20.0,
    translation_ms: tuple[float, float] = (0.0, 0.0),
) -> Atmosphere:
    return holland_atmosphere(
        np.array([x]),
        np.array([y]),
        (0.0, 0.0),
        95000.0,
        30e3,
        1.3,
        latitude,
        inflow_deg=inflow_deg,
        translation_ms=translation_ms,
    )


def test_the_holland_pressure_climbs_from_the_centre_to_the_ambient() -> None:
    assert float(np.asarray(_storm(0.0, 0.0).pressure_pa)[0]) == pytest.approx(95000.0, abs=1.0)
    far = float(np.asarray(_storm(3e6, 0.0).pressure_pa)[0])
    assert far == pytest.approx(PRESSURE_REFERENCE_PA, abs=20.0)


def test_the_holland_wind_peaks_near_the_radius_of_maximum_wind() -> None:
    radii = np.linspace(2e3, 150e3, 400)
    atmosphere = holland_atmosphere(radii, 0 * radii, (0.0, 0.0), 95000.0, 30e3, 1.3, 29.0)
    speed = np.hypot(atmosphere.wind_x_ms, atmosphere.wind_y_ms)
    assert radii[int(np.argmax(speed))] == pytest.approx(30e3, rel=0.05)
    # At R the gradient wind is sqrt(B dp / (rho_a e) + (R f / 2)^2) - R f / 2.
    half_rf = 0.5 * 30e3 * 2.0 * EARTH_ROTATION * math.sin(math.radians(29.0))
    cyclostrophic = 1.3 * (PRESSURE_REFERENCE_PA - 95000.0) / (RHO_AIR * math.e)
    peak = 0.9 * (math.sqrt(cyclostrophic + half_rf**2) - half_rf)
    assert float(speed.max()) == pytest.approx(peak, rel=0.02)


def test_the_holland_wind_turns_with_the_hemisphere_and_crosses_the_isobars_inwards() -> None:
    north = _storm(30e3, 0.0)  # east of the centre
    assert float(np.asarray(north.wind_y_ms)[0]) > 0.0  # anticlockwise: northwards
    assert float(np.asarray(north.wind_x_ms)[0]) < 0.0  # and in, towards the centre
    south = _storm(30e3, 0.0, latitude=-29.0)
    assert float(np.asarray(south.wind_y_ms)[0]) < 0.0
    calm_inflow = _storm(30e3, 0.0, inflow_deg=0.0)
    assert float(np.asarray(calm_inflow.wind_x_ms)[0]) == pytest.approx(0.0, abs=1e-9)


def test_the_storm_motion_adds_half_its_speed_at_the_radius_of_maximum_wind() -> None:
    still = _storm(0.0, 30e3, inflow_deg=0.0)
    moving = _storm(0.0, 30e3, inflow_deg=0.0, translation_ms=(5.0, 0.0))
    gain = float(np.asarray(moving.wind_x_ms)[0]) - float(np.asarray(still.wind_x_ms)[0])
    assert gain == pytest.approx(2.5)


def _track(**changes: object) -> StormTrack:
    fields: dict[str, object] = {
        "times_s": [0.0, 3600.0],
        "centre_x_m": [0.0, 36e3],
        "centre_y_m": [0.0, 0.0],
        "central_pressure_pa": [96000.0, 94000.0],
        "radius_max_wind_m": [30e3, 30e3],
        "holland_b": [1.3, 1.3],
        "latitude_deg": 29.0,
    }
    fields.update(changes)
    return StormTrack(**fields)  # type: ignore[arg-type]


def test_a_track_moves_the_storm_linearly_between_samples() -> None:
    track = _track()
    centre = track.atmosphere(1800.0, np.array([18e3]), np.array([0.0]))
    assert float(np.asarray(centre.pressure_pa)[0]) == pytest.approx(95000.0, abs=1.0)
    with pytest.raises(ValueError, match="outside the track"):
        track.atmosphere(4000.0, np.array([0.0]), np.array([0.0]))


def test_a_track_refuses_misaligned_or_unordered_samples() -> None:
    with pytest.raises(ValueError, match="holland_b"):
        _track(holland_b=[1.3])
    with pytest.raises(ValueError, match="rise strictly"):
        _track(times_s=[0.0, 0.0])


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"radius_max_wind_m": [30e3, 0.0]}, "radius of maximum wind"),
        ({"holland_b": [1.3, -1.0]}, "Holland's B"),
        ({"central_pressure_pa": [96000.0, 102000.0]}, "below the ambient"),
        ({"central_pressure_pa": [0.0, 94000.0]}, "positive"),
        ({"ambient_pressure_pa": float("nan")}, "finite"),
    ],
)
def test_a_track_refuses_a_bad_sample_when_it_is_built(
    changes: dict[str, object], match: str
) -> None:
    # Not only when a run reaches it: the last sample here is an hour in.
    with pytest.raises(ValueError, match=match):
        _track(**changes)


def test_a_phase_ramps_the_fields_over_its_duration() -> None:
    phase = SimulationPhase(
        100.0, [], atmosphere=Atmosphere(0.0, 0.0), end_atmosphere=Atmosphere(10.0, 0.0)
    )
    values, rates = _build_phase_atmosphere(3, phase)
    assert values is not None and rates is not None
    np.testing.assert_allclose(values, 0.0)
    tau_x, _ = kinematic_wind_stress(10.0, 0.0)
    np.testing.assert_allclose(rates[:, 0], float(tau_x) / 100.0, rtol=1e-6)
    assert _build_phase_atmosphere(3, SimulationPhase(100.0, [])) == (None, None)


def test_a_ramp_needs_a_start() -> None:
    with pytest.raises(ValueError, match="end_atmosphere"):
        SimulationPhase(100.0, [], end_atmosphere=Atmosphere())


def test_stage_phases_moves_the_atmosphere_with_the_level() -> None:
    calm, windy = Atmosphere(), Atmosphere(20.0)
    phases = stage_phases(
        [0.0, 10.0, 20.0], [1.0, 2.0, 1.0], "mouth", {"up": Wall()}, atmospheres=[calm, windy, calm]
    )
    assert [(p.atmosphere, p.end_atmosphere) for p in phases] == [(calm, windy), (windy, calm)]
    with pytest.raises(ValueError, match="one atmosphere per time"):
        stage_phases([0.0, 10.0], [1.0, 2.0], "mouth", atmospheres=[calm])


def test_only_the_backends_with_the_clock_take_an_atmosphere() -> None:
    with pytest.raises(ValueError, match="atmosphere is not supported"):
        WorkflowConfig(
            mesh_source="m.parquet",
            manning_n=0.03,
            output_interval_s=1.0,
            dt_max=1.0,
            cfl_interval=1,
            atmosphere=True,
            solver_impl="fixed_dt_batch_barrier",
        )
