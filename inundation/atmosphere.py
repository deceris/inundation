"""Wind and air pressure on the water: the storm half of a hurricane surge.

A phase carries an ``Atmosphere`` (wind 10 m above the surface and the pressure at
the surface, on every cell) and may ramp to another by its end. The kernels take the
kinematic wind stress and the pressure head (``forcing_fields``); a storm's fields
come from its track through a Holland (1980) vortex (``StormTrack``). See
``docs/implementation/46-atmospheric-forcing/plan.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .tuning import (
    DRAG_COEFFICIENT_MAX,
    DRAG_GARRATT_A,
    DRAG_GARRATT_B,
    GRAVITY_G,
    PRESSURE_REFERENCE_PA,
    RHO_AIR,
    RHO_WATER,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

# Earth's rotation [rad/s], for the Coriolis parameter of a storm's latitude.
EARTH_ROTATION = 7.2921e-5
# A cell this close to a storm's centre [m] takes the wind of one this far out.
_CENTRE_M = 1.0


@dataclass(frozen=True, eq=False)
class Atmosphere:
    """Wind 10 m above the surface [m/s] and air pressure at it [Pa], on every cell.

    Each field is one value for every cell or one per cell, in solver order (the order
    of ``SWEWorkflow.geom``).
    """

    wind_x_ms: ArrayLike = 0.0
    wind_y_ms: ArrayLike = 0.0
    pressure_pa: ArrayLike = PRESSURE_REFERENCE_PA


def drag_coefficient(speed_ms: ArrayLike) -> NDArray[np.float64]:
    """Drag coefficient of the sea surface under a wind of this speed: Garratt, capped."""
    speed = np.asarray(speed_ms, dtype=np.float64)
    return np.minimum(DRAG_GARRATT_A + DRAG_GARRATT_B * speed, DRAG_COEFFICIENT_MAX)


def kinematic_wind_stress(
    wind_x_ms: ArrayLike, wind_y_ms: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Wind stress over the water's density [m^2/s^2]: rho_a Cd |W| W / rho_w."""
    wx = np.asarray(wind_x_ms, dtype=np.float64)
    wy = np.asarray(wind_y_ms, dtype=np.float64)
    speed = np.hypot(wx, wy)
    scale = RHO_AIR / RHO_WATER * drag_coefficient(speed) * speed
    return scale * wx, scale * wy


def pressure_head(pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Head of the air pressure above the reference [m]; still water stands that much lower."""
    return (np.asarray(pressure_pa, dtype=np.float64) - PRESSURE_REFERENCE_PA) / (
        RHO_WATER * GRAVITY_G
    )


def forcing_fields(atmosphere: Atmosphere, n_cells: int) -> NDArray[np.float64]:
    """``(n_cells, 3)`` kinematic wind stress x, y and pressure head, as the kernels take them."""
    columns: list[NDArray[np.float64]] = []
    for name, field in (
        ("wind_x_ms", atmosphere.wind_x_ms),
        ("wind_y_ms", atmosphere.wind_y_ms),
        ("pressure_pa", atmosphere.pressure_pa),
    ):
        values = np.asarray(field, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(n_cells, float(values))
        if values.shape != (n_cells,):
            raise ValueError(f"{name} needs one value or {n_cells}, got shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} has a non-finite value")
        columns.append(values)
    if (columns[2] <= 0.0).any():
        raise ValueError("pressure_pa must be positive")
    tau_x, tau_y = kinematic_wind_stress(columns[0], columns[1])
    return np.column_stack([tau_x, tau_y, pressure_head(columns[2])])


def holland_atmosphere(
    x_m: ArrayLike,
    y_m: ArrayLike,
    centre_m: tuple[float, float],
    central_pressure_pa: float,
    radius_max_wind_m: float,
    holland_b: float,
    latitude_deg: float,
    *,
    ambient_pressure_pa: float = PRESSURE_REFERENCE_PA,
    translation_ms: tuple[float, float] = (0.0, 0.0),
    surface_factor: float = 0.9,
    inflow_deg: float = 20.0,
) -> Atmosphere:
    """A storm's wind and pressure at points, from Holland's (1980) vortex.

    The pressure rises from the centre as ``pc + dp exp(-(R/r)^B)``; the gradient wind
    balances it and the Coriolis force, and ``surface_factor`` takes it down to 10 m.
    It turns anticlockwise north of the equator and clockwise south of it, crossing the
    isobars ``inflow_deg`` towards the centre, and the storm's motion adds to it with
    Jelesnianski's (1965) weight ``r R / (r^2 + R^2)``, half its speed at R. Coordinates
    are metres in a projected system, as the mesh's.
    """
    if not 0.0 < central_pressure_pa < ambient_pressure_pa:
        raise ValueError("the central pressure must be positive and below the ambient one")
    if radius_max_wind_m <= 0.0 or holland_b <= 0.0:
        raise ValueError("the radius of maximum wind and Holland's B must be positive")
    dx = np.asarray(x_m, dtype=np.float64) - centre_m[0]
    dy = np.asarray(y_m, dtype=np.float64) - centre_m[1]
    r = np.maximum(np.hypot(dx, dy), _CENTRE_M)
    deficit = ambient_pressure_pa - central_pressure_pa
    shape = (radius_max_wind_m / r) ** holland_b
    decay = np.exp(-shape)
    pressure = central_pressure_pa + deficit * decay

    f = 2.0 * EARTH_ROTATION * math.sin(math.radians(latitude_deg))
    half_rf = 0.5 * r * abs(f)
    gradient = np.sqrt(holland_b * deficit / RHO_AIR * shape * decay + half_rf**2) - half_rf
    speed = surface_factor * gradient

    # Unit vectors out from the centre and along the rotation, then turned inwards.
    out_x, out_y = dx / r, dy / r
    turn = 1.0 if f >= 0.0 else -1.0
    along_x, along_y = -turn * out_y, turn * out_x
    inflow = math.radians(inflow_deg)
    wind_x = speed * (math.cos(inflow) * along_x - math.sin(inflow) * out_x)
    wind_y = speed * (math.cos(inflow) * along_y - math.sin(inflow) * out_y)
    weight = r * radius_max_wind_m / (r**2 + radius_max_wind_m**2)
    wind_x = wind_x + weight * translation_ms[0]
    wind_y = wind_y + weight * translation_ms[1]
    return Atmosphere(wind_x, wind_y, pressure)


@dataclass(frozen=True, eq=False)
class StormTrack:
    """A storm's track: its centre [m, the mesh's system] and strength at times [s].

    Times count from the run's start and rise strictly; between them every quantity
    moves linearly, and the storm's motion is the centre's over the interval.
    """

    times_s: ArrayLike
    centre_x_m: ArrayLike
    centre_y_m: ArrayLike
    central_pressure_pa: ArrayLike
    radius_max_wind_m: ArrayLike
    holland_b: ArrayLike
    latitude_deg: float
    ambient_pressure_pa: float = PRESSURE_REFERENCE_PA
    surface_factor: float = 0.9
    inflow_deg: float = 20.0

    def __post_init__(self) -> None:
        """Check the samples line up and the times rise."""
        times = np.asarray(self.times_s, dtype=np.float64)
        if times.ndim != 1 or times.size < 2:
            raise ValueError("a storm track needs two or more times")
        for name in (
            "centre_x_m",
            "centre_y_m",
            "central_pressure_pa",
            "radius_max_wind_m",
            "holland_b",
        ):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != times.shape or not np.isfinite(values).all():
                raise ValueError(f"{name} needs one finite value per time")
        if not (np.isfinite(times).all() and (np.diff(times) > 0.0).all()):
            raise ValueError("a storm track's times must be finite and rise strictly")
        # holland_atmosphere's checks, on every sample: an interpolated value lies
        # between two that pass them, so it passes them too.
        pressure = np.asarray(self.central_pressure_pa, dtype=np.float64)
        if not (np.isfinite(self.ambient_pressure_pa) and np.isfinite(self.latitude_deg)):
            raise ValueError("a storm track's ambient pressure and latitude must be finite")
        if not ((pressure > 0.0) & (pressure < self.ambient_pressure_pa)).all():
            raise ValueError("the central pressure must be positive and below the ambient one")
        radius = np.asarray(self.radius_max_wind_m, dtype=np.float64)
        holland_b = np.asarray(self.holland_b, dtype=np.float64)
        if (radius <= 0.0).any() or (holland_b <= 0.0).any():
            raise ValueError("the radius of maximum wind and Holland's B must be positive")

    def atmosphere(self, t_s: float, x_m: ArrayLike, y_m: ArrayLike) -> Atmosphere:
        """The storm's wind and pressure at points at time ``t_s``."""
        times = np.asarray(self.times_s, dtype=np.float64)
        if not times[0] <= t_s <= times[-1]:
            raise ValueError(f"t = {t_s} s is outside the track, {times[0]} to {times[-1]} s")

        def at(name: str) -> float:
            return float(np.interp(t_s, times, np.asarray(getattr(self, name), np.float64)))

        k = min(int(np.searchsorted(times, t_s, side="right")) - 1, times.size - 2)
        span = times[k + 1] - times[k]
        cx = np.asarray(self.centre_x_m, dtype=np.float64)
        cy = np.asarray(self.centre_y_m, dtype=np.float64)
        motion = ((cx[k + 1] - cx[k]) / span, (cy[k + 1] - cy[k]) / span)
        return holland_atmosphere(
            x_m,
            y_m,
            (at("centre_x_m"), at("centre_y_m")),
            at("central_pressure_pa"),
            at("radius_max_wind_m"),
            at("holland_b"),
            self.latitude_deg,
            ambient_pressure_pa=self.ambient_pressure_pa,
            translation_ms=motion,
            surface_factor=self.surface_factor,
            inflow_deg=self.inflow_deg,
        )
