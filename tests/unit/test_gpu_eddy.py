# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""Eddy viscosity (WorkflowConfig.eddy_alpha, needs Vulkan): how fast a shear layer spreads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.open_boundary import Channel, _flat, _write_mesh
from inundation.vulkan.shaders.resident import (
    CFL_EDGE_GATHER_GLSL,
    EDDY_CFL_ANCHOR,
    EDDY_FLUX_ANCHOR,
    FUSED_RESIDENT_COMP_GLSL,
    FUSED_RESIDENT_GLSL,
    with_eddy,
)
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

G = 9.81
DEPTH_M = 1.0
MANNING = 0.03
ALONG, ACROSS = 120, 20
CHANNEL = Channel(240.0, ALONG, 1.0, _flat, across=ACROSS)
DY_M = 1.0 / ACROSS
RUN_S = 10.0


def _start() -> NDArray[np.float64]:
    y = (np.arange(ACROSS) + 0.5) * DY_M
    return 0.2 + 0.1 * np.cos(np.pi * y)


def _reference(alpha: float) -> NDArray[np.float64]:
    """du/dt = d/dy(nu du/dy) - g n^2 u|u| / h^(4/3) across the channel, in float64."""
    u = _start()
    dt = 1e-3
    for _ in range(round(RUN_S / dt)):
        nu = alpha * np.sqrt(G) * MANNING * np.abs(u) * DEPTH_M ** (5.0 / 6.0)
        flux = np.r_[0.0, 0.5 * (nu[1:] + nu[:-1]) * np.diff(u) / DY_M, 0.0]
        u = u + dt * (np.diff(flux) / DY_M - G * MANNING**2 * u * np.abs(u) / DEPTH_M ** (4 / 3))
    return u


def _profile(tmp_path: Path, alpha: float, name: str = "shear") -> NDArray[np.float64]:
    """u across the middle of a closed channel, before the ends' waves reach it."""
    mesh = tmp_path / f"{name}-{alpha}.parquet"
    _write_mesh(CHANNEL, mesh)
    depth = np.full(ALONG * ACROSS, DEPTH_M, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh),
            manning_n=MANNING,
            output_interval_s=RUN_S,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            initial_state_source={
                "h": depth,
                "hu": np.repeat(_start(), ALONG).astype(np.float32),
                "hv": np.zeros_like(depth),
            },
            initial_state_order="original",
            eddy_alpha=alpha,
        )
    )
    workflow.prepare()
    result = workflow.run([SimulationPhase(RUN_S, [])])
    centre = workflow.geom.world_centroid
    middle = np.abs(centre[:, 0] - 0.5 * CHANNEL.length_m) < CHANNEL.dx_m
    assert result.hu_final is not None
    u: NDArray[np.float32] = result.hu_final[middle] / result.h_final[middle]
    order = np.argsort(centre[middle, 1], kind="stable")
    return u[order].astype(np.float64).reshape(ACROSS, -1).mean(axis=1)


def test_the_kernels_take_the_term_and_zero_leaves_them_alone() -> None:
    for source, anchor in (
        (FUSED_RESIDENT_GLSL, EDDY_FLUX_ANCHOR),
        (FUSED_RESIDENT_COMP_GLSL, EDDY_FLUX_ANCHOR),
        (CFL_EDGE_GATHER_GLSL, EDDY_CFL_ANCHOR),
    ):
        assert source.count(anchor) == 1
        assert with_eddy(source, 0.0) == source
        viscous = with_eddy(source, 1.0)
        assert viscous.count("float eddy_rate(") == 1
        assert viscous.count("eddy_rate(cL, cR") == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"eddy_alpha": -1.0}, "must not be negative"),
        ({"eddy_alpha": 1.0, "scheme": "muscl_heun"}, "fv1_heun"),
        ({"eddy_alpha": 1.0, "solver_impl": "baseline"}, "gpu_resident_batch"),
        ({"eddy_alpha": 1.0, "deterministic": False}, "deterministic"),
    ],
)
def test_a_configuration_without_the_kernels_is_refused(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        WorkflowConfig(
            mesh_source="unused.parquet",
            manning_n=0.03,
            output_interval_s=1.0,
            dt_max=1.0,
            cfl_interval=1,
            **options,
        )


@requires_vulkan
@pytest.mark.slow  # 2.2 to 2.8 s
@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_a_shear_layer_spreads_at_the_closures_rate(tmp_path: Path, alpha: float) -> None:
    expected = _reference(alpha)
    u = _profile(tmp_path, alpha)
    # The layer's contrast is what the viscosity acts on; friction alone keeps most of it.
    assert np.ptp(u) == pytest.approx(np.ptp(expected), rel=0.02)
    assert np.abs(u - expected).max() < 0.01 * expected.max()


@requires_vulkan
@pytest.mark.slow  # 2.4 s
def test_repeat_runs_with_viscosity_are_bit_identical(tmp_path: Path) -> None:
    first, second = (_profile(tmp_path, 1.0, name) for name in ("a", "b"))
    assert first.tobytes() == second.tobytes()


@requires_vulkan
@pytest.mark.slow  # 6.1 s
def test_a_strong_viscosity_stays_stable_from_the_first_step(tmp_path: Path) -> None:
    """A run that starts moving: nu dt/dy^2 is far past 1/4 at the wave-speed bound alone."""
    u = _profile(tmp_path, 60.0)
    assert np.ptp(u) < 1e-3
    assert u.mean() == pytest.approx(_start().mean(), rel=0.03)
