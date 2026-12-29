# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""Eddy viscosity (WorkflowConfig.eddy_alpha, needs Vulkan): how fast a shear layer spreads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.bench.open_boundary import Channel, _flat, _write_mesh
from inundation.vulkan.shaders.resident import (
    EDDY_ANCHOR,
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


def _profile(tmp_path: Path, alpha: float) -> NDArray[np.float64]:
    """u across the middle of a closed channel, before the ends' waves reach it."""
    mesh = tmp_path / f"shear-{alpha}.parquet"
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
    for source in (FUSED_RESIDENT_GLSL, FUSED_RESIDENT_COMP_GLSL):
        assert source.count(EDDY_ANCHOR) == 1
        assert with_eddy(source, 0.0) == source


@requires_vulkan
@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_a_shear_layer_spreads_at_the_closures_rate(tmp_path: Path, alpha: float) -> None:
    expected = _reference(alpha)
    u = _profile(tmp_path, alpha)
    # The layer's contrast is what the viscosity acts on; friction alone keeps most of it.
    assert np.ptp(u) == pytest.approx(np.ptp(expected), rel=0.02)
    assert np.abs(u - expected).max() < 0.01 * expected.max()
