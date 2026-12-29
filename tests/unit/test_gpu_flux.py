# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""Face fluxes (WorkflowConfig.flux, needs Vulkan): rest, bounds, mass and repeat runs."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.bench.open_boundary import Channel, _bumpy, _flat, _write_mesh
from inundation.tuning import FLUXES
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan, slow_cases

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

    Bed = Callable[[NDArray[np.float64]], NDArray[np.float64]]

LENGTH_M = 1000.0
CELLS = 200
RUN_S = 40.0
LEVEL_M = 11.2


def _run(
    tmp_path: Path, flux: str, scheme: str, bed: Bed, depth: NDArray[np.float64], name: str
) -> tuple[NDArray[np.float64], float, float]:
    """Depth along the channel in order, the clamp mass and the relative volume change."""
    channel = Channel(LENGTH_M, CELLS, 2.0 * LENGTH_M / CELLS, bed, across=2)
    mesh = tmp_path / f"{name}-{flux}-{scheme}.parquet"
    _write_mesh(channel, mesh)
    zeros = np.zeros(depth.size, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh),
            manning_n=1e-6,
            output_interval_s=RUN_S,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            track_clamp_mass=True,
            initial_state_source={"h": depth.astype(np.float32), "hu": zeros, "hv": zeros},
            initial_state_order="original",
            scheme=scheme,
            flux=flux,
        )
    )
    workflow.prepare()
    result = workflow.run([SimulationPhase(RUN_S, [])])
    order = np.argsort(workflow.geom.world_centroid[:, 0], kind="stable")
    area = workflow.geom.area.astype(np.float64)
    h = result.h_final.astype(np.float64)
    h0 = result.snapshots[0].astype(np.float64)
    volume = float((h * area).sum()) / float((h0 * area).sum())
    clamp = float(np.asarray(workflow.solver.download_clamp_mass(), dtype=np.float64).sum())
    h = h[order]
    return 0.5 * (h[0::2] + h[1::2]), clamp, volume - 1.0


pytestmark = requires_vulkan


@pytest.mark.parametrize(
    ("flux", "scheme"),
    slow_cases(
        itertools.product(FLUXES, ["fv1_heun", "muscl_heun"]),
        ("hll", "muscl_heun"),  # 2.8 s
        ("rusanov", "fv1_heun"),  # 3.7 s
        ("rusanov", "muscl_heun"),  # 3.5 s
    ),
)
def test_a_lake_stays_at_rest_over_a_bumpy_bed(tmp_path: Path, flux: str, scheme: str) -> None:
    x = Channel(LENGTH_M, CELLS, 2.0 * LENGTH_M / CELLS, _bumpy, across=2).centres
    h, clamp, _ = _run(tmp_path, flux, scheme, _bumpy, np.maximum(LEVEL_M - _bumpy(x), 0.0), "lake")
    xs = (np.arange(CELLS) + 0.5) * LENGTH_M / CELLS
    assert np.abs(h + _bumpy(xs) - LEVEL_M)[h > 0.01].max() < 1e-5
    assert clamp == 0.0


@pytest.mark.parametrize("flux", slow_cases(FLUXES, "hll"))  # 2.1 s
def test_a_dam_break_keeps_its_depths_and_its_water(tmp_path: Path, flux: str) -> None:
    x = Channel(LENGTH_M, CELLS, 2.0 * LENGTH_M / CELLS, _flat, across=2).centres
    h, clamp, volume = _run(tmp_path, flux, "fv1_heun", _flat, np.where(x < 500.0, 2.0, 1.0), "dam")
    assert h.max() <= 2.0 + 1e-5
    assert h.min() >= 1.0 - 1e-5
    assert np.diff(h).max() < 2e-3
    assert abs(volume) < 1e-6
    assert clamp == 0.0


@pytest.mark.parametrize("flux", slow_cases(FLUXES, "hll", "hllc"))  # 2.5 s, 2.8 s
def test_repeat_runs_are_bit_identical(tmp_path: Path, flux: str) -> None:
    x = Channel(LENGTH_M, CELLS, 2.0 * LENGTH_M / CELLS, _flat, across=2).centres
    depth = 1.0 + 0.1 * np.exp(-(((x - 500.0) / 60.0) ** 2))
    runs = [_run(tmp_path, flux, "fv1_heun", _flat, depth, name)[0] for name in ("a", "b")]
    assert runs[0].tobytes() == runs[1].tobytes()


def test_an_unknown_flux_raises() -> None:
    with pytest.raises(ValueError, match="unsupported flux"):
        WorkflowConfig(
            mesh_source="unused.parquet",
            manning_n=0.03,
            output_interval_s=1.0,
            dt_max=1.0,
            cfl_interval=1,
            flux="roe",
        )
