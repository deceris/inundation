"""Inundation tool — GPU-accelerated shallow water equation flood simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .atmosphere import Atmosphere, StormTrack
    from .workflow import (
        FreeOutflow,
        Inflow,
        NormalDepth,
        OpenBoundary,
        PointSource,
        PolygonSource,
        SimulationPhase,
        Stage,
        SWEWorkflow,
        Wall,
        WorkflowConfig,
        WorkflowResult,
        inflow_phases,
        stage_phases,
    )

__all__ = [
    "Atmosphere",
    "FreeOutflow",
    "Inflow",
    "NormalDepth",
    "OpenBoundary",
    "PointSource",
    "PolygonSource",
    "SWEWorkflow",
    "SimulationPhase",
    "Stage",
    "StormTrack",
    "Wall",
    "WorkflowConfig",
    "WorkflowResult",
    "inflow_phases",
    "stage_phases",
]

# Pure numpy: importing them does not load the solver.
_ATMOSPHERE_EXPORTS = frozenset({"Atmosphere", "StormTrack"})
_SOLVER_EXPORTS = frozenset(__all__) - _ATMOSPHERE_EXPORTS


def __getattr__(name: str) -> object:
    if name in _ATMOSPHERE_EXPORTS:
        from . import atmosphere

        return getattr(atmosphere, name)
    if name in _SOLVER_EXPORTS:
        from . import workflow  # pyright: ignore[reportMissingModuleSource]

        return getattr(workflow, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
