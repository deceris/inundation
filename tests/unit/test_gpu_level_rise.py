# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""The level-rise driver on the GPU-resident solver (needs Vulkan).

A frame per step of the reference level, written in the mesh file's cell order; the
volume in the frames against the volume put in; ground behind a sill; a restart.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely

from inundation.level_rise import (
    LevelRiseConfig,
    LevelRiseResult,
    read_frames,
    restart_state,
    run_level_rise,
)
from inundation.workflow import PolygonSource, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

pytestmark = requires_vulkan

X0, Y0 = 368_000.0, 5_673_000.0
NX, NY, DX = 30, 6, 10.0
STEP = 0.1
# 0.1 m in 100 s, looked at every 5 s.
RATE_M_PER_H = 3.6
RISE_PER_WINDOW = 0.005
# The water of the first three columns.
SOURCE = PolygonSource(
    1.0, [[(X0, Y0), (X0 + 3 * DX, Y0), (X0 + 3 * DX, Y0 + NY * DX), (X0, Y0 + NY * DX)]]
)


def _slope(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Flat water at 0 m over the first three columns, then ground rising to 1.3 m."""
    return np.maximum(0.0, (x - 3 * DX) / (NX * DX - 3 * DX) * 1.35)


def _sill(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """A 0.55 m sill across the mesh at columns 14 and 15, flat ground at 0 m beyond."""
    return np.where((x > 14 * DX) & (x < 16 * DX), 0.55, 0.0)


def _write_mesh(path: Path, bed_of_x: Callable[[NDArray[np.float64]], NDArray[np.float64]]) -> Path:
    """A grid of square cells whose file rows are in a scrambled order."""
    i, j = np.meshgrid(np.arange(NX), np.arange(NY))
    order = np.random.default_rng(5).permutation(NX * NY)
    x, y = X0 + i.ravel()[order] * DX, Y0 + j.ravel()[order] * DX
    bed = bed_of_x(x + 0.5 * DX - X0)
    cells = [shapely.box(cx, cy, cx + DX, cy + DX) for cx, cy in zip(x, y, strict=True)]
    pq.write_table(
        pa.table(
            {
                "id": pa.array(np.arange(NX * NY) + 1000, pa.int32()),
                "z_mean": pa.array(bed, pa.float64()),
                "geometry": pa.array([bytes(shapely.to_wkb(cell)) for cell in cells], pa.binary()),
            }
        ),
        path,
    )
    return path


def _workflow(mesh: Path, initial_state: dict[str, object] | None = None) -> SWEWorkflow:
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh),
            manning_n=0.03,
            output_interval_s=1.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            initial_state_source=initial_state,
            initial_state_order="original",
        )
    )
    workflow.prepare()
    return workflow


def _run(workflow: SWEWorkflow, out: Path, **settings: Any) -> LevelRiseResult:
    return run_level_rise(
        workflow,
        LevelRiseConfig(
            sources=[SOURCE],
            output_dir=out,
            rise_rate_m_per_h=RATE_M_PER_H,
            level_step_m=STEP,
            progress=False,
            max_wall_s=120.0,
            **settings,
        ),
    )


def _file_bed(mesh: Path) -> NDArray[np.float64]:
    return pq.read_table(mesh).column("z_mean").to_numpy()


def test_a_frame_per_step_of_level_until_every_cell_is_wet(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _slope)
    out = tmp_path / "run"

    result = _run(_workflow(mesh), out)

    frames = read_frames(out)
    assert result.stop_reason == "all_wet"
    assert result.frames == len(frames) == len(list(out.glob("frame_*.npy")))
    assert [frame["frame"] for frame in frames] == list(range(len(frames)))
    assert frames[0]["trigger"] == "start"
    assert frames[0]["level_m"] == 0.0
    assert frames[0]["wet_cells"] == 0

    # Every multiple of the step from 0.1 m is passed by its own frame, just above it.
    level_frames = [frame for frame in frames if frame["trigger"] == "level"]
    levels = np.array([frame["level_m"] for frame in level_frames])
    assert len(levels) >= 12
    np.testing.assert_array_equal(np.floor(levels / STEP + 1e-6), np.arange(1, len(levels) + 1))
    assert (levels - np.floor(levels / STEP + 1e-6) * STEP < 1.5 * RISE_PER_WINDOW).all()
    assert (np.diff([frame["level_m"] for frame in frames]) < STEP + 1.5 * RISE_PER_WINDOW).all()
    assert np.all(np.diff([frame["t_s"] for frame in frames]) > 0.0)
    # No cell that was wet rose much more than the reference level did.
    assert max(frame["rise_max_m"] for frame in level_frames[1:]) < STEP + 0.05

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["cells"] == NX * NY
    assert run["source_cells"] == 3 * NY
    assert run["settings"]["level_step_m"] == STEP

    # Arrays are in the file's row order: the bed is the file's, and the water of a
    # late frame lies on it, a few centimetres lower up the slope it is still climbing.
    bed = np.load(out / "bed.npy")
    np.testing.assert_allclose(bed, _file_bed(mesh), atol=1e-6)
    late = level_frames[9]
    depth = np.load(out / late["file"])
    assert depth.dtype == np.float32
    wet = depth > 0.02
    assert int(wet.sum()) > 3 * NY
    np.testing.assert_allclose((depth + bed)[wet], late["level_m"], atol=0.06)
    assert (bed[~wet] > late["level_m"] - 0.08).all()


def test_the_volume_in_the_frames_is_the_volume_put_in(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _slope)
    out = tmp_path / "run"

    result = _run(_workflow(mesh), out, top_level_m=0.6)

    assert result.stop_reason == "top_level"
    assert 0.6 <= result.level_m < 0.6 + 1.5 * RISE_PER_WINDOW
    assert result.volume_injected_m3 == pytest.approx(result.volume_final_m3, rel=1e-5)
    for frame in read_frames(out)[1:]:
        assert frame["volume_m3"] == pytest.approx(frame["injected_m3"], rel=1e-5)
        depth = np.load(out / frame["file"]).astype(np.float64)
        assert float(depth.sum()) * DX * DX == pytest.approx(frame["volume_m3"], rel=1e-5)
    # The discharge is 1 mm/s over the area that was wet when its window began.
    frames = read_frames(out)
    source_area = 3 * NY * DX * DX
    for frame in frames[1:]:
        assert 1e-3 * source_area * (1 - 1e-6) <= frame["discharge_m3s"]
        assert frame["discharge_m3s"] <= 1e-3 * frame["wet_area_m2"] * (1 + 1e-6)
    assert frames[-1]["discharge_m3s"] > 2.0 * frames[1]["discharge_m3s"]


def test_ground_behind_a_sill_gets_its_own_frames_when_asked(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _sill)

    _run(_workflow(mesh), tmp_path / "plain", top_level_m=0.9)
    _run(
        _workflow(mesh),
        tmp_path / "local",
        top_level_m=0.9,
        local_rise_m=STEP,
        local_rise_area_m2=2 * DX * DX,
    )

    plain = read_frames(tmp_path / "plain")
    local = read_frames(tmp_path / "local")
    # Water over the sill fills the far side faster than the reference level rises.
    assert {frame["trigger"] for frame in plain} == {"start", "level"}
    assert max(frame["rise_max_m"] for frame in plain[2:]) > 2.0 * STEP
    assert sum(frame["trigger"] == "local" for frame in local) >= 2
    assert len(local) > len(plain)
    assert max(frame["rise_p99_m"] for frame in local[2:]) < max(
        frame["rise_p99_m"] for frame in plain[2:]
    )


def test_a_run_restarts_from_its_last_frame(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _slope)
    out = tmp_path / "run"
    first = _run(_workflow(mesh), out, top_level_m=0.3)

    with pytest.raises(FileExistsError, match="continue_run"):
        _run(_workflow(mesh), out, top_level_m=0.6)
    second = _run(_workflow(mesh, restart_state(out)), out, top_level_m=0.6, continue_run=True)

    frames = read_frames(out)
    assert second.frames == len(frames) > first.frames
    assert [frame["frame"] for frame in frames] == list(range(len(frames)))
    assert np.all(np.diff([frame["t_s"] for frame in frames]) > 0.0)
    assert frames[first.frames]["t_s"] > first.sim_s
    assert second.stop_reason == "top_level"
    assert second.volume_injected_m3 == pytest.approx(second.volume_final_m3, rel=1e-4)
    levels = [frame["level_m"] for frame in frames if frame["trigger"] == "level"]
    np.testing.assert_array_equal(
        np.floor(np.array(levels) / STEP + 1e-6), np.arange(1, len(levels) + 1)
    )


def test_frames_in_centimetres_and_a_stop_at_a_size(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _slope)
    _run(_workflow(mesh), tmp_path / "metres", top_level_m=0.4)
    out = tmp_path / "cm"

    result = _run(_workflow(mesh), out, top_level_m=0.4, frame_format="int16_cm")

    frames = read_frames(out)
    assert result.stop_reason == "top_level"
    assert len(frames) == len(read_frames(tmp_path / "metres"))
    for frame, same in zip(frames, read_frames(tmp_path / "metres"), strict=True):
        with np.load(out / frame["file"]) as stored:
            depth_cm = stored["depth_cm"]
        assert depth_cm.dtype == np.int16
        metres = np.load(tmp_path / "metres" / same["file"])
        np.testing.assert_array_equal(depth_cm, np.rint(metres * 100.0))
    # The restart state keeps the full depth whatever the frames hold.
    state = restart_state(out)
    assert set(state) == {"h", "hu", "hv"}
    last = np.load(tmp_path / "metres" / read_frames(tmp_path / "metres")[-1]["file"])
    np.testing.assert_array_equal(np.asarray(state["h"]), last)

    capped = _run(_workflow(mesh), tmp_path / "capped", max_output_bytes=6000)
    assert capped.stop_reason == "max_output_bytes"
    assert 1 < capped.frames < result.frames
    stored = sum(entry.stat().st_size for entry in (tmp_path / "capped").iterdir())
    assert 6000 <= stored < 9500


def test_a_solver_failure_leaves_its_state_behind(tmp_path: Path) -> None:
    workflow = _workflow(_write_mesh(tmp_path / "mesh.parquet", _slope))
    solver: Any = workflow.solver
    run, calls = solver.run, [0]

    def run_then_fail(**arguments: Any) -> object:
        calls[0] += 1
        if calls[0] > 30:
            raise RuntimeError("no time progress")
        return run(**arguments)

    solver.run = run_then_fail
    with pytest.raises(RuntimeError, match="no time progress"):
        _run(workflow, tmp_path / "run")

    with np.load(tmp_path / "run" / "failed_state.npz") as failed:
        assert float(failed["t_start_s"]) == 30 * 5.0
        assert failed["h"].shape == failed["hu"].shape == failed["hv"].shape == (NX * NY,)
        assert float(failed["h"].max()) > 0.1


def test_flagged_cells_of_the_mesh_file_are_the_source(tmp_path: Path) -> None:
    mesh = _write_mesh(tmp_path / "mesh.parquet", _slope)
    # The same three columns of water as SOURCE, as flags in the file's row order.
    flags = _file_bed(mesh) == 0.0
    assert int(flags.sum()) == 3 * NY

    _run(_workflow(mesh), tmp_path / "rings", top_level_m=0.3)
    by_flag = run_level_rise(
        _workflow(mesh),
        LevelRiseConfig(
            source_cells=flags,
            output_dir=tmp_path / "flags",
            rise_rate_m_per_h=RATE_M_PER_H,
            top_level_m=0.3,
            progress=False,
            max_wall_s=120.0,
        ),
    )

    assert by_flag.stop_reason == "top_level"
    rings, flagged = read_frames(tmp_path / "rings"), read_frames(tmp_path / "flags")
    assert len(rings) == len(flagged)
    for ring_frame, flag_frame in zip(rings, flagged, strict=True):
        np.testing.assert_array_equal(
            np.load(tmp_path / "rings" / ring_frame["file"]),
            np.load(tmp_path / "flags" / flag_frame["file"]),
        )
    run = json.loads((tmp_path / "flags" / "run.json").read_text(encoding="utf-8"))
    assert run["source_cells"] == 3 * NY

    with pytest.raises(ValueError, match="source_cells must be"):
        run_level_rise(
            _workflow(mesh),
            LevelRiseConfig(
                source_cells=flags[:-1], output_dir=tmp_path / "bad", rise_rate_m_per_h=1.0
            ),
        )
    with pytest.raises(ValueError, match="sources or source_cells"):
        LevelRiseConfig(output_dir=tmp_path / "none", rise_rate_m_per_h=1.0)
