"""Fill a closed basin at a steady rise and write a frame at every step of water level.

The run is read by water level, not by time. The driver advances the solver in short
windows, sets the discharge of each window from the wet area so the level rises at a
given rate, and writes the depth of every cell each time the reference level has
risen another ``level_step_m``. Frames go to disk as they come.

The reference level is the area-weighted mean water surface over the source cells.
A mean over a fixed body of water follows the volume in it, so a wave crossing the
basin moves it far less than it moves any one cell.

Source groups are river systems that connect only outside the mesh. Before each climb
of one level step the inflow is split between them by the volume the ground nearest to
each, wet or about to be, needs to reach the next level, so they rise together; see
``LevelRiseConfig.source_groups``.

Output, in ``LevelRiseConfig.output_dir``:

- ``run.json``: the settings, the cell count and the file names.
- ``bed.npy``: bed elevation per cell [m], float32.
- ``frame_NNNNN.npy``: depth per cell [m], float32. With ``frame_format="int16_cm"``
  it is ``frame_NNNNN.npz`` instead, compressed, holding ``depth_cm``: depth in whole
  centimetres, int16.
- ``frames.jsonl``: one JSON object per frame, appended when the frame is written.
- ``state.npz``: depth and momentum at the last frame, float32, for a restart.
- ``failed_state.npz``: only if the solver raised: what it held then, and the time the
  window began.

Every per-cell array is in the mesh file's cell order. Water level is depth plus bed.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .workflow import (
    SimulationPhase,
    Source,
    SWEWorkflow,
    _build_phase_source_rate,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import BinaryIO

    from numpy.typing import NDArray

FORMAT_VERSION = 1
RUN_FILE = "run.json"
BED_FILE = "bed.npy"
FRAMES_FILE = "frames.jsonl"
STATE_FILE = "state.npz"
FAILED_STATE_FILE = "failed_state.npz"
FRAME_FORMATS = ("float32", "int16_cm")
CM_PER_M = 100.0
# Windows per level step when ``window_s`` is not given.
WINDOWS_PER_STEP = 20
SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class LevelRiseConfig:
    """Settings of one level-rise run.

    sources:            where the water goes in. Their discharges are shares of the
                        total, which the driver sets; equal discharges mean equal shares.
    source_cells:       instead of ``sources``, or as well: one flag per cell in the
                        mesh file's cell order, such as a column of the mesh. The
                        flagged cells take water in proportion to their areas, and
                        together count as one more source of share 1.
    source_groups:      instead of ``sources`` and ``source_cells``: one integer per
                        cell in the mesh file's cell order, 0 for no source, 1..k for
                        the river system the cell belongs to. Before each climb of one
                        level step every cell the climb covers (wet, or with its bed
                        below the next level) goes to the group nearest to it through
                        such cells, and each group gets the volume its cells need to
                        reach the next level, spread over its source cells by
                        area. A group that lags gets more, so all groups rise together,
                        also where they touch through a narrow channel. One group is
                        the same as ``source_cells``.
    group_band_m:       with ``source_groups``, count toward a group's need only the
                        cells whose surface is no more than this below the group's
                        river level (the mean surface of its wet source cells), so a
                        polder filling slowly far below the river does not pull the
                        inflow to the group it touches. None counts every cell.
    output_dir:         where the frames go. Must hold no earlier run unless
                        ``continue_run`` is set.
    rise_rate_m_per_h:  how fast the reference level should rise.
    level_step_m:       a frame is written each time the reference level passes a
                        multiple of this.
    top_level_m:        stop when the reference level reaches it. None stops when
                        every cell is wet.
    window_s:           simulated time between looks at the level. None takes a
                        twentieth of the time one step should last.
    wet_depth_m:        a cell counts as wet above this depth.
    local_rise_m:       with ``local_rise_area_m2``, also write a frame when cells that
                        were wet at the last frame, this much area of them, have risen
                        more than ``local_rise_m`` since. Catches ground that fills
                        faster than the reference level, at the cost of more frames.
    max_discharge_m3s:  upper limit of the total discharge.
    max_sim_s:          stop after this much simulated time.
    max_wall_s:         stop after this much wall time.
    max_output_bytes:   stop once the files in ``output_dir`` take more than this.
    frame_format:       "float32", or "int16_cm" for compressed whole centimetres,
                        which holds depths to 327.67 m.
    continue_run:       append to the run in ``output_dir``. The workflow must have
                        been prepared from ``restart_state(output_dir)``.
    """

    output_dir: str | os.PathLike[str]
    rise_rate_m_per_h: float
    sources: Sequence[Source] = ()
    source_cells: NDArray[np.bool_] | None = None
    source_groups: NDArray[np.integer[Any]] | None = None
    group_band_m: float | None = None
    level_step_m: float = 0.1
    top_level_m: float | None = None
    window_s: float | None = None
    wet_depth_m: float = 0.01
    local_rise_m: float | None = None
    local_rise_area_m2: float | None = None
    max_discharge_m3s: float | None = None
    max_sim_s: float | None = None
    max_wall_s: float | None = None
    max_output_bytes: int | None = None
    frame_format: str = "float32"
    continue_run: bool = False
    progress: bool = True

    def __post_init__(self) -> None:
        if not self.sources and self.source_cells is None and self.source_groups is None:
            raise ValueError("sources, source_cells or source_groups are required")
        if self.source_groups is not None and (self.sources or self.source_cells is not None):
            raise ValueError("source_groups go alone, without sources or source_cells")
        if self.group_band_m is not None and self.source_groups is None:
            raise ValueError("group_band_m needs source_groups")
        for name in ("rise_rate_m_per_h", "level_step_m", "wet_depth_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        for name in ("window_s", "max_discharge_m3s", "max_sim_s", "max_wall_s", "group_band_m"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be positive, got {value}")
        if self.max_output_bytes is not None and self.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be positive")
        if self.frame_format not in FRAME_FORMATS:
            raise ValueError(f"frame_format must be one of {FRAME_FORMATS}")
        if (self.local_rise_m is None) != (self.local_rise_area_m2 is None):
            raise ValueError("local_rise_m and local_rise_area_m2 go together")
        if self.local_rise_m is not None and self.local_rise_m <= 0.0:
            raise ValueError(f"local_rise_m must be positive, got {self.local_rise_m}")
        if self.local_rise_area_m2 is not None and self.local_rise_area_m2 < 0.0:
            raise ValueError("local_rise_area_m2 must not be negative")


@dataclass(frozen=True)
class LevelRiseResult:
    """What a level-rise run did. The frames themselves are in ``output_dir``."""

    output_dir: Path
    # Frames in output_dir, earlier runs' included.
    frames: int
    level_m: float
    sim_s: float
    wall_s: float
    steps_total: int
    volume_final_m3: float
    # Volume the sources put in, earlier runs' included.
    volume_injected_m3: float
    # "top_level", "all_wet", "max_sim_s", "max_wall_s" or "max_output_bytes".
    stop_reason: str


def read_frames(output_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The frame records of a run, in order."""
    path = Path(os.fspath(output_dir)) / FRAMES_FILE
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def restart_state(output_dir: str | os.PathLike[str]) -> dict[str, object]:
    """The state at a run's last frame as ``WorkflowConfig.initial_state_source``.

    Use it with ``initial_state_order="original"``. With ``continue_run=True`` and the
    same ``output_dir`` the run carries on where it stopped; with another
    ``output_dir`` a new run starts from that state.
    """
    with np.load(Path(os.fspath(output_dir)) / STATE_FILE) as state:
        return {key: state[key] for key in ("h", "hu", "hv")}


def nearest_group(
    group_of: NDArray[np.integer[Any]],
    wet: NDArray[np.bool_],
    edge_cell_l: NDArray[np.integer[Any]],
    edge_cell_r: NDArray[np.integer[Any]],
) -> NDArray[np.int64]:
    """Per cell, the group nearest to it through wet cells sharing an edge; 0 for none.

    A source cell belongs to its own group, wet or dry. The groups grow from their wet
    source cells all at once, one ring of wet cells per round, so each wet cell goes to
    the group that reaches it in the fewest edges; a tie goes to the smaller group id.
    ``edge_cell_r`` is negative on a boundary edge. Each round looks only at the
    neighbours of the last ring, so the whole search passes each wet edge twice.
    """
    owner = np.asarray(group_of, dtype=np.int64).copy()
    left = np.asarray(edge_cell_l, dtype=np.int64)
    right = np.asarray(edge_cell_r, dtype=np.int64)
    inside = right >= 0
    left, right = left[inside], right[inside]
    both_wet = wet[left] & wet[right]
    # The wet neighbours of each cell, grouped by cell.
    source = np.concatenate([left[both_wet], right[both_wet]])
    target = np.concatenate([right[both_wet], left[both_wet]])
    order = np.argsort(source, kind="stable")
    neighbour = target[order]
    first = np.zeros(owner.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(source, minlength=owner.size), out=first[1:])
    # Dry source cells hold their group but pass it on to no one.
    ring = np.flatnonzero((owner > 0) & wet)
    while ring.size:
        counts = first[ring + 1] - first[ring]
        total = int(counts.sum())
        if total == 0:
            break
        offset = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        reached = neighbour[np.repeat(first[ring], counts) + offset]
        by = np.repeat(owner[ring], counts)
        free = owner[reached] == 0
        reached, by = reached[free], by[free]
        if not reached.size:
            break
        # The smallest group id reaching a cell takes it.
        pick = np.lexsort((by, reached))
        reached, by = reached[pick], by[pick]
        new = np.ones(reached.size, dtype=bool)
        new[1:] = reached[1:] != reached[:-1]
        ring = reached[new]
        owner[ring] = by[new]
    return owner


@dataclass(frozen=True)
class GroupSplit:
    """How the inflow of one climb is shared between source groups."""

    # Share per cell, summing to 1; nonzero only on source cells.
    cell_shares: NDArray[np.float64]
    # Share per group id.
    group_shares: dict[int, float]
    # True when the wet water of two groups touches. The split is by need all the same:
    # a narrow channel between them cannot carry enough to keep them level.
    joined: bool


def split_by_group(
    group_of: NDArray[np.integer[Any]],
    depth: NDArray[np.floating[Any]],
    bed: NDArray[np.floating[Any]],
    area: NDArray[np.floating[Any]],
    edge_cell_l: NDArray[np.integer[Any]],
    edge_cell_r: NDArray[np.integer[Any]],
    target_level: float,
    wet_depth: float,
    band: float | None = None,
) -> GroupSplit:
    """The inflow split for the climb to ``target_level``.

    group_of:   per cell, 0 for no source, else its group id.
    depth, bed: per cell [m]; the water surface is their sum.
    area:       per cell [m^2].

    The cells the climb covers are the wet cells and the cells with their bed below the
    target. Each of them that a group reaches through covered cells, and each source
    cell, goes to its nearest group (``nearest_group``); ground the climb floods counts
    from the start, so a group with more of it does not fall a step behind.
    With ``band``, a group's cells whose surface lies more than ``band`` below its river
    level (the mean surface of its wet source cells, or the target if none is wet) do
    not count. Each group gets the volume its cells need to reach the target, plus 1 m^3 so that a
    group already there keeps a trickle, spread over its source cells by area. A group
    that lags needs more and gets more, so the levels pull together. One group gets
    everything, spread by area as ``source_cells`` would be, to the last bit.
    """
    ids = [int(g) for g in np.unique(group_of) if g > 0]
    area64 = np.asarray(area, dtype=np.float64)
    cell_shares = np.zeros(group_of.shape, dtype=np.float64)
    wet = depth > wet_depth
    # Ground below the target that the water reaches floods during the climb.
    covered = wet | (np.asarray(bed) < target_level)
    owner = nearest_group(group_of, covered, edge_cell_l, edge_cell_r)
    left = np.asarray(edge_cell_l, dtype=np.int64)
    right = np.asarray(edge_cell_r, dtype=np.int64)
    inside = right >= 0
    owner_l, owner_r = owner[left[inside]], owner[right[inside]]
    touching = wet[left[inside]] & wet[right[inside]] & (owner_l > 0) & (owner_r > 0)
    joined = bool((owner_l[touching] != owner_r[touching]).any())
    if len(ids) == 1:
        is_source = group_of > 0
        cell_shares[is_source] += area64[is_source] / area64[is_source].sum()
        cell_shares /= cell_shares.sum()
        return GroupSplit(cell_shares, {ids[0]: 1.0}, False)
    surface = np.asarray(bed, dtype=np.float64) + np.asarray(depth, dtype=np.float64)
    deficit = area64 * np.clip(target_level - surface, 0.0, None)
    need: dict[int, float] = {}
    for g in ids:
        cells = owner == g
        if band is not None:
            river = (group_of == g) & wet
            river_level = (
                float((surface[river] * area64[river]).sum() / area64[river].sum())
                if river.any()
                else target_level
            )
            cells &= surface >= river_level - band
        need[g] = float(deficit[cells].sum()) + 1.0
    total = sum(need.values())
    shares = {g: need[g] / total for g in ids}
    for g in ids:
        cells = group_of == g
        cell_shares[cells] = area64[cells] / area64[cells].sum() * shares[g]
    return GroupSplit(cell_shares, shares, joined)


def _write_whole(path: Path, save: Callable[[BinaryIO], None]) -> int:
    """Write whole or not at all, so a reader never sees half a file. Returns its size."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as out:
        save(out)
    partial.replace(path)
    return path.stat().st_size


def run_level_rise(workflow: SWEWorkflow, config: LevelRiseConfig) -> LevelRiseResult:
    """Fill the prepared ``workflow``'s mesh, writing a frame per step of water level."""
    geom, solver, perm, h_start = (
        workflow.geom,
        cast("Any", workflow.solver),
        workflow.perm,
        workflow.initial_depth,
    )
    if geom is None or solver is None or perm is None or h_start is None:
        raise RuntimeError("Workflow not prepared. Call prepare() first.")
    run_config = workflow.config

    area = geom.area.astype(np.float64)
    valid = geom.area > run_config.area_tol
    bed = geom.zb.astype(np.float64)
    n_valid = int(valid.sum())

    shares = _build_phase_source_rate(geom, SimulationPhase(1.0, config.sources), valid).astype(
        np.float64
    )
    flagged: NDArray[np.bool_] | None = None
    if config.source_cells is not None:
        flagged = np.asarray(config.source_cells)
        if flagged.dtype != np.bool_ or flagged.shape != (geom.N,):
            raise ValueError(f"source_cells must be {geom.N} booleans, one per cell of the mesh")
    # Group per cell in solver order, 0 off the sources; all 0 without groups.
    group_of = np.zeros(geom.N, dtype=np.int64)
    group_ids: list[int] = []
    if config.source_groups is not None:
        groups = np.asarray(config.source_groups)
        if (
            not np.issubdtype(groups.dtype, np.integer)
            or groups.shape != (geom.N,)
            or (groups < 0).any()
        ):
            raise ValueError(
                f"source_groups must be {geom.N} integers of 0 or more, one per cell of the mesh"
            )
        group_of = np.where(valid, groups[perm], 0).astype(np.int64)
        group_ids = [int(g) for g in np.unique(group_of) if g > 0]
        flagged = groups > 0
    if flagged is not None:
        # Solver cell i is file row perm[i].
        flagged = flagged[perm] & valid
        if flagged.any():
            shares[flagged] += area[flagged] / area[flagged].sum()
    if (shares < 0.0).any() or shares.sum() <= 0.0:
        raise ValueError("the sources select no cell, or their discharges are not positive")
    shares /= shares.sum()
    source_cells = shares > 0.0
    source_area = float(area[source_cells].sum())

    def reference_level(depth: NDArray[np.float32]) -> float:
        surface = bed[source_cells] + depth[source_cells]
        return float((surface * area[source_cells]).sum() / source_area)

    def group_levels(depth: NDArray[np.float32]) -> dict[str, float]:
        """The reference level of each group alone, by group id."""
        levels: dict[str, float] = {}
        for g in group_ids:
            cells = group_of == g
            surface = bed[cells] + depth[cells]
            levels[str(g)] = float((surface * area[cells]).sum() / area[cells].sum())
        return levels

    # The split of the climb under way; with fewer than two groups it never changes.
    split: GroupSplit | None = None

    def split_for(depth: NDArray[np.float32], target: float) -> GroupSplit:
        return split_by_group(
            group_of,
            depth,
            bed,
            area,
            geom.edge_cellL,
            geom.edge_cellR,
            target,
            config.wet_depth_m,
            config.group_band_m,
        )

    def to_file_order(values: NDArray[Any]) -> NDArray[np.float32]:
        out = np.empty(geom.N, dtype=np.float32)
        out[perm] = values
        return out

    root = Path(os.fspath(config.output_dir))
    root.mkdir(parents=True, exist_ok=True)
    frames_path = root / FRAMES_FILE
    frame_index = 0
    t_now = 0.0
    injected_m3 = 0.0
    if config.continue_run:
        last = read_frames(root)[-1]
        frame_index = int(last["frame"]) + 1
        t_now = float(last["t_s"])
        injected_m3 = float(last["injected_m3"])
    elif frames_path.exists():
        raise FileExistsError(f"{frames_path} holds an earlier run; set continue_run to add to it")
    else:
        bed_in_file_order = to_file_order(geom.zb)
        _write_whole(root / BED_FILE, lambda out: np.save(out, bed_in_file_order))
        settings = {
            key: value
            for key, value in asdict(config).items()
            if key not in ("sources", "source_cells", "source_groups", "output_dir")
        }
        group_cells = (
            {str(g): int((group_of == g).sum()) for g in group_ids}
            if config.source_groups is not None
            else None
        )
        (root / RUN_FILE).write_text(
            json.dumps(
                {
                    "format_version": FORMAT_VERSION,
                    "cells": geom.N,
                    "cell_order": "mesh file",
                    "bed_file": BED_FILE,
                    "state_file": STATE_FILE,
                    "frames_file": FRAMES_FILE,
                    "source_cells": int(source_cells.sum()),
                    "source_area_m2": source_area,
                    "source_groups": group_cells,
                    "settings": settings,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    step = config.level_step_m
    rate = config.rise_rate_m_per_h / SECONDS_PER_HOUR
    window_s = config.window_s if config.window_s is not None else step / rate / WINDOWS_PER_STEP
    wall_start = time.monotonic()
    output_bytes = sum(entry.stat().st_size for entry in root.iterdir() if entry.is_file())
    steps_before = int(getattr(solver, "steps_total", 0))

    def next_level_above(level: float) -> float:
        # A level within a millionth of a step of a multiple counts as on it.
        return (math.floor(level / step + 1e-6) + 1) * step

    def write_frame(
        depth: NDArray[np.float32],
        frame_depth: NDArray[np.float32] | None,
        level: float,
        discharge: float,
        trigger: str,
    ) -> None:
        nonlocal frame_index, output_bytes
        in_file_order = to_file_order(depth)
        if config.frame_format == "int16_cm":
            name = f"frame_{frame_index:05d}.npz"
            depth_cm = np.rint(np.minimum(in_file_order * CM_PER_M, np.iinfo(np.int16).max))
            output_bytes += _write_whole(
                root / name,
                lambda out: np.savez_compressed(out, depth_cm=depth_cm.astype(np.int16)),
            )
        else:
            name = f"frame_{frame_index:05d}.npy"
            output_bytes += _write_whole(root / name, lambda out: np.save(out, in_file_order))
        if frame_depth is not None:
            # The state replaces the one before, so it adds to the total only once.
            momentum = [to_file_order(solver.download_hu()), to_file_order(solver.download_hv())]
            state_path = root / STATE_FILE
            before = state_path.stat().st_size if state_path.exists() else 0
            output_bytes -= before
            output_bytes += _write_whole(
                state_path,
                lambda out: np.savez(out, h=in_file_order, hu=momentum[0], hv=momentum[1]),
            )
        wet = (depth > config.wet_depth_m) & valid
        precise = getattr(solver, "download_h_precise", None)
        # Before the first window the device still holds no state of this run.
        depth64 = (
            cast("NDArray[np.float64]", precise())
            if callable(precise) and frame_depth is not None
            else depth.astype(np.float64)
        )
        record: dict[str, Any] = {
            "frame": frame_index,
            "file": name,
            "level_m": level,
            "t_s": t_now,
            "trigger": trigger,
            "discharge_m3s": discharge,
            "wet_cells": int(wet.sum()),
            "wet_area_m2": float(area[wet].sum()),
            "volume_m3": float((depth64 * area).sum()),
            "injected_m3": injected_m3,
            "steps_total": int(getattr(solver, "steps_total", 0)),
            "wall_s": time.monotonic() - wall_start,
        }
        if split is not None:
            # The split of the climb from this frame on.
            record["group_levels_m"] = group_levels(depth)
            record["group_shares"] = {str(g): share for g, share in split.group_shares.items()}
            record["groups_joined"] = split.joined
        if frame_depth is not None:
            # Rise since the last frame, over the cells that were wet then.
            was_wet = (frame_depth > config.wet_depth_m) & valid
            rise = (depth - frame_depth)[was_wet]
            record["newly_wet_cells"] = int((wet & ~was_wet).sum())
            if rise.size:
                p99, p999 = np.percentile(rise, (99.0, 99.9)).tolist()
                record["rise_max_m"] = float(rise.max())
                record["rise_p99_m"] = p99
                record["rise_p999_m"] = p999
        with frames_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        if config.progress:
            by_group = ""
            if split is not None:
                levels = " ".join(f"{g}:{v:.3f}" for g, v in record["group_levels_m"].items())
                by_group = f" groups={levels}{' joined' if split.joined else ''}"
            sys.stdout.write(
                f"[level-rise] frame {frame_index} level={level:.3f} m t={t_now:.0f} s "
                f"Q={discharge:.1f} m3/s wet={record['wet_cells']}/{n_valid}{by_group} "
                f"({trigger}, wall={record['wall_s']:.0f} s)\n"
            )
            sys.stdout.flush()
        frame_index += 1

    depth = h_start.astype(np.float32)
    level = reference_level(depth)
    next_level = next_level_above(level)
    if config.source_groups is not None:
        split = split_for(depth, next_level)
        if len(group_ids) > 1:
            shares = split.cell_shares
    if not config.continue_run:
        write_frame(depth, None, level, 0.0, "start")
    frame_depth = depth
    first_window = True
    # The solver's clock starts at zero on a run's first window, so a continued run
    # keeps it apart from the run's time.
    t_origin = t_now
    stop_reason = ""

    while not stop_reason:
        wet = (depth > config.wet_depth_m) & valid
        discharge = rate * max(float(area[wet].sum()), source_area)
        if config.max_discharge_m3s is not None:
            discharge = min(discharge, config.max_discharge_m3s)
        source_rate = (shares * discharge).astype(np.float32)

        t_end = t_now + window_s
        try:
            solver.run(
                t_end=t_end - t_origin,
                output_interval_s=window_s,
                dt_max=run_config.dt_max,
                dt_init=run_config.dt_init,
                progress=False,
                source_rate=source_rate,
                resume=not first_window,
                t_start=t_now - t_origin,
                cfl_interval=run_config.cfl_interval,
            )
        except RuntimeError:
            # Keep what the solver held when it gave up, for whoever looks into it.
            failed = [to_file_order(solver.download_h())]
            failed += [to_file_order(solver.download_hu()), to_file_order(solver.download_hv())]
            _write_whole(
                root / FAILED_STATE_FILE,
                lambda out, failed=failed, t_start=t_now: np.savez(
                    out, h=failed[0], hu=failed[1], hv=failed[2], t_start_s=t_start
                ),
            )
            raise
        first_window = False
        injected_m3 += float(source_rate.astype(np.float64).sum()) * window_s
        t_now = t_end
        depth = cast("NDArray[np.float32]", solver.download_h()).copy()
        if not np.isfinite(depth).all():
            raise RuntimeError(f"depth is not finite at t={t_now:.1f} s, level {level:.3f} m")
        level = reference_level(depth)

        wet = (depth > config.wet_depth_m) & valid
        if config.top_level_m is not None and level >= config.top_level_m:
            stop_reason = "top_level"
        elif int(wet.sum()) == n_valid:
            stop_reason = "all_wet"
        elif config.max_sim_s is not None and t_now >= config.max_sim_s:
            stop_reason = "max_sim_s"
        elif config.max_wall_s is not None and time.monotonic() - wall_start >= config.max_wall_s:
            stop_reason = "max_wall_s"
        elif config.max_output_bytes is not None and output_bytes >= config.max_output_bytes:
            stop_reason = "max_output_bytes"

        trigger = ""
        if level >= next_level:
            trigger = "level"
        elif config.local_rise_m is not None and config.local_rise_area_m2 is not None:
            risen = (
                (frame_depth > config.wet_depth_m)
                & valid
                & (depth - frame_depth > config.local_rise_m)
            )
            if float(area[risen].sum()) > config.local_rise_area_m2:
                trigger = "local"
        if stop_reason and not trigger:
            trigger = "end"
        if trigger:
            climb_to = max(next_level, next_level_above(level))
            if split is not None and len(group_ids) > 1 and climb_to != next_level:
                split = split_for(depth, climb_to)
                shares = split.cell_shares
            write_frame(depth, frame_depth, level, discharge, trigger)
            frame_depth = depth
            next_level = climb_to

    return LevelRiseResult(
        output_dir=root,
        frames=frame_index,
        level_m=level,
        sim_s=t_now,
        wall_s=time.monotonic() - wall_start,
        steps_total=int(getattr(solver, "steps_total", 0)) - steps_before,
        volume_final_m3=float((depth.astype(np.float64) * area).sum()),
        volume_injected_m3=injected_m3,
        stop_reason=stop_reason,
    )
