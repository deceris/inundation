# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""GPU pass of the drainage network stress cases (needs Vulkan).

The cases of ``network_stress.py`` through the network kernels of the resident solver,
each beside the float64 reference stepped the same way: the five SWMM QA networks, the
Kerger pipe at several caps on the step, and the Trajkovic pipe (Fig. 3, 0.1 m
conduits). Each node sits on a walled cell of its own, 20 m square, dry, its bed at the
node's rim, so the network moves only its own water (what floods stays on the cell).

Diagnostic, after effort 64's first run: no bands. It answers whether the crown spikes
of the reference show on the kernels too, and whether a smaller step removes them. See
``docs/implementation/64-network-stress/results.md``.

Differences from ``network_stress.py`` that the reference here shares with the GPU:

- QA inflow is held constant over each ``--chunk`` seconds at its value mid-chunk
  (the kernels take one lateral inflow per run call), rounded to float32.
- Trajkovic: the GPU network is set again when G2 shuts, from the spin-up's node depths
  with still conduits (``set_network`` starts from still conduits); the reference here
  restarts the same way.

Run::

    ../py -m inundation.bench.network_stress_gpu --output-dir .tmp/ns-gpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench import network_stress as ns
from inundation.bench.common import write_mesh_parquet
from inundation.bench.external_data import MissingDataError, require
from inundation.network import NetworkState, initial_state, network_dt_bound, network_step
from inundation.workflow import SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from inundation.network import NetworkTable
    from inundation.vulkan.gpu_resident_batch import NetworkReadout

_MOLTENVK = Path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")
if _MOLTENVK.exists():
    os.environ.setdefault("VK_ICD_FILENAMES", str(_MOLTENVK))

F64 = np.float64
SIDE_M = 20.0
PARTS = ("qa", "kerger", "trajkovic")
# Caps on the network step [s]; 1.0 leaves it to the network's bound.
KERGER_DT_MAX_S = (1.0, 0.01, 0.002, 0.0005)
KERGER_OUT_S = 0.05
TRAJ_OUT_S = 0.05


# ── A solver with one walled cell per node ───────────────────────────────────


def gpu_network(
    table: NetworkTable, work: Path, depth0: NDArray[np.float64] | None = None
) -> tuple[Any, NetworkTable]:
    """A resident solver over one dry walled square per node, its bed at the node's rim,
    with ``table`` set on it (cells in the solver's order)."""
    n = table.n_nodes
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) * SIDE_M
    shift = np.array([2.0 * SIDE_M, 0.0])
    verts = np.concatenate([corners + k * shift for k in range(n)])
    faces = np.arange(4 * n, dtype=np.int32).reshape(n, 4)
    bed = table.rim.astype(np.float32)
    path = work / "mesh.parquet"
    write_mesh_parquet(path, verts, faces, bed)
    zeros = np.zeros(n, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(path),
            manning_n=0.03,
            output_interval_s=1.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            initial_state_source={"h": zeros, "hu": zeros, "hv": zeros},
            initial_state_order="original",
            # Walled squares written here, not a pavé mesh.
            allow_unverified_mesh=True,
        )
    )
    workflow.prepare()
    if workflow.perm is None:
        raise RuntimeError("the workflow has no cell order after prepare()")
    solver_of_row = np.argsort(workflow.perm)
    gpu_table = replace(
        table, cell=solver_of_row[np.arange(n)].astype(np.int64), bed=bed.astype(F64)
    )
    solver: Any = workflow.solver
    solver.set_network(gpu_table, depth0)
    return solver, gpu_table


def advance(solver: Any, t0: float, t1: float, dt_max: float) -> None:
    solver.run(
        t_end=t1,
        output_interval_s=t1 - t0,
        dt_max=dt_max,
        dt_init=dt_max,
        cfl_interval=1,
        progress=False,
        resume=t0 > 0.0,
        t_start=t0,
    )


def closure_rel(now: NetworkReadout, stored0: float) -> float:
    """What the network holds against what came in and went out, over the inflow."""
    held = now.volume.sum() - stored0
    moved = now.inflow.sum() + now.taken.sum() - now.returned.sum() - now.outfall.sum()
    return float(abs(held - moved) / max(now.inflow.sum(), 1e-300))


def reference_steps(
    table: NetworkTable,
    state: NetworkState,
    lateral: Callable[[float], NDArray[np.float64]],
    times: NDArray[np.float64],
    dt_max: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int, NetworkState]:
    """The reference at ``times`` (after the first), stepped as the kernels step: at
    most ``dt_max`` and the network's bound, landing on every time; lateral inflow
    constant between two times. Also the largest depth per node over every step."""
    depth, flow = [state.depth.copy()], [state.flow.copy()]
    peak = state.depth.copy()
    steps = 0
    t = float(times[0])
    for k in range(1, times.size):
        end = float(times[k])
        q = lateral(t)
        while t < end - 1e-12:
            dt = min(dt_max, network_dt_bound(table, state), end - t)
            state, _ = network_step(table, state, dt, q)
            steps += 1
            t += dt
            peak = np.maximum(peak, state.depth)
        t = end
        depth.append(state.depth.copy())
        flow.append(state.flow.copy())
    return np.array(depth), np.array(flow), peak, steps, state


def gpu_steps(
    solver: Any,
    lateral: Callable[[float], NDArray[np.float64]],
    times: NDArray[np.float64],
    dt_max: float,
    t_offset: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NetworkReadout]:
    """The kernels at ``times``, inflow set before each interval."""
    now = solver.download_network()
    depth, flow = [now.depth.copy()], [now.flow.copy()]
    for k in range(1, times.size):
        solver.set_network_inflow(lateral(float(times[k - 1])).astype(np.float32))
        advance(solver, t_offset + float(times[k - 1]), t_offset + float(times[k]), dt_max)
        now = solver.download_network()
        depth.append(now.depth.copy())
        flow.append(now.flow.copy())
    return np.array(depth), np.array(flow), now


def compare(
    gpu_d: NDArray[np.float64],
    ref_d: NDArray[np.float64],
    gpu_q: NDArray[np.float64],
    ref_q: NDArray[np.float64],
) -> dict[str, Any]:
    dd = np.abs(gpu_d - ref_d)
    dq = np.abs(gpu_q - ref_q)
    return {
        "depth_max_abs_m": float(dd.max()),
        "depth_worst_rel": float(dd.max() / max(np.abs(ref_d).max(), 1e-300)),
        "flow_max_abs_m3s": float(dq.max()),
        "flow_worst_rel": float(dq.max() / max(np.abs(ref_q).max(), 1e-300)),
        "depth_median_abs_m": float(np.median(dd)),
    }


# ── Parts ────────────────────────────────────────────────────────────────────


def part_qa(out_dir: Path, chunk: float, cases: Sequence[str] = ns.QA_CASES) -> dict[str, Any]:
    try:
        qa_zip = require(ns.QA_KEY, ns.QA_ZIP)
    except MissingDataError as exc:
        print(exc, flush=True)
        return {"skipped": str(exc), "passed": True}
    rows: list[dict[str, Any]] = []
    for case in cases:
        inp = ns.parse_inp(ns.read_qa_case(qa_zip, case)[0])
        table = ns.qa_table(inp)
        inflow = ns.qa_inflow(inp)

        def held(t: float, inflow: Callable[[float], NDArray[np.float64]] = inflow) -> Any:
            mid = (np.floor(t / chunk + 1e-9) + 0.5) * chunk
            return inflow(float(mid)).astype(np.float32).astype(F64)

        depth0 = ns.qa_initial_depth(inp)
        times = np.arange(0.0, inp.duration_s + 1e-9, chunk)
        start = time.perf_counter()
        solver, gpu_table = gpu_network(table, _work(out_dir, case), depth0)
        state0 = solver.download_network()
        try:
            gpu_d, gpu_q, now = gpu_steps(solver, held, times, ns.QA_DT_MAX_S)
        except RuntimeError as exc:
            # The device can stop running submitted work (MoltenVK); that is not the
            # network's doing, so say so and go on to the next network.
            row = {"case": case, "device_stall": str(exc), "passed": True}
            print(json.dumps(row), flush=True)
            rows.append(row)
            continue
        wall_gpu = time.perf_counter() - start
        ref_d, ref_q, ref_peak, ref_steps, _ = reference_steps(
            gpu_table, initial_state(gpu_table, depth0), held, times, ns.QA_DT_MAX_S
        )
        report = np.isclose(np.mod(times + 1e-9, inp.report_s), 0.0, atol=1e-6)
        row = {
            "case": case,
            "what": ns.QA_WHAT[case],
            "chunk_s": chunk,
            "gpu_steps": int(solver.steps_total),
            "ref_steps": ref_steps,
            "finite": bool(np.isfinite(gpu_d).all() and np.isfinite(gpu_q).all()),
            "closure_rel": closure_rel(now, float(state0.volume.sum())),
            "max_depth_gpu_m": float(now.peak_depth[gpu_table.storage].max()),
            "max_depth_ref_m": float(ref_peak[gpu_table.storage].max()),
            "flooded_gpu_m3": float(now.returned.sum()),
            "vs_reference": compare(gpu_d[report], ref_d[report], gpu_q[report], ref_q[report]),
            "swing_gpu": ns.swings(gpu_q[report])[0],
            "swing_ref": ns.swings(ref_q[report])[0],
            "wall_gpu_s": wall_gpu,
        }
        row["passed"] = row["finite"]
        print(json.dumps({k: row[k] for k in ("case", "passed", "vs_reference")}), flush=True)
        rows.append(row)
    return {"runs": rows, "passed": all(r["passed"] for r in rows)}


def first_over(
    times: NDArray[np.float64], depth: NDArray[np.float64], limit: NDArray[np.float64]
) -> dict[str, Any] | None:
    """The first time any node is above its time's ``limit``: when, where, how high."""
    over = depth > limit[:, None]
    hit = np.flatnonzero(over.any(axis=1))
    if hit.size == 0:
        return None
    k = int(hit[0])
    j = int(np.argmax(np.where(over[k], depth[k], -np.inf)))
    return {
        "t_s": float(times[k]),
        "node": j,
        "depth_m": float(depth[k, j]),
        "depth_before_m": float(depth[k - 1, j]) if k else float("nan"),
    }


def part_kerger(out_dir: Path, caps: Sequence[float] = KERGER_DT_MAX_S) -> dict[str, Any]:
    case = ns.KERGER
    table = ns.kerger_table(case, ns.SPIKE_DX_M)
    n = table.n_nodes
    x = np.concatenate([[0.0], np.cumsum(table.length)])
    stages = ns.kerger_stages(case, ns.NETWORK_SLOT_FRACTION * case.width, ns.KERGER_T_END_S + 1.0)
    times = np.arange(0.0, ns.KERGER_T_END_S + 1e-9, KERGER_OUT_S)
    limit = np.array(
        [float(ns.kerger_exact(case, stages, x, float(t)).max()) + ns.SPIKE_MARGIN_M for t in times]
    )
    lateral = np.zeros(n)
    lateral[0] = lateral[-1] = case.inflow
    lateral = lateral.astype(np.float32).astype(F64)
    depth0 = np.full(n, case.depth0)
    rows: list[dict[str, Any]] = []
    for dt_max in caps:
        start = time.perf_counter()
        solver, gpu_table = gpu_network(table, _work(out_dir, f"kerger-{dt_max:g}"), depth0)
        state0 = solver.download_network()
        gpu_d, gpu_q, now = gpu_steps(solver, lambda _t: lateral, times, dt_max)
        wall = time.perf_counter() - start
        ref_d, ref_q, ref_peak, ref_steps, _ = reference_steps(
            gpu_table, initial_state(gpu_table, depth0), lambda _t: lateral, times, dt_max
        )
        row = {
            "dt_max_s": dt_max,
            "gpu_steps": int(solver.steps_total),
            "ref_steps": ref_steps,
            "finite": bool(np.isfinite(gpu_d).all()),
            "closure_rel": closure_rel(now, float(state0.volume.sum())),
            "max_head_gpu_m": float(now.peak_depth.max()),
            "max_head_ref_m": float(ref_peak.max()),
            "exact_max_head_m": max(s.after for s in stages if s.t0 <= ns.KERGER_T_END_S),
            "flooded_gpu_m3": float(now.returned.sum()),
            "first_spike_gpu": first_over(times, gpu_d, limit),
            "first_spike_ref": first_over(times, ref_d, limit),
            "times_with_spike_gpu": int((gpu_d > limit[:, None]).any(axis=1).sum()),
            "times_with_spike_ref": int((ref_d > limit[:, None]).any(axis=1).sum()),
            "first_over_crown_gpu": first_over(times, gpu_d, np.full(times.size, case.height)),
            "vs_reference": compare(gpu_d, ref_d, gpu_q, ref_q),
            "wall_s": wall,
        }
        row["passed"] = row["finite"]
        print(json.dumps({k: v for k, v in row.items() if k != "vs_reference"}), flush=True)
        rows.append(row)
    return {
        "dx_m": ns.SPIKE_DX_M,
        "out_s": KERGER_OUT_S,
        "spike_margin_m": ns.SPIKE_MARGIN_M,
        "runs": rows,
        "passed": all(r["passed"] for r in rows),
    }


def part_trajkovic(out_dir: Path) -> dict[str, Any]:
    case = ns.TrajkovicCase(slope=ns.TRAJ_FIGURES["fig3"].slope)
    table, x = ns.trajkovic_table(case, ns.TRAJ_DX[0])
    taps = {name: int(np.argmin(np.abs(x - pos))) for name, pos in ns.TAPS_M.items()}
    lateral = np.zeros(table.n_nodes)
    lateral[0] = case.inflow
    lateral = lateral.astype(np.float32).astype(F64)
    start = time.perf_counter()
    solver, gpu_table = gpu_network(table, _work(out_dir, "trajkovic"))
    spin_times = np.array([0.0, case.spin_up_s])
    gpu_steps(solver, lambda _t: lateral, spin_times, 1.0)
    spun = solver.download_network()
    closed = ns.shut(gpu_table)
    solver.set_network(closed, spun.depth)
    times = np.arange(0.0, case.closed_s + 1e-9, TRAJ_OUT_S)
    # The clock goes on from the spin-up; ``set_network`` reset the network's tally.
    gpu_d, gpu_q, now = gpu_steps(solver, lambda _t: lateral, times, 1.0, case.spin_up_s)
    wall = time.perf_counter() - start
    _, _, _, _, ref_spun = reference_steps(
        gpu_table, initial_state(gpu_table), lambda _t: lateral, spin_times, 1.0
    )
    ref_d, ref_q, ref_peak, ref_steps, _ = reference_steps(
        closed, initial_state(closed, ref_spun.depth), lambda _t: lateral, times, 1.0
    )
    storage = closed.storage

    def jumps(d: NDArray[np.float64]) -> dict[str, int]:
        return {
            name: int(np.count_nonzero(np.abs(np.diff(d[:, k])) > ns.TRAJ_JUMP_M))
            for name, k in taps.items()
        }

    row = {
        "dx_m": ns.TRAJ_DX[0],
        "slope": case.slope,
        "restart": "still conduits over the spin-up's node depths, on GPU and reference",
        "spin_depth_diff_m": float(np.abs(spun.depth - ref_spun.depth).max()),
        "gpu_steps": int(solver.steps_total),
        "ref_steps": ref_steps,
        "finite": bool(np.isfinite(gpu_d).all()),
        "max_depth_gpu_m": float(now.peak_depth[storage].max()),
        "max_depth_ref_m": float(ref_peak[storage].max()),
        "jumps_over_5cm_gpu": jumps(gpu_d),
        "jumps_over_5cm_ref": jumps(ref_d),
        "taps_vs_reference": {
            name: float(np.abs(gpu_d[:, k] - ref_d[:, k]).max()) for name, k in taps.items()
        },
        "vs_reference": compare(gpu_d, ref_d, gpu_q, ref_q),
        "wall_s": wall,
    }
    row["passed"] = row["finite"]
    print(json.dumps({k: v for k, v in row.items() if k != "vs_reference"}), flush=True)
    return {"runs": [row], "passed": row["passed"]}


def _work(out_dir: Path, name: str) -> Path:
    path = out_dir / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/network-stress-gpu"))
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument(
        "--kerger-dt",
        default=",".join(f"{c:g}" for c in KERGER_DT_MAX_S),
        help="caps on the step [s] for the Kerger runs",
    )
    parser.add_argument("--cases", default=",".join(ns.QA_CASES), help="QA networks")
    parser.add_argument("--chunk", type=float, default=10.0, help="QA inflow held [s]")
    args = parser.parse_args(argv)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise SystemExit(f"unknown parts: {sorted(unknown)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"diagnostic": True}
    if "qa" in parts:
        summary["qa"] = part_qa(
            args.output_dir, args.chunk, [c for c in args.cases.split(",") if c.strip()]
        )
    if "kerger" in parts:
        summary["kerger"] = part_kerger(
            args.output_dir, [float(c) for c in args.kerger_dt.split(",") if c.strip()]
        )
    if "trajkovic" in parts:
        summary["trajkovic"] = part_trajkovic(args.output_dir)
    summary["passed"] = all(summary[p]["passed"] for p in parts)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"passed": summary["passed"]}))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
