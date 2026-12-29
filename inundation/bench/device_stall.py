# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Reproducer for "the device no longer runs submitted work" (needs Vulkan).

One resident solver on one walled cell per node of a SWMM QA network (``--case``), dry,
``run()`` called in a loop of ``--chunk`` simulated seconds until ``--wall-s`` of wall
time, with the network (``--network on``, inflow held per chunk) or without it (only the
surface kernels on dry cells). Each stall is recorded: the call, the simulated time, the
wall time and the process's resident memory; with ``--recover`` a new solver (a new
``kp.Manager``, so a new ``VkDevice``) is built in the same process and the loop goes on.
At the end the GPU restarts the system logged during the run are read back with
``log show`` (macOS) and matched to the stalls.

See ``docs/implementation/66-gpu-device-stall/``.

Run::

    ../py -m inundation.bench.device_stall --case test2 --network on --wall-s 300
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench import network_stress as ns
from inundation.bench import network_stress_gpu as gpu
from inundation.bench.external_data import require
from inundation.network import empty_network

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

STALL_TEXT = "no longer runs submitted work"
RESTART_TEXT = "GPURestartBegin"
LOG_TIME = "%Y-%m-%d %H:%M:%S"


def rss_mb() -> float:
    """Resident memory of this process now [MB] (``ps``; ``ru_maxrss`` is only the peak)."""
    out = subprocess.run(  # noqa: S603
        ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=False,
    )
    return float(out.stdout.strip() or "nan") / 1024.0


def gpu_restarts(start: datetime, end: datetime) -> list[str]:
    """Times of the GPU restarts macOS logged between ``start`` and ``end``."""
    try:
        out = subprocess.run(  # noqa: S603
            [
                "/usr/bin/log",
                "show",
                "--start",
                start.strftime(LOG_TIME),
                "--end",
                end.strftime(LOG_TIME),
                "--predicate",
                f'eventMessage CONTAINS "{RESTART_TEXT}"',
                "--style",
                "compact",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_restarts(out.stdout)


def parse_restarts(text: str) -> list[str]:
    """The timestamps of the ``GPURestartBegin`` lines in compact ``log show`` output."""
    return [
        f"{m.group(1)} {m.group(2)}"
        for line in text.splitlines()
        if RESTART_TEXT in line
        and " kernel[" in line
        and (m := re.match(r"(\d{4}-\d\d-\d\d) (\S+)", line))
    ]


def build(
    case: str, network: bool, work: Path, steps_per_graph: int | None
) -> tuple[Any, Callable[[float], Any], float]:
    """A fresh solver on the case's cells; the held inflow; the case's duration."""
    inp = ns.parse_inp(ns.read_qa_case(require(ns.QA_KEY, ns.QA_ZIP), case)[0])
    table = ns.qa_table(inp)
    solver, _ = gpu.gpu_network(table, work, ns.qa_initial_depth(inp))
    inflow = ns.qa_inflow(inp)
    if not network:
        solver.set_network(empty_network())
    if steps_per_graph is not None:
        solver.steps_per_graph = steps_per_graph
    return solver, inflow, inp.duration_s


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/device-stall"))
    parser.add_argument("--case", default="test2", choices=ns.QA_CASES)
    parser.add_argument("--network", default="on", choices=("on", "off"))
    parser.add_argument("--chunk", type=float, default=10.0, help="simulated s per run()")
    parser.add_argument("--wall-s", type=float, default=300.0)
    parser.add_argument("--dt-max", type=float, default=1.0)
    parser.add_argument("--steps-per-graph", type=int, default=None)
    parser.add_argument("--recover", action="store_true", help="new solver after a stall")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    network = args.network == "on"
    started = datetime.now().astimezone()
    t_wall0 = time.monotonic()
    solver, inflow, duration = build(args.case, network, args.output_dir, args.steps_per_graph)
    calls, t, solvers = 0, 0.0, 1
    stalls: list[dict[str, Any]] = []
    call_wall: list[float] = []
    rss: list[tuple[int, float]] = [(0, rss_mb())]
    while time.monotonic() - t_wall0 < args.wall_s:
        if t + args.chunk > duration:
            t = 0.0
            solver, inflow, duration = build(
                args.case, network, args.output_dir, args.steps_per_graph
            )
            solvers += 1
        if network:
            mid = t + 0.5 * args.chunk
            q: NDArray[np.float64] = inflow(mid)
            solver.set_network_inflow(q.astype(np.float32))
        before = time.monotonic()
        try:
            gpu.advance(solver, t, t + args.chunk, args.dt_max)
        except RuntimeError as exc:
            if STALL_TEXT not in str(exc):
                raise
            stall = {
                "call": calls,
                "t_s": t,
                "wall_s": time.monotonic() - t_wall0,
                "clock": datetime.now().astimezone().strftime(LOG_TIME),
                "solver": solvers,
                "rss_mb": rss_mb(),
            }
            stalls.append(stall)
            print(json.dumps({"stall": stall}), flush=True)
            if not args.recover:
                break
            t = 0.0
            solver, inflow, duration = build(
                args.case, network, args.output_dir, args.steps_per_graph
            )
            solvers += 1
            continue
        call_wall.append(time.monotonic() - before)
        calls += 1
        t += args.chunk
        if calls % 200 == 0:
            rss.append((calls, rss_mb()))
            print(
                json.dumps({"calls": calls, "wall_s": round(time.monotonic() - t_wall0, 1)}),
                flush=True,
            )
    ended = datetime.now().astimezone()
    wall = time.monotonic() - t_wall0
    restarts = gpu_restarts(started, ended)
    summary = {
        "case": args.case,
        "network": network,
        "chunk_s": args.chunk,
        "dt_max_s": args.dt_max,
        "steps_per_graph": solver.steps_per_graph,
        "recover": args.recover,
        "started": started.strftime(LOG_TIME),
        "ended": ended.strftime(LOG_TIME),
        "wall_s": wall,
        "calls": calls,
        "solvers": solvers,
        "calls_per_s": calls / max(wall, 1e-9),
        "call_wall_ms_median": 1e3 * float(np.median(call_wall)) if call_wall else None,
        "rss_mb": rss,
        "stalls": stalls,
        "gpu_restarts": restarts,
        "env": {k: v for k, v in os.environ.items() if k.startswith("MVK_")},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in ("calls", "solvers", "wall_s", "stalls", "gpu_restarts")}
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
