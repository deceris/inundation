# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""The pass-timing debug mode of the GPU-resident backend (``INUNDATION_GPU_TIMESTAMPS``).

The bookkeeping runs on made-up timestamps; the last tests need Vulkan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

pytest.importorskip("kp")

from inundation.vulkan import gpu_resident_batch as grb
from inundation.workflow import Inflow, NormalDepth

from ._fixtures import requires_vulkan
from .test_gpu_open_boundaries import SLOPE, _bits, _phase, _workflow

if TYPE_CHECKING:
    from pathlib import Path

# Short enough for full graphs inside the helper's 5 s output windows.
GRAPH_STEPS = 2
LABELS = ["flux", "  barrier flux", "update"]
STEPS = 4


def _stamps(start: int, per_op: tuple[int, int, int] = (10, 1, 30)) -> list[int]:
    """Timestamps of one graph of STEPS steps: ctrl upload 5 ticks, download 7."""
    stamps = [start, start + 5]
    for _ in range(STEPS):
        for ticks in per_op:
            stamps.append(stamps[-1] + ticks)
    stamps.append(stamps[-1] + 7)
    return stamps


def _timing(monkeypatch: pytest.MonkeyPatch, warmup: int = 0) -> grb._PassTiming:
    monkeypatch.setattr(grb, "TIMING_WARMUP_GRAPHS", warmup)
    return grb._PassTiming(list(LABELS), run_steps_per_graph=STEPS)


def test_ticks_are_summed_per_label(monkeypatch: pytest.MonkeyPatch) -> None:
    timing = _timing(monkeypatch)
    timing.add(_stamps(1000), STEPS, STEPS, 1e-6)
    timing.add(_stamps(9000), STEPS, STEPS, 1e-6)
    assert timing.ticks == {"flux": 80, "  barrier flux": 8, "update": 240}
    assert (timing.graphs, timing.steps) == (2, 2 * STEPS)
    assert timing.span_ticks == 2 * (5 + STEPS * 41 + 7)
    report = timing.report()
    assert "8 steps in 2 graphs of 4" in report
    assert "note:" not in report


def test_warm_up_and_short_graphs_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    timing = _timing(monkeypatch, warmup=1)
    timing.add(_stamps(0, (999, 999, 999)), STEPS, STEPS, 1.0)  # warm-up
    timing.add(_stamps(0, (999, 999, 999)), STEPS - 1, STEPS, 1.0)  # ran into a stop
    assert timing.graphs == 0
    assert "no usable step graph" in timing.report()
    timing.add(_stamps(0), STEPS, STEPS, 1e-6)
    assert timing.ticks["update"] == 120


def test_a_wrapped_counter_drops_the_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    timing = _timing(monkeypatch)
    timing.add(_stamps(1000), STEPS, STEPS, 1e-6)
    wrapped = [t % (1 << 36) for t in _stamps((1 << 36) - 60)]
    assert min(wrapped) < wrapped[0]
    timing.add(wrapped, STEPS, STEPS, 1e-6)
    assert (timing.graphs, timing.wrapped) == (1, 1)
    assert timing.ticks == {"flux": 40, "  barrier flux": 4, "update": 120}
    assert "1 graphs left out" in timing.report()


def test_timestamps_above_the_signed_range_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    timing = _timing(monkeypatch)
    timing.add(_stamps((1 << 63) + 17), STEPS, STEPS, 1e-6)
    assert timing.ticks == {"flux": 40, "  barrier flux": 4, "update": 120}


def test_a_timestamp_count_that_does_not_match_the_labels_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timing = _timing(monkeypatch)
    with pytest.raises(RuntimeError, match="without a label"):
        timing.add([*_stamps(0), 99_999], STEPS, STEPS, 1e-6)


def test_the_report_says_when_a_timed_graph_is_shorter(monkeypatch: pytest.MonkeyPatch) -> None:
    timing = _timing(monkeypatch)
    timing.run_steps_per_graph = 200
    timing.add(_stamps(0), STEPS, STEPS, 1e-6)
    assert "a timed graph holds 4 steps, a run without timing 200" in timing.report()


@requires_vulkan
def test_timing_leaves_the_state_alone_and_names_every_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    phases = [_phase(Inflow(50.0, SLOPE), NormalDepth(SLOPE))]
    plain = _workflow(tmp_path, steps_per_graph=GRAPH_STEPS)
    assert plain.solver.pass_timing is None
    expected = plain.run(phases)

    monkeypatch.setenv(grb.TIMESTAMPS_ENV, "1")
    monkeypatch.setattr(grb, "TIMING_WARMUP_GRAPHS", 1)
    timed = _workflow(tmp_path, steps_per_graph=GRAPH_STEPS)
    result = timed.run(phases)
    assert _bits(result) == _bits(expected)
    assert result.steps_total == expected.steps_total

    timing = cast("grb._PassTiming", timed.solver.pass_timing)
    assert timing.graphs > 0
    assert timing.steps == GRAPH_STEPS * timing.graphs
    assert {"flux 0", "open tally 0", "update 1", "step control"} <= set(timing.labels)
    assert all(ticks >= 0 for ticks in timing.ticks.values())
    assert sum(timing.ticks.values()) > 0
    assert "[solver][timing]   open tally 0" in capsys.readouterr().out


@requires_vulkan
def test_an_operation_recorded_without_a_label_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(grb.TIMESTAMPS_ENV, "1")
    workflow = _workflow(tmp_path)
    solver = workflow.solver
    labelled = cast("Any", solver._record_step)

    def with_a_bare_record(seq: Any, use_source: bool) -> None:
        labelled(seq, use_source)
        seq.record(solver._barrier_dt)

    monkeypatch.setattr(solver, "_record_step", with_a_bare_record)
    with pytest.raises(RuntimeError, match="through _rec"):
        workflow.run([_phase(Inflow(50.0, SLOPE), NormalDepth(SLOPE))])
