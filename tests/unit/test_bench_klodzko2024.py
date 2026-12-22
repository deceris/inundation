# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""CPU checks of the Kłodzko 2024 harness: scores, transect, inflow series and phases."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
import shapely

from inundation.bench import klodzko2024 as k
from inundation.workflow import Inflow, NormalDepth, SimulationPhase

if TYPE_CHECKING:
    from pathlib import Path


def test_contingency_by_area() -> None:
    sim = np.array([True, True, False, False])
    obs = np.array([True, False, True, False])
    area = np.array([1.0, 2.0, 3.0, 4.0])
    s = k.contingency(sim, obs, area)
    assert s["hit_rate"] == pytest.approx(1 / 4)
    assert s["false_alarm_ratio"] == pytest.approx(2 / 3)
    assert s["csi"] == pytest.approx(1 / 6)


def test_transect_lengths_only_inside_the_line() -> None:
    cells = np.array(
        [shapely.box(0, 0, 10, 10), shapely.box(10, 0, 30, 10), shapely.box(0, 20, 5, 30)]
    )
    assert k.transect_lengths(cells, 5.0, 0.0, 25.0) == pytest.approx([10.0, 15.0, 0.0])


def test_hold_last_fills_forward_and_refuses_a_leading_gap() -> None:
    assert k.hold_last(np.array([1.0, np.nan, 3.0, np.nan])) == pytest.approx([1, 1, 3, 3])
    with pytest.raises(ValueError, match="starts without"):
        k.hold_last(np.array([np.nan, 1.0]))


def test_series_at_is_the_trapezoid_of_the_linear_series() -> None:
    hours = [k.START, k.START + timedelta(hours=1)]
    q = np.array([0.0, 60.0])
    assert k.series_at(hours, q, k.START, k.START + timedelta(minutes=30)) == pytest.approx(15.0)


def test_phases_split_at_the_s1_time_and_carry_every_stretch() -> None:
    n = int((k.END - k.START) / timedelta(hours=1)) + 1
    hours = [k.START + timedelta(hours=i) for i in range(n)]
    cols = {"a": np.full(n, 10.0), "b": np.full(n, 2.0)}
    edges = [
        {"kind": "Inflow", "name": "in", "column": "a", "plus_column": "b", "energy_slope": 0.001},
        {"kind": "NormalDepth", "name": "out", "slope": 0.002},
    ]
    points = [{"name": "p", "column": "b", "xy": (1.0, 2.0), "radius_m": 3.0}]
    schedule, cuts = k.phases(hours, cols, edges, points)
    assert k.S1_TIME in cuts
    assert sum(p.duration_s for p in schedule) == pytest.approx((k.END - k.START).total_seconds())
    assert schedule[0].boundaries["in"] == Inflow(12.0, 0.001)
    assert schedule[0].boundaries["out"] == NormalDepth(0.002)
    assert schedule[0].sources[0].discharge_m3s == pytest.approx(2.0)


def test_imgw_daily_reads_the_nested_quoting_and_the_hydrological_year(tmp_path: Path) -> None:
    rows = [
        '"150160150,BYSTRZYCA,Bystrzyca (1214),""2024"",""11"",""13"",77,4.000,,""09"""',
        '"150160150,BYSTRZYCA,Bystrzyca (1214),""2024"",""11"",""14"",117,12.000,,""09"""',
        '"150160999,OTHER,X,""2024"",""11"",""14"",1,99.000,,""09"""',
    ]
    path = tmp_path / "codz.csv"
    path.write_text("\n".join(rows) + "\n", encoding="cp1250")
    noon13 = k.START + timedelta(hours=12)
    q = k.imgw_daily(path, "150160150", [noon13, noon13 + timedelta(hours=12)])
    assert q == pytest.approx([4.0, 8.0])


def test_split_segments_keeps_whole_phases_within_the_limit() -> None:
    hour = SimulationPhase(3600.0, [])
    parts = k.split_segments([hour] * 13 + [SimulationPhase(60.0, [])])
    assert [len(p) for p in parts] == [6, 6, 2]
    assert sum(len(p) for p in parts) == 14


def test_run_segments_joins_saved_segments_with_each_time_once(tmp_path: Path) -> None:
    n = 3
    np.savez(
        tmp_path / "geometry.npz",
        xy=np.zeros((n, 2)),
        zb=np.zeros(n),
        area=np.ones(n),
        perm=np.arange(n),
    )
    # Two 6 h segments; each repeats a time (an output tick on a phase end), the second
    # starts with the first's last time.
    for j, times in enumerate(([0.0, 1800.0, 1800.0, 3600.0], [3600.0, 5400.0, 5400.0])):
        t = np.array(times)
        h = np.arange(t.size, dtype=np.float32)[:, None] * np.ones(n, np.float32) + 10 * j
        np.savez(
            tmp_path / f"segment-{j:03d}.npz",
            t=t,
            h=h,
            hv=h,
            h_final=h[-1],
            hu_final=h[-1],
            hv_final=h[-1],
            wall_s=1.0,
            steps=1,
            injected=0.0,
            volume_final=0.0,
            clamp=0.0,
            out_outlet=np.array([5.0]),
        )
    seg = k.run_segments([SimulationPhase(3600.0, [])] * 12, tmp_path)
    assert seg.t.tolist() == [0.0, 1800.0, 3600.0, 5400.0]
    assert seg.depth[:, 0].tolist() == [0.0, 1.0, 3.0, 11.0]
    assert seg.totals["boundary_volumes_m3"] == {"outlet": [10.0]}
