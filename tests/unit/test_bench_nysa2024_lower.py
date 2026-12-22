# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""CPU checks of the lower-Nysa 2024 harness."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import pytest

from inundation.bench import nysa2024_lower as lower

if TYPE_CHECKING:
    from pathlib import Path


def test_nysa_inflow_puts_the_peak_between_the_noons_either_side(tmp_path: Path) -> None:
    rows = [
        f'"150170060,NYSA,Nysa Kłodzka (12),""2024"",""09"",""{day}"",1,{q:.3f},,""09"""'
        for day, q in ((14, 200.0), (15, 700.0), (16, 740.0), (17, 530.0))
    ]
    path = tmp_path / "codz.csv"
    path.write_text("\n".join(rows) + "\n", encoding="cp1250")
    t_peak, q_peak = lower.NYSA_PEAK
    noon15 = t_peak.replace(hour=12, minute=30)
    hours = [noon15 + timedelta(hours=h) for h in (-24, 0, 4, 12, 24, 36)]
    q = lower.nysa_inflow(path, hours)
    # 16:30 is the peak; 12:30 lies on the line from noon (700) to it.
    assert q[2] == pytest.approx(q_peak)
    assert q[1] == pytest.approx(700.0 + (q_peak - 700.0) * 0.5 / 4.5)
    # Outside the two days around the peak, the daily series is unchanged.
    assert q[0] == pytest.approx(200.0 + (700.0 - 200.0) * 0.5 / 24)
    assert q[5] == pytest.approx(740.0 + (530.0 - 740.0) * 12.5 / 24)
