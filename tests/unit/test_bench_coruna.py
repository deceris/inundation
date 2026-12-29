"""Tests for the A Coruña rain-street benchmark.

No GPU and no solver run: the assets, the mesh and its holes, the phases, and the
response timings on made-up series. The run itself is bench/coruna.py.
"""

from __future__ import annotations

import numpy as np

from inundation.bench.coruna import (
    DEFAULT_ASSET,
    RAIN_OFF_S,
    RAIN_ON_S,
    TESTS,
    build_mesh,
    load_assets,
    phases,
    response,
)


def test_the_assets_give_the_street_and_its_inlets() -> None:
    assets = load_assets(DEFAULT_ASSET)
    prescribed = build_mesh(assets, "prescribed")
    free = build_mesh(assets, "free")
    # the street polygon cut at the grate: about 49 m² of 5 cm cells
    assert 48.0 < prescribed.keep.sum() * prescribed.cell**2 < 50.0
    # each free inlet is a hole of 10 by 4 cells, the 0.5 m by 0.2 m grating
    assert prescribed.keep.sum() - free.keep.sum() == 4 * 40
    assert len(free.inlet_rings) == 4


def test_phases_rain_for_240_s_and_take_the_measured_inlet_flow() -> None:
    assets = load_assets(DEFAULT_ASSET)
    schedule = phases(assets, TESTS["T03"], "prescribed")
    starts = np.cumsum([0.0] + [p.duration_s for p in schedule[:-1]])
    raining = [s for s, p in zip(starts, schedule, strict=True) if p.rain_m_per_s > 0.0]
    assert (raining[0], raining[-1] + 5.0) == (RAIN_ON_S, RAIN_OFF_S)
    assert schedule[60].rain_m_per_s == 80.0 / 3.6e6
    # at steady rain the sinks take the measured inlets and manholes, about 1 L/s
    taken = -sum(s.discharge_m3s for s in schedule[60].sources)
    assert 0.9e-3 < taken < 1.1e-3
    # the free inlets take no prescribed flow: only the manhole covers are sinks
    assert len(phases(assets, TESTS["T03"], "free")[60].sources) == 4
    # Set 2 starts with a spin-up and has no manhole data
    spun = phases(assets, TESTS["T09"], "free")
    assert spun[0].duration_s == 600.0
    assert not spun[60].sources


def test_response_times_half_rise_and_half_fall() -> None:
    t = np.arange(600.0)
    y = np.where((t >= 150.0) & (t < 400.0), 2.0, 0.0)[:, None]
    r = response(y)
    assert r.rise[0] == 2.0
    assert (r.t_rise_s[0], r.t_fall_s[0]) == (150.0, 400.0)
