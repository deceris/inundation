# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the measured velocities of EA Test 6A read from figures.

No GPU and no download: the PDF drawing-command reader, a made-up vector chart, the
diamond finder on a made-up raster, the measured file round trip, the 2 s window bands,
and the harness placing a made-up run in them. The documents themselves are fetched by
``just benchmark-data ea-test6a-lab``; a test on them runs only when they are there.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.dambreak_building import (
    GAUGE_NAMES,
    envelope_values,
    lab_velocity_series,
    lab_velocity_windows,
)
from inundation.bench.ea6a_lab_velocity import (
    DIAMOND,
    EA_CHARTS,
    IMPACT_SOURCE,
    MEASURED_CSV,
    Measured,
    RasterChart,
    VectorChart,
    chart_series,
    dataset_dir,
    diamond_centres,
    ensure_measured,
    lab_point,
    load_measured,
    measured_bands,
    pdf_streams,
    raster_series,
    resample_line,
    speed_from_components,
    stroked_paths,
    write_measured,
)
from inundation.bench.external_data import MissingDataError

if TYPE_CHECKING:
    from pathlib import Path


def _grid(chart: VectorChart) -> str:
    lines = ["0 0 0 RG"]
    for k in range(5):
        y = chart.y0 + k * (chart.y1 - chart.y0) / 4
        lines.append(f"{chart.x0} {y} m {chart.x1} {y} l")
    for k in range(7):
        x = chart.x0 + k * (chart.x1 - chart.x0) / 6
        lines.append(f"{x} {chart.y0} m {x} {chart.y1} l")
    lines.append("S")
    return "\n".join(lines)


CHART = VectorChart("G3", "u", 1, "Fig 14", "p. 10", 100.0, 400.0, 100.0, 300.0)


def _point(t: float, v: float) -> str:
    x = CHART.x0 + t / 30.0 * (CHART.x1 - CHART.x0)
    y = CHART.y0 + (v + 1.0) / 4.0 * (CHART.y1 - CHART.y0)
    return f"{x} {y}"


def test_stroked_paths_keep_colour_skip_text_and_drop_fills() -> None:
    content = (
        b"BT /F1 1 Tf (S 1 2 l) Tj ET\n"
        b"0 0 1 RG 1 2 m 3 4 l 5 6 7 8 9 10 c S\n"
        b"/Cs8 CS 1 0 0 SCN 0 0 m 1 1 l s\n"
        b"0 0 1 RG 0 0 m 5 5 l f\n"
        b"0.5 G 2 2 m 3 3 l 4 4 m 6 6 l S\n"
    )
    paths = stroked_paths(content)
    assert paths == [
        ((0.0, 0.0, 1.0), [[(1.0, 2.0), (3.0, 4.0), (9.0, 10.0)]]),
        ((1.0, 0.0, 0.0), [[(0.0, 0.0), (1.0, 1.0)]]),
        ((0.5, 0.5, 0.5), [[(2.0, 2.0), (3.0, 3.0)], [(4.0, 4.0), (6.0, 6.0)]]),
    ]


def test_pdf_streams_inflates_flate_streams_by_object_number() -> None:
    body = zlib.compress(b"0 0 1 RG 1 2 m 3 4 l S")
    pdf = (
        b"%PDF-1.3\n7 0 obj\n<< /Length "
        + str(len(body)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + body
        + b"\nendstream\nendobj\n8 0 obj\n<< /Length 3 >>\nstream\nabc\nendstream\nendobj\n"
    )
    streams = pdf_streams(pdf)
    assert list(streams) == [7]
    assert streams[7][1] == b"0 0 1 RG 1 2 m 3 4 l S"


def test_a_chart_gives_its_blue_line_in_data_units_inside_its_box() -> None:
    content = "\n".join(
        [
            _grid(CHART),
            f"0 0 1 RG {_point(4.0, 1.0)} m {_point(5.0, 1.5)} l {_point(6.0, 0.5)} l S",
            f"{_point(6.0, 0.5)} m {_point(7.0, 0.0)} l S",
            # another colour, and a blue line outside the box (a legend)
            f"1 0 0 RG {_point(5.0, 2.0)} m {_point(6.0, 2.0)} l S",
            "0 0 1 RG 450 200 m 480 200 l S",
        ]
    ).encode()
    series = chart_series(stroked_paths(content), CHART)
    np.testing.assert_allclose(series[:, 0], [4.0, 5.0, 6.0, 7.0])
    np.testing.assert_allclose(series[:, 1], [1.0, 1.5, 0.5, 0.0])


def test_a_chart_without_its_grid_is_refused() -> None:
    content = f"0 0 1 RG {_point(4.0, 1.0)} m {_point(5.0, 1.5)} l S".encode()
    with pytest.raises(ValueError, match="grid not found"):
        chart_series(stroked_paths(content), CHART)


def _figure(chart: RasterChart, centres: list[tuple[int, int]]) -> np.ndarray[Any, Any]:
    image = np.full((chart.height, chart.width, 3), 255, dtype=np.uint8)
    image[[chart.y0, chart.y1], chart.x0 : chart.x1 + 1] = 0
    image[chart.y1 : chart.y0 + 1, [chart.x0, chart.x1]] = 0
    for row, col in centres:
        for dr, dc in DIAMOND:
            image[row + dr, col + dc] = (255, 0, 255)
    return image


def test_diamonds_are_found_and_a_thick_line_is_not() -> None:
    mask = np.zeros((40, 60), dtype=np.bool_)
    for dr, dc in DIAMOND:
        mask[10 + dr, 10 + dc] = True
    mask[25:29, 5:55] = True  # a line four pixels thick
    rows, cols = diamond_centres(mask)
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(10, 10)]


def test_a_raster_chart_maps_diamonds_to_time_and_speed_and_skips_the_legend() -> None:
    chart = EA_CHARTS[0]
    # 15 s and 1.25 m/s, then a diamond in the legend box and one after 30 s.
    col = round(chart.x0 + 15.0 / 60.0 * (chart.x1 - chart.x0))
    row = round(chart.y0 - 1.25 / chart.v_max * (chart.y0 - chart.y1))
    late = round(chart.x0 + 45.0 / 60.0 * (chart.x1 - chart.x0))
    image = _figure(chart, [(row, col), (100, 900), (700, late)])
    series = raster_series(image, chart)
    assert series.shape == (1, 2)
    assert series[0, 0] == pytest.approx(15.0, abs=0.07)
    assert series[0, 1] == pytest.approx(1.25, abs=0.004)


def test_resampling_leaves_gaps_out_and_speed_needs_both_components() -> None:
    t = np.array([0.0, 1.0, 1.1, 3.0, 3.2])
    value = np.array([0.0, 1.0, 1.0, 3.0, 3.0])
    grid, out = resample_line(t, value, step=0.1)
    assert not ((grid > 1.15) & (grid < 2.95)).any()  # the 1.9 s gap
    np.testing.assert_allclose(out[grid <= 1.0 + 1e-9], grid[grid <= 1.0 + 1e-9])
    tu, tv = np.arange(0.0, 2.01, 0.25), np.arange(1.0, 4.01, 0.25)
    u = Measured("IMPACT", "G3", "u", tu, np.full(tu.size, 3.0))
    v = Measured("IMPACT", "G3", "v", tv, np.full(tv.size, 4.0))
    ts, speed = speed_from_components(u, v)
    assert ts.min() == pytest.approx(1.0)
    assert ts.max() == pytest.approx(2.0)
    np.testing.assert_allclose(speed, 5.0)


def _measured() -> list[Measured]:
    t = np.arange(5.0, 30.0 + 1e-9, 0.1)
    rng = np.random.default_rng(0)
    return [
        Measured("IMPACT", "G3", "u", t, 1.0 + 0.1 * np.sin(t)),
        Measured("IMPACT", "G3", "v", t, 0.0 * t),
        Measured("EA", "G2", "speed", rng.uniform(2.0, 30.0, 400), np.full(400, 0.5)),
    ]


def test_the_measured_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / MEASURED_CSV
    write_measured(path, _measured())
    back = load_measured(path)
    assert [(m.source, m.gauge, m.component) for m in back] == [
        ("IMPACT", "G3", "u"),
        ("IMPACT", "G3", "v"),
        ("EA", "G2", "speed"),
    ]
    np.testing.assert_allclose(back[0].value_ms, _measured()[0].value_ms, atol=1e-4)


def test_bands_are_2s_windows_of_the_measured_spread_where_it_was_measured() -> None:
    bands = measured_bands(_measured())
    g3 = [b for b in bands if b.point == lab_point(IMPACT_SOURCE, "G3")]
    # G3 is drawn from 5 s: windows 6-8 to 28-30 for u, v and speed (4-6 is 50 % covered).
    for quantity in ("mean_u_ms", "mean_v_ms", "mean_speed_ms"):
        windows = [(b.t_from_s, b.t_s) for b in g3 if b.quantity == quantity]
        assert windows[0] == (6.0, 8.0)
        assert windows[-1] == (28.0, 30.0)
    u = next(b for b in g3 if b.quantity == "mean_u_ms")
    assert 0.9 < u.low < u.reference < u.high < 1.1
    assert u.reference_name == "UCL median"
    ea = [b for b in bands if b.point == "G2 EA"]
    assert len(ea) == 14
    assert all(b.low == b.high == 0.5 for b in ea)


def _fake_run(scheme: str, speed: float) -> dict[str, Any]:
    times = np.arange(0.0, 31.0, 0.1)
    n = len(GAUGE_NAMES)
    u = np.full((times.size, n), speed)
    v = np.zeros((times.size, n))
    return {
        "scheme": scheme,
        "times_s": times,
        "level_m": np.zeros((times.size, n)),
        "speed_ms": np.hypot(u, v),
        "u_ms": u,
        "v_ms": v,
        "cross_sections": {},
    }


def test_a_run_is_placed_in_the_measured_bands_and_scored_by_window() -> None:
    bands = measured_bands(_measured())
    windows = lab_velocity_windows(bands, envelope_values(_fake_run("muscl_heun", 1.0), bands))
    assert len(windows) == len(bands)
    series = {(r["point"], r["quantity"]): r for r in lab_velocity_series(windows)}
    g3u = series[("G3 IMPACT", "mean_u_ms")]
    assert g3u["windows"] == 12
    assert g3u["rms_ms"] < 0.1
    g2 = series[("G2 EA", "mean_speed_ms")]
    assert g2["bias_ms"] == pytest.approx(0.5)
    assert g2["outside"] == g2["windows"]


def test_without_the_documents_the_measured_file_asks_for_the_fetch(tmp_path: Path) -> None:
    with pytest.raises(MissingDataError, match="benchmark-data ea-test6a-lab"):
        ensure_measured(tmp_path)


@pytest.mark.skipif(
    not (dataset_dir() / "Isolated_building_benchmark.pdf").exists(),
    reason="run `just benchmark-data ea-test6a-lab` first",
)
def test_the_fetched_documents_give_every_measured_series() -> None:
    from inundation.bench.ea6a_lab_velocity import EA_PDF, EA_ZIP, IMPACT_PDF, extract

    folder = dataset_dir()
    ea = folder / EA_PDF
    if not ea.exists():
        import zipfile

        with zipfile.ZipFile(folder / EA_ZIP) as archive:
            ea_bytes = archive.read(EA_PDF)
    else:
        ea_bytes = ea.read_bytes()
    series = {
        (m.source, m.gauge, m.component): m
        for m in extract((folder / IMPACT_PDF).read_bytes(), ea_bytes)
    }
    assert set(series) == {("IMPACT", g, c) for g in ("G3", "G4", "G5") for c in ("u", "v")} | {
        ("EA", "G2", "speed"),
        ("EA", "G4", "speed"),
    }
    # The jet at G2 runs at about 2.2 m/s before the jump comes back (report p. 72).
    g2 = series[("EA", "G2", "speed")]
    assert 2.1 < float(np.median(g2.value_ms[(g2.t_s > 3.0) & (g2.t_s < 9.0)])) < 2.35
    # G4's diamonds in the EA figure and the IMPACT ADV line are the same record.
    assert series[("EA", "G4", "speed")].t_s.min() == pytest.approx(
        series[("IMPACT", "G4", "u")].t_s.min(), abs=0.2
    )
