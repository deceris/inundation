"""Figures of the validation report, drawn from a benchmark's own ``summary.json``.

A builder takes the parsed summary of one benchmark and returns figures as inline SVG.
It reads numbers from that summary only: no document, no other benchmark, no typed-in
value. When a field it needs is absent it returns a figure without a drawing and a note
that names the field, so the page says what is missing instead of showing nothing.

The drawings use the page's CSS classes (``s1`` to ``s3`` for the solver's runs, ``sref``
for a measured or exact value, ``sgrey`` for other published values, ``band`` for an
allowed range), so they follow the page in light and dark.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# The solver's runs take these classes in the order they first appear; a fourth run is
# not drawn and the figure's note says so.
RUN_CLASSES = ("s1", "s2", "s3")


@dataclass(frozen=True)
class Figure:
    """One figure: its SVG, or no SVG and a note saying which field was absent."""

    title: str
    svg: str = ""
    note: str = ""


@dataclass(frozen=True)
class Series:
    """Points of one name; ``kind`` is ``line``, ``points`` or ``both``."""

    name: str
    xs: Sequence[float]
    ys: Sequence[float]
    css: str = "s1"
    kind: str = "both"


@dataclass(frozen=True)
class Mark:
    """One value on a row of a range chart; ``shape`` is ``dot``, ``diamond`` or ``tick``."""

    name: str
    value: float
    css: str = "s1"
    shape: str = "dot"


@dataclass(frozen=True)
class RangeRow:
    label: str
    low: float | None = None
    high: float | None = None
    marks: list[Mark] = field(default_factory=lambda: list[Mark]())


# ── Reading a summary ────────────────────────────────────────────────────────


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _nan(value: object) -> float:
    """The number, or NaN for anything that is not a finite number: NaN is not drawn."""
    found = _number(value)
    return math.nan if found is None else found


def _rows(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [cast("dict[str, Any]", e) for e in cast("list[object]", value) if isinstance(e, dict)]


def _numbers(value: object) -> list[float | None]:
    if not isinstance(value, list):
        return []
    return [_number(v) for v in cast("list[object]", value)]


def _mapping(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _check_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks and context comparisons of the summary's checks block, if it has one.

    A summary from before the checks has its band rows under ``report_only``; each is
    returned as a context row that carries itself as its band.
    """
    block = _mapping(summary.get("checks"))
    rows = _rows(block.get("checks")) + _rows(block.get("context"))
    if not rows:
        old = _rows(_mapping(summary.get("report_only")).get("rows"))
        rows = [{**row, "band": row} for row in old]
    return rows


def _fmt(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:.3g}" if 1e-3 <= abs(value) < 1e5 else f"{value:.1e}"


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


# ── Drawing ──────────────────────────────────────────────────────────────────


def _ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick values covering low to high."""
    if not high > low:
        return [low]
    raw = (high - low) / count
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1.0, 2.0, 5.0, 10.0) if m * power >= raw)
    first = math.ceil(low / step - 1e-9) * step
    ticks: list[float] = []
    value = first
    while value <= high + step * 1e-9:
        ticks.append(0.0 if abs(value) < step * 1e-9 else value)
        value += step
    return ticks


def _log_ticks(low: float, high: float) -> list[float]:
    return [10.0**p for p in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)]


def _extent(values: Sequence[float], *, log: bool) -> tuple[float, float]:
    low, high = min(values), max(values)
    if log:
        return 10.0 ** math.floor(math.log10(low)), 10.0 ** math.ceil(math.log10(high))
    if high == low:
        pad = abs(low) * 0.1 or 1.0
        return low - pad, high + pad
    pad = (high - low) * 0.06
    return low - pad, high + pad


def _legend(
    entries: Sequence[tuple[str, str, str]], x: float, y: float, width: float
) -> tuple[str, float]:
    """Swatches and names in rows; returns the SVG and the height it took."""
    parts: list[str] = []
    cx, cy = x, y
    for name, css, shape in entries:
        need = 22 + 6.2 * len(name)
        if cx + need > x + width and cx > x:
            cx, cy = x, cy + 16
        parts.append(_shape(shape, cx + 6, cy - 4, css))
        parts.append(f"<text class='lab' x='{cx + 16:.0f}' y='{cy:.0f}'>{_esc(name)}</text>")
        cx += need
    return "".join(parts), cy - y + 16


def _shape(shape: str, x: float, y: float, css: str, title: str = "") -> str:
    tip = f"<title>{_esc(title)}</title>" if title else ""
    if shape == "tick":
        return f"<line class='{css}' x1='{x:.1f}' x2='{x:.1f}' y1='{y - 7:.1f}' y2='{y + 7:.1f}' stroke-width='2.5'>{tip}</line>"
    if shape == "diamond":
        d = 5.5
        points = f"{x:.1f},{y - d:.1f} {x + d:.1f},{y:.1f} {x:.1f},{y + d:.1f} {x - d:.1f},{y:.1f}"
        return f"<polygon class='{css} pt' points='{points}'>{tip}</polygon>"
    if shape == "line":
        return f"<line class='{css} line' x1='{x - 6:.1f}' x2='{x + 6:.1f}' y1='{y:.1f}' y2='{y:.1f}'/>"
    return f"<circle class='{css} pt' cx='{x:.1f}' cy='{y:.1f}' r='4.5'>{tip}</circle>"


def xy_chart(  # a chart has this many independent parts
    series: Sequence[Series],
    *,
    x_label: str,
    y_label: str,
    title: str = "",
    band: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    band_name: str = "",
    log_x: bool = False,
    log_y: bool = False,
    diagonal: bool = False,
    width: int = 440,
    height: int = 300,
) -> str:
    """Lines and points over two axes; '' when no series has a point to draw.

    ``band`` is (x, low, high): a shaded range, for example the spread of a measurement.
    ``diagonal`` adds the line of equal x and y, for model against measured.
    """
    kept: list[Series] = []
    for s in series:
        pairs = [
            (x, y)
            for x, y in zip(s.xs, s.ys, strict=False)
            if math.isfinite(x)
            and math.isfinite(y)
            and (x > 0 or not log_x)
            and (y > 0 or not log_y)
        ]
        if pairs:
            kept.append(Series(s.name, [p[0] for p in pairs], [p[1] for p in pairs], s.css, s.kind))
    if not kept:
        return ""
    all_x = [x for s in kept for x in s.xs]
    all_y = [y for s in kept for y in s.ys]
    if band is not None:
        all_x += list(band[0])
        all_y += [v for v in (*band[1], *band[2]) if math.isfinite(v)]
    if diagonal:
        all_x, all_y = all_x + all_y, all_y + all_x
    x0, x1 = _extent(all_x, log=log_x)
    y0, y1 = _extent(all_y, log=log_y)
    entries = [(s.name, s.css, "line" if s.kind == "line" else "dot") for s in kept]
    legend, legend_h = _legend(entries, 52, 30 if title else 14, width - 62)
    if band is not None and band_name:
        legend += (
            f"<rect class='band' x='52' y='{legend_h + (22 if title else 6):.0f}' width='14' "
            f"height='9'/><text class='lab' x='70' y='{legend_h + (30 if title else 14):.0f}'>"
            f"{_esc(band_name)}</text>"
        )
        legend_h += 16
    top = (22 if title else 6) + legend_h
    left, right, bottom = 52.0, width - 10.0, height - 38.0

    def px(x: float) -> float:
        t = (math.log10(x / x0) / math.log10(x1 / x0)) if log_x else (x - x0) / (x1 - x0)
        return left + t * (right - left)

    def py(y: float) -> float:
        t = (math.log10(y / y0) / math.log10(y1 / y0)) if log_y else (y - y0) / (y1 - y0)
        return bottom - t * (bottom - top)

    parts = [
        f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}' role='img' "
        f"aria-label='{_esc(title or y_label)}'>"
    ]
    if title:
        parts.append(f"<text class='lab' x='8' y='14' font-weight='600'>{_esc(title)}</text>")
    parts.append(legend)
    for tick in _log_ticks(y0, y1) if log_y else _ticks(y0, y1):
        if y0 <= tick <= y1:
            parts.append(
                f"<line class='grid' x1='{left}' x2='{right}' y1='{py(tick):.1f}' y2='{py(tick):.1f}'/>"
            )
            parts.append(
                f"<text x='{left - 5}' y='{py(tick) + 3.5:.1f}' text-anchor='end'>{_fmt(tick)}</text>"
            )
    for tick in _log_ticks(x0, x1) if log_x else _ticks(x0, x1):
        if x0 <= tick <= x1:
            parts.append(
                f"<line class='axis' x1='{px(tick):.1f}' x2='{px(tick):.1f}' y1='{bottom}' y2='{bottom + 4}'/>"
            )
            parts.append(
                f"<text x='{px(tick):.1f}' y='{bottom + 15}' text-anchor='middle'>{_fmt(tick)}</text>"
            )
    parts.append(f"<line class='axis' x1='{left}' x2='{right}' y1='{bottom}' y2='{bottom}'/>")
    parts.append(
        f"<text x='{(left + right) / 2:.0f}' y='{height - 6}' text-anchor='middle'>{_esc(x_label)}</text>"
    )
    parts.append(
        f"<text transform='translate(11 {(top + bottom) / 2:.0f}) rotate(-90)' text-anchor='middle'>"
        f"{_esc(y_label)}</text>"
    )
    if band is not None:
        triples = [
            (x, lo, hi)
            for x, lo, hi in zip(*band, strict=False)
            if math.isfinite(lo) and math.isfinite(hi)
        ]
        if triples:
            upper = " ".join(f"{px(x):.1f},{py(hi):.1f}" for x, _, hi in triples)
            lower = " ".join(f"{px(x):.1f},{py(lo):.1f}" for x, lo, _ in reversed(triples))
            parts.append(f"<polygon class='band' points='{upper} {lower}'/>")
    if diagonal:
        a, b = max(x0, y0), min(x1, y1)
        parts.append(
            f"<line class='axis' stroke-dasharray='4 3' x1='{px(a):.1f}' y1='{py(a):.1f}' "
            f"x2='{px(b):.1f}' y2='{py(b):.1f}'><title>model equal to measured</title></line>"
        )
    for s in kept:
        if s.kind in ("line", "both") and len(s.xs) > 1:
            points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(s.xs, s.ys, strict=True))
            parts.append(f"<polyline class='{s.css} line' points='{points}'/>")
        if s.kind in ("points", "both"):
            parts.extend(
                _shape("dot", px(x), py(y), s.css, f"{s.name}: {_fmt(x)}, {_fmt(y)}")
                for x, y in zip(s.xs, s.ys, strict=True)
            )
    parts.append("</svg>")
    return "".join(parts)


def range_chart(
    rows: Sequence[RangeRow], *, x_label: str, band_name: str = "allowed range", width: int = 520
) -> str:
    """A row per point: its allowed range as a bar and the values as marks on one axis."""
    values = [m.value for row in rows for m in row.marks]
    values += [v for row in rows for v in (row.low, row.high) if v is not None]
    if not values:
        return ""
    x0, x1 = _extent(values, log=False)
    label_w = min(220.0, 14 + 6.4 * max(len(row.label) for row in rows))
    left, right = label_w, width - 14.0
    seen: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        for m in row.marks:
            seen.setdefault(m.name, (m.name, m.css, m.shape))
    legend, legend_h = _legend(list(seen.values()), 8, 14, width - 16)
    if any(row.low is not None or row.high is not None for row in rows):
        legend += (
            f"<rect class='band' x='8' y='{legend_h + 6:.0f}' width='14' height='9'/>"
            f"<text class='lab' x='26' y='{legend_h + 14:.0f}'>{_esc(band_name)}</text>"
        )
        legend_h += 16
    top = legend_h + 10
    step = 22.0
    bottom = top + step * len(rows)
    height = bottom + 36

    def px(x: float) -> float:
        return left + (x - x0) / (x1 - x0) * (right - left)

    parts = [
        f"<svg viewBox='0 0 {width} {height:.0f}' width='{width}' height='{height:.0f}' role='img' aria-label='{_esc(x_label)}'>",
        legend,
    ]
    for tick in _ticks(x0, x1):
        parts.append(
            f"<line class='grid' x1='{px(tick):.1f}' x2='{px(tick):.1f}' y1='{top}' y2='{bottom}'/>"
        )
        parts.append(
            f"<text x='{px(tick):.1f}' y='{bottom + 14}' text-anchor='middle'>{_fmt(tick)}</text>"
        )
    if x0 < 0.0 < x1:
        parts.append(
            f"<line class='axis' x1='{px(0):.1f}' x2='{px(0):.1f}' y1='{top}' y2='{bottom}'/>"
        )
    parts.append(
        f"<text x='{(left + right) / 2:.0f}' y='{height - 5:.0f}' text-anchor='middle'>{_esc(x_label)}</text>"
    )
    for i, row in enumerate(rows):
        y = top + step * (i + 0.5)
        parts.append(
            f"<text class='lab' x='{left - 8:.0f}' y='{y + 3.5:.1f}' text-anchor='end'>{_esc(row.label)}</text>"
        )
        if row.low is not None or row.high is not None:
            a = px(row.low) if row.low is not None else left
            b = px(row.high) if row.high is not None else right
            parts.append(
                f"<rect class='band' x='{a:.1f}' y='{y - 7:.1f}' width='{max(b - a, 1.5):.1f}' height='14' rx='2'/>"
            )
        parts.extend(
            _shape(m.shape, px(m.value), y, m.css, f"{row.label}, {m.name}: {_fmt(m.value)}")
            for m in row.marks
        )
    parts.append("</svg>")
    return "".join(parts)


def _panels(charts: Sequence[str]) -> str:
    drawn = [c for c in charts if c]
    return f"<div class='panels'>{''.join(drawn)}</div>" if drawn else ""


def _run_classes(runs: Sequence[str]) -> tuple[dict[str, str], str]:
    """A class for each of the first runs, and a note naming the runs left out."""
    classes: dict[str, str] = dict(zip(runs, RUN_CLASSES, strict=False))
    left_out = [run for run in runs if run not in classes]
    note = f"Not drawn, to keep the runs apart: {', '.join(left_out)}." if left_out else ""
    return classes, note


# ── Figures any benchmark with band checks gets ──────────────────────────────


def band_figures(summary: dict[str, Any]) -> list[Figure]:
    """One figure per quantity that is compared with published ranges at several points.

    Works for every benchmark whose checks come from a band file: each row is a point,
    the bar its allowed range, the marks the runs. Values are drawn as differences from
    the row's reference value, or from the middle of its range when a row has none, so
    points at very different levels share one axis.
    """
    by_quantity: dict[str, list[dict[str, Any]]] = {}
    for row in _check_rows(summary):
        band = _mapping(row.get("band"))
        if band.get("quantity") and _number(row.get("value")) is not None:
            by_quantity.setdefault(str(band["quantity"]), []).append(row)
    figures: list[Figure] = []
    for quantity, rows in by_quantity.items():
        runs = list(dict.fromkeys(str(row.get("run") or "run") for row in rows))
        classes, note = _run_classes(runs)
        use_reference = all(_number(row.get("reference")) is not None for row in rows)
        table: dict[str, RangeRow] = {}
        for row in rows:
            band = _mapping(row.get("band"))
            window = band.get("window")
            label = str(band.get("point"))
            start, end = ([*_numbers(window), None, None])[:2]
            if start is not None and end is not None:
                label += f" {start:g} to {end:g} s"
            elif end is not None:
                label += f" to {end:g} s"
            elif start is not None:
                label += f" from {start:g} s"
            low, high = _number(row.get("low")), _number(row.get("high"))
            if use_reference:
                zero = cast("float", _number(row.get("reference")))
            elif low is not None and high is not None:
                zero = 0.5 * (low + high)
            else:
                continue
            entry = table.setdefault(
                label,
                RangeRow(
                    label,
                    None if low is None else low - zero,
                    None if high is None else high - zero,
                ),
            )
            run = str(row.get("run") or "run")
            if run in classes:
                context = "passed" not in row
                entry.marks.append(
                    Mark(f"{run}{' (context)' if context else ''}", float(row["value"]) - zero, classes[run],
                         "diamond" if context else "dot")
                )  # fmt: skip
        if len(table) < 2:
            continue
        names = sorted(
            {str(row.get("reference_name")) for row in rows if row.get("reference_name")}
        )
        if not use_reference:
            zero_words = "the middle of the allowed range"
        elif len(names) <= 2:
            zero_words = f"the reference ({', '.join(names)})"
        else:
            # Too many names for an axis: each mark's row names its point instead.
            zero_words = "each point's reference value"
        figures.append(
            Figure(
                f"{quantity.replace('_', ' ')}: each point against its published range",
                range_chart(
                    list(table.values()), x_label=f"{quantity.replace('_', ' ')} minus {zero_words}"
                ),
                note,
            )
        )
    return figures


# ── Figures of single benchmarks ─────────────────────────────────────────────


def _merewether(summary: dict[str, Any]) -> list[Figure]:
    title = "Final level at the flood marks: the runs beside the surveyed mark, the physical model and two packages"
    rows = _rows(summary.get("published_levels"))
    if not rows:
        return [Figure(title, note="summary.json has no published_levels")]
    field_level = {
        str(r.get("point")): _number(r.get("published_m"))
        for r in rows
        if r.get("source") == "field"
    }
    runs = list(dict.fromkeys(str(r.get("run")) for r in rows))
    classes, note = _run_classes(runs)
    shapes = {"physical_model": "diamond", "tuflow_1m": "tick", "mike_flood_1m": "tick"}
    css = {"physical_model": "sref", "tuflow_1m": "sgrey", "mike_flood_1m": "sref"}
    table: dict[str, RangeRow] = {}
    for r in rows:
        point, source = str(r.get("point")), str(r.get("source"))
        zero, published, run_m = (
            field_level.get(point),
            _number(r.get("published_m")),
            _number(r.get("run_m")),
        )
        if zero is None or published is None or run_m is None:
            continue
        entry = table.setdefault(point, RangeRow(point))
        names = {m.name for m in entry.marks}
        if source in shapes and source not in names:
            entry.marks.append(Mark(source, published - zero, css[source], shapes[source]))
        run = str(r.get("run"))
        if run in classes and run not in names:
            entry.marks.append(Mark(run, run_m - zero, classes[run]))
    if not table:
        return [Figure(title, note="published_levels has no row with a surveyed (field) level")]
    return [
        Figure(
            title,
            range_chart(
                list(table.values()), x_label="final level minus the surveyed flood mark, m"
            ),
            note,
        )
    ]


def _coruna(summary: dict[str, Any]) -> list[Figure]:
    cases = _rows(summary.get("correctness"))
    figures: list[Figure] = []
    for measured_key, model_key, x_label, title in (
        (
            "share_measured",
            "share_model",
            "share of the inlet flow",
            "Share of the flow taken by each inlet, model beside measured",
        ),
        (
            "inlet_t_rise_measured_s",
            "inlet_t_rise_model_s",
            "time to half of the steady rise, s",
            "Inlet rise time, model beside measured",
        ),
        (
            "inlet_t_fall_measured_s",
            "inlet_t_fall_model_s",
            "time to half of the fall, s",
            "Inlet fall time, model beside measured",
        ),
    ):
        rows: list[RangeRow] = []
        for case in cases:
            measured, model = _numbers(case.get(measured_key)), _numbers(case.get(model_key))
            for k, (a, b) in enumerate(zip(measured, model, strict=False), start=1):
                marks = [Mark(name, v, css, shape) for name, v, css, shape in
                         (("measured", a, "sref", "diamond"), ("model", b, "s1", "dot")) if v is not None]  # fmt: skip
                if marks:
                    rows.append(RangeRow(f"{case.get('case')}, inlet {k}", marks=marks))
        if rows:
            figures.append(Figure(title, range_chart(rows, x_label=x_label)))
        else:
            figures.append(
                Figure(title, note=f"no case of summary.json has {measured_key} and {model_key}")
            )
    return figures


def _dambreak_building(summary: dict[str, Any]) -> list[Figure]:
    title = "Velocity at the laboratory gauges: the runs' 2 s means inside the measured spread"
    windows = _rows(_mapping(summary.get("lab_velocity")).get("windows"))
    if not windows:
        return [
            Figure(
                title,
                note="summary.json has no lab_velocity.windows (the run was made without the ea-test6a-lab dataset, or before the field existed)",
            )
        ]
    runs = list(dict.fromkeys(str(w.get("run")) for w in windows))
    classes, note = _run_classes(runs)
    panels: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for w in windows:
        panels.setdefault((str(w.get("point")), str(w.get("quantity"))), []).append(w)
    charts: list[str] = []
    for (point, quantity), rows in panels.items():

        def mid(w: dict[str, Any]) -> float:
            a, b = ([*_numbers(w.get("window")), None, None])[:2]
            return 0.5 * (_nan(a) + _nan(b))

        first = [w for w in rows if str(w.get("run")) == runs[0]]
        series = [
            Series(
                "measured median",
                [mid(w) for w in first],
                [_nan(w.get("measured_median")) for w in first],
                "sref",
                "line",
            )
        ]
        for run, css in classes.items():
            mine = [w for w in rows if str(w.get("run")) == run]
            series.append(
                Series(run, [mid(w) for w in mine], [_nan(w.get("value")) for w in mine], css)
            )
        band = (
            [mid(w) for w in first],
            [_nan(w.get("low")) for w in first],
            [_nan(w.get("high")) for w in first],
        )
        charts.append(
            xy_chart(series, x_label="time, s", y_label=quantity.replace("_", " "), title=f"{point}, {quantity.replace('_', ' ')}",
                     band=band, band_name="measured spread", width=380, height=270)
        )  # fmt: skip
    return [Figure(title, _panels(charts), note)]


def _liege(summary: dict[str, Any]) -> list[Figure]:
    cases = _rows(summary.get("correctness"))
    figures: list[Figure] = []
    for model_key, measured_key, unit, title in (
        (
            "split_pct",
            "measured_split_pct",
            "share of the outflow, %",
            "Outflow split between the three outlets, model against measured",
        ),
        (
            "depth_m",
            "measured_depth_m",
            "depth, m",
            "Depth at the three inlets, model against measured",
        ),
    ):
        groups: dict[str, tuple[list[float], list[float]]] = {}
        for case in cases:
            model, measured = _mapping(case.get(model_key)), _mapping(case.get(measured_key))
            name = str(case.get("series") or case.get("variant") or "runs")
            for key, value in model.items():
                a, b = _number(measured.get(key)), _number(value)
                if a is not None and b is not None:
                    xs, ys = groups.setdefault(name, ([], []))
                    xs.append(a)
                    ys.append(b)
        if not groups:
            figures.append(
                Figure(title, note=f"no case of summary.json has {model_key} and {measured_key}")
            )
            continue
        classes, note = _run_classes(list(groups))
        series = [Series(name, *groups[name], css, "points") for name, css in classes.items()]
        chart = xy_chart(
            series,
            x_label=f"measured {unit}",
            y_label=f"model {unit}",
            diagonal=True,
            width=420,
            height=400,
        )
        figures.append(
            Figure(title, chart, (note + " The dashed line is model equal to measured.").strip())
        )
    return figures


def _exact_solutions(summary: dict[str, Any]) -> list[Figure]:
    title = "Error against grid size, each exact case"
    cases = _rows(summary.get("correctness"))
    by_case: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        if _numbers(case.get("nx")) and _numbers(case.get("l1")):
            by_case.setdefault(str(case.get("case")), []).append(case)
    if not by_case:
        return [Figure(title, note="no case of summary.json has nx and l1")]
    schemes = list(dict.fromkeys(str(c.get("scheme")) for rows in by_case.values() for c in rows))
    classes, note = _run_classes(schemes)
    charts = [
        xy_chart(
            [
                Series(
                    str(c.get("scheme")),
                    [_nan(v) for v in _numbers(c.get("nx"))],
                    [_nan(v) for v in _numbers(c.get("l1"))],
                    classes[str(c.get("scheme"))],
                )
                for c in rows
                if str(c.get("scheme")) in classes
            ],
            x_label="cells along the domain",
            y_label="L1 error of depth",
            title=name,
            log_x=True,
            log_y=True,
            width=300,
            height=250,
        )
        for name, rows in by_case.items()
    ]
    return [Figure(title, _panels(charts), note)]


def _urban_surcharge(summary: dict[str, Any]) -> list[Figure]:
    title = "Discharge out of the surcharging manhole over time"
    recorded = _mapping(summary.get("manhole_series"))
    series: list[Series] = []
    runs = [name for name in recorded if "reference" not in name]
    classes, note = _run_classes(runs)
    for name, values in recorded.items():
        xs, ys = _numbers(_mapping(values).get("t_min")), _numbers(_mapping(values).get("q_m3s"))
        css = classes.get(name, "sref" if "reference" in name else "")
        if css and xs and ys:
            series.append(Series(name, [_nan(x) for x in xs], [_nan(y) for y in ys], css, "line"))
    if not series:
        return [Figure(title, note="summary.json has no manhole_series")]
    return [
        Figure(
            title,
            xy_chart(series, x_label="time, min", y_label="discharge, m³/s", width=620, height=320),
            note,
        )
    ]


def _flood_propagation(summary: dict[str, Any]) -> list[Figure]:
    title = "Arrival time, depth and speed at the gauges against the radial reference"
    cases = _rows(summary.get("correctness"))
    case = cases[0] if cases else {}
    radii = [_nan(r) for r in _numbers(case.get("gauge_radii_m"))]
    charts: list[str] = []
    for key, ref_key, y_label in (
        ("arrival_s", "arrival_ref_s", "arrival time, s"),
        ("probe_depth_m", "probe_depth_ref_m", "depth, m"),
        ("probe_speed_ms", "probe_speed_ref_ms", "speed, m/s"),
    ):
        mine, reference = _numbers(case.get(key)), _numbers(case.get(ref_key))
        if radii and mine and reference:
            charts.append(
                xy_chart(
                    [
                        Series("reference", radii, [_nan(v) for v in reference], "sref", "line"),
                        Series("run", radii, [_nan(v) for v in mine], "s1", "points"),
                    ],
                    x_label="distance from the inflow, m",
                    y_label=y_label,
                    width=330,
                    height=250,
                )
            )
    if not charts:
        return [
            Figure(
                title,
                note="summary.json has no gauge_radii_m with arrival, depth or speed and their reference",
            )
        ]
    return [Figure(title, _panels(charts))]


_BUILDERS: dict[str, Callable[[dict[str, Any]], list[Figure]]] = {
    "merewether": _merewether,
    "coruna": _coruna,
    "coruna_network": _coruna,
    "dambreak_building": _dambreak_building,
    "liege": _liege,
    "exact_solutions": _exact_solutions,
    "urban_surcharge": _urban_surcharge,
    "flood_propagation": _flood_propagation,
}


def build(name: str, summary: dict[str, Any]) -> list[Figure]:
    """The figures of one benchmark: its own, then one per quantity with published ranges.

    A builder that raises on an unexpected shape is reported as a figure that could not
    be drawn; the page is still written.
    """
    figures: list[Figure] = []
    for builder in (_BUILDERS.get(name), band_figures):
        if builder is None:
            continue
        try:
            figures.extend(builder(summary))
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as exc:
            figures.append(
                Figure(f"figures of {name}", note=f"the numbers have an unexpected shape ({exc!r})")
            )
    return figures
