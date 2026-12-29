"""Lower Nysa Kłodzka, September 2024 flood: the solver against daily gauges and satellite maps.

The second, coarser case of the 2024 benchmark (Kłodzko, ``klodzko2024``, is the first).
A plausibility check: only daily discharges exist downstream of the Nysa reservoir.
Data live in ``--data`` (default ``~/.cache/deceris/benchmarks/nysa2024``); its
``PROVENANCE.txt`` gives each file's source URL, licence and SHA-256.

- Mesh: pavé on the 1 m EVRF2007 DEM of the Nysa-Skorogoszcz valley (box x 380373-408690,
  y 288204-324963, EPSG:2180; ``derived/nysa-lower/nysa-dem.parquet``, the November 2026
  ``nysa-full-1.5-200`` settings re-run with the current pavé, so it carries a verdict).
- Inflows: the Nysa at the box's west edge = the Nysa gauge 150170060, which already
  holds the Biała Głuchołaska's channel flow (it joins 900 m below the dam): IMGW daily
  means, linear between noons, with IMGW's half-year peak inserted at its time. The
  Ścinawa Niemodlińska at the south edge = Niemodlin 150170120, hourly. The other
  streams crossing the box edges (Cielnica, Kamienica, Białka and smaller) have no
  gauge and are left out.
- Outlet: normal depth on the north edge, 4 km above the Odra; the Odra's backwater
  (Ujście Nysy Kłodzkiej peaked at 707 cm on 17 Sep) is not in the run.
- The run starts dry at START, two days before the peak, so the channels fill on the
  rising limb.

Scores:

- Kopice 150170100 and Skorogoszcz 150170140: simulated discharge through a transect
  across the valley against IMGW's daily means and half-year peak.
- Extent against Copernicus EMS EMSR756 AoI03: Sentinel-1 of 15 Sep 05:01 UTC and
  Sentinel-2 of 18 Sep 09:50 UTC, over cells inside the AoI and the image footprint,
  cells wet at START_WET_AT left out; flooded = depth above 0.05, 0.10 and 0.30 m. Each
  score is given for the whole mask and without Nysa town (the EMSR756 AoI16 area): the
  town flooded mostly from the Biała Głuchołaska leaving its bed at Przełęk and running
  beside the reservoir, west of this box and with an unmeasured split, so the town is a
  known miss, not a solver score.

Nothing is gated. Run::

    .venv/bin/python -m inundation.bench.nysa2024_lower
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from inundation.bench.klodzko2024 import (
    DEPTHS_M,
    contingency,
    imgw_daily,
    imgw_hourly,
    run_segments,
    series_at,
    transect_lengths,
    union_shp,
)
from inundation.workflow import Inflow, NormalDepth, OpenBoundary, SimulationPhase

if TYPE_CHECKING:
    from numpy.typing import NDArray

START = datetime(2024, 9, 12, tzinfo=UTC)
END = datetime(2024, 9, 19, 12, tzinfo=UTC)
START_WET_AT = datetime(2024, 9, 13, 12, tzinfo=UTC)  # the rivers in their banks
START_WET_M = 0.05
S1_TIME = datetime(2024, 9, 15, 5, 1, tzinfo=UTC)
S2_TIME = datetime(2024, 9, 18, 9, 50, tzinfo=UTC)

NYSA = "150170060"
NIEMODLIN = "150170120"
# IMGW half-year extremes (polr_Q_2024): the Nysa gauge's peak.
NYSA_PEAK = (datetime(2024, 9, 15, 16, 30, tzinfo=UTC), 956.0)
# Score gauges: (x, y), the transect's half width [m], IMGW half-year peak (time, m3/s).
GAUGES = {
    "Kopice": (
        "150170100",
        (392446.0, 309836.0),
        2500.0,
        (datetime(2024, 9, 16, 9, 50, tzinfo=UTC), 1050.0),
    ),
    "Skorogoszcz": (
        "150170140",
        (406580.0, 322497.0),
        2000.0,
        (datetime(2024, 9, 17, 15, 30, tzinfo=UTC), 908.0),
    ),
}
# Open stretches: name, line, energy slope (inflows; the reach's bed slope, sections
# km 50-62) or bed slope (outlet; the valley's 40 m over 60 km).
INFLOW_SLOPE = 0.0007
OUTLET_SLOPE = 0.0005
NYSA_EDGE = [(380373.0, 289190.0), (380373.0, 291680.0)]  # 5 m above the bed at the edge
SCINAWA_EDGE = [(395900.0, 288204.0), (396600.0, 288204.0)]
OUTLET_EDGE = [(403260.0, 324963.0), (408690.0, 324963.0)]  # 7 m above the bed
TOLERANCE_M = 5.0


def nysa_inflow(codz: Path, hours: list[datetime]) -> NDArray[np.float64]:
    """The Nysa gauge's daily means, linear between noons, with its peak inserted."""
    x = np.array([h.timestamp() for h in hours])
    q = imgw_daily(codz, NYSA, hours)
    t_peak, q_peak = NYSA_PEAK
    # Linear between the noons either side of the peak and the peak itself.
    a = t_peak.replace(hour=12, minute=0)
    b = a + timedelta(days=1)
    qa, qb = imgw_daily(codz, NYSA, [a, b])
    knots = np.array([a.timestamp(), t_peak.timestamp(), b.timestamp()])
    inside = (x > a.timestamp()) & (x < b.timestamp())
    q[inside] = np.interp(x[inside], knots, [qa, q_peak, qb])
    return q


def schedule(data: Path, end: datetime) -> tuple[list[SimulationPhase], dict[str, Any]]:
    """Hourly phases START..``end``, cut at the two image times."""
    hours = [START + timedelta(hours=k) for k in range(int((END - START) / timedelta(hours=1)) + 2)]
    codz = data / "raw" / "imgw" / "x" / "codz" / "codz_2024.csv"
    hourly = data / "raw" / "app-seed" / "imgw-hourly-2024-09.parquet"
    q_nysa = nysa_inflow(codz, hours)
    q_scinawa = imgw_hourly(hourly, NIEMODLIN, hours)
    if np.isnan(q_scinawa).any():
        q_scinawa = np.interp(
            np.arange(len(hours)),
            np.flatnonzero(~np.isnan(q_scinawa)),
            q_scinawa[~np.isnan(q_scinawa)],
        )
    span = int((end - START) / timedelta(hours=1))
    cuts = sorted(
        {START + timedelta(hours=k) for k in range(span + 1)}
        | {t for t in (S1_TIME, S2_TIME) if START < t < end}
    )
    nysa = [series_at(hours, q_nysa, a, b) for a, b in pairwise(cuts)]
    phases = [
        SimulationPhase(
            (b - a).total_seconds(),
            [],
            {
                "Nysa": Inflow(q, INFLOW_SLOPE),
                "Ścinawa Niemodlińska": Inflow(series_at(hours, q_scinawa, a, b), INFLOW_SLOPE),
                "outlet": NormalDepth(OUTLET_SLOPE),
            },
        )
        for (a, b), q in zip(pairwise(cuts), nysa, strict=True)
    ]
    inflow = {
        "nysa_peak_m3s": float(q_nysa.max()),
        "nysa_hm3": float(sum(p.duration_s * q for p, q in zip(phases, nysa, strict=True)) / 1e6),
        "scinawa_peak_m3s": float(q_scinawa.max()),
    }
    return phases, inflow


def daily_obs(codz: Path, station: str) -> dict[str, float]:
    """IMGW daily means of ``station`` in the run, by date."""
    out: dict[str, float] = {}
    with codz.open(encoding="cp1250", newline="") as f:
        for outer in csv.reader(f):
            r = next(csv.reader([",".join(outer)])) if len(outer) == 1 else outer
            if r[0].strip() != station or not r[7].strip() or int(r[9]) != 9:
                continue
            day = datetime(int(r[3]) - (int(r[9]) >= 11), int(r[9]), int(r[5]), tzinfo=UTC)
            if START <= day < END:
                out[day.date().isoformat()] = float(r[7])
    return out


def extent_masks(data: Path) -> dict[str, Any]:
    cems = data / "raw" / "cems" / "x"

    def shp(product: str, layer: str) -> Path:
        return (
            cems / f"EMSR756_AOI03_DEL_{product}_v1" / f"EMSR756_AOI03_DEL_{product}_{layer}_v1.shp"
        )

    aoi = union_shp(shp("PRODUCT", "areaOfInterestA"))
    s2_footprint = shapely.difference(
        union_shp(
            shp("MONIT01", "imageFootprintA"), "or_src_id = 3 AND obj_type = 'Image Footprint'"
        ),
        union_shp(shp("MONIT01", "imageFootprintA"), "obj_type LIKE 'Not Analysed%'"),
    )
    town = (
        cems / "EMSR756_AOI16_GRA_PRODUCT_v1" / "EMSR756_AOI16_GRA_PRODUCT_areaOfInterestA_v1.shp"
    )
    return {
        "s1": (
            shapely.intersection(
                aoi,
                union_shp(
                    shp("PRODUCT", "imageFootprintA"),
                    "or_src_id = 2 AND obj_type = 'Image Footprint'",
                ),
            ),
            union_shp(shp("PRODUCT", "observedEventA")),
        ),
        "s2": (
            shapely.intersection(union_shp(shp("MONIT01", "areaOfInterestA")), s2_footprint),
            union_shp(shp("MONIT01", "observedEventA")),
        ),
        "town": union_shp(town),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import pyarrow.parquet as pq

    end = START + timedelta(hours=args.smoke_hours) if args.smoke_hours else END
    tag = "lower-nysa" + (f"-smoke{args.smoke_hours}h" if args.smoke_hours else "")
    phases, inflow = schedule(args.data, end)
    mesh = args.data / "derived" / "nysa-lower" / "nysa-dem.parquet"
    stretches = [
        OpenBoundary("Nysa", NYSA_EDGE, TOLERANCE_M),
        OpenBoundary("Ścinawa Niemodlińska", SCINAWA_EDGE, TOLERANCE_M),
        OpenBoundary("outlet", OUTLET_EDGE, TOLERANCE_M),
    ]
    seg = run_segments(
        phases,
        args.output_dir / tag,
        mesh_source=str(mesh),
        manning_n=0.045,
        open_boundaries=stretches,
    )
    xy, area, depth, hv = seg.xy, seg.area, seg.depth, seg.hv
    when = [START + timedelta(seconds=float(s)) for s in seg.t]

    def nearest(t: datetime) -> int:
        return int(np.argmin([abs((w - t).total_seconds()) for w in when]))

    # Discharge through a horizontal transect at each gauge, the valley's width either side.
    polygons = shapely.from_wkb(pq.read_table(mesh, columns=["geometry"]).column(0).to_pylist())
    codz = args.data / "raw" / "imgw" / "x" / "codz" / "codz_2024.csv"
    gauges: dict[str, Any] = {}
    for name, (station, (gx, gy), half, (t_peak, q_peak)) in GAUGES.items():
        q = hv @ transect_lengths(polygons, gy, gx - half, gx + half)[seg.perm]
        k = int(np.argmax(q))
        daily: dict[str, list[float]] = {}
        for t, v in zip(when, q, strict=True):
            daily.setdefault(t.date().isoformat(), []).append(float(v))
        obs = daily_obs(codz, station)
        gauges[name] = {
            "sim_peak": {"value": float(q[k]), "time": when[k].isoformat()},
            "obs_peak": {"value": q_peak, "time": t_peak.isoformat()},
            "daily_sim_obs": {d: [float(np.mean(v)), obs.get(d)] for d, v in daily.items()},
        }

    banks = depth[nearest(START_WET_AT)] > START_WET_M
    masks = extent_masks(args.data)
    town = shapely.contains_xy(masks["town"], xy[:, 0], xy[:, 1])
    extent: dict[str, Any] = {}
    for key, t in (("s1", S1_TIME), ("s2", S2_TIME)):
        if not START < t < end:
            continue
        mask, flood = masks[key]
        inside = shapely.contains_xy(mask, xy[:, 0], xy[:, 1]) & ~banks
        flooded = shapely.contains_xy(flood, xy[:, 0], xy[:, 1])
        h = depth[nearest(t)]
        extent[key] = {
            scope: {f"{d:.2f}": contingency(h[m] > d, flooded[m], area[m]) for d in DEPTHS_M}
            for scope, m in (("all", inside), ("without_town", inside & ~town))
        }
        extent[key]["snapshot"] = when[nearest(t)].isoformat()

    summary = {
        "run": tag,
        "mesh": str(mesh),
        "cells": int(xy.shape[0]),
        **seg.totals,
        "inflow": inflow,
        "gauges": gauges,
        "extent": extent,
    }
    (args.output_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(
        args.output_dir / f"{tag}.npz", xy=xy, h_max=depth.max(axis=0).astype(np.float32)
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Lower Nysa September 2024 real-event check")
    parser.add_argument(
        "--data", type=Path, default=Path.home() / ".cache/deceris/benchmarks/nysa2024"
    )
    parser.add_argument("--smoke-hours", type=int, default=0, help="stop after N hours")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/nysa2024-lower"))
    s = run(parser.parse_args())
    for name, g in s["gauges"].items():
        print(f"{s['run']}: {name} Q peak {g['sim_peak']} vs {g['obs_peak']}")
    for key, e in s["extent"].items():
        print(
            f"{s['run']}: {key} CSI@0.10 all {e['all']['0.10']['csi']:.2f} without town {e['without_town']['0.10']['csi']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
