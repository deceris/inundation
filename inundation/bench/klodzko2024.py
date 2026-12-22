"""Kłodzko, September 2024 flood (storm Boris): the solver against what was measured.

A real-event plausibility check, not a proof: every input below carries its own error.
Data live in ``--data`` (default ``~/.cache/deceris/benchmarks/nysa2024``); its
``PROVENANCE.txt`` gives each file's source URL, licence and SHA-256.

- Mesh, starting state (13 Sep 00:00 UTC, the rivers in their banks) and boundaries:
  the deceris app's ``klodzko-box`` (s3 ``powodz-2024/klodzko-box/``, pavé ``cal-B``,
  491 111 cells on the 1 m DEM, box x 329500-335000, y 280700-289000, EPSG:2180). The
  mesh predates pavé's verdict footer, so it runs with ``allow_unverified_mesh``.
- Inflows, hourly, two sets:
  ``lag4``: the app's ``inflows-lag4.csv`` (11 streams plus the ``local`` water riding
  with the Nysa). Its Nysa column is derived from the Bystrzyca Kłodzka gauge by a
  recipe not on record: a median 1.67 times that gauge, up to 3 on the rising limb.
  ``imgw``: the same file with the gauged columns replaced by IMGW's hourly readings,
  unlagged and unscaled: Nysa Kłodzka = Bystrzyca Kłodzka 150160170 plus the Bystrzyca
  stream 150160150 (hourly missing in the event, so IMGW's daily means, linear between
  noons); Biała Lądecka = Żelazno 150160200; Bystrzyca Dusznicka = Szalejów Dolny
  150160110. Bystrzyca Kłodzka stops at 15 Sep 14:00 (the gauge failed), so its last
  reading holds to the end. The ungauged streams and ``local`` keep the file's values.
  Each hour runs at the mean of its two readings, so the volume is the linear series'.
- Observations: Kłodzko 150160180 hourly discharge and level (gauge zero 281.617 m
  EVRF2007); Copernicus EMS EMSR756 AoI03 Sentinel-1 flood extent of 15 Sep 05:01 UTC
  (20 m, semi-automatic); AoI13 flood traces photo-interpreted on WorldView-3 of 23 Sep.

Scores:

- (a) Kłodzko discharge through the full box width at the gauge (y = 288767), and
  (b) Kłodzko level, the gauge cell's water surface on the gauge's scale: peak, peak
  hour, NSE. The box is the app's *calibrated* box and nobody recalls what was tuned, so
  (a) and (b) are a calibration check, not independent. On this box the outlet (normal
  depth) is 230 m below the gauge, so (b) is set by that boundary as much as by the
  solver.
- (c) extent at 05:01: hit rate, false alarm ratio and CSI by cell area, over cells
  inside the AoI and the image footprint, cells wet at the start (the rivers in their
  banks) left out of both sides; flooded = depth above 0.05, 0.10 and 0.30 m.
- (d) traces: the share of trace area whose simulated maximum depth tops 0.10 m. Traces
  are a lower bound of the extent, so there is no false alarm side.

- (e) late maps: Copernicus EMS AoI03 Sentinel-2 of 18 Sep 09:50 UTC (outside its
  cloud mask) and DLR ZKI ACT166 P08 Sentinel-1 of 20 Sep (water not in DLR's Sentinel-2
  reference mask), against the simulated depth at the image time if the run reaches it,
  else against the maximum depth: then only the hit rate means anything.

(c), (d) and (e) are the independent scores.

Gates, fixed on 21 Dec 2026 before any extended-box run (GATES): only the independence
run, ``--box extended --inflows imgw --manning landuse``, is gated; on the app box the
outlet sets the level, and the other inflow sets carry the app's tuning, so those runs
are calibration checks, reported, not gated. On that run: the Kłodzko level peak within
0.5 m and 1 h of the observed, the discharge peak within 10 % and 1 h, and the S1 hit
rate at 0.10 m at least 0.75. The S1 threshold was set after the app-box runs scored
0.86-0.91. False alarm ratio and CSI are not gated: radar shadow in town and water under
vegetation dominate them (on the app box 53 ha of the false area is built-up land, where
S1 maps no water at all).

Variants: ``--box extended`` runs the box that ``klodzko2024_extend`` builds 3.5 km
further north (past the Ścinawka mouth, with the Gorzuchów gauge as the Ścinawka's
inflow), so the gauge level is not set by the outlet; it starts dry at 12 Sep 06:00. ``--manning
landuse`` replaces every cell's n with LANDUSE_N from BDOT10k land cover, the survey codes
and whatever the app's calibration set dropped: with ``--inflows imgw`` nothing in the run
was tuned to Kłodzko, so a match there does not come from tuning.

Known finding (M1 Max, 2026-12-21, extended box, 876 480 cells): the gated run fails on
the level. Discharge peak 1060 vs 1050 m³/s (+1.0 %, +1 h, pass); level peak 735 vs
812 cm (-0.77 m, +1 h, fail); S1 hit rate at 0.10 m 0.92 (pass; FAR 0.73, CSI 0.26,
729 ha simulated against 214 ha observed). NSE 0.989 (Q) and 0.966 (level); traces hit
1.00; 94.8 hm³ in = 77.5 out + 17.3 stored. With the uniform n 0.045 the same inflows
give Q +1.5 % and level -0.33 m; BDOT gives the river channel n 0.035, so the smoother
channel carries the same discharge 0.44 m lower. The level miss is channel roughness or
the channel bed at the gauge, not volume. The S1 false alarm on open land (about 360 ha
on the app box) is not explained; the late maps (S2 18 Sep, DLR 20 Sep) hold about 10 ha
of water each and cannot test it.

A run is cut into SEGMENT_H-hour segments, each saved under ``--output-dir/<run>/``; a run
started again resumes after the last saved segment (macOS can drop long GPU work).

Run (one process per variant)::

    .venv/bin/python -m inundation.bench.klodzko2024 --box app --inflows lag4
    .venv/bin/python -m inundation.bench.klodzko2024 --box app --inflows imgw --manning landuse
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from inundation.workflow import (
    Inflow,
    NormalDepth,
    OpenBoundary,
    PointSource,
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

START = datetime(2024, 9, 13, tzinfo=UTC)
END = datetime(2024, 9, 15, 16, tzinfo=UTC)
S1_TIME = datetime(2024, 9, 15, 5, 1, tzinfo=UTC)
S2_TIME = datetime(2024, 9, 18, 9, 50, tzinfo=UTC)
DLR_TIME = datetime(2024, 9, 20, 5, 0, tzinfo=UTC)  # the image's date; the hour is not given
GATES = {"level_m": 0.5, "q_frac": 0.10, "peak_h": 1.0, "s1_hit_rate": 0.75}
GATED_RUN = "extended-imgw-landuse"
GAUGE_XY = (333816.0, 288767.0)
GAUGE_ZERO_M = 281.617
DEPTHS_M = (0.05, 0.10, 0.30)
TRACE_DEPTH_M = 0.10
START_WET_M = 0.05  # a cell this deep at the start is the river in its banks
OUTPUT_S = 1800.0
SEGMENT_H = 6.0

NYSA = "Nysa Kłodzka"
GAUGED = {  # inflow column -> IMGW station(s) whose hourly discharge replaces it
    NYSA: "150160170",
    "Biała Lądecka": "150160200",
    "Bystrzyca Dusznicka": "150160110",
}
BYSTRZYCA_STREAM = "150160150"
SCINAWKA, GORZUCHOW = "Ścinawka", "150160100"  # enters only the extended box
KLODZKO = "150160180"

# Manning n by BDOT10k land-cover layer (``OT_<code>_A``), fixed before any run from
# textbook values (Chow 1959; Arcement and Schneider 1989): water, grass and crops,
# orchards, shrubs, forest, wetland, built-up area as a whole, roads and squares, bare
# ground, heaps and the rest. A cell under no polygon takes LANDUSE_DEFAULT_N.
LANDUSE_N = {
    "PTWP": 0.035,
    "PTTR": 0.035,
    "PTUT": 0.08,
    "PTRK": 0.07,
    "PTLZ": 0.12,
    "PTWZ": 0.06,
    "PTZB": 0.10,
    "PTKM": 0.02,
    "PTPL": 0.02,
    "PTGN": 0.03,
    "PTSO": 0.04,
    "PTNZ": 0.04,
}
LANDUSE_DEFAULT_N = 0.04


@dataclass(frozen=True)
class Box:
    """A mesh with its boundaries file and starting state (None: dry at the first inflow hour)."""

    mesh: Path
    boundaries: Path
    start_state: Path | None


def box_files(data: Path, name: str) -> Box:
    """``app``: the app's box as copied from s3. ``extended``: the box run 3.5 km further
    north, past the Ścinawka mouth, built by ``klodzko2024_extend`` (no starting state)."""
    if name == "app":
        raw = data / "raw" / "s3-powodz-2024"
        return Box(
            raw / "klodzko-box_mesh.parquet",
            raw / "klodzko-box_boundaries.geojson",
            raw / "klodzko-box_start-state-2024-09-13T00.npz",
        )
    built = data / "derived" / "klodzko-extended"
    return Box(built / "mesh.parquet", built / "boundaries.geojson", None)


def hourly_csv(path: Path) -> tuple[list[datetime], dict[str, NDArray[np.float64]]]:
    """The inflow CSV as its hours and one array per column."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    hours = [datetime.fromisoformat(r["hour"].replace("Z", "+00:00")) for r in rows]
    cols = {k: np.array([float(r[k] or 0.0) for r in rows]) for k in rows[0] if k != "hour"}
    return hours, cols


def imgw_hourly(path: Path, station: str, hours: list[datetime]) -> NDArray[np.float64]:
    """A station's hourly discharge on ``hours``; NaN where it has no reading."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["station_id", "datetime", "discharge_m3s_obs"])
    ids = np.array([str(s) for s in t.column("station_id").to_pylist()])
    keep = ids == station
    when = [d for d, k in zip(t.column("datetime").to_pylist(), keep, strict=True) if k]
    q = np.asarray(t.column("discharge_m3s_obs").to_numpy(zero_copy_only=False))[keep]
    by_hour = {d.astimezone(UTC): float(v) for d, v in zip(when, q, strict=True)}
    return np.array([by_hour.get(h, np.nan) for h in hours])


def imgw_daily(path: Path, station: str, hours: list[datetime]) -> NDArray[np.float64]:
    """A station's daily mean discharge (IMGW ``codz``), linear between noons, on ``hours``."""
    days: list[float] = []
    q: list[float] = []
    with path.open(encoding="cp1250", newline="") as f:
        for outer in csv.reader(f):
            # Each row is one quoted field holding the comma-separated record.
            r = next(csv.reader([",".join(outer)])) if len(outer) == 1 else outer
            if r[0].strip() != station or not r[7].strip():
                continue
            day = datetime(int(r[3]) - (int(r[9]) >= 11), int(r[9]), int(r[5]), 12, tzinfo=UTC)
            days.append(day.timestamp())
            q.append(float(r[7]))
    order = np.argsort(days)
    x = np.array([h.timestamp() for h in hours])
    return np.interp(x, np.array(days)[order], np.array(q)[order])


def hold_last(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """``q`` with each missing reading replaced by the last one before it."""
    out = q.copy()
    for k in range(1, out.size):
        if np.isnan(out[k]):
            out[k] = out[k - 1]
    if np.isnan(out).any():
        raise ValueError("the series starts without a reading")
    return out


def inflow_set(name: str, data: Path) -> tuple[list[datetime], dict[str, NDArray[np.float64]]]:
    """The hourly inflows of set ``name`` (``lag4`` or ``imgw``), observed Kłodzko dropped."""
    raw = data / "raw"
    hours, cols = hourly_csv(raw / "s3-powodz-2024" / "klodzko-box_inflows-lag4.csv")
    cols = {k: v for k, v in cols.items() if k not in ("total", "klodzko_obs")}
    if name == "imgw":
        hourly = raw / "app-seed" / "imgw-hourly-2024-09.parquet"
        for column, station in GAUGED.items():
            cols[column] = hold_last(imgw_hourly(hourly, station, hours))
        daily = raw / "imgw" / "x" / "codz" / "codz_2024.csv"
        cols[NYSA] = cols[NYSA] + imgw_daily(daily, BYSTRZYCA_STREAM, hours)
    elif name != "lag4":
        raise ValueError(f"unknown inflow set {name!r}")
    # Gauged and unlagged in both sets; only the extended box's boundaries name it.
    hourly = raw / "app-seed" / "imgw-hourly-2024-09.parquet"
    cols[SCINAWKA] = hold_last(imgw_hourly(hourly, GORZUCHOW, hours))
    return hours, cols


def series_at(hours: list[datetime], q: NDArray[np.float64], a: datetime, b: datetime) -> float:
    """Mean of the linear series ``q`` over [a, b]: the trapezoid of its two ends."""
    x = np.array([h.timestamp() for h in hours])
    qa, qb = np.interp([a.timestamp(), b.timestamp()], x, q)
    return float(0.5 * (qa + qb))


def load_boundaries(
    path: Path,
) -> tuple[list[OpenBoundary], list[dict[str, Any]], list[dict[str, Any]]]:
    """The open stretches, and the inflow/outflow and point-source features, of ``path``."""
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    stretches: list[OpenBoundary] = []
    edges: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    for feature in features:
        p = feature["properties"]
        if p["kind"] in ("Inflow", "NormalDepth"):
            line = [(float(x), float(y)) for x, y in p["line_midpoints"]]
            stretches.append(OpenBoundary(p["name"], line, float(p["tolerance_m"])))
            edges.append(p)
        elif p["kind"] == "PointSource":
            points.append({**p, "xy": tuple(feature["geometry"]["coordinates"][:2])})
    return stretches, edges, points


def columns_of(p: dict[str, Any]) -> list[str]:
    return [str(p[k]) for k in ("column", "plus_column") if p.get(k)]


def phases(
    hours: list[datetime],
    cols: dict[str, NDArray[np.float64]],
    edges: list[dict[str, Any]],
    points: list[dict[str, Any]],
    start: datetime = START,
    end: datetime = END,
) -> tuple[list[SimulationPhase], list[datetime]]:
    """Hourly phases from ``start`` to ``end``, the hour holding S1_TIME split at it."""
    hourly = {
        start + timedelta(hours=k) for k in range(int((end - start) / timedelta(hours=1)) + 1)
    }
    cuts = sorted(hourly | ({S1_TIME} if start < S1_TIME < end else set()))
    out: list[SimulationPhase] = []
    for a, b in pairwise(cuts):

        def q(p: dict[str, Any], a: datetime = a, b: datetime = b) -> float:
            return sum(series_at(hours, cols[c], a, b) for c in columns_of(p))

        conditions: dict[str, Inflow | NormalDepth] = {}
        for p in edges:
            if p["kind"] == "Inflow":
                conditions[p["name"]] = Inflow(q(p), float(p["energy_slope"]))
            else:
                conditions[p["name"]] = NormalDepth(float(p["slope"]))
        sources = [PointSource(q(p), p["xy"], float(p["radius_m"])) for p in points]
        out.append(SimulationPhase((b - a).total_seconds(), sources, conditions))
    return out, cuts


def split_segments(schedule: list[SimulationPhase]) -> list[list[SimulationPhase]]:
    """``schedule`` cut into runs of whole phases at most SEGMENT_H hours long."""
    out: list[list[SimulationPhase]] = [[]]
    length = 0.0
    for ph in schedule:
        if out[-1] and length + ph.duration_s > SEGMENT_H * 3600.0 + 1e-6:
            out.append([])
            length = 0.0
        out[-1].append(ph)
        length += ph.duration_s
    return out


@dataclass(frozen=True)
class Segmented:
    """A run's geometry (solver order), its snapshots joined, and its totals."""

    xy: NDArray[np.float64]
    zb: NDArray[np.float64]
    area: NDArray[np.float64]
    perm: NDArray[np.int64]
    t: NDArray[np.float64]
    depth: NDArray[np.float64]
    hv: NDArray[np.float64]
    totals: dict[str, Any]


def run_segments(schedule: list[SimulationPhase], work: Path, **config: Any) -> Segmented:
    """Run ``schedule`` in SEGMENT_H-hour segments, each its own workflow started from the
    last one's final state and saved under ``work``, so a run that macOS drops resumes
    after the last saved segment. ``config`` goes to WorkflowConfig."""
    work.mkdir(parents=True, exist_ok=True)
    initial = config.pop("initial_state_source", None)
    order = config.pop("initial_state_order", "solver")
    segments = split_segments(schedule)
    offset = 0.0
    for k, part in enumerate(segments):
        seg = work / f"segment-{k:03d}.npz"
        if not seg.exists():
            wf = SWEWorkflow(
                WorkflowConfig(
                    output_interval_s=OUTPUT_S,
                    dt_max=1.0,
                    cfl_interval=10,
                    cfl=0.8,
                    progress=False,
                    track_clamp_mass=True,
                    capture_momentum_snapshots=True,
                    initial_state_source=initial,
                    initial_state_order=order,
                    geometry_cache_dir=str(work / "geometry-cache"),
                    solver_impl="gpu_resident_batch",
                    **config,
                )
            )
            wf.prepare()
            if wf.geom is None:
                raise RuntimeError("the workflow built no geometry")
            if not (work / "geometry.npz").exists():
                np.savez(
                    work / "geometry.npz",
                    xy=np.asarray(wf.geom.world_centroid, dtype=np.float64),
                    zb=np.asarray(wf.geom.zb, dtype=np.float64),
                    area=np.asarray(wf.geom.area, dtype=np.float64),
                    perm=np.asarray(wf.perm),
                )
            t0 = time.perf_counter()
            r = wf.run(part)
            if r.hv_snapshots is None or r.hu_final is None or r.hv_final is None:
                raise RuntimeError("the run returned no momentum")
            np.savez(
                seg,
                t=offset + np.asarray(r.snap_times, dtype=np.float64),
                h=np.stack(r.snapshots),
                hv=np.stack(r.hv_snapshots),
                h_final=r.h_final,
                hu_final=r.hu_final,
                hv_final=r.hv_final,
                wall_s=time.perf_counter() - t0,
                steps=r.steps_total,
                injected=r.volume_injected_m3,
                volume_final=r.volume_final_m3,
                clamp=r.clamp_mass_m3 or 0.0,
                **{f"out_{name}": v[-1] for name, v in r.boundary_volumes_m3.items()},
            )
            print(f"{work.name}: segment {k + 1}/{len(segments)} done", flush=True)
        last = np.load(seg)
        initial = {"h": last["h_final"], "hu": last["hu_final"], "hv": last["hv_final"]}
        order = "solver"
        offset += sum(ph.duration_s for ph in part)

    g = np.load(work / "geometry.npz")
    parts = [np.load(work / f"segment-{k:03d}.npz") for k in range(len(segments))]
    # A time can be snapshotted twice (an output tick on a phase's end, a segment's first
    # snapshot repeating the last one's): keep each time once, its first snapshot.
    keep: list[NDArray[np.bool_]] = []
    last = -1.0
    for p in parts:
        t = p["t"]
        m = np.r_[t[0] > last, np.diff(t) > 0] if t.size else np.zeros(0, bool)
        keep.append(m)
        last = float(t[-1]) if t.size else last

    def joined(key: str) -> NDArray[np.float64]:
        return np.concatenate([p[key][m] for p, m in zip(parts, keep, strict=True)]).astype(
            np.float64
        )

    depth = joined("h")
    totals = {
        "wall_s": float(sum(float(p["wall_s"]) for p in parts)),
        "steps": int(sum(int(p["steps"]) for p in parts)),
        "volume_injected_m3": float(sum(float(p["injected"]) for p in parts)),
        "volume_final_m3": float(parts[-1]["volume_final"]),
        "volume_start_m3": float(np.sum(depth[0] * g["area"])),
        "boundary_volumes_m3": {
            name[4:]: np.sum([p[name] for p in parts], axis=0).tolist()
            for name in parts[0].files
            if name.startswith("out_")
        },
        "clamp_mass_m3": float(sum(float(p["clamp"]) for p in parts)),
    }
    return Segmented(
        g["xy"], g["zb"], g["area"], g["perm"], joined("t"), depth, joined("hv"), totals
    )


def contingency(
    sim: NDArray[np.bool_], obs: NDArray[np.bool_], area: NDArray[np.float64]
) -> dict[str, float]:
    """Hit rate, false alarm ratio and CSI by area."""
    hit = float(area[sim & obs].sum())
    miss = float(area[~sim & obs].sum())
    false = float(area[sim & ~obs].sum())
    return {
        "hit_rate": hit / (hit + miss) if hit + miss else float("nan"),
        "false_alarm_ratio": false / (hit + false) if hit + false else float("nan"),
        "csi": hit / (hit + miss + false) if hit + miss + false else float("nan"),
        "obs_ha": (hit + miss) / 1e4,
        "sim_ha": (hit + false) / 1e4,
    }


def nse(sim: NDArray[np.float64], obs: NDArray[np.float64]) -> float:
    return float(1.0 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))


def transect_lengths(polygons: NDArray[Any], y: float, x0: float, x1: float) -> NDArray[np.float64]:
    """Length of the line y = ``y``, x0..x1, inside each polygon."""
    line = shapely.LineString([(x0, y), (x1, y)])
    return np.asarray(shapely.length(shapely.intersection(polygons, line)), dtype=np.float64)


def union_shp(path: Path | str, where: str | None = None) -> Any:
    """The union of a shapefile's polygons in EPSG:2180, optionally filtered by ``where``."""
    import geopandas as gpd

    g = gpd.read_file(path, where=where).to_crs(2180)
    return shapely.union_all(g.geometry.to_numpy())


def observations(data: Path) -> dict[str, Any]:
    cems = data / "raw" / "cems" / "x"
    s1 = cems / "EMSR756_AOI03_DEL_PRODUCT_v1" / "EMSR756_AOI03_DEL_PRODUCT_{}_v1.shp"
    gra = cems / "EMSR756_AOI13_GRA_PRODUCT_v1" / "EMSR756_AOI13_GRA_PRODUCT_{}_v1.shp"
    s2 = cems / "EMSR756_AOI03_DEL_MONIT01_v1" / "EMSR756_AOI03_DEL_MONIT01_{}_v1.shp"
    dlr = data / "raw" / "zki" / "Sentinel-1_DLR-Wassermasken_20-09-2024_P08.zip"
    return {
        "s1_flood": union_shp(Path(str(s1).format("observedEventA"))),
        "s1_mask": shapely.intersection(
            union_shp(Path(str(s1).format("areaOfInterestA"))),
            union_shp(
                Path(str(s1).format("imageFootprintA")),
                "or_src_id = 2 AND obj_type = 'Image Footprint'",
            ),
        ),
        "traces": union_shp(Path(str(gra).format("observedEventA"))),
        "s2_flood": union_shp(Path(str(s2).format("observedEventA"))),
        "s2_mask": shapely.intersection(
            union_shp(Path(str(s2).format("areaOfInterestA"))),
            shapely.difference(
                union_shp(
                    Path(str(s2).format("imageFootprintA")),
                    "or_src_id = 3 AND obj_type = 'Image Footprint'",
                ),
                union_shp(Path(str(s2).format("imageFootprintA")), "obj_type LIKE 'Not Analysed%'"),
            ),
        ),
        # A string: Path would fold the "//" GDAL needs before an absolute path.
        "dlr_mask": union_shp(f"/vsizip/{dlr}/P08/footprint/footprint.shp"),
    }


def dlr_flood(data: Path, xy: NDArray[np.float64]) -> NDArray[np.bool_]:
    """DLR's 20 Sep Sentinel-1 water at each point, less its Sentinel-2 reference water."""
    import rasterio
    from rasterio.warp import transform

    zip_path = data / "raw" / "zki" / "Sentinel-1_DLR-Wassermasken_20-09-2024_P08.zip"
    water = []
    for name in (
        "dlr_sentinel1_watermask_20240920_clipped.tif",
        "dlr_sentinel2_reference_watermask.tif",
    ):
        with rasterio.open(f"/vsizip/{zip_path}/P08/{name}") as r:
            lon, lat = transform("EPSG:2180", r.crs, xy[:, 0].tolist(), xy[:, 1].tolist())[:2]
            water.append(np.array([v[0] for v in r.sample(zip(lon, lat, strict=True))]) == 1)
    return water[0] & ~water[1]


def klodzko_obs(data: Path, hours: list[datetime]) -> dict[str, NDArray[np.float64]]:
    import pyarrow.parquet as pq

    path = data / "raw" / "app-seed" / "imgw-hourly-2024-09.parquet"
    t = pq.read_table(path).to_pandas()
    g = t[t.station_id.astype(str) == KLODZKO].set_index("datetime")
    return {
        "q": g.discharge_m3s_obs.reindex(hours).to_numpy(dtype=np.float64),
        "level_cm": g.water_level_cm_obs.reindex(hours).to_numpy(dtype=np.float64),
    }


def landuse_mesh(mesh: Path, bdot: Path, out: Path) -> dict[str, float]:
    """Write ``mesh`` to ``out`` with Manning n from land cover only; return area shares.

    ``bdot`` is GUGiK's BDOT10k county package (``<teryt>_GPKG.zip``). A cell takes the
    LANDUSE_N of the layer under its centroid (pavé's ``--land-use`` rule), else
    LANDUSE_DEFAULT_N; the survey codes' n is dropped with the rest.
    """
    import zipfile

    import geopandas as gpd
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(mesh)
    cells = shapely.from_wkb(table.column("geometry").to_pylist())
    c = shapely.centroid(cells)
    x, y = shapely.get_x(c), shapely.get_y(c)
    bbox = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    n = np.full(x.size, np.nan)
    with zipfile.ZipFile(bdot) as z:
        names = z.namelist()
    for code, value in LANDUSE_N.items():
        layer = next(m for m in names if m.endswith(f"_OT_{code}_A.gpkg"))
        g = gpd.read_file(f"/vsizip/{bdot}/{layer}", bbox=bbox).to_crs(2180)
        if g.empty:
            continue
        hit = shapely.contains_xy(shapely.union_all(g.geometry.to_numpy()), x, y)
        n[hit & np.isnan(n)] = value
    area = table.column("area_m2").to_numpy()
    shares = {
        f"{v}": float(area[n == v].sum() / area.sum()) for v in sorted(set(LANDUSE_N.values()))
    }
    shares["default"] = float(area[np.isnan(n)].sum() / area.sum())
    n[np.isnan(n)] = LANDUSE_DEFAULT_N
    i = table.column_names.index("manning_n")
    pq.write_table(table.set_column(i, "manning_n", pa.array(n)), out)
    return shares


def peak(t: list[datetime], v: NDArray[np.float64]) -> dict[str, Any]:
    k = int(np.nanargmax(v))
    return {"value": float(v[k]), "time": t[k].isoformat()}


def run(args: argparse.Namespace) -> dict[str, Any]:
    import pyarrow.parquet as pq

    box = box_files(args.data, args.box)
    tag = f"{args.box}-{args.inflows}-{args.manning}" + (
        f"-smoke{args.smoke_hours}h" if args.smoke_hours else ""
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hours, cols = inflow_set(args.inflows, args.data)
    stretches, edges, points = load_boundaries(box.boundaries)
    start = START if box.start_state else hours[0]
    end = start + timedelta(hours=args.smoke_hours) if args.smoke_hours else END
    schedule, _ = phases(hours, cols, edges, points, start, end)

    mesh, shares = box.mesh, None
    if args.manning == "landuse":
        mesh = args.output_dir / f"{tag}-mesh.parquet"
        bdot = args.data / "raw" / "bdot10k-0208" / "0208_GPKG.zip"
        shares = landuse_mesh(box.mesh, bdot, mesh)
    if box.start_state:
        state = np.load(box.start_state)
        order = str(state["saved_order"]) if "saved_order" in state.files else "solver"
        initial: dict[str, object] | None = {k: state[k] for k in ("h", "hu", "hv")}
    else:
        order, initial = "original", None

    seg = run_segments(
        schedule,
        args.output_dir / tag,
        mesh_source=str(mesh),
        # The app's box predates pavé's verdict footer.
        allow_unverified_mesh=True,
        manning_n=0.045,
        open_boundaries=stretches,
        initial_state_source=initial,
        initial_state_order=order,
    )
    xy, zb, area, perm, depth, hv = seg.xy, seg.zb, seg.area, seg.perm, seg.depth, seg.hv
    when = [start + timedelta(seconds=float(s)) for s in seg.t]

    # (a) discharge across the whole box at the gauge's northing, (b) the gauge cell's level.
    polygons = shapely.from_wkb(pq.read_table(box.mesh, columns=["geometry"]).column(0).to_pylist())
    lengths = transect_lengths(
        polygons, GAUGE_XY[1], float(xy[:, 0].min()) - 100, float(xy[:, 0].max()) + 100
    )[perm]
    q_sim = hv @ lengths
    gauge = int(np.argmin(np.hypot(xy[:, 0] - GAUGE_XY[0], xy[:, 1] - GAUGE_XY[1])))
    level_sim = (zb[gauge] + depth[:, gauge] - GAUGE_ZERO_M) * 100.0
    on_hour = [k for k, t in enumerate(when) if t.minute == 0 and t.second == 0]
    t_hour = [when[k] for k in on_hour]
    obs = klodzko_obs(args.data, t_hour)
    gauge_scores = {}
    for key, sim in (("q", q_sim[on_hour]), ("level_cm", level_sim[on_hour])):
        ok = ~np.isnan(obs[key])
        gauge_scores[key] = {
            "sim_peak": peak(t_hour, sim),
            "obs_peak": peak(t_hour, obs[key]),
            "nse": nse(sim[ok], obs[key][ok]),
            "series": [
                [t.isoformat(), float(s), float(o)]
                for t, s, o in zip(t_hour, sim, obs[key], strict=True)
            ],
        }

    # (c) extent at the S1 time, (d) traces against the maximum depth.
    o = observations(args.data)
    k1 = int(np.argmin([abs((t - S1_TIME).total_seconds()) for t in when]))
    banks = depth[int(np.argmin([abs((t - START).total_seconds()) for t in when]))] > START_WET_M
    in_mask = shapely.contains_xy(o["s1_mask"], xy[:, 0], xy[:, 1]) & ~banks
    flooded = shapely.contains_xy(o["s1_flood"], xy[:, 0], xy[:, 1])
    extent = {
        f"{d:.2f}": contingency(depth[k1][in_mask] > d, flooded[in_mask], area[in_mask])
        for d in DEPTHS_M
    }
    traced = shapely.contains_xy(o["traces"], xy[:, 0], xy[:, 1]) & ~banks
    h_max = depth.max(axis=0)
    traces = {
        "trace_ha": float(area[traced].sum() / 1e4),
        "hit_rate": float(area[traced & (h_max > TRACE_DEPTH_M)].sum() / area[traced].sum()),
    }

    late: dict[str, Any] = {}
    for key, t, flood in (
        ("s2_18sep", S2_TIME, shapely.contains_xy(o["s2_flood"], xy[:, 0], xy[:, 1])),
        ("dlr_20sep", DLR_TIME, dlr_flood(args.data, xy)),
    ):
        mask = o["s2_mask"] if key.startswith("s2") else o["dlr_mask"]
        scored = shapely.contains_xy(mask, xy[:, 0], xy[:, 1]) & ~banks
        reached = when[0] <= t <= when[-1]
        h = (
            depth[int(np.argmin([abs((w - t).total_seconds()) for w in when]))]
            if reached
            else h_max
        )
        late[key] = {
            "against": "snapshot" if reached else "maximum depth",
            "scored_ha": float(area[scored].sum() / 1e4),
            **{
                f"{d:.2f}": contingency(h[scored] > d, flood[scored], area[scored])
                for d in DEPTHS_M
            },
        }

    gates = None
    if tag == GATED_RUN:
        q, lv = gauge_scores["q"], gauge_scores["level_cm"]

        def late_h(p: dict[str, Any]) -> float:
            dt = datetime.fromisoformat(p["sim_peak"]["time"]) - datetime.fromisoformat(
                p["obs_peak"]["time"]
            )
            return abs(dt.total_seconds()) / 3600.0

        gates = {
            "level_peak": abs(lv["sim_peak"]["value"] - lv["obs_peak"]["value"]) / 100.0
            <= GATES["level_m"]
            and late_h(lv) <= GATES["peak_h"],
            "q_peak": abs(q["sim_peak"]["value"] / q["obs_peak"]["value"] - 1.0) <= GATES["q_frac"]
            and late_h(q) <= GATES["peak_h"],
            "s1_hit_rate": extent["0.10"]["hit_rate"] >= GATES["s1_hit_rate"],
        }

    inflow_hm3 = (
        sum(
            ph.duration_s
            * (
                sum(b.discharge_m3s for b in ph.boundaries.values() if isinstance(b, Inflow))
                + sum(src.discharge_m3s for src in ph.sources if isinstance(src, PointSource))
            )
            for ph in schedule
        )
        / 1e6
    )
    summary = {
        "run": tag,
        "start": start.isoformat(),
        "mesh": str(mesh),
        "landuse_n_area_shares": shares,
        "cells": int(xy.shape[0]),
        **seg.totals,
        "inflow_hm3": inflow_hm3,
        "klodzko_obs_hm3": float(np.nansum(obs["q"]) * 3600 / 1e6),
        "s1_snapshot": when[k1].isoformat(),
        "gauge_in_sample": gauge_scores,
        "extent_s1": extent,
        "traces": traces,
        "late_maps": late,
        "gates": gates,
    }
    np.savez_compressed(
        args.output_dir / f"{tag}.npz",
        xy=xy,
        h_s1=depth[k1].astype(np.float32),
        h_max=h_max.astype(np.float32),
        in_mask=in_mask,
        flooded=flooded,
        traced=traced,
    )
    (args.output_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Kłodzko September 2024 real-event check")
    parser.add_argument("--inflows", choices=("lag4", "imgw"), default="lag4")
    parser.add_argument(
        "--data", type=Path, default=Path.home() / ".cache/deceris/benchmarks/nysa2024"
    )
    parser.add_argument("--box", choices=("app", "extended"), default="app")
    parser.add_argument("--manning", choices=("mesh", "landuse"), default="mesh")
    parser.add_argument("--smoke-hours", type=int, default=0, help="stop after N hours, gauge only")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/klodzko2024"))
    s = run(parser.parse_args())
    g = s["gauge_in_sample"]
    print(
        f"{s['run']}: Q peak {g['q']['sim_peak']} vs {g['q']['obs_peak']} NSE {g['q']['nse']:.2f} | "
        f"level peak {g['level_cm']['sim_peak']} vs {g['level_cm']['obs_peak']} | "
        f"S1 CSI@0.10 {s['extent_s1']['0.10']['csi']:.2f} | traces hit {s['traces']['hit_rate']:.2f} | "
        f"gates {s['gates']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
