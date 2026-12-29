# Benchmark Survey — Results

**Status: done.** Survey on 2026-12-22 at `70a6cd4`; every suite re-run that day on an Apple
M1 Max through MoltenVK ([local-run.md](local-run.md)). Nothing in the solver or the harnesses
was changed.

## What exists

- Analytical: lake at rest, Stoker, Ritter, Thacker bowl, 8 SWASHES cases, 10 open-boundary
  cases.
- Against the repo's own 1D axisymmetric solve: radial dam break, Environment Agency Test 4.
- Environment Agency SC120002 Tests 1, 2, 3, 4, 5, 6A and 6B, gated mostly on invariants and
  on ranges from the report's prose, not on the package envelopes it plots.

Detail in [inventory.md](inventory.md).

## Measured state

- Test suite on the GPU: 826 passed, 1 skipped (digitised Test 6 laboratory levels are not in
  the repo), 0 failed.
- First order: every gate passes except Test 6A's first peak at G5, 0.0714 m against
  0.08 to 0.125 m.
- MUSCL: every gate passes except two in the open-boundary suite: uniform-flow order 0.775
  against 0.9, and Stoker free-outflow reflection 5.88 % against 5 %.
- Thin margins: Thacker bowl 17.27 % against 18 %; M2 backwater 1.323 % against 1.5 %; with
  MUSCL, Ritter through a cut 8.7e-4 m against 1e-3 m.
- Ritter front position: 13.93 % against 15 %, and it does not fall with refinement (0.112,
  0.127, 0.139, 0.138, 0.127 from dx 8 m to 0.5 m). MUSCL leaves it at 13.42 %.
- Fresh numbers match the efforts' `results.md` to the printed digits elsewhere.

## Findings on the existing suites

- Test 6B is gated on Test 6A's bands scaled by Froude, but roughness is not scaled between
  the two (n 0.01 and 0.05). Against the report's own 6B envelope read from its figures
  (G5 about 1.8 to 2.45 m), the first-order first peak of 1.69 m is low; MUSCL gives 1.81 m.
  See [ea-sc120002.md](ea-sc120002.md) and [rd51.md](rd51.md).
- Test 5 arrivals are 5 to 15 % later than HEC-RAS and at the late edge of the package
  spread. The inflow enters as a volume source with no momentum.
- Test 3 point 2 ends at 9.798 m at first order, the low end of the package band
  (9.79 to 9.835 m); MUSCL gives 9.808 m.
- No velocity is compared with measured data anywhere.
- `flood_propagation.md` lists gates the code does not use: the code has volume 1e-3,
  arrival 0.10, depth 0.05, speed 0.05. Other stale harness texts are listed in
  [inventory.md](inventory.md).
- `inundation/scripts/build-kp-macos.sh` defaults its venv to the repo's parent directory;
  the README line works only with the venv path passed.
- Three test files import the Vulkan module with no skip guard and fail on a machine
  without `kp`.

## Not covered by any recognised benchmark

Environment Agency Tests 7, 8A and 8B; rain; infiltration; culverts; building arrays; wind,
pressure and surge; per-cell roughness; any mesh that is not a regular quad grid; the NVIDIA
production path as validation.

## Candidates, ranked

1. Rain with an analytical reference: SWASHES MacDonald with rain (in the installed binary),
   the Woolhiser and Liggett kinematic plane, the tilted V-catchment. No data needed.
2. Gate Tests 2, 3, 5 and 6B on the package envelopes and the HEC-RAS values, velocities
   included. The LISFLOOD-FP 8.0 archive gives numeric gauge series for Tests 4 and 5.
3. Test 6A velocities against the laboratory measurements.
4. Test 8A (rain and a point source, 2 m urban). The solver has every feature; the data is
   not in the public archive (Tests 1 to 7 only) and must be requested from the Environment
   Agency. Test 8B can follow with the manhole as a prescribed source.
5. Laboratory urban sets with building arrays: Soares-Frazão and Zech (2008), Testa et al.
   (2007), Cea et al. (2010). Data routes unverified.
6. Merewether (Smith et al. 2016), recommended by the Environment Agency report itself.
7. Test 7 (Severn): open data with a culvert, a bridge and a rating-curve outflow. Needs
   the river in the 2D mesh and a rating-curve boundary.
8. Malpasset.
9. Tidal basins (Lynch and Gray 1978) and the NTHMP run-up set.
10. Toro Riemann set, Dressler, Thacker radial, Sampson.

Citations, DOIs, data sources and the list of unverified items are in
[literature.md](literature.md).

## After the drainage network (effort 49) and the measured-flood report

The survey above was made at `70a6cd4`. The repo then moved to `bffcf5f`, which adds a
drainage network coupled to the street, checked against SWMM on five small networks. On
the same day an internal report, "Does the solver match measured floods?", compared the
solver with the A Coruña street rig, the Liège street networks and the September 2024
flood at Kłodzko and on the lower Nysa; its harnesses are not yet in the repo. Both change
the list above.

Every suite was re-run at `bffcf5f` ([rerun-bffcf5f.md](rerun-bffcf5f.md)): 904 tests pass
and 6 skip (5 need SWMM, and pass with it installed); the report gives the same verdicts;
all 871 gate values of the 11 report suites and 226 of the MUSCL runs are bit-identical to
`70a6cd4`. A run with no network is unchanged by the network code. The SWMM table of
effort 49 reproduces to the digit. On an 80 000-cell plain with 401 nodes the network adds
0.99 ms per step, against the 0.32 ms effort 49 gives for Kłodzko; the mesh and machine
differ, so this is flagged, not called a regression.

What changes:

- Test 8B can run with a real pipe: circular 1.4 m conduit, 1 m² manhole, free outfall and
  buildings are all supported. It needs an inflow series (the solver takes one, the workflow
  and its phases do not), a spin-up to
  the 1.6 m³/s baseflow, and a decision on coupling: the specification says the street does
  not affect the manhole's outflow, and the network's exchange is two-way.
- The Test 8 data exists: Zenodo record 15256842 holds Test 8A and 8B zips identical byte
  for byte to the Environment Agency's original archive. No licence is stated, and the road
  and building outlines may be Ordnance Survey data, so committing them needs a decision.
- Test 7 still cannot run with a 1D river: the network has no open irregular sections,
  rating curve or bank weirs. Only a fully 2D variant is possible.
- The network's exchange with the street is checked only against the repo's own float64
  reference, and the SWMM cases are pipes only under dry streets, six nodes at most.
- A Coruña (Zenodo 7941067) is already run as a surface case with inlets as holes. It
  measures inlets, manholes and outfall, so it is the first measured case for the network.
- "Nothing is compared with measured data" and "no rain benchmark" will stop being true
  once those harnesses land.
- The M1 Max and an RTX 2060 agree to 0.03 mm on A Coruña, the first cross-GPU evidence
  on a validation case.

The Liège flow split, which the report puts down to turbulence, is probably not turbulence
([junctions-and-events.md](junctions-and-events.md)):

- Published 2D results on the same data are within 2.5 points, 4 at worst. The report has
  the bifurcation off by −26 to +16 points.
- Turning a turbulence closure on or off moves the split by 2 % or less in four studies.
- Outlet depth moved by 1 mm moves the bifurcation split by up to 46 points at a Froude
  number of 0.2 (Li et al. 2021). Whether the harness holds the measured outlet depth to a
  millimetre is the first thing to check; effort 21 notes that depth boundaries partly
  reflect.
- The published runs put 40 to 50 cells across a street; the report used 20.

Kłodzko:

- Discharge matched and level 0.77 m low cannot come from a channel bed missing from the
  DEM, which would raise the level. Candidates: a datum offset between the gauge zero and
  the DEM, friction too low at the gauge, banks too low in the DEM.
- A hit rate of 0.92 is in the published range; a false-alarm ratio of 0.73 is far outside
  it. Published practice scores only where the radar can see water (no town, forest or
  shadow) and removes permanent water first.

Revised candidates, in addition to the ranked list above:

1. Liège diagnosis: computed outlet depth against the target, then 10, 20 and 40 cells
   across a street. A harness check, not a solver change.
2. A Coruña with the drainage network, then the Sheffield manhole exchange data (Zenodo
   10683906) and the A Coruña gully street (Zenodo 3754092) for the inlet rating, which
   the report found captures too much.
3. Test 8A, then 8B with the pipe.
4. Rain with an analytical reference, as before.
5. Test 7 moves up: surveyed cross-sections and a rating curve isolate stage for a known
   channel, which is the Kłodzko miss.
6. The five SWMM quality-assurance stress networks that need no unsupported element
   (flat, constriction, drop, siphon, offsets): stability evidence, with SWMM as the only
   reference.
7. Mixed free-surface and pressurised pipe cases for the constant slot (Kerger et al. 2011
   exact; Trajkovic et al. 1999 laboratory).

Shared code for the scientific and the measured-flood tracks: the solver returns full-field
snapshots held in host memory and has no gauge or maximum output (`workflow.py`). The
measured-flood harnesses already derive gauge levels, discharge at a gauge, maximum depth
and extent scores from snapshots. Those helpers should move to `bench/common.py` first,
and both tracks then use them. No solver change is needed for this.

## Files

| File | Content |
| --- | --- |
| [inventory.md](inventory.md) | Benchmarks in the repo, status, doc and code mismatches, capabilities with no benchmark |
| [ea-sc120002.md](ea-sc120002.md) | Environment Agency Tests 1 to 8B: specification, package spread, mapping to the repo |
| [rd51.md](rd51.md) | HEC-RAS 5.0.4 on the same tests: values read from its plots |
| [literature.md](literature.md) | Shaw et al. (2021) and a survey of other recognised benchmarks, with DOIs |
| [local-run.md](local-run.md) | Every suite and gate measured on the Mac at `70a6cd4`, against thresholds and the documented values |
| [rerun-bffcf5f.md](rerun-bffcf5f.md) | The same suites at `bffcf5f`, value by value against `70a6cd4`; the drainage network's capability and validation |
| [drainage-literature.md](drainage-literature.md) | Benchmarks for the drainage network: Test 8B, pipe dynamic wave, sewer and street exchange |
| [junctions-and-events.md](junctions-and-events.md) | Flow division at junctions; validating against satellite extent and real events |
