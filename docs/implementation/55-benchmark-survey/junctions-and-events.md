# Flow division at junctions, and validation against real events

Research only; nothing in the repo was edited. Repo HEAD `bffcf5f`.

"Our solver" figures in Part A, and the Kłodzko figures in Part B, are from the internal report
"Does the solver match measured floods?" of 2026-12-22 (A Coruña, Liège, Kłodzko and lower Nysa
harnesses, not yet in the repo).

Tags: **V** = verified (DOI resolved via Crossref/OpenAlex and the statement read in the full text or the
abstract, as noted); **U** = unverified; **I** = my inference.

---

## Part A — Flow division at junctions, bifurcations and crossroads

### A0. Short answer to "do published 2D SWE results on the Liège data show the same split error?"

**No.** Wolf2D (finite volume on a Cartesian grid with depth-averaged k-ε, ≥ 40 cells per street width,
measured outlet depth imposed exactly) reproduces the Liège partitions to within the experimental
uncertainty in most cases:

| Case | Error reported |
|---|---|
| Junctions and bifurcations, d < 5 | "agree well" (Li 2021 WRR, V) |
| Bifurcation main branch, h/b > 0.4 | systematically overpredicted, up to 4 % (Li 2021 WRR, V) |
| Districts CO, Px5, BD | ≤ 2 pp (Li 2024 WRR, V) |
| District CE (large open square) | about 4 pp (Li 2021 J Hydrol and Li 2024 WRR, V) |

Our solver shows two errors:

- bifurcation branch 1 off by −26 to +16 pp, growing with depth/width;
- district outlet 2 about 4 points low in 40 of 40 tests.

The published 2D model does **not** show the first. It shows the second only in the open-square
layout (CE), and with the opposite sign (over, not under).

**What "resolved" it.** Nothing was resolved, because the published model never had the problem.
Comparing their setup with ours, the evidence ranks the likely causes as follows:

1. **Outlet boundary condition (strongest evidence, V).** In Li et al. 2021 WRR, changing the outlet
   depth by ±1 mm moves the bifurcation partition by:

   | Froude number | Partition change | Trend |
   |---|---|---|
   | F = 0.2 | about 46 pp → 5 pp | falls as d rises |
   | F = 0.3 | about 19 pp → 2 pp | falls as d rises |

   The district QR,3 moves by 30 pp → 1 pp at F = 0.2, and 2.5 pp → 0.3 pp at F = 0.6. The
   lateral-branch split is "strongly controlled" by the outlet depth ratio r. Li 2022 Sci Data says
   outflows are "very sensitive to the downstream boundary conditions".

   Our −26/+16 pp spread fits inside that sensitivity band (I). This alone could produce it if our
   open boundary does not hold the measured outlet depth (or the outlet weir relation) to about 1 mm.
   Rivière 2014 (V, abstract) adds that even a critical section in the lateral channel does not
   isolate the junction from downstream control once the lateral flow is drowned.

2. **Mesh type, resolution and orientation (V, abstract).** Ryckmans, Finaud-Guyot & Soares-Frazão
   2026 (J Hydroinf) find:
   - in street-aligned layouts, "models usually fail to correctly represent the flow dynamics,
     resulting in strong mesh sensitivity and inaccurate flow redistribution unless appropriate mesh
     types and resolutions are used";
   - in rotated layouts the mesh matters less.

   Wolf2D runs with 40–50 cells per street width (Li 2020 WRR Table 2, V). How many cells our runs
   put across a street is the first thing to check (I). The open data are on Zenodo:
   10.5281/zenodo.18347139, CC-BY-4.0, `DataBase.zip`, 14.1 MB (V).

3. **Turbulence closure (weakest lever for the partition, V).** Four sources point the same way:

   | Source | Finding |
   |---|---|
   | Arrault et al. 2016 (V, full text) | k-ε on vs off changes outlet partition by ≤ 1.5 % per face and ≤ 2 % per street, about 5× less than the grid effect |
   | Li et al. 2020 WRR §6.2 (V, full text) | discharge partition and surface profiles "remain generally insensitive to the particular turbulence model used (e.g., constant eddy viscosity and k-ε model)"; the closure mainly sets recirculation length and width |
   | Dewals et al. 2023 J Hydrol (V, abstract) | mean outlet-partition deviation 2.5 % with an eddy viscosity from depth and friction velocity, but 7.3 % with depth-averaged k-ε |
   | Dellinger et al. 2025 UWJ (V, abstract) | 2D with or without k-ε and 3D k-ω SST "can predict the flow discharge distribution and flow depths"; turbulence is needed for finite recirculation length and for realistic velocity and water-surface profiles |

   In Dewals 2023 the simpler closure did better. A turbulence term is worth adding for the velocity
   fields, but on this evidence it is unlikely to remove a 26 pp partition error (I).

4. **Large h/b and 3D flow.** Even k-ε Wolf2D degrades when h/b > 0.4: up to 4 % in the
   largest-discharge branch (Li 2021 WRR, V). Other sources agree:
   - Momplot et al. 2016 (V, abstract) describe a 3D helical recirculation in the lateral branch that
     appears as a function of Froude number and the upstream aspect ratio.
   - El Kadi Abderrezzak 2011 (V, abstract): for critical dividing flow a 2D model "hardly gives
     better predictions of the discharge ratios because of the presence of three-dimensional
     features".

   Our error grows with depth/width, which matches this mechanism in direction. Its size is 4–6×
   larger than the published 2D degradation (I).

**My suggested order (I):**

1. Re-run bifurcation tests with the exact measured outlet depth (or the facility's weir rating) at
   each outlet, and log the computed outlet depth against the target.
2. Run a mesh study at 10, 20 and 40 cells per street width, with and without an aligned quad mesh.
3. Only then add a cheap eddy viscosity ν_t = α·u*·h, the "depth and friction velocity" type in
   Dewals 2023. The α value used there is **U** (abstract only).

### A1. Experimental datasets

The access column says whether the paper itself is closed or open access.

| Study | DOI (Crossref V) | Geometry and regime | Measured | Data availability | Paper access |
|---|---|---|---|---|---|
| Neary & Odgaard 1993, JHE 119(11):1223–1230 | 10.1061/(ASCE)0733-9429(1993)119:11(1223) | 90° diversion, subcritical | 3D velocities; dividing stream plane | none known (U) | closed |
| Shettar & Murthy 1996, JHR 34:651–675 | 10.1080/00221689609498464 | 90° division | partition, surface profiles, separation zone; also runs a 2D k-ε MacCormack FV model | in paper only (U) | closed |
| Neary, Sotiropoulos & Odgaard 1999, JHE 125:126–140 | 10.1061/(ASCE)0733-9429(1999)125:2(126) | 90° diversion (3D numerical) | — | — | closed |
| Weber, Schumate & Mishra 2001, JHE 127(5):340–350 | 10.1061/(ASCE)0733-9429(2001)127:5(340) | 90° **combining** junction, equal widths | point-gauge depths, ADV 3D velocities and turbulence intensity, water-surface map on a 76.2 mm grid | abstract: "available for downloading on the Internet"; the current URL is U | closed |
| Ramamurthy et al. 2007, JHE 133:1135–1144 | 10.1061/(ASCE)0733-9429(2007)133:10(1135) | 90° dividing, equal widths | depths, LDA velocities; 3D model | in paper (U) | closed |
| Mignot, Paquier & Rivière 2008, JHR 46:723–738 | 10.1080/00221686.2008.9521918 | 4-branch cross, supercritical | 5 depth fields, more than 200 partitions; 2D SWE (Rubar20, U) "compare well"; jumps smeared over one cell | U | closed |
| Mignot, Rivière, Perkins & Paquier 2008, JHE 134:701–713 | 10.1061/(ASCE)0733-9429(2008)134:6(701) | 4-branch, supercritical | flow patterns, jump positions | U | closed |
| Rivière, Travin & Perkins 2011, WRR 47 | 10.1029/2011WR010504 | 4-branch, 2 in / 2 out, subcritical | partition correlation within ±5 % | HAL hal-00691087, bot-blocked | green OA |
| Rivière et al. 2014, JHE 140 | 10.1061/(ASCE)HY.1943-7900.0000835 | 3- and 4-branch, transcritical | partition as a function of downstream Froude number; drowned lateral flow is not isolated | U | closed |
| El Kadi Abderrezzak et al. 2011, JHR 49:231–238 | 10.1080/00221686.2011.558174 | 3-branch, critical division | partition, jumps; 2D model does not do better than the correlation | U | closed |
| Mignot et al. 2013, J Hydrol 494:10–19 | 10.1016/j.jhydrol.2013.04.023 | bifurcation with obstacles | partition | HAL hal-00840412, bot-blocked | green OA |
| Bazin, Mignot & Paquier 2017, JHR 55:72–84 | 10.1080/00221686.2016.1217947 | crossroads with obstacles | constant-eddy-viscosity 2D is accurate when deep and subcritical, even on a coarse mesh; partition errors when shallow or supercritical | HAL hal-01724983, bot-blocked | green OA |
| Momplot et al. 2016, JHR 55:63–71 | 10.1080/00221686.2016.1212409 | dividing flow, identical weirs | 2D vs 3D helical recirculation typology | HAL, bot-blocked | — |
| Finaud-Guyot et al. 2018, UWJ 15:242–250 | 10.1080/1573062X.2018.1433861 | 1/200 district (ICube Strasbourg, I) | per-street inflow and outflow | U | — |
| Ibrahim et al. 2022, JHE 148 | 10.1061/(ASCE)HY.1943-7900.0002002 | T-bifurcation, reduced side width; 668 new + 299 literature cases | partition correlations, sub- and transcritical | U | — |
| Li et al. 2019 HESS 23:1567 / 2021 WRR 57 / 2021 J Hydrol 603:127034 / 2022 Sci Data 9 | 10.5194/hess-23-1567-2019; 10.1029/2021WR029666; 10.1016/j.jhydrol.2021.127034; 10.1038/s41597-022-01282-w | Liège junctions (19), bifurcations (51), districts | inlet depths (±1 mm), outlet Q via rating (< 1 %, up to 5 % below 3 m³/h), partition, LSPIV surface velocity | Zenodo 10.5281/zenodo.5254164 (HDF5) | OA |
| Li et al. 2024, WRR (2D Wolf2D vs 3D OpenFOAM) | 10.1029/2023WR035149 | 4 layouts, 3 inlets / 3 outlets | as above; 2D ≤ 2.5 pp, CE about 4 pp | ORBi PDF (read) | gold OA |
| Dellinger et al. 2025, UWJ 22:1084–1102 | 10.1080/1573062X.2025.2531460 | district: 2D (± k-ε) vs 3D k-ω SST | street Q, depth, velocity profiles | HAL hal-05220799, bot-blocked | — |
| Ryckmans et al. 2026, J Hydroinf 28(6):649 | 10.2166/hydro.2026.021 | 4 idealised urban layouts, mesh study | depth, partition; head-loss framework | Zenodo 10.5281/zenodo.18347139, CC-BY-4.0 (V) | gold OA; PDF fetch returned HTML |

Two related experiments:

- **Arrault et al. 2016**, NHESS 16:1413, 10.5194/nhess-16-1413-2016 (V, read). 5 × 5 m district with
  49 intersections (I: the ICube rig). Wolf2D with k-ε. Partition error: mean 4 %, max 12 %, 19 % in
  street G. Refining from 1 cm to 5 mm lowers depth RMSE by about 20 %.
- **Dewals et al. 2023**, J Hydrol 619:129231 (V, abstract). Covers flow into urban blocks with
  openings:

  | Measure | Closure 1: depth / friction-velocity eddy viscosity | Closure 2: k-ε |
  |---|---|---|
  | Mean outlet-partition deviation, steady | 2.5 % | 7.3 % |
  | Peak depth deviation, unsteady | 6.7 % | not tested |
  | Peak Q deviation, unsteady | 8.6 % | not tested |

### A2. 2D SWE with and without turbulence closure — numbers found

| Source | Closure | Partition error | Notes |
|---|---|---|---|
| Shettar & Murthy 1996 | depth-averaged k-ε | "acceptable" recirculation length and width (as quoted by Li 2020) | numbers U |
| Mignot et al. 2008 JHR | 2D SWE (closure U) | "compare well" over more than 200 supercritical partitions | jumps smeared |
| El Kadi Abderrezzak 2011 | 2D depth-averaged | no better than the empirical correlation | critical flow, 3D effects |
| Arrault 2016 | k-ε on vs off | on/off effect ≤ 1.5–2 %; total error 4 % mean, 12 % max | grid effect about 5× the closure effect |
| Bazin 2017 | constant ν_t | accurate when deep and subcritical; errors when shallow or supercritical | recirculation extent wrong (per Li 2020) |
| Li 2020 WRR | k-ε | review: partition insensitive to the closure | Table S6 summarises the studies |
| Li 2021 WRR | k-ε | within uncertainty; up to 4 % at h/b > 0.4 | ±1 mm outlet depth gives up to 46 pp |
| Li 2021 J Hydrol | k-ε | ≤ 1 mm depth; partition within accuracy except CE, 4 pp | |
| Dewals 2023 | ν_t(h, u*) vs k-ε | 2.5 % vs 7.3 % | |
| Li 2024 WRR | k-ε 2D vs k-ω SST 3D | 2D ≤ 2.5 pp (max about 4 pp in CE); 2D and 3D differ by ≤ 1–2 pp | |
| Dellinger 2025 | 2D ± k-ε, 3D | all predict the partition; 3D slightly better | numbers U |
| Ryckmans 2026 | mesh study | partition is mesh-sensitive in aligned layouts | numbers U |

**No Smagorinsky-type 2D result** on these datasets was found (U). Bradbrook et al. 2000 (JHR
38:207–215) is 3D LES at confluences, not 2D SWE.

---

## Part B — Validating 2D models against satellite flood extent and real events

### B1. SAR blind spots and how studies handle them

- **Urban double bounce (V, abstracts).** Several methods exist for finding water among buildings:
  - Mason et al. 2010, IEEE TGRS 48:882–894, 10.1109/TGRS.2009.2029236 (TerraSAR-X urban).
  - Mason et al. 2012, IEEE TGRS 50:3041–3052, 10.1109/TGRS.2011.2178030.
  - Mason et al. 2014, JAG 28:150–159, 10.1016/j.jag.2013.12.002 (double scattering).
  - Mason, Dance & Cloke 2021, J Appl Remote Sens 15:032003, 10.1117/1.JRS.15.032003. This one uses
    Sentinel-1 with WorldDEM: double-scatter increases plus a DSM. Accuracy drops in dense housing
    once street width is close to the DSM resolution.
  - Chini et al. 2019, Remote Sens 11:107, 10.3390/rs11020107: Sentinel-1 InSAR coherence for urban
    floodwater (Houston, Harvey).
  - **I:** a standard Sentinel-1 intensity map such as the one used for Kłodzko misses urban water
    unless one of these methods was applied. Score urban cells separately, or mask them.
- **Exclusion masks (V, abstract).** Zhao et al. 2021, RSE 265:112668, 10.1016/j.rse.2021.112668. It
  derives an exclusion map from Sentinel-1 time-series statistics (median, minimum, standard
  deviation). The map covers radar shadow and layover, dense forest, sand and urban areas "where the
  presence of water cannot be derived". The GFM product's use of this mask is **U**.
- **Flooded vegetation (V, title).** Tsyganskaya et al. 2018, IJRS 39:2255–2293,
  10.1080/01431161.2017.1420938. Water under vegetation shows a backscatter *increase*, so
  intensity-threshold maps miss it (I, standard result; the review's text was not read).
- **Permanent water (V, title).** Pekel et al. 2016, Nature 540:418–422, 10.1038/nature20584 (JRC
  Global Surface Water). Remove permanent water from both maps before scoring (I).
- **Probabilistic SAR maps (V, title).** Giustarini et al. 2016, IEEE TGRS 54:6958–6969,
  10.1109/TGRS.2016.2592951.

### B2. Metric pitfalls; fuzzy and scale-aware scoring

- **Stephens, Schumann & Bates 2014** (online 2013), Hydrol Process 28:4928–4937, 10.1002/hyp.9979 (V,
  abstract). Binary measures are inconsistent across flood sizes: the same vertical error scores
  better in a large flood. CSI is "biased in favour of overprediction" and favours low-gradient
  areas. The paper recommends comparing elevations instead.
- **Aronica, Bates & Horritt 2002**, Hydrol Process 16:2001–2016, 10.1002/hyp.398 (V). This is the
  origin of F⟨2⟩ (CSI) in flood modelling.
- **Fuzzy comparison:**
  - Hagen 2003, IJGIS 17:235–249, 10.1080/13658810210157822 (V).
  - Pappenberger et al. 2007, HESS 11:739–752, 10.5194/hess-11-739-2007 (V).
- **Scale:** Savage et al. 2016, Hydrol Process 30:2014–2032, 10.1002/hyp.10749 (V, title).
- **Reviews (V):**
  - Schumann et al. 2009, Rev Geophys 47, 10.1029/2008RG000274.
  - Grimaldi et al. 2016, Surv Geophys 37:977–1034, 10.1007/s10712-016-9378-y.
- **Calibrating against extent:**
  - Di Baldassarre, Schumann & Bates 2009, J Hydrol 367:276–282, 10.1016/j.jhydrol.2009.01.020 (V).
  - Hunter et al. 2005, HESS 9:412–430, 10.5194/hess-9-412-2005 (V).
  - Hostache et al. 2009, IEEE TGRS 47:431–441, 10.1109/TGRS.2008.2008718 (V). Uses water levels
    extracted from the SAR shoreline.
  - Wood et al. 2016, HESS 20:4983–4997, 10.5194/hess-20-4983-2016 (V).
- **Timing mismatch:** no single verified reference was found that quantifies the overpass-versus-peak
  error (U). Practice (I): compare against the model state *at the overpass time*, not the
  maximum-extent envelope. Report both, and report H/F/C as a function of time offset (±6, ±12 h).
  - Schumann et al. 2011, RSE 115:2536–2546, 10.1016/j.rse.2011.04.039 (V, title) uses sequential
    aerial photos and SAR to follow Tewkesbury 2007 flood dynamics. It is the closest relevant
    reference; its numbers are U (the Zenodo copy has been deleted).

### B3. High-water marks, wrack lines, datums

- **Carlisle 2005.** Horritt et al. 2010, Proc ICE Water Manag 163:273–281,
  10.1680/wama.2010.163.6.273 (V, abstract). It uses GPS-surveyed wrack lines and an extent survey
  made three weeks after the flood, on an unstructured 30,000-element mesh. RMSE against surveyed
  levels is about ±0.4 m, "the same order of magnitude as the estimated error in the survey data".
- **Carlisle 2005.** Neal et al. 2009, J Hydrol 368:42–55, 10.1016/j.jhydrol.2009.01.026 (V; 263
  maximum-level marks, per `literature.md`). Its RMSE figures are **U** (closed access).
- **Germany 2021 datum caveat (V, full text).** Apel et al. 2022, p. 3008 (exact page U): building
  high-water marks reported by residents "refer to different vertical datums, like the street, the
  pedestrian walk, or the doorstep".

### B4. Stage vs discharge at gauges

- **Rating-curve uncertainty (V, abstracts or titles):**
  - Di Baldassarre & Montanari 2009, HESS 13:913–921, 10.5194/hess-13-913-2009. Extrapolation, unsteady
    flow and seasonal roughness make discharge errors "far from negligible" (Po River, HEC-RAS).
  - Le Coz et al. 2014, J Hydrol 509:573–587, 10.1016/j.jhydrol.2013.11.016 (BaRatin, Bayesian).
  - McMillan et al. 2012, Hydrol Process 26:4078–4111, 10.1002/hyp.9384.
- **Missing channel bathymetry in lidar DEMs (V, titles):**
  - Neal et al. 2021, WRR 57, 10.1029/2020WR028301.
  - Dey, Saksena & Merwade 2019, J Hydrol 575:838–851, 10.1016/j.jhydrol.2019.05.085.
  - Apel 2022 tested a lowered riverbed. It changed channel depths and velocities but had "little
    [effect] on the overbank flow and floodplain inundation" (V, full text).
- **I, applied to Kłodzko:**
  - Peak Q is +1 % but peak *level* is 0.77 m low. If the gauge discharge comes from a rating curve
    extrapolated beyond its gaugings, the Q match is partly circular.
  - The sign matters. Missing bathymetry makes the channel too shallow, which *raises* modelled
    levels, so it does not explain a level that is too low. A matched Q with a level 0.77 m low points
    to one of these:
    - too much conveyance near the gauge: friction too low, or banks or defences in the DEM too low,
      so water spills early;
    - a datum offset between the gauge zero and the DEM's vertical datum (Kronstadt / EVRF2007 in
      Poland);
    - a local hydraulic control at the gauge that the mesh does not resolve.

    Check the datum first: it is the cheapest.

### B5. Published acceptance values on real events

| Event | Source | Observation | Score (V unless marked) |
|---|---|---|---|
| Carlisle 2005 | Horritt et al. 2010 | wrack and level survey | level RMSE about ±0.4 m, about the survey error |
| Carlisle 2005 | Neal et al. 2009 | 263 level marks, 6 gauges | numbers U |
| Tewkesbury 2007 | Neal et al. 2011, JFRM 4:88–95, 10.1111/j.1753-318X.2011.01093.x | aerial photos on 3 days | abstract has no numbers: new LISFLOOD-FP formulation "equally accurate" at 20/40 m and 67× faster; 2 m run better for drying. Numbers U |
| Eden / Storm Desmond 2015 | Shaw et al. 2021 GMD Table 3 (see `literature.md`) | **model vs model** (ACC 10 m), not survey | CSI 0.40–0.90; survey compared only visually |
| Eden 2015 | Xu et al. 2025 FloodCastBench, Sci Data 12, 10.1038/s41597-025-04725-2 (full text, Fig. 5 caption) | EA surveyed outlines | CSI 0.359 (depth ≥ 0.01 m), 0.314 (≥ 0.05 m), at 30 m |
| Same paper, other events | FloodCastBench | SAR maps | Australia 2022: 0.59–0.60; Mozambique 2019: 0.55; Pakistan 2022: 0.30–0.33 |
| Harvey 2017 | Wing et al. 2019, J Hydrol X 4:100039, 10.1016/j.hydroa.2019.100039 | USGS post-event extent and HWMs | hindcast H 0.78, CSI 0.66, HWM error about 1 m; forecast 0.75 / 0.57 / about 1.2 m |
| Harvey 2017 | Watson et al. 2018, USGS SIR 2018-5070, 10.3133/sir20185070 | the USGS HWM and extent source | — |
| Germany July 2021 (Ahr) | Apel, Vorogushyn & Merz 2022, NHESS 22:3005–3014, 10.5194/nhess-22-3005-2022 | LfU post-event extent; 75 building HWMs | CSI **0.845**; HWM bias −0.39 m, RMSE 0.66 m; 10 m DEM, uncalibrated, "good" for warning |
| CONUS hazard model | Wing et al. 2017, WRR 53:7968–7986, 10.1002/2017WR020917 | FEMA SFHA / USGS | hit rate 86 % (FEMA), 92 % (USGS 1-in-100) |
| CONUS hazard model | Bates et al. 2021, WRR 57, 10.1029/2020WR028673 | FEMA / local models | CSI 0.69–0.82 |

Further context:

- Background on the Ahr event: Mohr et al. 2023, NHESS 23:525–551, 10.5194/nhess-23-525-2023 (V).
- There is **no published universal pass threshold** (I). Reported CSI spans 0.3 (coarse, SAR-based)
  to 0.85 (Ahr, a confined valley). Confined valleys score high because extent is
  topography-controlled (I; consistent with Stephens 2014).
- Level RMSE of 0.4–0.7 m against wrack lines or HWMs is the reported range for urban fluvial events.
- **Kłodzko in context (I).** H 0.92 is in the published range. FAR 0.73 (729 ha modelled vs 214 ha
  radar) is far outside it. FAR should be re-scored after:
  - excluding urban, forest and shadow cells (Zhao 2021-type mask);
  - removing permanent water;
  - using the model state at overpass time rather than the peak envelope.

  The 360 ha of unexplained open land are most likely recession before the overpass or flooded
  crops and vegetation (B1). Both are testable with the run's own time series.

### B6. Open real-event datasets packaged for validation

| Dataset | Content | Licence / access (V unless marked) | Use for us |
|---|---|---|---|
| FloodCastBench, Zenodo 10.5281/zenodo.14017092 | 4 events (UK Eden 2015, Pakistan 2022, Australia 2022, Mozambique 2019): DEM (30 m Copernicus, forest and buildings removed), land use, rainfall, SAR maps / EA outlines, plus simulated depth series (LISFLOOD-FP-type local inertial) | CC-BY-4.0; one zip of 21.55 GB | the only fully packaged forcing + DEM + observation set found. 30 m and 480 m only, so rural/fluvial, not urban |
| EA surveyed outlines (Recorded Flood Outlines) | outlines | OGL (via FloodCastBench text) | extent only |
| Eden model data (Xia et al. 2019, AWR 132:103392) | radar rain, 5 m DEM, gauges | restricted ("refer to Xia et al."; task 1) | — |
| USGS Harvey HWMs / extents | HWMs, extents | US public domain (I); data-release URL U | needs own forcing |
| Sen1Floods11, Bonafilia et al. 2020, CVPRW, 10.1109/CVPRW50498.2020.00113 | Sentinel-1 water labels only | U | no forcing or DEM |
| Lab urban (Part A) | Liège Zenodo 5254164; Ryckmans 2026 Zenodo 18347139 | open | junction and district partition |

---

## Not verified / blocked

- **HAL (hal.science)** serves a bot check, so no full text was read for Bazin 2017, Mignot 2013,
  Rivière 2011, Momplot 2016 or Dellinger 2025. Their statements above come from the
  Crossref/OpenAlex abstracts only.
- Zenodo copies of Schumann 2011, Fewtrell 2011, Stephens 2014 and Neal 2011 return "410 Record
  deleted". The Xia 2019 figshare PDF returned HTML.
- Not done: Smagorinsky 2D results on these datasets; the α value in Dewals 2023's closure; Neal 2009
  and Tewkesbury numerical scores; the GFM exclusion-mask product documentation; a quantified study of
  overpass timing.
