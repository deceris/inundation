# 04 — Literature survey: recognised benchmarks for 2D shallow-water / flood-inundation solvers

Date of survey: 2026-12-22. Scope: research only, nothing in the repo was changed.

## How this was checked (read first)

- **Verified (V)** means one of these: I fetched and read the document; the DOI was matched in the
  Crossref API (`api.crossref.org/works?query.bibliographic=…`) to the stated title, journal, volume
  and pages; or I fetched the URL on 2026-12-22 and got HTTP 200. Some publisher sites (Wiley, T&F,
  ASCE, AGU) answer automated requests with HTTP 403 after `doi.org` redirects to them. That shows the
  DOI is registered but I could not read the landing page; those DOIs are all Crossref-matched too.
- **Unverified (U)** means I could not confirm it. Nothing marked U should be cited without a check.
- **Inferred (I)** marks my own judgement: setup effort, validation value, what a dataset is likely
  to contain.
- Downloaded and inspected, not kept in the repo: GMD paper HTML/PDF/table XLSX; EA data zip; ARR
  Project 15 reports; two of the paper's Zenodo result zips.

---

## A) The GMD paper: Shaw et al. (2021), LISFLOOD-FP 8.0

**Citation (V, read in full):** Shaw, J., Kesserwani, G., Neal, J., Bates, P., Sharifian, M. K.
(2021). *LISFLOOD-FP 8.0: the new discontinuous Galerkin shallow-water solver for multi-core CPUs and
GPUs.* Geosci. Model Dev. 14, 3577–3602. doi:10.5194/gmd-14-3577-2021. Development and technical
paper, CC-BY 4.0. Received 8 Oct 2020, published 11 Jun 2021.

**What it is.** The paper describes two new solvers in LISFLOOD-FP: a second-order discontinuous
Galerkin solver (DG2) and an updated first-order finite-volume solver (FV1). Both work on a raster
grid, with OpenMP (CPU) and CUDA (Nvidia GPU) parallelisation. DG2 uses the "slope-decoupled" stencil
with no slope limiter, an HLL flux, two-stage RK2 at CFL 0.33, split-implicit friction and a rain
source. The paper compares both against the existing local-inertia solver (ACC). It also shows that
ACC is second-order in space (Appendix B). All runs are in double precision, on a 16-core Xeon Gold
6138 or a Tesla V100. It is a *model description and intercomparison* paper, **not** a benchmark
paper. Only one case has observations (Eden). The two EA cases have no exact solution and are judged
visually against the industrial-model envelopes in Néelz & Pender (2013).

**Supplement:** none. The Assets page lists only the Zenodo dataset and code, and the article HTML
contains no supplement link (V). Tables 1–5 can be downloaded as XLSX (V; read).

### Test cases in the paper

Page numbers below are journal pages, found by text search of the PDF.

#### A1. EA Test 4: slowly propagating wave over a flat floodplain (Sect. 3.1, pp. 3584–3587)

- **Physics:** a slow, subcritical flood wave spreading over a flat, rough, dry floodplain;
  wet/dry front speed; spatial convergence; computational scaling.
- **Setup:** 1000 m × 2000 m flat dry plain, Δx = 5 m standard. Inflow through a 20 m breach at the
  centre of the west boundary, with a trapezoidal hydrograph peaking at 20 m³/s. Manning n = 0.05,
  5 h run, Fr < 0.25. Gauges at points 1, 3, 5, 6 (in the Zenodo `ea4.stage`: P1 (50, 1000),
  P3 (200, 1000), P5 (400, 1000), P6 (300, 1300)), plus a depth cross-section at y = 1000 m after 1 h.
- **Reference:** none exact. Comparison is qualitative against the industrial-model results in Néelz
  & Pender (2013), Figs 4.10, 4.11 and 4.13, and against TUFLOW (Huxley et al. 2017, Tables 11–12).
- **Reported results (V):**
  - FV1's wave front is smoother and arrives "several minutes" earlier at P5 and P6.
  - At 5 m, FV1's front is about 50 m ahead of ACC and DG2 near x = 400 m.
  - At P1, FV1 velocities are up to about 0.5 m/s faster, close to TUFLOW FV1.
  - FV1 needs Δx = 0.5 m and ACC needs 2 m to match DG2 at 5 m.
  - Runtimes (Fig. 8; 2×10⁴ to 8×10⁶ elements): FV1-CPU and FV1-GPU both take 5 s at 10 m. FV1-GPU
    is about 2× faster than ACC above 10⁶ elements. DG2-GPU takes about 3.5 h at 1 m (DG2-CPU did not
    finish in 24 h).
  - At matched quality, DG2 at 5 m, ACC at 2 m and FV1 at 0.5 m all take about 4 min. DG2 is 140×
    faster than FV1-CPU (10 h 42 min) and 28× faster than FV1-GPU (1 h 47 min).
  - CPU scaling at 5×10⁵ elements: ACC gets 7× on 16 cores; DG2 and FV1 scale near-perfectly up to 4 cores.
- **Metric:** visual comparison of hydrographs and profiles, plus wall time. No error norm is reported.
- **Data:** EA inputs are in the GOV.UK `Benchmarking_Model_Data.zip` (Test4_dataset_2010.zip; V, see
  B). The paper's own outputs are in Zenodo `ea4.zip`: `.stage`/`.velocity` gauge series for ACC, FV1
  and DG2 at 5 m and 1 m, plus `ea4.par` (V: downloaded and listed).

#### A2. EA Test 5: rapidly propagating wave along a valley (Sect. 3.2, pp. 3587–3589)

- **Physics:** a supercritical dam-break-type wave over real, irregular terrain that is initially
  dry; transcritical flow; ponding in depressions.
- **Setup:** narrow valley, n = 0.04, inflow along a 260 m line near the south boundary with a skewed
  trapezoid peaking at 3000 m³/s over the first 100 min, 30 h run. Δx = 50 m (standard), 20 m and
  10 m (finest DEM). Level gauges at P1, P3, P5, P7; velocity gauges at P1, P3, P4, P7.
- **Reference:** none exact. Comparison is against the package envelopes in Néelz & Pender (2013),
  Figs 4.16 and 4.17.
- **Reported results (V):**
  - Levels at P1, P3 and P7 agree with the industrial models.
  - At P5 (furthest downstream), levels spread by about 0.5 m across solvers and resolutions.
  - At P7, ACC overpredicts peak velocity by about 0.5 m/s. ACC shows spurious oscillations at
    15 min where max Fr ≈ 1.5; max Fr ≈ 1.2 at 3 h.
  - Runtimes (Table 1, p. 3589):

    | Δx | ACC | FV1-CPU | FV1-GPU | DG2-CPU | DG2-GPU |
    |---|---|---|---|---|---|
    | 50 m | 20 s | 22 s | 19 s | 788 s | 448 s |
    | 20 m | 466 s | 739 s | 145 s | 4133 s | 2304 s |
    | 10 m | 1779 s | 2188 s | 965 s | 33 009 s | 13 606 s |

- **Metric:** visual hydrograph comparison, depth/Froude maps, wall time.
- **Data:** the paper says the DEM must be requested from the EA. However, the GOV.UK zip now
  contains `Test5_dataset_2010.zip` (V: listed), and the repo already holds `Test5DEM.asc` (10 m).
  The paper's outputs are in Zenodo `ea5.zip` (10 m and 50 m; acc, accsgm, dg2 and fv1 on CPU/GPU;
  V: listed), plus `ea5-20m.zip`, `ea5-first-hour.zip` and `ea5-50m-dg2.zip`.

#### A3. Eden catchment, Storm Desmond (Dec 2015), rain-on-grid (Sect. 3.3, pp. 3589–3598)

- **Physics:** catchment-scale rain-on-grid overland flow plus fluvial flooding of a city
  (Carlisle); thin-film friction; an open catchment boundary.
- **Setup:**
  - 2500 km², 5 m DEM upscaled to 40, 20 and 10 m (25 M elements at 10 m). Channel sections and
    flood defences were burnt into the 5 m DEM around Carlisle, and bridge decks removed.
  - Met Office radar rain at 1 km / 5 min. Spin-up from dry starts 00:00 3 Dec; analysis runs 12:00
    4 Dec – 12:00 8 Dec (5.5 days in total).
  - n = 0.035 in channels and 0.075 elsewhere; no infiltration (saturated soils).
  - Open boundary: terrain outside the catchment is lowered below sea level and its water zeroed
    each step.
  - DG2 run only at 40 m, on GPU; FV1 on GPU; ACC on 16 CPU cores.
- **Reference data:** EA river-level records at 16 gauges (water depth plus bed elevation), and the
  post-event surveyed maximum extent of McCall (2016).
- **Reported results (V):**
  - Table 2 (p. 3592): 16 gauges with BNG coordinates. Terrain error of the 40 m DEM against the 10 m
    DEM is 1.12–6.06 m (Sebergham 6.06 m, Skew Bridge 5.01 m). Channel widths are 8–71 m.
  - Fig. 15 gives free-surface RMSE per gauge over 12:00 4 Dec – 00:00 8 Dec (Eq. 20). The values are
    plotted only, not tabulated, so **no numbers are quoted here**.
  - Table 3 (p. 3596) gives hit rate H, false-alarm ratio F and critical success index C of maximum
    extent, **against ACC at 10 m, not against the survey**. The survey is compared only visually
    (Fig. 16). DG2 at 20 m and 10 m is downscaled from its 40 m run.

    | | H 40 m | F 40 m | C 40 m | H 20 m | F 20 m | C 20 m | H 10 m | F 10 m | C 10 m |
    |---|---|---|---|---|---|---|---|---|---|
    | DG2 | 0.83 | 0.32 | 0.59 | 0.86 | 0.55 | 0.40 | 0.85 | 0.56 | 0.40 |
    | FV1 | 0.77 | 0.27 | 0.59 | 0.80 | 0.19 | 0.67 | 0.93 | 0.03 | 0.90 |

  - Table 4: catchment-wide depth RMSE at 12:00 5 Dec against FV1 at 10 m.

    | Δx | DG2 | FV1 | ACC |
    |---|---|---|---|
    | 40 m | 0.241 | 0.267 | 0.240 |
    | 20 m | – | 0.112 | 0.100 |
    | 10 m | – | – | 0.037 |

  - Table 5 (wall time for 5.5 days):

    | Δx | DG2-GPU | FV1-GPU | ACC |
    |---|---|---|---|
    | 40 m | 154 h | 1.2 h | 2.4 h |
    | 20 m | – | 8.1 h | 17.5 h |
    | 10 m | – | 67 h | 131 h |

    DG2 is slow here because friction on thin films restricts its time step.
- **Metric:** gauge RMSE, H/F/C, depth RMSE against a reference run, wall time.
- **Data:** *restricted.* The paper says to "refer to Xia et al. (2019) for access to the Eden
  catchment model data" (p. 3600). Xia, Liang & Ming (2019), Adv. Water Resour. 132:103392,
  doi:10.1016/j.advwatres.2019.103392 (V, Crossref). The paper's outputs are in Zenodo `eden.zip`
  (3.58 GB) and `eden-resampled.zip` (V: listed, not downloaded).

### Code and data availability (p. 3600, V)

- Code: LISFLOOD-FP 8.0, Zenodo doi:10.5281/zenodo.4073011 (`LISFLOOD-FP-8.zip`, 53 MB). The record
  resolves through the API; the HTML page returned 403 to curl.
  - **Licence discrepancy:** the paper's abstract says GPL v3, but the Zenodo record metadata says
    `gpl-2.0` (V, API).
- Results: doi:10.5281/zenodo.4066823, which now redirects to record 4661888, "LISFLOOD-FP 8.0
  simulation results", v1.1, CC-BY-4.0. It holds 9 files: `ea4.zip` 16.8 MB, `ea4-additional.zip`,
  `ea5.zip` 73.7 MB, `ea5-20m.zip`, `ea5-first-hour.zip`, `ea5-first-hour-50m-dg2.zip`,
  `ea5-50m-dg2.zip`, `eden.zip` 3.58 GB, `eden-resampled.zip` (V).
- Docs and tutorials: <https://www.seamlesswave.com/LISFLOOD8.0> (HTTP 200, V).
- **Takeaway for this repo (I):** plans 39 and 40 note that the EA archive "holds inputs only".
  The Zenodo `ea4`/`ea5` zips are the only openly downloadable *numeric* time series from other
  full-SWE solvers on EA Tests 4 and 5 that I found: double precision, several resolutions, at the EA
  gauge points. They could replace or support figure-digitised envelopes in efforts 18 and 39.
  Caveat: they come from one other code, not the EA package envelope.

---

## B) Survey of recognised benchmarks

Key to columns: **Ref** = reference type (A = analytical, L = laboratory, F = field/real event,
M = model intercomparison envelope). **Data** = open data source; "V" means I checked the URL resolves,
"U" means unverified. **Effort**: S ≈ days, M ≈ 1–2 weeks, L ≈ weeks plus data wrangling (all I).

### B1. Analytical suites and classical solutions

| Benchmark | Citation (DOI verification) | Physics | Ref | Standard metric | Open data / where | Effort |
|---|---|---|---|---|---|---|
| SWASHES suite | Delestre, O. et al. (2013) Int. J. Numer. Meth. Fluids 72:269–300, doi:10.1002/fld.3741 (V, Crossref; there is also a 2-page item, doi:10.1002/fld.3865) | steady flow over bumps (sub-, trans-critical, shock), MacDonald, rain, friction, Thacker, Dressler, dam breaks | A | L1/L2/L∞ depth and discharge against the exact solution | SWASHES binary: `pip install swashes` (PyPI 200, V). idpoisson.fr/swashes returned 503 at check time | S (already integrated, effort 31) |
| MacDonald steady flows | MacDonald, I., Baines, M. J., Nichols, N. K., Samuelson, P. G. (1997) J. Hydraul. Eng. 123(11):1041–1045, doi:10.1061/(ASCE)0733-9429(1997)123:11(1041) (V, Crossref) | steady 1D flow with Manning friction and variable bed; hydraulic jump; a rain variant appears in SWASHES | A | depth L1/L2 | closed form; in SWASHES | S |
| Thacker oscillations | Thacker, W. C. (1981) J. Fluid Mech. 107:499–508, doi:10.1017/S0022112081001882 (V, resolves) | frictionless moving shoreline in a paraboloid: planar surface, and radially symmetric curved surface | A | depth and shoreline error over several periods | closed form; in SWASHES | S |
| Sampson (paraboloid with linear friction) | Sampson, J., Easton, A., Singh, M. (2006) ANZIAM J. 47:C373–C387, doi:10.21914/anziamj.v47i0.1050 (V, Crossref) | moving shoreline with linear friction | A | as Thacker | in SWASHES | S |
| Stoker / Ritter dam breaks | Stoker, J. J. (1957) *Water Waves*, Interscience; Wiley Classics reprint 1992, doi:10.1002/9781118033159 (V). Ritter, A. (1892) Z. Ver. Deutsch. Ing. 36:947–954 (U, no DOI; page numbers unverified) | Riemann problem, wet/dry bed | A | depth L1, front position | closed form | S |
| Dressler dam break with friction | Dressler, R. F. (1952) J. Res. NBS 49(3):217–225, doi:10.6028/jres.049.021 (V, resolves to NIST PDF) | dry-bed dam break with Chézy resistance | A | front position and tip profile | closed form; in SWASHES | S |
| Carrier–Greenspan run-up | Carrier, G. F., Greenspan, H. P. (1958) J. Fluid Mech. 4:97–109, doi:10.1017/S0022112058000331 (V, resolves; pages from memory) | nonlinear periodic run-up on a plane beach | A | shoreline position and run-up | closed form; NTHMP BP1/BP4 variants | S |
| Synolakis solitary wave on a beach | Synolakis, C. E. (1987) J. Fluid Mech. 185:523–545, doi:10.1017/S002211208700329X (V, Crossref) | solitary-wave run-up (analytical plus lab) | A+L | maximum run-up; profiles at t* | NTHMP BP1 (analytic) and BP4 (lab) on GitHub (V) | S |
| Well-balance / C-property | Bermúdez, A., Vázquez, M. E. (1994) Comput. Fluids 23(8):1049–1071, doi:10.1016/0045-7930(94)90004-3 (V). Greenberg, J. M., LeRoux, A. Y. (1996) SIAM J. Numer. Anal. 33(1):1–16, doi:10.1137/0733001 (V). Audusse, E. et al. (2004) SIAM J. Sci. Comput. 25(6):2050–2065, doi:10.1137/S1064827503431090 (V) | lake at rest over arbitrary and emerged bed | A | max velocity, surface deviation (machine precision expected) | synthetic | S |
| Toro Riemann problems | Toro, E. F. (2001) *Shock-Capturing Methods for Free-Surface Shallow Flows*, Wiley (U: no DOI found; ISBN not checked). Toro, E. F., Garcia-Navarro, P. (2007) J. Hydraul. Res. 45(6):736–751, doi:10.1080/00221686.2007.9521812 (V; review) | 1D Riemann tests: two rarefactions with near-dry state, dry-bed generation, two shocks; 2D circular dam break | A (exact Riemann solver) | L1 against the exact solution | exact solver in the book | S |
| Oblique hydraulic jump | Alcrudo, F., Garcia-Navarro, P. (1993) Int. J. Numer. Meth. Fluids 16:489–505, doi:10.1002/fld.1650160604 (V) | 2D steady oblique shock (wall deflection) | A | shock angle and downstream depth | closed form | S |
| Tidal analytic (storm-surge / open BC) | Lynch, D. R., Gray, W. G. (1978) J. Hydraul. Div. 104(10):1409–1428, doi:10.1061/JYCEAJ.0005086 (V) | linear tidal response in idealised basins (quarter annulus) with tidal open boundary | A | amplitude and phase error | closed form | S–M. Whether the basic case needs Coriolis I could not check (U); the solver has no Coriolis term (I) |

### B2. Laboratory dam-break and urban datasets

| Benchmark | Citation | Physics | Ref | Metric | Open data / where | Effort |
|---|---|---|---|---|---|---|
| IMPACT database (umbrella) | Zech, Y., Soares-Frazão, S. (2007) J. Hydraul. Res. 45(sup1):5–7, doi:10.1080/00221686.2007.9521827 (V) | introduces the IMPACT benchmark set below | L/F | – | Data distribution route not verified (U). The JHR special issue is paywalled | – |
| Isolated building (UCL) | Soares-Frazão, S., Zech, Y. (2007) J. Hydraul. Res. 45(sup1):27–36, doi:10.1080/00221686.2007.9521830 (V) | dam break past one obstacle: wake, hydraulic jump, reflections | L | gauge levels G1–G6, surface velocity fields | Adapted as EA Test 6A; EA inputs in the GOV.UK zip (V). Raw lab series U | M (done: effort 40) |
| Idealised city (7×7 blocks, UCL) | Soares-Frazão, S., Zech, Y. (2008) J. Hydraul. Res. 46(5):648–658, doi:10.3826/jhr.2008.3164 (V) | dam break through a building array; street channelling | L | gauge levels, surface velocities | U | M |
| Flash flood in a simplified urban district (Toce model, CESI/ISMES) | Testa, G., Zuccalà, D., Alcrudo, F., Mulet, J., Soares-Frazão, S. (2007) J. Hydraul. Res. 45(sup1):37–44, doi:10.1080/00221686.2007.9521831 (V) | dam-break-type flood through 20 buildings on a 1:100 valley model; two layouts | L | levels at gauges | U | M–L |
| Toce valley (CADAM) | Soares-Frazão, S., Testa, G. (1999) CADAM proceedings (U; cited in ARR P15/S2/023 §2.2.1, V). 1:100 model of a 5 km reach with buildings, reservoir, dam and 2 bridges, 28 level gauges (per ARR report, V) | dam-break wave in real valley topography | L | levels at 28 gauges | U | L |
| CADAM programme | Morris, M. W. (2000) CADAM final report, HR Wallingford SR 571 (U) | dam-break test series (channels, bends, sill, Toce, Malpasset) | L/F | – | U | – |
| Triangular bottom sill | Soares-Frazão, S. (2007) J. Hydraul. Res. 45(sup1):19–26, doi:10.1080/00221686.2007.9521829 (V) | dam break over a sill: overtopping, reflection, wet/dry on adverse slope | L | 3 gauges plus profiles | U | M |
| 90° (L-shaped) bend | Soares-Frazão, S., Zech, Y. (2002) J. Hydraul. Eng. 128(11):956–968, doi:10.1061/(ASCE)0733-9429(2002)128:11(956) (V) | dam break through a bend: reflections, 2D effects | L | 6 level gauges | U | M |
| 45° bend | CADAM experiment (U: no peer-reviewed source found in Crossref; do not cite without checking) | dam break through a 45° bend | L | gauges | U | M |
| Fraccarollo–Toro 2D dam break | Fraccarollo, L., Toro, E. F. (1995) J. Hydraul. Res. 33(6):843–864, doi:10.1080/00221689509498555 (V) | partial-breach 2D dam break | L | gauge levels | U | M |
| Aureli et al. | Aureli, F., Maranzoni, A., Mignosa, P., Ziveri, C. (2008) J. Hydraul. Eng. 134(8):1089–1101, doi:10.1061/(ASCE)0733-9429(2008)134:8(1089) (V) | 2D dam break, whole-field depth by imaging | L | depth fields | U | M |
| Bellos et al. | Bellos, C. V., Soulis, J. V., Sakkas, J. G. (1992) J. Hydraul. Res. 30(1):47–63, doi:10.1080/00221689209498946 (V) | dam break in a converging–diverging flume | L | gauge levels | U | M |
| Kleefsman (MARIN) | Kleefsman, K. M. T. et al. (2005) J. Comput. Phys. 206:363–393, doi:10.1016/j.jcp.2004.12.007 (V) | 3D dam break against a box: impact pressures (VOF) | L | water heights H1–H4, pressures | SPHERIC Test 02 page (https://www.spheric-sph.org/tests/test-02, 200, V) | M; low relevance for SWE (I) |
| Mignot et al. (Paris, dense urban, sim) | Mignot, E., Paquier, A., Haider, S. (2006) J. Hydrol. 327:186–199, doi:10.1016/j.jhydrol.2005.11.026 (V) | urban 2D SWE study (Nîmes 1988) | F | – | U | – (cited for context only) |

### B3. Tsunami / run-up sets (NTHMP / NOAA)

Overall reference: Synolakis, C. E., Bernard, E. N., Titov, V. V., Kânoğlu, U., González, F. I.
(2008) Pure Appl. Geophys. 165:2197–2228, doi:10.1007/s00024-004-0427-y (V). This is the NOAA
standard (OAR PMEL-135) for tsunami model validation. The NTHMP 2011 benchmark problems are in a
GitHub repo (https://github.com/rjleveque/nthmp-benchmark-problems, V; contents BP01–BP11 listed).
Also see <https://nctr.pmel.noaa.gov/benchmark/> (200, V). The old NACSE ISEC benchmark site is retired (V).

| Benchmark | Citation | Physics | Ref | Metric | Open data | Effort |
|---|---|---|---|---|---|---|
| BP1/BP4 single wave on a simple beach | Synolakis (1987), above | run-up on a 1:19.85 slope | A/L | run-up; profiles; NTHMP max-error tolerances | GitHub BP01, BP04 (V) | S |
| BP2/BP5 composite beach | Briggs et al. lab (U: citation not checked) | run-up on a piecewise slope | A/L | gauge series | GitHub BP02, BP05 (V) | S |
| BP6 conical island | Briggs, M. J., Synolakis, C. E., Harkins, G. S., Green, D. R. (1995) Pure Appl. Geophys. 144:569–593, doi:10.1007/BF00874384 (V). Liu, P. L.-F. et al. (1995) J. Fluid Mech. 302:259–285, doi:10.1017/S0022112095004095 (V) | 2D wave wrapping and run-up around an island | L | gauge series; run-up around the island | GitHub BP06 (V); TELEMAC example `conical_island` (V, directory exists) | M |
| BP7 Monai valley (Okushiri 1993, 1:400) | Matsuyama, M., Tanaka, H. (2001) Proc. ITS 2001 (U: no DOI found) | run-up into a narrow valley; max run-up 32 m at prototype scale (U, from memory) | L | 3 gauges; max run-up location | GitHub BP07 (V); TELEMAC `monai_valley` (V) | M |
| BP9 Okushiri field | NTHMP (U) | real-event run-up | F | run-up survey | GitHub BP09 (V) | L |

### B4. Real events

| Benchmark | Citation | Physics | Ref | Metric | Open data | Effort |
|---|---|---|---|---|---|---|
| Malpasset dam break (1959) | Hervouet, J.-M., Petitjean, A. (1999) J. Hydraul. Res. 37(6):777–788, doi:10.1080/00221689909498511 (V). Valiani, A., Caleffi, V., Zanni, A. (2002) J. Hydraul. Eng. 128(5):460–472, doi:10.1061/(ASCE)0733-9429(2002)128:5(460) (V) | real dam-break wave over steep dry terrain to the sea; wet/dry | F (+ 1:400 physical model, U) | high-water marks, transformer shutdown times, physical-model gauges | TELEMAC-2D example `malpasset` in the public repo (V: directory listed; whether it includes the observation points is U) | M |
| Tous dam break (1982) | Alcrudo, F., Mulet, J. (2007) J. Hydraul. Res. 45(sup1):45–57, doi:10.1080/00221686.2007.9521832 (V) | dam failure and town flooding (Sumacàrcer) | F | high-water marks | IMPACT (U) | L |
| Glasgow (EA Test 8A/8B) | Néelz & Pender (2013) report SC120002, §4.9–4.10 pp. 99–112, App. A.8–A.9 (V, local PDF). Hunter, N. M. et al. (2008) Proc. ICE Water Manag. 161(1):13–30, doi:10.1680/wama.2008.161.1.13 (V; that it used Glasgow is inferred, I) | 8A: rain (peak 400 mm/h over 3 min) plus point source (peak 5 m³/s); 8B: surcharging pipe into a manhole | M (package envelope) | levels/velocities at 9 points (30 s), peak depth raster | **Not in the public GOV.UK zip** (V: zip holds Tests 1–7 only). Request from EA (I) | M |
| Carlisle 2005 | Neal, J. et al. (2009) J. Hydrol. 368:42–55, doi:10.1016/j.jhydrol.2009.01.026 (V) | urban fluvial flood; 263 maximum-level marks and 6 gauges (ARR P15/S2/023 §2.3, V) | F | point-level RMSE; extent | U (on request, I) | L |
| Eden / Storm Desmond 2015 | Xia et al. (2019), above; Shaw et al. (2021) §3.3 | rain-on-grid at catchment scale | F | gauge RMSE; H/F/C | restricted (paper, V) | L |
| Thamesmead | no peer-reviewed benchmark source found (U). Do not cite | – | – | – | U | – |
| Merewether, Newcastle NSW (June 2007) | Smith, G. P., Rahman, P. F., Wasko, C. (2016) Int. J. River Basin Manag. 14(3):345–356, doi:10.1080/15715124.2016.1193510 (V). ARR Project 15 Stage 2 report P15/S2/023 (Oct 2012) (V, read) | urban overland flow path through buildings; building representation | F + L (distorted physical model, 30:1 horizontal and 9:1 vertical; design flow 19.7 m³/s; V) | levels and velocity transects (App. A of P15/S2/023) | Report CC-BY 4.0 from <https://www.arr-software.org/pdfs/ARR_Project15_Stage2_Sub-project_report_bulidings_finalOCT2012.pdf> (V). Raw digital data U | M–L |

### B5. Rainfall-runoff and urban drainage

| Benchmark | Citation | Physics | Ref | Metric | Open data | Effort |
|---|---|---|---|---|---|---|
| Kinematic plane rising hydrograph | Woolhiser, D. A., Liggett, J. A. (1967) Water Resour. Res. 3(3):753–771, doi:10.1029/WR003i003p00753 (V). Recession: Morris & Woolhiser (1980) WRR 16(2):355–360, doi:10.1029/WR016i002p00355 (V) | rain on an inclined plane; outflow hydrograph | A | outlet hydrograph error | closed form | S |
| Diffusion-wave overland flow | Govindaraju, R. S., Jones, S. E., Kavvas, M. L. (1988) WRR 24(5):734–744, doi:10.1029/WR024i005p00734 (V); part 2, doi:10.1029/WR024i005p00745 (V) | approximate analytical diffusion-wave solutions | A | profile/hydrograph | closed form | S |
| Tilted V-catchment | Di Giammarco, P., Todini, E., Lamberti, P. (1996) J. Hydrol. 175:267–291 (V, Crossref; Crossref lists two DOIs, 10.1016/0022-1694(95)02855-2 and 10.1016/S0022-1694(96)80014-X). Maxwell, R. M. et al. (2014) WRR 50:1531–1549, doi:10.1002/2013WR013725 (V) | 2D rain-on-grid: hillslopes draining to a channel | A (kinematic) + M | outlet hydrograph; intercomparison envelope | geometry in the papers | S |
| Iwagaki cascade-plane experiment | Iwagaki, Y. (1955) DPRI Kyoto Univ. Bull. (U: no DOI; volume and pages unverified) | unsteady rain on 3 planes, a moving rain front | L | outlet hydrograph | U | S |
| Cea et al. lab urban rainfall | Cea, L., Garrido, M., Puertas, J. (2010) J. Hydrol. 382:88–102, doi:10.1016/j.jhydrol.2009.12.020 (V) | rain on a lab urban model with buildings; shallow sheet flow | L | outlet discharge; depths | U (contact authors, I) | M |
| Kirstetter et al. lab rain | Kirstetter, G. et al. (2016) J. Hydrol. 536:1–9, doi:10.1016/j.jhydrol.2016.02.022 (V) | rain on a flume; empirical vs analytical friction for thin films | L | outlet hydrograph | U | S–M |
| EA Test 8A/8B | see B4 | urban rain-on-grid; sewer surcharge | M | – | request from EA | M |

### B6. Hydraulic structures (culverts, weirs, bridges)

| Benchmark | Citation | Physics | Ref | Metric | Open data | Effort |
|---|---|---|---|---|---|---|
| EA Test 7 (river–floodplain linking, Severn) | Néelz & Pender (2013) §4.8 pp. 83–98, App. A.7 (V) | bank overtopping; **Pool Brook culvert; A4104 bridge**; breaklines; downstream rating curve | M | river and floodplain levels, peak velocities, final depths | **Open**: `Test7_dataset_2010.zip` in GOV.UK `Benchmarking_Model_Data.zip` (V: contains Test7DEM.asc 1 m (186 MB), Test7DEM_10m.asc, 1D cross-sections, culvert and bridge spreadsheets, rating curve, inflow) | L (designed as 1D–2D) |
| EA 1D river benchmarks (2005): Test D weirs, J bridges, K culverts, I embankments, O tidal outfall | "Benchmarking of hydraulic river modelling software packages", EA; PDFs linked on the GOV.UK publication page (V: listing) | 1D structure hydraulics | M | levels/flows against package spread | PDFs open (V). Input data U | M |
| FHWA HDS-5 culvert design | Schall, J. D. et al. (2012) FHWA-HIF-12-026 (U: not fetched) | inlet/outlet control rating | reference formulas | head–discharge | U | S |
| ARR Project 11 blockage | ARR P11 Stage 1–3 reports (V: listed on arr-software.org) | structure blockage guidance | guidance | – | open PDFs (V) | – |

### B7. National benchmark guidance

- **UK EA (Néelz & Pender 2013), SC120002**, ISBN 978-1-84911-306-9 (V, local PDF).
  - 10 tests: 1, 2, 3, 4, 5, 6A, 6B, 7, 8A, 8B.
  - Report: <https://assets.publishing.service.gov.uk/media/6033a943d3bf7f721f4b0d49/_SC120002_Benchmarking_2D_hydraulic_models_Report.pdf>
  - Data: <https://assets.publishing.service.gov.uk/media/6033a9bbd3bf7f72182e99ca/Benchmarking_Model_Data.zip>
    (52.5 MB; Tests 1–7 plus "XS info Tests_5&6"; **no Test 8**; V, downloaded).
  - Landing page: <https://www.gov.uk/flood-and-coastal-erosion-risk-management-research-reports/2d-benchmarking-evaluating-the-latest-generation-of-the-hydraulic-models-for-fcrm> (V).
  - The EA's 2010 predecessor is SC080035/SR2 (V, cited in SC120002).
  - The report (§5.2.3, p. 120) itself recommends the Australian Merewether dataset as the next
    urban test (V).
- **USACE HEC RD-51** (Brunner 2018), *Benchmarking of the HEC-RAS Two-Dimensional Hydraulic Modeling
  Capabilities*: HEC-RAS 5.0.4 on the EA tests, including Test 8A (V, local copy
  `docs/RD-51_Benchmarking_2D.pdf`). The URL I tried on hec.usace.army.mil returned 404 (U for an
  online link).
- **Australia, ARR Project 15** (Babister & Barton eds., 2012), P15/S1/009, ISBN 978-085825-9850,
  CC-BY 4.0 (V, read).
  - Covers 2D modelling guidance; the buildings sub-report (P15/S2/023) holds the Merewether
    physical-model data.
  - Download: <https://www.arr-software.org/pdfs/ARR_Project15_Stage2_TwoDimensional_Modelling_DraftReport.pdf> (V).
  - The ARR 2019 guideline site (arr.ga.gov.au) returned 403 to automated requests, so the
    current Book 6 text is U.
- **TUFLOW / TELEMAC validation suites**: these are vendor or open-source collections, not agency
  standards. The TELEMAC-2D example directory includes `malpasset`, `monai_valley`,
  `conical_island`, `thacker`, `weirs`, `siphon`, `bridge`, `pluie`, `rain_runoff`, `wind`, `tide`
  and `dambreak` (V, GitLab API listing). That makes it a practical open source of meshes for several
  B-items. Contents not inspected.

---

## C) Coverage in this repo and ranking of gaps

### What the repo covers (V: read from `docs/implementation/benchmark.md` and `NN-*/plan.md`)

| Recognised benchmark | Repo effort | Notes |
|---|---|---|
| Lake at rest / C-property, emerged bump | 00, 17, 31 | Audusse; lake-at-rest velocities below 1e-4 m/s; SWASHES emerged lake 1.7e-8 |
| Stoker, Ritter | 13 (+19 convergence, 34 MUSCL) | L1 0.77→0.15 % (Stoker) with MUSCL |
| Radial dam break | 14 | own 1D axisymmetric reference, not a published dataset |
| SWASHES: 3 bumps, MacDonald (3), Thacker planar 1D/2D | 31 | MacDonald-with-rain, Thacker radial, Dressler and Sampson are **explicitly out of scope** in plan 31 |
| Thacker planar surface in a paraboloid | 24 (`bench/parabolic_bowl.py`) | |
| EA Tests 1, 2, 3, 4, 5, 6A/6B | 38, 15, 16, 18, 39, 40 | Test 6A has lab gauges read from a figure |
| Soares-Frazão & Zech isolated building | via EA 6A (40) | |
| Wind setup / inverse barometer | 46 | closed form, not a published dataset |
| Culvert links | 35 | unit tests against hand-written weir, orifice and barrel formulas; no published structure benchmark |
| Infiltration (Horton) | 36, 37 | closed form per cell; city/state map comparisons, not a published benchmark |

**Not covered** (from grep of `docs/implementation`, `inundation/bench` and `tests` for kinematic,
Woolhiser, overland, V-catchment, Cea, Merewether, Toce, Malpasset, tsunami, Monai, Carrier, Riemann;
I):

- EA Tests 7, 8A, 8B
- any rain-on-grid benchmark with a reference solution (rain is tested only for mass balance and
  step cost, e.g. effort 48)
- urban lab datasets with building arrays
- any real-event dataset
- tsunami run-up
- Toro Riemann set, Dressler, Thacker radial
- tidal/surge analytic or hindcast cases
- published structure benchmarks

### Ranking of uncovered items for an operational flood solver (I)

Ranking criteria: rain-on-grid, urban, wet/dry, structures, open boundaries, storm surge; then
weighted by data openness and setup effort.

1. **Rain-on-grid with an analytical reference.**
   - Cases: SWASHES MacDonald-with-rain, which is already in the integrated binary so needs no new
     data; Woolhiser–Liggett kinematic plane (rising and recession); the tilted V-catchment (Di
     Giammarco 1996 / Maxwell 2014 IH-MIP).
   - What it tests: thin-film friction, rain source, outflow boundary, dt bound under rain (effort 48).
   - Effort S. It closes the largest gap: rain is a core operational feature with no reference
     check today.
2. **EA Test 8A (Glasgow, rain plus point source, 2 m urban).**
   - The agency-standard urban rain-on-grid test, with a package envelope in SC120002 pp. 99–108 and
     in HEC RD-51 ch. 9.
   - Data must be requested from the EA: it is not in the public zip.
   - Effort M once the data arrives. 8B needs a pipe–surface link; the culvert links could be
     adapted (I).
3. **Laboratory urban rainfall: Cea et al. (2010); also Kirstetter et al. (2016).**
   - Rain, buildings and thin flow, measured.
   - Data availability unverified.
   - Effort M.
4. **Urban dam-break with building arrays: Soares-Frazão & Zech (2008) idealised city; Testa et al.
   (2007) Toce urban district.**
   - Measured street channelling and building blockage; extends effort 40 from one building to many.
   - Effort M; data access U.
5. **Merewether (ARR P15 / Smith et al. 2016).**
   - Urban flow path through real buildings, field plus physical model; recommended by the EA report
     itself.
   - The report is open (CC-BY); the distorted-scale model complicates setup.
   - Effort M–L.
6. **EA Test 7 (Severn).**
   - The only openly downloadable recognised test with a **culvert, a bridge and a rating-curve
     outflow boundary**.
   - Needs the river in the 2D mesh (the 1 m DEM plus cross-sections) instead of 1D linking.
   - Effort L, but data is in hand on GOV.UK.
7. **Malpasset.**
   - Classic real-event wet/dry over steep terrain into the sea; open mesh and data via TELEMAC
     examples (observation content U).
   - Effort M.
8. **Storm surge / tidal open boundaries.**
   - Lynch & Gray (1978) analytic tidal basins (S–M; check whether Coriolis is needed).
   - A hurricane hindcast, e.g. Hope et al. (2013) Hurricane Ike, J. Geophys. Res. Oceans
     118:4424–4460, doi:10.1002/jgrc.20314 (V), would be L and needs wave coupling for full fidelity (I).
   - Effort 46 only has closed-form forcing checks.
9. **NTHMP BP1/BP4, BP6, BP7** (solitary run-up, conical island, Monai).
   - Open data on GitHub; tests moving shorelines and wave-maker boundaries.
   - Effort S–M; moderate relevance to inland flooding, higher for coastal.
10. **Analytic fill-ins:** Toro Riemann set (especially near-dry two-rarefaction), Dressler, Thacker
    radial, Sampson, oblique jump.
    - Effort S each; these mainly harden the numerics, and some are already in SWASHES.
11. **Carlisle 2005**: real urban fluvial with 263 level marks. Data access U; effort L.
12. **Single-feature lab dam breaks** (triangular sill, 90° bend, Fraccarollo–Toro, Aureli,
    Bellos): mostly duplicate EA 6A physics. Effort M.
13. **Tous** (data U), **Kleefsman** (3D, low SWE relevance), **Thamesmead** (no citable source
    found): lowest.

**Quick win outside the ranking:** the LISFLOOD-FP 8.0 Zenodo `ea4.zip`/`ea5.zip` provide numeric
double-precision gauge series for EA Tests 4 and 5. Adding them as a comparison series to efforts 18
and 39 is effort S.

---

## Unverified items (do not cite without checking)

- Ritter (1892) page numbers.
- Toro (2001) ISBN and DOI.
- Matsuyama & Tanaka (2001).
- Iwagaki (1955).
- 45° bend experiment source.
- CADAM final report (Morris 2000).
- Soares-Frazão & Testa (1999).
- Thamesmead.
- FHWA HDS-5 details.
- ARR 2019 Book 6 online text.
- HEC RD-51 online URL.
- Open download routes for all IMPACT/CADAM lab data, Cea et al. (2010), Carlisle, and the raw
  Merewether data.
- The Monai maximum run-up figure.
- Whether Hunter et al. (2008) used the Glasgow site.
- Whether Lynch & Gray (1978) needs Coriolis.
- The Carrier & Greenspan (1958) page numbers, which came from memory although the DOI resolves.

---

## Addition, 2026-12-22: data routes for the laboratory and field cases

Checked from this machine on 2026-12-22 for effort
[65-ea6a-lab-velocity](../65-ea6a-lab-velocity/plan.md). **V** means the file or page was
opened; **U** means it was not. Taylor & Francis pages (JHR, IJRBM) answer HTTP 403 to
scripted requests, so no JHR supplement could be opened.

| Case | Route found | Licence | What is measured |
| --- | --- | --- | --- |
| Isolated building, Soares-Frazão & Zech (2007), EA 6A | IMPACT WP3 reports on the Wayback Machine (V): [`Isolated_Building.pdf`](https://web.archive.org/web/2019/http://www.impact-project.net/AnnexII_DetailedTechnicalReports/AnnexII_PartB_WP3/Isolated_Building.pdf) (specification, gauge and building coordinates) and [`Isolated_building_benchmark.pdf`](https://web.archive.org/web/20190727195612/http://www.impact-project.net/AnnexII_DetailedTechnicalReports/AnnexII_PartB_WP3/Isolated_building_benchmark.pdf) (measured series as vector charts). No numeric files were ever archived from impact-project.net (V: Wayback CDX listing, PDFs and slides only). JHR supplement U | None stated (IMPACT); EA report "all rights reserved"; kept out of git, fetched by `just benchmark-data ea-test6a-lab` | Levels at G1–G6; velocity by ADV 3.6 cm above the bed at the gauges, 0.01 s sampling, 30 s; surface velocity by Voronoi imaging. The benchmark paper plots u and v at G3, G4 (with imaging) and G5; the EA report plots speed at G2 and G4 (Fig 4.26). Velocity before 10 s at G5 and before 5.8 s at G4 is missing in the plots |
| Idealised city, Soares-Frazão & Zech (2008), doi:10.3826/jhr.2008.3164 | IAHR library abstract (V, [pid 5041](https://www.iahr.org/library/infor?pid=5041)): "a complete data set available to validate numerical models", no link. Not in the IMPACT archive (the project ended in 2004). JHR supplement U. Route: the authors at UCLouvain | U | **5 × 5 buildings** (not 7 × 7 as in table B2), aligned and not aligned with the flow; water-level gauges and digital-imaging surface velocities |
| Toce urban district, Testa et al. (2007), doi:10.1080/00221686.2007.9521831 | IMPACT [`Model_City_Flooding_Experiment.pdf`](https://web.archive.org/web/2019/http://www.impact-project.net/AnnexII_DetailedTechnicalReports/AnnexII_PartB_WP3/Model_City_Flooding_Experiment.pdf) (V): set-up, wall coordinates; the DTM files it names (`SHORT_TOCE_ORI.DAT`, `SHORT_TOCE_MOD.DAT`) are not archived. PeerJ 9:e11667 (2021, HEC-RAS on this case; V via Europe PMC full text) says "the experimental (laboratory) data ... is available online at DOI 10.1080/00221686.2007.9521831" and ships the HEC-RAS inputs as supplement `peerj-09-11667-s001.zip` (contents U: the download was refused, HTTP 403 and 429) | PeerJ article and supplements CC BY 4.0 (V); the JHR data U | 1:100 Toce valley model (CESI/ENEL, Milan), 15 cm cube buildings, aligned and staggered layouts, original and walled valley; about 10 conductivity gauges, level every 0.2 s for 60 s; pump inflow recorded |
| Cea, Garrido & Puertas (2010), doi:10.1016/j.jhydrol.2009.12.020 | No public data found (V: Crossref, Zenodo search). Crossref lists only Elsevier's text-mining licence. The same group's later facility data, Hydrol. Process. doi:10.1002/hyp.15068 (2024, CC BY 4.0 per Crossref, V), is a different, larger rig | U; ask the authors (A Coruña) | Rain simulator over a simplified urban catchment with buildings: outlet discharge, 72 runs (8 configurations, 9 hyetographs) per the abstract |
| Merewether, Smith, Rahman & Wasko (2016), doi:10.1080/15715124.2016.1193510 | ARR Project 15 buildings report P15/S2/023 (V, already in `.tmp/bench-survey/dl/arr/`): measured levels and velocities in its figures and appendix. [Zenodo 5069224](https://zenodo.org/records/5069224) (V): a DEM of the floodway rebuilt from the paper's bathymetry with building piers, at 0.175 m and 0.01 m (Sheffield, for LISFLOOD-FP 8.0). The paper says the data set is "freely available"; where is U | ARR report CC BY 4.0 (V); Zenodo DEM GPL-2.0 (V); the physical-model data U | Distorted physical model (30:1 horizontal, 9:1 vertical) of the Morgan–Selwyn floodway for the June 2007 storm: depths and velocities along transects, inflow hydrograph |
| Malpasset (1959) | openTELEMAC repository (V), `examples/telemac2d/malpasset/` on [gitlab.pam-retd.fr/otm/telemac-mascaret](https://gitlab.pam-retd.fr/otm/telemac-mascaret): meshes with bathymetry (`geo_malpasset-small.slf`, `-large.slf`, Selafin), boundary files, steering files, and in `vnv_malpasset.py` and `doc/malpasset.tex` the coordinates and measured maximum depths at P6–P14 (1:400 physical model, LNH 1964) and the transformer points A, B, C with shutdown times (A to B 1 140 s, A to C 1 320 s). The 17 police high-water marks are not in the example (V: not in either file). The USACE LifeSim "Malpasset Validation Dataset" page refused the request (HTTP 403, U) | Repository GPL-3.0 (V, `LICENSE.txt`); the measured values are facts quoted in the doc | Maximum depths at 9 model gauges, 3 arrival times; terrain mesh |

What this changes in section C:

- Item 3 (Cea et al.) stays blocked on the authors.
- Item 4: the Toce urban district is reachable through the PeerJ supplement (CC BY 4.0) once
  it can be downloaded; the 2008 idealised city is not reachable without the authors.
- Item 5 (Merewether): geometry exists under GPL-2.0; the measured transects are only in the
  ARR report's figures and appendix (CC BY 4.0), so they can be read from the report.
- Item 7 (Malpasset): everything except the police marks is in openTELEMAC; the
  Selafin mesh needs a reader.
