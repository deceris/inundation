# Drainage network benchmarks: 1D sewer, sewer–surface exchange, coupled 1D–2D

Survey date: 2026-12-22. This was research only; nothing in the repo was changed. It was read
against the repo at `bffcf5f` (`docs/implementation/49-drainage-network/plan.md` and `results.md`).

## Conventions

- **V** (verified) means one of:
  - the DOI was matched in the Crossref API to the stated title, journal, volume and pages;
  - I downloaded the file and listed or read it;
  - the URL returned HTTP 200 on 2026-12-22.
- **U** means unverified. **I** marks my own inference, such as setup effort, validation value or
  likely contents.

## What the solver has (from effort 49, V)

- Node-link dynamic wave in the SWMM form:
  - one momentum value per conduit, with semi-implicit Manning friction, local losses, partial
    inertial damping, upstream area weighting and SWMM's normal-flow limit;
  - node continuity in volumes;
  - depth from volume by guarded Newton.
- Explicit update, one per surface step, with dt bound `L/(|v|+c)`.
- Constant Preissmann slot at 1 % of the pipe width (SWMM's Sjöberg slot narrows instead).
- Circular and box conduits only. No pumps, weirs, orifices or storage units in the network.
- Outfalls: free (the lower of critical and normal depth), stage with optional flap, or `cell`
  (onto a mesh cell).
- Street inlets: weir over the perimeter, or drowned orifice through the area, whichever is smaller
  (`C_w` 0.4, `C_o` 0.6, called "generic" in results.md).
- Flooding above the rim, or above the street level when the street is higher. The exchange is
  two-way: "a manhole with no inlet lets water out under a flooded street but none in."
- Rain falls on the mesh only; there is no subcatchment hydrology.
- Checked against SWMM 5.3 on five small networks (chain, surcharge, tree, backwater, flap), with
  dry streets only. Peaks agree to about 1 %; worst-case differences are 2–8 %.
- Checked against its own float64 reference with streets.

**What SWMM cross-checks cannot tell you (I):**

1. Whether SWMM's own form, and therefore this one, matches **measured** pipe flows, especially
   during rapid filling and pressurisation.
2. Whether the **inlet and manhole exchange** coefficients and formulas match measurements
   (SWMM has no 2D surface).
3. Whether the **coupled** system, with surface depth feeding back on the exchange, reproduces
   observed surface flooding.
4. Behaviour where SWMM itself is known to be weak: slot oscillations, adverse slopes, drops,
   siphons.

---

## 1. EA Test 8B: can it be run now, and where is the data?

### Where the Test 8 data is (V, corrects `literature.md`)

- The **current GOV.UK zip** (`Benchmarking_Model_Data.zip`, 52.5 MB, re-posted 22 Feb 2021) holds
  Tests 1–7 only. That is what `literature.md` said.
- **The EA's original archive did include Test 8.** A Wayback Machine copy of
  `evidence.environment-agency.gov.uk/FCERM/Libraries/FCERM_Project_Documents/Benchmarking_Model_Data.sflb.ashx`
  (snapshot 2020-05-27, 40.6 MB) lists `Test8A_dataset_2010.zip` (2,342,624 B) and
  `Test8B_dataset_2010.zip` (2,490,890 B). Its `Test7_dataset_2010.zip` is the older 31 MB version.
- **Zenodo record 15256842**, "Benchmarking of 2D Hydraulic Modelling Packages: files", has
  creators listed as Pender and Néelz. It was created 2025-04-21, is open access, and has **no
  licence stated**. It holds all ten test zips. I checked by MD5: its Test 8A and 8B zips are
  **byte-identical** to the ones in the Wayback copy of the EA archive (8A
  `46b589ee000ff87c9077fcc51fa71e8e`, 8B `84b865cedd28f8156cfe70b84004b62c`).
  - URL: <https://zenodo.org/records/15256842> (200).
  - The record links the Wayback copy as an alternative.
- **Licence caveat (I):**
  - The EA report says it "may be reproduced with prior permission".
  - An ANUGA issue (github.com/anuga-community/anuga_core/issues/478, seen via web search only, U)
    suggests the road and building outlines are probably Ordnance Survey data.
  - Using the files internally for validation is low risk. Committing them to the repo, as was done
    for Tests 1–6, needs a licence decision.
- **Contents of `Test8B_dataset_2010.zip` (V, listed):**
  - `Test8DEM.asc` (0.5 m, 11.2 MB)
  - `Test8B-pipe-inflow.csv`
  - `Test8BPipeGeometry.xls`
  - `Test8Buildings.asc` and building shapefile
  - `Test8RoadPavement.asc` and road shapefile
  - `Test8Output.csv` (9 points, BNG)
  - the May 2010 specification PDF
- 8A adds `Test8A-rainfall.csv`, `Test8A-point-inflow.csv` and `Test8A-inflow-location.csv`.

### The specification (SC120002 App. A.9, pp. 158–161, and the dataset's PDF; V)

- **Site:** Cockenzie Street, Glasgow. About 0.4 × 0.96 km (0.388 km²), 2 m grid (about 97,000
  nodes), closed boundaries, dry bed, 5 h run.
- **Pipe:** circular, 1400 mm diameter, about 1070 m long, invert "uniformly 2 m below ground".
  The geometry spreadsheet holds distance, invert, Manning n and manhole data; I did not extract
  the numbers (U).
- **Pipe boundaries:**
  - Upstream: an inflow table, 121 rows at 2-min steps to 300 min. It starts at 1.6 m³/s and peaks
    at **6.28 m³/s at t = 118 min** (V, parsed).
  - Downstream: free outfall at critical flow.
  - Baseflow at the start: 1.6 m³/s.
- **Manhole:** vertical, 1 m², 467 m from the upstream end, joined to the 2D grid at one point.
- **Coupling: "The surface flow is assumed not to affect the manhole outflow."** This is
  **one-way coupling**.
- **Surface:** buildings from the outlines, with roofs at least 1 m above ground. Manning 0.02 on
  roads and pavements, 0.05 elsewhere.
- **Required output:** peak level and depth rasters; level and velocity at the 9 points every
  30 s; **manhole discharge every 30 s**.
- **Reference (package envelope, no measurements):**
  - Report Fig. 4.46 shows manhole discharge.
  - **Table 4.11 (p. 110) gives total manhole volumes from 9 packages:** TUFLOW 5840, InfoWorks
    5653, ISIS Fast 5569, ISIS Fast Dynamic 5234, UIM 5227, ISIS 2D 5058, MIKE FLOOD 5033,
    SOBEK 4987, XPSTORM 4954 m³. That is "within a ~15 % range".
  - Figs 4.47 and 4.48 show levels at points 1–3 and velocity at point 3.
  - Eight packages could not run 8B (p. 114). HEC RD-51 ran 8A but **not** 8B (V).

### Can effort 49 run 8B as specified? (I, from the plan, results and code)

**Supported as is:**

| Requirement | Solver |
|---|---|
| Circular 1.4 m pipe | `shape=circular` |
| 1 m² manhole | `area_m2` |
| Manhole at one cell, rim at ground | `cell_id`/`x,y`, `rim` empty means the cell's bed |
| Free outfall | `outfall=free` |
| Buildings | already in the mesh pipeline (efforts 36–47) |
| Two-category roughness | per-cell Manning column |
| 2 m grid, about 0.1 M cells | trivial size |

**Gaps:**

1. **One-way coupling.** The spec says surface water does not affect manhole outflow. The solver's
   node head goes up to the street level when the street is flooded, so the surface throttles the
   outflow.
   - Effect (I): probably small here, because the manhole sits on sloping ground that drains.
   - A spec-exact run needs a flag that keeps the street out of the node head, or the deviation
     reported as a known difference.
   - How the 9 packages handled this is not stated (U).
2. **Inflow time series.** `set_network_inflow` takes one constant rate per node until called
   again. `network_cost.py` uses it, but `workflow.py` has no path for it (grep, V). A harness would
   drive it per phase, the way Test 1 and Test 5 drive their 60 s phases at mid-phase values.
3. **Initial baseflow of 1.6 m³/s.** `network.initial_state` starts with still conduits (V). It
   needs a spin-up: run the network alone at 1.6 m³/s to steady state, then start the surface.
4. **Outfall depth.** The spec says critical flow; the solver uses the lower of critical and normal
   depth. That can differ on a steep last reach (I, minor).
5. **Pipe vertices.** The pipe follows ground at 2 m cover, so nodes are needed along it, not only
   at the ends. Spacing 50–100 m is my suggestion (I).
6. **Output.** Manhole discharge every 30 s can come from the cumulative per-node `returned` at
   snapshots taken every 30 s (I).

**Verdict (I):** runnable now with a benchmark harness and a spin-up, about 2–4 days. It is
spec-exact only if (1) is addressed. Test 8A needs no network and is runnable already.

---

## 2. 1D pipe and sewer dynamic wave, pressurisation, Preissmann slot

| # | Benchmark | Citation (DOI check) | Physics | Ref type | Metric | Open data | Effort | Beyond the SWMM cross-check |
|---|---|---|---|---|---|---|---|---|
| 2.1 | **EPA SWMM 5 QA report: Dynamic Wave Flow Routing** | Rossman, L. A. (2006) EPA/600/R-06/097, Sept 2006, no DOI (V, read). Zip at <https://www.epa.gov/sites/production/files/2014-05/epaswmm5_qa.zip>, linked from the EPA SWMM page (V, downloaded) | 10 Extran cases, 5 "challenge" cases, 5 user networks | **Code-to-code** (SWMM 5.0.006 against SWMM 4.4h; §3 p. 13), no measurements | peak-flow scatter, flow and depth time series, continuity error | `data.zip`: extran1–10, test1–5, user1–5 (V, listed) | S per case | Little in kind (it is SWMM against SWMM), but these are the **recognised** test configurations. See the runnability notes below |
| 2.2 | Extran manual examples (origin of 2.1's EXTRAN1–10) | Roesner, L. A., Aldrich, J. A., Dickinson, R. E. (1988/1992) SWMM 4 Users Manual Addendum I: EXTRAN, EPA/600/3-88/001b (U; the QA report cites "Roesner et al., 1992") | as 2.1 | code | – | inputs inside 2.1 | – | – |
| 2.3 | Trajkovic et al. | Trajkovic, B., Ivetić, M., Calomino, F., D'Ippolito, A. (1999) Water Sci. Technol. 39(9):105–112, doi:10.2166/wst.1999.0453 (V) | free-surface to pressurised transition in a circular pipe (lab) | L | pressure and depth series | U (paper tables or figures, I) | M | Measured surcharge front against the slot |
| 2.4 | Vasconcelos & Wright, tunnel surges | Vasconcelos, J. G., Wright, S. J. (2005) J. Hydraul. Eng. 131(10):853–861, doi:10.1061/(ASCE)0733-9429(2005)131:10(853) (V) | rapid filling of a storage tunnel; surges; air (lab) | L | pressure head series | U | M | Rapid filling, where a constant slot is weakest (I) |
| 2.5 | Two-component pressure approach | Vasconcelos, J. G., Wright, S. J., Roe, P. L. (2006) J. Hydraul. Eng. 132(6):553–562, doi:10.1061/(ASCE)0733-9429(2006)132:6(553) (V). Comparison paper: Vasconcelos et al. (2007) J. Hydraul. Res. 45(2):178–187, doi:10.1080/00221686.2007.9521758 (V) | mixed-flow numerical test problems against lab data | N+L | pressure series | U | M | Defines mixed-flow cases the slot must survive |
| 2.6 | Wiggert | Wiggert, D. C. (1972) J. Hydraul. Div. 98(1):11–27, doi:10.1061/JYCEAJ.0003189 (V) | transient free-surface/pressurised flow (lab) | L | front speed, pressure | U | M | Classic pressurisation-front experiment |
| 2.7 | Capart et al. | Capart, H., Sillen, X., Zech, Y. (1997) J. Hydraul. Res. 35(5):659–672, doi:10.1080/00221689709498400 (V) | sewer transients, numerical against experimental | L+N | depth and pressure | U | M | Lab transients with a slot-type model |
| 2.8 | León et al. Godunov mixed flow | León, A. S. et al. (2006) J. Hydraul. Eng. 132(8):800–813, doi:10.1061/(ASCE)0733-9429(2006)132:8(800) (V). León et al. (2009) J. Hydraul. Res. 47(2):147–156, doi:10.3826/jhr.2009.3157 (V) | mixed-flow test problems | N/L | – | U | S–M | Standard mixed-flow verification problems (I) |
| 2.9 | Exact Riemann solver for mixed flow | Kerger, F. et al. (2011) J. Comput. Appl. Math. 235:2030–2040, doi:10.1016/j.cam.2010.09.026 (V) | analytical pressurisation Riemann problems | A | L1 against the exact solution | closed form | S–M | Exact check of slot surcharge speeds (I) |
| 2.10 | Bourdarias & Gerbi | Bourdarias, C., Gerbi, S. (2007) J. Comput. Appl. Math. 209:109–131, doi:10.1016/j.cam.2006.10.086 (V) | FV coupling of free-surface and pressurised pipe flow, with test cases | N | – | – | S–M | – |
| 2.11 | TPA in networks | Sanders, B. F., Bradford, S. F. (2011) J. Hydraul. Eng. 137(2):158–172, doi:10.1061/(ASCE)HY.1943-7900.0000293 (V) | network-scale transient storm-sewer flow | N | – | U | M | Network-scale pressurisation |
| 2.12 | Slot oscillations | Malekpour, A., Karney, B. W. (2016) J. Hydraul. Eng. 142(3), doi:10.1061/(ASCE)HY.1943-7900.0001106 (V) | spurious oscillations of the Preissmann slot | N | – | – | S | Directly relevant: results.md reports sloshing of up to 0.3 m in short wide pipes |
| 2.13 | SWMM against lab measurements | Pachaly, R. L., Vasconcelos, J. G., Allasia, D. G., Tassi, R., Bocchi, J. P. P. (2020) J. Hydraul. Eng. 146(7), doi:10.1061/(ASCE)HY.1943-7900.0001762 (V) | SWMM 5.1 options (slot against EXTRAN surcharge) against unsteady sewer measurements | L | – | U | M | Shows how far SWMM itself is from measurement, which bounds what agreeing with SWMM is worth (I) |
| 2.14 | CSO tunnel transients | Politano, M., Odgaard, A. J., Klecan, W. (2007) J. Hydraul. Eng. 133(10):1103–1110, doi:10.1061/(ASCE)0733-9429(2007)133:10(1103) (V) | field-scale tunnel transients (case study) | N/F | – | U | L | – |
| 2.15 | Sewer network dynamic model | Ji, Z. (1998) J. Hydraul. Eng. 124(3):307–315, doi:10.1061/(ASCE)0733-9429(1998)124:3(307) (V) | slot-based network model with tests | N | – | – | – | Background |

**Which 2.1 cases run on the solver today (V from the QA report text, I for runnability):**

| Case | What it is (QA pdf page) | Runs today? |
|---|---|---|
| TEST1 | flat run: ten 100 ft, 4 ft pipes at 0 %, 100 cfs square wave, 5 s step (p. 53) | yes |
| TEST2 | alternating 12 ft and 3 ft pipes at 0.05 %, surcharging constriction, 50 cfs (p. 56) | yes |
| TEST3 | 6 ft pipes dropping 40 ft to 3 ft pipes (p. 60) | yes |
| TEST4 | **inverted siphon**, 4 ft pipes, 100 cfs (p. 64) | yes |
| TEST5 | 3 ft inlet offsets, 4 ft pipes at 3 % (p. 68) | yes |
| EXTRAN1 | 7 circular conduits plus **trapezoidal** channels, surcharge and flooding at node 80608 (p. 15) | needs the channels changed to box |
| EXTRAN2 | as EXTRAN1, plus a fixed-stage outfall with a tide gate (p. 20) | as EXTRAN1 |
| EXTRAN3 | bottom orifice | **no**: orifices not supported |
| EXTRAN4 | weir | **no**: weirs not supported |
| EXTRAN5 | storage | **no**: storage units not supported |
| EXTRAN6, EXTRAN7 | pumps | **no**: pumps not supported |
| EXTRAN8 | irregular and other shapes | **no** |
| EXTRAN9 | storage | **no** |
| EXTRAN10 | 5-pump station | **no** |
| USER1–5 | real networks with subcatchment runoff | runoff would have to be fed in as lateral inflow (I) |

TEST1–5 use US customary units. Their "reference" is SWMM's answer, so they are best seen as
**stress configurations** (flat, constriction, drop, siphon, offsets) the solver must stay stable
on. They are not accuracy references.

---

## 3. Sewer–surface exchange and dual drainage with measurements

| # | Benchmark | Citation (DOI check) | Physics | Ref type | Metric | Open data | Effort | Beyond the SWMM cross-check |
|---|---|---|---|---|---|---|---|---|
| 3.1 | **Sheffield manhole/surface rig: exchange coefficients** | Rubinato, M., Martins, R., Kesserwani, G., Leandro, J., Djordjević, S., Shucksmith, J. (2017) J. Hydrol. 552:421–432, doi:10.1016/j.jhydrol.2017.06.024 (V) | surface→sewer and sewer→surface exchange through a manhole grate, steady and unsteady; calibrated weir and orifice coefficients | L | discharge coefficients; exchange flow series | U for this paper's data | M | **Directly tests the inlet rating** (weir against orifice switch, `C_w` 0.4, `C_o` 0.6) against measured coefficients. SWMM cannot do this |
| 3.2 | Sheffield: 2D flow around a surcharging manhole | Martins, R., Kesserwani, G., Rubinato, M., Lee, S., Leandro, J., Djordjević, S., Shucksmith, J. D. (2017) Urban Water J. 14(9):892–899, doi:10.1080/1573062X.2017.1279193 (V) | surface flow from a surcharging manhole | L | depths near the manhole | U | M | Surface side of flooding at a node |
| 3.3 | Sheffield: velocity fields at grates | Martins, R. et al. (2018) Water Resour. Res. 54:6408–6422, doi:10.1029/2018WR022782 (V) | PIV around manhole grates during exchange | L | velocity fields | U | M | Local flow pattern at the grate |
| 3.4 | Sheffield: energy losses and street profiles | Rubinato, M., Martins, R., Shucksmith, J. D. (2018) Urban Water J. 15(3):234–241, doi:10.1080/1573062X.2018.1424217 (V). Rubinato, M. et al. (2022) J. Hydrol. 604:127201, doi:10.1016/j.jhydrol.2021.127201 (V) | head losses at a surcharging manhole, with and without lid; street profiles | L | loss coefficients, flow exchange | 2022 paper describes datasets (U) | M | Calibrates the solver's free-flooding assumption at the rim |
| 3.5 | Sheffield: circular inlets | Rubinato, M. et al. (2018) J. Hydroinform. 20(3):564–576, doi:10.2166/hydro.2018.127 (V) | surface→sewer flow through circular inlets | L | discharge coefficients | U | S–M | Inlet rating (surface to sewer) |
| 3.6 | **CO-UDlabs Sheffield dataset** | Brazier, K., Shucksmith, J., Nichols, A. (2024) Zenodo, doi:10.5281/zenodo.10683906, CC-BY-4.0 (V). Files: data report PDF, `raw_data.zip` 5.7 MB, `combination.xlsx` | sewer→surface surcharge through a manhole; lid and grate geometry effects; pressure, flow, depth (1:6 rig per web search, U) | L | head–discharge, pressure | **open** (V) | S–M | The one openly downloadable Sheffield exchange dataset I could verify |
| 3.7 | Sheffield facility, model accuracy | Addison-Atkinson, W. et al. (2023) J. Hydrol. 620:129511, doi:10.1016/j.jhydrol.2023.129511 (V) | coupled model against the Sheffield facility | L | – | U | M | Coupled 1D–2D against measurements |
| 3.8 | Djordjević et al. | Djordjević, S. et al. (2013) Water Sci. Technol. 67(3):535–542, doi:10.2166/wst.2012.570 (V) | above/below ground interaction: gully and manhole experiments plus CFD | L+N | – | U | M | Gully exchange |
| 3.9 | **A Coruña WASHTREET (full-scale street)** | Naves, J., Anta, J., Suárez, J., Puertas, J. (2020) Sci. Data 7:44, doi:10.1038/s41597-020-0384-z (V). Data: Zenodo doi:10.5281/zenodo.3754092, CC-BY-4.0 (V, record read) | 36 m² concrete street, rainfall simulator, **2 gully pots into pipes**; flows in both gully pots and at the pipe outlet; **6 surface and 6 pipe depths** (ultrasound); rain maps and topography | L | hydrographs and depths | **open**: `5_Hydraulic_tests.zip`, `3_Elevation_data.zip`, `2_Rain_intensity_maps.zip`, PDFs (V, listed) | S–M | Measured **gully capture at shallow (weir-regime) depths** and pipe depths under rain on the mesh. This is the solver's own input route |
| 3.10 | **A Coruña SATURNO (T-intersection, dual drainage)** | Sañudo, E., Cea, L., Puertas, J., Naves, J., Anta, J. (2023) Zenodo dataset, doi:10.5281/zenodo.7941067, CC-BY-4.0 (V, record read). Related paper on roof runoff: Sañudo, E., Cea, L., Puertas, J. (2022) Hydrol. Process. 36:e14588, doi:10.1002/hyp.14588 (V). Peer-reviewed description of the street/sewer tests: U | 100 m² T-intersection street plus roofs, rainfall simulator, **4 inlets (0.5 × 0.2 m) to a sewer with manholes and an outfall** (per record and web search) | L | inlet, manhole and outfall hydrographs; surface depths | **open**: geometries "ready for import" (SHP), DEMs, rain maps, hydraulic test database 25 MB (V, listed) | M | The closest open dataset to the whole coupled loop: rain on mesh, inlets, pipes, outfall, measured at each stage. Adds roof-to-ground routing (effort 47) |
| 3.11 | A Coruña 1D–2D dual drainage | Fraga, I., Cea, L., Puertas, J. (2017) Urban Water J. 14(1):74–84, doi:10.1080/1573062X.2015.1057180 (V; online 2015) | dual drainage under unsteady **part-full and surcharged** sewer conditions (lab) | L | depths and flows | U | M | Surcharge with the surface coupled, measured |
| 3.12 | A Coruña roughness and rain | Fraga, I., Cea, L., Puertas, J. (2013) J. Hydrol. 505:266–275, doi:10.1016/j.jhydrol.2013.10.005 (V) | thin-film roughness under rain | L | – | U | S | Surface side only |
| 3.13 | A Coruña LSPIV/SfM street | Naves, J. et al. (2019) J. Hydrol. 575:54–65, doi:10.1016/j.jhydrol.2019.05.003 (V). Data: Zenodo 3239401 and 3241337 (V, via DataCite) | surface velocities on the WASHTREET street | L | velocity fields | open (V, DataCite listing) | S | Surface velocities near gullies |
| 3.14 | **Kyoto storm-drain experiments** | Lee, S., Nakagawa, H., Kawaike, K., Zhang, H. (2013) J. JSCE B1 69(4):I_109–I_114, doi:10.2208/jscejhe.69.I_109 (V) | street–drain interaction model validated in the lab | L | exchange flows, depths | U | M | Exchange formula against measurements |
| 3.15 | Kyoto: ensemble against lab | Noh, S. J., Lee, S., An, H., Kawaike, K., Nakagawa, H. (2016) Adv. Water Resour. 97:25–37, doi:10.1016/j.advwatres.2016.08.015 (V) | lab-scale urban model with manholes, pipe and surface; compares interaction models | L | depths, flows | U | M | Compares alternative exchange formulations against one lab dataset |
| 3.16 | Kyoto: street–pipe exchange | Bazin, P.-H., Nakagawa, H., Kawaike, K., Paquier, A., Mignot, E. (2014) J. Hydraul. Eng. 140(10):04014051, doi:10.1061/(ASCE)HY.1943-7900.0000917 (V) | exchange between a street and an underground pipe (lab) | L | exchange discharge | U | M | Exchange rating in both directions |
| 3.17 | Gully under surcharge | Lopes, P., Leandro, J., Carvalho, R. F., Páscoa, P., Martins, R. (2015) Urban Water J. 12(6):468–476, doi:10.1080/1573062X.2013.831916 (V; online 2013). Beg, M. N. A., Carvalho, R. F., Leandro, J. (2018) J. Hydro-environ. Res. 19:224–236, doi:10.1016/j.jher.2017.08.003 (V) | gully and gully-manhole flow, drainage and surcharge (lab plus CFD) | L | head–discharge | U | S–M | Reverse flow out of gullies |
| 3.18 | Grate inlet efficiency | Gómez, M., Rabasseda, G. H., Russo, B. (2013) Urban Water J. 10(1):50–61, doi:10.1080/1573062X.2012.690435 (V). Russo, B., Gómez, M., Tellez, J. (2013) J. Irrig. Drain. Eng. 139(10):864–871, doi:10.1061/(ASCE)IR.1943-4774.0000625 (V) | grate capture efficiency against approach flow; clogging | L | efficiency curves | in papers (U) | S | **Partial capture** of flow passing a grate, which a weir/orifice on the cell depth does not model (I) |
| 3.19 | FHWA HEC-22 urban drainage design | Brown, S. A. et al., FHWA HEC-22 (U: editions and URL not verified; fhwa.dot.gov did not answer) | design equations for grate and curb inlet capacity | design standard | capture against spread | U | S | results.md itself names HEC-22 ratings as future work |
| 3.20 | Model-only comparisons (context) | Leandro, J., Chen, A. S., Djordjević, S., Savić, D. A. (2009) J. Hydraul. Eng. 135(6):495–504, doi:10.1061/(ASCE)HY.1943-7900.0000037 (V). Leandro, J., Martins, R. (2016) Water Sci. Technol. 73(12):3017–3026, doi:10.2166/wst.2016.171 (V). Chen, A. S., Leandro, J., Djordjević, S. (2016) Urban Water J. 13(8):830–840, doi:10.1080/1573062X.2015.1041991 (V) | 1D/1D against 1D/2D; SWMM-DLL coupling; manhole cover displacement | N | – | – | – | Background only, no measurements |

Not covered by sewer coupling, but on the A Coruña / Liège list: Li et al. (2022) "Laboratory
modelling of urban flooding", Sci. Data 9, doi:10.1038/s41597-022-01282-w (V). Its Zenodo record
5254163 was found by web search but could not be read through the API (U). It is street-district
flooding with no sewer.

---

## 4. Coupled 1D–2D urban cases with observations or agency standing

| # | Case | Citation | Ref | Open data | Effort | Notes |
|---|---|---|---|---|---|---|
| 4.1 | **EA Test 8B** | Néelz & Pender (2013) SC120002 §4.10 pp. 109–114, App. A.9 pp. 158–161 (V) | M (9-package envelope) | Zenodo 15256842 / EA Wayback archive (V, MD5) | S–M | §1 above |
| 4.2 | EA Test 8A (no pipe; rain plus point source) | SC120002 §4.9, App. A.8 (V); HEC RD-51 ch. 9 (V) | M | same | S | Runnable without the network; same site and DEM, so a cheap first step to 8B |
| 4.3 | EA Test 7 (Severn: culvert, bridge) | SC120002 §4.8 (V) | M | GOV.UK zip (V) | L | `literature.md`. River–floodplain, not sewer |
| 4.4 | **Bellinge, Denmark** | Pedersen, A. N. et al. (2021) Earth Syst. Sci. Data 13:4779–4798, doi:10.5194/essd-13-4779-2021 (V; page read). Data: DTU Data doi:10.11583/DTU.c.5029124 (resolves to data.dtu.dk, V) | F | **open**, CC BY 4.0, some DMI rain CC BY-NC (V) | L | 1.7 km² mainly combined system. 10 years of in-sewer level and flow sensors at 1-min resolution, rain gauges, X- and C-band radar, DTM, asset database, MIKE URBAN and SWMM models (V). It has **pumps, weirs, a storage pipe and a basin**, none supported (V, from paper). No surface-flood observations found (U). Subcatchment hydrology does not match rain on the mesh (I) |
| 4.5 | UK CIWEM UDG Code of Practice for the Hydraulic Modelling of Urban Drainage Systems (2017) | CIWEM (U; PDF URL returned 403) | guidance (verification and calibration criteria) | U | – | A practice standard, not a benchmark. Its calibration tolerances could serve as acceptance gates (U, not read) |
| 4.6 | ARR (Australia) | ARR Book 9 urban, Project 15 (`literature.md`) | guidance | `literature.md` | – | No coupled sewer benchmark found (I) |

No national benchmark suite for coupled sewer–surface models other than EA 8B turned up in this
survey (I, not exhaustive).

---

## 5. Ranking (I)

Ranked by value for this solver, weighted by data openness and effort:

| Rank | Item | Why | Effort |
|---|---|---|---|
| 1 | **EA Test 8B** (+ 8A first) | The only agency-standing coupled sewer–surface test. Data now confirmed obtainable. 9-package envelope (manhole volume 4,954–5,840 m³). Exercises surcharge and rim flooding into 2D with buildings. Needs: inflow phases, baseflow spin-up, and a decision on one-way coupling | S–M |
| 2 | **A Coruña SATURNO** (Zenodo 7941067) | Open, CC-BY. The whole measured loop: rain, roofs, street, 4 inlets, sewer, outfall. Geometry ready to import | M |
| 3 | **Sheffield exchange coefficients** (Rubinato 2017; CO-UDlabs Zenodo 10683906 open) | Measured discharge coefficients and head–discharge for both directions through a manhole. The direct check on the "generic" `C_w`/`C_o` | S–M |
| 4 | **A Coruña WASHTREET** (Zenodo 3754092) | Open; gully capture at shallow depth and pipe depths under rain | S–M |
| 5 | **SWMM QA TEST1–5** (EPA zip) | Recognised stress layouts (flat, constriction surcharge, drop, inverted siphon, offsets), free inputs, runnable now. Stability evidence; accuracy only relative to SWMM | S |
| 6 | **Mixed-flow analytical and lab** (Kerger 2011 exact Riemann; Trajkovic 1999; Vasconcelos 2005/2006; Malekpour & Karney 2016; Pachaly 2020) | Tests the constant 1 % slot and the explicit scheme in rapid filling, where SWMM agreement says least. Expect to document limits more than pass gates | M |
| 7 | Kyoto (Lee 2013, Noh 2016, Bazin 2014) and Fraga 2017 | Measured coupled exchange; data access U | M |
| 8 | Inlet efficiency (Gómez/Russo 2013, HEC-22, Lopes/Beg) | Needed only once inlet types exist (results.md "left for later") | S |
| 9 | Bellinge | Real open network with years of sensors. Needs pumps, weirs, storage and subcatchment inflow first, so a long-term target | L |
| 10 | EXTRAN1/2 (after channel substitution), EXTRAN3–10 | Blocked by unsupported elements | S–M once supported |

---

## Unverified (do not cite without checking)

- Roesner et al. Extran manual (number and year).
- FHWA HEC-22 edition and URL.
- CIWEM UDG Code of Practice (URL returned 403; contents not read).
- A peer-reviewed paper describing the SATURNO street/sewer tests.
- That the Sheffield rig is 1:6 (web search only).
- The ANUGA issue's OS-licence remark (web search only).
- Data availability for:
  - Rubinato 2017 / Martins 2017 and 2018;
  - Kyoto (Lee, Noh, Bazin);
  - Fraga 2017;
  - Trajkovic, Vasconcelos, Wiggert, Capart, Pachaly.
- The numbers inside `Test8BPipeGeometry.xls` (not extracted).
- How the 8B packages handled the one-way coupling.
- Liège Zenodo record 5254163 contents.
