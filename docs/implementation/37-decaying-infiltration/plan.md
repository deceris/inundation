# Decaying Infiltration — Plan

**Status: implemented, see [results.md](results.md).** Extends the constant loss of
[effort 36](../36-infiltration/plan.md): a cell's rate starts at an initial value and
falls toward a final value as the cell takes water.

## Why

On Wuppertal-Cronenberg a constant 15 mm/h on vegetated ground matches the city's total
over the window ([effort 36 results](../36-infiltration/results.md)). The NRW soil map
(BK50) gives a saturated conductivity of 4.5 to 7.5 mm/h for the same ground, 93 % of it
one soil type. A soil that takes 15 mm in the first hour and has a saturated rate near
6 mm/h is a soil whose rate decays. A constant rate cannot be both.

The user chose "wait for a decaying rate" over writing the map's 6 mm/h as a constant.

## The rule

```text
f = fc + (f0 - fc) * exp(-F / S)
```

- `f0`: the initial rate, `fc`: the final rate, both in mm/h, `fc <= f0`.
- `F`: the depth this cell has infiltrated since the run began, in mm.
- `S`: a scale in mm that sets how fast the rate falls.

This is Horton's curve written on the water taken instead of on time.

- **Why not on time.** A clock from the start of the rain lowers the rate on cells that
  are still dry, so water arriving later meets a soil that has taken nothing and is
  already tired. Written on `F`, a cell's rate falls only as that cell takes water, and
  the question "from when does time run" does not arise.
- **No new state.** The solver already keeps `F` per listed cell: the tally of effort 36.
- **Relation to Horton's constants.** For a cell supplied above its rate throughout,
  `F(t) = S * ln((f0 * exp(fc * t / S) - (f0 - fc)) / fc)`. The rate first falls with
  decay constant `f0 / S`. For large `t`, `F` tends to `fc * t + S * ln(f0 / fc)`, so the
  soil takes `S * ln(f0 / fc)` more than the final rate alone would.
- **With `fc = 0`** the rate never reaches zero: `F = S * ln(1 + f0 * t / S)`. It is not
  a cap. A hard cap stays a separate, later option.
- **No Green-Ampt**: no suction head or moisture deficit; the soil map does not give them.

Example by the formula: `f0 = 30`, `fc = 6`, `S = 30` gives 22.4 mm in the first hour
under supply above the rate, against 15 mm at today's constant rate.

## Input

Two more optional mesh columns beside `infiltration_mm_h`:

| Column | Meaning | Absent or empty |
|---|---|---|
| `infiltration_mm_h` | initial rate `f0` | no loss (as today) |
| `infiltration_final_mm_h` | final rate `fc` | equal to `f0`: constant |
| `infiltration_scale_mm` | scale `S` | must be present where `fc` differs from `f0` |

- A mesh with only the first column runs exactly as today.
- Refused, naming the first row: `fc` above `f0` (which covers a final rate on a cell
  without a rate), `fc` negative or infinite, `S` not above zero or infinite where `fc`
  is below `f0`, and a final rate below the rate in a file with no scale column.
- `S` is read only where the rate decays; on any other cell its value is ignored, so a
  file may carry a scale on every cell.
- Building cells are zero in the rate and in the final rate, as today.

## The kernel

`INFILTRATION_RESIDENT_GLSL` gains the decay. The per-entry list grows from
`(cell, rate)` to `(cell, f0, fc, 1 / S)`, all rates in m/s and `1 / S` in 1/m.

```text
F    = taken_hi + taken_lo                       (the tally, before this step)
rate = fc + (f0 - fc) * exp(-F * inv_S)
want = rate * dt
... the rest as in effort 36 (take the smaller of want and what the cell holds,
    momentum scaled, tally += depth taken)
```

- The rate is evaluated at the start of the step. With steps near 0.02 s the rate
  changes by less than one part in a million within a step.
- One kernel serves both forms. An entry whose final rate equals its rate skips the
  decay and uses the rate as it is, so a constant rate is bit-identical to effort 36,
  whether the file has the two columns or not. This is tested.
- `exp` runs in float32 on the device. The float64 reference in
  `tests/unit/_cpu_step.py` gets the same rule; the tolerance of the comparison is
  measured, not assumed.

## Workflow

- `load_mesh_infiltration` returns the three arrays; `prepare()` maps them through
  `perm`, logs the ranges of `f0`, `fc` and `S` and how many cells decay.
- `set_infiltration(rate, final=None, scale=None)`.
- Results and the balance are unchanged: the tally is still the depth taken per cell.
- The geometry cache key already hashes the mesh file.

## Tests, written first

Host: the two columns read by name in file order and reaching the solver in solver
order; each refusal with its row; a mesh with `fc == f0` handing the solver the constant
form; building cells zeroed in all three.

GPU:

- a flat basin kept wet follows the closed form for `F(t)` above, per cell, with uneven
  `f0`, `fc`, `S`;
- a cell that dries and is wetted again resumes at the rate its `F` gives, not at `f0`;
- rain below the current rate leaves cells dry and the tally equals the rain;
- `fc == f0` everywhere is bit-identical to the effort 36 run;
- never negative, and the balance closes, on a surge with a cell that runs dry mid-step;
- GPU against the float64 reference; two phases carry `F` across the resume; a repeated
  run is bit-identical.

## Values for the storm run

The values are pavé's to write, not the solver side's. What the NRW soil map (BK50)
gives for the window, from pavé's reading of its method notes:

- `fc`: the saturated conductivity `KF` per soil unit, 4.5 to 7.5 mm/h. Zero on the
  classes that are zero today.
- `S`: the air capacity, which the map's note calls the storage for heavy rain, from a
  soil at field capacity. Two depths are on offer and the choice matters more than the
  form: `LK` over the rooting depth (58 and 97 mm on the two main units) and `LK4` over
  the top 4 dm (8 to 9 mm). One hour of rain wets roughly 2 dm, so `LK4` is nearer to
  what the event can reach.
- `f0`: not in the map. A stated assumption.
- Both `KF` and the air capacity leave out soil structure and root channels, so they are
  low for forest soil.

Water taken by a cell supplied above its rate, `fc = 6` mm/h, after 1 h / 2 h in mm
(pavé's integration; the `f0 = 30`, `S = 30` entry agrees with the closed form above):

| `f0` | `S = 8.2` (LK4) | `S = 30` | `S = 57.7` (LK) | `S = 97.1` (LK) |
|---|---|---|---|---|
| 15 | 10.7 / 18.3 | 13.2 / 24.1 | 14.0 / 26.3 | 14.4 / 27.6 |
| 30 | 15.2 / 23.5 | 22.4 / 37.2 | 25.2 / 44.3 | 26.9 / 49.1 |
| 60 | 20.2 / 29.0 | 35.0 / 53.3 | 42.7 / 69.1 | 47.9 / 81.5 |

A constant 15 mm/h takes 15 / 30.

Proposed runs, both with `fc = KF` and `f0 = 30`: one with `S = LK4`, one with `S = LK`.
With `S = LK4` the first hour takes what the matching constant took (15.2 mm) and the
second hour about half of it, so it differs from the constant run mainly after the rain.
Whether the wet valley-floor soils (25 ha) get zero is an open question for the user.

## Not in this effort

- A hard cap on the infiltrated total.
- A loss on sealed ground (sewer): left out by the user's decision.
- Depth-dependent roughness: planned separately after the roughness test run.
