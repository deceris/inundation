# 46 — Wind Stress and Air Pressure — Results

**Status: implemented, not committed; every check passes against its analytic answer on
MoltenVK.** Built as in [plan.md](plan.md), on the working tree over `ac6a400` together
with the surge stage of [effort 41](../41-surge-stage/handoff.md).

## What was built

- `inundation/atmosphere.py`: `Atmosphere`, `StormTrack` (Holland 1980), drag, kinematic
  stress and pressure head.
- Kernels: `ATMOSPHERE_GLSL` and `pressure_steps` in `shaders/flux.py`. They are used in
  the host flux and update kernels and in the resident flux (atomic, gather, MUSCL),
  gradient and update kernels. The open ghosts' clock is renamed `run_clock`, since the
  forcing ramps on it too.
- `WorkflowConfig.atmosphere`, `SimulationPhase.atmosphere` / `end_atmosphere`,
  `stage_phases(atmospheres=...)`, `SWESolver.set_atmosphere`; constants and
  `ATMOSPHERE_BACKENDS` in `tuning.py`.
- Tests: `tests/unit/test_atmosphere.py` (14, host) and
  `tests/unit/test_gpu_atmosphere.py` (10, GPU).

## Result

A closed channel, 3 km by 100 m, 150 by 2 cells.

| Check | Analytic | `gpu_resident_batch` | MUSCL | `baseline` |
|---|---|---|---|---|
| Still water at `3 - psi` over a bumpy bed, 20 hPa / 3 km, 20 min: largest drift | 0 | 7.8e-7 m | 6.0e-7 m | 2.8e-7 m |
| The same: largest unit discharge | 0 | 5.6e-6 m²/s | 3.9e-6 m²/s | 1.7e-5 m²/s |
| Level water under that gradient, velocity at 60 s over `-g dpsi/dx t` | 1 | 0.9993 | — | 0.9993 |
| 20 m/s wind, 3 m deep, slope over `tau / (rho_w g h)`, mean of the last 2200 s | 1 | 1.0001 | 1.0002 | 1.0001 |
| Wind setup end to end | 0.096 m over 3 km | 0.089 m | 0.087 m | 0.089 m |
| Volume change, wind run | 0 | 0 | 1.1e-9 | 8.8e-7 |

The control, the same tilted water without the low, moves 0.10 m in 5 min. The
still-water check would therefore catch a pressure term that is not balanced.

The end-to-end setup is below the slope times the length because the setup is measured
between the end cells' means and the walls' half cells. The slope is the check.

The seiche the wind starts, with a period of about 1100 s, still swings the
instantaneous slope by ±5 % after 3 h at Manning 0.1. The test therefore averages over two
periods.

A Holland storm (95 kPa, R = 10 km) crossing the channel in ten-minute ramped phases keeps
the volume to 1e-6 and leaves the surface moved.

Full suite: 741 passed, 1 skipped.

## Review fixes

A review of the commit found four gaps, fixed after it:

- **Stage under a low.** A stage ghost held the bare level, so still water at the
  inverse-barometer level next to a stage edge flowed in or out. The ghost now stands lower
  by the head of the cell inside. New test: still water under the 20 hPa gradient next to a
  stage stays at rest on all three variants (it fails without the change).
- **CFL without the pressure steps.** Both CFL kernels (host and the resident prologue)
  now apply `pressure_steps`, as the flux does.
- **Clock on a stall retry.** `dt_reset` zeroed the clock, so a stall retry mid-phase took
  the CFL bound with the stage and forcing at the phase's start. The prologue now passes the
  time reached.
- **Thin films.** Water under 0.1 m takes the wind stress in proportion to its depth. New
  test: a 1 cm film under 50 m/s gains no more momentum than a tenth of the stress gives.

A second review found four more, fixed in the same commit:

- **Held stage below the bed under a low.** The host clamped a held stage's depth at zero
  before the kernel subtracted the pressure head, so a low lifted a level below the bed off
  zero and water came in. Every stage now sends its depth below the bed as it is, and the
  kernel clamps the sum. New test: a held stage 0.5 m below the bed under a 30 hPa low lets
  nothing in on all three variants (about 25 000 m³ came in without the change).
- **Forced blocks under forcing.** The resident backend kept every stage edge's block active
  when forcing was on. It now forces one only when the level beyond the edge, less the
  pressure head of the cell inside, stands above the bed, or when the stage or the falling
  head may raise it there.
- **Baseline clock.** The baseline wrote the clock to the device every step on any mesh with
  open edges. It now writes it only while a stage ramps or the forcing moves, and with the
  CFL sentinel on a step that takes an estimate.
- **Storm track.** `StormTrack` checked the central pressure, the radius of maximum wind and
  Holland's B only when a run reached a sample; it now checks every sample when built.

## Speed

MoltenVK, Apple M1 Pro, `gpu_resident_batch`. `ac6a400` ran from a worktree with the same
environment. These numbers cover efforts 41 and 46 together, since neither is committed.

The radial dam-break (400², 5 repeats, median, two alternating rounds) took 3.048 and
3.092 s on `ac6a400` and 3.114 and 3.016 s now, both with 357 steps. That is no
difference beyond noise.

The second test is a wet 10 km by 1 km channel, 100 000 cells, 600 s simulated, median of
5. The wind runs 15 to 25 m/s with a pressure gradient that steepens over the phase.

| Reconstruction | `ac6a400` | Now, forcing off | Now, forcing on |
|---|---|---|---|
| First order, ms per step, two rounds | 0.587, 0.598 | 0.606, 0.599 | 0.627, 0.610 |
| MUSCL, ms per step, two rounds | 1.022, 1.048 | 1.053, 1.013 | 1.126, 1.150 |

- **Forcing off:** within about 2 % of `ac6a400`, at the level of run-to-run noise. The
  MUSCL gradient's two extra words do not show.
- **Forcing on, first order:** about 2 % more per step.
- **Forcing on, MUSCL:** about 10 % more per step, because the gradient kernel reads each
  neighbour's pressure head and its rate.

The forcing run also takes 1735 steps where the run without it takes 1707, because the wind
moves the water faster.

## Not done

- **Coriolis.** Needed for a shelf or a large bay.
- **A real storm.** No hindcast against gauges yet, for example a NOAA gauge in a past
  hurricane with the surge stage from a coastal model.
- **NVIDIA.** Not run.
