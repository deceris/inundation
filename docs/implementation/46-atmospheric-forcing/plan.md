# 46 — Wind Stress and Air Pressure — Plan

**Status: implemented, see [results.md](results.md).** The storm half of a hurricane
surge. [Effort 41](../41-surge-stage/handoff.md) brings a surge in through a ramped stage at
the downstream boundary. This effort adds the forces that raise the water inside the
domain: wind dragging the surface, and low air pressure lifting it.

## Physics

The momentum equations gain two sources:

```text
d(hu)/dt + ... = - g h d(eta)/dx - (h / rho_w) dp/dx + tau_x / rho_w - friction
```

- **Wind stress** `tau = rho_a Cd |W| W`, with `W` the wind 10 m up. `Cd` is Garratt
  (1977), `(0.75 + 0.067 |W|) 1e-3`, capped at 2.5e-3 where it levels off in hurricane
  winds (Powell, Vickery and Reinhold 2003). `rho_a = 1.15`, `rho_w = 1025` (sea water).
  At steady state in a closed basin the surface slopes at `tau / (rho_w g h)`.
- **Air pressure.** Written as `- g h d(psi)/dx` with the head `psi = (p - p_ref) /
  (rho_w g)`, it has the form of the bed-slope term. Still water under a low settles to
  `eta = const - psi`, about 1 cm per hPa: the inverse barometer.

Coriolis is left out. It matters for surge on a shelf or in a large bay; river-scale
domains rarely need it.

## Design

### Pressure is part of the bed in the hydrostatic reconstruction

A cell-centred pressure gradient is not well balanced: still water at the
inverse-barometer level would drift. The kernels instead reconstruct on `z + psi` (Audusse
2004). The bed steps of an edge already hold `zR - zL` as `dzL - dzR`, so the edge's steps
become `max(+-(dzL - dzR + psiR - psiL), 0)` (`pressure_steps`). The Audusse source term
then carries the pressure gradient, and a surface at `const - psi` gives equal face depths,
so it stays at rest. Boundary edges keep zero steps, so a ghost shares the pressure head of
the cell inside it. A `Stage` is the level in calm air at the reference pressure: its ghost
stands lower by that head, `value + rate t - psi(cL)`, which is the inverse-barometer level
the water at rest inside reaches. A level series that already holds the inverse barometer
must have it taken out first.

With MUSCL the reconstructed level is the water's plus the pressure head. The gradient
kernel limits the gradient of `eta + psi` and stores the gradient of `psi` (unlimited) in
two more words. The face then moves along `bed + psi`, so the level and the head agree at
rest on both sides of every edge.

The CFL kernels apply the same `pressure_steps`, so the bound comes from the face depths
the flux uses.

### Wind stress is a cell source in the update

`hu += dt tau_x / rho_w` in each Heun stage, after the flux divergence and before film drag
and the semi-implicit friction, only where the cell is wet. Water shallower than
`WIND_STRESS_FULL_DEPTH_M` (0.1 m) takes the stress in proportion to its depth: the whole
stress would add `dt tau / h` to a film's velocity every step. The predictor sees the stress
at the start of the step and the corrector at its end.

### The fields ramp within a phase

The surge stage does the same. One buffer holds, per cell, the kinematic stress
`tau / rho_w` in x and y, the pressure head, and their three rates. The kernels evaluate
`value + rate * run_clock()`, the clock the stage ramp uses (binding 17 word 2). A header
word switches it on. A run without forcing binds that one word, so its arithmetic is
unchanged and costs one uniform read.

This keeps the resident backend's steps on the device: the host writes the buffer once
per phase. A Holland vortex evaluated in the shader would avoid per-cell buffers, but it
ties the solver to one parametric model. Per-cell fields take a Holland storm, a
reanalysis grid or a coupled model alike. A moving storm is a run of short phases (for
example ten minutes), which `stage_phases(atmospheres=...)` builds in step with the surge
level.

Bindings: 21 in the host flux kernel, 20 in the host update kernel, and 30 in the resident
flux, gradient and update kernels. MUSCL's buffers move from 30–32 to 31–33.

### Interface

- `WorkflowConfig.atmosphere = True` allocates the forcing (six words per cell).
  `baseline` and `gpu_resident_batch` only (`ATMOSPHERE_BACKENDS`); the barrier backend
  does not keep the clock.
- `SimulationPhase.atmosphere` and `end_atmosphere`: an `Atmosphere(wind_x_ms,
  wind_y_ms, pressure_pa)` with one value or one per cell, in solver order.
- `StormTrack(...).atmosphere(t, x, y)`: Holland (1980) pressure and gradient wind with
  Coriolis, reduced to 10 m (`surface_factor` 0.9), turned 20° inwards, plus the storm's
  motion weighted by Jelesnianski's `r R / (r^2 + R^2)`.
- `stage_phases(..., atmospheres=[...])`: one atmosphere per sample of the level series.

## Tests

- Still water at `3 - psi` over a bumpy bed under a 20 hPa / 3 km gradient stays within
  1e-4 m and 1e-4 m^2/s: first order on both backends, and MUSCL. A control without the
  pressure must drift.
- Level water under the same gradient accelerates at `-g dpsi/dx` (3 %) in the middle of
  the channel before the walls' waves arrive.
- A 20 m/s wind ramped in over 30 min sets a closed 3 km channel up to
  `tau / (rho_w g h)`, within 2 % averaged over two seiche periods, on all three variants.
  Volume is unchanged to 1e-6.
- A Holland storm crossing the channel in ten-minute ramped phases keeps the volume.
- Host-side: drag, stress, head, the vortex's peak, rotation and translation, track
  interpolation, phase ramps and validation.
