# MUSCL and the Open-Boundary Gates — Plan

## Why

With MUSCL the open-boundary suite fails two gates
([`55-benchmark-survey/local-run.md`](../55-benchmark-survey/local-run.md) §3.3,
[`rerun-bffcf5f.md`](../55-benchmark-survey/rerun-bffcf5f.md)):

| Gate | MUSCL | Threshold |
| --- | ---: | ---: |
| Uniform flow, observed order from 200 to 400 cells | 0.775 | ≥ 0.9 |
| Stoker, free outflow, reflection as a share of the jump | 5.88 % | < 5 % |

Two first-order gates pass with thin margins: the Thacker bowl's mean depth L1,
17.27 % against 18 %, and the M2 backwater profile, 1.323 % against 1.5 %.

The survey reached MUSCL only through a throwaway copy with the default flipped;
`open_boundary.py` had no switch.

## Questions

1. Where is the order lost in the uniform case: the ghost cell's reconstruction,
   the limiter, something else in the scheme, or the measure?
2. Is the Stoker reflection generic to a second-order scheme with a zero-gradient
   ghost, or particular to this implementation?
3. For the bowl and M2: where was the gate value taken from, and what sets the error?
4. For each, what would a fix be, and where?

## Method

As effort 59 did for the Ritter front:

- **Reproduce** on the GPU with `open_boundary.py --reconstructions muscl`. That
  switch is added to the harness (case names `<case>-muscl`, as in the EA harnesses).
- **A float64 CPU mirror** of the resident kernels in 1D: HLLC on Audusse
  hydrostatic reconstruction, the Audusse-Bristeau bed term, Green-Gauss gradients
  in which a boundary edge counts as no difference, Barth-Jespersen over every face,
  MUSCL faces on interior edges only, the open-edge ghosts, the update's
  semi-implicit Manning friction and film drag, and Heun. If the mirror matches the
  GPU to the quoted digits, float32 is ruled out, and switches in the mirror can then
  isolate each part.
- **An independent textbook code** (Toro 2001: MUSCL-HLL, two ghost cells,
  transmissive or linearly extrapolated) for the Stoker case, with several limiters.
- **Bowl:** the GPU at nx 100, 200 and 400, depth L1 split by snapshot and between
  the shoreline band and the interior, and the tilt amplitude over time.

Throwaway scripts live in the worktree's `.tmp/obm63/` and logs in `.tmp/logs/obm-*`.

## Constraints

- No change to the solver's kernels or numerics. A fix that needs one is written up
  as a proposal with evidence and goes to "Deferred" in
  [`55-benchmark-survey/decisions-for-review.md`](../55-benchmark-survey/decisions-for-review.md).
- Harness corrections (a wrong measure, a stale comment) are applied.
- No gate is loosened to make MUSCL pass.
