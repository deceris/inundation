# Minimum Cell Size — Plan

**Status: not started.** The limits are measured in
[`results.md`](results.md); nothing below is implemented or decided.

## Goal

Make meshes with cells below 1 m usable at projected coordinates, down to about
5–10 cm, and prove it with solver runs.

## Problem

Vertices are cast to `float32` in `inundation/mesh/loader.py` and never
recentred. At Nysa's coordinates (about 380 000 / 290 000) that places them on a
3.1 cm grid, which distorts cell area by more than 1 % RMS below about 1 m.

## Design

Subtract a domain origin from the vertices in float64, before the `float32`
cast. Everything that crosses the boundary between the mesh and the real
coordinates then has to apply the same offset:

- source locations
- output geometry
- any bench or runner code that reads `centroid` or `cell_vertices` directly

## Verification

1. Check the area, edge length and normal errors on a mesh built with the
   origin subtracted.
2. Run the solver below 1 m. Nothing has run at this scale yet, and the smallest
   cell on Nysa is about 1.7 m.
3. Check volume conservation at that scale. Shared vertices should snap
   identically, but no run has tested it.
4. Check bed elevation in `float32` and thin-film handling at small cell sizes.
   Neither was examined here.

The geometry cache version needs a bump if the stored coordinates change.
