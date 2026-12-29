# Benchmark Survey — Plan

**Status: see [results.md](results.md).**

## Why

The solver's validation rests on analytical cases and UK Environment Agency Tests 1 to 6.
Before choosing what to add, we need one picture of what exists, what fails, what is
missing, and which recognised benchmarks are worth adding.

## Scope

Research only; no solver or harness change.

1. Inventory every benchmark in the repo: reference, metric, gate, status
   ([inventory.md](inventory.md)).
2. Read the Environment Agency report SC120002 (Néelz and Pender 2013) test by test and
   map it to the repo ([ea-sc120002.md](ea-sc120002.md)).
3. Read USACE HEC RD-51 (Brunner 2018) the same way ([rd51.md](rd51.md)).
4. Read Shaw et al. (2021), GMD 14, 3577, and survey other citable benchmarks with an
   analytical solution or a published laboratory or field dataset
   ([literature.md](literature.md)).
5. Run the test suite and every benchmark suite on the Mac through MoltenVK and check the
   survey's statements against the fresh numbers ([local-run.md](local-run.md)).

## Out of scope

Adding or tightening any benchmark. That is decided from the results.
