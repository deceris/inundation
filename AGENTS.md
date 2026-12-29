# AGENTS.md

## Dev environment

This repo runs a persistent dev container (Docker Compose) that mirrors the
Apptainer/GPU production environment. All `just` recipes automatically exec
into it via `docker_prefix` in the `justfile` — no per-command container
spin-up, no code copied into the image (bind-mounted at `/workspace`).

Start the container once at the beginning of a session:

```sh
just up
```

Stop it when done:

```sh
just down
```

Inside VS Code's devcontainer (or any environment with `IN_CONTAINER=1`
already set), `just` recipes run natively with no docker exec — the
container detection is automatic.

If `just up` hasn't been run and the `dev` container isn't running, any
`just` recipe that needs it (`lint`, `format`, `typecheck`, `test`, etc.)
will fail with a `docker compose exec` error. That's expected — run `just up`
first.

The image itself (`deceris-inundation:dev`) must be built ahead of time:

```sh
just image-build
```

## Verification commands

Run before considering any change complete:

```python
just lint          # ruff check
just format        # ruff format (whole repo)
just format-check  # ruff format --check (CI-style, no writes)
just typecheck      # pyright, strict mode
just mdlint         # pymarkdownlnt over docs/ + root README.md + AGENTS.md
just test           # pytest, every test (the GPU ones skip without a device)
just check          # all of the above, in order
```

Test and validation levels, cheapest first:

```sh
just test-smoke                        # pytest -m "not gpu": about a minute, no device
just test-quick                        # pytest -m "not slow": about 4 min with a GPU
just test                              # every unit test; about 14 min with a GPU
just validate --list                   # tiers, suites, commands, cost of the last runs
just validate --tiers smoke,analytical # run chosen tiers, then render the report
just validate --suites liege           # refresh one suite, keep the others
just validate --depth full             # repeats, warmup, all cases
just validate --list --until 07:00     # the plan and its estimated end; runs nothing
just validate --until 07:00            # start nothing that would pass 07:00, stop then
just validate --render-only            # rebuild validation/report.html, run nothing
just validate --cpu-jobs 0             # one run after another; by default a suite that
                                       # needs no GPU runs beside the GPU suites
```

Which unit-test level when: `just test-quick` after each change to solver code,
`just test-smoke` after a change that does not touch the solver, and the full `just test`
before work is called done.

Tiers are `analytical`, `synthetic`, `lab`, `field`, plus the pytest levels `smoke` and
`unit`; with no selection `just validate` runs `smoke` and the four tiers at `standard`
depth (one run per case). Plots and animations are made at both depths; `--no-gif` leaves
the animations out. A GPU run that ends on the device stall is recorded `STALLED` and
tried again at the end (`--stall-retries`, `--stall-pause`). Tests that use
`requires_vulkan` get the `gpu`
marker in `tests/unit/conftest.py`; do not mark them by hand. A test that takes 2 s or
more gets `@pytest.mark.slow` with its measured time in a comment; a single slow case of a
parametrized test gets `pytest.param(..., marks=pytest.mark.slow)`, or `slow_cases` of
`tests/unit/_fixtures.py` when its parameter list is shared. Details:
[`docs/implementation/71-test-levels/`](docs/implementation/71-test-levels/results.md).

### Datasets in a worktree

The downloaded benchmark datasets live in `benchmark_assets/_external/<dataset>/` of the
main checkout and are ignored by git, so a new worktree has none of them. In a fresh
clone, `just benchmark-data --all` downloads them (about 70 MB); tests and benchmarks
never download. `just validate` stops before any run when a selected suite's dataset is
missing and prints the command that fetches it. With `--allow-missing-data` it runs
anyway: suites are skipped, or `dambreak_building`, `network_stress` and
`river_floodplain` run thinner and still pass (the report flags them `without
<dataset>`). Unit tests that need a dataset skip. Link the datasets before running `just validate` or the data tests in a
worktree:

```sh
for d in /path/to/main/checkout/benchmark_assets/_external/*/; do
    ln -s "${d%/}" benchmark_assets/_external/
done
```

opencode is configured to auto-run `just format-file <file>` (ruff) after
edits, and to use `just pyright-lsp` for live pyright diagnostics — both exec
into the same persistent `dev` container.

## Shared modules

Cross-module constants + helpers in `tuning.py`. Benchmark
fingerprint + invariant/compare/deterministic/plot helpers in
`bench/common.py`. **Import from these; do not redefine locally.**

## Documentation

The docs are ordinary markdown — read and grep `docs/` directly. There is no
search index or doc tooling in this repo.

`docs/` tiers — each answers a different question:

| Tier | Answers | Update when |
|---|---|---|
| `architecture/` | What is this + why is it designed this way | Design changes (rare) |
| `planning/roadmap.md` | What's next, in what order | Priorities shift, phase starts/completes |
| `planning/decisions.md` | What was decided + why (append-only) | A tradeoff gets settled |
| `implementation/NN-*/` | How a specific effort was built + what it measured | Every new engineering effort/experiment |
| `implementation/benchmark.md` | Ledger: one row per effort, current status | Every time an `NN-*/results.md` changes |
| `reference/` | Third-party build/setup notes | Rare |
| `archive/` | Frozen originals, do not edit | Never (except full re-rework) |

Rules:

- New engineering effort → new `implementation/NN-<slug>/` folder, next
  sequential number, `plan.md` + `results.md` (stub `not started` if work
  hasn't begun). Add a row to `implementation/benchmark.md` and to
  `docs/index.md`'s folder table.
- Decision made (tradeoff resolved, default flipped, path rejected) →
  append to `planning/decisions.md`, link the `implementation/` evidence.
  Never rewrite past entries — it's a log.
- Priorities change → edit `planning/roadmap.md` only.
- `architecture/*.md` = current design/requirements only — no embedded
  status prose or result tables. Link to `decisions.md` / `implementation/`
  instead.
- New top-level `docs/` folder → register in `docs/index.md`'s tree table.
- Run `just mdlint` after any docs edit.
