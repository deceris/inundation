image := "deceris-inundation:dev"
in_container := env_var_or_default("IN_CONTAINER", "")
docker_prefix := if in_container == "1" { "" } else { "docker compose exec -T dev" }

# Build the dev image (system deps + venv + kp), frozen lock. Run whenever
# Dockerfile / pyproject.toml / uv.lock / vulkan/patches / build-kp-linux.sh change.
image-build:
    docker build -t {{image}} .

# Start the persistent dev container (docker-compose.yml). Run this once at
# the start of a dev session; all other recipes exec into it via
# docker_prefix instead of spinning up a throwaway container per command.
up:
    docker compose up -d

# Stop the persistent dev container.
down:
    docker compose down

# Regenerate uv.lock from pyproject.toml. Uses the official astral/uv image
# pinned to the newest published 0.11.x with python3.12-bookworm — same
# version as the Dockerfile's install-script pin. Both stay in sync. The
# dev image's own build depends on uv.lock already existing (COPY +
# --frozen), so resolving the lock can't run inside the dev image.
lock:
    docker run --rm -v "$(pwd):/workspace" -w /workspace \
        astral/uv:0.11.29-python3.12-trixie uv lock

lint:
    {{docker_prefix}} uv run ruff check .

format:
    {{docker_prefix}} uv run ruff format .

format-check:
    {{docker_prefix}} uv run ruff format --check .

format-file file:
    {{docker_prefix}} uv run ruff format {{file}}

pyright-lsp:
    {{docker_prefix}} uv run pyright-langserver --stdio

typecheck:
    {{docker_prefix}} uv run pyright

test:
    {{docker_prefix}} uv run pytest

# The tests that need no GPU (marker `gpu`, set in tests/unit/conftest.py).
test-smoke:
    {{docker_prefix}} uv run pytest -m "not gpu"

# Every test except the slow ones (marker `slow`, set at the tests).
test-quick:
    {{docker_prefix}} uv run pytest -m "not slow"

# Lint markdown docs under docs/ + root README.md + AGENTS.md. Config at
# repo root: .pymarkdown (passed via --config; pymarkdown does not auto-
# discover). Archive under docs/archive/** is excluded via --exclude glob
# (frozen historical snapshot; original prose formatting preserved as-is).
mdlint:
    {{docker_prefix}} uv run pymarkdown --config .pymarkdown scan -r \
        -e "docs/archive/**" docs/ README.md AGENTS.md

# Auto-fix markdown issues where mechanical (MD007 ul-indent, MD012 blanks,
# MD013 line-length wraps, MD019/021 hash spacing, MD022/031/032 blank-line
# around headings/fences/lists, MD035 hr-style, MD046 code-block-style, MD047
# trailing-newline, MD048 code-fence-style). Non-fixable rules (MD040 fenced-
# code-language, MD041 first-line-h1, MD024 dup-heading, MD025 single-h1,
# etc.) still need manual touch-up. Always re-run `just mdlint` after.
mdlint-fix:
    {{docker_prefix}} uv run pymarkdown --config .pymarkdown fix -r \
        -e "docs/archive/**" docs/ README.md AGENTS.md

# Full CI gate.
check: lint format-check typecheck mdlint test


benchmark-lake *args:
    {{docker_prefix}} uv run python -m inundation.bench.lake_at_rest {{args}}

# Tier 1 Stoker/Ritter 1-D dam-break benchmark.
benchmark-dambreak *args:
    {{docker_prefix}} uv run python -m inundation.bench.dambreak {{args}}

# Mesh-refinement sweep over the dam-break, radial and EA Test 4 harnesses (effort 19).
benchmark-grid-convergence *args:
    {{docker_prefix}} uv run python -m inundation.bench.grid_convergence {{args}}


# Tier 1 radial dam-break benchmark.
benchmark-radial-dambreak *args:
    {{docker_prefix}} uv run python -m inundation.bench.radial_dambreak {{args}}

# EA Test 2 floodplain-depressions benchmark.
benchmark-depressions *args:
    {{docker_prefix}} uv run python -m inundation.bench.floodplain_depressions {{args}}

# EA Test 1 disconnected-water-body benchmark.
benchmark-water-body *args:
    {{docker_prefix}} uv run python -m inundation.bench.disconnected_water_body {{args}}

# EA Test 5 valley-flooding benchmark.
benchmark-valley *args:
    {{docker_prefix}} uv run python -m inundation.bench.valley_flooding {{args}}

# EA Tests 6A and 6B dam-break-past-a-building benchmark.
benchmark-dambreak-building *args:
    {{docker_prefix}} uv run python -m inundation.bench.dambreak_building {{args}}

# EA Test 3 momentum-obstruction benchmark.
benchmark-obstruction *args:
    {{docker_prefix}} uv run python -m inundation.bench.momentum_obstruction {{args}}

# EA Test 4 flood-propagation benchmark.
benchmark-propagation *args:
    {{docker_prefix}} uv run python -m inundation.bench.flood_propagation {{args}}

# Thacker parabolic bowl: repeated wetting and drying with an exact answer.
benchmark-bowl *args:
    {{docker_prefix}} uv run python -m inundation.bench.parabolic_bowl {{args}}

# Exact solutions: Toro's Riemann tests, Dressler, Thacker's radial paraboloid (effort 67).
benchmark-exact *args:
    {{docker_prefix}} uv run python -m inundation.bench.exact_solutions {{args}}

# Open boundaries: analytical cases and water passed between basins.
benchmark-open-boundary *args:
    {{docker_prefix}} uv run python -m inundation.bench.open_boundary {{args}}

# SWASHES analytic-solution benchmarks (needs the `swashes` extra).
benchmark-swashes *args:
    {{docker_prefix}} uv run python -m inundation.bench.swashes {{args}}

# A Coruña street with its sewer: the drainage network against measured inlets (effort 61).
benchmark-coruna-network *args:
    {{docker_prefix}} uv run python -m inundation.bench.coruna_network {{args}}

# Drainage network stress cases: SWMM QA networks, Kerger, Trajkovic (effort 64; QA data:
# `just benchmark-data swmm-qa`; SWMM itself with `--swmm-python <python with epaswmm>`).
benchmark-network-stress *args:
    {{docker_prefix}} uv run python -m inundation.bench.network_stress {{args}}

# Rain against the kinematic wave: tilted plane and V-catchment (effort 56).
benchmark-rain *args:
    {{docker_prefix}} uv run python -m inundation.bench.rain_runoff {{args}}

# Download, check and unpack a benchmark dataset kept out of git
# (benchmark_assets/_external/manifest.json), e.g. `just benchmark-data ea-test8`; `--all`
# fetches every one, `--list` names them.
benchmark-data *args:
    {{docker_prefix}} uv run python -m inundation.bench.external_data {{args}}

# EA Test 8A urban rain and point-source benchmark (data: `just benchmark-data ea-test8`).
benchmark-urban-rain *args:
    {{docker_prefix}} uv run python -m inundation.bench.urban_rain_source {{args}}

# EA Test 8B surcharging-pipe benchmark (data: `just benchmark-data ea-test8`).
benchmark-urban-surcharge *args:
    {{docker_prefix}} uv run python -m inundation.bench.urban_surcharge {{args}}

# Merewether urban flood, ARR Project 15: 19.7 m³/s through 59 buildings (effort 68;
# data: `just benchmark-data merewether`).
benchmark-merewether *args:
    {{docker_prefix}} uv run python -m inundation.bench.merewether {{args}}

# Malpasset dam break (effort 69; terrain: `just benchmark-data malpasset`).
benchmark-malpasset *args:
    {{docker_prefix}} uv run python -m inundation.bench.malpasset {{args}}

# EA Test 7, Severn at Upton, fully 2D (effort 70; data: `just benchmark-data ea-test7`).
benchmark-river-floodplain *args:
    {{docker_prefix}} uv run python -m inundation.bench.river_floodplain {{args}}

# Cost of the drainage network kernels per step (effort 49); needs a GPU and a mesh.
benchmark-network-cost *args:
    {{docker_prefix}} uv run python -m inundation.bench.network_cost {{args}}

# `just validate --list` shows the tiers, each suite's command and what its last run
# cost; `--tiers smoke,analytical`, `--suites liege` and `--depth full` choose what runs;
# `--render-only` rebuilds validation/report.html from that directory.
# Validation: run suites and unit tests by level and render one HTML report.
validate *args:
    {{docker_prefix}} uv run python -m inundation.bench.report {{args}}

# The older name of `validate`.
benchmark-report *args: (validate args)

shell:
    {{docker_prefix}} bash

# Build the Apptainer SIF for production from the already-built dev image.
apptainer-build:
    apptainer build inundation.sif inundation.def

# Run a command inside the SIF, bind-mounting the repo at /workspace like the
# e.g. `just apptainer-run -- python -m inundation.bench.lake_at_rest`
apptainer-run *args:
    apptainer exec --nv --bind .:/workspace inundation.sif {{args}}