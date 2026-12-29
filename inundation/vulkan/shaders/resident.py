"""Kernels for the GPU-resident strategy: integer clock and in-step CFL.

The resident loop records many steps into one command buffer, so each step must
pick its own dt on device. Binding 17 holds two dt words, read as raw bits:

- ``dt_buf_u[0]``: this step's dt as float bits, written by ``step_control``.
  Zero means the step is a no-op (the window's stop time was reached), and
  every kernel here returns immediately.
- ``dt_buf_u[1]``: the CFL-limited dt for the next step, reduced by
  ``atomicMin`` over cells in the corrector update. Positive floats order like
  their bit patterns, so the integer minimum is the float minimum.
- ``dt_buf_u[2]``: seconds from the run's start (``ctrl.origin_ticks``) to the
  start of this step, as float bits, written by ``step_control``. Open ghosts
  read it as their clock (``run_clock``), so a stage can ramp within a phase.

Simulated time is a uint64 tick count (2^-20 s) in the control block that
``step_control`` owns. dt is always a whole number of ticks no larger than
2^24, so ``float(ticks) * 2^-20`` is exact and the clock advances by exactly
the dt the physics used.

Push-constant structs of the flux and update kernels match the host-driven
ones field for field, so ``_pc_flux`` and ``_pc_update`` drive both.

Active set: cells are grouped in blocks of 256 (one cell workgroup, ``i >> 8``)
with two flag words each in binding 20: ``wet`` (a cell is wet or still has
momentum) and ``active`` (``wet`` dilated over each block's two-ring of
neighbouring blocks, bindings 22-23). One step changes nothing outside two cell
rings of its initially wet cells, so the flux and update kernels skip every
block that is not ``active``. Edges are sorted by the block of their left cell
and binding 21 holds each edge workgroup's first and last block. See
``docs/implementation/22-active-set/plan.md`` for the argument.

Open boundaries: ``ecR[e] == -1`` is a wall and ``ecR[e] == -2 - k`` is open edge
``k``, whose condition is in binding 19 of the kernels that build its ghost state.
An open edge always writes its gather words, so an update can read it without
repeating the flux's dry test. ``TALLY_RESIDENT_GLSL`` measures the volume through
each stretch. See ``docs/implementation/29-open-boundaries/plan.md``.

Accumulation: the ``*_GATHER_GLSL`` kernels replace the float ``atomicAdd`` of
fluxes and CFL terms with per-edge writes and a fixed-order per-cell sum, so
repeated runs are bit-identical. The remaining atomics (``atomicMin`` for dt,
block flag stores) do not depend on order.
"""

from ...tuning import LINK_ORIFICE_CH, LINK_WEIR_CB, NETWORK_INLET_ORIFICE, NETWORK_INLET_WEIR
from .flux import (
    ATMOSPHERE_GLSL,
    ATMOSPHERE_UPDATE_GLSL,
    EFT_GLSL,
    FILM_DRAG_FN_GLSL,
    FILM_DRAG_GLSL,
    HLLC_GLSL,
    OPEN_BINDINGS,
    OPEN_FLUX_MASS_GLSL,
    OPEN_GHOST_GLSL,
    atmosphere_binding,
)

# Clock of the open ghosts (see RUN_CLOCK_HOST_GLSL in flux.py): the step's
# start from binding 17 word 2, plus dt in the corrector, or plus dt/2 in Hancock's
# one flux stage (stage 2), whose predictor state lives at mid-step.
_RUN_CLOCK_GLSL = """\
float run_clock() {
    float steps = (pc.stage > 1.5) ? 0.5 : pc.stage;
    return uintBitsToFloat(dt_buf_u[2]) + steps * uintBitsToFloat(dt_buf_u[0]);
}
"""
_RUN_CLOCK_CFL_GLSL = """\
float run_clock() { return uintBitsToFloat(dt_buf_u[2]); }
"""

# Bindings 0-18 shared by every resident kernel. dt is declared as uint words.
_BINDINGS = """\
layout(set=0, binding=0)  buffer H      { float h[];      };
layout(set=0, binding=1)  buffer HU     { float hu[];     };
layout(set=0, binding=2)  buffer HV     { float hv[];     };
layout(set=0, binding=3)  buffer EDZ    { float edz[];    };
layout(set=0, binding=4)  buffer AREA   { float area[];   };
layout(set=0, binding=5)  buffer ELEN   { float elen[];   };
layout(set=0, binding=6)  buffer ENX    { float enx[];    };
layout(set=0, binding=7)  buffer ENY    { float eny[];    };
layout(set=0, binding=8)  buffer ECL    { int   ecL[];    };
layout(set=0, binding=9)  buffer ECR    { int   ecR[];    };
layout(set=0, binding=10) buffer DH     { float dh[];     };
layout(set=0, binding=11) buffer DHU    { float dhu[];    };
layout(set=0, binding=12) buffer DHV    { float dhv[];    };
layout(set=0, binding=13) buffer H1     { float h1[];     };
layout(set=0, binding=14) buffer HU1    { float hu1[];    };
layout(set=0, binding=15) buffer HV1    { float hv1[];    };
layout(set=0, binding=16) buffer NMANN  { float n_mann[]; };
layout(set=0, binding=17) buffer DTBUF  { uint  dt_buf_u[]; };
layout(set=0, binding=18) buffer CFLSC  { float cfl_scratch[]; };
"""

# Wind and air pressure (ATMOSPHERE_GLSL): after the compensated depth in the
# flux and gradient kernels' tensor lists, after the long cells in the update's.
_ATMOSPHERE_BINDING = atmosphere_binding(30)
_ATMOSPHERE_BINDING_UPDATE = atmosphere_binding(34)

# Active-set bindings; binding 19 stays per-kernel (clamp mass, source list,
# open-edge conditions). BLK_FORCED is set by the host for a block an open edge
# can wet from outside: it counts as wet however dry the block is.
_ACTIVE_BINDINGS = """\
layout(set=0, binding=20) buffer BLKF   { uint blk[];    };
layout(set=0, binding=21) buffer ERANGE { uint erange[]; };
layout(set=0, binding=22) buffer BPTR   { uint bptr[];   };
layout(set=0, binding=23) buffer BIDX   { uint bidx[];   };

const uint BLK_WORDS = 3u;
const uint BLK_WET = 0u;
const uint BLK_ACTIVE = 1u;
const uint BLK_FORCED = 2u;

bool block_active(uint b) { return blk[BLK_WORDS * b + BLK_ACTIVE] != 0u; }
uint block_of(uint cell) { return cell >> 8; }
"""

# Deterministic accumulation (``deterministic`` on the solver): the flux kernel
# writes each edge's contributions to binding 24 instead of adding them into
# its cells, and the update kernel sums each cell's edges in the fixed order of
# the per-cell CSR (bindings 25-26). Binding 27 marks the cells that have a
# live edge this stage, so idle cells skip the sum. See
# ``docs/implementation/23-deterministic-accumulation/plan.md``.
_GATHER_BINDINGS = """\
layout(set=0, binding=24) buffer EFLUX  { float ef[];      };
layout(set=0, binding=25) buffer CPTR   { uint  cptr[];    };
layout(set=0, binding=26) buffer CIDX   { uint  cidx[];    };
layout(set=0, binding=27) buffer TOUCH  { uint  touched[]; };

// Per-edge words: mass flux; left momentum x, y; right momentum x, y (they
// differ by the hydrostatic correction); corrector CFL wave-speed term.
const uint EF_WORDS = 6u;
const uint EF_CFL = 5u;
"""

_FLUX_GHOST_ATOMIC = """\
    if (cR < 0) {
        hR  = hL;
        huR = huL - 2.0 * (huL * nx_ + hvL * ny_) * nx_;
        hvR = hvL - 2.0 * (huL * nx_ + hvL * ny_) * ny_;
    } else {
        load_state(cR, hR, huR, hvR);
    }

    // Fully dry edges carry no flux and, below dry_tol, no CFL constraint that
    // could bind: a cell whose edges are all dry gets no dt estimate at all.
    // The gather update applies the same test and skips them.
    if (hL < pc.dry_tol && hR < pc.dry_tol) return;
"""


def _flux_ghost_gather(clear_if: str) -> str:
    """The ghost state; a dry edge returns, clearing its binding-24 words where ``clear_if``."""
    return _FLUX_GHOST_GATHER.replace("CLEAR_IF", clear_if)


_FLUX_GHOST_GATHER = """\
    if (cR == -1) {
        hR  = hL;
        huR = huL - 2.0 * (huL * nx_ + hvL * ny_) * nx_;
        hvR = hvL - 2.0 * (huL * nx_ + hvL * ny_) * ny_;
    } else if (cR < 0) {
        open_ghost(cL, cR, hL, huL, hvL, nx_, ny_, hR, huR, hvR);
    } else {
        load_state(cR, hR, huR, hvR);
    }

    // Fully dry edges carry no flux and, below dry_tol, no CFL constraint that
    // could bind: a cell whose edges are all dry gets no dt estimate at all.
    // The gather update applies the same test and skips them, except on an
    // open edge, which clears its words here instead.
    if (hL < pc.dry_tol && hR < pc.dry_tol && !open_forced(cR)) {
        if (CLEAR_IF) {
            for (uint w = 0u; w < EF_WORDS; ++w) { ef[EF_WORDS * eid + w] = 0.0; }
        }
        return;
    }
"""

_FLUX_MASS_ATOMIC = """\
    // A wall passes no mass (see FLUX_GLSL).
    if (cR < 0) { Fh = 0.0; }
"""

_FLUX_ACCUM_ATOMIC = """\
    atomicAdd(dh[cL],   Fh  * len);
    atomicAdd(dhu[cL],  Fhu * len + SL_g * nx_ * len);
    atomicAdd(dhv[cL],  Fhv * len + SL_g * ny_ * len);

    if (cR >= 0) {
        atomicAdd(dh[cR],  -Fh  * len);
        atomicAdd(dhu[cR], -Fhu * len - SR_g * nx_ * len);
        atomicAdd(dhv[cR], -Fhv * len - SR_g * ny_ * len);
    }
"""

_FLUX_ACCUM_GATHER = """\
    // Every writer stores the same value, so the race on a shared cell is benign.
    touched[cL] = 1u;
    if (cR >= 0) { touched[cR] = 1u; }
    uint o = EF_WORDS * eid;
    ef[o]      = Fh  * len;
    ef[o + 1u] = Fhu * len + SL_g * nx_ * len;
    ef[o + 2u] = Fhv * len + SL_g * ny_ * len;
    ef[o + 3u] = Fhu * len + SR_g * nx_ * len;
    ef[o + 4u] = Fhv * len + SR_g * ny_ * len;
"""

# Corrector only: the next step's CFL bound, from the wave speeds this stage's flux assumed.
_FLUX_CFL_ATOMIC = """\
    if (pc.stage > 0.5) {
        float contrib = Smax * len;
        atomicAdd(cfl_scratch[cL], contrib);
        if (cR >= 0) { atomicAdd(cfl_scratch[cR], contrib); }
    }
"""

# Written in both stages though only the corrector's is read: a record written whole
# costs the flux a quarter less than one with a word left out
# (docs/implementation/43-update-pass-profile/results.md).
_FLUX_CFL_GATHER = """\
    ef[o + EF_CFL] = Smax * len;
"""


# Linear reconstruction (``muscl`` on the solver), see
# ``docs/implementation/34-muscl/plan.md``. Binding 31 holds each cell's limited
# gradients of level, x velocity and y velocity for this stage, then the gradient of
# its pressure head (zero without forcing), 32 the offset from each side's centroid to
# the edge midpoint, 33 each cell's bed gradient, which never changes. The level is
# the water's plus the pressure head, so still water under a low has none.
# Below MUSCL_DEPTHS dry tolerances a cell has no gradient, so fronts stay first order.
def _muscl_bindings(first: int) -> str:
    """The three MUSCL buffers from binding ``first`` on (31 in the flux and gradient)."""
    return (
        f"""\
layout(set=0, binding={first}) buffer GRAD   {{ float grad[];  }};
layout(set=0, binding={first + 1}) buffer EOFF   {{ float eoff[];  }};
layout(set=0, binding={first + 2}) buffer GBED   {{ float gbed[];  }};
"""
        + _MUSCL_CONSTANTS
    )


_MUSCL_CONSTANTS = """\

const uint GRAD_WORDS = 8u;
const float MUSCL_DEPTHS = 10.0;
const float MUSCL_FACE_CHANGE = 0.25;
"""

# Moves one side's state from the centroid to the edge midpoint, and returns how far the
# bed, raised by the pressure head, rose on the way. A face far from the cell's depth keeps the cell's own state: on a
# steep bed it could ask a shallow cell for more than it holds, which the clamp would then
# create. The level stays consistent across the edge either way, so a lake stays at rest.
_MUSCL_FACE_GLSL = """\
float muscl_face(int c, float rx, float ry, inout float h_, inout float hu_, inout float hv_) {
    if (h_ < MUSCL_DEPTHS * pc.dry_tol) return 0.0;
    uint o = GRAD_WORDS * uint(c);
    float rise = (gbed[2u * uint(c)] + grad[o + 6u]) * rx + (gbed[2u * uint(c) + 1u] + grad[o + 7u]) * ry;
    float face = h_ + grad[o] * rx + grad[o + 1u] * ry - rise;
    if (abs(face - h_) > MUSCL_FACE_CHANGE * h_) return 0.0;
    float u_ = safe_vel(h_, hu_) + grad[o + 2u] * rx + grad[o + 3u] * ry;
    float v_ = safe_vel(h_, hv_) + grad[o + 4u] * rx + grad[o + 5u] * ry;
    h_ = face;
    hu_ = face * u_;
    hv_ = face * v_;
    return rise;
}
"""

# The kernels work from the steps, so the bed difference across the edge comes from them.
_FLUX_MUSCL_GATHER = """\
    float hLc = hL, hRc = hR, riseL = 0.0, riseR = 0.0;
    if (cR >= 0) {
        riseL = muscl_face(cL, eoff[4u * eid], eoff[4u * eid + 1u], hL, huL, hvL);
        riseR = muscl_face(cR, eoff[4u * eid + 2u], eoff[4u * eid + 3u], hR, huR, hvR);
        float across = dzL - dzR + riseR - riseL;
        dzL = max(across, 0.0);
        dzR = max(-across, 0.0);
    }
"""

_FLUX_BED_PLAIN = """\
    float SL_g = 0.5 * pc.g * (hL * hL - hLs * hLs);
    float SR_g = 0.5 * pc.g * (hR * hR - hRs * hRs);
"""

# Audusse-Bristeau: the interface term from the face depth, plus the bed slope in the cell.
_FLUX_BED_MUSCL = """\
    float SL_g = 0.5 * pc.g * (hL * hL - hLs * hLs + (hLc + hL) * riseL);
    float SR_g = 0.5 * pc.g * (hR * hR - hRs * hRs + (hRc + hR) * riseR);
"""


# The corrector reads the predictor state, except in an inactive block: its
# predictor state was not computed this step and is stale, and the full step
# would have left it equal to the start-of-step state.
_LOAD_STATE_TEMPLATE = """\
bool use_predictor(int c) {
    return pc.stage > 0.5 && (ACTIVE);
}

void load_state(int c, out float h_, out float hu_, out float hv_) {
    if (use_predictor(c)) {
        h_  = h1[c];
        hu_ = hu1[c];
        hv_ = hv1[c];
    } else {
        h_  = h[c];
        hu_ = hu[c];
        hv_ = hv[c];
    }
}

"""

_LOAD_STATE_GLSL = _LOAD_STATE_TEMPLATE.replace("ACTIVE", "block_active(block_of(uint(c)))")
# Where the workgroup runs one active block, a cell in it skips the flag read.
_LOAD_STATE_OWN_GLSL = _LOAD_STATE_TEMPLATE.replace(
    "ACTIVE", "block_of(uint(c)) == gl_WorkGroupID.x || block_active(block_of(uint(c)))"
)


def _flux_resident(gather: bool, muscl: bool = False) -> str:
    return (
        "#version 450\n"
        + ("" if gather else "#extension GL_EXT_shader_atomic_float : require\n")
        + "\nlayout(local_size_x = 256) in;\n\n"
        + _BINDINGS
        + _ACTIVE_BINDINGS
        + (_GATHER_BINDINGS + OPEN_BINDINGS if gather else "")
        + _ATMOSPHERE_BINDING
        + (_muscl_bindings(31) if muscl else "")
        + """
layout(push_constant) uniform PC {
    uint  num_edges;
    float dt_unused;
    float g;
    float dry_tol;
    float cfl_number;
    float stage;
} pc;

"""
        + HLLC_GLSL
        + _RUN_CLOCK_GLSL
        + ATMOSPHERE_GLSL
        + (OPEN_GHOST_GLSL if gather else "")
        + (_MUSCL_FACE_GLSL if muscl else "")
        + _LOAD_STATE_GLSL
        + """\
void main() {
    uint eid = gl_GlobalInvocationID.x;
    if (eid >= pc.num_edges) return;
    if (dt_buf_u[0] == 0u) return;

    // Skip the workgroup unless one of its left-cell blocks is active.
    uint wg = gl_WorkGroupID.x;
    bool live = false;
    for (uint b = erange[2u * wg]; b <= erange[2u * wg + 1u]; ++b) {
        if (block_active(b)) { live = true; break; }
    }
    if (!live) return;

"""
        + _flux_edge(
            gather,
            muscl,
            (_FLUX_ACCUM_GATHER if gather else _FLUX_ACCUM_ATOMIC)
            + "\n"
            + (_FLUX_CFL_GATHER if gather else _FLUX_CFL_ATOMIC),
        )
        + """\
}

"""
    )


# _EDGE_LOADS_PACKED reads one record of mesh/blocks.py's fused_edge_records (binding 41).
_EDGE_LOADS = """\
    int  cL   = ecL[eid];
    int  cR   = ecR[eid];
    float nx_ = enx[eid];
    float ny_ = eny[eid];
    float len = elen[eid];
"""
_EDGE_LOADS_PACKED = """\
    uint go = GEO_WORDS * (blk_e0 + blk_x0 + slot);
    float nx_ = geo[go];
    float ny_ = geo[go + 1u];
    float len = geo[go + 2u];
    float dz_ = geo[go + 3u];
    int  cL   = floatBitsToInt(geo[go + 4u]);
    int  cR;
    if (GEO_WORDS == 5u) {
        int c_in  = int((gl_WorkGroupID.x << 8) + (uint(cL) >> 24));
        int c_out = (cL << 8) >> 8;
        cL = slot < blk_own ? c_in : c_out;
        cR = slot < blk_own ? c_out : c_in;
    } else {
        cR = floatBitsToInt(geo[go + 5u]);
    }
"""
_STEP_LOADS = """\
    float dzL = edz[2u * eid];
    float dzR = edz[2u * eid + 1u];
"""
_STEP_LOADS_PACKED = """\
    float dzL = dz_ > 0.0 ? dz_ : 0.0;
    float dzR = dz_ < 0.0 ? -dz_ : 0.0;
"""


# Depth-averaged eddy viscosity (WorkflowConfig.eddy_alpha), nu_t = alpha u* h with the
# friction velocity of Manning's law, u* = sqrt(g) n |u| / h^(1/6) (Elder's formula, as in
# Dewals et al. 2023). The momentum flux -nu_t h du/d joins the face flux of two wet
# cells; walls stay free-slip. d is the distance between the centres, the mean area over
# the edge length: exact on a grid of rectangles, an estimate elsewhere. Every wave speed
# a CFL bound reads carries 2 nu/d, which keeps the explicit diffusion stable. with_eddy
# inserts all of it, so without viscosity the sources are untouched.
_EDDY_FN_GLSL = """\
// nu_t / d between two cells [m/s]; zero unless both are wet beyond a film.
float eddy_rate(int cL, int cR, float hL, float huL, float hvL,
                float hR, float huR, float hvR, float len) {
    if (cR < 0 || min(hL, hR) <= FILM_DEPTHS * pc.dry_tol) return 0.0;
    float nuL = n_mann[cL] * length(vec2(huL, hvL) / hL) * pow(hL, 5.0 / 6.0);
    float nuR = n_mann[cR] * length(vec2(huR, hvR) / hR) * pow(hR, 5.0 / 6.0);
    return EDDY_ALPHA * sqrt(pc.g) * (nuL + nuR) * len / (area[cL] + area[cR]);
}

"""
# In HLLC_GLSL, after the film constant and before every function that takes a flux.
_EDDY_FN_ANCHOR = "// Wave-speed bounds of the HLLC solver."
EDDY_FLUX_ANCHOR = """\
    float Fhv = Fhn * ny_ + Fht * nx_;

    // Audusse"""
_EDDY_FLUX_GLSL = """\
    float Fhv = Fhn * ny_ + Fht * nx_;

    float nu_d = eddy_rate(cL, cR, hL, huL, hvL, hR, huR, hvR, len);
    if (nu_d > 0.0) {
        float k_ = nu_d * min(hLs, hRs);
        Fhu -= k_ * (huR / hR - huL / hL);
        Fhv -= k_ * (hvR / hR - hvL / hL);
        Smax += 2.0 * nu_d;
    }

    // Audusse"""
EDDY_CFL_ANCHOR = "dzR, nx_, ny_) * elen[eid];\n"
_EDDY_CFL_GLSL = (
    EDDY_CFL_ANCHOR
    + """\
        contrib += 2.0 * eddy_rate(cL, cR, hL, huL, hvL, hR, huR, hvR, elen[eid]) * elen[eid];
"""
)


def with_eddy(glsl_src: str, alpha: float) -> str:
    """``glsl_src`` with the eddy viscosity of coefficient ``alpha`` at its faces.

    A source that computes no face flux and no CFL bound of one comes back as it is.
    """
    if alpha == 0.0 or not (EDDY_FLUX_ANCHOR in glsl_src or EDDY_CFL_ANCHOR in glsl_src):
        return glsl_src
    function = _EDDY_FN_GLSL.replace("EDDY_ALPHA", f"{alpha:.9f}")
    return (
        glsl_src.replace(EDDY_FLUX_ANCHOR, _EDDY_FLUX_GLSL)
        .replace(EDDY_CFL_ANCHOR, _EDDY_CFL_GLSL)
        .replace(_EDDY_FN_ANCHOR, function + _EDDY_FN_ANCHOR)
    )


def _flux_edge(
    gather: bool, muscl: bool, store: str, clear_if: str = "cR < -1", packed: bool = False
) -> str:
    """The flux of edge ``eid`` from its states; ``store`` writes it and its CFL term.

    A dry edge returns before ``store``; on the gather path it zeroes its binding-24
    words first where ``clear_if`` holds (an open edge, which the update reads anyway).
    """
    return (
        (_EDGE_LOADS_PACKED if packed else _EDGE_LOADS)
        + """
    float hL, huL, hvL;
    load_state(cL, hL, huL, hvL);

    float hR, huR, hvR;
"""
        + (_flux_ghost_gather(clear_if) if gather else _FLUX_GHOST_ATOMIC)
        + "\n"
        + (_STEP_LOADS_PACKED if packed else _STEP_LOADS)
        + (_FLUX_MUSCL_GATHER if muscl else "")
        + """
    pressure_steps(cL, cR, dzL, dzR);

    float hLs, hqnL, hqtL, hRs, hqnR, hqtR;
    face_states(hL, huL, hvL, dzL, hR, huR, hvR, dzR, nx_, ny_,
                hLs, hqnL, hqtL, hRs, hqnR, hqtR);

    float Fh, Fhn, Fht, Smax;
    hllc(hLs, hqnL, hqtL, hRs, hqnR, hqtR, Fh, Fhn, Fht, Smax);
"""
        + (OPEN_FLUX_MASS_GLSL if gather else _FLUX_MASS_ATOMIC)
        + """
    float Fhu = Fhn * nx_ - Fht * ny_;
    float Fhv = Fhn * ny_ + Fht * nx_;

    // Audusse (2004) hydrostatic-reconstruction source term — see FLUX_GLSL
    // for the derivation. Identical to the other flux variants.
"""
        + (_FLUX_BED_MUSCL if muscl else _FLUX_BED_PLAIN)
        + """
"""
        + store
    )


FLUX_RESIDENT_GLSL = _flux_resident(gather=False)
FLUX_RESIDENT_GATHER_GLSL = _flux_resident(gather=True)
FLUX_RESIDENT_MUSCL_GLSL = _flux_resident(gather=True, muscl=True)

# Green-Gauss gradients from differences to the neighbours, in the cell's fixed edge
# order. Walls and open edges count as no difference, and a wet cell beside a dry one
# has no gradient. Barth-Jespersen then scales each gradient so that no edge midpoint
# goes beyond the cell and its neighbours.
GRADIENT_RESIDENT_GLSL = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + _GATHER_BINDINGS
    + _ATMOSPHERE_BINDING
    + _muscl_bindings(31)
    + """\
// Two vec4 words per row entry (gradient_rows): (neighbour, signed half length, own
// step, neighbour's step), (normal, offset to the edge midpoint). Read by entry, so a
// row's loads do not wait on the edge index.
layout(set=0, binding=34) buffer GROW   { vec4 grow[]; };

layout(push_constant) uniform PC {
    uint  num_cells;
    float dt_unused;
    float g;
    float dry_tol;
    float cfl_number;
    float stage;
} pc;

"""
    + HLLC_GLSL
    + _RUN_CLOCK_GLSL
    + ATMOSPHERE_GLSL
    + """\
void load_state(uint c, out float h_, out float hu_, out float hv_) {
    if (pc.stage > 0.5 && block_active(block_of(c))) {
        h_ = h1[c]; hu_ = hu1[c]; hv_ = hv1[c];
    } else {
        h_ = h[c]; hu_ = hu[c]; hv_ = hv[c];
    }
}

float limited(float slope, float low, float high) {
    if (slope > 0.0) { return min(1.0, high / slope); }
    if (slope < 0.0) { return min(1.0, low / slope); }
    return 1.0;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_cells) return;
    if (dt_buf_u[0] == 0u) return;
    if (!block_active(block_of(i))) return;

    uint o = GRAD_WORDS * i;
    float wet = MUSCL_DEPTHS * pc.dry_tol;
    float hi, hui, hvi;
    load_state(i, hi, hui, hvi);
    bool usable = hi >= wet;

    vec2 ge = vec2(0.0), gu = vec2(0.0), gv = vec2(0.0), gp = vec2(0.0);
    float psi = pressure_head(int(i));
    vec3 low = vec3(0.0), high = vec3(0.0);
    float ui = safe_vel(hi, hui), vi = safe_vel(hi, hvi);
    uint kend = cptr[i + 1u];
    for (uint k = cptr[i]; usable && k < kend; ++k) {
        vec4 row = grow[2u * k];
        int nb = floatBitsToInt(row.x);
        if (nb < 0) continue;
        float hn, hun, hvn;
        load_state(uint(nb), hn, hun, hvn);
        if (hn < wet) { usable = false; break; }
        // Where either side's water stays below the face, the two levels are not
        // connected (a film on a bank above a pond): the face is a wall. Counting
        // it tilted a still pond's level by the bank's height and drove a jet.
        if (hi - row.z < wet || hn - row.w < wet) continue;
        float rise = row.z - row.w;
        float push = pressure_head(nb) - psi;
        vec3 diff = vec3(hn - hi + rise + push, safe_vel(hn, hun) - ui, safe_vel(hn, hvn) - vi);
        low = min(low, diff);
        high = max(high, diff);
        vec2 n = row.y * grow[2u * k + 1u].xy;
        ge += diff.x * n;
        gu += diff.y * n;
        gv += diff.z * n;
        gp += push * n;
    }
    if (!usable) {
        for (uint w = 0u; w < GRAD_WORDS; ++w) { grad[o + w] = 0.0; }
        return;
    }
    ge /= area[i];
    gu /= area[i];
    gv /= area[i];
    gp /= area[i];
    float pe = 1.0, pu = 1.0, pv = 1.0;
    for (uint k = cptr[i]; k < kend; ++k) {
        vec2 r = grow[2u * k + 1u].zw;
        pe = min(pe, limited(dot(ge, r), low.x, high.x));
        pu = min(pu, limited(dot(gu, r), low.y, high.y));
        pv = min(pv, limited(dot(gv, r), low.z, high.z));
    }
    grad[o]      = pe * ge.x;
    grad[o + 1u] = pe * ge.y;
    grad[o + 2u] = pu * gu.x;
    grad[o + 3u] = pu * gu.y;
    grad[o + 4u] = pv * gv.x;
    grad[o + 5u] = pv * gv.y;
    // Unlimited: a face takes its pressure head from it and the level from the
    // limited gradient above, and both sides agree on their sum at rest.
    grad[o + 6u] = gp.x;
    grad[o + 7u] = gp.y;
}
"""
)


# MUSCL-Hancock (``hancock``): one flux stage per step. After its gradient each cell moves
# its own state half a step with the gradients (the predictor words h1, hu1, hv1), and the
# fused kernel's stage 2 takes the fluxes from those and updates the start-of-step state.
# The pass also clears the block marks, as Heun's predictor does.
_HANCOCK_PREDICT = """\
    h1[i] = hi; hu1[i] = hui; hv1[i] = hvi;
"""
GRADIENT_HANCOCK_GLSL = (
    GRADIENT_RESIDENT_GLSL.replace(
        "    if (!block_active(block_of(i))) return;\n",
        "    if (!block_active(block_of(i))) return;\n"
        "    if (gl_LocalInvocationID.x == 0u) { blk[BLK_WORDS * block_of(i) + BLK_WET] = 0u; }\n",
    )
    .replace(
        "        for (uint w = 0u; w < GRAD_WORDS; ++w) { grad[o + w] = 0.0; }\n        return;\n",
        "        for (uint w = 0u; w < GRAD_WORDS; ++w) { grad[o + w] = 0.0; }\n"
        + _HANCOCK_PREDICT
        + "        return;\n",
    )
    .replace(
        "    grad[o + 7u] = gp.y;\n}\n",
        """\
    grad[o + 7u] = gp.y;

    float half_dt = 0.5 * uintBitsToFloat(dt_buf_u[0]);
    vec2 g_lvl = vec2(grad[o], grad[o + 1u]);
    vec2 g_h = g_lvl - vec2(gbed[2u * i] + gp.x, gbed[2u * i + 1u] + gp.y);
    vec2 g_u = vec2(grad[o + 2u], grad[o + 3u]);
    vec2 g_v = vec2(grad[o + 4u], grad[o + 5u]);
    float hs = max(hi - half_dt * (ui * g_h.x + vi * g_h.y + hi * (g_u.x + g_v.y)), 0.0);
    float us = ui - half_dt * (ui * g_u.x + vi * g_u.y + pc.g * g_lvl.x);
    float vs = vi - half_dt * (ui * g_v.x + vi * g_v.y + pc.g * g_lvl.y);
    h1[i] = hs; hu1[i] = hs * us; hv1[i] = hs * vs;
}
""",
    )
)

_UPDATE_SUM_ATOMIC = """\
    float sdh  = dh[i];
    float sdhu = dhu[i];
    float sdhv = dhv[i];
    dh[i]  = 0.0;
    dhu[i] = 0.0;
    dhv[i] = 0.0;
    // Only the corrector flux accumulates the CFL bound.
    float lam = 0.0;
    if (pc.stage > 0.5) {
        lam = cfl_scratch[i];
        cfl_scratch[i] = 0.0;
    }
"""

# The flux kernel skips an edge exactly when both sides are dry in the stage's
# input state, and an inactive block's edges are dry on both sides; the same
# test here, on the same bits, keeps the sum from reading a value not written
# this stage. A cell with no live edge (not touched) sums nothing.
_UPDATE_SUM_GATHER = """\
    float sdh = 0.0, sdhu = 0.0, sdhv = 0.0, lam = 0.0;
    uint kend = cptr[i];
    if (touched[i] != 0u) {
        touched[i] = 0u;
        kend = cptr[i + 1u];
    }
    bool own_dry = hi < pc.dry_tol;
    // A long cell's contributions were laid out by LONG_GATHER_GLSL, in row order, a
    // skipped entry as +0.0: these sums start at +0.0 and so are never -0.0, which
    // adding +0.0 would change.
    if (float(kend - cptr[i]) > pc.long_edges) {
        uint j0 = lstart[i];
        uint jend = j0 + (kend - cptr[i]);
        for (uint j = j0; j < jend; ++j) {
            sdh  += lef[4u * j];
            sdhu += lef[4u * j + 1u];
            sdhv += lef[4u * j + 2u];
            if (pc.stage > 0.5) { lam += lef[4u * j + 3u]; }
        }
        kend = cptr[i];
    }
    for (uint k = cptr[i]; k < kend; ++k) {
        uint s = cidx[k];
        uint e = s >> 1;
        bool right = (s & 1u) != 0u;
        if (own_dry) {
            int nb = cnbr[k];
            if (nb == -1) continue;  // a wall mirrors this dry cell
            if (nb >= 0) {
                bool pred = pc.stage > 0.5 && block_active(block_of(uint(nb)));
                if ((pred ? h1[nb] : h[nb]) < pc.dry_tol) continue;
            }
        }
        uint o = EF_WORDS * e;
        if (right) {
            sdh  -= ef[o];
            sdhu -= ef[o + 3u];
            sdhv -= ef[o + 4u];
        } else {
            sdh  += ef[o];
            sdhu += ef[o + 1u];
            sdhv += ef[o + 2u];
        }
        if (pc.stage > 0.5) { lam += ef[o + EF_CFL]; }
    }
"""


# Compensated depth (``compensated`` on the solver): the depth of a cell is the
# sum of two float32 words, h + h_lo with |h_lo| <= ulp(h)/2 (bindings 28-29;
# the predictor keeps its own pair). Updates go through two-sum, so an
# increment smaller than half an ulp of h is kept in h_lo instead of being
# rounded away. Not exact: folding the old low word into the two-sum residual
# is a plain add, which can round off ~ulp(h_lo), about 2^-48 h. The flux
# kernels read h alone.
_COMP_BINDINGS = """\
layout(set=0, binding=28) buffer HLO    { float h_lo[];   };
layout(set=0, binding=29) buffer H1LO   { float h1_lo[];  };
"""

# The cell across each entry of the per-cell CSR, as the flux kernel sees it (-1 a wall,
# -2 - k open edge k), and that edge's length. A loop over a cell's edges that needs the
# neighbour reads it here in one step instead of cidx, then ecL or ecR: the reads of a row
# wait for one another, and a building cell has hundreds of entries
# (docs/implementation/43-update-pass-profile/results.md).
_NBR_BINDING = """\
layout(set=0, binding=30) buffer CNBR   { int   cnbr[];   };
"""

# Long cells (more than ``LONG_CELL_EDGES`` edges, see tuning.py). A thread that walks a
# row of hundreds of entries holds the update pass open: every entry costs it the index,
# the neighbour, the neighbour's depth and the edge record, one read after another. So
# LONG_GATHER_GLSL, one thread per row entry of the long cells, writes what the update's
# loop would add for that entry into binding 32, four words per entry (mass, momentum x
# and y with the side's sign, CFL term), and the update adds a long cell's entries from
# there, in row order. Binding 31 is each long cell's first entry in that layout,
# binding 33 each entry's (row position, cell). The update takes the threshold as a push
# constant, so a mesh without long cells, or a solver with them off, passes a huge one.
_LONG_BINDINGS = """\
layout(set=0, binding=31) buffer LSTART { uint  lstart[]; };
layout(set=0, binding=32) buffer LEF    { float lef[];    };
"""

_UPDATE_DEPTH_PLAIN = """\
    float h_raw  = hi  - dti * sdh;
    float h_new = max(h_raw, 0.0);
    float lo_new = 0.0;
"""

# h_raw is the unclamped high word; the clamp diagnostic ignores the low word.
_UPDATE_DEPTH_COMP = """\
    float loi = (pc.stage < 0.5 || pc.stage > 1.5) ? h_lo[i] : h1_lo[i];
    float h_new, lo_new;
    add_compensated(hi, loi, -dti * sdh, h_new, lo_new);
    float s_raw, e_raw;
    two_sum(hi, -dti * sdh, s_raw, e_raw);
    float h_raw = s_raw + (e_raw + loi);
"""

_UPDATE_STORE_PLAIN = """\
    if (pc.stage < 0.5) {
        h1[i]  = h_new;
    } else if (pc.stage > 1.5) {
        hf = h_new;
        h[i] = hf;
    } else {
        hf = 0.5 * (h[i] + h_new);
        h[i] = hf;
    }
"""

_UPDATE_STORE_COMP = """\
    if (pc.stage < 0.5) {
        h1[i]    = h_new;
        h1_lo[i] = lo_new;
    } else if (pc.stage > 1.5) {
        hf      = h_new;
        h[i]    = hf;
        h_lo[i] = lo_new;
    } else {
        // Heun average of two compensated depths; halving is exact.
        float s, e;
        two_sum(h[i], h_new, s, e);
        e += h_lo[i] + lo_new;
        float lof;
        two_sum(0.5 * s, 0.5 * e, hf, lof);
        h[i]    = hf;
        h_lo[i] = lof;
    }
"""


# The next step's dt is the minimum of every cell's CFL bound. One ``atomicMin`` per cell
# on the one word ``dt_buf_u[1]`` serialised 0.8 M atomics a step under rain: the cells of
# a workgroup now take their minimum in shared memory first, and one invocation per
# workgroup writes it. A minimum does not depend on order, so dt is bit-identical.
# ``cell_main`` is the pass's old ``main``: it sets ``cell_dt_bound`` instead of calling
# ``atomicMin``, and its early returns still reach both barriers. REDUCE_IF is a
# condition uniform over the dispatch (a push constant), so the barriers are too.
_DT_REDUCE_DECL = """
shared uint wg_dt_bound;
uint cell_dt_bound = 0xFFFFFFFFu;
"""
_DT_REDUCE_MAIN = """
void main() {
    if (!(REDUCE_IF)) { cell_main(); return; }
    if (gl_LocalInvocationID.x == 0u) { wg_dt_bound = 0xFFFFFFFFu; }
    barrier();
    cell_main();
    if (cell_dt_bound != 0xFFFFFFFFu) { atomicMin(wg_dt_bound, cell_dt_bound); }
    barrier();
    if (gl_LocalInvocationID.x == 0u && wg_dt_bound != 0xFFFFFFFFu) {
        atomicMin(dt_buf_u[1], wg_dt_bound);
    }
}

"""
_DT_REDUCE_FUSED_MAIN = _DT_REDUCE_MAIN.replace("REDUCE_IF", "pc.stage > 0.5").replace(
    "    if (gl_LocalInvocationID.x == 0u) { wg_dt_bound = 0xFFFFFFFFu; }\n",
    """\
    if (DT_REDUCE_BARRIERS == 0u) {
        cell_main();
        if (cell_dt_bound != 0xFFFFFFFFu) { atomicMin(dt_buf_u[1], cell_dt_bound); }
        return;
    }
    if (gl_LocalInvocationID.x == 0u) { wg_dt_bound = 0xFFFFFFFFu; }
""",
)
if "DT_REDUCE_BARRIERS" not in _DT_REDUCE_FUSED_MAIN:
    raise RuntimeError("_DT_REDUCE_MAIN changed: the fused kernel's atomic branch has no place")


def _update_resident(gather: bool, compensated: bool = False) -> str:
    return (
        "#version 450\n\nlayout(local_size_x = 256) in;\n\n"
        + _BINDINGS
        + _ACTIVE_BINDINGS
        + (_GATHER_BINDINGS + _NBR_BINDING + _LONG_BINDINGS if gather else "")
        + (_COMP_BINDINGS if compensated else "")
        + _ATMOSPHERE_BINDING_UPDATE
        + """\
layout(set=0, binding=19) buffer CLAMPM { float clamp_mass[]; };

layout(push_constant) uniform PC {
    uint  num_cells;
    float long_edges;
    float g;
    float dry_tol;
    float cfl_number;
    float stage;
    float track_clamp;
} pc;

"""
        + FILM_DRAG_GLSL
        + _RUN_CLOCK_GLSL
        + ATMOSPHERE_GLSL
        + (EFT_GLSL if compensated else "")
        + _DT_REDUCE_DECL
        + """
void cell_main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_cells) return;
    if (dt_buf_u[0] == 0u) return;
    // One workgroup is one block.
    uint b = gl_WorkGroupID.x;
    if (!block_active(b)) return;
"""
        + _UPDATE_HEAD
        + (_UPDATE_SUM_GATHER if gather else _UPDATE_SUM_ATOMIC)
        + _update_tail(compensated)
        + _DT_REDUCE_MAIN.replace("REDUCE_IF", "pc.stage > 0.5")
    )


# The update after the cell's guards: ``i`` and ``b`` are set and the block is active.
_UPDATE_HEAD = """\
    // The predictor clears the block's mark; the corrector and sources set it
    // again. A marked block is always active next step, so every mark is
    // cleared before it can go stale.
    if (pc.stage < 0.5 && gl_LocalInvocationID.x == 0u) {
        blk[BLK_WORDS * b + BLK_WET] = 0u;
    }

    float A   = area[i];
    float dt  = uintBitsToFloat(dt_buf_u[0]);
    float dti = dt / A;

    float hi, hui, hvi;
    if (pc.stage < 0.5 || pc.stage > 1.5) {
        hi  = h[i];
        hui = hu[i];
        hvi = hv[i];
    } else {
        hi  = h1[i];
        hui = hu1[i];
        hvi = hv1[i];
    }

"""


# The update once the sums sdh, sdhu, sdhv and lam are set; ``after`` runs last.
def _update_tail(compensated: bool, after: str = "") -> str:
    return (
        "\n"
        + (_UPDATE_DEPTH_COMP if compensated else _UPDATE_DEPTH_PLAIN)
        + """\
    float hu_new = hui - dti * sdhu;
    float hv_new = hvi - dti * sdhv;

    if (pc.track_clamp > 0.5) {
        clamp_mass[i] += ((pc.stage > 1.5) ? 1.0 : 0.5) * A * (h_new - h_raw);
    }
    if (h_new < pc.dry_tol) { hu_new = 0.0; hv_new = 0.0; }
"""
        + ATMOSPHERE_UPDATE_GLSL
        + """\
    // Keep the stored momentum consistent with the film velocity the flux sees.
    if (h_new >= pc.dry_tol) {
        float drag = film_drag(h_new, dt);
        hu_new *= drag;
        hv_new *= drag;
    }

    if (h_new >= pc.dry_tol) {
        float n  = n_mann[i];
        float u_ = hu_new / h_new;
        float v_ = hv_new / h_new;
        float spd = sqrt(u_ * u_ + v_ * v_);
        float h43 = pow(h_new, 4.0 / 3.0);
        float Sf  = pc.g * n * n * spd / h43;
        float den = 1.0 + dt * Sf;
        hu_new = hu_new / den;
        hv_new = hv_new / den;
    }

    float hf = 0.0;
"""
        + (_UPDATE_STORE_COMP if compensated else _UPDATE_STORE_PLAIN)
        + """\
    if (pc.stage < 0.5) {
        hu1[i] = hu_new;
        hv1[i] = hv_new;
    } else {
        float huf = (pc.stage > 1.5) ? hu_new : 0.5 * (hu[i] + hu_new);
        float hvf = (pc.stage > 1.5) ? hv_new : 0.5 * (hv[i] + hv_new);
        // A cell that ends the step dry carries no momentum. The stage results
        // zeroed theirs; averaging in the start-of-step value would leave half
        // of it behind, to re-enter the flow when the cell wets again.
        if (hf < pc.dry_tol) { huf = 0.0; hvf = 0.0; }
        hu[i] = huf;
        hv[i] = hvf;

        // Keep the block live for the next step while a cell is wet.
        if (hf >= pc.dry_tol) {
            blk[BLK_WORDS * b + BLK_WET] = 1u;
        }

        // Reduce this cell's CFL bound into the next step's dt (CFL_REDUCE_GLSL
        // semantics).
        if (lam > 1e-30 && A > 1e-10) {
            cell_dt_bound = floatBitsToUint(pc.cfl_number * A / lam);
        }
    }
"""
        + after
        + """\
}

"""
    )


UPDATE_RESIDENT_GLSL = _update_resident(gather=False)
UPDATE_RESIDENT_GATHER_GLSL = _update_resident(gather=True)
UPDATE_RESIDENT_COMP_GLSL = _update_resident(gather=False, compensated=True)
UPDATE_RESIDENT_GATHER_COMP_GLSL = _update_resident(gather=True, compensated=True)

# Block-fused flux and update (``fused`` on the solver), one workgroup per block. Its
# invocations first compute the flux of every edge with a cell in the block into shared
# memory: the block's own edges (left cell inside, a contiguous run of the sorted
# edges from binding 36) and then its foreign ones (right cell inside, left cell in
# another block; binding 37 per block into the edge list of binding 38). An edge
# between two blocks is computed in each, from the same inputs, so to the same bits.
# After a barrier each cell sums its row in the gather update's order (see _FUSED_SUM);
# binding 39 holds each row entry's (slot in the block's list << 1) | is_right. Long
# cells need no pass of their own. No workgroup's update writes state another
# workgroup's flux reads in the same stage: the predictor writes h1, which the
# predictor flux does not read, and the corrector writes h only in active blocks,
# whose cells the corrector flux reads from h1. An open edge also writes its words to
# binding 24, for the tally. Shared memory holds MAX_BLOCK_EDGES edges' words (a
# specialization constant, FUSED_SHARED_EDGES); a longer list keeps the rest in
# binding 24, so the array stays small enough for four workgroups per multiprocessor.
_FUSED_STORE = """\
    put(slot, eid, Fh * len, Fhu * len + SL_g * nx_ * len, Fhv * len + SL_g * ny_ * len,
        Fhu * len + SR_g * nx_ * len, Fhv * len + SR_g * ny_ * len, Smax * len, cR < -1);
"""

# Every entry the gather update skips (a dry cell beside a wall or a dry neighbour, or
# any entry of a cell with no live edge) is of an edge whose flux returned early, so its
# words here are +0.0. A sum that starts at +0.0 never becomes -0.0, and adding +0.0
# leaves any other float unchanged, so adding every entry gives the gather's bits.
_FUSED_SUM = """\
    float sdh = 0.0, sdhu = 0.0, sdhv = 0.0, lam = 0.0;
    for (uint k = cptr[i]; k < cptr[i + 1u]; ++k) {
        uint s = cslot[k];
        bool right = (s & 1u) != 0u;
        uint sl = s >> 1;
        float m, mx, my, c;
        uint o = EF_WORDS * sl;
        uint side = right ? 3u : 1u;
        if (sl < MAX_BLOCK_EDGES) {
            m = rec[o]; mx = rec[o + side]; my = rec[o + side + 1u]; c = rec[o + EF_CFL];
        } else {
            o = EF_WORDS * slot_edge(sl);
            m = ef[o]; mx = ef[o + side]; my = ef[o + side + 1u]; c = ef[o + EF_CFL];
        }
        if (right) {
            sdh  -= m;
            sdhu -= mx;
            sdhv -= my;
        } else {
            sdh  += m;
            sdhu += mx;
            sdhv += my;
        }
        if (pc.stage > 0.5) { lam += c; }
    }
"""


# The source pass (SOURCE_RESIDENT_GLSL) for the cells of active blocks, which the
# corrector has just written: the same operations on the same words, so the same bits.
# The source pass then skips those cells (``fused`` in its push constants).
def _fused_source(compensated: bool) -> str:
    add = (
        """\
        float lo_src;
        add_compensated(h[i], h_lo[i], inc, h_src, lo_src);
        h_lo[i] = lo_src;
"""
        if compensated
        else """\
        h_src = max(h[i] + inc, 0.0);
"""
    )
    return _FUSED_SOURCE.replace("        ADD\n", add)


_FUSED_SOURCE = """\
    if (pc.stage > 0.5 && pc.add_source > 0.5 && src_rate[i] != 0.0) {
        float inc = dt * src_rate[i];
        float h_src;
        ADD
        h[i] = h_src;
        if (h_src >= pc.dry_tol) {
            blk[BLK_WORDS * b + BLK_WET] = 1u;
        }
    }
"""


def _fused_resident(compensated: bool, muscl: bool = False) -> str:
    return (
        "#version 450\n\nlayout(local_size_x = 256) in;\n"
        + "layout(constant_id = 0) const uint MAX_BLOCK_EDGES = 1u;\n"
        + "layout(constant_id = 1) const uint GEO_WORDS = 5u;\n"
        + "layout(constant_id = 2) const uint DT_REDUCE_BARRIERS = 1u;\n\n"
        + _BINDINGS
        + _ACTIVE_BINDINGS
        + _GATHER_BINDINGS
        + (_COMP_BINDINGS if compensated else "")
        + _ATMOSPHERE_BINDING_UPDATE
        + (_muscl_bindings(42) if muscl else "")
        + """\
layout(set=0, binding=19) buffer CLAMPM { float clamp_mass[]; };
layout(set=0, binding=35) buffer OPEN   { uint open_u[]; };
layout(set=0, binding=36) buffer BEDGE  { uint bedge[]; };
layout(set=0, binding=37) buffer XPTR   { uint xptr[]; };
layout(set=0, binding=38) buffer XIDX   { uint xidx[]; };
layout(set=0, binding=39) buffer CSLOT  { uint cslot[]; };
layout(set=0, binding=40) buffer SRATE  { float src_rate[]; };
layout(set=0, binding=41) buffer GEO    { float geo[]; };

layout(push_constant) uniform PC {
    uint  num_cells;
    float long_edges;
    float g;
    float dry_tol;
    float cfl_number;
    float stage;
    float track_clamp;
    float add_source;
} pc;

shared float rec[EF_WORDS * MAX_BLOCK_EDGES];

"""
        + HLLC_GLSL
        + FILM_DRAG_FN_GLSL
        + _RUN_CLOCK_GLSL
        + ATMOSPHERE_GLSL
        + OPEN_GHOST_GLSL
        + (_MUSCL_FACE_GLSL if muscl else "")
        + (EFT_GLSL if compensated else "")
        + _LOAD_STATE_OWN_GLSL
        + _DT_REDUCE_DECL
        + """
uint blk_e0, blk_own, blk_x0;

uint slot_edge(uint s) { return s < blk_own ? blk_e0 + s : xidx[blk_x0 + s - blk_own]; }

void put(uint s, uint eid, float w0, float w1, float w2, float w3, float w4, float w5, bool open) {
    if (s < MAX_BLOCK_EDGES) {
        uint o = EF_WORDS * s;
        rec[o] = w0; rec[o + 1u] = w1; rec[o + 2u] = w2;
        rec[o + 3u] = w3; rec[o + 4u] = w4; rec[o + 5u] = w5;
    }
    if (s >= MAX_BLOCK_EDGES || open) {
        uint o = EF_WORDS * eid;
        ef[o] = w0; ef[o + 1u] = w1; ef[o + 2u] = w2;
        ef[o + 3u] = w3; ef[o + 4u] = w4; ef[o + 5u] = w5;
    }
}

void edge_flux(uint eid, uint slot) {
    // A dry edge returns before its store and must leave zero words (see _FUSED_SUM).
    // Binding-24 words are zeroed only on that return: an edge between two blocks
    // is computed in both, and zeroing it up front could overwrite the other block's
    // result before that block reads it.
    if (slot < MAX_BLOCK_EDGES) {
        for (uint w = 0u; w < EF_WORDS; ++w) { rec[EF_WORDS * slot + w] = 0.0; }
    }
"""
        + _flux_edge(
            gather=True,
            muscl=muscl,
            store=_FUSED_STORE,
            clear_if="cR < -1 || slot >= MAX_BLOCK_EDGES",
            packed=True,
        )
        + """\
}

void cell_main() {
    uint b = gl_WorkGroupID.x;
    // Uniform over the workgroup, so every invocation reaches the barriers or none.
    if (dt_buf_u[0] == 0u || !block_active(b)) return;
    blk_e0 = bedge[b];
    blk_own = bedge[b + 1u] - blk_e0;
    blk_x0 = xptr[b];
    uint n_all = blk_own + xptr[b + 1u] - blk_x0;
    for (uint s = gl_LocalInvocationID.x; s < n_all; s += 256u) {
        edge_flux(slot_edge(s), s);
    }
    memoryBarrierBuffer();
    barrier();
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_cells) return;
"""
        + _UPDATE_HEAD
        + _FUSED_SUM
        + _update_tail(compensated, _fused_source(compensated))
        + _DT_REDUCE_FUSED_MAIN
    )


FUSED_RESIDENT_GLSL = _fused_resident(compensated=False)
FUSED_RESIDENT_COMP_GLSL = _fused_resident(compensated=True)
# MUSCL: the gradient pass still runs before each stage, since an edge needs the
# gradients of cells in other blocks; its buffers sit at bindings 42-44 here.
FUSED_MUSCL_GLSL = _fused_resident(compensated=False, muscl=True)
FUSED_MUSCL_COMP_GLSL = _fused_resident(compensated=True, muscl=True)

# One invocation per row entry of the long cells: the value the update's loop would add
# for it, under the same tests on the same bits (the cell's mark, its own depth, the
# neighbour's depth), so a value not written this stage is never read here either.
LONG_GATHER_GLSL = (
    "#version 450\n\nlayout(local_size_x = 256) in;\n\n"
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + _GATHER_BINDINGS
    + _NBR_BINDING
    + _LONG_BINDINGS
    + """\
layout(set=0, binding=33) buffer LLIST  { uint  llist[];  };

layout(push_constant) uniform PC {
    uint  num_entries;
    float dry_tol;
    float stage;
} pc;

void main() {
    uint j = gl_GlobalInvocationID.x;
    if (j >= pc.num_entries) return;
    if (dt_buf_u[0] == 0u) return;
    uint k = llist[2u * j];
    uint i = llist[2u * j + 1u];
    if (!block_active(block_of(i))) return;

    vec4 v = vec4(0.0);
    if (touched[i] != 0u) {
        float hi = (pc.stage < 0.5) ? h[i] : h1[i];
        bool skip = false;
        if (hi < pc.dry_tol) {
            int nb = cnbr[k];
            if (nb == -1) {
                skip = true;  // a wall mirrors this dry cell
            } else if (nb >= 0) {
                bool pred = pc.stage > 0.5 && block_active(block_of(uint(nb)));
                if ((pred ? h1[nb] : h[nb]) < pc.dry_tol) { skip = true; }
            }
        }
        if (!skip) {
            uint s = cidx[k];
            uint o = EF_WORDS * (s >> 1);
            if ((s & 1u) != 0u) {
                v.xyz = vec3(-ef[o], -ef[o + 3u], -ef[o + 4u]);
            } else {
                v.xyz = vec3(ef[o], ef[o + 1u], ef[o + 2u]);
            }
            if (pc.stage > 0.5) { v.w = ef[o + EF_CFL]; }
        }
    }
    lef[4u * j]      = v.x;
    lef[4u * j + 1u] = v.y;
    lef[4u * j + 2u] = v.z;
    lef[4u * j + 3u] = v.w;
}

"""
)

# Prologue CFL bound for the gather path: each edge's wave-speed term (as in
# CFL_ACCUM_GLSL) into binding 24, then each cell sums its edges in CSR order
# and reduces into dt slot 0 (as CFL_REDUCE_GLSL does). The gather reads every
# edge, so a fully dry edge writes zero rather than nothing.
CFL_EDGE_GATHER_GLSL = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + _GATHER_BINDINGS
    + OPEN_BINDINGS
    + _ATMOSPHERE_BINDING
    + """\
layout(push_constant) uniform PC {
    uint  num_edges;
    float g;
    float dry_tol;
} pc;

"""
    + HLLC_GLSL
    + _RUN_CLOCK_CFL_GLSL
    + ATMOSPHERE_GLSL
    + OPEN_GHOST_GLSL
    + """\
void main() {
    uint eid = gl_GlobalInvocationID.x;
    if (eid >= pc.num_edges) return;
    int cL = ecL[eid];
    int cR = ecR[eid];
    float nx_ = enx[eid];
    float ny_ = eny[eid];

    float hL = h[cL], huL = hu[cL], hvL = hv[cL];
    float hR, huR, hvR;
    if (cR == -1) {
        hR  = hL;
        huR = huL - 2.0 * (huL * nx_ + hvL * ny_) * nx_;
        hvR = hvL - 2.0 * (huL * nx_ + hvL * ny_) * ny_;
    } else if (cR < 0) {
        open_ghost(cL, cR, hL, huL, hvL, nx_, ny_, hR, huR, hvR);
    } else {
        hR = h[cR]; huR = hu[cR]; hvR = hv[cR];
    }
    float contrib = 0.0;
    if (hL >= pc.dry_tol || hR >= pc.dry_tol) {
        float dzL = edz[2u * eid];
        float dzR = edz[2u * eid + 1u];
        pressure_steps(cL, cR, dzL, dzR);
        contrib = wave_bound(hL, huL, hvL, dzL, hR, huR, hvR, dzR, nx_, ny_) * elen[eid];
    }
    ef[EF_WORDS * eid + EF_CFL] = contrib;
}

"""
)

CFL_GATHER_GLSL = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + _GATHER_BINDINGS
    + """\
layout(push_constant) uniform PC {
    uint  num_cells;
    float cfl_number;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_cells) return;
    float lam = 0.0;
    for (uint k = cptr[i]; k < cptr[i + 1u]; ++k) {
        lam += ef[EF_WORDS * (cidx[k] >> 1) + EF_CFL];
    }
    if (lam > 1e-30 && area[i] > 1e-10) {
        atomicMin(dt_buf_u[0], floatBitsToUint(pc.cfl_number * area[i] / lam));
    }
}

"""
)


# Volume through each open edge after one flux stage, as an exact pair of float32
# words per direction: out (hi, lo), in (hi, lo). A step moves ``weight`` times dt of each
# stage's flux: 1/2 per Heun stage, 1 for Hancock's one stage. One invocation per open edge keeps that edge's running
# total; the host sums a stretch's edges in float64 when it reads the volumes, so the
# step does no serial loop over a stretch. An inactive block's words are stale, and
# its cells did not update either.
# Invocations per workgroup; the host sizes the dispatch from the same number.
TALLY_WORKGROUP = 64
TALLY_RESIDENT_GLSL = (
    f"""\
#version 450

layout(local_size_x = {TALLY_WORKGROUP}) in;
"""
    + """
layout(set=0, binding=0) buffer DTBUF { uint  dt_buf_u[]; };
layout(set=0, binding=1) buffer EFLUX { float ef[];       };
layout(set=0, binding=2) buffer ECL   { int   ecL[];      };
layout(set=0, binding=3) buffer BLKF  { uint  blk[];      };
layout(set=0, binding=4) buffer SEDGE { uint  stretch_edge[]; };
layout(set=0, binding=5) buffer TALLY { float tally[];    };

layout(push_constant) uniform PC { uint num_open; float weight; } pc;

const uint BLK_WORDS = 3u;
const uint BLK_ACTIVE = 1u;
const uint EF_WORDS = 6u;

"""
    + EFT_GLSL
    + """
void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_open) return;
    if (dt_buf_u[0] == 0u) return;
    uint e = stretch_edge[k];
    uint cell = uint(ecL[e]);
    if (blk[BLK_WORDS * (cell >> 8) + BLK_ACTIVE] == 0u) return;
    float v = pc.weight * uintBitsToFloat(dt_buf_u[0]) * ef[EF_WORDS * e];
    uint o = 4u * k + ((v < 0.0) ? 2u : 0u);
    float s, err, hi, lo;
    two_sum(tally[o], abs(v), s, err);
    err += tally[o + 1u];
    two_sum(s, err, hi, lo);
    tally[o] = hi;
    tally[o + 1u] = lo;
}

"""
)


# Sources as a compact list: binding 19 holds (cell index, dh/dt) word pairs,
# the rate as float bits. A source can wet a cell in an inactive block, so it
# marks that block for the next step. With ``compensate`` set the increment
# goes into the (h, h_lo) pair (h_lo at binding 24 here). Binding 26 holds four words
# for each entry of the per-cell CSR: the neighbour (see _NBR_BINDING), then as float
# bits the edge length and the entry's bed steps, this cell's and the neighbour's (the
# face elevation minus each bed, as in binding 3). One record, so a row is one run of
# reads.
def _source_head() -> str:
    return (
        """\
#version 450

layout(local_size_x = 256) in;

"""
        + _BINDINGS
        + _ACTIVE_BINDINGS
        + """\
layout(set=0, binding=19) buffer SRC    { uint src_u[]; };
layout(set=0, binding=24) buffer HLO    { float h_lo[]; };
layout(set=0, binding=25) buffer CPTR   { uint  cptr[];  };
layout(set=0, binding=26) buffer CROW   { uint  crow[];  };
layout(set=0, binding=27) buffer SCAP   { float scap[];  };
layout(set=0, binding=28) buffer SPTR   { uint  sptr[];  };

layout(push_constant) uniform PC {
    uint  num_sources;
    float dry_tol;
    float compensate;
    float g;
    float cfl_number;
    float skip_active;
} pc;

"""
        + EFT_GLSL
    )


SOURCE_RESIDENT_GLSL = (
    _source_head()
    + """
void main() {
    uint b = gl_WorkGroupID.x;
    // The fused corrector has added this block's sources already (_FUSED_SOURCE).
    if (pc.skip_active > 0.5 && block_active(b)) return;
    uint k = sptr[b] + gl_LocalInvocationID.x;
    if (k >= sptr[b + 1u]) return;
    if (dt_buf_u[0] == 0u) return;
    uint i = src_u[2u * k];
    float s = uintBitsToFloat(src_u[2u * k + 1u]);
    float inc = uintBitsToFloat(dt_buf_u[0]) * s;
    float h_new;
    if (pc.compensate > 0.5) {
        float lo_new;
        add_compensated(h[i], h_lo[i], inc, h_new, lo_new);
        h_lo[i] = lo_new;
    } else {
        h_new = max(h[i] + inc, 0.0);
    }
    h[i] = h_new;
    if (h_new >= pc.dry_tol) {
        blk[BLK_WORDS * block_of(i) + BLK_WET] = 1u;
    }
}

"""
)

# The sources' dt bound, a pass after SOURCE_RESIDENT_GLSL so that every depth it reads
# is after the sources (in one pass, a cell read its neighbours' depths while their
# sources were being added, and the bound depended on the order the GPU ran them).
SOURCE_BOUND_GLSL = (
    _source_head()
    + _DT_REDUCE_DECL
    + """
void cell_main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_sources) return;
    if (dt_buf_u[0] == 0u) return;
    uint i = src_u[2u * k];
    float h_new = h[i];
    if (h_new >= pc.dry_tol) {
        // The next step's dt was bounded from the corrector's input state,
        // before this water arrived: a point source into a thin cell can
        // raise its wave speed many-fold in one step. Bound dt by this cell's
        // post-source state edge by edge, with the depths the flux sees there
        // (face_states): c from this cell's depth above the face, the dry-bed
        // 2c where the neighbour has no water above the face, |u| + c
        // otherwise, so the cell cannot empty below zero. Water below every
        // face cannot leave and bounds nothing. A wet neighbour's own speed
        // needs no term here: the source did not change it, and the
        // corrector's bound already covers it. No branch on the face depth:
        // skipping the neighbour's depth where it is zero made the pass slower
        // (docs/implementation/48-source-dt-bound/results.md).
        float u = sqrt(hu[i] * hu[i] + hv[i] * hv[i]) / h_new;
        // Most cells cannot lower dt below the bound the corrector has already put in
        // slot 1: every term of their sum is at most (u + 2 c_max) * len, with c_max from
        // the depth above the cell's lowest face (binding 27: the row's total length,
        // then how far its lowest own step lies below the bed, zero if none). If even
        // that sum, 0.1 % larger to cover float rounding, gives a bound at or above slot
        // 1, the row's bound is too, and is not the minimum: skip the row. Slot 1 only
        // falls during this pass, so a stale read only skips less. dt stays bit for bit.
        float lam_cap = (u + 2.0 * sqrt(pc.g * (h_new + scap[2u * i + 1u]))) * scap[2u * i] * 1.001;
        if (pc.cfl_number * area[i] < uintBitsToFloat(dt_buf_u[1]) * lam_cap) {
            float lam = 0.0;
            for (uint k = cptr[i]; k < cptr[i + 1u]; ++k) {
                uint o = 4u * k;
                int nb = int(crow[o]);
                float c = sqrt(pc.g * max(0.0, h_new - uintBitsToFloat(crow[o + 2u])));
                bool dry_side = nb >= 0 && h[nb] - uintBitsToFloat(crow[o + 3u]) < pc.dry_tol;
                lam += (u + (dry_side ? 2.0 : 1.0) * c) * uintBitsToFloat(crow[o + 1u]);
            }
            if (lam > 1e-30 && area[i] > 1e-10) {
                cell_dt_bound = floatBitsToUint(pc.cfl_number * area[i] / lam);
            }
        }
    }
}

"""
    + _DT_REDUCE_MAIN.replace("REDUCE_IF", "true")
)

# Infiltration (docs/implementation/36-infiltration/plan.md): each listed cell loses
# its rate times dt, or all it holds. Words per entry: cell, then as float bits the rate
# [m/s], the final rate [m/s] and one over the depth scale [1/m]. Where the final rate is
# below the rate, this step's rate is final + (rate - final) * exp(-taken / scale), with
# taken the depth the entry has lost so far (37-decaying-infiltration/plan.md); where
# they are equal the rate is used as it is, so a constant rate is unchanged bit for bit.
# ``taken`` is the depth [m] each entry has lost since the run began, as a compensated
# pair. One writer per cell and per entry, so it is deterministic as it stands. A wet
# cell here is one holding any water: the film under dry_tol infiltrates too, or rain
# below the rate would collect. Losing water lowers depth and speed, so no dt bound.
INFILTRATION_RESIDENT_GLSL = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + """\
layout(set=0, binding=19) buffer LOSS   { uint  loss_u[]; };
layout(set=0, binding=20) buffer HLO    { float h_lo[];   };
layout(set=0, binding=21) buffer TAKEN  { float taken[];  };

layout(push_constant) uniform PC {
    uint  num_cells;
    float dry_tol;
    float compensate;
} pc;

"""
    + EFT_GLSL
    + """
void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_cells) return;
    if (dt_buf_u[0] == 0u) return;
    uint i = loss_u[4u * k];
    float hi = h[i];
    if (hi <= 0.0) return;
    float lo = (pc.compensate > 0.5) ? h_lo[i] : 0.0;
    float t_hi = taken[2u * k];
    float t_lo = taken[2u * k + 1u];
    float rate = uintBitsToFloat(loss_u[4u * k + 1u]);
    float rate_final = uintBitsToFloat(loss_u[4u * k + 2u]);
    if (rate_final < rate) {
        float inv_scale = uintBitsToFloat(loss_u[4u * k + 3u]);
        rate = rate_final + (rate - rate_final) * exp(-(t_hi + t_lo) * inv_scale);
    }
    float want = uintBitsToFloat(dt_buf_u[0]) * rate;
    if (want >= hi) {
        // Everything the cell holds: write zero, never a difference.
        float a, b;
        add_compensated(t_hi, t_lo, hi, a, b);
        add_compensated(a, b, lo, t_hi, t_lo);
        h[i] = 0.0;
        if (pc.compensate > 0.5) { h_lo[i] = 0.0; }
        hu[i] = 0.0;
        hv[i] = 0.0;
    } else {
        float h_new;
        if (pc.compensate > 0.5) {
            float lo_new;
            add_compensated(hi, lo, -want, h_new, lo_new);
            h_lo[i] = lo_new;
        } else {
            h_new = hi - want;
        }
        // The water leaves with its velocity.
        float keep = (h_new >= pc.dry_tol) ? h_new / hi : 0.0;
        hu[i] *= keep;
        hv[i] *= keep;
        h[i] = h_new;
        float a, b;
        add_compensated(t_hi, t_lo, want, a, b);
        t_hi = a;
        t_lo = b;
    }
    taken[2u * k] = t_hi;
    taken[2u * k + 1u] = t_lo;
}

"""
)

# Culvert links: water between two cells that share no edge, see
# ``docs/implementation/35-culvert-links/plan.md`` and ``inundation/links.py``, whose
# ``rating`` is this arithmetic in float64. Three kernels after the sources, over the
# same bindings: 19 holds each link's static words, 27 its volume this step, 28-30 the
# cells that hold a link end with their links in summation order, 31 which of those
# cells gained water, 32 the tally.
#
# Heights are relative to the inlet cell's bed, so no level is ever formed from a bed
# near 200 m. Every link reads the depths the Heun step and the sources left; the gather
# then changes each end cell once, summing its links in a fixed order, and no thread
# reads a depth another writes. Repeat runs are bit-identical.
_LINK_PRELUDE = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + """\
layout(set=0, binding=19) buffer LINKS  { uint  links_u[]; };
layout(set=0, binding=24) buffer HLO    { float h_lo[];    };
layout(set=0, binding=25) buffer CPTR   { uint  cptr[];    };
layout(set=0, binding=26) buffer CIDX   { uint  cidx[];    };
layout(set=0, binding=27) buffer LQ     { float lq[];      };
layout(set=0, binding=28) buffer LPTR   { uint  lptr[];    };
layout(set=0, binding=29) buffer LENT   { uint  lent[];    };
layout(set=0, binding=30) buffer LCELL  { uint  lcell[];   };
layout(set=0, binding=31) buffer LGAIN  { uint  lgain[];   };
layout(set=0, binding=32) buffer LTALLY { float ltally[];  };

layout(push_constant) uniform PC {
    uint  num_links;
    uint  num_ends;
    float dry_tol;
    float compensate;
    float g;
    float cfl_number;
    float held_fraction;
    float level_fraction;
} pc;

// Static words per link: inlet cell, outlet cell, their end indices, flags (1 box,
// 2 flap), then inlet invert, outlet invert and outlet bed above the inlet's bed,
// rise, width, barrels, 1 + ke, 2 g n^2 L.
const uint LINK_WORDS = 13u;
const uint LINK_BOX = 1u;
const uint LINK_FLAP = 2u;
// Per link and step: signed volume (inlet to outlet positive), the volume its upstream
// cell holds above the crest, and whether the level limit held it back.
const uint LQ_WORDS = 3u;
// Tally per link: volume forward (hi, lo) and back (hi, lo), largest flow forward and
// back, steps limited, one spare.
const uint LT_WORDS = 8u;
const float LINK_WEIR_CB = __WEIR_CB__;
const float LINK_ORIFICE_CH = __ORIFICE_CH__;

uint  link_u(uint k, uint w) { return links_u[LINK_WORDS * k + w]; }
float link_f(uint k, uint w) { return uintBitsToFloat(links_u[LINK_WORDS * k + w]); }

"""
)

# Flow area, surface width and hydraulic radius of a circular or box barrel at a depth
# up to its rise: ``links.section`` in float32. Shared by the links and the network.
_SECTION_GLSL = """\
void section(bool box, float rise, float width, float depth,
             out float A, out float T, out float R) {
    float y = clamp(depth, 0.0, rise);
    if (box) {
        A = width * y;
        T = width;
        R = A / (width + 2.0 * y + ((y >= rise) ? width : 0.0));
    } else {
        float th = 2.0 * acos(clamp(1.0 - 2.0 * y / rise, -1.0, 1.0));
        A = 0.125 * rise * rise * (th - sin(th));
        T = rise * sin(0.5 * th);
        float wetted = 0.5 * rise * th;
        R = (wetted > 0.0) ? A / wetted : 0.0;
    }
}

"""

_LINK_RATING_GLSL = """\
// Discharge from the upstream end, all barrels: the smaller of inlet control (critical
// flow at the entrance, then a drowned orifice) and outlet control (entrance loss,
// friction and velocity head of the barrel at the depth that flows).
float rating(uint k, float eu, float ed, float zu, float zd) {
    bool box = (link_u(k, 4u) & LINK_BOX) != 0u;
    float rise = link_f(k, 8u);
    float width = link_f(k, 9u);
    float head = eu - max(zu, zd);
    if (!(head > pc.dry_tol)) return 0.0;

    float yb = min(rise, max(head, max(ed - zd, 0.0)));
    float drop = eu - max(ed, zd + 0.5 * yb);
    float A, T, R;
    section(box, rise, width, yb, A, T, R);
    float q_outlet = 0.0;
    if (R > 0.0 && drop > 0.0) {
        float loss = link_f(k, 11u) + link_f(k, 12u) / pow(R, 4.0 / 3.0);
        q_outlet = A * sqrt(2.0 * pc.g * drop / loss);
    }

    float Af, Tf, Rf;
    section(box, rise, width, rise, Af, Tf, Rf);
    float orifice = LINK_ORIFICE_CH * Af
        * sqrt(2.0 * pc.g * max(head - LINK_ORIFICE_CH * rise, 0.0));
    float q_inlet = orifice;
    float yc = 2.0 * head / 3.0;
    if (yc < rise) {
        float Ac, Tc, Rc;
        section(box, rise, width, yc, Ac, Tc, Rc);
        if (Tc > 0.0) {
            float weir = LINK_WEIR_CB * sqrt(pc.g * Ac * Ac * Ac / Tc);
            q_inlet = (head <= rise) ? weir : min(weir, orifice);
        }
    }
    return link_f(k, 10u) * min(q_inlet, q_outlet);
}

"""

# One thread per link: its volume this step from the two end depths, held to a share of
# what would level the two cells so the levels cannot cross.
_LINK_FLOW_MAIN = """\
void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_links) return;
    if (dt_buf_u[0] == 0u) return;
    uint a = link_u(k, 0u);
    uint b = link_u(k, 1u);
    float za = link_f(k, 5u);
    float zb = link_f(k, 6u);
    float ea = h[a];
    float eb = h[b] + link_f(k, 7u);
    float crest = max(za, zb);
    bool forward = ea >= eb;

    float q = 0.0;
    float held = 0.0;
    if (forward) {
        q = rating(k, ea, eb, za, zb);
        held = area[a] * max(ea - crest, 0.0);
    } else if ((link_u(k, 4u) & LINK_FLAP) == 0u) {
        q = rating(k, eb, ea, zb, za);
        held = area[b] * max(eb - crest, 0.0);
    }
    float v = q * uintBitsToFloat(dt_buf_u[0]);
    float cap = pc.level_fraction * abs(ea - eb) * area[a] * area[b] / (area[a] + area[b]);
    float limited = 0.0;
    if (v > cap) { v = cap; limited = 1.0; }
    lq[LQ_WORDS * k]      = forward ? v : -v;
    lq[LQ_WORDS * k + 1u] = held;
    lq[LQ_WORDS * k + 2u] = limited;
}

"""

# One thread per end cell. The cell's outflows are scaled together when they ask for
# more than it holds above its lowest crest, and no link takes more than its upstream
# cell holds above its own. An inflow is scaled by the cell it leaves, recomputed here
# from the same words, so both ends move the same float. The upstream cell writes the
# link's tally: each link has one upstream cell in a step.
_LINK_GATHER_MAIN = """\
float end_scale(uint e) {
    float asked = 0.0;
    float most = 0.0;
    for (uint p = lptr[e]; p < lptr[e + 1u]; ++p) {
        uint k = lent[p] >> 1;
        float v = lq[LQ_WORDS * k];
        bool leaves = ((lent[p] & 1u) != 0u) ? (v < 0.0) : (v > 0.0);
        if (leaves) {
            asked += abs(v);
            most = max(most, lq[LQ_WORDS * k + 1u]);
        }
    }
    float room = pc.held_fraction * most;
    return (asked > room) ? room / asked : 1.0;
}

float moved(uint k, float scale) {
    return min(abs(lq[LQ_WORDS * k]) * scale, pc.held_fraction * lq[LQ_WORDS * k + 1u]);
}

void main() {
    uint e = gl_GlobalInvocationID.x;
    if (e >= pc.num_ends) return;
    if (dt_buf_u[0] == 0u) return;
    uint i = lcell[e];
    float dt = uintBitsToFloat(dt_buf_u[0]);
    float own = end_scale(e);

    float change = 0.0;
    for (uint p = lptr[e]; p < lptr[e + 1u]; ++p) {
        uint k = lent[p] >> 1;
        bool outlet_side = (lent[p] & 1u) != 0u;
        float v = lq[LQ_WORDS * k];
        if (v == 0.0) continue;
        if (outlet_side ? (v < 0.0) : (v > 0.0)) {
            float m = moved(k, own);
            change -= m;
            uint o = LT_WORDS * k + ((v < 0.0) ? 2u : 0u);
            float s, err, hi, lo;
            two_sum(ltally[o], m, s, err);
            err += ltally[o + 1u];
            two_sum(s, err, hi, lo);
            ltally[o] = hi;
            ltally[o + 1u] = lo;
            uint peak = LT_WORDS * k + ((v < 0.0) ? 5u : 4u);
            ltally[peak] = max(ltally[peak], m / dt);
            if (lq[LQ_WORDS * k + 2u] > 0.5 || m < abs(v)) {
                ltally[LT_WORDS * k + 6u] += 1.0;
            }
        } else {
            change += moved(k, end_scale(outlet_side ? link_u(k, 2u) : link_u(k, 3u)));
        }
    }
    lgain[e] = (change > 0.0) ? 1u : 0u;
    if (change == 0.0) return;

    float h_old = h[i];
    float inc = change / area[i];
    float h_new;
    if (pc.compensate > 0.5) {
        float lo_new;
        add_compensated(h_old, h_lo[i], inc, h_new, lo_new);
        h_lo[i] = lo_new;
    } else {
        h_new = max(h_old + inc, 0.0);
    }
    h[i] = h_new;
    // Water that leaves takes its momentum along, so the cell keeps its velocity.
    // Water that arrives brings none.
    if (change < 0.0) {
        float keep = (h_new < pc.dry_tol) ? 0.0 : h_new / h_old;
        hu[i] *= keep;
        hv[i] *= keep;
    }
}

"""

# One thread per end cell, after the gather: a cell a link wetted keeps its block live,
# and a cell that gained water bounds the next dt as a source cell does (see
# SOURCE_RESIDENT_GLSL). Depths are final here, so reading a neighbour is safe.
_LINK_BOUND_MAIN = """\
void main() {
    uint e = gl_GlobalInvocationID.x;
    if (e >= pc.num_ends) return;
    if (dt_buf_u[0] == 0u) return;
    uint i = lcell[e];
    float h_new = h[i];
    if (h_new < pc.dry_tol) return;
    blk[BLK_WORDS * block_of(i) + BLK_WET] = 1u;
    if (lgain[e] == 0u) return;
    float u = sqrt(hu[i] * hu[i] + hv[i] * hv[i]) / h_new;
    float lam = 0.0;
    for (uint k = cptr[i]; k < cptr[i + 1u]; ++k) {
        uint s = cidx[k];
        uint e_ = s >> 1;
        uint right = s & 1u;
        int nb = (right != 0u) ? ecL[e_] : ecR[e_];
        float c = sqrt(pc.g * max(0.0, h_new - edz[2u * e_ + right]));
        bool dry_side = nb >= 0 && h[nb] - edz[2u * e_ + 1u - right] < pc.dry_tol;
        lam += (u + (dry_side ? 2.0 : 1.0) * c) * elen[e_];
    }
    if (lam > 1e-30 && area[i] > 1e-10) {
        atomicMin(dt_buf_u[1], floatBitsToUint(pc.cfl_number * area[i] / lam));
    }
}

"""

_LINK_HEAD = _LINK_PRELUDE.replace("__WEIR_CB__", repr(LINK_WEIR_CB)).replace(
    "__ORIFICE_CH__", repr(LINK_ORIFICE_CH)
)
LINK_FLOW_GLSL = _LINK_HEAD + _SECTION_GLSL + _LINK_RATING_GLSL + _LINK_FLOW_MAIN
LINK_GATHER_GLSL = _LINK_HEAD + EFT_GLSL + _LINK_GATHER_MAIN
LINK_BOUND_GLSL = _LINK_HEAD + _LINK_BOUND_MAIN

# Drainage network: manholes, conduits and outfalls under the mesh, see
# ``docs/implementation/49-drainage-network/plan.md`` and ``inundation/network.py``,
# whose ``network_step`` with a ``Street`` is this arithmetic in float64. Five kernels
# after the links. Bindings: 0-18 shared; 19 the network's static words (conduits,
# nodes, each node's conduit ends, the cells nodes share water with and each one's
# nodes, at the offsets the push constants give); 20-23 the active set; 24 the
# compensated low word of the depth; 25-26 each cell's edges; 27 each conduit's flow,
# middle area, free-fall depth and this step's flow before the nodes scale it; 28 each
# node's volume (hi, lo) and depth; 29 each node's outflow scale this step; 30 each
# node's lateral inflow; 31 the tally; 32 each node's exchange this step (what its inlet
# asks of its street, then the net onto it); 33 which of the cells gained water.
#
# Heights are relative to a conduit's ``from`` node's invert, a node's own invert or its
# cell's bed, so no level is formed from an invert near 200 m. Each kernel reads what
# the one before wrote and writes only its own conduit's, node's or cell's words, and
# every sum runs in a fixed order: repeat runs are bit-identical. The volume moved
# through a conduit is formed once per end from the same words, so its two nodes change
# by the same float, and a node and its cell change by the same float too.
_NETWORK_PRELUDE = (
    """\
#version 450

layout(local_size_x = 256) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + """\
layout(set=0, binding=19) buffer NWORDS { uint  nw_u[];   };
layout(set=0, binding=24) buffer HLO    { float h_lo[];   };
layout(set=0, binding=25) buffer CPTR   { uint  cptr[];   };
layout(set=0, binding=26) buffer CIDX   { uint  cidx[];   };
layout(set=0, binding=27) buffer NQ     { float nq[];     };
layout(set=0, binding=28) buffer NV     { float nv[];     };
layout(set=0, binding=29) buffer NSCALE { float nscale[]; };
layout(set=0, binding=30) buffer NLAT   { float nlat[];   };
layout(set=0, binding=31) buffer NTALLY { float ntally[]; };
layout(set=0, binding=32) buffer NEX    { float nex[];    };
layout(set=0, binding=33) buffer NGAIN  { uint  ngain[];  };

layout(push_constant) uniform PC {
    uint  num_conduits;
    uint  num_nodes;
    uint  num_cells;
    uint  off_nodes;
    uint  off_ptr;
    uint  off_ent;
    uint  off_cell;
    uint  off_cptr;
    uint  off_cent;
    float g;
    float dry;
    float held_fraction;
    float cfl_number;
    float damping_froude;
    float dry_tol;
    float compensate;
    float surface_cfl;
    float flooding;
    float start_s;
} pc;

// Static words per conduit, from offset 0: from node, to node, flags (1 box, 2 flap),
// then rise, width, length, g n^2, ke_in, ke_out, the two ends' offsets above their
// nodes' inverts, the to node's invert above the from node's, slope from to to, slot
// width, n, and the depth up to which its conveyance rises.
const uint NC_WORDS = 16u;
const uint NC_BOX = 1u;
const uint NC_FLAP = 2u;
// Static words per node: flags (1 outfall, 2 staged, 4 cell outfall, 8 street inlet),
// shaft area, full depth, the volume it holds at its rim, its stage above its invert (a
// cell outfall: its cell's bed above its invert), the cell it shares water with (an
// index into the cell list; none for a free or stage outfall), its invert above its
// cell's bed, the inlet's perimeter and area, and its mesh cell.
const uint NN_WORDS = 10u;
const uint NN_OUTFALL = 1u;
const uint NN_STAGED = 2u;
const uint NN_CELL = 4u;
const uint NN_OPEN = 8u;
const uint NQ_WORDS = 4u;
const uint NV_WORDS = 3u;
// Tally per node: lateral inflow, returned onto the street, out through the outfall,
// taken from the street and seconds spent flooding, each (hi, lo), then the largest
// depth and when it first flooded (negative: never). After the nodes' words, each
// conduit's largest flow and fill.
const uint NT_WORDS = 12u;
const uint NT_PEAK = 10u;
const uint NT_FIRST = 11u;
const uint NP_WORDS = 2u;
const float INLET_WEIR = __INLET_WEIR__;
const float INLET_ORIFICE = __INLET_ORIFICE__;
const float TINY_AREA = 1e-12;
const uint BISECTIONS = 24u;
const uint DEPTH_ITERATIONS = 40u;
const float VOLUME_RTOL = 4e-7;

"""
)

_NETWORK_HELPERS_GLSL = """\
uint  nc_w(uint c, uint w) { return nw_u[NC_WORDS * c + w]; }
float nc_f(uint c, uint w) { return uintBitsToFloat(nw_u[NC_WORDS * c + w]); }
uint  nn_w(uint k, uint w) { return nw_u[pc.off_nodes + NN_WORDS * k + w]; }
float nn_f(uint k, uint w) { return uintBitsToFloat(nw_u[pc.off_nodes + NN_WORDS * k + w]); }
uint  nptr(uint k) { return nw_u[pc.off_ptr + k]; }
uint  nent(uint p) { return nw_u[pc.off_ent + p]; }
uint  ncell(uint e) { return nw_u[pc.off_cell + e]; }
uint  ncptr(uint e) { return nw_u[pc.off_cptr + e]; }
uint  ncent(uint p) { return nw_u[pc.off_cent + p]; }
bool  is_box(uint c) { return (nc_w(c, 2u) & NC_BOX) != 0u; }

// Section with a slot above the crown: the area grows by the slot's width, the
// surface width is the slot's, the radius the full conduit's.
void conduit_section(uint c, float depth, out float A, out float T, out float R) {
    float y = max(depth, 0.0);
    float rise = nc_f(c, 3u);
    section(is_box(c), rise, nc_f(c, 4u), y, A, T, R);
    float over = max(y - rise, 0.0);
    A += nc_f(c, 13u) * over;
    if (over > 0.0) T = nc_f(c, 13u);
}

float celerity(uint c, float A, float T) {
    return sqrt(pc.g * max(A, 0.0) / max(T, nc_f(c, 13u)));
}

void add_pair(inout float hi, inout float lo, float x) {
    float s, e, h, l;
    two_sum(hi, x, s, e);
    e += lo;
    two_sum(s, e, h, l);
    hi = h;
    lo = l;
}

"""

_NETWORK_DEPTHS_GLSL = """\
// Depth at which a conduit carries |q| at a Froude number of 1, at most its rise.
float critical_depth(uint c, float q) {
    if (q == 0.0) return 0.0;
    bool box = is_box(c);
    float rise = nc_f(c, 3u);
    float width = nc_f(c, 4u);
    float target = q * q / pc.g;
    float lo = 0.0;
    float hi = rise;
    for (uint i = 0u; i < BISECTIONS; ++i) {
        float mid = 0.5 * (lo + hi);
        float A, T, R;
        section(box, rise, width, mid, A, T, R);
        if (A * A * A >= target * T) hi = mid; else lo = mid;
    }
    return hi;
}

// Depth at which a conduit carries |q| in uniform flow down a slope; its rise where
// that is more than it can carry or the slope is not downhill.
float normal_depth(uint c, float q, float slope) {
    if (q == 0.0) return (slope > 0.0) ? 0.0 : nc_f(c, 3u);
    bool box = is_box(c);
    float rise = nc_f(c, 3u);
    float width = nc_f(c, 4u);
    float cap = nc_f(c, 15u);
    if (!(slope > 0.0)) return rise;
    float target = abs(q) * nc_f(c, 14u) / sqrt(slope);
    float A, T, R;
    section(box, rise, width, cap, A, T, R);
    if (A * pow(R, 2.0 / 3.0) <= target) return rise;
    float lo = 0.0;
    float hi = cap;
    for (uint i = 0u; i < BISECTIONS; ++i) {
        float mid = 0.5 * (lo + hi);
        section(box, rise, width, mid, A, T, R);
        if (A * pow(R, 2.0 / 3.0) >= target) hi = mid; else lo = mid;
    }
    return hi;
}

// Where the flow falls freely out of the end it leaves by: the lower of its critical
// and normal depths down the conduit in the flow's direction.
float fall_depth(uint c, float q) {
    float slope = nc_f(c, 12u);
    return min(critical_depth(c, q), normal_depth(c, q, (q >= 0.0) ? slope : -slope));
}

"""

# One thread per conduit: SWMM's momentum equation from the node depths the last step
# left, as ``network.conduit_flow``. The flow goes to word 3, before any node scales it;
# word 0 keeps the last step's until the settle kernel.
_NETWORK_CONDUIT_MAIN = """\
void main() {
    uint c = gl_GlobalInvocationID.x;
    if (c >= pc.num_conduits) return;
    if (dt_buf_u[0] == 0u) return;
    float dt = uintBitsToFloat(dt_buf_u[0]);
    uint a = nc_w(c, 0u);
    uint b = nc_w(c, 1u);
    float rise = nc_f(c, 3u);
    float L = nc_f(c, 5u);
    float z1 = nc_f(c, 9u);
    float z2 = nc_f(c, 11u) + nc_f(c, 10u);
    float H1 = nv[NV_WORDS * a + 2u];
    float H2 = nc_f(c, 11u) + nv[NV_WORDS * b + 2u];
    float y1 = max(H1 - z1, 0.0);
    float y2 = max(H2 - z2, 0.0);
    float h1 = max(H1, z1);
    float h2 = max(H2, z2);
    float q_old = nq[NQ_WORDS * c];
    float fall = nq[NQ_WORDS * c + 2u];
    if (q_old > 0.0 && y2 <= pc.dry) { y2 = fall; h2 = z2 + fall; }
    if (q_old < 0.0 && y1 <= pc.dry) { y1 = fall; h1 = z1 + fall; }

    float a1, t1, r1, a2, t2, r2, am, tm, rm;
    conduit_section(c, y1, a1, t1, r1);
    conduit_section(c, y2, a2, t2, r2);
    conduit_section(c, 0.5 * (y1 + y2), am, tm, rm);
    float v = (am > TINY_AREA) ? q_old / am : 0.0;
    bool full = y1 >= rise && y2 >= rise;
    float froude = abs(v) / max(celerity(c, am, tm), 1e-30);
    float sigma = clamp((1.0 - froude) / (1.0 - pc.damping_froude), 0.0, 1.0);
    bool down_head = (q_old > 0.0 && h1 >= h2) || (q_old < 0.0 && h2 >= h1);
    float rho = (!full && down_head) ? sigma : 1.0;
    float a_up = (q_old < 0.0) ? a2 : a1;
    float r_up = (q_old < 0.0) ? r2 : r1;
    float aw = a_up + (am - a_up) * rho;
    float rw = r_up + (rm - r_up) * rho;
    float dq1 = (rw > 0.0) ? dt * nc_f(c, 6u) * abs(v) / pow(rw, 4.0 / 3.0) : 0.0;
    float dq2 = dt * pc.g * aw * (h2 - h1) / L;
    float dq3 = 2.0 * v * (am - nq[NQ_WORDS * c + 1u]) * sigma;
    float dq4 = dt * v * v * (a2 - a1) / L * sigma;
    float s1 = (a1 > TINY_AREA) ? abs(q_old) / a1 : 0.0;
    float s2 = (a2 > TINY_AREA) ? abs(q_old) / a2 : 0.0;
    float dq5 = dt / (2.0 * L) * (nc_f(c, 7u) * s1 + nc_f(c, 8u) * s2);
    float q = (q_old - dq2 + dq3 + dq4) / (1.0 + dq1 + dq5);

    if ((q > 0.0 && y1 <= pc.dry) || (q < 0.0 && y2 <= pc.dry)) q = 0.0;
    if ((nc_w(c, 2u) & NC_FLAP) != 0u && q < 0.0) q = 0.0;

    // Normal flow limit, in whichever direction the conduit runs downhill.
    bool fwd = q > 0.0;
    float up_y = fwd ? y1 : y2;
    float dn_y = fwd ? y2 : y1;
    float up_a = fwd ? a1 : a2;
    float up_t = fwd ? t1 : t2;
    float up_r = fwd ? r1 : r2;
    float down = fwd ? nc_f(c, 12u) : -nc_f(c, 12u);
    float up_froude = (up_a > TINY_AREA)
        ? abs(q) / up_a / max(celerity(c, up_a, up_t), 1e-30) : 0.0;
    bool check = down > 0.0 && !full
        && (up_y < dn_y || (up_y > pc.dry && dn_y > pc.dry && up_froude >= 1.0));
    if (check) {
        float q_normal = up_a * pow(up_r, 2.0 / 3.0) * sqrt(down) / nc_f(c, 14u);
        q = sign(q) * min(abs(q), q_normal);
    }
    nq[NQ_WORDS * c + 3u] = q;
    nq[NQ_WORDS * c + 1u] = am;
}

"""

# What a node's inlet asks of its cell's street this step [m^3], and the most it may
# take, as ``network.street_inflow`` before the cell's nodes share its water.
_NETWORK_INLET_GLSL = """\
float inlet_asks(uint j, float dt, out float held) {
    uint i = nn_w(j, 9u);
    float crest = nn_f(j, 6u) + nn_f(j, 2u);
    float level = h[i];
    float over = level - crest;
    float drop = level - max(nn_f(j, 6u) + nv[NV_WORDS * j + 2u], crest);
    held = pc.held_fraction * area[i] * max(over, 0.0);
    if ((nn_w(j, 0u) & NN_OPEN) == 0u) return 0.0;
    if (!(over > pc.dry_tol) || !(drop > 0.0)) return 0.0;
    float rate = sqrt(2.0 * pc.g * drop);
    float perimeter = nn_f(j, 7u);
    float opening = nn_f(j, 8u);
    float weir = INLET_WEIR * perimeter * over * rate;
    float orifice = INLET_ORIFICE * opening * rate;
    float q = (perimeter > 0.0) ? ((opening > 0.0) ? min(weir, orifice) : weir) : orifice;
    return q * dt;
}

// What node k's inlet takes: the nodes of its cell are scaled down alike when they ask
// for more than it holds over the lowest of their rims.
float inlet_takes(uint k, float dt) {
    float held_k;
    float asked_k = inlet_asks(k, dt, held_k);
    if (asked_k == 0.0) return 0.0;
    uint e = nn_w(k, 5u);
    float total = 0.0;
    float most = 0.0;
    for (uint p = ncptr(e); p < ncptr(e + 1u); ++p) {
        uint j = ncent(p);
        float held_j;
        float asked_j = inlet_asks(j, dt, held_j);
        if (asked_j > 0.0) {
            total += asked_j;
            most = max(most, held_j);
        }
    }
    float scale = (total > most) ? most / total : 1.0;
    return min(asked_k * scale, held_k);
}

"""

# One thread per node: what its inlet takes from the street, then the share of its
# outflows it can give: at most held_fraction of its water and this step's inflow. A
# cell outfall gives at most held_fraction of its cell's water above its invert; a free
# or stage outfall gives whatever is asked.
_NETWORK_SCALE_MAIN = """\
void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_nodes) return;
    if (dt_buf_u[0] == 0u) return;
    float dt = uintBitsToFloat(dt_buf_u[0]);
    uint flags = nn_w(k, 0u);
    float taken = ((flags & NN_OPEN) != 0u) ? inlet_takes(k, dt) : 0.0;
    nex[2u * k] = taken;
    if ((flags & NN_OUTFALL) != 0u && (flags & NN_CELL) == 0u) { nscale[k] = 1.0; return; }
    float leaving = 0.0;
    for (uint p = nptr(k); p < nptr(k + 1u); ++p) {
        float q = nq[NQ_WORDS * (nent(p) >> 1) + 3u];
        if (((nent(p) & 1u) == 0u) ? (q > 0.0) : (q < 0.0)) leaving += abs(q);
    }
    float allowed;
    if ((flags & NN_OUTFALL) != 0u) {
        uint i = nn_w(k, 9u);
        allowed = pc.held_fraction * area[i] * max(h[i] - max(nn_f(k, 6u), 0.0), 0.0) / dt;
    } else {
        float volume = nv[NV_WORDS * k] + nv[NV_WORDS * k + 1u];
        allowed = pc.held_fraction * (volume / dt + nlat[k] + taken / dt);
    }
    nscale[k] = (leaving > allowed) ? allowed / leaving : 1.0;
}

"""

# A storage node's volume at a depth and its water surface there, as
# ``network.node_volume`` and ``network.node_surface``.
_NETWORK_STORAGE_GLSL = """\
float end_depth(uint k, uint p, float y) {
    uint c = nent(p) >> 1;
    return y - nc_f(c, ((nent(p) & 1u) != 0u) ? 10u : 9u);
}

float node_volume(uint k, float y) {
    float v = nn_f(k, 1u) * y;
    for (uint p = nptr(k); p < nptr(k + 1u); ++p) {
        float ye = end_depth(k, p, y);
        if (ye > 0.0) {
            uint c = nent(p) >> 1;
            float A, T, R;
            conduit_section(c, ye, A, T, R);
            v += 0.5 * nc_f(c, 5u) * A;
        }
    }
    return v;
}

float node_surface(uint k, float y) {
    float s = nn_f(k, 1u);
    for (uint p = nptr(k); p < nptr(k + 1u); ++p) {
        float ye = end_depth(k, p, y);
        if (ye > 0.0) {
            uint c = nent(p) >> 1;
            float A, T, R;
            conduit_section(c, ye, A, T, R);
            s += 0.5 * nc_f(c, 5u) * T;
        }
    }
    return s;
}

"""

# One thread per node: its volume changes by its lateral inflow and each conduit's
# volume, scaled by the node that conduit leaves; then it exchanges with its street as
# ``network.street_exchange``: it floods above its rim or the street's level over it,
# whichever is higher, takes at most what its inlet asks, and moves no more than brings
# the two levels together. The node changes by exactly the float its cell gets (word 1
# of its exchange). An outfall passes on what it is brought: a cell outfall
# onto its cell, any other out of the model.
_NETWORK_NODE_MAIN = """\
void tally(uint k, uint w, float x) {
    float hi = ntally[NT_WORDS * k + w];
    float lo = ntally[NT_WORDS * k + w + 1u];
    add_pair(hi, lo, x);
    ntally[NT_WORDS * k + w] = hi;
    ntally[NT_WORDS * k + w + 1u] = lo;
}

// Net onto the street: returned when positive, taken when negative.
void tally_street(uint k, float onto) {
    if (onto > 0.0) tally(k, 2u, onto); else if (onto < 0.0) tally(k, 6u, -onto);
}

void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.num_nodes) return;
    if (dt_buf_u[0] == 0u) return;
    float dt = uintBitsToFloat(dt_buf_u[0]);
    uint flags = nn_w(k, 0u);
    bool outfall = (flags & NN_OUTFALL) != 0u;
    float hi = nv[NV_WORDS * k];
    float lo = nv[NV_WORDS * k + 1u];
    float passed_hi = 0.0;
    float passed_lo = 0.0;
    float inflow = dt * nlat[k];
    if (inflow != 0.0) {
        tally(k, 0u, inflow);
        if (outfall) add_pair(passed_hi, passed_lo, inflow); else add_pair(hi, lo, inflow);
    }
    for (uint p = nptr(k); p < nptr(k + 1u); ++p) {
        uint c = nent(p) >> 1;
        float q = nq[NQ_WORDS * c + 3u];
        if (q == 0.0) continue;
        uint up = (q > 0.0) ? nc_w(c, 0u) : nc_w(c, 1u);
        float moved = dt * (q * nscale[up]);
        float term = ((nent(p) & 1u) != 0u) ? moved : -moved;
        if (outfall) add_pair(passed_hi, passed_lo, term); else add_pair(hi, lo, term);
    }
    if (outfall) {
        float passed = passed_hi + passed_lo;
        if ((flags & NN_CELL) != 0u) {
            nex[2u * k + 1u] = passed;
            tally_street(k, passed);
        } else {
            nex[2u * k + 1u] = 0.0;
            tally(k, 4u, passed_hi);
            tally(k, 4u, passed_lo);
        }
        return;
    }
    uint i = nn_w(k, 9u);
    float over = max(h[i] - (nn_f(k, 6u) + nn_f(k, 2u)), 0.0);
    float brim = nn_f(k, 3u);
    float share = 1.0;
    if (over > 0.0) {
        float y = nn_f(k, 2u) + over;
        uint e = nn_w(k, 5u);
        float cell_area = area[i] / float(ncptr(e + 1u) - ncptr(e));
        brim = node_volume(k, y);
        share = cell_area / (cell_area + node_surface(k, y));
    }
    float volume = hi + lo;
    float surplus = volume - brim;
    // Never takes less than it needs to stay above empty.
    float onto = (surplus >= 0.0) ? surplus * share
        : -min(nex[2u * k], max(-surplus * share, -volume));
    if (onto != 0.0) add_pair(hi, lo, -onto);
    nex[2u * k + 1u] = onto;
    if (onto > pc.flooding * dt) {
        tally(k, 8u, dt);
        uint first = NT_WORDS * k + NT_FIRST;
        if (ntally[first] < 0.0) ntally[first] = pc.start_s + uintBitsToFloat(dt_buf_u[2]);
    }
    tally_street(k, onto);
    nv[NV_WORDS * k] = hi;
    nv[NV_WORDS * k + 1u] = lo;
}

"""

# One dispatch, three jobs that read nothing another of them writes. One thread per
# cell that shares water with nodes: its depth changes once by what its nodes gave it
# and took from it, summed in node order, as the link gather changes a cell; water that
# leaves takes its momentum along, water that arrives brings none. Then one per
# conduit: its flow scaled as the nodes scaled it, the free-fall depth it stands at and
# its peak. Then one per storage node: its depth from its volume (Newton on its surface,
# kept in a halving bracket) and its peak. An outfall's depth waits for the bound kernel,
# which has the final flows and cell levels.
_NETWORK_SETTLE_MAIN = """\
void gather(uint e) {
    uint i = ncell(e);
    float change = 0.0;
    for (uint p = ncptr(e); p < ncptr(e + 1u); ++p) {
        change += nex[2u * ncent(p) + 1u];
    }
    ngain[e] = (change > 0.0) ? 1u : 0u;
    if (change == 0.0) return;
    float h_old = h[i];
    float inc = change / area[i];
    float h_new;
    if (pc.compensate > 0.5) {
        float lo_new;
        add_compensated(h_old, h_lo[i], inc, h_new, lo_new);
        h_lo[i] = lo_new;
    } else {
        h_new = max(h_old + inc, 0.0);
    }
    h[i] = h_new;
    if (change < 0.0) {
        float keep = (h_new < pc.dry_tol) ? 0.0 : h_new / h_old;
        hu[i] *= keep;
        hv[i] *= keep;
    }
}

void finish(uint c) {
    float q = nq[NQ_WORDS * c + 3u];
    uint up = (q > 0.0) ? nc_w(c, 0u) : nc_w(c, 1u);
    q = q * nscale[up];
    nq[NQ_WORDS * c] = q;
    nq[NQ_WORDS * c + 2u] = fall_depth(c, q);
    uint peak = NT_WORDS * pc.num_nodes + NP_WORDS * c;
    ntally[peak] = max(ntally[peak], abs(q));
}

void storage_depth(uint k) {
    if ((nn_w(k, 0u) & NN_OUTFALL) != 0u) return;
    float volume = nv[NV_WORDS * k] + nv[NV_WORDS * k + 1u];
    float full = nn_f(k, 2u);
    float lo = 0.0;
    // Above the rim the shaft goes on; no surface is smaller than the shaft's.
    float hi = full + max(volume - nn_f(k, 3u), 0.0) / nn_f(k, 1u);
    float y = clamp(nv[NV_WORDS * k + 2u], 0.0, hi);
    float tol = VOLUME_RTOL * max(volume, nn_f(k, 1u) * full);
    for (uint i = 0u; i < DEPTH_ITERATIONS; ++i) {
        float miss = node_volume(k, y) - volume;
        if (abs(miss) <= tol) break;
        if (miss > 0.0) hi = y; else lo = y;
        float newton = y - miss / node_surface(k, y);
        y = (newton > lo && newton < hi) ? newton : 0.5 * (lo + hi);
    }
    nv[NV_WORDS * k + 2u] = y;
    uint peak = NT_WORDS * k + NT_PEAK;
    ntally[peak] = max(ntally[peak], y);
}

void main() {
    uint t = gl_GlobalInvocationID.x;
    if (dt_buf_u[0] == 0u) return;
    if (t < pc.num_cells) { gather(t); return; }
    t -= pc.num_cells;
    if (t < pc.num_conduits) { finish(t); return; }
    t -= pc.num_conduits;
    if (t < pc.num_nodes) storage_depth(t);
}

"""

# Last, one thread per conduit and then one per cell. A conduit: the depth of an
# outfall at either end, from the conduit's final flow and its stage (a cell outfall's
# is its cell's level); then the longest next step it allows, cfl_number of the time a
# wave and the flow take to cross it, into its own dt slot (binding 17 word 3), which
# step_control applies after the surface's bound and its dry fallback. A cell: one the
# network wetted keeps its block live, and one that gained water bounds the surface's
# next dt as a link's end cell does. Depths are final here, so reading a neighbour is
# safe; an outfall ends one conduit, so one thread writes its depth.
_NETWORK_BOUND_MAIN = """\
float outfall_depth(uint k, uint c, bool at_to) {
    uint flags = nn_w(k, 0u);
    float q = nq[NQ_WORDS * c];
    float toward = at_to ? q : -q;
    float level = nc_f(c, at_to ? 10u : 9u) + ((toward > 0.0) ? nq[NQ_WORDS * c + 2u] : 0.0);
    if ((flags & NN_CELL) != 0u) {
        level = max(level, nn_f(k, 4u) + h[nn_w(k, 9u)]);
    } else if ((flags & NN_STAGED) != 0u) {
        level = max(level, nn_f(k, 4u));
    }
    return max(level, 0.0);
}

float end_node_depth(uint k, uint c, bool at_to) {
    if ((nn_w(k, 0u) & NN_OUTFALL) == 0u) return nv[NV_WORDS * k + 2u];
    float y = outfall_depth(k, c, at_to);
    nv[NV_WORDS * k + 2u] = y;
    uint peak = NT_WORDS * k + NT_PEAK;
    ntally[peak] = max(ntally[peak], y);
    return y;
}

void conduit_bound(uint c) {
    float y1 = max(end_node_depth(nc_w(c, 0u), c, false) - nc_f(c, 9u), 0.0);
    float y2 = max(end_node_depth(nc_w(c, 1u), c, true) - nc_f(c, 10u), 0.0);
    float A, T, R, Af, Tf, Rf;
    conduit_section(c, 0.5 * (y1 + y2), A, T, R);
    uint fill = NT_WORDS * pc.num_nodes + NP_WORDS * c + 1u;
    ntally[fill] = max(ntally[fill], min(0.5 * (y1 + y2) / nc_f(c, 3u), 1.0));
    conduit_section(c, pc.dry, Af, Tf, Rf);
    if (!(A > Af)) { A = Af; T = Tf; }
    float speed = abs(nq[NQ_WORDS * c]) / A + celerity(c, A, T);
    atomicMin(dt_buf_u[3], floatBitsToUint(pc.cfl_number * nc_f(c, 5u) / speed));
}

void cell_bound(uint e) {
    uint i = ncell(e);
    float h_new = h[i];
    if (h_new < pc.dry_tol) return;
    blk[BLK_WORDS * block_of(i) + BLK_WET] = 1u;
    if (ngain[e] == 0u) return;
    float u = sqrt(hu[i] * hu[i] + hv[i] * hv[i]) / h_new;
    float lam = 0.0;
    for (uint k = cptr[i]; k < cptr[i + 1u]; ++k) {
        uint s = cidx[k];
        uint e_ = s >> 1;
        uint right = s & 1u;
        int nb = (right != 0u) ? ecL[e_] : ecR[e_];
        float c = sqrt(pc.g * max(0.0, h_new - edz[2u * e_ + right]));
        bool dry_side = nb >= 0 && h[nb] - edz[2u * e_ + 1u - right] < pc.dry_tol;
        lam += (u + (dry_side ? 2.0 : 1.0) * c) * elen[e_];
    }
    if (lam > 1e-30 && area[i] > 1e-10) {
        atomicMin(dt_buf_u[1], floatBitsToUint(pc.surface_cfl * area[i] / lam));
    }
}

void main() {
    uint t = gl_GlobalInvocationID.x;
    if (dt_buf_u[0] == 0u) return;
    if (t < pc.num_conduits) {
        conduit_bound(t);
    } else if (t - pc.num_conduits < pc.num_cells) {
        cell_bound(t - pc.num_conduits);
    }
}

"""

_NETWORK_HEAD = (
    _NETWORK_PRELUDE.replace("__INLET_WEIR__", repr(NETWORK_INLET_WEIR)).replace(
        "__INLET_ORIFICE__", repr(NETWORK_INLET_ORIFICE)
    )
    + EFT_GLSL
    + _SECTION_GLSL
    + _NETWORK_HELPERS_GLSL
)
NETWORK_CONDUIT_GLSL = _NETWORK_HEAD + _NETWORK_CONDUIT_MAIN
NETWORK_SCALE_GLSL = _NETWORK_HEAD + _NETWORK_INLET_GLSL + _NETWORK_SCALE_MAIN
NETWORK_NODE_GLSL = _NETWORK_HEAD + _NETWORK_STORAGE_GLSL + _NETWORK_NODE_MAIN
NETWORK_SETTLE_GLSL = (
    _NETWORK_HEAD + _NETWORK_DEPTHS_GLSL + _NETWORK_STORAGE_GLSL + _NETWORK_SETTLE_MAIN
)
NETWORK_BOUND_GLSL = _NETWORK_HEAD + _NETWORK_BOUND_MAIN

# Start of a run: set each block's wet flag from the current state (wet or
# nonzero momentum), or, with the active set off, mark every block active.
# One thread per block.
BLOCK_MARK_GLSL = (
    """\
#version 450

layout(local_size_x = 64) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + """\
layout(push_constant) uniform PC {
    uint  num_cells;
    uint  num_blocks;
    float dry_tol;
    float all_active;
} pc;

void main() {
    uint b = gl_GlobalInvocationID.x;
    if (b >= pc.num_blocks) return;
    if (pc.all_active > 0.5) {
        blk[BLK_WORDS * b + BLK_WET] = 0u;
        blk[BLK_WORDS * b + BLK_ACTIVE] = 1u;
        return;
    }
    uint first = b << 8;
    uint last = min(first + 256u, pc.num_cells);
    uint live = 0u;
    for (uint i = first; i < last; ++i) {
        if (h[i] >= pc.dry_tol || hu[i] != 0.0 || hv[i] != 0.0) { live = 1u; break; }
    }
    blk[BLK_WORDS * b + BLK_WET] = live;
}

"""
)

# Active blocks for the next step: a block is active if it or any block in its
# two-ring is marked. Runs after the corrector and the sources; a no-op step
# (dt == 0) changed nothing, so it keeps the flags. The prologue forces it.
BLOCK_DILATE_GLSL = (
    """\
#version 450

layout(local_size_x = 64) in;

"""
    + _BINDINGS
    + _ACTIVE_BINDINGS
    + """\
layout(push_constant) uniform PC {
    uint  num_blocks;
    float force;
} pc;

void main() {
    uint b = gl_GlobalInvocationID.x;
    if (b >= pc.num_blocks) return;
    if (pc.force < 0.5 && dt_buf_u[0] == 0u) return;
    uint v = blk[BLK_WORDS * b + BLK_WET] | blk[BLK_WORDS * b + BLK_FORCED];
    for (uint k = bptr[b]; v == 0u && k < bptr[b + 1u]; ++k) {
        v = blk[BLK_WORDS * bidx[k] + BLK_WET] | blk[BLK_WORDS * bidx[k] + BLK_FORCED];
    }
    blk[BLK_WORDS * b + BLK_ACTIVE] = v;
}

"""
)

# Control block layout; the host mirrors it as a numpy structured dtype
# (``RESIDENT_CTRL_DTYPE`` in gpu_resident_batch.py). Host-written fields:
# stop_ticks, dt_max_ticks, dry_dt_ticks, cfl_safety, origin_ticks. Mode 0 (start of a run)
# takes the CFL bound from a prologue reduction in dt slot 0; mode 1 (after a
# step) advances the clock and takes the bound from slot 1; mode 2 (new output
# window) re-plans from the last bound without advancing.
STEP_CONTROL_GLSL = (
    """\
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 1) in;

"""
    + _BINDINGS
    + """\
layout(std430, set=0, binding=19) buffer CTRL {
    uint64_t now_ticks;
    uint64_t stop_ticks;
    uint64_t steps;
    uint     dt_ticks;
    uint     dt_max_ticks;
    uint     dry_dt_ticks;
    float    last_raw;
    float    cfl_safety;
    float    last_network;
    uint64_t origin_ticks;
} ctrl;

layout(push_constant) uniform PC {
    float mode;
} pc;

const float TICKS_PER_SECOND = 1048576.0;
const float DT_SENTINEL      = 1e30;

void main() {
    float raw;
    if (pc.mode < 0.5) {
        raw = uintBitsToFloat(dt_buf_u[0]);
        ctrl.last_raw = raw;
    } else if (pc.mode < 1.5) {
        uint done = ctrl.dt_ticks;
        ctrl.now_ticks += uint64_t(done);
        if (done > 0u) {
            ctrl.steps += 1ul;
            raw = uintBitsToFloat(dt_buf_u[1]);
            ctrl.last_raw = raw;
            ctrl.last_network = uintBitsToFloat(dt_buf_u[3]);
        } else {
            // A no-op step computed no CFL bound; keep the last real one.
            raw = ctrl.last_raw;
        }
    } else {
        raw = ctrl.last_raw;
    }
    // The drainage network's own bound (NETWORK_BOUND_GLSL), sentinel without one.
    float network = ctrl.last_network;

    uint64_t remaining =
        (ctrl.stop_ticks > ctrl.now_ticks) ? ctrl.stop_ticks - ctrl.now_ticks : 0ul;

    uint ticks;
    if (remaining == 0ul || raw < 1e-10) {
        // Window done, or a degenerate bound: the host sees no progress.
        ticks = 0u;
    } else if (raw >= 1e10) {
        // No wet edge anywhere: fall back to the configured dry-domain dt.
        ticks = ctrl.dry_dt_ticks;
    } else {
        float cap = float(ctrl.dt_max_ticks) / TICKS_PER_SECOND;
        ticks = uint(min(raw * ctrl.cfl_safety, cap) * TICKS_PER_SECOND);
    }
    ticks = min(ticks, ctrl.dt_max_ticks);
    if (ticks > 0u && network > 0.0 && network < 1e10) {
        // The network only ever shortens the surface's step, its dry fallback included.
        // Zero (a control block not yet written) or the sentinel: no network bound.
        uint cap_ticks = uint(min(network, float(ctrl.dt_max_ticks) / TICKS_PER_SECOND)
                              * TICKS_PER_SECOND);
        ticks = min(ticks, max(cap_ticks, 1u));
    }
    if (uint64_t(ticks) > remaining) { ticks = uint(remaining); }

    ctrl.dt_ticks = ticks;
    dt_buf_u[0] = floatBitsToUint(float(ticks) / TICKS_PER_SECOND);
    dt_buf_u[1] = floatBitsToUint(DT_SENTINEL);
    dt_buf_u[3] = floatBitsToUint(DT_SENTINEL);
    // The open ghosts' clock, in float32: ~1e-7 relative, plenty for a level's
    // ramp. Split in 32-bit halves, so no 64-bit float or conversion is needed
    // (MoltenVK has no float64).
    uint64_t since =
        (ctrl.now_ticks > ctrl.origin_ticks) ? ctrl.now_ticks - ctrl.origin_ticks : 0ul;
    float since_s = (float(uint(since >> 32)) * 4294967296.0 + float(uint(since & 0xFFFFFFFFul)))
                    / TICKS_PER_SECOND;
    dt_buf_u[2] = floatBitsToUint(since_s);
}

"""
)

# Start-of-run check that the compiler kept the error-free arithmetic: the error
# term of 1 + 1e-9 must survive. Fast math folds it to zero.
EFT_PROBE_GLSL = (
    """\
#version 450

layout(local_size_x = 1) in;

layout(set=0, binding=0) buffer V { float v[]; };

"""
    + EFT_GLSL
    + """
void main() {
    float s, e;
    two_sum(v[0], v[1], s, e);
    v[2] = e;
}

"""
)

__all__ = [
    "BLOCK_DILATE_GLSL",
    "BLOCK_MARK_GLSL",
    "CFL_EDGE_GATHER_GLSL",
    "CFL_GATHER_GLSL",
    "EFT_PROBE_GLSL",
    "FLUX_RESIDENT_GATHER_GLSL",
    "FLUX_RESIDENT_GLSL",
    "INFILTRATION_RESIDENT_GLSL",
    "LINK_BOUND_GLSL",
    "LINK_FLOW_GLSL",
    "LINK_GATHER_GLSL",
    "LONG_GATHER_GLSL",
    "NETWORK_BOUND_GLSL",
    "NETWORK_CONDUIT_GLSL",
    "NETWORK_NODE_GLSL",
    "NETWORK_SCALE_GLSL",
    "NETWORK_SETTLE_GLSL",
    "SOURCE_RESIDENT_GLSL",
    "STEP_CONTROL_GLSL",
    "UPDATE_RESIDENT_COMP_GLSL",
    "UPDATE_RESIDENT_GATHER_COMP_GLSL",
    "UPDATE_RESIDENT_GATHER_GLSL",
    "UPDATE_RESIDENT_GLSL",
]
