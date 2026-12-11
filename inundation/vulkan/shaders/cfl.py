"""CFL and time-control shader sources for SWE solver."""

from .flux import (
    ATMOSPHERE_GLSL,
    HLLC_GLSL,
    OPEN_BINDINGS,
    OPEN_GHOST_GLSL,
    RUN_CLOCK_HOST_CFL_GLSL,
    atmosphere_binding,
)

CFL_ACCUM_GLSL = (
    """\
#version 450
#extension GL_EXT_shader_atomic_float : require

layout(local_size_x = 256) in;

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
layout(set=0, binding=17) buffer DTBUF  { float dt_buf[]; };
layout(set=0, binding=18) buffer CFLSC  { float cfl_scratch[]; };
"""
    + OPEN_BINDINGS
    + atmosphere_binding(20)
    + """
layout(push_constant) uniform PC {
    uint  num_edges;
    float dt;
    float g;
    float dry_tol;
    float cfl_number;
} pc;

"""
    + HLLC_GLSL
    + RUN_CLOCK_HOST_CFL_GLSL
    + ATMOSPHERE_GLSL
    + OPEN_GHOST_GLSL
    + """\
void main() {
    uint eid = gl_GlobalInvocationID.x;
    if (eid >= pc.num_edges) return;

    int   cL  = ecL[eid];
    int   cR  = ecR[eid];
    float nx_ = enx[eid];
    float ny_ = eny[eid];
    float len = elen[eid];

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
    // A fully dry edge carries no flux and no CFL constraint, as in the flux
    // kernels: a cell whose edges are all dry gets no dt estimate at all.
    if (hL < pc.dry_tol && hR < pc.dry_tol && !open_forced(cR)) return;

    float dzL = edz[2u * eid];
    float dzR = edz[2u * eid + 1u];
    // The steps the flux sees: the bed raised by the pressure head.
    pressure_steps(cL, cR, dzL, dzR);
    float contrib = wave_bound(hL, huL, hvL, dzL, hR, huR, hvR, dzR, nx_, ny_) * len;
    atomicAdd(cfl_scratch[cL], contrib);
    if (cR >= 0) { atomicAdd(cfl_scratch[cR], contrib); }
}

"""
)

CFL_REDUCE_GLSL = """\
#version 450

layout(local_size_x = 256) in;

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

layout(push_constant) uniform PC {
    uint  num_cells;
    float dt;
    float g;
    float dry_tol;
    float cfl_number;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_cells) return;

    float lam = cfl_scratch[i];
    cfl_scratch[i] = 0.0;

    // Skip degenerate cells (near-zero area) to avoid clamping dt to zero
    if (lam > 1e-30 && area[i] > 1e-10) {
        float dt_i = pc.cfl_number * area[i] / lam;
        atomicMin(dt_buf_u[0], floatBitsToUint(dt_i));
    }
}

"""

DT_RESET_GLSL = """\
#version 450

layout(local_size_x = 1) in;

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

layout(push_constant) uniform PC {
    float sentinel;
    float clock;
    float _pad1;
    float _pad2;
} pc;

void main() {
    dt_buf_u[0] = floatBitsToUint(pc.sentinel);
    // The open ghosts' and the forcing's clock for the CFL kernels that follow:
    // zero at the start of a run, the time reached when a stall recomputes the
    // bound mid-run. step_control keeps it from there.
    dt_buf_u[2] = floatBitsToUint(pc.clock);
}

"""
