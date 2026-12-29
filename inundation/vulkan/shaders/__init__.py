"""GLSL compute shader compilation helpers for the SWE solver."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .cfl import (
    CFL_ACCUM_GLSL,
    CFL_REDUCE_GLSL,
    DT_RESET_GLSL,
)
from .flux import FLUX_GLSL, with_flux
from .resident import (
    BLOCK_DILATE_GLSL,
    BLOCK_MARK_GLSL,
    CFL_EDGE_GATHER_GLSL,
    CFL_GATHER_GLSL,
    EFT_PROBE_GLSL,
    FLUX_RESIDENT_GATHER_GLSL,
    FLUX_RESIDENT_GLSL,
    FLUX_RESIDENT_MUSCL_GLSL,
    FUSED_MUSCL_COMP_GLSL,
    FUSED_MUSCL_GLSL,
    FUSED_RESIDENT_COMP_GLSL,
    FUSED_RESIDENT_GLSL,
    GRADIENT_HANCOCK_GLSL,
    GRADIENT_RESIDENT_GLSL,
    INFILTRATION_RESIDENT_GLSL,
    LINK_BOUND_GLSL,
    LINK_FLOW_GLSL,
    LINK_GATHER_GLSL,
    LONG_GATHER_GLSL,
    NETWORK_BOUND_GLSL,
    NETWORK_CONDUIT_GLSL,
    NETWORK_NODE_GLSL,
    NETWORK_SCALE_GLSL,
    NETWORK_SETTLE_GLSL,
    SOURCE_BOUND_GLSL,
    SOURCE_RESIDENT_GLSL,
    STEP_CONTROL_GLSL,
    TALLY_RESIDENT_GLSL,
    UPDATE_RESIDENT_COMP_GLSL,
    UPDATE_RESIDENT_GATHER_COMP_GLSL,
    UPDATE_RESIDENT_GATHER_GLSL,
    UPDATE_RESIDENT_GLSL,
    with_eddy,
)
from .source import SOURCE_GLSL
from .update import UPDATE_GLSL


def compile_glsl(glsl_src: str, label: str) -> bytes:
    """Compile GLSL compute shader source to SPIR-V bytes."""
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        raise RuntimeError("glslangValidator not found. Install with: brew install glslang")

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, f"{label}.comp")
        spv_path = os.path.join(tmpdir, f"{label}.spv")

        with open(src_path, "w") as fh:
            fh.write(glsl_src)

        result = subprocess.run(  # noqa: S603
            [glslang, "--target-env", "vulkan1.0", "-V", "-o", spv_path, src_path],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Compiler failed for {label}:\n{result.stdout}\n{result.stderr}")

        with open(spv_path, "rb") as fh:
            return fh.read()


def compile_all(flux: str = "hllc", eddy_alpha: float = 0.0) -> dict[str, bytes]:
    """Compile all SWE compute shaders and return label->SPIR-V map.

    ``flux`` is the face flux of every kernel, one of tuning.FLUXES;
    ``eddy_alpha`` the coefficient of the resident kernels' eddy viscosity, 0 for none.
    """
    sources = {
        "flux": FLUX_GLSL,
        "update": UPDATE_GLSL,
        "cfl_accum": CFL_ACCUM_GLSL,
        "cfl_reduce": CFL_REDUCE_GLSL,
        "dt_reset": DT_RESET_GLSL,
        "flux_resident": FLUX_RESIDENT_GLSL,
        "update_resident": UPDATE_RESIDENT_GLSL,
        "source_resident": SOURCE_RESIDENT_GLSL,
        "step_control": STEP_CONTROL_GLSL,
        "block_mark": BLOCK_MARK_GLSL,
        "block_dilate": BLOCK_DILATE_GLSL,
        "flux_resident_gather": FLUX_RESIDENT_GATHER_GLSL,
        "flux_resident_muscl": FLUX_RESIDENT_MUSCL_GLSL,
        "gradient_resident": GRADIENT_RESIDENT_GLSL,
        "gradient_hancock": GRADIENT_HANCOCK_GLSL,
        "update_resident_gather": UPDATE_RESIDENT_GATHER_GLSL,
        "update_resident_comp": UPDATE_RESIDENT_COMP_GLSL,
        "update_resident_gather_comp": UPDATE_RESIDENT_GATHER_COMP_GLSL,
        "cfl_edge_gather": CFL_EDGE_GATHER_GLSL,
        "cfl_gather": CFL_GATHER_GLSL,
        "eft_probe": EFT_PROBE_GLSL,
        "tally_resident": TALLY_RESIDENT_GLSL,
        "infiltration_resident": INFILTRATION_RESIDENT_GLSL,
        "link_flow": LINK_FLOW_GLSL,
        "link_gather": LINK_GATHER_GLSL,
        "link_bound": LINK_BOUND_GLSL,
        "long_gather": LONG_GATHER_GLSL,
        "network_conduit": NETWORK_CONDUIT_GLSL,
        "network_scale": NETWORK_SCALE_GLSL,
        "network_node": NETWORK_NODE_GLSL,
        "network_settle": NETWORK_SETTLE_GLSL,
        "network_bound": NETWORK_BOUND_GLSL,
        "source_bound": SOURCE_BOUND_GLSL,
        "fused_resident": FUSED_RESIDENT_GLSL,
        "fused_resident_comp": FUSED_RESIDENT_COMP_GLSL,
        "fused_muscl": FUSED_MUSCL_GLSL,
        "fused_muscl_comp": FUSED_MUSCL_COMP_GLSL,
    }

    def compile_one(key: str) -> bytes:
        return compile_glsl(with_eddy(with_flux(sources[key], flux), eddy_alpha), f"{key}_kernel")

    with ThreadPoolExecutor() as pool:
        return dict(zip(sources, pool.map(compile_one, sources), strict=True))


__all__ = [
    "BLOCK_DILATE_GLSL",
    "BLOCK_MARK_GLSL",
    "CFL_ACCUM_GLSL",
    "CFL_EDGE_GATHER_GLSL",
    "CFL_GATHER_GLSL",
    "CFL_REDUCE_GLSL",
    "DT_RESET_GLSL",
    "EFT_PROBE_GLSL",
    "FLUX_GLSL",
    "FLUX_RESIDENT_GATHER_GLSL",
    "FLUX_RESIDENT_GLSL",
    "FLUX_RESIDENT_MUSCL_GLSL",
    "FUSED_MUSCL_COMP_GLSL",
    "FUSED_MUSCL_GLSL",
    "FUSED_RESIDENT_COMP_GLSL",
    "FUSED_RESIDENT_GLSL",
    "GRADIENT_HANCOCK_GLSL",
    "GRADIENT_RESIDENT_GLSL",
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
    "SOURCE_BOUND_GLSL",
    "SOURCE_GLSL",
    "SOURCE_RESIDENT_GLSL",
    "STEP_CONTROL_GLSL",
    "TALLY_RESIDENT_GLSL",
    "UPDATE_GLSL",
    "UPDATE_RESIDENT_COMP_GLSL",
    "UPDATE_RESIDENT_GATHER_COMP_GLSL",
    "UPDATE_RESIDENT_GATHER_GLSL",
    "UPDATE_RESIDENT_GLSL",
    "compile_all",
    "compile_glsl",
]
