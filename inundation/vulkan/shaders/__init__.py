"""GLSL compute shader compilation helpers for the SWE solver."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

from .cfl import (
    CFL_ACCUM_GLSL,
    CFL_REDUCE_GLSL,
    DT_RESET_GLSL,
)
from .flux import FLUX_GLSL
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


def compile_all() -> dict[str, bytes]:
    """Compile all SWE compute shaders and return label->SPIR-V map."""
    return {
        "flux": compile_glsl(FLUX_GLSL, "flux_kernel"),
        "update": compile_glsl(UPDATE_GLSL, "update_kernel"),
        "cfl_accum": compile_glsl(CFL_ACCUM_GLSL, "cfl_accum_kernel"),
        "cfl_reduce": compile_glsl(CFL_REDUCE_GLSL, "cfl_reduce_kernel"),
        "dt_reset": compile_glsl(DT_RESET_GLSL, "dt_reset_kernel"),
        "flux_resident": compile_glsl(FLUX_RESIDENT_GLSL, "flux_resident_kernel"),
        "update_resident": compile_glsl(UPDATE_RESIDENT_GLSL, "update_resident_kernel"),
        "source_resident": compile_glsl(SOURCE_RESIDENT_GLSL, "source_resident_kernel"),
        "step_control": compile_glsl(STEP_CONTROL_GLSL, "step_control_kernel"),
        "block_mark": compile_glsl(BLOCK_MARK_GLSL, "block_mark_kernel"),
        "block_dilate": compile_glsl(BLOCK_DILATE_GLSL, "block_dilate_kernel"),
        "flux_resident_gather": compile_glsl(
            FLUX_RESIDENT_GATHER_GLSL, "flux_resident_gather_kernel"
        ),
        "flux_resident_muscl": compile_glsl(FLUX_RESIDENT_MUSCL_GLSL, "flux_resident_muscl_kernel"),
        "gradient_resident": compile_glsl(GRADIENT_RESIDENT_GLSL, "gradient_resident_kernel"),
        "gradient_hancock": compile_glsl(GRADIENT_HANCOCK_GLSL, "gradient_hancock_kernel"),
        "update_resident_gather": compile_glsl(
            UPDATE_RESIDENT_GATHER_GLSL, "update_resident_gather_kernel"
        ),
        "update_resident_comp": compile_glsl(
            UPDATE_RESIDENT_COMP_GLSL, "update_resident_comp_kernel"
        ),
        "update_resident_gather_comp": compile_glsl(
            UPDATE_RESIDENT_GATHER_COMP_GLSL, "update_resident_gather_comp_kernel"
        ),
        "cfl_edge_gather": compile_glsl(CFL_EDGE_GATHER_GLSL, "cfl_edge_gather_kernel"),
        "cfl_gather": compile_glsl(CFL_GATHER_GLSL, "cfl_gather_kernel"),
        "eft_probe": compile_glsl(EFT_PROBE_GLSL, "eft_probe_kernel"),
        "tally_resident": compile_glsl(TALLY_RESIDENT_GLSL, "tally_resident_kernel"),
        "infiltration_resident": compile_glsl(
            INFILTRATION_RESIDENT_GLSL, "infiltration_resident_kernel"
        ),
        "link_flow": compile_glsl(LINK_FLOW_GLSL, "link_flow_kernel"),
        "link_gather": compile_glsl(LINK_GATHER_GLSL, "link_gather_kernel"),
        "link_bound": compile_glsl(LINK_BOUND_GLSL, "link_bound_kernel"),
        "long_gather": compile_glsl(LONG_GATHER_GLSL, "long_gather_kernel"),
        "network_conduit": compile_glsl(NETWORK_CONDUIT_GLSL, "network_conduit_kernel"),
        "network_scale": compile_glsl(NETWORK_SCALE_GLSL, "network_scale_kernel"),
        "network_node": compile_glsl(NETWORK_NODE_GLSL, "network_node_kernel"),
        "network_settle": compile_glsl(NETWORK_SETTLE_GLSL, "network_settle_kernel"),
        "network_bound": compile_glsl(NETWORK_BOUND_GLSL, "network_bound_kernel"),
        "source_bound": compile_glsl(SOURCE_BOUND_GLSL, "source_bound_kernel"),
        "fused_resident": compile_glsl(FUSED_RESIDENT_GLSL, "fused_resident_kernel"),
        "fused_resident_comp": compile_glsl(FUSED_RESIDENT_COMP_GLSL, "fused_resident_comp_kernel"),
        "fused_muscl": compile_glsl(FUSED_MUSCL_GLSL, "fused_muscl_kernel"),
        "fused_muscl_comp": compile_glsl(FUSED_MUSCL_COMP_GLSL, "fused_muscl_comp_kernel"),
    }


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
