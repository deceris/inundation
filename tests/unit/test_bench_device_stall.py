"""CPU tests for the device stall reproducer."""

from __future__ import annotations

from inundation.bench.device_stall import parse_restarts

LOG = """Timestamp               Ty Process[PID:TID]
2026-12-23 01:53:31.940 F  kernel[0:90a] (IOGPUFamily) void IOGPUScheduler::hardware_error_interrupt(IOInterruptEventSource *, int): GPURestartBegin stampIdx=128 type=2
2026-12-23 01:53:31.946 E  Python[15132:2b035f6] (Metal) Execution of the command buffer was aborted
2026-12-23 02:10:39.820 Df log[29063:2b0ec4d] [com.apple.log:] log run noninteractively, args: 'eventMessage CONTAINS "GPURestartBegin"'
"""


def test_restarts_are_read_from_kernel_lines_only() -> None:
    assert parse_restarts(LOG) == ["2026-12-23 01:53:31.940"]
