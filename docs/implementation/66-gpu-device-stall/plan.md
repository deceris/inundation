# 66 — The GPU device stops running work — Plan

**Status: done.** Results in [results.md](results.md).

## The error

`run()` in `inundation/vulkan/gpu_resident_batch.py` raises

```text
GPU-resident run made no time progress at t=…s: the device no longer runs submitted work
(the control block came back unchanged)
```

On 2026-12-22/23 it cost the full benchmark run three suites (`dambreak_building` at
t = 0.1 s, `coruna` T03, `coruna_network` at t = 47 s) and stopped SWMM QA TEST1 to TEST3
in the network stress GPU pass on every attempt
([64-network-stress/results.md](../64-network-stress/results.md) section 3).
Effort 41 met the same error on long level-rise runs and traced it, with
`MVK_CONFIG_LOG_LEVEL=2`, to macOS restarting the GPU and discarding the process's
command buffer as an "innocent victim"
([41-level-rise/results.md](../41-level-rise/results.md), "The device stops running
work").

## What the check detects (read from the code, before any GPU job)

- A graph of `steps_per_graph` steps is one Kompute sequence; `eval()` is `evalAsync()`
  (`vkQueueSubmit` with a fence) then `evalAwait()` (`vkWaitForFences`). kp 0.9.0 looks
  only for a timeout from the wait (`Sequence.cpp`); a failed submit or
  `VK_ERROR_DEVICE_LOST` passes in silence.
- When a graph leaves the clock where it was, `run()` writes a marker over the CFL bound
  and records the prologue again; the prologue always overwrites the bound, so a marker
  that comes back means the device ran nothing. That is the error.
- After a command buffer fails, MoltenVK 1.4.2 holds the `VkDevice` lost and drops every
  later submission ("Lost VkDevice after MTLCommandBuffer … execution failed"), unless
  `MVK_CONFIG_RESUME_LOST_DEVICE` is set. The process cannot run on that device again.

## What `run()` builds and frees per call

- Per call: three sequences (steps, retarget, prologue), each with its own command pool,
  command buffer and, per `eval`, a fence created and destroyed; one more sequence for
  every upload, download and control-block sync. All are freed when Python drops them
  (`Sequence::destroy` frees the buffer and the pool). No algorithm, descriptor pool or
  tensor is made per call.
- What grows: the manager's list of weak pointers to every sequence it ever made
  (`Manager::mManagedSequences`, a few bytes each, cleared only with the manager).
- Each solver owns its `kp.Manager`, hence its own `VkInstance` and `VkDevice`: a new
  solver in the same process gets a fresh device.

## Questions

1. What does the system say at each stall (unified log, GPU restart reports)?
2. Smallest reproducer: a few walled cells, with and without the drainage network, `run()`
   called in a loop.
3. Does it depend on the number of `run()` calls, on wall time, on memory, or on a kernel
   (network or surface)?
4. Does a fresh process, or a new solver in the same process, always recover?
5. The cause, and what the harness or the backend can do.

## Method

- System side first, CPU only: `log show` for `GPURestart*` and Metal command-buffer
  errors, `/Library/Logs/DiagnosticReports/gpuEvent-*.ips`, process lifetimes.
- GPU jobs only after the lead's "GPU free for you", one at a time, short:
  `inundation/bench/device_stall.py` runs one solver in a loop of `run()` calls for a
  set wall time, records each stall (call, simulated time, wall time, resident memory)
  and, with `--recover`, builds a new solver and goes on; afterwards it reads the GPU
  restarts in its window from the system log. Variants: network or none, chunk length
  (calls per simulated hour), steps per graph, `MVK_CONFIG_LOG_LEVEL=2`.
- A fix in harness code may be applied and checked. A fix in the Vulkan backend is
  proposed under Deferred in
  [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md), unless it is a
  plain resource leak with no effect on numerics or speed: then a separate commit,
  bit-identical results and timing before and after, flagged for review.
