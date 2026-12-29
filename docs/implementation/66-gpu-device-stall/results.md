# 66 — The GPU device stops running work — Results

**Status: done.** Run on 2026-12-23, 02:05 to 03:05, Apple M1 Max (Darwin 27.2.0), MoltenVK
1.4.2, kp 0.9.0, branch `vb/network-stress`. Plan in [plan.md](plan.md).

In short:

- Every stall is a GPU restart by macOS: the firmware's watchdog fires a "progress
  timeout", restarts the whole GPU and discards whatever command buffer our process had in
  flight as an innocent victim. MoltenVK then holds the device lost and drops every later
  submission; kp 0.9.0 does not look at the failed fence, so `run()` only finds out when
  the clock stops.
- The retained system log holds no GPU restart before 22:58 on 2026-12-22, then 17 up to
  02:21 and 20 more in this effort's runs, every one while one of our solver processes
  was running. The full run's first nine suites (unit tests included) ran without any.
- In the reproducer the restarts come with the drainage network kernels: 12 in 15 min
  with them, 0 in 10 min without them on the same cells. Shorter submits (10 steps instead
  of 200) cut them to 1 in 10 min, 50 steps did not (7 in 5 min). The full run's stalls
  in `dambreak_building` and `coruna` had no network, so the network is a strong trigger,
  not the only one.
- A new solver in the same process (a new `kp.Manager`, so a new `VkDevice`) recovered
  every time: 20 of 20. Memory does not grow (115 to 196 MB resident).
- The firmware names no guilty process and the trigger appeared only last night, so the
  likely cause is the state of the machine's GPU firmware or driver after 28 days of
  uptime. Whether a restart of the machine clears it is the user's call; nothing in this
  effort can test it.

## 1. What the system logged (CPU side, no GPU job)

Commands:

```sh
# GPU restarts and the command buffers they discarded, one line each
/usr/bin/log show --start "2026-12-22 18:00:00" --end "2026-12-23 03:10:00" \
    --predicate '(process == "kernel" AND eventMessage CONTAINS "GPURestartBegin")
                 OR eventMessage CONTAINS "kIOGPUCommandBufferCallbackError"' --style compact
# everything retained (back to 2026-11-26)
/usr/bin/log show --last 30d --predicate 'eventMessage CONTAINS "GPURestartBegin"' --style compact
# everything at error or fault level around one restart
/usr/bin/log show --start "2026-12-23 01:53:30" --end "2026-12-23 01:53:33" \
    --predicate 'NOT (process IN {"syspolicyd","runningboardd","locationd","mobileassetd"})
                 AND (messageType == error OR messageType == fault)' --style compact
# the restart reports
ls -lt /Library/Logs/DiagnosticReports/gpuEvent-*.ips
# process lifetimes of the media analysis daemon
/usr/bin/log show --start "2026-12-22 20:00:00" --end "2026-12-23 02:25:00" \
    --predicate 'process == "mediaanalysisd"' --style compact
pmset -g therm; pmset -g batt; uptime
```

At each restart the kernel logs, within a millisecond:

```text
kernel (IOGPUFamily) IOGPUScheduler::signalHardwareError(eRestartRequest, int32_t): GPURestartSignaled stampIdx=128 type=2
kernel (IOGPUFamily) IOGPUScheduler::hardware_error_interrupt(...): global restart. type=2
Python[15132] (Metal) Execution of the command buffer was aborted due to an error during execution.
  Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)
```

and with `MVK_CONFIG_LOG_LEVEL=2` our process prints

```text
[mvk-error] VK_ERROR_OUT_OF_DEVICE_MEMORY: Lost VkDevice after MTLCommandBuffer
"vkQueueSubmit MTLCommandBuffer on Queue 0-0" execution failed (code 1): Discarded
(victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)
```

The 14 restart reports written up to 02:07 (`gpuEvent-<unknown>-*.ips`, bug type 284) are
alike: `restart_reason` 2, "progress timeout", signature 544, `process_name` unknown,
`guilty_dm` 0, `command_buffer_trace_id` −1, every compute and 3D slot state 0, perf
state 6, power-limit controller 7. No process is named guilty in any of them, and no
other process logged a Metal error at any restart.

| Restarts | When | Victim |
| --- | --- | --- |
| none | retained log, 2026-11-26 to 22:58 on 2026-12-22 | — (unit tests and eight suites of the full run, about 22:01 to 22:52) |
| 22:58:46 | full run, `dambreak_building` (started about 22:52:44) | Python 69684 |
| 23:15:51 | full run, `coruna` (about 22:58 to 23:55) | Python 6298 |
| 00:04:17 | full run, `coruna_network` (about 23:55 to 00:04) | Python 39573 |
| none | 00:04 to 01:44: `open_boundary`, `liege`, `swashes`, `rain_runoff`, `urban_rain_source`, `urban_surcharge` (1.6 h of GPU work) | — |
| 10 from 01:44:12 to 02:00:38 | network stress GPU pass (effort 64) | Python 8299, 9183, 11819, 15132 (4), 18808 (3) |
| 02:07:37, 02:14:13, 02:15:47, 02:16:49 | vb-open-bc, `open_boundary` | Python 22031, 25864, 31619, 32881 |
| 20 from 02:23:13 to 03:04:56 | this effort's reproducer | its own process, each matched to a stall to the second |

The suite times come from `/tmp/vb-full.log`, counted back from its last write (01:40)
by the suites' wall times, so they are good to about a minute. Every restart has exactly
one victim and it is one of our solver processes; no restart fell where none of them
ran. But most of our GPU time tonight, 1.6 h of it in one stretch, had none. A filter on
the victim text also matches the `log` command's own line, which echoes the predicate;
two such lines (02:10:39, 02:19:21) are not restarts.

Other facts: no thermal or performance warning is recorded (`pmset -g therm`), the
machine is on AC power, fully charged, up 28 days. `mediaanalysisd` ran from 20:00 to
21:25, 21:34 to 21:58, 22:03 to 22:28, 22:35 to 22:58, 23:01 to 23:04, 23:44 to 00:47
and 01:07 on, at 105 % CPU: alive at most restarts but not at 23:15:51, and alive
through the quiet hours 00:04 to 00:47. Not shown to be involved.

## 2. What `run()` does per call (code reading)

See [plan.md](plan.md): three sequences per call, plus one per upload, download and
control sync, each freeing its command pool and buffer when dropped; no algorithm,
descriptor pool or tensor per call; only the manager's list of weak pointers grows.
Measured: resident memory stays at 115 to 196 MB over 2 800 to 23 000 calls and up to 12
solvers per process. There is no leak to fix.

## 3. The reproducer

`inundation/bench/device_stall.py`: SWMM QA TEST2 (5 conduits, 6 nodes, each on a dry
walled 20 m cell) on the resident solver, `run()` called for 10 simulated seconds at a
time (step at most 1 s), inflow set before each call, for 300 s of wall time; after a
stall a new solver in the same process. Each run one GPU job, nothing else on the GPU.

```sh
MVK_CONFIG_LOG_LEVEL=2 ../py -m inundation.bench.device_stall --case test2 --network on \
    --wall-s 300 --recover [--steps-per-graph N] [--network off] --output-dir .tmp/ds-<name>
```

| Run | Start | Network | Steps per submit | Calls | Median call (ms) | Stalls = logged restarts | Wall time at each stall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ds-quiet | 02:22:52 | on | 200 | 2 861 | 87.5 | 3 | 20, 33, 52 |
| ds-short | 02:28:56 | on | 10 | 23 322 | 10.7 | 0 | — |
| ds-long2 | 02:34:07 | on | 200 | 2 822 | 83.5 | 5 | 32, 48, 88, 189, 249 |
| ds-short2 | 02:39:20 | on | 10 | 22 859 | 11.1 | 1 | 258 |
| ds-mid | 02:44:25 | on | 50 | 8 587 | 25.6 | 7 | 59, 75, 121, 168, 208, 236, 306 |
| ds-nonet | 02:49:40 | off | 200 | 6 481 | 44.7 | 0 | — |
| ds-nonet2 | 02:54:51 | off | 200 | 6 472 | 45.1 | 0 | — |
| ds-net3 | 02:59:56 | on | 200 | 2 959 | 81.9 | 4 | 78, 93, 264, 300 |

Each stall's clock time equals a `GPURestartBegin` in the system log to the second
(the reproducer reads them back), and each new solver ran on.

- **After a quiet period:** the first run, 6 min after the last GPU job, stalled after
  20 s.
- **Number of calls, wall time, memory:** stalls come at any call count (77 to 2 234) and
  any wall time (20 to 306 s) and do not grow more frequent within a run; memory is flat.
  Not a count, time or memory effect inside the process.
- **Kernel:** with the network kernels, 12 stalls in 15 min at 200 steps per submit; on
  the same cells without them (surface kernels only, dry), none in 10 min, run between the
  network runs. A network call at 50 steps (25.6 ms) is shorter than a call without the
  network at 200 steps (45 ms), yet it stalled 7 times. So the network kernels' work, not
  the length of a submit, brings the restarts on in this case.
- **Shorter submits:** 10 steps per submit gave 1 stall in 10 min against 12 in 15 min at
  200, but 50 steps gave 7 in 5 min. Not a fix.
- **Fresh process, new solver:** every one of 20 new solvers in a stalled process ran;
  every new process ran. The device loss belongs to the `VkDevice`, not the process.
- **What the kernels do:** all network loops are bounded (bisections, fixed iteration
  counts, index ranges), and nothing spins on an atomic. A kernel that hung would be
  named guilty (`kIOGPUCommandBufferCallbackErrorTimeout` or a page fault); ours are named
  innocent each time.

## 4. Cause

What the evidence shows:

1. The device stops because macOS restarts the GPU ("progress timeout", reason 2) and
   discards our in-flight command buffer. Not contention, not a leak, not our numerics.
2. The firmware blames no process, our process included.
3. Our workloads bring the restarts on (none outside our solver processes; the network
   kernels far more than the surface kernels), but no restart is in the retained log
   before 22:58 on 2026-12-22, though the unit tests and the GPU suites ran before it. Since then the rate has risen to one every one to three minutes
   under the network kernels.

So the likely cause is the state of the GPU firmware or driver on this machine since
22:58, with our work as the trigger, not a defect in our code that a change here would
clear. Only a restart of the machine can show whether that state clears; that is the
user's call.

## 5. What can be done

- **Harness:** a run that meets the error can build a new solver and go on; 20 of 20 did.
  Not applied to the network stress pass: its cases restart from the beginning (a new
  network starts from still conduits, so it cannot resume exactly), and at the present
  rate TEST1 to TEST3 (5 to 8 min of GPU each) would rarely finish.
- **Backend (Deferred):** kp 0.9.0 ignores the results of `vkQueueSubmit` and
  `vkWaitForFences`; checking them would name the error at the first lost submit, not one
  graph later through the stalled clock. A behaviour change in the binding, not a leak, so
  proposed under Deferred in
  [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md), not done.
- **Next, after a restart of the machine:** run `ds-net3` (network on, 200 steps, 300 s)
  again. No restart there says the machine state was the cause; restarts there say the
  network kernels trigger the watchdog on a fresh machine too, and the next step is to
  run them one kernel at a time.

## After the restart of the machine (2026-12-23)

The machine was restarted on the morning of 2026-12-23 and the pending test run at once:
`device_stall --network on --wall-s 300 --recover` (TEST2, 200 steps per submit, as
`ds-net3`).

| Run | When | Network | Calls | Stalls | GPU restarts |
| --- | --- | --- | --- | --- | --- |
| `ds-net3`, before | 2026-12-23 02:59 | on | 2 959 | 4 | 4 |
| same, after the restart | 2026-12-23 10:29 | on | 3 639 | 0 | 0 |

The suites the stalls had cut were then run alone and completed without a stall: A Coruña
with the network (about 30 min, passes), and the GPU pass of the network stress cases,
TEST1 to TEST5, Kerger and Trajkovic (TEST1 to TEST3 had stalled at every attempt before).

So the network kernels do not bring on GPU restarts by themselves on this machine. What
cleared them is not settled between two things that changed together:

- the restart of the machine (28 days of uptime before it), and
- the power supply. During the night of the stalls the machine may have been on a weak
  supply (Daniel, 2026-12-23). `pmset -g log` shows it on external power at 100 % charge
  from 22:43 to 04:16, with a supply plugged in at 22:29, half an hour before the first
  stall at 22:58; the log holds no wattage for that night. The battery did not drain,
  which a supply short of the load usually shows, so this is neither confirmed nor ruled
  out.

To separate them: run the same five-minute test on the weak supply. The backend proposal
(check the results of submit and fence wait) stands either way.

## In the report runner (2026-12-28)

The stall error is now `DeviceStalledError` and leaves a marker the report runner reads:
a stalled benchmark is recorded `STALLED` and run again in a new process at the end of
the GPU lane. See
[effort 71](../71-test-levels/results.md#device-stall-stalled-and-retries).
