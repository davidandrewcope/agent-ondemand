# AOD-011: Flash-Next exit on deb3090

**The lease timed out waiting for the `tqserve` process itself.** The port had already closed, but Linux had not made the process waitable and the NVIDIA driver still attributed memory to its PID. This was neither an overlooked descendant nor a zombie that the launcher forgot to reap.

## Comparison

One 32,768-token, single-slot session per model, sequentially on the same RTX 3090 (Linux 6.12.116, NVIDIA 610.57.04). Both used tqLLM v1.7.0 at `0504e53417345dd034f55dcb4775138cb4af2d9d`. Only the disposable diagnostic build admitted the Flash-Next backend; CPU experts were disabled. Both completed a synchronized CUDA warmup and a short private streaming request before lease EOF. The production lease's signals and deadlines were unchanged.

| Observation | Dense Qwen3.8-27B | Qwen3.8 Flash-Next |
| --- | ---: | ---: |
| Lease owner PID / engine PID (this run) | 4088102 / 4088103 | 4145035 / 4145037 |
| GPU memory charged to engine at readiness | 22,312 MiB | 22,788 MiB |
| Time from group `SIGTERM` to successful engine `SIGKILL` syscall | 0.810 s | 0.805 s |
| Reap result at the 2 s post-escalation bound | Reaped 0.164 s after `SIGKILL`; then `ECHILD` | `waitpid(-1, WNOHANG)` returned 0; child list still contained 4145037 |
| Lease exit | 22: confirmed forced cleanup | 1: unconfirmed cleanup |
| Final device memory, before ending the test network namespace | 144 MiB (baseline) | 144 MiB (baseline, **after** the deadline) |

For each engine, PID = process group ID = session ID. Neither engine had a child process in any teardown snapshot. The observer opened pidfds while the lease was live and collected `/proc` TGID, PPID, PGID, SID, start time, each thread's state, flags, wait channel and CPU time. The lease instrumentation recorded the *real* `killpg`, `kill` and `waitpid` calls and their results. The observer was an outer Linux subreaper, **not PID 1**: host PIDs matched NVIDIA's process list. It waited with `waitid(P_PIDFD, WEXITED | WNOHANG | WNOWAIT)` and only reaped an adopted process after its pidfd became readable. No extra termination signal or PID namespace teardown was needed to obtain the final samples.

- Flash-Next briefly showed `D` in `folio_wait_bit_common` **before** escalation. Around the deadline it was a single `R` task with `PF_EXITING` set. Its user address space/executable link was no longer visible, but its system CPU time was still increasing. Its pidfd was not readable. It was not demonstrably stuck in a permanent uninterruptible sleep or still generating tokens. Kernel stacks were not readable as the unprivileged operator.
- At 2.816 s after `SIGTERM`, the lease failed with `waitpid` still returning zero. At about the deadline NVML still charged **5,064 MiB to PID 4145037**. The lease removed the private workspace on its failure path; neither its removal nor successful TCP rebinding proved exit. After adoption, `waitid` returned no status while the pidfd was unreadable. At the 15 s sample the process was still exiting. By the 20 s sample it was `Z`, the pidfd was readable, and `waitid` reported `CLD_KILLED/SIGKILL`. The observer reaped it. No owned compute process remained. These are observation bounds, not a measured exact 20 s exit latency.
- Dense Qwen briefly had a `Z` leader **and a still-exiting CUDA event-handler thread**. Even then its process pidfd wasn't ready. It subsequently reaped normally within the existing bound. Checking only `kill(pid, 0)`, a missing `/proc/PID/exe`, or the leader's state would give ambiguous results in both directions.

## Allocation control

The Flash-Next log reported a **50.9 GB host expert pack** built from the GGUF and a further **1.3 GB pinned prompt residual**. [`build_packed`](https://github.com/turbo-tan/tqllm/blob/v1.7.0/src/models/qwen/qwen4exp/fn_model.hpp#L414-L441) uses `cudaMallocHost`. The [load policy](https://github.com/turbo-tan/tqllm/blob/v1.7.0/src/models/qwen/qwen4exp/fn_engine_load.cpp#L194-L260) can allocate a large pinned host tier even when it does not build the full pack. Host-pinned bytes are not device VRAM. `/proc/PID/status` reported `VmPin: 0` even for the known CUDA allocations; that field alone is not a useful measure here.

To isolate this from tqLLM, a small temporary program allocated and touched host memory, allocated 256 MiB on the GPU, synchronized and waited. It ignored `SIGTERM` so the same lease used `SIGKILL` in every case. It used no model, server, child processes or C++ cleanup on exit. Each measurement used a new process with enough available host memory.

| Host allocation | Time from successful `SIGKILL` to pidfd readiness | Lease |
| --- | ---: | --- |
| 256 MiB, `cudaMallocHost` | 0.165 s | Confirmed |
| 48 GiB, ordinary pageable allocation | 1.651 s | Confirmed |
| 48 GiB, `cudaMallocHost` | 14.151 s | Timed out; the observer subsequently reaped signal 9 |

**Attribution:** A large CUDA-pinned host allocation was sufficient to reproduce the slow process exit without tqLLM. The Flash-Next backend selected that allocation pattern; the launcher correctly observed incomplete kernel/driver teardown. This does not identify the exact internal NVIDIA/Linux function or establish a driver bug. One run per allocation is not a portable latency bound. Even a perfect C++ destructor cannot run after `SIGKILL`. Reissuing signals, treating an exiting task as dead, or extending the acceptance deadline is not a correction.

## Bounded correction trial and disposition

A second disposable build bypassed the bulk expert pack, selected tqLLM's existing GGUF-backed host tier, limited it to two layers' worth of expert blocks and disabled elastic growth. It allocated 2.1 GB across 1,019 blocks instead of the 50.9 GB pack. With the same manifest and context, the backend failed warmup: `mixed cache: no host tier block for a miss (tier too small)`. It did not serve a request. The lease reaped that engine (exit 1) and got `ECHILD`. This rules out **that configuration**, not every possible staging design. No experimental memory policy is included in the distribution patch.

Keep the production launcher, deadlines and positive cleanup receipt unchanged. The adapter continues to refuse `.tqfn` before engine startup; the provider now also omits those presets from discovery without disabling qualified siblings. A useful next step is an upstream expert-loading mode with bounded **total** pinned host memory and correct miss handling across size classes, prefill and decode. Re-test under load and on both OMP releases before advertising it. Graceful-only cleanup is not enough: the operator, engine or parent may be killed during startup, inference or a tool wait.
