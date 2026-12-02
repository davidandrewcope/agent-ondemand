# Strata Terminal: Swift IQ3_S on CPU and CUDA

Use `engine: strata` for the two-shard Swift 1.5 IQ3_S configuration below. The catalog labels it **CUDA + CPU experts**. The GPU runs model layers and cached experts. The CPU computes some routed experts by design. This is not permission to substitute CPU-only inference, a public server, or another provider.

## Configuration

Merge this entry into `agent-ondemand.yml`. `executable` is the pinned checkout's `terminal/.venv/bin/python` (do not resolve it to the system Python). The bridge starts that installation's `terminal/engine/strata` directly. Use absolute paths for your local artifacts. `/model` reads configuration only; a preset can still fail the source, file or hardware checks at launch.

```yaml
presets:
  swift:
    engine: strata
    executable: /home/acope/projects/Strata/terminal/.venv/bin/python
    model: /srv/Strata-data/models/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
    maxTokens: 1024
    startupTimeoutMs: 180000
    args:
      - [--pack, /srv/Strata-data/packs/swift-iq3_s]
      - [--expert-profile, /home/acope/projects/Strata/terminal/data/expert-profile.bin]
      - [--expert-cache, auto]
      - [--prefill, auto]
      - [--spec, '4']
      - [--mtp, /srv/Strata-data/mtp/rt]
      - [--max-context, '131072']
      - [--kv, int8]
      - [--kv-resident, '32768']
      - [--spec-min-p, '0.5']
      - [--adapt-every, '1']
      - [--adapt-swaps, '160']
      - [--adapt-decay, '0.97']
      - [--pcie-frac, '0.36']
      - --prompt-cache-spread
```

These are the operator's literal native arguments. The bridge supplies `--serve`, `--native` and `--ple-gguf` and controls private storage. Omit those flags and the Python server's `--engine`, `--config`, `--host` and `--port`. Use the top-level `port` for the public read-only status page (default `127.0.0.1:8080`). Other models, placements, flags, and contexts are not qualified; they are omitted with a reason. No change to `models.yml`, the installed launcher, or Strata's service is required.

Use canonical paths to the pack, MTP directory and profile. Their members must be regular files in the reviewed layout, not a directory of arbitrary model files. Keep the interpreter path under `terminal/.venv/bin`; it is the exception to the instruction to resolve paths.

Start an [offline OMP session](../README.md#run-an-offline-omp-session) and select `ondemand/swift`. No compiler or patched Strata engine is needed for the tested installation. The bridge uses Python 3.11+ (tested with 3.13.5), the pinned [Terminal dependencies](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/terminal/requirements.txt) and `/usr/bin/git`. See the upstream [installation and build guide](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/docs/SOURCE_INSTALL.md). A rebuilt binary with a different SHA-256 requires requalification. A busy public port is refused, not adopted.

The default device is CUDA ordinal 0 in PCI bus order. An explicit `CUDA_VISIBLE_DEVICES` must name one ordinal or one full GPU UUID. A numeric mask retains its explicit `CUDA_DEVICE_ORDER`. An empty mask, multiple devices, or missing CUDA fails rather than choosing another card. Engine and dynamic-loader overrides from the parent environment are not passed through.

## Requirements and identity

- **Installation:** [Strata Terminal v0.2.18, revision `6e38f58`](https://github.com/Niko1221/Strata/tree/6e38f588a646c0ee6948a74afbe670eb75896106). The local `BUILD.json` and native engine identify an `sm_86` build of engine **0.1.64**, not an engine named 0.2.18. The installed executable's SHA-256 was `ce8b7e2dde79f27ab5cca73db849da63fc601016eebe49afeb6ef8aec73b2504`. Tests used `deb3090`, Linux, NVIDIA driver 610.57.04 and one 24 GiB RTX 3090.
- **Launcher:** The installed service was inactive. Its configured `terminal/run-active.sh` selected `run-swift-iq3_s.sh`, equivalent to `~/run_models/qwen38FN-swift_strata.sh`. The launcher starts the Python frontend in `terminal/.venv` with `--engine strata --config strata-swift-iq3_s.json --port 8080`. The JSON specifies `0.0.0.0`, an output-budget fitting policy, and a persistent log path. No service, script, model, or installed config was changed. Tests used isolated network, PID and mount namespaces, read-only installation and weights, a temporary home/log/spill directory, loopback, offline mode and strict output limits. Leftover-process cleanup was disabled in the diagnostic frontend.
- **Model identity:** UkisAI Swift 1.5 IQ3_S needs both GGUF shards (44,900,816,736 and 38,842,920,384 bytes), the converted dense pack and expert layout, the PLE table, the ranking profile, and the pack's tokenizer/template. The MTP directory has separate weights and a draft vocabulary. The stock serving name `swift-1.5-iq3_s` is not proof of any of those inputs. Use trusted, immutable files; the adapter does not download models or rebuild an unrecognized native executable.
- **Effective settings:** The native process and frontend metrics both reported a 131,072-token context, int8 KV, and 32,768 resident KV positions. The config specifies automatic cache/prefill, `--spec 4` with MTP, adaptive expert swaps, and `--pcie-frac 0.36`. In this run the native metrics reported `mtp_max=4` and `spec=12`. The config alone is not a report of effective placement or limits.

At startup the bridge checks the Git tag/commit and clean tracked files, hashes the executable, and pins the reviewed inputs by open descriptor. Its private input tree preserves the names the native loader uses for both shards. It checks the native executable inode, the first shard's actual mapped inode, completed loading of the qualified cross-shard arena, MTP and profile, and the GPU device opened by that child. Only a completed native warmup with **both** CUDA cache hits and CPU misses opens the private inference listener.

The executable, small metadata, vocabulary, template and profile have full SHA-256 checks. Files larger than 100 MiB are checked by size and 17 sampled 64 KiB ranges. This verifies the configured inodes without rereading 80 GiB just to start a turn. It is **not** authentication of every byte in a large weight file. Keep the bundle immutable during use.

## Transport, tokenization and tool use

The native engine has a process-bound interface: `strata --serve` reads `GEN <limit> … <token-ids>` on stdin and writes `INFO`, `READY`, token, and `DONE` records to stdout. It supports `STOP`. The Python frontend converts messages, renders the template, tokenizes the request and converts generated IDs into OpenAI SSE and tool-call deltas. The stock HTTP listener is TCP, **not** a private on-demand endpoint. The frontend can find leftover processes, restart a dead child, rewrite startup arguments and change settings. A public endpoint, model label or bearer key cannot substitute for the owned pipe. See [startup and generation](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/terminal/serve/server.py#L711-L825).

For on-demand use, only a read-only status line is public. The private Unix socket in the lease workspace carries readiness, counting and streaming. The bridge sends IDs to its own native process over pipes. It uses the pinned frontend's actual preparation, tokenizer and tool parser. It does not expose mutable stock HTTP routes, run MCP tools, reuse another server, or restart the engine after failure. OMP executes tools.

The stock OpenAI `/v1/chat/completions/input_tokens` returned 404. The Anthropic count endpoint renders a different request format; it does not account for all the OpenAI preparation, such as the prefix of a forced call. The **same native `Service.prepare` and installed tokenizer/template** counted 25 tokens for a plain prompt, 270 with its tool schema, 277 with a forced call, and 318 with the previous call and result. Streamed prompt usage matched 277 and 318. With strict fitting, the engine reserves eight positions: for 318 input tokens the maximum budget is 130,746. Preparation accepted that boundary and rejected one more. The actual HTTP endpoint returned 400 for the oversized request. The operator's `fit_max_tokens: true` can shorten the requested budget instead. See [OpenAI preparation](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/terminal/serve/server.py#L7538-L7595).

In the stock controls, `read` arrived as structured streamed deltas; the model consumed its tool result. Disconnecting a live stream allowed the same native PID to serve the next request. On the file-backed control, **OMP 19.4.0 and 19.4.1** each called the real OMP `read` tool and returned a fresh file marker with a matching call ID. Killing the native process midstream produced an SSE error; the stock frontend advertised that the next request would restart it. No retry was sent. These were isolated, temporary `strata-diag` controls, **not** successful `ondemand` turns.

## GPU execution, host storage and teardown

| Observed in the same forced tool request | Configured Swift | File-backed control |
| --- | ---: | ---: |
| GPU expert-cache slots / all routed expert slots | 8,655 / 24,576 | 8,703 / 24,576 |
| Successful CUDA graph launches during request | 37 | 32 |
| GPU cache hits / decode lookups, excluding PCIe offloads | 6,820 / 9,868 | 5,886 / 9,600 |
| Largest successful `cudaHostRegister` | 50,294,988,800 bytes | None |
| VRAM baseline / loaded / after cleanup | 144 / 23,840 / 144 MiB | 144 / 23,842 / 144 MiB |

The GPU graph counts came from successful runtime calls in the native executable **between submission and the completed token stream**. They are not inferred from VRAM. In the configured run the GPU also took 1,172 offloaded routes in that decode. The native engine deliberately uses AVX2 for remaining routed experts. This is **hybrid inference**, not merely storage of CUDA weights in host RAM, and not a retry of the whole model on the CPU. `--pcie-frac` controls the share of eligible *distinct misses per layer/window*, not the fraction of the model running on the GPU.

The configured run registered one **46.84 GiB** host range; it also made 101 successful `cudaHostAlloc` calls requesting 2.71 GiB cumulatively. Linux reported `VmPin: 0 kB` despite that registration. The file-backed control used `--mmap-experts --ple-io direct --pcie-frac 1`, disabled prefill CPU sharing and tail skipping, and kept the same context/MTP. It made no successful `cudaHostRegister` call, but still requested about 2.96 GiB cumulatively through `cudaHostAlloc`. These are observed runtime calls, not the driver's peak or total locked memory. Native pool tracing still recorded nonzero CPU expert jobs (including four in layer 0). On misses the dispatcher requires a pinned, eligible blob and staging capacity before assigning it to CUDA; otherwise the CPU executes the expert. `--gpu-only-full` is a benchmark, not full serving. See the [dispatcher](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/engine/src/core/expert_source.cpp#L5382-L5460) and [CPU execution](https://github.com/Niko1221/Strata/blob/6e38f588a646c0ee6948a74afbe670eb75896106/engine/src/core/expert_source.cpp#L5763-L5769).

## Why Strata gets ten seconds

The configured model worked under the stock frontend, but its native process was not yet waitable at the standard 2.8-second reaping deadline. In a diagnostic run with a real OMP parent, the old lease failed after 2.856 seconds; the native process became waitable by 7.569 seconds. A free port is not evidence of that exit.

Only built-in Strata gets **10 seconds total** to reap its owned process tree. The initial `SIGTERM` and escalation at 0.8 seconds are unchanged. The launcher returns immediately once all children have exited and been reaped; this is not a ten-second sleep. A stuck or slow stop can hold cancellation, shutdown and other queued work on the same port for longer. The JavaScript controller allows 11.2 seconds for the lease receipt; the exit callback allows 12 seconds for reporting. Neither margin extends the native deadline. A timeout still fails closed and blocks port reuse in that OMP process. These limits do not reserve the GPU against unrelated applications.

## Local qualification

Use a supported OMP executable on `PATH`, the exact local Swift configuration above, `nvidia-smi`, `ip`, `ss`, and Linux user, network and PID namespaces. The feature also requires the [Linux ownership prerequisites](omp-compatibility.md#what-must-be-verified-by-behavior) and readable NVIDIA PCI/device information in `/proc`. For meaningful measurements use an otherwise idle RTX 3090 with enough available RAM for the expert arena.

```sh
AGENT_ONDEMAND_STRATA_CONFIG=/absolute/path/to/test-presets.yml \
AGENT_ONDEMAND_STRATA_PRESET=swift AGENT_ONDEMAND_TEST_OMP_VERSION=19.4.0 \
  bun run test:strata
```

Repeat with 19.4.1. Use `--cancel` for a live cancellation, `--kill-engine` for native failure, and `--kill` for hard OMP parent loss. Each run must verify the private socket, process identities, reaping, workspace removal, port rebinding and VRAM recovery **before namespace teardown**. Other Strata models, quantizations, engine binaries, multiple GPUs, image input and variant placements require independent qualification.

## Verified on deb3090

Both OMP releases ran the **on-demand provider**, not a proxy to a pre-existing service. The native eight-token warmup reported 2,201 GPU cache hits in 3,821 lookups, 8,655 of 24,576 expert slots on the GPU, and 15 CPU workers. The observer independently verified the positive cleanup receipt, process identities, private socket, workspace and port. After parent `SIGKILL`, namespace PID 1 collected the actual orphaned lease exit status; it did not reap engine descendants on the lease's behalf.

| OMP | Normal completion | RPC abort | Native engine `SIGKILL` | OMP parent `SIGKILL` |
| --- | ---: | ---: | ---: | ---: |
| 19.4.0 | 7.909 s | 8.258 s | 9.058 s | 6.893 s |
| 19.4.1 | 8.136 s | 7.861 s | 7.742 s | 7.331 s |

Times are when the observer saw the owned tree fully reaped, measured from the final inference completion or the specified interruption. These eight runs returned device memory from 23,942–23,944 MiB at the tool wait to the original **144 MiB before namespace teardown**. A separate startup test killed OMP after the native 46.84 GiB arena loaded but before private readiness. The lease reported successful cleanup by 5.714 seconds, without sending a prompt. These observations are not a guarantee that every driver or machine will finish within ten seconds.

Normal turns returned a fresh marker through OMP's native `read` tool. Private counts matched streamed usage for plain input (23), a tool schema (268), a prior call and result (312), and a forced tool prefix (275). The exact eight-position context boundary was accepted and one token over was refused. Disconnecting an active stream let the same native PID serve the next request; RPC abort kept OMP alive. Native failure failed the turn without starting a replacement. Missing CUDA visibility or a mismatched pack failed before inference.
