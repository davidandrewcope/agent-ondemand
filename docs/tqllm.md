# tqLLM on Linux/CUDA

Use `engine: tqllm` for **Qwen3.8-27B GGUF**. This is a distinct version 3 adapter. **It needs the patched foreground `tqserve` executable described below**, not the stock server, a shell launcher or the background `tqllm` command. Discovery reads configuration; it does not execute the binary, open model files or query GPU memory. Flash-Next `.tqfn` presets can be listed but **cannot launch**: they failed bounded teardown qualification.

## Build beside the stock engine

The patch targets [tqLLM v1.7.0, commit `0504e53`](https://github.com/turbo-tan/tqllm/tree/0504e53417345dd034f55dcb4775138cb4af2d9d). It is not part of that upstream release. Use a **separate checkout and build directory**, so normal manual launchers keep their original semantics. From the root of the Agent On-Demand checkout:

```sh
patch_file="$PWD/patches/tqllm-v1.7.0-ondemand.patch"
src="$HOME/projects/tqllm-ondemand"
git clone --branch v1.7.0 https://github.com/turbo-tan/tqllm.git "$src" &&
  test "$(git -C "$src" rev-parse HEAD)" = 0504e53417345dd034f55dcb4775138cb4af2d9d &&
  git -C "$src" apply --check "$patch_file" && git -C "$src" apply "$patch_file" &&
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DTQLLM_MOE_ENGINES=ON -DBUILD_TESTING=OFF &&
  cmake --build "$src/build" --target tqserve -j4
```

Use the upstream [Linux GPU build instructions](https://github.com/turbo-tan/tqllm/blob/v1.7.0/README.md#L122-L131) and the plugin's [Linux lifecycle prerequisites](../README.md#permanent-installation-from-a-local-checkout). Flash-Next needs both local GGUF shards, its MTP weights and vocabulary as specified by the manifest, the separate tokenizer, and sufficient system RAM. A file named `.tqfn` alone is not the weights. The plugin does not download or select models. The [patch](../patches/tqllm-v1.7.0-ondemand.patch) changes tqserve's listener, readiness reporting and token preflight; its upstream [license](../patches/tqllm-LICENSE) and [notice](../patches/tqllm-NOTICE) are included. No engine binary is distributed here.

## Example presets

Merge the `qwen-tq` entry into your existing `agent-ondemand.yml`. Replace the executable path with the **absolute path to your patched build**. Both launcher translations are shown so you can identify the files and flags. The second entry is **catalog-only**, not a working Flash-Next configuration. Do not copy the shell scripts' `--host` or `--port` arguments: the plugin binds the monitor to loopback and uses its own private socket for inference.

```yaml
presets:
  qwen-tq:
    engine: tqllm
    executable: /home/acope/projects/tqllm-ondemand/build/tqserve
    model: /srv/models/cache/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
    port: 8080
    maxTokens: 4096
    startupTimeoutMs: 180000
    args:
      - [--model-draft, /srv/models/cache/tqllm/qwen38/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf]
      - [--draft-vocab, /srv/models/cache/tqllm/qwen38/mtp-vocab/atx_65536.txt]
      - [--mmproj, /srv/models/cache/qwen38/mmproj-F16.gguf]
      - [--context, "32768"]
      - [--np, "1"]
      - [--reasoning, "on"]
      - [--reasoning-effort, medium]
      - [--max-tokens, "4096"]
  # Catalog-only. Selecting this preset refuses before starting tqserve.
  flashnext-tq:
    engine: tqllm
    executable: /home/acope/projects/tqllm-ondemand/build/tqserve
    model: /srv/models/cache/tqllm/flashnext/flashnext.tqfn
    port: 8080
    maxTokens: 4096
    startupTimeoutMs: 180000
    args:
      - [--tokenizer, /srv/models/cache/tqllm/flashnext/flashnext-tokenizer.gguf]
      - [--context, "32768"]
      - [--np, "1"]
      - [--reasoning, "on"]
      - [--max-tokens, "4096"]
```

Arguments are native tqserve argv strings. Use absolute paths, not `~`, shell variables or relative paths to the checkout. `--context` is the single source of context size (adapter default: 8192). `--np 1` is optional; multiple slots are refused. `maxTokens` is the OMP output cap; you may omit `--max-tokens` if tqserve's native ceiling is sufficient. If specified, it cannot be smaller than `maxTokens`. Private requests never increase the client budget to reserve extra answer tokens for reasoning.

## What is verified

- **Transport:** The patched server listens on an additional Unix socket in a fresh mode-0700 engine workspace. Readiness, counting and streaming go to that socket, with redirects disabled. The public loopback `/monitor` is not a transport fallback. A busy port is not adopted. Runnable presets on the same port queue in one OMP process; use different ports only if concurrent engines fit. The adapter does not schedule GPUs.
- **Identity and GPU:** Readiness is a private response, not a match on the self-assigned name from `/v1/models`. The server checks the selected CUDA backend and the GGUF's `general.architecture` (`qwen35`, dense), opens canonical model/tokenizer paths, performs a one-token decode and synchronizes the device. The adapter verifies the build/protocol, architecture, loaded paths, serving ID, CUDA result, PCI device, slot count, effective context and engine output ceiling. This verifies the configured file path, not a cryptographic digest of all weights. Use trusted, immutable local model files, templates and binaries.
- **Token accounting:** Before every completion, the adapter sends the same serialized OpenAI chat body (messages, tool schemas, previous tool calls/results and budget) to the private `/v1/chat/completions/input_tokens`. It uses tqserve's own chat renderer, reasoning prefix, tokenizer and `prepare()` used by decoding. Both preflight and decode refuse an insufficient budget, including tqserve's 64-position speculative reserve. Native OpenAI SSE/tool deltas are streamed to OMP unchanged. Text/tool input is supported; loading `--mmproj` does not enable image input in OMP.
- **Routing and lifecycle:** No peer routing, split ranks, model-replacing weight plugins or LoRA adapters in managed mode. There is no TCP, CPU or hosted fallback. The existing OMP compatibility gate, offline policy, FIFO port ownership, cancellation and Linux process-tree cleanup apply unchanged.

Stock v1.7.0 has [only an IPv4 listener](https://github.com/turbo-tan/tqllm/blob/v1.7.0/tools/tqserve.cpp#L113-L135) and its [Anthropic count endpoint](https://github.com/turbo-tan/tqllm/blob/v1.7.0/tools/tqserve.cpp#L848-L881) estimates `request.body.size() / 4`. Its `/health` context is useful, but a status string, a model alias, a bearer key sent to a TCP port, or observed VRAM alone does not prove which engine received the prompt. The adapter passes `--ondemand-socket` first: stock tqserve rejects it before loading weights. Do not label `tqserve` as `llama.cpp` to bypass this requirement.

## Flash-Next qualification limit

With the two-shard `flashnext.tqfn` on the RTX 3090, an isolated qualification build reached a 32,768-token context, completed a CUDA warmup with CPU experts disabled, matched tool-aware counts to streamed usage, and returned a file marker through OMP's native `read` tool. That was not sufficient: the lease reported `shutdown: failed` and `owned engine tree did not exit after SIGKILL`. Successful inference or a free TCP port does not prove the engine was reaped and VRAM returned within the ownership deadline. Do not rely on test namespace exit to clean it up.

The adapter refuses `.tqfn` at `prepare`, before starting tqserve, even with a patched executable. There is no opt-out. To qualify a future build, demonstrate normal and abnormal exit, descendant reaping, port/workspace release and VRAM recovery **before** namespace teardown, within the existing lease bounds. Do not extend the bounds or treat a failed receipt as success to enable this model.

## Local qualification

Use fixture tests first (`bun test test/tqllm.test.js`). For the opt-in GPU check, provide a tqLLM preset file with absolute paths, a local Qwen model and patched executable, and `nvidia-smi`. Use the [qualified OMP executables](omp-compatibility.md) one at a time. For a short tool-use test you can use `--reasoning off` in the **test** preset. Run with an otherwise idle GPU for meaningful VRAM recovery measurements:

```sh
AGENT_ONDEMAND_TQLLM_CONFIG=/absolute/path/to/test-presets.yml \
AGENT_ONDEMAND_TQLLM_PRESET=qwen-tq AGENT_ONDEMAND_TEST_OMP_VERSION=19.4.0 \
  bun run test:tqllm
```

Repeat the dense test with OMP 19.4.1. Append `--kill` to kill the test OMP parent during a tool wait. The check uses a fresh OMP home and a loopback-only PID/network namespace. It exercises the actual read tool, compares tool-aware counts with streamed usage, and checks process exit, workspace removal, port rebinding and VRAM recovery **before** test teardown. Run `bun run test:lifecycle` for the full phase-by-phase fixture matrix.
