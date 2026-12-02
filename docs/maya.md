# Project Maya: Inkling-2-Mini on Linux/CUDA

Use `engine: maya` for the single-file `Inkling-2-Mini-UD-Q4_K_XL.gguf` on one NVIDIA GPU. The reference machine is `deb3090` with a 24 GiB RTX 3090. This is a text and tool-call adapter, not a proxy for an already running Maya server. It needs no changes to the engine, the operator's launch script, OMP's `models.yml`, or project agents.

## Prerequisites

Use a trusted checkout of the [Maya Inkling fork at `e819852`](https://github.com/alesha-pro/maya-inkling-mini/tree/e819852f822479af783638a467bfdfe2ed6882ec). The bridge checks the full Git commit, `VERSION` (`1.1.70`), and that tracked files are unchanged before it imports the frontend. Use the checkout's `.venv/bin/python`, `build/maya-ik2`, and tracked `tools/ik2/chat_template.jinja`. You do not need the stock HTTP server running, an extracted vocabulary, an image encoder, or an upstream patch.

If setting up another machine, follow the pinned [Mini build guide](https://github.com/alesha-pro/maya-inkling-mini/blob/e819852f822479af783638a467bfdfe2ed6882ec/docs/INKLING2-MINI.md#quick-start). Use a separate checkout; do not replace a working installation. You need Git, Python 3.10+ with the Maya frontend dependencies in `.venv`, CMake 3.24+, Ninja, a CUDA toolkit with `nvcc`, compatible drivers, and the [Linux lease prerequisites](omp-compatibility.md#what-must-be-verified-by-behavior). For an RTX 3090, the source selection and native build are:

```sh
git clone https://github.com/alesha-pro/maya-inkling-mini "$HOME/projects/maya-ondemand" &&
cd "$HOME/projects/maya-ondemand" &&
git checkout --detach e819852f822479af783638a467bfdfe2ed6882ec &&
python3 -m venv .venv &&
.venv/bin/python -m pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5' huggingface_hub &&
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF &&
cmake --build build --target maya-ik2 -j4
```

Supply local model weights under their own terms. The example uses the operator's existing installation and the optional Mini MTP drafter. The plugin distributes neither weights nor Maya source or binaries. Building Maya can fetch its build dependencies; the provider does not build, download or update anything during discovery or inference.

## Example preset

Add this entry to `agent-ondemand.yml` under your OMP agent directory. Use absolute paths to your own checkout and weights. `executable` is the interpreter *inside the checkout's `.venv`*, not `maya-ik2`, `serve/server.py`, or a shell script. The bridge uses the checkout next to that virtual environment. Do not replace the interpreter path with its symlink target under `/usr/bin`.

```yaml
presets:
  inkling-mini:
    engine: maya
    executable: /home/acope/projects/maya-inkling-mini/.venv/bin/python
    model: /srv/models/cache/Inkling-2-Mini-UD-Q4_K_XL.gguf
    port: 8080
    maxTokens: 1536
    args:
      - [--max-context, '131072']
      - [--draft, /srv/models/cache/mtp.safetensors]
```

`args` are literal **native `maya-ik2` arguments**, not Python, HTTP server or shell arguments. Use `--max-context` or `--ctx` once (2,048–131,072; default 8,192). `--draft` is optional and takes an absolute safetensors path. `--gpus 1` is optional. The bridge supplies `--serve`, the model path, and the resident execution policy. Do not pass `--engine maya`, `--config`, `--host`, `--port`, arbitrary environment overrides, or a second model. `maxTokens` is OMP's output budget, not an engine argument. It must be smaller than the context.

`omp models ondemand` reads the preset, not the checkout, GPU, or weight files. A wrong model filename, unsupported execution flag, or non-Linux Maya preset is omitted with a reason. A valid-looking preset can still fail at launch: discovery cannot prove file contents, build provenance, free VRAM, or GPU residency. No other model is selected if it fails.

## What is verified

- **Ownership and transport.** The existing Linux lease owns the Python bridge and its native child. Inference, counting and readiness use a Unix socket in the private workspace, with redirects refused. The bridge speaks to its own `maya-ik2 --serve` child over pipes. The loopback port serves read-only status. It cannot accept inference, switch the model, run tools, or change settings. A busy port is not adopted.
- **Model and GPU.** Before receiving a prompt, the bridge checks the GGUF's Mini metadata, the device and inode mapped by its own child, `INFO` and `READY`, the effective context, one GPU, and `resident=1`. It requires a one-token native `GEN`/`DONE` and the PCI address of the NVIDIA device opened by that process. The tokenizer comes from the same GGUF. The template comes from the pinned checkout. The optional draft is opened by file descriptor; the native loader must load and fold it before `READY`. Use trusted, immutable local files. This is not cryptographic attestation of the weights or executable.
- **Exact counts and tools.** Both count and generation prepare the same OpenAI request with Maya's own frontend and tokenizer, including tool schemas, previous calls, results, and output budget. Excess context is refused, not truncated to fit. The private HTTP body limit is 16 MiB. Maya's OpenAI stream carries reasoning, text, tool calls, and usage to OMP. OMP executes tools; the bridge does not. Tokenization and embedding-row preparation use the host. The resident model forward pass uses CUDA; there is no CPU expert, public HTTP, hosted, or replacement-engine fallback.
- **Host memory and teardown.** `IK2_HOST=mmap` keeps the bulk expert source file pageable. This avoids the large pinned host copy implicated in [Flash-Next teardown](tqllm.md#flash-next-qualification-limit). It does **not** eliminate all CUDA host allocations: the native engine still uses pinned work and transfer buffers. One card and full expert residency are mandatory. Parent cancellation and process loss use the existing lease deadlines; a free TCP port does not by itself establish cleanup.

Other Maya families, quants, multiple GPUs, managed KV or CPU expert lanes, image input, and the stock mutable web dashboard are not qualified. The adapter does not reserve an idle GPU. If the model does not fit fully resident it must fail, not run a smaller context or spill inference to the CPU.

## Local qualification

Run `bun test test/maya.test.js` for the adapter fixtures. For real inference use the preset above, a supported OMP CLI on `PATH`, `nvidia-smi`, network/user/PID namespaces and `ip`. Use an otherwise idle GPU so that VRAM recovery can be measured. The harness creates its own OMP home, test file and loopback-only network. It does not use the operator's OMP settings or credentials.

```sh
AGENT_ONDEMAND_MAYA_CONFIG=/absolute/path/to/test-presets.yml \
AGENT_ONDEMAND_MAYA_PRESET=inkling-mini AGENT_ONDEMAND_TEST_OMP_VERSION=19.4.0 \
  bun run test:maya
```

Repeat with the 19.4.1 executable and expected version. Add `--kill` to kill the OMP parent during a tool wait. Use `--kill-engine` in a separate run to kill the native engine and require a failed turn without a replacement. Run `bun run test:lifecycle` for the phase-by-phase fixture matrix. Check the returned file marker, private count versus streamed usage, the fate of the bridge and native descendant, socket/workspace removal, port rebinding and VRAM recovery **before** namespace teardown.

## Verified results on deb3090

The reference build was `sm_86` Release, with Python 3.13.5, CUDA 13.5, and NVIDIA driver 610.57.04. The tested `maya-ik2` SHA-256 was `70ff84bf90d745f3477a8502cbe72615b1fcf279fea0102ad21567320e644d66`. This fingerprint identifies the test binary; it is not a required digest for a local build.

| OMP | Preset tested | Normal turn | OMP parent `SIGKILL` | Native child `SIGKILL` | VRAM before / at tool wait / after (MiB) |
| --- | --- | --- | --- | --- | --- |
| 19.4.0 | 131,072 context, MTP | File marker returned | Tree reaped | Turn failed, no restart | 144 / 21,672 / 144 |
| 19.4.1 | 131,072 context, MTP | File marker returned | Tree reaped | Turn failed, no restart | 144 / 21,672 / 144 |
| 19.4.1 | Default 8,192 context, no MTP | File marker returned | Not tested for this preset | Not tested for this preset | 144 / 18,502 / 144 |

The private preflight counted 18 tokens for the plain prompt, 87 with the tool schema, and 122 with a previous tool call and result. Each count matched the corresponding streamed prompt usage. Both count and generation rejected a budget one token over context. The real OMP `read` call and its result were matched by call ID. After each run, the observer checked process reaping, socket and workspace removal, port rebinding and VRAM **before leaving the namespace**. Both releases also omitted an unsupported sibling without starting it. With CUDA hidden, the native engine failed before readiness; OMP returned an error rather than a CPU or hosted completion.

**Why this differs from Flash-Next.** The [resident loader](https://github.com/alesha-pro/maya-inkling-mini/blob/e819852f822479af783638a467bfdfe2ed6882ec/src/ik2/ik2_main.cu#L4731-L4759) read the 14.7 GiB of experts from the mapped GGUF. In a separate 16-token diagnostic run, the executable made 29 successful `cudaHostAlloc` calls totaling 26.24 MiB. The largest was 18 MiB; there were no successful `cudaHostRegister` calls. These are observed CUDA runtime requests, not a claim about the driver's total pinned memory. Linux reported `VmPin: 0 kB` despite those allocations.

A direct `SIGKILL` made the native process waitable and reaped in 0.761 s. Native `QUIT` with stdin left open did **not** produce a waitable process within 6 s; `QUIT` with EOF exited normally in 0.752 s in a separate run. The plugin does not rely on `QUIT` or allow more time for Maya. It uses the existing Linux lease and verifies that the owned tree is gone. These measurements qualify this configuration, not a universal exit-time bound.
