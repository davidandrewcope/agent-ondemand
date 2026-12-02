# agent-ondemand

An OMP extension that starts local inference engines on demand. Qualified presets appear in `/model` under the `ondemand` provider, with an **On-Demand Models** label. The selector is `ondemand/<preset>`. Listing or inspecting presets never starts an engine. OMP owns the agent and its tools; the extension owns inference and the engine process.

**Ports control concurrency.** In the example below, OMP can run `qwen` on port `8080` and `small-coder` on `8081` at the same time if both models fit. Give them the same port instead, and OMP can still request both agents, but only one engine runs at a time. The second waits until the first stops. This first-in, first-out queue is intentional and applies within one OMP process. Cancelling a queued run leaves the active engine alone. A port occupied by an unrelated listener or another OMP process is refused, not shared.

## OMP compatibility

**Verified: OMP 19.4.0 and 19.4.1 on Linux x86-64.** These are exact releases, not a `19.4.x` range. An unverified release or missing required API disables the provider before it advertises models or starts an engine. API presence alone cannot prove that OMP blocks a spawn before generating its label, confines inference to the selected provider, or waits for cleanup.

See the [host dependencies, qualification results and procedure](docs/omp-compatibility.md). A verified version still requires the offline settings below. Neither release permits native hosted-parent → on-demand worker delegation.

## Permanent installation from a local checkout

With a verified OMP release, run this once **from the root of this checkout** (the directory containing `package.json`):

```sh
omp install "$PWD"
omp plugin list
```

A local path tells OMP to link the checkout for your user. Keep the checkout at that path. OMP loads `src/index.js` directly, so you do not need to build `dist`, publish an npm package, or pass `--extension` on each launch.

On Linux, engine launch requires Python 3.9+ with `ctypes`, kernel support and permission for `pidfd_open` and `prctl(PR_SET_CHILD_SUBREAPER)`, and readable `/proc/thread-self/children`. If ownership cannot be established, launch fails rather than starting an unprotected engine. No Python packages or background service need to be installed.

Keep your existing [presets](#presets), or create `~/.omp/agent/agent-ondemand.yml` with at least one preset. The plugin does not install an inference engine or download models. Restart OMP from any project and open `/model`. A preset named `qwen` should appear as `ondemand/qwen`. Listing the models does not start a server. To run inference, use the [offline session settings](#run-an-offline-omp-session) below.

**Update:** For a Git checkout, run `git pull --ff-only` in the linked directory, then restart OMP. No reinstall is needed. OMP loads uncommitted local edits too. **Uninstall:** Run `omp plugin uninstall agent-ondemand`, then restart OMP. You can keep your presets for a later reinstall.

## Presets

Save this in `~/.omp/agent/agent-ondemand.yml`, or in the active profile's agent directory. For a one-off test, set `AGENT_ONDEMAND_CONFIG` to an absolute file path. No model entries in `models.yml` or project agent files are required.

```yaml
presets:
  qwen:
    name: Qwen 27B
    engine: llama.cpp
    executable: /usr/local/bin/llama-server
    model: /srv/models/cache/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
    maxTokens: 2048
    args:
      - [--ctx-size, "32768"]
      - [--temp, "1.0"]
      - [--top-p, "0.95"]
      - [--top-k, "20"]
      - [--min-p, "0"]
      - [--flash-attn, "on"]
      - --jinja
      - --metrics
      - --no-mmproj
      - [--cache-type-k, q8_0]
      - [--cache-type-v, q8_0]
  small-coder:
    engine: llama.cpp
    executable: /usr/local/bin/llama-server
    model: /srv/models/small-coder.gguf
    port: 8081
```

`engine` defaults to `llama.cpp`. Other presets: [tqLLM dense Qwen](docs/tqllm.md), [Project Maya Inkling-2-Mini](docs/maya.md), and [Strata Swift hybrid](docs/strata.md). The public loopback port defaults to `8080` and is available only while the engine runs. Maya and Strata expose read-only status there, not a chat UI. `startupTimeoutMs` and `requestTimeoutMs` default to 120 seconds each. `name` defaults to the preset key.

`args` contains literal engine arguments in command-line order. A flat list and a list grouped as `[flag, value]` are equivalent. Quote numbers and booleans to keep them strings. A path containing spaces is one string. There is no shell: replace `${SPEC_ARGS[@]}` with the actual arguments. Adapters can restrict flags that affect model identity, GPU placement or process ownership.

For llama.cpp, set context **once** with `--ctx-size` or `-c`; the plugin uses it for `/model` and checks it against the running server. The default is 8192. `maxTokens` is OMP's output limit (default 2048), not an engine flag. It must be smaller than the context. OMP still sends messages, tool definitions, and an output budget, but the engine controls sampling and chat-template defaults.

For llama.cpp, the plugin supplies the exact model, loopback listener and private socket, web UI, offline mode, one slot, and full GPU offload. Omit `--model`, `--host`, `--port`, `--offline`, `--parallel 1`, and `--n-gpu-layers 99` from your launch flags; the adapter rejects overrides of these managed settings. No GPU field or idle-GPU check is needed. The engine selects placement. The adapter verifies the GGUF and full layer offload and does not retry on CPU or another provider.

**Migrating:** Move `options.maxTokens` to the preset's `maxTokens`. Replace `options.contextSize`, `options.devices`, and `options.chatTemplateKwargs` with native arguments such as `[--ctx-size, "8192"]`, `[--device, "CUDA0,CUDA1"]`, and `[--chat-template-kwargs, '{"enable_thinking":false}']`. Remove the `options` mapping. For older reviewer configs, also remove `enableTool` and rename `reviewTimeoutMs` to `requestTimeoutMs`. There is no separate review command or tool.

## Run an offline OMP session

**Native `task` delegation from a hosted parent to a local worker is blocked**, even with an explicitly approved `task` model. The worker's main model selection does not constrain the parent's task-label request. The label can contain the assignment. Neither selecting `ondemand/qwen` nor turning off retry fallback fixes that. For the reason and proposed fix, see the [upstream proposal](docs/mixed-provider.md). For an interim workflow, use the [headless CLI](#headless-review-from-a-hosted-session).

Use an offline `ondemand` parent and an exact `ondemand` preset for each worker. A parent holds its port while waiting for tools, so its worker must use a different port. Sibling workers may share a port and take turns. Other providers' ordinary tasks are not blocked by this extension.

For local inference, save this as a separate OMP settings overlay, for example `~/.omp/agent/agent-ondemand-offline.yml`. Keeping these settings separate lets other OMP sessions keep their usual routing.

```yaml
models:
  offline: true
retry:
  modelFallback: false
compaction:
  enabled: false
task:
  workerThreads: 0
  perCallModel: on
```

```sh
omp --config "$HOME/.omp/agent/agent-ondemand-offline.yml" --model ondemand/qwen --thinking off
```

Use `/model` to see the configured presets. To delegate, type `^` in the composer, pick `ondemand/small-coder`, and ask OMP to use that model for a native `task`. Use `Alt+A` to open Agent Hub. OMP tool permissions still apply. Offline model routing is not a filesystem or network sandbox for OMP tools.

For a noninteractive `task` that explicitly selects a model for a built-in worker such as `scout`, OMP also requires operator approval. For example, add `modelRoles: { smol: ondemand/small-coder }` to the `--config` overlay if you want that chat role to use the preset. This grants native task routing; it does not duplicate engine settings. Selecting a `^` mention agent interactively avoids the need for a permanent role mapping.

The extension stops its owned server at the end of the active turn or on cancellation. Agent Hub keeps the worker transcript. A follow-up is a new turn and starts the same preset again. When automatic compaction is off, start a fresh task if its history no longer fits the preset.

For lifecycle diagnostics, set `AGENT_ONDEMAND_DIAGNOSTICS=1` before starting OMP. The plugin writes JSON records to stderr with a per-turn ID, provider, preset and port. `starting` reports queue wait; `ready` reports the verified model and startup time. `inference-end` times the local request through stream completion, not just response headers. `shutdown` distinguishes normal stop, forced kill, an already exited engine, failure and no process started. These records do not include prompts, generated text, credentials or raw engine logs. Diagnostics are off by default.

On Linux a short-lived launcher owns **one** engine tree and workspace. It waits for either the engine to exit or OMP's private pipe to close. The kernel closes that pipe even on `SIGKILL`. The launcher sends `SIGTERM` and escalates after 0.8 seconds, targeting only its owned process group and unreaped children, including adopted descendants. The total reaping deadline is 2.8 seconds, except for built-in **Strata: 10 seconds total**. This does not delay the signals or a fast exit. It can keep cancellation, shutdown, or the next same-port request waiting longer. A deadline is never a successful cleanup receipt. The launcher does not look for processes by executable, port or stale PID file.

An `owned-tree` shutdown receipt means OMP received that confirmation; `failed` means it could not verify cleanup. That OMP process will not reuse a port with unverified cleanup. A dead OMP cannot emit a final record: **no record is not proof of success or failure**. These guarantees do not cover a separately killed launcher, an unkillable kernel task, an inaccessible filesystem, or work delegated to an already running external service. Other operating systems retain the direct-child launcher; they do not have the Linux parent-death or adopted-descendant guarantee.

## Headless review from a hosted session

A hosted agent with shell access to the GPU machine can invoke a **separate `omp -p` process**. The new process starts a fresh local session with the [offline settings above](#run-an-offline-omp-session); the caller's session stays online. This is a CLI call that returns stdout, not a native `task`: it does not create a worker in the caller's Agent Hub or inherit its conversation.

For a bounded review, prepare a directory containing only the file to review (here, `seats.js`). From that directory, run the following in Bash with `jq` installed. Change `qwen` to your preset key and the extension path to your checkout. Only the final finding goes to stdout; tool results can include the full file, so do not return the raw JSON stream to the hosted caller.

```sh
review_log=$(mktemp)
(
  set -eo pipefail
  preset=qwen
  run_tmp=$(mktemp -d)
  trap 'rm -rf -- "$run_tmp"' EXIT
  TMPDIR="$run_tmp" AGENT_ONDEMAND_DIAGNOSTICS=1 \
  omp --cwd "$PWD" --config "$HOME/.omp/agent/agent-ondemand-offline.yml" \
  --no-extensions --extension "$HOME/projects/agent-ondemand" \
  --model "ondemand/$preset" --thinking off --no-prewalk --tools read \
  --max-time 60 --no-session --no-title --no-context-files --no-skills --no-rules --no-lsp \
  --mode json -p 'Read seats.js. Review its arithmetic. Report the faulty line, corrected expression, and expected result for the example in the file. One sentence; no edits.' \
  </dev/null 2>"$review_log" |
  jq -ers --arg id "$preset" '
    map(select(.type == "message_end" and .message.role == "assistant") | .message) | last
    | select(.provider == "ondemand" and .model == $id and .stopReason == "stop")
    | [.content[] | select(.type == "text") | .text] | join("\n") | select(length > 0)'
)
```

Treat a nonzero pipeline status as a failed review; do not retry with a hosted model. Inspect `$review_log` locally for `ready` (verified model and engine-specific placement), `inference-end` and the `shutdown` outcome, then delete it. The Linux launcher does not depend on the caller deleting `TMPDIR` for cleanup. Separate CLI processes do not share a port queue; run calls using the same port sequentially.

**Local inference is not strict local-only processing.** Anything returned to the hosted agent can enter its next provider request. If the report must stay private, redirect the final stdout to an access-controlled local file instead; do not send it or the logs back. `--tools read` and a clean working directory reduce exposure but are not a filesystem sandbox. The [integration check](#local-development) uses a temporary home without provider credentials and a loopback-only network.

## Engine adapters

`engine` can also name an absolute path to a trusted JavaScript module. An adapter runs with OMP's OS permissions. Version 3 receives the flattened `preset.args` and exposes:

- `describe(preset)` returns `contextWindow` for a runnable preset without starting an engine. The provider adds `preset.maxTokens` to its metadata. An adapter may instead return `{ unavailableReason: "…" }` to omit a known unsupported preset without hiding other models.
- `prepare(preset, { workspace, cwd, metadata, signal })` returns the foreground process `args`, optional `env`, optional `publicUrl`, and a private `request(path, init)` bound only to that process. It may return a canonical `model`.
- `probe({ request, preset, metadata, logs, signal })` proves the requested model and GPU inference. It returns `{ ready: true, model, modelId }`, `{ ready: false, retry: true }`, or `{ ready: false, reason }`.
- `complete({ request, preset, metadata, body, signal, modelId })` sends a streaming chat request only to that process and returns a `Response` in OpenAI Chat Completions SSE format. An adapter can translate a different engine protocol, but must preserve tool calls and tool results.

The bundled engines share the counted streaming chat request, not the launch or readiness protocol. Maya requires a fully resident Inkling-2-Mini on CUDA. **Strata is hybrid:** the GPU runs the forward pass and cached experts, while the CPU computes some routed expert misses by design. A CPU-only launch is not accepted. The [Strata guide](docs/strata.md) identifies the exact Swift bundle and explains the longer shutdown budget.

Dense Qwen3.8-27B requires patched tqserve. See the [tqLLM guide](docs/tqllm.md#flash-next-qualification-limit) for Flash-Next restrictions. Strata's deadline does not apply to tqLLM.

## Local development

```sh
bun test
bun run build
```

On Linux, `bun run test:lifecycle` exercises native OMP headless completion, `SIGTERM` and `SIGKILL` during startup, inference and tool use, engine crash and RPC cancellation with fixture engines. It needs a verified OMP release, Python, `ip` and user/PID/network namespaces, but no GPU or credentials. The observer checks exact process handles, reaping, port rebinding and socket/workspace removal **before** test cleanup or namespace exit. An unrelated live listener must survive every case.

On Linux with user/network namespaces enabled, `ip`, a verified OMP release, a GPU-enabled `llama-server`, and a local tool-capable Qwen GGUF, run the bounded integration check:

```sh
AGENT_ONDEMAND_SMOKE_MODEL=/absolute/path/to/qwen.gguf bun run test:omp
```

The check uses a temporary OMP home and a loopback-only network, not your accounts or settings. It exercises the mixed-provider guard, a headless file review using a separate offline overlay, startup and inference errors, and a real offline worker followed by an Agent Hub follow-up and cancellation. For the review it checks the delivered finding, verified model, engine shutdown and port release. The ordinary `bun test` command needs neither OMP nor a GPU.

The [tqLLM](docs/tqllm.md#local-qualification), [Maya](docs/maya.md#local-qualification) and [Strata](docs/strata.md#local-qualification) qualification checks exercise native OMP tool calls, exact tool-aware counts, private sockets, CUDA readiness and teardown.

For a one-session trial **without installing**, run the [offline session command](#run-an-offline-omp-session) from the checkout and add `--extension .`. Omit that flag if you already linked the plugin.
