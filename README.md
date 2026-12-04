![Agent On-Demand banner showing OhMyPi launching a local inference engine, verifying the model and GPU, and releasing resources when the work ends](docs/assets/banner.png)

# Agent On-Demand

If your GPU can hold only one model at a time, you can still use one model to write code and another to review it. Agent On-Demand is an open-source extension for [OhMyPi](https://github.com/can1357/oh-my-pi) (OMP) that lets you pick a local model for each turn. It starts and stops the corresponding inference engine for you.

## How it works

1. Configure your models as named [presets](#presets). Qualified presets appear under **On-Demand Models** in `/model`. Browsing the catalog never starts an engine.
2. In an [offline OMP session](#run-an-offline-omp-session), select `ondemand/<preset>` and send a prompt. Inference waits for the engine to start and pass checks for model identity, context capacity, and GPU execution.
3. OMP runs the agent and its tools. The extension stops the engine when the turn ends or is cancelled, freeing its GPU and host memory for the next model or another workload.

Failed checks stop the run without a CPU-only or hosted fallback.

**Same port.** If the presets all use port `8080` in one OMP process, their turns wait in arrival order. The next engine starts after the previous one stops, so the models can take turns on one GPU. Separate OMP processes have separate queues.

**Separate ports.** Engines on `8080` and `8081` can run at the same time if they and any other workloads fit in the available GPU and host memory. You decide which workloads overlap. See [ownership and contention](docs/security.md#ownership-and-contention) for port and cleanup behavior.

```mermaid
---
config:
  theme: base
  themeVariables:
    darkMode: true
    primaryColor: '#14232e'
    primaryTextColor: '#edf5fa'
    primaryBorderColor: '#7daed5'
    lineColor: '#77ed9f'
    clusterBkg: '#0b151e'
    clusterBorder: '#54748f'
    titleColor: '#edf5fa'
---
flowchart TB
    accTitle: How port numbers affect engine concurrency
    accDescr: Within one OMP process, the review model waits for the coding engine to stop when both use port 8080. The engines can run together on ports 8080 and 8081 if both fit.

    subgraph sequential["Shared port · one GPU"]
        direction LR
        codeTurn("Coding turn<br/>port 8080") --> freed("Engine stops<br/>GPU memory freed") --> reviewTurn("Review turn<br/>port 8080")
    end

    subgraph concurrent["Separate ports · can overlap if both fit"]
        direction LR
        codeEngine("Coding engine<br/>port 8080") ~~~ reviewEngine("Review engine<br/>port 8081")
    end

    sequential ~~~ concurrent
    classDef active fill:#112d24,stroke:#77ed9f,color:#edf5fa,stroke-width:2px
    class codeTurn,reviewTurn,codeEngine,reviewEngine active
```

## Supported inference engines

| Engine | Qualified example |
|---|---|
| llama.cpp | Qwen3.8-27B with full GPU offload |
| tqLLM | Dense Qwen3.8-27B on the patched CUDA build |
| Project Maya | Inkling-2-Mini on one CUDA GPU |
| Strata Terminal | Swift IQ3_S with hybrid CPU/GPU inference |

See the [compatibility matrix](docs/omp-compatibility.md#engine-matrix) for qualified builds, models, and hardware requirements.

Local agents and subagents can run together in an offline OMP session. A hosted agent with shell access to the GPU machine can instead launch a [separate offline headless OMP session](#headless-review-from-a-hosted-session) for a bounded task. Native delegation from a hosted parent to a local worker is blocked.

## OMP compatibility

**Supported:** OMP 19.4.0 and 19.4.1 on Linux x86-64. See the [compatibility matrix](docs/omp-compatibility.md#engine-matrix) for tested engines, models, and [Linux requirements](docs/omp-compatibility.md#linux-lifecycle-prerequisites). An unsupported OMP version cannot start an engine. Other platforms are not qualified.

## Install from GitHub

Install the `v0.1.0` release tag with a supported OMP version. The example uses a named profile to isolate its settings and plugins from your usual sessions. OMP needs Git for GitHub installs and uses its bundled Bun.

```sh
export OMP_PROFILE=local-inference
omp plugin install 'github:davidandrewcope/agent-ondemand#v0.1.0'
omp plugin list
```

For the development branch, use `omp plugin install 'github:davidandrewcope/agent-ondemand#main'`. You can also pin a full commit SHA in the quoted install spec. See the [release procedure](docs/release.md) for tag details.

An install-time `Settings not initialized` notice can come from OMP's plugin validator. Check that installation succeeds, then [configure a preset](#presets) and use the model catalog in a fresh OMP process.

- **Upgrade the same ref:** Run `omp plugin upgrade agent-ondemand`. A pinned tag or commit stays pinned. To move to a different tag or commit, run `omp plugin install` again with that ref.
- **Uninstall:** Run `omp plugin uninstall agent-ondemand` in the same profile. Your preset, model files, and engine are not removed. Restart open OMP sessions after either change.
- **Local development:** Use `omp plugin install "$PWD"` from the checkout to link it, or add `--extension .` to a launch command for a one-session trial. OMP loads source, including uncommitted edits in a linked checkout. Keep that checkout at the linked path. Update it with `git pull --ff-only`, not `omp plugin upgrade`.

## Presets

Save your presets as `agent-ondemand.yml` in the active agent directory: `~/.omp/agent` by default, or `~/.omp/profiles/local-inference/agent` for the profile above in the default layout. Run `omp config path` to confirm the location. `AGENT_ONDEMAND_CONFIG` can point to an absolute preset file for a one-off test. No entries in `models.yml` or project agents are required. The plugin does not install engines or download weights.

```yaml
presets:
  qwen:
    name: Qwen 27B
    engine: llama.cpp
    executable: /usr/local/bin/llama-server
    model: /srv/models/cache/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
    maxTokens: 512
    args:
      - [--ctx-size, "32768"]
      - [--flash-attn, "on"]
      - --jinja
      - [--chat-template-kwargs, '{"enable_thinking":false}']
      - --no-mmproj
      - [--cache-type-k, q8_0]
      - [--cache-type-v, q8_0]
```

Other verified examples: [tqLLM dense Qwen](docs/tqllm.md#example-preset), [Project Maya Inkling-2-Mini](docs/maya.md#example-preset), and [Strata Swift hybrid](docs/strata.md#configuration). Copy individual entries under one `presets` key. The `engine` default is `llama.cpp`. Public loopback `port` defaults to `8080`. `startupTimeoutMs` and `requestTimeoutMs` default to 120 seconds each. `name` defaults to the preset key.

`args` are literal engine arguments. A flat list and a list grouped as `[flag, value]` are equivalent. Quote numbers and booleans to keep them strings. Use absolute paths and do not use shell substitutions.

For llama.cpp, set context **once** with `--ctx-size` or `-c`; the plugin uses it for `/model` and checks it against the running server. The default is 8192. `maxTokens` is OMP's output limit (default 2048), not an engine flag. It must be smaller than the context. OMP still sends messages, tool definitions, and an output budget, but the engine controls sampling and chat-template defaults.

For llama.cpp, the plugin supplies the exact model, loopback listener and private socket, web UI, offline mode, one slot, and full GPU offload. Omit `--model`, `--host`, `--port`, `--offline`, `--parallel 1`, and `--n-gpu-layers 99` from your launch flags; the adapter rejects overrides of these managed settings. No GPU field or idle-GPU check is needed. The engine selects placement. The adapter verifies the GGUF and full layer offload and does not retry on CPU or another provider.

Run `omp models ondemand` or open `/model` to check catalog registration. Neither starts an engine. Launch verifies model identity and placement according to that engine's contract, not merely the advertised catalog name.

## Run an offline OMP session

Save the following settings as `agent-ondemand-offline.yml` in your active OMP agent directory. This overlay is separate from `agent-ondemand.yml`, which only contains engine presets.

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
agent_dir="$HOME/.omp/profiles/local-inference/agent" # adjust for the active profile
omp --config "$agent_dir/agent-ondemand-offline.yml" --model ondemand/qwen
```

Use an offline `ondemand` parent and one exact `ondemand/<preset>` for each worker. The worker must use a different port from its parent, and both engines must fit at once. Sibling workers can share a port and take turns. Use `^` to select a worker in the composer and `Alt+A` for Agent Hub. An explicitly selected built-in task worker also requires OMP's model-role approval.

**Native delegation from a hosted parent to a local worker is blocked.** OMP can send the task label to the parent's provider before the worker runs. Use a [separate offline CLI session](#headless-review-from-a-hosted-session) instead. See [security and resource ownership](docs/security.md) for tool, process, and privacy limits.

The extension stops its owned server at the end of the active turn or on cancellation. Agent Hub keeps the worker transcript. A follow-up is a new turn and starts the same preset again. When automatic compaction is off, start a fresh task if its history no longer fits the preset.

The [security guide](docs/security.md#ownership-and-contention) explains the same-port queue, process ownership, reaping deadlines, and diagnostics. Different ports do not reserve GPU or host memory.

## Headless review from a hosted session

A hosted agent with shell access to the GPU machine can invoke a **separate `omp -p` process**. The new process starts a fresh local session with the [offline settings above](#run-an-offline-omp-session); the caller's session stays online. This is a CLI call that returns stdout, not a native `task`: it does not create a worker in the caller's Agent Hub or inherit its conversation.

For a bounded review, use a directory containing only the file to review (here, `seats.js`). Run this in Bash with `jq` installed. Select a profile with Agent On-Demand installed and set `agent_dir` as above. Return only the final finding, not the JSON stream or diagnostics.

```sh
review_log=$(mktemp)
(
  set -eo pipefail
  preset=qwen
  plugin_dir=$(omp plugin list --json | jq -er '.npm[] | select(.name == "agent-ondemand" and .enabled) | .path')
  AGENT_ONDEMAND_DIAGNOSTICS=1 \
  omp --cwd "$PWD" --config "$agent_dir/agent-ondemand-offline.yml" \
  --no-extensions --extension "$plugin_dir" \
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

Treat a nonzero pipeline status as a failed review. Do not retry with a hosted model. Inspect `$review_log` locally for `ready`, `inference-end` and `shutdown` before removing it. [Local inference is not local-only processing](docs/security.md#what-stays-local): a finding returned to a hosted agent can enter its next provider request. Keep sensitive reports local.

## Engine adapters

`engine` can also name an absolute path to a trusted JavaScript module. An adapter runs with OMP's OS permissions. Version 3 receives the flattened `preset.args` and exposes:

- `describe(preset)` returns `contextWindow` for a runnable preset without starting an engine. The provider adds `preset.maxTokens` to its metadata. An adapter may instead return `{ unavailableReason: "…" }` to omit a known unsupported preset without hiding other models.
- `prepare(preset, { workspace, cwd, metadata, signal })` returns the foreground process `args`, optional `env`, optional `publicUrl`, and a private `request(path, init)` bound only to that process. It may return a canonical `model`.
- `probe({ request, preset, metadata, logs, signal })` proves the requested model and GPU inference. It returns `{ ready: true, model, modelId }`, `{ ready: false, retry: true }`, or `{ ready: false, reason }`.
- `complete({ request, preset, metadata, body, signal, modelId })` sends a streaming chat request only to that process and returns a `Response` in OpenAI Chat Completions SSE format. An adapter can translate a different engine protocol, but must preserve tool calls and tool results.

See the [engine matrix](docs/omp-compatibility.md#engine-matrix) for qualified configurations. An adapter is trusted code, not an isolation boundary.

## Local development

```sh
bun test
bun run build
```

`bun run test:install` checks GitHub installation, a revision switch, upgrade, and uninstall in disposable profiles without inference. `bun run test:lifecycle` exercises the Linux process lease with fixture engines and a verified OMP executable. The [compatibility guide](docs/omp-compatibility.md) describes the GPU qualification matrix and what must be retested if a runtime contract changes.

See the [release checklist and notes](docs/release.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
