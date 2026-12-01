# agent-ondemand

An OMP extension that starts local inference engines on demand. Each preset appears in `/model` under the `ondemand` provider, with an **On-Demand Models** label. The selector is `ondemand/<preset>`. Listing or inspecting the presets never starts an engine. OMP owns the agent and its tools; the extension owns inference and the engine process.

**Ports control concurrency.** In the example below, OMP can run `qwen` on port `8080` and `small-coder` on `8081` at the same time if both models fit. Give them the same port instead, and OMP can still request both agents, but only one engine runs at a time. The second waits until the first stops. This first-in, first-out queue is intentional and applies within one OMP process. Cancelling a queued run leaves the active engine alone. A port occupied by an unrelated listener or another OMP process is refused, not shared.

## Permanent installation from a local checkout

With OMP 19.4.0, run this once **from the root of this checkout** (the directory containing `package.json`):

```sh
omp install "$PWD"
omp plugin list
```

A local path tells OMP to link the checkout for your user. Keep the checkout at that path. OMP loads `src/index.js` directly, so you do not need to build `dist`, publish an npm package, or pass `--extension` on each launch.

Keep your existing [presets](#presets), or create `~/.omp/agent/agent-ondemand.yml` with at least one preset. The plugin does not install an inference engine or download models. Restart OMP from any project and open `/model`. A preset named `qwen` should appear as `ondemand/qwen`. Listing the models does not start a server. To run inference, use the [offline session settings](#run-with-omp-1940) below.

**Update:** Update the files in the linked checkout and restart OMP. **Uninstall:** Run `omp plugin uninstall agent-ondemand`, then restart OMP. You can keep your presets for a later reinstall.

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

`engine` defaults to `llama.cpp`. The loopback web UI uses port `8080` unless overridden and is available only while the engine runs. `startupTimeoutMs` and `requestTimeoutMs` default to 120 seconds each. `name` defaults to the preset key.

`args` contains literal engine arguments in command-line order. A flat list and a list grouped as `[flag, value]` are equivalent. Quote numbers and booleans to keep them strings. A path containing spaces is one string. There is no shell: replace `${SPEC_ARGS[@]}` with the actual arguments. New tuning flags need no plugin update.

For llama.cpp, set context **once** with `--ctx-size` or `-c`; the plugin uses it for `/model` and checks it against the running server. The default is 8192. `maxTokens` is OMP's output limit (default 2048), not an engine flag. It must be smaller than the context. OMP still sends messages, tool definitions, and an output budget, but the engine controls sampling and chat-template defaults.

The plugin supplies the exact model, loopback listener and private socket, web UI, offline mode, one slot, and full GPU offload. Omit `--model`, `--host`, `--port`, `--offline`, `--parallel 1`, and `--n-gpu-layers 99` from your launch flags; the adapter rejects overrides of these managed settings. No GPU field or idle-GPU check is needed. The engine selects placement. The adapter verifies the GGUF and full layer offload and does not retry on CPU or another provider.

**Migrating:** Move `options.maxTokens` to the preset's `maxTokens`. Replace `options.contextSize`, `options.devices`, and `options.chatTemplateKwargs` with native arguments such as `[--ctx-size, "8192"]`, `[--device, "CUDA0,CUDA1"]`, and `[--chat-template-kwargs, '{"enable_thinking":false}']`. Remove the `options` mapping. For older reviewer configs, also remove `enableTool` and rename `reviewTimeoutMs` to `requestTimeoutMs`. There is no separate review command or tool.

## Run with OMP 19.4.0

**Hosted parent → local worker is blocked on OMP 19.4.0**, even with an explicitly approved `task` model. The worker's main model selection does not constrain the parent's task-label request. The label can contain the assignment. Neither selecting `ondemand/qwen` nor turning off retry fallback fixes that. See the [release-source findings and upstream proposal](docs/mixed-provider.md).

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

## Engine adapters

`engine` can also name an absolute path to a trusted JavaScript module. An adapter runs with OMP's OS permissions. Version 3 receives the flattened `preset.args` and exposes:

- `describe(preset)` returns `contextWindow` for the catalog without starting an engine. The provider adds `preset.maxTokens` to the metadata.
- `prepare(preset, { workspace, cwd, metadata, signal })` returns the foreground process `args`, optional `env`, optional `publicUrl`, and a private `request(path, init)` bound only to that process. It may return a canonical `model`.
- `probe({ request, preset, metadata, logs, signal })` proves the requested model and GPU inference. It returns `{ ready: true, model, modelId }`, `{ ready: false, retry: true }`, or `{ ready: false, reason }`.
- `complete({ request, preset, metadata, body, signal, modelId })` sends a streaming chat request only to that process and returns a `Response` in OpenAI Chat Completions SSE format. An adapter can translate a different engine protocol, but must preserve tool calls and tool results.

llama.cpp is the only bundled adapter. Strata, Project Maya, and tqLLM need their own readiness and streaming adapters. Keeping weights in RAM or SSD is not CPU fallback if the adapter verifies GPU inference.

## Local development

```sh
bun test
bun run build
```

On Linux with user/network namespaces enabled, `ip`, OMP 19.4.0, a GPU-enabled `llama-server`, and a local tool-capable Qwen GGUF, run the bounded integration check:

```sh
AGENT_ONDEMAND_SMOKE_MODEL=/absolute/path/to/qwen.gguf bun run test:omp
```

The check uses a temporary OMP home and a loopback-only network, not your accounts or settings. It exercises the native mixed-route refusal with a simulated non-local provider, startup and inference errors, a real offline llama.cpp worker, and a follow-up and cancellation in Agent Hub. The ordinary `bun test` command needs neither OMP nor a GPU.

For a one-session trial **without installing**, run the command in [Run with OMP 19.4.0](#run-with-omp-1940) from the checkout and add `--extension .`. Omit that flag if you already linked the plugin.
