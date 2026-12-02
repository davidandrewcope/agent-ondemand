# OMP compatibility and release qualification

Agent On-Demand admits **exact OMP releases**, not a semver range. There is no setting to bypass the gate. The [allowlist and preflight](../src/compatibility.js) run before preset adapter loading or provider registration. The reported version identifies a release; it is not authentication of a patched or malicious host.

| Verified OMP release | Upstream source | Verification environment |
| --- | --- | --- |
| [19.4.0](https://github.com/can1357/oh-my-pi/releases/tag/v19.4.0) | [`b28a3d9`](https://github.com/can1357/oh-my-pi/tree/b28a3d938dfc2dc51a94c4e068e7f5041f77379a) | Installed Linux x86-64 CLI; isolated test homes and loopback network |
| [19.4.1](https://github.com/can1357/oh-my-pi/releases/tag/v19.4.1) | [`4d358eb`](https://github.com/can1357/oh-my-pi/tree/4d358eb90b1805528527240c7819dfe32edd3263) | Separate Linux x86-64 release binary, checked against GitHub's release asset SHA-256; same isolation |

These releases are qualified on Linux x86-64, with the [offline routing settings](../README.md#run-an-offline-omp-session). No native hosted-parent → local-worker delegation is supported. An exact version/API match is a compatibility gate, not authentication of a local executable or proof of support on other platforms.

## Engine matrix

The GPU qualification below used an RTX 3090 on Linux x86-64. Both OMP releases were exercised with each reference preset. The examples are not a guarantee that another GPU, quantization, context size, or engine revision will fit or pass teardown.

| Engine | Reference version or build | Verified model and context | Runtime requirements and unsupported configurations |
| --- | --- | --- | --- |
| [llama.cpp](../README.md#presets) | `llama-server` build `12675` (`c212d25ad`); other builds must expose the same Unix socket, identity, placement and exact-count interfaces | Qwen3.8-27B `UD-Q4_K_XL` GGUF; 32,768 tokens, one slot, full layer offload | GPU-enabled build with private Unix and loopback listeners. No CPU/partial layer offload, remote backend or model router. |
| [tqLLM](tqllm.md) | v1.7.0 (`0504e53`) **with this repository's patch**, private protocol 1 | Dense Qwen3.8-27B `UD-Q4_K_XL` GGUF; 32,768 tokens, one slot | CUDA build. Stock `tqserve`, Flash-Next `.tqfn`, multiple slots, peer routing, split ranks and weight-replacing adapters are unsupported. |
| [Project Maya](maya.md) | Inkling fork 1.1.70 (`e819852`); native `maya-ik2` plus pinned frontend | Single-file Inkling-2-Mini `UD-Q4_K_XL`, 131,072 tokens with MTP on both releases. Also 8,192 without MTP in a normal turn on 19.4.1 | CUDA on one card with full expert residency and the fork's Python venv. Other models/quants, split GPUs, CPU expert lanes and managed KV are unsupported. |
| [Strata Terminal](strata.md) | v0.2.18 (`6e38f58`), exact local `sm_86` engine 0.1.64 binary pinned by SHA-256 | Two-shard Swift 1.5 IQ3_S plus the reviewed pack, profile, tokenizer and MTP; 131,072 tokens, one slot | One NVIDIA `sm_86` GPU, enough host RAM, pinned frontend and Python 3.11+ venv. Intentional CPU expert math with verified CUDA execution. Other binaries, presets, placements and CPU-only inference are unsupported. |

OMP input is text plus tool schemas, calls and results. Image input is not advertised. None of the engines uses hosted fallback. An entry in `/model` means the preset passed discovery, not that its files, GPU placement, or available resources have passed startup checks.

## Linux lifecycle prerequisites

- Linux x86-64 with `python3` 3.9+ and standard-library `ctypes` on `PATH` for the lease. Engine-specific venvs are separate. The stock lease needs no extra Python packages.
- Kernel `pidfd_open` support (introduced in Linux 5.3), permission to become a child subreaper with `prctl(PR_SET_CHILD_SUBREAPER)`, readable `/proc/thread-self/children`, writable private temporary storage, and loopback and Unix sockets. A sandbox or container that blocks these operations fails launch rather than starting an unowned engine. Use a short `TMPDIR` if Unix socket paths do not fit.
- Real GPU runs also need the drivers and dependencies in each engine guide. Test-only requirements for `test:lifecycle` and the GPU harnesses are `unshare`, working user/network/PID namespaces and `ip`. The CUDA observers use `nvidia-smi`; the Strata observer uses `ss` as well. Production does not create these test namespaces.

macOS, Windows and other CPU architectures are not qualified. The non-Linux direct-child path does not make the Linux promises about parent `SIGKILL` or adopted descendants. Do not rely on it for release support. See [ownership and contention](security.md#ownership-and-contention) for deadlines, scope and resource coordination.

## What is detectable

At activation, the plugin reads `pi.pi.VERSION` and checks that the following are callable: `pi.on`, `pi.registerProvider`, `pi.pi.getAgentDir`, `pi.pi.settings.rawValue`, `createAssistantMessageEventStream` from `@oh-my-pi/pi-ai`, `streamOpenAICompletions` from its `providers/openai-completions` module, and `postmortem.register` from `@oh-my-pi/pi-utils`. The cleanup registration must also return an unregister function before an engine can start.

If a version or API check fails, the plugin reports why and advertises no models. If the event API is available, it still registers a denial for local spawn routes. Without that API it fails to load. Do not submit private work to an unsupported host: an extension cannot enforce a veto that the host never delivers.

In the two inspected releases, `on` is typed with event-name overloads, but its [implementation](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/coding-agent/src/extensibility/extensions/loader.ts#L245-L249) simply stores a handler under a string key. The runner's `hasHandlers` tests for installed listeners, not supported behavior. OMP's extension *discovery* capabilities describe loadable resources, not event delivery, privacy or shutdown guarantees. We found no public capability bit or negotiated extension ABI for the contracts below. Successful imports, handler registration and a visible catalog entry are necessary, not sufficient.

## What must be verified by behavior

- **Catalog and transport.** The host loads the extension for CLI catalog listing and sessions, including child sessions. `registerProvider` publishes exact `ondemand/<preset>` IDs, context windows and output limits without opening a server. The registered `stream` uses OMP's OpenAI serializer for messages, tool calls/results and SSE. It relies on the [transport](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/ai/src/providers/openai-completions.ts#L1091-L1127) awaiting `onPayload`, retaining its replacement, honoring the supplied `fetch`, abort signal and attempt limit, and returning an async event stream with a terminal result. Forwarded `done` and `error` events and `push`/`end`/`result` must settle callers correctly. Only the adapter sends inference over the engine's private transport.
- **Turn authorization.** `before_provider_request` must run with the actual session, `ctx.model`, `ctx.cwd`, and `ctx.isIdle() === false`, and preserve the in-process request-owner symbol in the returned payload. A missing owner, wrong preset, or auxiliary call without the turn hook cannot launch an engine. UI `hasUI`/`notify` is for readiness notices, not authorization.
- **Routing and summaries.** `settings.rawValue` must expose the configured values of `models.offline`, `retry.modelFallback`, `compaction.enabled` and `task.workerThreads`. Unknown, unreadable or wrong values do not authorize local dispatch. The plugin reads policy at spawn, request and transport boundaries. Native task preflight must expose expanded `patterns` and honor `{block: true}` **before** task labels, resolution fallback or dispatch. Global offline mode must confine auxiliary inference to the active provider. Compaction and tree summaries must honor their `{cancel: true}` vetoes. See the [pinned routing analysis](mixed-provider.md), [spawn veto](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/coding-agent/src/task/structured-subagent.ts#L639-L670) and [parent-scoped label](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/coding-agent/src/task/executor.ts#L2059-L2077). A new version or a new field is not permission to remove the hosted-parent guard.
- **Worker lifetime.** `agent_end`, `session_switch` and `session_shutdown` must release the correct turn. An Agent Hub follow-up must bind to its worker session, not launch under the parent or reuse a stale request. In-process workers share the port queue through teardown; a parent and its worker cannot share a port. OMP must propagate cancellation and await the [exit-only cleanup callback](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/utils/src/postmortem.ts#L899-L950) on orderly exit. OMP cannot run any callback after `SIGKILL`; that case depends on OS ownership, not hook availability.

The engine checks listed in the [matrix](#engine-matrix) complement, not replace, these host checks.

Strata explicitly permits CPU expert computation alongside verified CUDA work. Only its registered exit callback requests a longer host wait: 12 seconds for the result of a 10-second native reaping budget. The extra time is for reporting, not for accepting a late native exit. Both pinned OMP versions expose [`deadlineMs` on exit cleanup](https://github.com/can1357/oh-my-pi/blob/4d358eb90b1805528527240c7819dfe32edd3263/packages/utils/src/postmortem.ts#L899-L950). See [Strata requirements and qualification](strata.md).

## Qualifying another release

1. Select a **published stable tag** from [upstream releases](https://github.com/can1357/oh-my-pi/releases). Record the tag, source commit, platform and executable digest. Compare the tagged implementations above, especially task labels, fallback, hook ordering, streaming, Agent Hub revival and exit handling. A patch release can change these behaviors without changing any method names.
2. Use a disposable copy of the plugin, not the checkout linked into your OMP installation. Add only the candidate's exact version to that copy's allowlist. Download the matching upstream executable into a temporary `bin/omp`, verify its SHA-256 against the release metadata **before executing it**, and make it executable. Do not run a global install or change the operator's profile.
3. Use the commands below for the fixture and llama.cpp checks. Then run the [tqLLM](tqllm.md#local-qualification), [Maya](maya.md#local-qualification) and [Strata](strata.md#local-qualification) checks on their qualified hardware and presets before extending support to another OMP release. Set `candidate_bin` to the candidate's bin directory, `candidate_version` to its exact version, and `AGENT_ONDEMAND_SMOKE_MODEL` to the qualified local llama.cpp GGUF. The test version variable cannot enable a production release.

   ```sh
   (
     set -e
     export PATH="$candidate_bin:$PATH"
     export AGENT_ONDEMAND_TEST_OMP_VERSION="$candidate_version"
     export AGENT_ONDEMAND_SMOKE_MODEL
     test "$(command -v omp)" = "$candidate_bin/omp"
     bun test
     bun run build
     bun run test:lifecycle
     bun run test:omp
   )
   ```

4. Require catalog registration **without engine startup**, refusal of hosted delegation **without any auxiliary completion**, refusal of online local inference, and a real offline file review with the exact model and GPU offload. Require native offline delegation, a second prompt to the same focused Agent Hub worker, and cancellation. The lifecycle matrix must independently verify engine/descendant exit and reaping, socket/workspace removal, port release and survival of an unrelated listener **before** namespace teardown. A successful CLI exit or an absent shutdown log alone proves none of these.
5. Admit the release in the linked checkout only after these checks pass. Update the exact-version regression cases and this table, then rerun the matrix for every listed release. If the candidate cannot be obtained, a prerequisite is unavailable, or any required behavior fails, leave it unsupported. Record the failing check; do not compensate with a version range or by skipping a routing guard.
