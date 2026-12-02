import { absolutePath, loadAdapter, loadConfig } from "./config.js";
import { loadCompatibleHost } from "./compatibility.js";
import { EngineQueue, exitCleanupOptions } from "./launcher.js";

const PROVIDER = "ondemand";
const BASE = "http://127.0.0.1:1/v1";
const engines = new EngineQueue();
const requestOwner = Symbol("agent-ondemand request owner");
const costs = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
let traceId = 0;
function lifecycleTrace(model, port) {
  if (process.env.AGENT_ONDEMAND_DIAGNOSTICS !== "1") return;
  const id = ++traceId;
  return fields => console.error(JSON.stringify({ source: "agent-ondemand", id, provider: PROVIDER, model, port, ...fields }));
}
const policy = {
  "models.offline": true,
  "retry.modelFallback": false,
  "compaction.enabled": false,
  "task.workerThreads": 0,
};
// Send the agent request, not engine-specific generation defaults from OMP.
const agentRequestFields = new Set([
  "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format",
  "max_tokens", "max_completion_tokens", "stream", "stream_options",
]);

const isLocal = model => model?.provider === PROVIDER;

function missingPolicy(pi) {
  let missing;
  try {
    const settings = pi.pi.settings;
    missing = Object.entries(policy).filter(([id, value]) =>
      settings.rawValue({ segments: id.split("."), definition: {} }) !== value);
  } catch {
    return "On-Demand Models cannot read OMP's active routing settings.";
  }
  return missing.length === 0 ? undefined
    : `On-Demand Models requires an offline OMP session: ${missing.map(([id, value]) => `${id}=${value}`).join(", ")}.`;
}

function fail(stream, model, error, signal) {
  const reason = signal?.aborted ? "aborted" : "error";
  stream.push({ type: "error", reason, error: {
    role: "assistant", model: model.id, api: model.api, provider: model.provider, content: [], timestamp: Date.now(),
    stopReason: reason, errorMessage: error instanceof Error ? error.message : String(error),
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { ...costs, total: 0 } },
  } });
}

function closeRun(run) {
  if (!run) return;
  return run.closing ??= (async () => {
    run.controller.abort(new DOMException("Local turn ended.", "AbortError"));
    const engine = await run.engine?.catch(() => undefined);
    await engine?.close();
  })().finally(() => run.unregisterExit?.());
}

function registerSpawnGuard(pi, specs, disabledReason) {
  pi.on("before_subagent_spawn", (event, ctx) => {
    const patterns = event?.patterns;
    if (!Array.isArray(patterns) || !patterns.every(pattern => typeof pattern === "string")) {
      return { block: true, reason: "OMP did not supply the worker's model routes." };
    }
    const parent = ctx?.model;
    const localRoute = patterns.some(pattern => pattern.startsWith(`${PROVIDER}/`));
    if (!localRoute && !isLocal(parent)) return;
    if (disabledReason) return { block: true, reason: disabledReason };
    if (!isLocal(parent)) return { block: true, reason:
      "OMP cannot confine task labels and auxiliary inference to a local worker under another provider. Use an offline ondemand parent." };
    const reason = missingPolicy(pi);
    if (reason) return { block: true, reason };
    const id = patterns[0]?.slice(PROVIDER.length + 1).split(":", 1)[0];
    if (!localRoute || patterns.length !== 1 || !specs.has(id)) {
      return { block: true, reason: "A local parent must delegate to one exact ondemand/<preset> model, with no fallback." };
    }
    const port = specs.get(id).preset.port;
    if (!specs.has(parent.id)) return { block: true, reason: "Cannot verify the parent preset's port." };
    if (port === specs.get(parent.id).preset.port) {
      return { block: true, reason: `Worker preset ${id} uses its parent's port ${port}. Choose a preset on a different port.` };
    }
  });
}

export async function bindProvider(pi, loadHelpers, presets) {
  let host;
  try {
    host = await loadCompatibleHost(pi, loadHelpers);
  } catch (error) {
    const reason = `On-Demand Models disabled: ${error.message}`;
    if (typeof pi?.on !== "function") throw new Error(reason, { cause: error });
    // A factory that throws is discarded by OMP. Retain a denial for local
    // spawn patterns when possible, even though we advertise no models.
    registerSpawnGuard(pi, undefined, reason);
    return reason;
  }
  presets ??= await loadConfig(absolutePath(pi.pi.getAgentDir(), "OMP agent directory"));
  if (!presets.size) return;
  const specs = new Map();
  for (const [id, preset] of presets) {
    try {
      const adapter = await loadAdapter(preset.engine);
      const metadata = { ...await adapter.describe(preset), maxTokens: preset.maxTokens };
      if (metadata.unavailableReason !== undefined) {
        if (typeof metadata.unavailableReason !== "string" || !metadata.unavailableReason.trim()) throw new Error("invalid adapter unavailability reason");
        console.warn(`On-Demand Models: omitting ${PROVIDER}/${id}: ${metadata.unavailableReason}.`);
        continue;
      }
      if (!Number.isSafeInteger(metadata.contextWindow) || metadata.contextWindow < 1) {
        throw new Error("adapter must describe a positive context window");
      }
      if (metadata.maxTokens >= metadata.contextWindow) throw new Error("maxTokens must be smaller than the context window");
      specs.set(id, { adapter, preset, metadata });
    } catch (error) {
      throw new Error(`On-Demand Models preset ${id}: ${error.message}`, { cause: error });
    }
  }
  registerSpawnGuard(pi, specs);
  pi.on("session_before_compact", (_event, ctx) => isLocal(ctx.model) ? { cancel: true } : undefined);
  pi.on("session_before_tree", (_event, ctx) => isLocal(ctx.model) ? { cancel: true } : undefined);
  if (!specs.size) return;

  let run, finishing;
  function finish() {
    if (run) {
      const previous = run;
      run = undefined;
      finishing = closeRun(previous);
    }
    return finishing; // Disposal must also join a preceding agent_end.
  }

  pi.on("before_provider_request", ({ payload }, ctx) => {
    if (payload?.[requestOwner] !== true || !isLocal(ctx?.model) || typeof ctx.isIdle !== "function" || ctx.isIdle() !== false) return;
    // Agent Hub wake turns can use a different provider session ID. Bind to the
    // session that owns the request hook, not to OMP's provider cache identity.
    if (!run) {
      const model = ctx.model.id;
      const preset = specs.get(model)?.preset;
      const trace = lifecycleTrace(model, preset?.port);
      const owned = { presetId: model, cwd: ctx.cwd, ui: ctx.hasUI ? ctx.ui : undefined,
        checkPolicy: () => missingPolicy(pi), controller: new AbortController(), trace };
      owned.unregisterExit = host.registerCleanup("agent-ondemand", () => closeRun(owned), exitCleanupOptions(preset?.engine));
      if (typeof owned.unregisterExit !== "function") throw new Error("OMP did not return a cleanup registration handle.");
      run = owned;
    }
    return { ...payload, [requestOwner]: run };
  });
  pi.on("agent_end", finish);
  pi.on("session_shutdown", finish);
  pi.on("session_switch", finish);

  pi.registerProvider(PROVIDER, {
    api: "openai-completions",
    baseUrl: BASE,
    apiKey: "agent-ondemand-local",
    models: [...specs].map(([id, { preset, metadata }]) => ({
      id, name: `On-Demand Models · ${preset.name}${metadata.placement === "hybrid" ? " (CUDA + CPU experts)" : ""}`, input: ["text"], reasoning: false,
      contextWindow: metadata.contextWindow, maxTokens: metadata.maxTokens, cost: costs,
      compat: { supportsStore: false, supportsDeveloperRole: false, supportsStrictMode: false, maxTokensField: "max_tokens" },
    })),
    stream(model, context, options) {
      const output = host.createAssistantMessageEventStream();
      void dispatch(model, context, options).catch(error => fail(output, model, error, options?.signal));
      return output;

      async function dispatch(model, context, options) {
        const spec = specs.get(model.id);
        if (!spec) throw new Error(`On-Demand Models preset ${model.id} is not available.`);
        if (typeof options?.onPayload !== "function") throw new Error("On-Demand Models does not start for auxiliary model requests.");
        let owner, engine, requestSignal, inferenceStart;
        function endInference(outcome) {
          if (inferenceStart === undefined) return;
          owner.trace({ event: "inference-end", outcome, inferenceMs: Math.round(performance.now() - inferenceStart) });
          inferenceStart = undefined;
        }
        try {
          const native = host.streamOpenAICompletions({ ...model, baseUrl: BASE }, context, {
            ...options, headers: {}, apiKey: "agent-ondemand-local", maxHttpAttempts: 1,
            onPayload: async (payload, _model, signal) => {
              const authorized = await options.onPayload({ ...payload, [requestOwner]: true }, model, signal);
              const active = authorized?.[requestOwner];
              if (!active || active === true || model.id !== active.presetId || (owner && owner !== active)) {
                throw new Error("On-Demand Models only launches for an active agent turn on the selected preset.");
              }
              owner = active;
              const refusal = owner.checkPolicy();
              if (refusal) throw new Error(refusal);
              requestSignal = options.signal ? AbortSignal.any([options.signal, owner.controller.signal]) : owner.controller.signal;
              requestSignal.throwIfAborted();
              owner.engine ??= engines.acquire({
                ...spec, cwd: owner.cwd, signal: requestSignal, trace: owner.trace,
                onReady({ model, url }) {
                  const device = spec.metadata.placement === "hybrid" ? "CUDA + CPU experts" : "GPU";
                  owner.ui?.notify(`${model} ready on ${device}${url ? ` · ${url}` : ""}`, "info");
                },
              });
              engine = await owner.engine;
              delete authorized[requestOwner];
              return authorized;
            },
            fetch: async (url, init) => {
              if (!engine || String(url) !== `${BASE}/chat/completions` || init?.method !== "POST" || typeof init.body !== "string") {
                throw new Error("Unexpected On-Demand Models request; no network fallback is permitted.");
              }
              const refusal = owner.checkPolicy();
              if (refusal) throw new Error(refusal);
              const body = JSON.parse(init.body);
              for (const field in body) if (!agentRequestFields.has(field)) delete body[field];
              if (owner.trace) inferenceStart = performance.now();
              return engine.complete(body, init.signal ? AbortSignal.any([requestSignal, init.signal]) : requestSignal);
            },
          });
          for await (const event of native) {
            if (event.type === "error") {
              endInference(event.reason === "aborted" || requestSignal?.aborted ? "cancelled" : "failed");
              await closeRun(owner);
            } else if (event.type === "done") endInference("completed");
            output.push(event);
          }
          output.end(await native.result());
          endInference("completed");
        } catch (error) {
          endInference(requestSignal?.aborted ? "cancelled" : "failed");
          await closeRun(owner);
          throw error;
        }
      }
    },
  });
}
