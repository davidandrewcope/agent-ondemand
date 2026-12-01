import { loadAdapter } from "./config.js";
import { EngineQueue } from "./launcher.js";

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
  if (pi.pi.VERSION !== "19.4.0") return "This OMP version has not been verified for local-only routing.";
  const settings = pi.pi.settings;
  const missing = Object.entries(policy).filter(([id, value]) =>
    settings.rawValue({ segments: id.split("."), definition: {} }) !== value);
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

export async function bindProvider(pi, presets, host) {
  const specs = new Map();
  for (const [id, preset] of presets) {
    try {
      const adapter = await loadAdapter(preset.engine);
      const metadata = { ...await adapter.describe(preset), maxTokens: preset.maxTokens };
      if (!Number.isSafeInteger(metadata.contextWindow) || metadata.contextWindow < 1) {
        throw new Error("adapter must describe a positive context window");
      }
      if (metadata.maxTokens >= metadata.contextWindow) throw new Error("maxTokens must be smaller than the context window");
      specs.set(id, { adapter, preset, metadata });
    } catch (error) {
      throw new Error(`On-Demand Models preset ${id}: ${error.message}`, { cause: error });
    }
  }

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
    if (payload?.[requestOwner] !== true || !isLocal(ctx.model) || ctx.isIdle()) return;
    // Agent Hub wake turns can use a different provider session ID. Bind to the
    // session that owns the request hook, not to OMP's provider cache identity.
    if (!run) {
      const model = ctx.model.id;
      const trace = lifecycleTrace(model, specs.get(model)?.preset.port);
      run = { presetId: model, cwd: ctx.cwd, ui: ctx.hasUI ? ctx.ui : undefined,
        checkPolicy: () => missingPolicy(pi), controller: new AbortController(), trace };
      const owned = run;
      owned.unregisterExit = host.onProcessExit?.(() => closeRun(owned));
    }
    return { ...payload, [requestOwner]: run };
  });
  pi.on("agent_end", finish);
  pi.on("session_shutdown", finish);
  pi.on("session_switch", finish);
  pi.on("before_subagent_spawn", (event, ctx) => {
    const routes = event.patterns.filter(pattern => pattern.startsWith(`${PROVIDER}/`));
    if (routes.length === 0 && !isLocal(ctx.model)) return;
    if (!isLocal(ctx.model)) return { block: true, reason:
      "OMP 19.4 cannot confine task labels and auxiliary inference to a local worker under another provider. Use an offline ondemand parent." };
    const reason = missingPolicy(pi);
    if (reason) return { block: true, reason };
    const [route] = routes;
    const id = route?.slice(PROVIDER.length + 1).split(":", 1)[0];
    if (event.patterns.length !== 1 || routes.length !== 1 || !specs.has(id)) {
      return { block: true, reason: "A local parent must delegate to one exact ondemand/<preset> model, with no fallback." };
    }
    const port = specs.get(id).preset.port;
    const parentPort = specs.get(ctx.model.id)?.preset.port;
    if (port === parentPort) {
      return { block: true, reason: `Worker preset ${id} uses its parent's port ${port}. Choose a preset on a different port.` };
    }
  });
  pi.on("session_before_compact", (_event, ctx) => isLocal(ctx.model) ? { cancel: true } : undefined);
  pi.on("session_before_tree", (_event, ctx) => isLocal(ctx.model) ? { cancel: true } : undefined);

  pi.registerProvider(PROVIDER, {
    api: "openai-completions",
    baseUrl: BASE,
    apiKey: "agent-ondemand-local",
    models: [...specs].map(([id, { preset, metadata }]) => ({
      id, name: `On-Demand Models · ${preset.name}`, input: ["text"], reasoning: false,
      contextWindow: metadata.contextWindow, maxTokens: metadata.maxTokens, cost: costs,
      compat: { supportsStore: false, supportsDeveloperRole: false, supportsStrictMode: false, maxTokensField: "max_tokens" },
    })),
    stream(model, context, options) {
      const output = host.createAssistantMessageEventStream();
      void dispatch(model, context, options).catch(error => fail(output, model, error, options?.signal));
      return output;

      async function dispatch(model, context, options) {
        if (!options?.onPayload) throw new Error("On-Demand Models does not start for auxiliary model requests.");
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
                ...specs.get(model.id), cwd: owner.cwd, signal: requestSignal, trace: owner.trace,
                onReady({ model, url }) { owner.ui?.notify(url ? `${model} ready on GPU · ${url}` : `${model} ready on GPU`, "info"); },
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
