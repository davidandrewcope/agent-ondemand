import { realpath, stat } from "node:fs/promises";
import { integer } from "../config.js";
import { basename, isAbsolute } from "node:path";

export const version = 3;
const MODEL = /(?:^|\s)model_path:\s*["']?(.+?)["']?\s*$/m;
const OFFLOAD = /offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers?\s+to\s+GPU/i;
const DEFAULT_CONTEXT = 8192;

// These flags can replace the managed model, listener, offline policy or readiness checks.
// Other flags belong to llama.cpp, not to the preset schema.
const managedFlags = new Set([
  "--", "-m", "--model", "-mu", "--model-url", "-dr", "--docker-repo",
  "-hf", "-hfr", "--hf-repo", "-hff", "--hf-file", "-hft", "--hf-token",
  "--models-dir", "--models-preset", "--host", "--port", "--reuse-port", "--api-prefix",
  "--api-key", "--api-key-file", "--ssl-key-file", "--ssl-cert-file", "--path",
  "--cors-origins", "--offline", "--no-offline", "--rpc", "--connect", "--connect-code",
  "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf", "-mmu", "--mmproj-url",
  "--media-allow-private-urls", "--props", "-np", "--parallel", "--kv-unified-per-slot",
  "-ngl", "--gpu-layers", "--n-gpu-layers", "-fit", "--fit",
  "-ot", "--override-tensor", "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe",
  "--ui", "--webui", "--no-ui", "--no-webui", "-ag", "--agent", "-no-ag", "--no-agent",
  "--ui-mcp-proxy", "--webui-mcp-proxy", "--no-ui-mcp-proxy", "--no-webui-mcp-proxy",
  "--ui-mcp-proxy-allow-private-urls", "--tools", "--tools-runtime",
  "--allow-unauthenticated-tools", "--mcp-servers-config", "--mcp-servers-json",
  "--slots", "--no-slots", "--log-disable", "--log-file", "-lv", "--verbosity", "--log-verbosity",
]);

function readContextArg(args) {
  let contextWindow;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    const name = arg.split("=", 1)[0];
    const flag = name.startsWith("--") ? name.replaceAll("_", "-") : name;
    if (managedFlags.has(flag)) {
      throw new Error(`llama.cpp flag ${name} is managed by agent-ondemand; remove it from args.`);
    }
    if (flag !== "-c" && flag !== "--ctx-size") continue;
    if (contextWindow !== undefined) throw new Error("Specify --ctx-size or -c only once in args.");
    const value = arg === name ? args[++i] : undefined;
    if (!value || !/^[0-9]+$/.test(value)) throw new Error(`Use ${name} followed by a positive context size as a separate argument.`);
    contextWindow = integer(Number(value), "llama.cpp context size", 1, 2147483647);
  }
  return contextWindow;
}

function equalPath(a, b) {
  const normalize = path => path.replace(/\\/g, "/").replace(/\/+$/, "");
  return normalize(a) === normalize(b);
}

export function describe(preset) {
  const contextArg = readContextArg(preset.args);
  if (!isAbsolute(preset.model) || !preset.model.toLowerCase().endsWith(".gguf")) {
    throw new Error("llama.cpp presets require an absolute local GGUF path.");
  }
  return { contextWindow: contextArg ?? DEFAULT_CONTEXT, hasContextArg: contextArg !== undefined };
}

export async function prepare(preset, { workspace, metadata }) {
  const model = await realpath(preset.model);
  if (!(await stat(model)).isFile() || !model.toLowerCase().endsWith(".gguf")) throw new Error("llama.cpp preset model must be a local GGUF file.");
  const socket = `${workspace}/engine.sock`;
  return {
    model,
    publicUrl: `http://127.0.0.1:${preset.port}`,
    request(path, init) {
      return fetch(`http://localhost${path}`, { ...init, unix: socket, redirect: "error" });
    },
    args: [
      ...preset.args,
      "--model", model, "--offline", "--gpu-layers", "all", "--fit", "off", "--parallel", "1",
      ...(metadata.hasContextArg ? [] : ["--ctx-size", String(metadata.contextWindow)]),
      "--host", `127.0.0.1,${socket}`, "--port", String(preset.port), "--webui",
      "--cors-origins", "localhost", "--no-agent", "--no-ui-mcp-proxy",
      "--no-slots", "--log-verbosity", "4",
    ],
    env: { AIP_MODE: "" },
  };
}
export async function probe({ request, preset, metadata, logs, signal }) {
  const probeSignal = AbortSignal.any([signal ?? new AbortController().signal, AbortSignal.timeout(1_000)]);
  try {
    const response = await request("/health", { signal: probeSignal });
    if (!response.ok) return { ready: false, retry: true };
    const paths = extractLoadedModel(logs);
    if (paths.includes("conflict")) return { ready: false, reason: "llama.cpp reported conflicting loaded model paths." };
    const props = await request("/props", { signal: probeSignal });
    if (!props.ok) return { ready: false, retry: true };
    const details = await props.json();
    const expectedPath = preset._resolvedModel ?? preset.model;
    const loaded = typeof details.model_path === "string" ? details.model_path : paths.find(path => path !== "conflict");
    if (!loaded || !equalPath(loaded, expectedPath) || paths.some(path => !equalPath(path, expectedPath))) {
      return { ready: false, reason: `llama.cpp did not prove the exact configured GGUF loaded (expected ${basename(expectedPath)}, got ${loaded ?? "unknown"}).` };
    }
    if (details.is_sleeping === true) return { ready: false, retry: true };
    if (details.total_slots !== 1) return { ready: false, reason: "llama.cpp did not verify exactly one request slot." };
    const contextWindow = details.default_generation_settings?.n_ctx;
    if (contextWindow !== metadata.contextWindow) {
      return { ready: false, reason: `llama.cpp reported a context size of ${contextWindow ?? "unknown"}; expected ${metadata.contextWindow}.` };
    }
    const offload = extractTargetOffload(logs);
    if (!offload || offload.loaded !== offload.total || offload.total === 0) {
      return { ready: false, reason: `llama.cpp did not verify full layer offload (${offload?.loaded ?? "unknown"}/${offload?.total ?? "unknown"} GPU layers).` };
    }
    const models = await request("/v1/models", { signal: probeSignal });
    if (!models.ok) return { ready: false, retry: true };
    const modelId = (await models.json()).data?.[0]?.id;
    if (typeof modelId !== "string" || !modelId) return { ready: false, retry: true };
    return { ready: true, model: basename(expectedPath), modelId };
  } catch (error) {
    if (signal?.aborted) throw error;
    return { ready: false, retry: true };
  }
}

function extractLoadedModel(logs) {
  const found = new Set();
  for (const line of logs) {
    const match = MODEL.exec(line);
    if (match) found.add(match[1].trim().replace(/["']$/, ""));
  }
  return found.size === 1 ? [...found] : found.size > 1 ? ["conflict"] : [];
}

function extractTargetOffload(logs) {
  // The target is loaded before its context and any speculative draft. A draft's
  // offload report is not evidence that the target was offloaded.
  for (const line of logs) {
    if (/\bllama_context:/.test(line)) return;
    const match = OFFLOAD.exec(line);
    if (match) return { loaded: Number(match[1]), total: Number(match[2]) };
  }
}

export async function complete({ request, metadata, body, signal, modelId }) {
  const { max_completion_tokens, ...params } = body;
  const maxTokens = Math.min(max_completion_tokens ?? params.max_tokens ?? metadata.maxTokens, metadata.maxTokens);
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) throw new Error("Invalid local output token budget.");
  const payload = JSON.stringify({
    ...params,
    model: modelId,
    max_tokens: maxTokens,
    stream: true,
    stream_options: { include_usage: true },
  });
  const init = { method: "POST", signal, headers: { "content-type": "application/json" }, body: payload };
  const count = await request("/v1/chat/completions/input_tokens", init);
  if (!count.ok) {
    await count.body?.cancel();
    throw new Error(`Could not count local prompt tokens (HTTP ${count.status}).`);
  }
  const { input_tokens: inputTokens } = await count.json();
  if (!Number.isSafeInteger(inputTokens) || inputTokens < 0) throw new Error("llama.cpp did not report a valid prompt token count.");
  if (inputTokens + maxTokens > metadata.contextWindow) {
    throw new Error(`Local context is ${metadata.contextWindow} tokens; this request needs ${inputTokens} input plus ${maxTokens} output tokens.`);
  }
  return request("/v1/chat/completions", init);
}
