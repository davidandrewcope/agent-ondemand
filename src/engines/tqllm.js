import { realpath, stat } from "node:fs/promises";
import { basename, extname, join } from "node:path";
import { absolutePath, integer } from "../config.js";
export { complete } from "./counted-chat.js";

export const version = 3;
const managed = new Set(["--ondemand-socket", "--model", "--model-dir", "--name", "--host", "--port", "--monitor-port",
  "--api-key", "--api-key-file", "--peer", "--state-listen", "--state-peer", "--tp-rank", "--tp-world", "--tp-peer",
  "--tp-port", "--split", "--split-at", "--plugin", "--lora", "--lora-scaled", "--reasoning-answer-reserve"]);

export function describe(preset) {
  const ext = extname(absolutePath(preset.model, "tqLLM model"));
  if (ext !== ".gguf" && ext !== ".tqfn") throw new Error("tqLLM requires a Qwen GGUF or Flash-Next .tqfn manifest.");
  let context, tokenizer;
  for (let i = 0; i < preset.args.length; i++) {
    const arg = preset.args[i];
    if (managed.has(arg)) throw new Error(`tqLLM flag ${arg} conflicts with managed local inference; remove it from args.`);
    if (arg === "--context") {
      if (context !== undefined) throw new Error("Specify --context only once.");
      const value = preset.args[++i];
      if (!/^\d+$/.test(value)) throw new Error("--context requires a positive integer as a separate argument.");
      context = integer(Number(value), "tqLLM context", 1, 2147483647);
    } else if (arg === "--tokenizer") {
      if (tokenizer !== undefined) throw new Error("Specify --tokenizer only once.");
      tokenizer = absolutePath(preset.args[++i], "--tokenizer");
    } else if (arg === "--np" && preset.args[++i] !== "1") throw new Error("tqLLM requires --np 1.");
  }
  if (ext === ".tqfn" && !tokenizer) throw new Error("Flash-Next requires --tokenizer and an absolute tokenizer path in args.");
  return { contextWindow: context ?? 8192, hasContextArg: context !== undefined, tokenizer };
}

export async function prepare(preset, { workspace, metadata }) {
  if (process.platform !== "linux") throw new Error("tqLLM private CUDA serving requires Linux.");
  // The manifest backend passed inference but exceeded the existing owned-tree
  // reap deadline on deb3090. Listing a preset must not authorize that launch.
  if (extname(preset.model) === ".tqfn") throw new Error("tqLLM Flash-Next is not qualified for bounded process-tree cleanup; refusing launch.");
  const model = await realpath(preset.model);
  if (extname(model) !== extname(preset.model) || !(await stat(model)).isFile()) throw new Error("tqLLM requires a regular model file of the configured type.");
  const socket = join(workspace, "engine.sock");
  if (Buffer.byteLength(socket) >= 108) throw new Error("tqLLM private socket path is too long; use a shorter TMPDIR.");
  return {
    model, publicUrl: `http://127.0.0.1:${preset.port}/monitor`,
    request: (path, init) => fetch(`http://localhost${path}`, { ...init, unix: socket, redirect: "error" }),
    // First option is deliberately unknown to stock tqserve: it must exit before model load.
    args: ["--ondemand-socket", socket, ...preset.args, ...(metadata.hasContextArg ? [] : ["--context", String(metadata.contextWindow)]),
      "--model", model, "--name", basename(model), "--host", "127.0.0.1", "--port", String(preset.port)],
  };
}

export async function probe({ request, preset, metadata, signal }) {
  const timeout = AbortSignal.timeout(1000);
  let response;
  try {
    response = await request("/ondemand/ready", { signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
  } catch (error) {
    if (signal?.aborted) throw error;
    return { ready: false, retry: true }; // The private listener is created only after GPU warmup.
  }
  const refuse = reason => ({ ready: false, reason: `tqLLM: ${reason}` });
  if (!response.ok) { await response.body?.cancel(); return refuse(`private readiness unavailable (HTTP ${response.status}); the qualified tqserve patch is required.`); }
  const r = await response.json();
  if (r?.protocol !== 1 || r.build !== "0504e53") return refuse("unsupported private readiness protocol or tqserve build.");
  const model = preset._resolvedModel ?? preset.model;
  if (r.model_path !== model || r.model_id !== basename(model) || r.tokenizer_path !== (metadata.tokenizer ? await realpath(metadata.tokenizer) : model)) {
    return refuse("loaded model or tokenizer does not match the configured files.");
  }
  if (r.backend !== "cuda" || r.architecture !== "qwen35" || r.warmup_tokens !== 1 ||
      typeof r.device !== "string" || !/^[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i.test(r.device)) {
    return refuse("no verified CUDA decode on the selected engine.");
  }
  if (r.slots !== 1 || r.context !== metadata.contextWindow) return refuse(`expected one slot with context ${metadata.contextWindow}, got ${r.slots} with ${r.context}.`);
  if (!Number.isSafeInteger(r.max_tokens) || r.max_tokens < metadata.maxTokens) return refuse("engine --max-tokens is below the preset output budget or missing.");
  return { ready: true, model: basename(model), modelId: r.model_id };
}
