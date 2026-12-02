import { realpath, stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join } from "node:path";
import http from "./private-http.py" with { type: "text" };
import serve from "./maya-serve.py" with { type: "text" };
export { complete } from "./counted-chat.js";

const bridge = [http, serve].join("\n");
export const version = 3;
const mini = "Inkling-2-Mini-UD-Q4_K_XL.gguf";
const source = "e819852f822479af783638a467bfdfe2ed6882ec";
const omit = reason => ({ unavailableReason: `Project Maya: ${reason}` });

export function describe({ executable, model, args }) {
  if (process.platform !== "linux") return omit("the qualified Inkling engine requires Linux/CUDA");
  if (!isAbsolute(model) || basename(model) !== mini) return omit(`only the single-file ${mini} preset is qualified`);
  const bin = dirname(executable), venv = dirname(bin);
  if (!/^python(?:3(?:\.\d+)?)?$/.test(basename(executable)) || basename(bin) !== "bin" || basename(venv) !== ".venv") {
    return omit("set executable to the pinned Maya checkout's .venv/bin/python, not a launcher or server");
  }
  let context, draft, gpus;
  for (let i = 0; i < args.length; i += 2) {
    const flag = args[i], value = args[i + 1];
    if (flag === "--max-context" || flag === "--ctx") {
      if (context !== undefined || !/^\d{1,6}$/.test(value) || Number(value) < 2048 || Number(value) > 131072) {
        return omit("specify a single native context from 2048 to 131072 tokens");
      }
      context = Number(value);
    } else if (flag === "--draft") {
      if (draft !== undefined || !value || !isAbsolute(value) || !value.endsWith(".safetensors")) return omit("--draft requires one absolute safetensors path");
      draft = value;
    } else if (flag === "--gpus") {
      if (gpus || value !== "1") return omit("only --gpus 1 is qualified");
      gpus = true;
    } else return omit(`unqualified native argument ${flag}; use --max-context, --draft or --gpus 1`);
  }
  return { contextWindow: context ?? 8192, hasContextArg: context !== undefined, draft, root: dirname(venv) };
}

export async function prepare(preset, { workspace }) {
  const m = describe(preset);
  if (m.unavailableReason) throw new Error(`${m.unavailableReason}; refusing launch.`);
  const socket = join(workspace, "engine.sock");
  if (Buffer.byteLength(socket) >= 108) throw new Error("Project Maya private socket path is too long; use a shorter TMPDIR.");
  const model = await realpath(preset.model);
  if (basename(model) !== mini || !(await stat(model)).isFile()) throw new Error(`Project Maya requires the regular ${mini} file.`);
  return {
    model, publicUrl: `http://127.0.0.1:${preset.port}/`,
    args: ["-I", "-B", "-c", bridge, m.root, model, socket, String(preset.port), ...preset.args,
      ...(m.hasContextArg ? [] : ["--max-context", String(m.contextWindow)])],
    request: (path, init) => fetch(`http://localhost${path}`, { ...init, unix: socket, redirect: "error" }),
  };
}

export async function probe({ request, preset, metadata, signal }) {
  const timeout = AbortSignal.timeout(1000);
  let response;
  try {
    response = await request("/ondemand/ready", { signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
  } catch (error) {
    if (signal?.aborted) throw error;
    return { ready: false, retry: true }; // The private listener opens only after the native decode.
  }
  const refuse = reason => ({ ready: false, reason: `Project Maya: ${reason}` });
  if (!response.ok) { await response.body?.cancel(); return refuse(`private readiness failed (HTTP ${response.status}).`); }
  const r = await response.json(), model = preset._resolvedModel ?? preset.model;
  if (r?.protocol !== 1 || r.source !== source) return refuse("unsupported private protocol or Maya source revision.");
  if (r.model_path !== model || r.tokenizer_path !== model || r.model_id !== basename(model) || r.architecture !== "inkling2" ||
      r.model_name !== "Inkling-2-Mini" || r.draft_path !== (metadata.draft ? await realpath(metadata.draft) : null)) {
    return refuse("the loaded model, tokenizer or drafter does not match the configured Inkling-2-Mini files.");
  }
  if (r.resident !== true || r.gpus !== 1 || r.warmup_tokens !== 1 || !Number.isSafeInteger(r.engine_pid) || r.engine_pid <= 0 ||
      typeof r.device !== "string" || !/^[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i.test(r.device)) return refuse("no verified resident CUDA decode on one GPU.");
  if (r.slots !== 1 || r.context !== metadata.contextWindow) return refuse(`expected one slot with context ${metadata.contextWindow}; got ${r.slots} with ${r.context}.`);
  return { ready: true, model: basename(model), modelId: r.model_id };
}
