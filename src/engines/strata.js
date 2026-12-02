import { realpath, stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join } from "node:path";
import http from "./private-http.py" with { type: "text" };
import engine from "./strata-engine.py" with { type: "text" };
import serve from "./strata-serve.py" with { type: "text" };
export { complete } from "./counted-chat.js";

export const version = 3;
const bridge = `${http}\n${engine}\n${serve}`;
const first = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
const second = first.replace("00001-of", "00002-of");
const source = "6e38f588a646c0ee6948a74afbe670eb75896106";
const binary = "ce8b7e2dde79f27ab5cca73db849da63fc601016eebe49afeb6ef8aec73b2504";
const fixed = new Map([
  ["--expert-cache", "auto"], ["--prefill", "auto"], ["--spec", "4"], ["--max-context", "131072"],
  ["--kv", "int8"], ["--kv-resident", "32768"], ["--spec-min-p", "0.5"], ["--adapt-every", "1"],
  ["--adapt-swaps", "160"], ["--adapt-decay", "0.97"], ["--pcie-frac", "0.36"],
]);
const files = new Map([["--pack", "pack"], ["--expert-profile", "profile"], ["--mtp", "mtp"]]);
const requiredFlags = [...fixed.keys(), ...files.keys(), "--prompt-cache-spread"];
const omit = why => ({ unavailableReason: `Strata: ${why}` });

export function describe({ executable, model, args }) {
  if (process.platform !== "linux" || process.arch !== "x64") return omit("hybrid Swift serving requires Linux x86-64 and CUDA");
  if (!isAbsolute(model) || basename(model) !== first) return omit(`only the two-shard Swift IQ3_S model beginning with ${first} is qualified`);
  const bin = dirname(executable), venv = dirname(bin), terminal = dirname(venv);
  if (!/^python(?:3(?:\.\d+)?)?$/.test(basename(executable)) || basename(bin) !== "bin" ||
      basename(venv) !== ".venv" || basename(terminal) !== "terminal") return omit("set executable to the pinned Strata checkout's terminal/.venv/bin/python");
  const seen = new Set(), paths = {};
  for (let i = 0; i < args.length; i++) {
    const flag = args[i];
    if (seen.has(flag)) return omit(`duplicate native argument ${flag}`);
    seen.add(flag);
    if (flag === "--prompt-cache-spread") continue;
    if (files.has(flag)) {
      const value = args[++i];
      if (!value || !isAbsolute(value)) return omit(`${flag} requires an absolute local path`);
      paths[files.get(flag)] = value;
    } else if (!fixed.has(flag)) return omit(`unqualified or managed native argument ${flag}`);
    else if (args[++i] !== fixed.get(flag)) return omit(`the qualified Swift configuration requires ${flag} ${fixed.get(flag)}`);
  }
  if (seen.size !== requiredFlags.length) for (const flag of requiredFlags) {
    if (!seen.has(flag)) return omit(`missing native argument ${flag} from the qualified Swift configuration`);
  }
  return { contextWindow: 131072, placement: "hybrid", terminal, ...paths };
}

export async function prepare(preset, { workspace }) {
  const meta = describe(preset);
  if (meta.unavailableReason) throw new Error(`${meta.unavailableReason}; refusing launch.`);
  const model = await realpath(preset.model), socket = join(workspace, "engine.sock");
  if (basename(model) !== first || !(await stat(model)).isFile()) throw new Error("Strata needs the canonical first Swift IQ3_S shard.");
  if (Buffer.byteLength(socket) >= 108) throw new Error("Strata private socket path is too long; use a shorter TMPDIR.");
  return {
    model, publicUrl: `http://127.0.0.1:${preset.port}/`,
    args: ["-I", "-B", "-c", bridge, meta.terminal, model, socket, String(preset.port), ...preset.args],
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
    return { ready: false, retry: true }; // The socket only opens after the native warmup.
  }
  const refuse = why => ({ ready: false, reason: `Strata: ${why}` });
  if (!response.ok) { await response.body?.cancel(); return refuse(`private readiness failed (HTTP ${response.status}).`); }
  const r = await response.json(), model = preset._resolvedModel ?? preset.model;
  if (r?.protocol !== 1 || r.source !== source || r.engine_version !== "0.1.64" || r.engine_sha256 !== binary) return refuse("unsupported frontend or native executable.");
  if (r.model_path !== model || r.model_id !== first || !Array.isArray(r.shards) || r.shards.length !== 2 ||
      r.shards[0] !== model || r.shards[1] !== await realpath(join(dirname(model), second)) ||
      r.pack_path !== await realpath(metadata.pack) || r.tokenizer_path !== await realpath(join(metadata.pack, "tokenizer")) ||
      r.profile_path !== await realpath(metadata.profile) || r.mtp_path !== await realpath(metadata.mtp)) return refuse("loaded Swift assets do not match the preset.");
  if (r.slots !== 1 || r.context !== metadata.contextWindow) return refuse("effective slot count or context does not match the preset.");
  const positive = n => Number.isSafeInteger(n) && n > 0;
  if (r.placement !== "hybrid" || !positive(r.engine_pid) || !positive(r.pool_workers) || r.experts !== 24576 ||
      !positive(r.expert_slots) || r.expert_slots >= r.experts || !positive(r.warmup_tokens) || r.warmup_tokens < 2 || r.warmup_tokens > 8 ||
      !positive(r.warmup_hits) || !positive(r.warmup_lookups) || r.warmup_lookups <= r.warmup_hits || !Number.isSafeInteger(r.warmup_offloaded) || r.warmup_offloaded < 0 ||
      typeof r.device !== "string" || !/^[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i.test(r.device)) {
    return refuse("the owned native decode did not verify CUDA expert work in the hybrid configuration.");
  }
  return { ready: true, model: first, modelId: r.model_id };
}
