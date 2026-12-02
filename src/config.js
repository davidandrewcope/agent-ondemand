import { homedir } from "node:os";
import { isAbsolute, join } from "node:path";
import { pathToFileURL } from "node:url";

const builtins = new Map([
  ["llama.cpp", () => import("./engines/llama-cpp.js")],
  ["tqllm", () => import("./engines/tqllm.js")],
  ["maya", () => import("./engines/maya.js")],
  ["strata", () => import("./engines/strata.js")],
]);

export function mapping(value, label, keys) {
  if (!value || typeof value !== "object" || Object.getPrototypeOf(value) !== Object.prototype) {
    throw new Error(`${label} must be a mapping.`);
  }
  if (keys) for (const key of Object.keys(value)) {
    if (!keys.includes(key)) throw new Error(`Unknown ${label} setting: ${key}.`);
  }
  return value;
}

export function integer(value, label, min, max) {
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new Error(`${label} must be an integer from ${min} to ${max}.`);
  }
  return value;
}

export function absolutePath(value, label) {
  if (typeof value !== "string" || !isAbsolute(value) || value.includes("\0")) {
    throw new Error(`${label} must be an absolute path.`);
  }
  return value;
}

function engineArgs(value, name) {
  if (value === undefined) return [];
  const label = `${name}.args`;
  if (!Array.isArray(value)) throw new Error(`${label} must be a list of strings or argument groups.`);
  const args = [];
  for (const entry of value) {
    const group = Array.isArray(entry) ? entry : [entry];
    if (group.length === 0) throw new Error(`${label} cannot contain an empty argument group.`);
    for (const arg of group) {
      if (typeof arg !== "string" || arg.includes("\0")) {
        throw new Error(`${label} must contain only strings. Quote numbers and booleans.`);
      }
      args.push(arg);
    }
  }
  return args;
}

export function parseConfig(text) {
  const config = mapping(Bun.YAML.parse(text), "config", ["presets"]);
  const presets = new Map();
  for (const [name, value] of Object.entries(mapping(config.presets, "presets"))) {
    if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(name)) throw new Error(`Invalid preset name: ${name}.`);
    if (Object.hasOwn(mapping(value, `preset ${name}`), "options")) {
      throw new Error(`Preset ${name}: replace options with literal args and a top-level maxTokens.`);
    }
    const p = mapping(value, `preset ${name}`, ["name", "engine", "executable", "model", "port", "startupTimeoutMs", "requestTimeoutMs", "maxTokens", "args"]);
    const engine = p.engine ?? "llama.cpp";
    if (!builtins.has(engine)) absolutePath(engine, `${name}.engine (built-in engine or absolute adapter module)`);
    if (typeof p.model !== "string" || !p.model.trim() || p.model.includes("\0")) throw new Error(`${name}.model is required.`);
    if (p.name !== undefined && (typeof p.name !== "string" || !p.name.trim())) throw new Error(`${name}.name must be a non-empty string.`);
    presets.set(name, {
      name: p.name ?? name,
      engine,
      executable: absolutePath(p.executable, `${name}.executable`),
      model: p.model,
      port: integer(p.port ?? 8080, `${name}.port`, 1, 65535),
      startupTimeoutMs: integer(p.startupTimeoutMs ?? 120_000, `${name}.startupTimeoutMs`, 100, 600_000),
      requestTimeoutMs: integer(p.requestTimeoutMs ?? 120_000, `${name}.requestTimeoutMs`, 100, 600_000),
      maxTokens: integer(p.maxTokens === undefined ? 2048 : p.maxTokens, `${name}.maxTokens`, 1, 32768),
      args: engineArgs(p.args, name),
    });
  }
  return presets;
}

export async function loadConfig(agentDir = join(homedir(), ".omp", "agent")) {
  const path = process.env.AGENT_ONDEMAND_CONFIG ?? join(agentDir, "agent-ondemand.yml");
  absolutePath(path, "agent-ondemand config");
  try {
    const text = await Bun.file(path).text();
    return parseConfig(text);
  } catch (error) {
    if (error.code === "ENOENT" && !process.env.AGENT_ONDEMAND_CONFIG) return new Map();
    throw new Error(`${path}: ${error.message}`, { cause: error });
  }
}

export async function loadAdapter(engine) {
  const builtin = builtins.get(engine);
  const module = builtin ? await builtin() : await import(pathToFileURL(engine).href);
  const adapter = module.default ?? module;
  if (adapter.version !== 3 || ["describe", "prepare", "probe", "complete"].some(key => typeof adapter[key] !== "function")) {
    throw new Error(`Engine adapter ${engine} must export version 3 with describe, prepare, probe, and complete.`);
  }
  return adapter;
}
