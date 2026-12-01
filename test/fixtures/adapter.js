import { fileURLToPath } from "node:url";

export const version = 3;
export const describe = () => ({ contextWindow: 8192 });

export async function prepare(preset, { workspace }) {
  const socket = `${workspace}/fake.sock`;
  const [stopFile = `${workspace}/stopped`, mode = "gpu"] = preset.args;
  const script = mode.startsWith("lifecycle:") ? "./lifecycle-engine.js" : "./engine.js";
  return {
    args: [fileURLToPath(new URL(script, import.meta.url)), socket, stopFile, preset.model, mode, String(preset.port)],
    request(path, options) {
      return fetch(`http://localhost${path}`, { ...options, unix: socket, redirect: "error" });
    },
  };
}

export async function probe({ request, preset, signal }) {
  const probeSignal = AbortSignal.any([signal ?? new AbortController().signal, AbortSignal.timeout(1_000)]);
  try {
    const response = await request("/health", { signal: probeSignal });
    if (!response.ok) return { ready: false, retry: true };
    const info = await (await request("/model", { signal: probeSignal })).json();
    if (info.model !== preset.model || info.device !== "GPU") return { ready: false, reason: "Fixture failed model or GPU verification." };
    return { ready: true, model: info.model, modelId: info.model };
  } catch (error) {
    if (signal?.aborted) throw error;
    return { ready: false, retry: true };
  }
}

export async function complete({ request, body, signal, modelId }) {
  const response = await request("/v1/chat/completions", {
    method: "POST", signal, body: JSON.stringify({ ...body, model: modelId }),
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`fixture HTTP ${response.status}`);
  }
  return response;
}
