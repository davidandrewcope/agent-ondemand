import { expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "node:net";
import * as adapter from "../src/engines/llama-cpp.js";
import { EngineQueue } from "../src/launcher.js";

test("llama.cpp leaves device placement to the engine and preserves the occupied listener", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-adapter-"));
  const server = createServer(socket => socket.end("existing"));
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  try {
    const model = join(root, "model.gguf");
    await writeFile(model, "test gguf");
    const preset = { model, port: server.address().port, startupTimeoutMs: 1000, args: [] };
    const metadata = adapter.describe(preset);
    const plan = await adapter.prepare(preset, { workspace: root, metadata });
    expect(plan.args).not.toContain("--device");
    expect(plan.args).not.toContain("--split-mode");
    expect(plan.args).toContain("--webui");
    expect(plan.args[plan.args.indexOf("--ctx-size") + 1]).toBe("8192");
    const args = ["-c", "32768", "--flash-attn", "on", "--metrics", "--future-flag", "/model dir/config file"];
    const tuned = { ...preset, args };
    const tunedPlan = await adapter.prepare(tuned, { workspace: root, metadata: adapter.describe(tuned) });
    expect(tunedPlan.args.slice(0, args.length)).toEqual(args);
    expect(tunedPlan.args).not.toContain("--ctx-size");
    const signal = new AbortController().signal;
    await expect(new EngineQueue().acquire({ preset, adapter, metadata, signal })).rejects.toThrow("already occupied");
    expect(server.listening).toBe(true);
  } finally {
    await new Promise(resolve => server.close(resolve));
    await rm(root, { recursive: true, force: true });
  }
});

test.each(["--port=8081", "-m", "--no-webui", "--n_gpu_layers", "-fit", "--offline", "-np", "--cpu-moe", "--rpc"])(
  "rejects a managed flag instead of silently overriding it: %s", flag => {
    expect(() => adapter.describe({ model: "/a.gguf", args: [flag] })).toThrow("managed");
  },
);

test.each([["missing", ["-c"]], ["automatic", ["--ctx-size", "0"]], ["duplicate", ["-c", "4096", "--ctx-size", "8192"]]])(
  "rejects %s context sizes", (_description, args) => {
    expect(() => adapter.describe({ model: "/a.gguf", args })).toThrow();
  },
);

test("readiness requires the exact model and full GPU layer offload", async () => {
  const props = { model_path: "/models/qwen.gguf", total_slots: 1, default_generation_settings: { n_ctx: 4096 } };
  const request = async path => {
    if (path === "/health") return new Response("ok");
    if (path === "/props") return Response.json(props);
    if (path === "/v1/models") return Response.json({ data: [{ id: "loaded-model" }] });
    throw new Error(`unexpected request ${path}`);
  };
  const preset = { model: "/models/qwen.gguf" };
  const args = { request, preset, metadata: { contextWindow: 4096 }, signal: new AbortController().signal };
  const full = ["llama_model_load: offloaded 66/66 layers to GPU"];
  expect(await adapter.probe({ ...args, logs: full })).toMatchObject({ ready: true, modelId: "loaded-model" });
  expect(await adapter.probe({ ...args, logs: ["offloaded 65/66 layers to GPU"] })).toMatchObject({ ready: false });
  expect(await adapter.probe({ ...args, logs: full, preset: { model: "/models/different.gguf" } })).toMatchObject({ ready: false });
  expect(await adapter.probe({ ...args, logs: ["llama_context: constructing llama_context", ...full] })).toMatchObject({ ready: false });
  props.total_slots = 2;
  expect(await adapter.probe({ ...args, logs: full })).toMatchObject({ ready: false, reason: expect.stringContaining("one request slot") });
  props.total_slots = 1;
  props.default_generation_settings.n_ctx = 8192;
  expect(await adapter.probe({ ...args, logs: full })).toMatchObject({ ready: false, reason: expect.stringContaining("expected 4096") });
});

test("counts the same model and tool request sent for inference; rejects overflow", async () => {
  const calls = [];
  let used = 4096;
  const request = async (path, init) => {
    calls.push([path, init.body]);
    return path.endsWith("input_tokens")
      ? Response.json({ input_tokens: used })
      : new Response("data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } });
  };
  const args = {
    request,
    metadata: { contextWindow: 4096, maxTokens: 256 }, modelId: "verified",
    signal: new AbortController().signal,
    body: { model: "alias", max_completion_tokens: 512, tools: [{ function: { name: "read" } }] },
  };
  await expect(adapter.complete(args)).rejects.toThrow("4096 input plus 256 output");
  expect(calls).toHaveLength(1);
  used = 200;
  expect((await adapter.complete(args)).ok).toBe(true);
  expect(calls[1][1]).toBe(calls[2][1]);
  expect(JSON.parse(calls[2][1])).toEqual({
    model: "verified", max_tokens: 256, tools: args.body.tools, stream: true,
    stream_options: { include_usage: true },
  });
});
