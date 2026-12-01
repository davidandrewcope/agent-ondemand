import { expect, test } from "bun:test";
import { mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { loadAdapter, parseConfig } from "../src/config.js";
import * as adapter from "../src/engines/tqllm.js";

const preset = { model: "/models/qwen.gguf", maxTokens: 512, args: ["--context", "4096", "--np", "1"] };
const metadata = { ...adapter.describe(preset), maxTokens: preset.maxTokens };
const receipt = { protocol: 1, build: "0504e53", model_path: preset.model, tokenizer_path: preset.model, model_id: "qwen.gguf",
  backend: "cuda", architecture: "qwen35", warmup_tokens: 1, device: "0000:01:00.0", slots: 1, context: 4096, max_tokens: 4096 };

test("tqllm discovery needs no executable, model files or server; native argument grouping is literal", async () => {
  const p = parseConfig(`presets:\n  flash: {engine: tqllm, executable: /not-installed/tqserve, model: /not-loaded/model.tqfn, args: [[--context, "32768"], [--tokenizer, '/weights with spaces/t.gguf'], [--np, "1"]]}`).get("flash");
  const a = await loadAdapter(p.engine);
  expect(a.version).toBe(3);
  expect(a.describe(p)).toMatchObject({ contextWindow: 32768, tokenizer: "/weights with spaces/t.gguf" });
  expect(p.args).toEqual(["--context", "32768", "--tokenizer", "/weights with spaces/t.gguf", "--np", "1"]);
  expect(a.describe({ ...preset, args: [] }).contextWindow).toBe(8192);
});

test.each([["--np", "2"], ["--context", "4096", "--context", "8192"], ["--context", "0"],
  ["--peer", "http://other"], ["--port", "0"], ["--host", "0.0.0.0"], ["--ondemand-socket", "/tmp/other"], ["--tp-peer", "other"],
  ["--model-dir", "/other"], ["--name", "fake"], ["--tokenizer", "relative.gguf"], ["--plugin", "/lib.so"]])(
  "rejects incompatible literal args: %s", (...args) => expect(() => adapter.describe({ ...preset, args })).toThrow());

test("a Flash-Next manifest does not implicitly select a tokenizer", () => {
  expect(() => adapter.describe({ ...preset, model: "/models/flash.tqfn" })).toThrow("--tokenizer");
});

test("Flash-Next remains discoverable but cannot execute, even with a patched server", async () => {
  const p = { ...preset, model: "/not-loaded/flash.tqfn", args: ["--tokenizer", "/not-loaded/tokenizer.gguf"] };
  const m = adapter.describe(p);
  await expect(adapter.prepare(p, { workspace: "/unused", metadata: m })).rejects.toThrow("not qualified for bounded process-tree cleanup");
});

test.each([ ["protocol", 2], ["build", "other"], ["backend", "cpu"], ["architecture", "qwen35moe"], ["architecture", undefined],
  ["warmup_tokens", 0], ["device", ""], ["slots", 2], ["context", 2048], ["context", undefined], ["max_tokens", 256],
  ["model_path", "/other/qwen.gguf"], ["model_id", "other.gguf"], ["tokenizer_path", "/models/other.gguf"] ])(
  "refuses readiness with mismatched or missing %s", async (key, value) => {
    expect(await adapter.probe({ request: async () => Response.json({ ...receipt, [key]: value }), preset, metadata })).toMatchObject({ ready: false, reason: expect.any(String) });
  });

test("readiness and inference connect only to this workspace's socket, never the public port", async () => {
  const dir = await mkdtemp(join(tmpdir(), "aod-tq-"));
  let tcpRequests = 0, unix;
  const decoy = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch() { tcpRequests++; return Response.json(receipt); } });
  try {
    const model = join(dir, "actual.gguf"), alias = join(dir, "link.gguf");
    await writeFile(model, "fixture"); await symlink(model, alias);
    const args = [...preset.args, "--system", "Use this literal text: $HOME", "--reasoning", "on"];
    const p = { ...preset, model: alias, port: decoy.port, args };
    const plan = await adapter.prepare(p, { workspace: dir, metadata });
    expect(plan.args.slice(0, 2 + args.length)).toEqual(["--ondemand-socket", join(dir, "engine.sock"), ...args]);
    expect(plan.args.filter(arg => arg === "--context")).toHaveLength(1);
    const probe = () => adapter.probe({ request: plan.request, preset: { ...p, _resolvedModel: plan.model }, metadata });
    expect(await probe()).toEqual({ ready: false, retry: true });
    const correct = { ...receipt, model_path: model, tokenizer_path: model, model_id: basename(model) };
    unix = Bun.serve({ unix: join(dir, "engine.sock"), fetch(req) {
      return new URL(req.url).pathname === "/ondemand/ready" ? Response.json(correct) : Response.redirect(decoy.url);
    } });
    expect(await probe()).toEqual({ ready: true, model: basename(model), modelId: basename(model) });
    await expect(plan.request("/v1/chat/completions", { method: "POST", body: "private" })).rejects.toThrow();
    expect(tcpRequests).toBe(0);
  } finally { unix?.stop(true); decoy.stop(true); await rm(dir, { recursive: true, force: true }); }
});

const chat = { messages: [{ role: "assistant", tool_calls: [{ id: "c", type: "function", function: { name: "read", arguments: "{}" } }] },
  { role: "tool", tool_call_id: "c", content: "local result" }], tools: [{ type: "function", function: { name: "read", parameters: { type: "object" } } }],
  max_completion_tokens: 700, model: "caller-alias" };

test("counts the final tool payload then returns the native SSE stream without buffering it", async () => {
  const calls = [], controller = new AbortController();
  const sse = new Response('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{}"}}]}}]}\n\ndata: [DONE]\n\n', { headers: { "content-type": "text/event-stream" } });
  const response = await adapter.complete({ body: chat, metadata, modelId: "qwen.gguf", signal: controller.signal,
    request: async (path, init) => { calls.push([path, init.body]); expect(init.signal).toBe(controller.signal); return path.endsWith("input_tokens") ? Response.json({ input_tokens: 111 }) : sse; } });
  expect(calls.map(x => x[0])).toEqual(["/v1/chat/completions/input_tokens", "/v1/chat/completions"]);
  expect(calls[0][1]).toBe(calls[1][1]);
  expect(JSON.parse(calls[1][1])).toMatchObject({ messages: chat.messages, tools: chat.tools, model: "qwen.gguf", max_tokens: 512 });
  expect(response).toBe(sse); expect(await response.text()).toContain('"tool_calls"');
});

test.each([Response.json({ input_tokens: 4000 }), Response.json({ input_tokens: null }), new Response(null, { status: 404 })])(
  "a failed or overflowing count never reaches generation", async count => {
    const calls = [];
    await expect(adapter.complete({ body: chat, metadata, modelId: "qwen.gguf", request: async p => { calls.push(p); return count; } })).rejects.toThrow();
    expect(calls).toEqual(["/v1/chat/completions/input_tokens"]);
  });

test("cancellation while counting never starts generation", async () => {
  const ctl = new AbortController(), calls = [];
  await expect(adapter.complete({ body: chat, metadata, modelId: "qwen.gguf", signal: ctl.signal,
    request: async (path, { signal }) => { calls.push(path); ctl.abort(); signal.throwIfAborted(); } })).rejects.toHaveProperty("name", "AbortError");
  expect(calls).toEqual(["/v1/chat/completions/input_tokens"]);
});
