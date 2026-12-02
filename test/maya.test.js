import { expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { loadAdapter, parseConfig } from "../src/config.js";
import * as maya from "../src/engines/maya.js";

const linux = test.skipIf(process.platform !== "linux");
const gguf = "Inkling-2-Mini-UD-Q4_K_XL.gguf";
const p = { model: `/not-installed/${gguf}`, executable: "/no checkout/.venv/bin/python", args: ["--ctx", "4096"], maxTokens: 256 };
const meta = { ...maya.describe(p), maxTokens: p.maxTokens };
const receipt = { protocol: 1, source: "e819852f822479af783638a467bfdfe2ed6882ec", architecture: "inkling2",
  model_name: "Inkling-2-Mini", model_path: p.model, model_id: gguf, tokenizer_path: p.model, draft_path: null,
  gpus: 1, slots: 1, resident: true, warmup_tokens: 1, context: 4096, device: "0000:41:00.0", engine_pid: 42 };

linux("catalog reads literal Maya limits without opening a model, checkout or GPU", async () => {
  const preset = parseConfig(`presets:\n  mini: {engine: maya, executable: '${p.executable}', model: '${p.model}', args: [[--max-context, '131072'], [--draft, '/local weights/mtp.safetensors'], [--gpus, '1']]}`).get("mini");
  const adapter = await loadAdapter(preset.engine);
  expect(adapter.describe(preset)).toMatchObject({ contextWindow: 131072, draft: "/local weights/mtp.safetensors" });
  expect(adapter.describe({ ...p, args: [] }).contextWindow).toBe(8192);
});

test.each([
  { model: "/models/Inkling-2-UD-Q4_K_XL.gguf" }, { model: `/models/${gguf.replace("Q4_K", "Q8_K")}` },
  { executable: "/bin/sh" }, { args: ["--gpus", "2"] }, { args: ["--ctx", "1048576"] }, { args: ["--max-context", "4096", "--ctx", "8192"] },
  { args: ["--draft", "relative.safetensors"] }, { args: ["--config", "/elsewhere/run.json"] },
  { args: ["--model", "/elsewhere/fake.gguf"] }, { args: ["--serve-ik2"] }, { args: ["--host", "0.0.0.0"] },
])("does not offer or launch an unqualified preset: %j", async fields => {
  const preset = { ...p, ...fields };
  expect(maya.describe(preset).unavailableReason).toContain("Project Maya");
  await expect(maya.prepare(preset, { workspace: "/unused" })).rejects.toThrow("refusing launch");
});

test.each([["protocol", 2], ["source", "v1.1.70"], ["architecture", "inkling"], ["model_name", "Inkling-2"],
  ["model_path", `/wrong/${gguf}`], ["model_id", "inkling-2-mini"], ["tokenizer_path", "/different"], ["draft_path", "/unexpected"],
  ["resident", 1], ["gpus", 2], ["slots", 2], ["device", "cuda:0"], ["warmup_tokens", 0], ["engine_pid", null], ["context", 4095]])(
  "refuses an unverified native receipt: %s", async (key, value) => {
    const answer = await maya.probe({ preset: p, metadata: { ...meta, contextWindow: 4096 }, request: async () => Response.json({ ...receipt, [key]: value }) });
    expect(answer).toMatchObject({ ready: false, reason: expect.any(String) });
  });

linux("passes native args literally and keeps readiness, tools, counts and streaming off TCP", async () => {
  const dir = await mkdtemp(join(tmpdir(), "aod-maya-")), model = join(dir, gguf), draft = join(dir, "draft $HOME.safetensors");
  let tcp = 0, unix;
  const foreign = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch() { tcp++; return Response.json(receipt); } });
  try {
    await Promise.all([writeFile(model, "fixture"), writeFile(draft, "draft fixture")]);
    const args = [...p.args, "--draft", draft], preset = { ...p, args, model, port: foreign.port };
    const metadata = { ...maya.describe(preset), maxTokens: preset.maxTokens };
    const { args: argv, request } = await maya.prepare(preset, { workspace: dir, metadata });
    expect(argv.slice(-args.length)).toEqual(args);
    const probe = () => maya.probe({ request, preset, metadata });
    expect(await probe()).toEqual({ ready: false, retry: true });
    const calls = [];
    const sse = 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{}"}}]}}]}\n\ndata: [DONE]\n\n';
    unix = Bun.serve({ unix: join(dir, "engine.sock"), async fetch(req) {
      const path = new URL(req.url).pathname;
      if (path === "/ondemand/ready") return Response.json({ ...receipt, model_path: model, tokenizer_path: model, draft_path: draft });
      if (path === "/redirect") return Response.redirect(foreign.url);
      calls.push([path, await req.text()]);
      return path.endsWith("input_tokens") ? Response.json({ input_tokens: 54 }) : new Response(sse, { headers: { "content-type": "text/event-stream" } });
    } });
    expect(await probe()).toEqual({ ready: true, model: gguf, modelId: basename(model) });
    const body = { tools: [{ type: "function", function: { name: "read", parameters: { type: "object" } } }],
      messages: [{ role: "assistant", tool_calls: [{ id: "c", type: "function", function: { name: "read", arguments: "{}" } }] },
        { role: "tool", tool_call_id: "c", content: "private result" }], max_completion_tokens: 512 };
    const response = await maya.complete({ request, metadata, body, modelId: gguf });
    expect(calls.map(([path]) => path)).toEqual(["/v1/chat/completions/input_tokens", "/v1/chat/completions"]);
    expect(calls[0][1]).toBe(calls[1][1]);
    expect(JSON.parse(calls[0][1])).toMatchObject({ model: gguf, messages: body.messages, tools: body.tools, max_tokens: 256, stream: true });
    expect(await response.text()).toBe(sse);
    await expect(request("/redirect")).rejects.toThrow();
    expect(tcp).toBe(0);
  } finally { unix?.stop(true); foreign.stop(true); await rm(dir, { recursive: true, force: true }); }
});
