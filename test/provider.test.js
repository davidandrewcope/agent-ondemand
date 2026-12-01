import { expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseConfig } from "../src/config.js";
import { bindProvider } from "../src/provider.js";

const fixture = new URL("./fixtures/adapter.js", import.meta.url).pathname;
const presets = parseConfig(`presets:
  driver: {engine: ${fixture}, executable: ${process.execPath}, model: parent}
  shared: {engine: ${fixture}, executable: ${process.execPath}, model: other, port: 8080}
  worker: {engine: ${fixture}, executable: ${process.execPath}, model: task, port: 8081}
`);
const settings = new Map([["models.offline", true], ["compaction.enabled", false], ["retry.modelFallback", false], ["task.workerThreads", 0]]);

async function bind(selected = presets, host = {}, values = settings) {
  const handlers = new Map();
  let provider;
  await bindProvider({
    pi: { VERSION: "19.4.0", settings: { rawValue: key => values.get(key.segments.join(".")) } },
    on: (event, handler) => handlers.set(event, handler),
    registerProvider: (id, config) => { provider = { id, ...config }; },
  }, selected, host);
  return { handlers, provider };
}

test("unsafe native delegation is blocked before OMP can generate a task label", async () => {
  const { handlers, provider } = await bind();
  expect(provider.id).toBe("ondemand");
  const spawn = handlers.get("before_subagent_spawn");
  expect(spawn({ patterns: ["ondemand/worker"] }, { model: { provider: "openai" } })).toMatchObject({ block: true });
  expect(spawn({ patterns: ["ondemand/driver"] }, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({ block: true });
  expect(spawn({ patterns: ["ondemand/shared"] }, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({
    block: true, reason: expect.stringContaining("parent's port 8080"),
  });
  expect(spawn({ patterns: ["ondemand/worker"] }, { model: { provider: "ondemand", id: "driver" } })).toBeUndefined();
  expect(spawn({ patterns: ["ondemand/worker", "openai/backup"] }, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({ block: true });
  expect(spawn({ patterns: ["openai/model"] }, { model: { provider: "openai" } })).toBeUndefined();
});

test("compaction and tree summaries are vetoed on local workers, not hosted sessions", async () => {
  const { handlers } = await bind();
  for (const event of ["session_before_compact", "session_before_tree"]) {
    expect(handlers.get(event)({}, { model: { provider: "ondemand" } })).toEqual({ cancel: true });
    expect(handlers.get(event)({}, { model: { provider: "openai" } })).toBeUndefined();
  }
});

test("the catalog uses the native context and the preset output limit", async () => {
  const config = `presets:\n  qwen: {executable: /bin/server, model: /qwen.gguf, args: [-c, "32768"], maxTokens: 1024}`;
  const { provider } = await bind(parseConfig(config));
  expect(provider.models[0]).toMatchObject({ id: "qwen", contextWindow: 32768, maxTokens: 1024 });
  await expect(bind(parseConfig(config.replace("1024", "32768")))).rejects.toThrow("smaller than the context window");
});

// Exercise the provider's session and streaming hooks against a real owned fixture process.
const wireHost = {
  createAssistantMessageEventStream() {
    const { promise, resolve, reject } = Promise.withResolvers();
    return { result: () => promise, end: resolve, push(e) { if (e.type === "error") reject(new Error(e.error.errorMessage)); } };
  },
  streamOpenAICompletions(model, context, options) {
    let output;
    return {
      async *[Symbol.asyncIterator]() {
        const body = await options.onPayload(context.body);
        context.afterAuthorize?.();
        const response = await options.fetch(`${model.baseUrl}/chat/completions`, { method: "POST", body: JSON.stringify(body) });
        if (context.brokenStream) {
          await response.body.cancel();
          throw new Error("stream interrupted");
        }
        output = await response.json();
        yield { type: "done" };
      },
      result: () => output,
    };
  },
};

function send({ provider, handlers }, body, context = {}, sessionId = "spawn") {
  const model = { ...provider.models[0], provider: "ondemand" };
  return provider.stream(model, { ...context, body }, {
    sessionId, onPayload: payload => handlers.get("before_provider_request")({ payload }, { model, isIdle: () => false }),
  }).result();
}

test("local inference receives OMP messages and tools but not overrides of engine tuning", async () => {
  const fields = {
    messages: [{ role: "user", content: "Inspect the file." }], tools: [{ type: "function", function: { name: "read" } }],
    tool_choice: "auto", max_tokens: 512,
  };
  const local = parseConfig(`presets:\n  worker: {engine: ${fixture}, executable: ${process.execPath}, model: actual, port: 33174}`);
  const bound = await bind(local, wireHost);
  try {
    expect(await send(bound, { ...fields, temperature: 0.2, min_p: 0.5, top_k: 1, top_p: 0.1,
      reasoning_effort: "high", chat_template_kwargs: { enable_thinking: true }, repeat_last_n: 64 })).toEqual({ ...fields, model: "actual" });
  } finally {
    await bound.handlers.get("agent_end")();
  }
});

test("an inference error releases the worker before delivery; a follow-up opens a fresh local turn", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-turn-"));
  const stopped = join(root, "stopped");
  const local = parseConfig(`presets:\n  worker: {engine: ${fixture}, executable: ${process.execPath}, model: verified, port: 33177, args: [${stopped}]}`);
  const bound = await bind(local, wireHost), { handlers, provider } = bound;
  const turn = (text, sessionId, brokenStream = false) => send(bound, { messages: [{ role: "user", content: text }] }, { brokenStream }, sessionId);
  try {
    await expect(turn("first", "spawn", true)).rejects.toThrow("stream interrupted");
    expect(await readFile(stopped, "utf8")).toBe("1");
    await handlers.get("agent_end")();
    expect(await turn("follow-up", "hub-wake")).toEqual({ model: "verified", messages: [{ role: "user", content: "follow-up" }] });
    await handlers.get("session_shutdown")();
    expect(await readFile(stopped, "utf8")).toBe("1");
    await expect(provider.stream({ ...provider.models[0], provider: "ondemand" }, {}, {}).result()).rejects.toThrow("auxiliary");
  } finally {
    await handlers.get("session_shutdown")();
    await rm(root, { recursive: true, force: true });
  }
});

test("a policy change between startup and transport refuses inference and closes the engine", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-policy-"));
  const stopped = join(root, "stopped"), values = new Map(settings);
  const local = parseConfig(`presets:\n  worker: {engine: ${fixture}, executable: ${process.execPath}, model: local, port: 33178, args: [${stopped}]}`);
  const bound = await bind(local, wireHost, values);
  try {
    await expect(send(bound, { messages: [{ role: "user", content: "private" }] }, {
      afterAuthorize() { values.set("models.offline", false); },
    })).rejects.toThrow("models.offline=true");
    expect(await readFile(stopped, "utf8")).toBe("0");
  } finally {
    await bound.handlers.get("agent_end")();
    await rm(root, { recursive: true, force: true });
  }
});
