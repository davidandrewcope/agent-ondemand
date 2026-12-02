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

function fixtureHost(values = settings) {
  const handlers = new Map(), cleanups = new Set();
  let provider;
  const api = {
    pi: { VERSION: "19.4.0", getAgentDir: tmpdir, settings: { rawValue: key => values.get(key.segments.join(".")) } },
    on: (event, handler) => handlers.set(event, handler),
    registerProvider: (id, config) => { provider = { id, ...config }; },
  };
  const helpers = { ...wireHost, registerCleanup(_name, callback) {
    cleanups.add(callback);
    return () => cleanups.delete(callback);
  } };
  return { api, helpers, handlers, get provider() { return provider; } };
}

async function bind(selected = presets, host, values = settings) {
  const bound = fixtureHost(values);
  const reason = await bindProvider(bound.api, () => ({ ...bound.helpers, ...host }), selected);
  if (reason) throw new Error(reason);
  return bound;
}

test.each(["19.4.0", "19.4.1"])("verified OMP %s advertises presets even in an online session", async version => {
  const b = fixtureHost(new Map());
  b.api.pi.VERSION = version;
  await bindProvider(b.api, () => b.helpers, presets);
  expect(b.provider.models.map(m => m.id)).toContain("worker");
  expect(b.handlers.get("before_subagent_spawn")({ patterns: ["ondemand/worker"] }, { model: { provider: "openai" } })).toMatchObject({ block: true });
});

test.each([undefined, "19.3.0", "19.4.2", "19.5.0", "19.4.1-rc.1", "19.4.1+custom"])(
  "an unverified OMP (%s) cannot advertise a model or delegate to it", async version => {
    const b = fixtureHost();
    b.api.pi.VERSION = version;
    const reason = await bindProvider(b.api, () => { throw new Error("unexpected host import"); }, presets);
    expect(reason).toContain("Unverified OMP version");
    expect(b.provider).toBeUndefined();
    const spawn = b.handlers.get("before_subagent_spawn");
    expect(spawn({ patterns: ["ondemand/worker"] }, { model: { provider: "openai" } })).toEqual({ block: true, reason });
    expect(spawn({ patterns: ["openai/other"] }, { model: { provider: "openai" } })).toBeUndefined();
  },
);

test.each([
  ["extension.registerProvider", b => { delete b.api.registerProvider; }],
  ["pi.getAgentDir", b => { delete b.api.pi.getAgentDir; }],
  ["pi.settings.rawValue", b => { delete b.api.pi.settings.rawValue; }],
  ["createAssistantMessageEventStream", b => { delete b.helpers.createAssistantMessageEventStream; }],
  ["streamOpenAICompletions", b => { delete b.helpers.streamOpenAICompletions; }],
  ["postmortem.register", b => { delete b.helpers.registerCleanup; }],
])("a verified release missing %s cannot register a working provider", async (name, remove) => {
  const b = fixtureHost();
  remove(b);
  const reason = await bindProvider(b.api, () => b.helpers, presets);
  expect(reason).toContain(`Missing required OMP API:`);
  expect(reason).toContain(name);
  expect(b.provider).toBeUndefined();
  expect(b.handlers.get("before_subagent_spawn")({ patterns: ["ondemand/worker"] }, { model: { provider: "ondemand" } })).toEqual({ block: true, reason });
});

test("without the event API, activation fails before registration", async () => {
  const b = fixtureHost();
  delete b.api.on;
  await expect(bindProvider(b.api, () => b.helpers, presets)).rejects.toThrow("extension.on");
  expect(b.provider).toBeUndefined();
});

test("an unavailable host module leaves only the local spawn denial", async () => {
  const b = fixtureHost();
  const reason = await bindProvider(b.api, () => { throw new Error("missing transport module"); }, presets);
  expect(reason).toContain("missing transport module");
  expect(b.provider).toBeUndefined();
  expect(b.handlers.get("before_subagent_spawn")({ patterns: ["ondemand/worker"] }, { model: { provider: "openai" } })).toEqual({ block: true, reason });
});

test.each([...settings.keys()])("worker dispatch refuses an absent %s", async key => {
  const values = new Map(settings);
  values.delete(key);
  const b = await bind(presets, undefined, values);
  const spawn = b.handlers.get("before_subagent_spawn"), worker = { patterns: ["ondemand/worker"] }, ctx = { model: { provider: "ondemand", id: "driver" } };
  expect(spawn(worker, ctx)).toMatchObject({ block: true, reason: expect.stringContaining(key) });
});

test("a settings read failure explicitly blocks native dispatch", async () => {
  const b = await bind();
  b.api.pi.settings.rawValue = () => { throw new Error("settings unavailable"); };
  const decision = b.handlers.get("before_subagent_spawn")({ patterns: ["ondemand/worker"] }, { model: { provider: "ondemand", id: "driver" } });
  expect(decision).toMatchObject({ block: true, reason: expect.stringContaining("cannot read") });
});

test("unsafe native delegation is blocked before OMP can generate a task label", async () => {
  const { handlers, provider } = await bind();
  expect(provider.id).toBe("ondemand");
  const spawn = handlers.get("before_subagent_spawn");
  expect(spawn({ patterns: ["ondemand/worker"] }, { model: { provider: "openai" } })).toMatchObject({ block: true });
  expect(spawn({ patterns: ["ondemand/driver"] }, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({ block: true });
  expect(spawn({ patterns: ["ondemand/shared"] }, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({
    block: true, reason: expect.stringContaining("parent's port 8080"),
  });
  expect(spawn({}, { model: { provider: "ondemand", id: "driver" } })).toMatchObject({ block: true });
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

test("omits unavailable presets without hiding a qualified sibling or authorizing stale selectors", async () => {
  const config = parseConfig(`presets:
  dense: {executable: /never-started/llama-server, model: /not-loaded/dense.gguf}
  flash: {engine: tqllm, executable: /never-started/tqserve, model: /not-loaded/flash.tqfn}
  swift: {engine: strata, executable: /never-started/strata, model: /not-loaded/swift.gguf}
  other-maya: {engine: maya, executable: /never-started/.venv/bin/python, model: /not-loaded/other.gguf}`);
  const { provider, handlers } = await bind(config);
  expect(provider.models.map(m => m.id)).toEqual(["dense"]);
  for (const id of ["flash", "other-maya", "swift"]) {
    const model = { id, provider: "ondemand" };
    await expect(provider.stream(model, {}, {}).result()).rejects.toThrow(`preset ${id} is not available`);
    expect(handlers.get("before_subagent_spawn")({ patterns: [`ondemand/${id}`] }, {
      model: { provider: "ondemand", id: "dense" },
    })).toMatchObject({ block: true });
  }
});

test("a config with only an unavailable preset still refuses local delegation", async () => {
  const { provider, handlers } = await bind(parseConfig(`presets:
  flash: {engine: tqllm, executable: /never-started/tqserve, model: /not-loaded/flash.tqfn}`));
  expect(provider).toBeUndefined();
  for (const event of ["session_before_compact", "session_before_tree"]) {
    expect(handlers.get(event)({}, { model: { provider: "ondemand", id: "flash" } })).toEqual({ cancel: true });
  }
  expect(handlers.get("before_subagent_spawn")({ patterns: ["ondemand/flash"] }, {
    model: { provider: "openai" },
  })).toMatchObject({ block: true });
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

test("missing exit registration handle cannot authorize this or the next request", async () => {
  const b = await bind(presets, { registerCleanup: () => undefined });
  for (let i = 0; i < 2; i++) {
    await expect(send(b, { messages: [] })).rejects.toThrow("cleanup registration handle");
  }
});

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
