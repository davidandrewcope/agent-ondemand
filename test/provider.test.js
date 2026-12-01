import { expect, test } from "bun:test";
import { parseConfig } from "../src/config.js";
import { bindProvider } from "../src/provider.js";

const fixture = new URL("./fixtures/adapter.js", import.meta.url).pathname;
const presets = parseConfig(`presets:
  driver: {engine: ${fixture}, executable: ${process.execPath}, model: parent}
  shared: {engine: ${fixture}, executable: ${process.execPath}, model: other, port: 8080}
  worker: {engine: ${fixture}, executable: ${process.execPath}, model: task, port: 8081}
`);
const settings = new Map([["models.offline", true], ["compaction.enabled", false], ["retry.modelFallback", false], ["task.workerThreads", 0]]);

async function bind(selected = presets, host = {}) {
  const handlers = new Map();
  let provider;
  await bindProvider({
    pi: { VERSION: "19.4.0", settings: { rawValue: key => settings.get(key.segments.join(".")) } },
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
  expect(spawn({ patterns: ["openai/model"] }, { model: { provider: "openai" } })).toBeUndefined();
});

test("the catalog uses the native context and the preset output limit", async () => {
  const config = `presets:\n  qwen: {executable: /bin/server, model: /qwen.gguf, args: [-c, "32768"], maxTokens: 1024}`;
  const { provider } = await bind(parseConfig(config));
  expect(provider.models[0]).toMatchObject({ id: "qwen", contextWindow: 32768, maxTokens: 1024 });
  await expect(bind(parseConfig(config.replace("1024", "32768")))).rejects.toThrow("smaller than the context window");
});

test("local inference receives OMP messages and tools but not overrides of engine tuning", async () => {
  const fields = {
    messages: [{ role: "user", content: "Inspect the file." }], tools: [{ type: "function", function: { name: "read" } }],
    tool_choice: "auto", max_tokens: 512,
  };
  const result = Promise.withResolvers();
  const host = {
    createAssistantMessageEventStream: () => ({
      push(event) { if (event.type === "error") result.reject(new Error(event.error.errorMessage)); },
      end: result.resolve,
    }),
    streamOpenAICompletions(model, _context, options) {
      let received;
      return {
        async *[Symbol.asyncIterator]() {
          const payload = await options.onPayload({ ...fields, temperature: 0.2, min_p: 0.5, top_k: 1,
            top_p: 0.1, reasoning_effort: "high", chat_template_kwargs: { enable_thinking: true }, repeat_last_n: 64 });
          const response = await options.fetch(`${model.baseUrl}/chat/completions`, { method: "POST", body: JSON.stringify(payload) });
          received = await response.json();
          yield { type: "done" };
        },
        result: () => received,
      };
    },
  };
  const local = parseConfig(`presets:\n  worker: {engine: ${fixture}, executable: ${process.execPath}, model: actual, port: 33174}`);
  const { handlers, provider } = await bind(local, host);
  const model = { ...provider.models[0], provider: "ondemand" };
  try {
    provider.stream(model, {}, { onPayload: payload => handlers.get("before_provider_request")({ payload }, { model, isIdle: () => false }) });
    expect(await result.promise).toEqual({ ...fields, model: "actual" });
  } finally {
    await handlers.get("agent_end")();
  }
});
