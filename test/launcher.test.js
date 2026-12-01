import { expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rename, rm, symlink, unlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineQueue } from "../src/launcher.js";
import * as adapter from "./fixtures/adapter.js";

const signal = () => new AbortController().signal;
function setup(root, name, port, active = signal(), mode = "gpu") {
  const preset = {
    executable: process.execPath, model: name, port,
    startupTimeoutMs: 5000, requestTimeoutMs: 2000, args: [join(root, name), mode],
  };
  return { adapter, preset, metadata: adapter.describe(), signal: active };
}

test("different ports run concurrently; different presets sharing a port wait through teardown", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-test-"));
  const queue = new EngineQueue();
  let first, second, parallel, next;
  const waiting = new AbortController();
  try {
    first = await queue.acquire(setup(root, "first", 33171));
    const cancelled = new AbortController();
    const queued = queue.acquire(setup(root, "cancelled", 33171, cancelled.signal));
    next = queue.acquire({
      ...setup(root, "second", 33171, waiting.signal),
      onReady() { expect(existsSync(join(root, "first"))).toBe(true); },
    });
    cancelled.abort();
    await expect(queued).rejects.toHaveProperty("name", "AbortError");
    parallel = await queue.acquire(setup(root, "parallel", 33172));
    expect(await (await first.complete({ value: 1 }, signal())).json()).toEqual({ model: "first", value: 1 });
    expect(await (await parallel.complete({}, signal())).json()).toEqual({ model: "parallel" });
    await first.close();
    second = await next;
    expect(await Bun.file(join(root, "parallel")).exists()).toBe(false);
    expect(await readFile(join(root, "first"), "utf8")).toBe("1");
    expect(await Bun.file(join(root, "cancelled")).exists()).toBe(false);
    expect(await (await second.complete({}, signal())).json()).toEqual({ model: "second" });
  } finally {
    waiting.abort();
    await Promise.all([first?.close(), parallel?.close(), (second ?? await next?.catch(() => undefined))?.close()]);
    await rm(root, { recursive: true, force: true });
  }
});

test("CPU readiness refusal stops the owned engine without making an inference request", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-fail-"));
  try {
    const queue = new EngineQueue();
    await expect(queue.acquire(setup(root, "cpu", 33173, signal(), "cpu"))).rejects.toThrow("GPU verification");
    expect(await readFile(join(root, "cpu"), "utf8")).toBe("0");
    const next = await queue.acquire(setup(root, "gpu", 33173));
    await next.close();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("cancelling during startup stops the unverified process and admits the next preset", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-startup-"));
  const queue = new EngineQueue();
  const controller = new AbortController();
  const probing = Promise.withResolvers();
  const slow = { ...adapter, async probe(options) {
    const result = await adapter.probe(options);
    if (!result.ready) return result;
    probing.resolve();
    await new Promise((_, reject) => options.signal.addEventListener("abort", () => reject(options.signal.reason), { once: true }));
  } };
  let successor;
  try {
    const starting = queue.acquire({ ...setup(root, "starting", 33175, controller.signal), adapter: slow });
    await Promise.race([probing.promise, starting]);
    const next = queue.acquire(setup(root, "next", 33175));
    controller.abort();
    await expect(starting).rejects.toHaveProperty("name", "AbortError");
    successor = await next;
    expect(await readFile(join(root, "starting"), "utf8")).toBe("0");
    expect(await (await successor.complete({}, signal())).json()).toEqual({ model: "next" });
  } finally {
    controller.abort();
    await successor?.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("aborting a streaming lease releases it without agent_end and stale close cannot stop its successor", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-abort-"));
  const queue = new EngineQueue();
  const controller = new AbortController();
  let first, second;
  try {
    first = await queue.acquire(setup(root, "first", 33176, controller.signal, "hold"));
    const response = await first.complete({}, controller.signal);
    const reader = response.body.getReader();
    expect(new TextDecoder().decode((await reader.read()).value)).toBe("stream started\n");
    const next = queue.acquire(setup(root, "second", 33176));
    controller.abort();
    second = await next;
    expect(await readFile(join(root, "first"), "utf8")).toBe("1");
    await first.close();
    expect(await (await second.complete({}, signal())).json()).toEqual({ model: "second" });
  } finally {
    controller.abort();
    await first?.close();
    await second?.close();
    await rm(root, { recursive: true, force: true });
  }
});

test.skipIf(process.platform !== "linux")("unconfirmed workspace cleanup fails closed for waiting and subsequent presets", async () => {
  const root = await mkdtemp(join(tmpdir(), "agent-ondemand-unconfirmed-"));
  const queue = new EngineQueue(), events = [];
  const entered = Promise.withResolvers(), release = Promise.withResolvers();
  let link;
  const broken = { ...adapter, async prepare(_preset, { workspace }) {
    link = workspace;
    await rename(workspace, join(root, "original"));
    await symlink(join(root, "original"), workspace); // The owner must not follow a replacement symlink.
    entered.resolve();
    await release.promise;
    throw new Error("start interrupted");
  } };
  try {
    const failed = queue.acquire({ ...setup(root, "bad", 33179), adapter: broken, trace: e => events.push(e) });
    await Promise.race([entered.promise, failed]);
    const queued = queue.acquire(setup(root, "waiting", 33179));
    release.resolve();
    const [first, next] = await Promise.allSettled([failed, queued]);
    expect(first.reason?.message).toContain("Could not verify cleanup");
    expect(next.reason?.message).toContain("blocked after unverified cleanup");
    expect(events.filter(e => e.event === "shutdown").map(e => e.outcome)).toEqual(["failed"]);
    await expect(queue.acquire(setup(root, "later", 33179))).rejects.toThrow("blocked after unverified cleanup");
  } finally {
    release.resolve();
    if (link) await unlink(link);
    await rm(root, { recursive: true, force: true });
  }
});
