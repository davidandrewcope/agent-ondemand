import { expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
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
