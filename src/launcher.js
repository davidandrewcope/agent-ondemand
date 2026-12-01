import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { createServer } from "node:net";
import { setTimeout as sleep } from "node:timers/promises";

function assertPortFree(port) {
  return new Promise((resolve, reject) => {
    const check = createServer();
    check.once("error", error => reject(error.code === "EADDRINUSE"
      ? new Error(`Local port ${port} is already occupied.`)
      : error));
    check.listen({ host: "127.0.0.1", port, exclusive: true }, () => {
      check.close(error => error ? reject(error) : resolve());
    });
  });
}

function cleanEnv(env, additions = {}) {
  const blocked = key => key.startsWith("LLAMA_ARG_") || key === "LLAMA_API_KEY" || key === "HF_TOKEN" || key.endsWith("_API_KEY") || key.endsWith("_TOKEN");
  return Object.fromEntries([
    ...Object.entries(env).filter(([key]) => !blocked(key)),
    ...Object.entries(additions),
  ]);
}

function signalOwned(child, signal) {
  if (!child) return;
  if (process.platform !== "win32") {
    try {
      process.kill(-child.pid, signal);
      return;
    } catch (error) {
      if (error.code !== "ESRCH") throw error;
    }
  }
  if (!child.killed) child.kill(signal);
}

function groupExists(child) {
  if (process.platform === "win32") return false;
  try {
    process.kill(-child.pid, 0);
    return true;
  } catch (error) {
    if (error.code === "ESRCH") return false;
    throw error;
  }
}
async function drain(stream, logs) {
  let tail = "";
  for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
    const lines = (tail + chunk).split(/\r?\n/);
    tail = lines.pop().slice(-8192);
    for (const line of lines) if (line) logs.push(line.slice(-8192));
    if (logs.length > 600) logs.splice(0, logs.length - 600);
  }
  if (tail) logs.push(tail);
}

async function openEngine({ adapter, preset, metadata, signal, cwd, onReady }) {
  const startup = AbortSignal.any([signal, AbortSignal.timeout(preset.startupTimeoutMs)]);
  const workspace = await mkdtemp(`${tmpdir()}/agent-ondemand-`);
  const logs = [];
  let child, drained, closing;
  const forceExit = () => signalOwned(child, "SIGKILL");
  const close = () => closing ??= (async () => {
    try {
      if (child) {
        signalOwned(child, "SIGTERM");
        const exited = await Promise.race([child.exited.then(() => true), sleep(1000, false, { ref: false })]);
        if (!exited || groupExists(child)) forceExit();
        await child.exited;
        await drained;
      }
    } finally {
      process.off("exit", forceExit);
      await rm(workspace, { recursive: true, force: true });
    }
  })();

  try {
    const plan = await adapter.prepare(preset, { workspace, cwd, metadata, signal: startup });
    if (!Array.isArray(plan.args) || typeof plan.request !== "function") {
      throw new Error("Engine adapter must supply launch arguments and a private request transport.");
    }
    await assertPortFree(preset.port);
    startup.throwIfAborted();
    const resolved = { ...preset, _resolvedModel: plan.model ?? preset.model };
    child = Bun.spawn([preset.executable, ...plan.args], {
      cwd: workspace, env: cleanEnv(process.env, plan.env), detached: process.platform !== "win32",
      stdin: "ignore", stdout: "pipe", stderr: "pipe",
    });
    process.once("exit", forceExit);
    drained = Promise.all([drain(child.stdout, logs), drain(child.stderr, logs)]);
    drained.catch(() => {});
    const exited = new AbortController();
    void child.exited.then(code => exited.abort(new Error(`Local engine exited (${code}).`)));
    const readySignal = AbortSignal.any([startup, exited.signal]);
    let ready;
    for (;;) {
      readySignal.throwIfAborted();
      ready = await adapter.probe({ request: plan.request, preset: resolved, metadata, logs, signal: readySignal });
      readySignal.throwIfAborted();
      if (ready.ready) break;
      if (!ready.retry) throw new Error(ready.reason ?? "Engine did not verify model readiness and GPU inference.");
      await sleep(100, undefined, { signal: readySignal });
    }
    if (typeof ready.modelId !== "string" || !ready.modelId) throw new Error("Engine did not identify the verified model.");
    onReady?.({ model: ready.model, url: plan.publicUrl });
    return {
      close,
      complete(body, requestSignal) {
        const active = AbortSignal.any([signal, requestSignal, exited.signal, AbortSignal.timeout(preset.requestTimeoutMs)]);
        active.throwIfAborted();
        return adapter.complete({ request: plan.request, preset: resolved, metadata, body, signal: active, modelId: ready.modelId });
      },
    };
  } catch (error) {
    await close();
    signal.throwIfAborted();
    const reason = startup.aborted ? "Local engine startup timed out." : error.message;
    throw new Error([reason, ...logs.slice(-12)].join("\n"), { cause: error });
  }
}

// Reserve the port through teardown, including while OMP runs tools.
export class EngineQueue {
  #slots = new Map();

  async acquire(options) {
    const { preset: { port }, signal } = options;
    const slots = this.#slots;
    signal.throwIfAborted();
    let waiters = slots.get(port);
    if (waiters) {
      const gate = Promise.withResolvers();
      const abort = () => {
        const index = waiters.indexOf(gate.resolve);
        if (index !== -1) waiters.splice(index, 1);
        gate.reject(signal.reason);
      };
      waiters.push(gate.resolve);
      signal.addEventListener("abort", abort, { once: true });
      try {
        await gate.promise;
      } finally {
        signal.removeEventListener("abort", abort);
      }
    } else {
      waiters = [];
      slots.set(port, waiters);
    }

    const advance = () => {
      const next = waiters.shift();
      if (next) next();
      else slots.delete(port);
    };
    try {
      signal.throwIfAborted();
      const engine = await openEngine(options);
      let releasing;
      return {
        complete: engine.complete,
        close: () => releasing ??= engine.close().finally(advance),
      };
    } catch (error) {
      advance();
      throw error;
    }
  }
}
