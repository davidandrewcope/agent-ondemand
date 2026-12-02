import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { createServer } from "node:net";
import { setTimeout as sleep } from "node:timers/promises";
import linuxLeaseProgram from "./linux-lease.py" with { type: "text" };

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
      return true;
    } catch (error) {
      if (error.code !== "ESRCH") throw error;
      return false; // No owned process group. Never fall back to a bare PID.
    }
  }
  if (child.exitCode !== null || child.signalCode != null) return false;
  child.kill(signal);
  return true;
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
class IncompleteCleanup extends Error {}

async function drain(stream, logs, signal) {
  let tail = "";
  for await (const chunk of stream.pipeThrough(new TextDecoderStream(), { signal })) {
    const lines = (tail + chunk).split(/\r?\n/);
    tail = lines.pop().slice(-8192);
    for (const line of lines) if (line) logs.push(line.slice(-8192));
    if (logs.length > 600) logs.splice(0, logs.length - 600);
  }
  if (tail) logs.push(tail);
}

const strataReapMs = 10_000;
// The host must allow time for the lease to report its result after reaping.
export function exitCleanupOptions(engine) {
  return engine === "strata"
    ? { exitOnly: true, deadlineMs: strataReapMs + 2000, waitMessage: "Waiting for the owned Strata processes to exit" }
    : { exitOnly: true };
}

// Linux: the lease holds only a private pipe, a workspace and its own child
// tree. The OS closes the write end even if OMP never runs another callback.
function linuxLease(logs, engine) {
  const python = Bun.which("python3");
  if (!python) throw new Error("Linux engine ownership requires Python 3.9+ with pidfd support.");
  const reapMs = engine === "strata" ? strataReapMs : 2800;
  // A preload would already be active before the pinned Strata bridge could strip it.
  const env = engine === "strata"
    ? Object.fromEntries(["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"]
      .filter(key => process.env[key] !== undefined).map(key => [key, process.env[key]]))
    : cleanEnv(process.env);
  const child = Bun.spawn([python, "-I", "-S", "-c", linuxLeaseProgram, tmpdir(), String(reapMs)], {
    env, detached: true, stdin: "pipe", stdout: "pipe", stderr: "pipe",
  });
  const logging = new AbortController();
  const drained = drain(child.stderr, logs, logging.signal);
  drained.catch(() => {});
  return {
    child,
    workspace: child.stdout.text(),
    async start(command, additions = {}) {
      child.stdin.write(JSON.stringify([command, additions]) + "\n");
      await child.stdin.flush();
    },
    async stop() {
      child.stdin.end();
      const code = await Promise.race([child.exited, sleep(reapMs + 1200, "timeout", { ref: false })]);
      const outcome = ["not-started", "stopped", "force-killed", "already-exited"][code - 20];
      // An unconfirmed owner exit may leave a writer on the log pipe.
      if (!outcome) {
        logging.abort();
        await drained.catch(() => {});
        throw new Error(`Linux engine cleanup was not verified (lease exit ${code}). ${logs.slice(-3).join("\n")}`);
      }
      await drained;
      return outcome;
    },
  };
}

async function openEngine({ adapter, preset, metadata, signal, cwd, onReady, trace }, startedAt) {
  const startup = AbortSignal.any([signal, AbortSignal.timeout(preset.startupTimeoutMs)]);
  let workspace, lease;
  const logs = [];
  let child, drained, closing;
  const forceExit = () => signalOwned(child, "SIGKILL");
  const close = () => closing ??= (async () => {
    let outcome = "not-started";
    try {
      try {
        if (lease) outcome = await lease.stop();
        else if (child) {
          outcome = signalOwned(child, "SIGTERM") ? "stopped" : "already-exited";
          const exited = await Promise.race([child.exited.then(() => true), sleep(1000, false, { ref: false })]);
          if ((!exited || groupExists(child)) && forceExit()) outcome = "force-killed";
          await child.exited;
          await drained;
        }
      } finally {
        process.off("exit", forceExit);
        if (!lease && workspace) await rm(workspace, { recursive: true, force: true });
      }
    } catch (error) {
      outcome = "failed";
      throw new IncompleteCleanup(`Could not verify cleanup on port ${preset.port}: ${error.message}`, { cause: error });
    } finally {
      trace?.({ event: "shutdown", outcome, scope: lease ? "owned-tree" : "direct-child" });
    }
  })();

  try {
    if (process.platform === "linux") {
      lease = linuxLease(logs, preset.engine);
      workspace = await lease.workspace;
      if (!workspace) throw new Error("Linux engine owner did not create a workspace.");
    } else {
      workspace = await mkdtemp(`${tmpdir()}/agent-ondemand-`);
    }
    startup.throwIfAborted();
    const plan = await adapter.prepare(preset, { workspace, cwd, metadata, signal: startup });
    if (!Array.isArray(plan.args) || typeof plan.request !== "function") {
      throw new Error("Engine adapter must supply launch arguments and a private request transport.");
    }
    await assertPortFree(preset.port);
    startup.throwIfAborted();
    const resolved = { ...preset, _resolvedModel: plan.model ?? preset.model };
    const command = [preset.executable, ...plan.args];
    if (lease) {
      child = lease.child;
      await lease.start(command, plan.env);
    } else {
      child = Bun.spawn(command, {
        cwd: workspace, env: cleanEnv(process.env, plan.env), detached: process.platform !== "win32",
        stdin: "ignore", stdout: "pipe", stderr: "pipe",
      });
      process.once("exit", forceExit);
      drained = Promise.all([drain(child.stdout, logs), drain(child.stderr, logs)]);
      drained.catch(() => {});
    }
    const exited = new AbortController();
    void child.exited.then(code => exited.abort(new Error(lease ? "Local engine lease ended." : `Local engine exited (${code}).`)));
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
    trace?.({ event: "ready", verifiedModel: ready.model, startupMs: Math.round(performance.now() - startedAt) });
    onReady?.({ model: ready.model, url: plan.publicUrl });
    return {
      signal: AbortSignal.any([signal, exited.signal]),
      close,
      complete(body, requestSignal) {
        const active = AbortSignal.any([signal, requestSignal, exited.signal, AbortSignal.timeout(preset.requestTimeoutMs)]);
        active.throwIfAborted();
        return adapter.complete({ request: plan.request, preset: resolved, metadata, body, signal: active, modelId: ready.modelId });
      },
    };
  } catch (error) {
    trace?.({ event: "startup-end", outcome: signal.aborted ? "cancelled" : "failed", startupMs: Math.round(performance.now() - startedAt) });
    await close();
    signal.throwIfAborted();
    const reason = startup.aborted ? "Local engine startup timed out." : error.message;
    throw new Error([reason, ...logs.slice(-12)].join("\n"), { cause: error });
  }
}

// Reserve the port through teardown, including while OMP runs tools.
export class EngineQueue {
  #slots = new Map();
  #uncertainPorts = new Set();

  async acquire(options) {
    const { preset: { port }, signal, trace } = options;
    const queuedAt = trace && performance.now();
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
      trace?.({ event: "queued" });
      signal.addEventListener("abort", abort, { once: true });
      try {
        await gate.promise;
      } catch (error) {
        trace?.({ event: "queue-end", outcome: "cancelled", queueMs: Math.round(performance.now() - queuedAt) });
        throw error;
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
    let engine;
    try {
      signal.throwIfAborted();
      if (this.#uncertainPorts.has(port)) throw new Error(`Local port ${port} is blocked after unverified cleanup. Inspect the previous engine before restarting OMP.`);
      const startedAt = trace && performance.now();
      trace?.({ event: "starting", queueMs: Math.round(startedAt - queuedAt) });
      engine = await openEngine(options, startedAt);
    } catch (error) {
      if (error instanceof IncompleteCleanup) this.#uncertainPorts.add(port);
      advance();
      throw error;
    }

    // A cancelled tool wait or a crashed engine must not hold the port until
    // the next provider request. Explicit close still joins the same teardown.
    let releasing;
    const close = () => {
      engine.signal.removeEventListener("abort", stop);
      return releasing ??= engine.close().catch(error => {
        if (error instanceof IncompleteCleanup) this.#uncertainPorts.add(port);
        throw error;
      }).finally(advance);
    };
    const stop = () => { void close().catch(() => {}); };
    if (engine.signal.aborted) {
      await close();
      engine.signal.throwIfAborted();
    }
    engine.signal.addEventListener("abort", stop, { once: true });
    return { complete: engine.complete, close };
  }
}
