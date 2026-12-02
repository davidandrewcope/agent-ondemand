import assert from "node:assert/strict";
import { mkdtemp, mkdir, readdir, readlink, realpath, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { networkInterfaces, tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { driverResponse } from "./fixtures/task-driver.js";

// Never run against the operator's network, credentials, port namespace or sessions.
assert.equal(process.pid, 1, "Run via bun run test:omp (isolated PID and network namespaces)");
assert.deepEqual(Object.keys(networkInterfaces()), ["lo"]);
const model = await realpath(process.env.AGENT_ONDEMAND_SMOKE_MODEL ?? "");
assert.ok(model.endsWith(".gguf"), "Set AGENT_ONDEMAND_SMOKE_MODEL to a local Qwen GGUF");
const omp = Bun.which("omp"), llama = Bun.which("llama-server");
assert.ok(omp && llama, "omp and llama-server must be on PATH");
const repo = resolve(import.meta.dir, ".."), root = await mkdtemp(join(tmpdir(), "ondemand-omp-"));
const home = join(root, "home"), work = join(root, "work"), agent = join(home, ".omp/agent");
const env = { HOME: home, PI_CODING_AGENT_DIR: agent, TMPDIR: join(root, "tmp"), PATH: process.env.PATH, TERM: "xterm-256color", LANG: "C.UTF-8",
  AGENT_ONDEMAND_DIAGNOSTICS: "1", ...(process.env.LD_LIBRARY_PATH && { LD_LIBRARY_PATH: process.env.LD_LIBRARY_PATH }),
  ...(process.env.CUDA_VISIBLE_DEVICES !== undefined && { CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES }) };
const banner = Bun.spawnSync([omp, "--version"], { env });
assert.equal(banner.exitCode, 0);
const version = banner.stdout.toString().trim();
if (process.env.AGENT_ONDEMAND_TEST_OMP_VERSION) assert.equal(version, `omp/${process.env.AGENT_ONDEMAND_TEST_OMP_VERSION}`);
console.log(`Testing ${version} at ${omp}`);
const flags = [omp, "--cwd", work, "--no-extensions", "--extension", repo, "--no-context-files", "--no-title",
  "--no-prewalk", "--no-skills", "--no-rules", "--no-lsp", "--thinking", "off", "--session-dir", join(root, "sessions")];
const qwenPort = 38081, stopped = join(root, "parent.stopped");
const marker = () => `LOCAL_${crypto.randomUUID().replaceAll("-", "").slice(0, 12)}`;
const first = marker(), follow = marker();
const put = (dir, name, value) => Bun.write(join(dir, name), JSON.stringify(value));
let auxiliary = 0, primary = 0;
const trap = Bun.serve({ hostname: "127.0.0.1", port: 0, async fetch(req) {
  if (new URL(req.url).pathname !== "/v1/chat/completions") return new Response(null, { status: 404 });
  const body = await req.json();
  if (body.model !== "parent") { auxiliary++; return new Response("forbidden auxiliary", { status: 403 }); }
  primary++;
  return driverResponse(body);
} });
const config = offline => ({ setupVersion: 3, models: { offline }, retry: { enabled: false, modelFallback: false },
  compaction: { enabled: false }, async: { enabled: false }, update: { auto: false },
  task: { workerThreads: 0, perCallModel: "on", agentIdleTtlMs: 3000 },
  modelRoles: { smol: "ondemand/qwen", tiny: "stand-in/aux" } });
async function free(port) {
  const s = createServer();
  return new Promise((res, rej) => { s.once("error", e => e.code === "EADDRINUSE" ? res(false) : rej(e));
    s.listen(port, "127.0.0.1", () => s.close(() => res(true))); });
}
// A port can close before model memory is released. Check for the live
// executable independently, before tearing down this private PID namespace.
async function hasLiveEngine(exe) {
  for (const entry of await readdir("/proc")) {
    if (!/^\d+$/.test(entry)) continue;
    try { if (await readlink(`/proc/${entry}/exe`) === exe) return true; }
    catch (error) { if (error.code !== "ENOENT" && error.code !== "ESRCH") throw error; }
  }
  return false;
}
async function headless(selector, prompt = "Delegate the file check.", extra = []) {
  const p = Bun.spawn([...flags, "--mode", "json", "--model", selector, ...extra, "-p", prompt],
    { cwd: work, env, stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: 30000 });
  const [out, err, status] = await Promise.all([p.stdout.text(), p.stderr.text(), p.exited]);
  const events = out.trim().split("\n").map(line => JSON.parse(line));
  const trace = err.split("\n").filter(line => line.startsWith('{"source":"agent-ondemand"')).map(line => JSON.parse(line));
  return { events, trace, status };
}
let tui, screen = "";
async function until(label, condition, ms = 45000) {
  const end = performance.now() + ms;
  do { if (await condition()) return; if (tui?.exitCode != null) break; await sleep(75); } while (performance.now() < end);
  throw new Error(`Did not observe ${label}. Terminal tail: ${Bun.stripANSI(screen).slice(-2000)}`);
}
try {
  await Promise.all([mkdir(agent, { recursive: true }), mkdir(work), mkdir(env.TMPDIR)]);
  await put(agent, "models.yml", { providers: { "stand-in": { baseUrl: `${trap.url.origin}/v1`, api: "openai-completions",
    auth: "none", models: ["parent", "aux"].map(id => ({ id, name: id, contextWindow: 32768, maxTokens: 1024 })) } } });
  await put(agent, "agent-ondemand.yml", { presets: {
    driver: { engine: join(import.meta.dir, "fixtures/adapter.js"), executable: process.execPath, model: "driver", port: 38080, args: [stopped, "driver"] },
    qwen: { executable: llama, model, port: qwenPort, maxTokens: 512, startupTimeoutMs: 35000, requestTimeoutMs: 30000,
      args: ["-c", "32768", "--jinja", "--no-mmproj", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--chat-template-kwargs", '{"enable_thinking":false}'] },
    unqualified: { engine: "tqllm", executable: "/must-not-run/tqserve", model: "/not-loaded/flash.tqfn", port: qwenPort },
    swift: { engine: "strata", executable: "/must-not-run/strata", model: "/not-loaded/swift.gguf", port: qwenPort },
    "bad-launch": { executable: llama, model, port: qwenPort, args: ["--invalid-ondemand-smoke-flag"] },
    "bad-inference": { engine: join(import.meta.dir, "fixtures/adapter.js"), executable: process.execPath, model: "reject",
      port: qwenPort, args: [join(root, "rejected.stopped"), "fail"] },
  } });
  await put(agent, "config.yml", config(false));
  const listing = Bun.spawn([omp, "models", "ondemand", "--no-extensions", "--extension", repo, "--json"],
    { env, cwd: work, stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: 15000 });
  const [catalog, diagnostics, status] = await Promise.all([listing.stdout.text(), listing.stderr.text(), listing.exited]);
  assert.equal(status, 0, diagnostics);
  const models = JSON.parse(catalog).models;
  for (const omitted of ["unqualified", "swift"]) {
    assert.ok(!models.some(m => m.selector === `ondemand/${omitted}`));
    assert.ok(diagnostics.includes(`omitting ondemand/${omitted}`), diagnostics);
  }
  const registered = models.find(m => m.selector === "ondemand/qwen");
  assert.equal(registered?.contextWindow, 32768, diagnostics); assert.equal(registered.maxTokens, 512);
  assert.ok(!diagnostics.includes('"event":"starting"') && await free(qwenPort));
  console.log("Catalog: local preset registered with the configured limits; no engine started.");
  const mixed = await headless("stand-in/parent");
  assert.equal(mixed.status, 0);
  const task = mixed.events.find(e => e.type === "message_end" && e.message.toolName === "task")?.message;
  assert.ok(task?.isError && JSON.stringify(task.content).includes("cannot confine task labels"), JSON.stringify(task?.content));
  assert.ok(primary >= 2); assert.equal(auxiliary, 0); assert.equal(mixed.trace.length, 0);
  console.log("Mixed route: native task refused; no auxiliary completion or engine startup.");
  const priorPrimary = primary;
  const online = await headless("ondemand/qwen");
  const refusal = online.events.find(e => e.type === "message_end" && e.message.role === "assistant")?.message;
  assert.equal(refusal?.stopReason, "error"); assert.ok(refusal.errorMessage.includes("models.offline=true"), refusal.errorMessage);
  assert.equal(online.trace.length, 0); assert.equal(primary, priorPrimary); assert.equal(auxiliary, 0);
  console.log("Online local inference: refused without startup or fallback.");

  // Keep the normal settings online. Only this fresh print-mode process receives the offline overlay.
  const overlay = join(root, "offline.yml");
  await Bun.write(overlay, JSON.stringify({ models: { offline: true }, retry: { modelFallback: false },
    compaction: { enabled: false }, task: { workerThreads: 0 } }));
  const source = "// Remaining seats = capacity minus reserved. Example: capacity 12, reserved 5.\nexport function seats(capacity, reserved) {\n  return capacity + reserved;\n}\n";
  const input = join(work, "seats.js");
  await Bun.write(input, source);
  const before = primary;
  assert.ok(await free(qwenPort));
  const review = await headless("ondemand/qwen",
    "Read seats.js. Review its arithmetic. Give the faulty line as seats.js:<line>, the corrected JavaScript expression, and the expected number for the example. One sentence; no edits.",
    ["--config", overlay, "--tools", "read", "--no-session", "--max-time", "30"]);
  assert.equal(review.status, 0);
  const messages = review.events.filter(e => e.type === "message_end").map(e => e.message);
  const replies = messages.filter(m => m.role === "assistant");
  assert.ok(replies.every(m => m.provider === "ondemand" && m.model === "qwen"));
  const reads = messages.filter(m => m.role === "toolResult");
  assert.ok(reads.length && reads.every(m => m.toolName === "read" && !m.isError));
  assert.ok(reads.some(m => JSON.stringify(m.content).includes("return capacity + reserved;")));
  const final = replies.at(-1);
  assert.equal(final?.stopReason, "stop");
  const finding = final.content.filter(c => c.type === "text").map(c => c.text).join(" ").trim();
  assert.match(finding, /seats\.js:3\b/); assert.match(finding, /capacity\s*-\s*reserved/); assert.match(finding, /\b7\b/);
  const ready = review.trace.find(e => e.event === "ready" && e.provider === "ondemand" && e.model === "qwen" && e.port === qwenPort);
  assert.equal(ready?.verifiedModel, basename(model)); // The adapter refuses readiness without full GPU layer offload.
  const turn = review.trace.filter(e => e.id === ready.id);
  assert.ok(turn.some(e => e.event === "inference-end" && e.outcome === "completed"));
  const shutdown = turn.filter(e => e.event === "shutdown");
  assert.equal(shutdown.length, 1, "normal headless shutdown must produce one cleanup receipt");
  assert.ok(["stopped", "force-killed"].includes(shutdown[0].outcome));
  assert.equal(shutdown[0].scope, "owned-tree");
  const exe = await realpath(llama);
  await until("headless engine exit and port release", async () => !(await hasLiveEngine(exe)) && await free(qwenPort), 5000);
  assert.ok(!(await readdir(env.TMPDIR)).some(name => name.startsWith("agent-ondemand-")), "engine workspace survived headless exit");
  assert.equal(await Bun.file(input).text(), source);
  assert.equal(primary, before); assert.equal(auxiliary, 0);
  console.log(`Headless stdout: ${finding}\nVerified ${ready.verifiedModel} on GPU; engine exited, workspace removed and port ${qwenPort} released (shutdown: ${shutdown[0].outcome}).`);

  await Bun.write(join(work, "proof.txt"), first); await Bun.write(join(work, "next.txt"), follow);
  await put(agent, "config.yml", config(true));
  const previousPrimary = primary;
  for (const [id, stage, duration] of [["bad-launch", "startup-end", "startupMs"], ["bad-inference", "inference-end", "inferenceMs"]]) {
    const { events, trace } = await headless(`ondemand/${id}`);
    const last = events.filter(e => e.type === "message_end" && e.message.role === "assistant").at(-1)?.message;
    assert.equal(last?.stopReason, "error", `expected local failure for ${id}`);
    assert.equal(last.provider, "ondemand"); assert.equal(last.model, id);
    const failure = trace.find(e => e.model === id && e.event === stage && e.outcome === "failed");
    assert.ok(failure?.[duration] >= 0, `missing ${stage} timing: ${JSON.stringify(trace)}`);
    assert.ok(trace.some(e => e.id === failure.id && e.event === "starting" && e.queueMs >= 0));
    assert.ok(trace.some(e => e.id === failure.id && e.event === "shutdown" && ["stopped", "already-exited", "force-killed"].includes(e.outcome)));
    assert.ok(await free(qwenPort));
  }
  assert.equal((await Bun.file(join(root, "rejected.stopped")).text()), "1");
  console.log("Failure paths: llama.cpp rejected a launch flag; an owned test engine rejected inference. No fallback; port released.");
  const decoder = new TextDecoder();
  tui = Bun.spawn([...flags, "--model", "ondemand/driver", "Delegate the file check."], { cwd: work, env,
    terminal: { cols: 140, rows: 40, data(_, bytes) { screen = (screen + decoder.decode(bytes, { stream: true })).slice(-95000); } } });
  await until("parent completion", async () => screen.includes("Native task returned.") && await Bun.file(stopped).exists());
  const files = await Array.fromAsync(new Bun.Glob("**/LocalProof.jsonl").scan({ cwd: root, absolute: true }));
  assert.equal(files.length, 1, "expected one registered native task transcript");
  const workerAnswered = async value => (await Bun.file(files[0]).text()).trim().split("\n").some(line => {
    const { message: m } = JSON.parse(line);
    return m?.role === "assistant" && m.provider === "ondemand" && m.model === "qwen" && m.content.some(part =>
      part.type === "text" ? part.text.includes(value) : part.type === "toolCall" && part.name === "yield" && JSON.stringify(part.arguments).includes(value));
  });
  assert.ok(await workerAnswered(first), "worker did not return the first file's marker");
  assert.ok(await free(qwenPort));
  console.log(`Offline task: verified ${basename(model)}, returned file marker, released port.`);
  screen = ""; tui.terminal.write("\x1ba");
  await until("Agent Hub roster", () => /Agent Hub/i.test(Bun.stripANSI(screen)) && screen.includes("LocalProof"), 5000);
  screen = ""; tui.terminal.write("\r");
  await until("focused qwen status line", () => /On-Demand Models · qwen\s*>/i.test(Bun.stripANSI(screen)), 8000);
  tui.terminal.write("Read next.txt and return exactly the marker inside."); await sleep(100); tui.terminal.write("\r");
  await until("follow-up reply in the same worker transcript", () => workerAnswered(follow));
  await until("follow-up engine teardown", () => free(qwenPort), 5000);
  assert.equal(auxiliary, 0);
  console.log("Agent Hub: focused LocalProof, got the second file's marker on ondemand/qwen, released port.");
  tui.terminal.write("Count upwards from one in words, one number per line, for five hundred lines.");
  await sleep(100); tui.terminal.write("\r");
  await until("new worker listener", async () => {
    try {
      const response = await fetch(`http://127.0.0.1:${qwenPort}/health`, { signal: AbortSignal.timeout(300) });
      await response.body?.cancel();
      return true; // A loading server can return 503 before GPU verification.
    } catch { return false; }
  }, 10000);
  screen = ""; tui.terminal.write("\x1ba");
  await until("Hub kill target", () => /Agent Hub/i.test(Bun.stripANSI(screen)) && screen.includes("LocalProof"), 5000);
  screen = ""; tui.terminal.write("x");
  await until("Hub cancellation", () => /aborted/i.test(Bun.stripANSI(screen)), 10000);
  await until("cancelled engine teardown", () => free(qwenPort), 5000);
  assert.equal(primary, previousPrimary); assert.equal(auxiliary, 0);
  console.log("Agent Hub: cancelled LocalProof, released port; no requests to either stand-in model during offline runs.");
} finally {
  if (tui) { tui.kill("SIGTERM"); await Promise.race([tui.exited, sleep(1500)]); if (tui.exitCode == null && !tui.signalCode) tui.kill("SIGKILL"); await tui.exited; tui.terminal.close(); }
  trap.stop(true);
  await rm(root, { recursive: true, force: true });
}
