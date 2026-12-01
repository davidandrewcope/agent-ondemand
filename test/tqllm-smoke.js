import assert from "node:assert/strict";
import { createServer } from "node:net";
import { mkdtemp, mkdir, readdir, readlink, realpath, rm } from "node:fs/promises";
import { networkInterfaces, tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";

assert.equal(process.pid, 1, "Use bun run test:tqllm (private PID and network namespaces)");
assert.deepEqual(Object.keys(networkInterfaces()), ["lo"]);
const source = Bun.YAML.parse(await Bun.file(process.env.AGENT_ONDEMAND_TQLLM_CONFIG).text());
const id = process.env.AGENT_ONDEMAND_TQLLM_PRESET, p = source.presets[id];
assert.equal(p?.engine, "tqllm");
const model = await realpath(p.model), exe = await realpath(p.executable), omp = Bun.which("omp");
const root = await mkdtemp(join(tmpdir(), "aod-tq-")), home = join(root, "home"), agent = join(home, ".omp/agent"), tmp = join(root, "tmp"), work = join(root, "work");
const repo = resolve(import.meta.dir, ".."), port = 38085, marker = `TQ_${crypto.randomUUID().slice(0, 8)}`;
const env = { HOME: home, PI_CODING_AGENT_DIR: agent, TMPDIR: tmp, PATH: process.env.PATH, LANG: "C.UTF-8", AOD_TEST_DIR: root,
  AGENT_ONDEMAND_DIAGNOSTICS: "1", ...(process.env.LD_LIBRARY_PATH && { LD_LIBRARY_PATH: process.env.LD_LIBRARY_PATH }),
  ...(process.env.CUDA_VISIBLE_DEVICES !== undefined && { CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES }) };
const flags = [omp, "--cwd", work, "--no-extensions", "--extension", repo];
const put = (f, v) => Bun.write(f, JSON.stringify(v));
const killParent = process.argv.includes("--kill");
let child, finished, before, loaded, owner, tree = [], summary;
async function until(label, check, ms) {
  const end = performance.now() + ms;
  do { const v = await check(); if (v) return v; await Bun.sleep(75); } while (performance.now() < end);
  throw new Error(`Timeout: ${label}`);
}
async function liveFile(path) {
  try { return await readlink(path); } catch (e) { if (e.code !== "ENOENT" && e.code !== "ESRCH") throw e; }
}
async function memory() {
  const s = Bun.spawnSync(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], { env, timeout: 15000 });
  assert.equal(s.exitCode, 0, `VRAM sample unavailable (${s.signalCode ?? s.exitCode}): ${s.stderr.toString()}`);
  const rows = s.stdout.toString().trim().split("\n").map(Number);
  assert.ok(rows.every(Number.isFinite)); return rows.reduce((a, b) => a + b, 0);
}
async function free() {
  const s = createServer(); return new Promise((res, rej) => { s.once("error", e => e.code === "EADDRINUSE" ? res(false) : rej(e));
    s.listen(port, "127.0.0.1", () => s.close(() => res(true))); });
}
const parentOf = async pid => Number((await Bun.file(`/proc/${pid}/stat`).text()).split(") ")[1].split(" ")[1]);
async function descendants(pid) {
  const result = new Set();
  async function walk(root) {
    for (const thread of await readdir(`/proc/${root}/task`)) {
      let list;
      try { list = await Bun.file(`/proc/${root}/task/${thread}/children`).text(); } catch (e) { if (e.code === "ENOENT") continue; throw e; }
      for (const id of list.trim().split(/\s+/).filter(Boolean).map(Number)) if (!result.has(id)) { result.add(id); await walk(id); }
    }
  }
  await walk(pid); return [...result];
}
try {
  await Promise.all([mkdir(agent, { recursive: true }), mkdir(tmp), mkdir(work)]);
  const version = Bun.spawnSync([omp, "--version"], { env }).stdout.toString().trim();
  assert.equal(version, `omp/${process.env.AGENT_ONDEMAND_TEST_OMP_VERSION}`);
  await put(join(agent, "config.yml"), { setupVersion: 3, models: { offline: true }, retry: { enabled: false, modelFallback: false },
    compaction: { enabled: false }, task: { workerThreads: 0 }, update: { auto: false } });
  await put(join(agent, "agent-ondemand.yml"), { presets: { [id]: { ...p, port } } });
  const catalog = Bun.spawnSync([omp, "models", "ondemand", "--no-extensions", "--extension", repo, "--json"], { env, cwd: work, timeout: 15000 });
  assert.equal(catalog.exitCode, 0, catalog.stderr.toString());
  const registered = JSON.parse(catalog.stdout.toString()).models.find(m => m.selector === `ondemand/${id}`);
  assert.ok(registered && !catalog.stderr.toString().includes('"event":"starting"')); assert.ok(await free());
  await Bun.write(join(work, "proof.txt"), marker);
  before = await memory();
  child = Bun.spawn([...flags, "--extension", join(import.meta.dir, "fixtures/tqllm-read-gate.js"), "--no-context-files", "--no-title",
    "--no-prewalk", "--no-session", "--no-skills", "--no-rules", "--no-lsp", "--tools", "read", "--thinking", "off", "--max-time", "230",
    "--mode", "json", "--model", `ondemand/${id}`, "--system-prompt", "Use the read tool to answer file questions. Report only what you read.",
    "-p", "Call read on proof.txt. Return only the marker from that file."], { env, cwd: work, stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: 240000 });
  finished = Promise.all([child.stdout.text(), child.stderr.text(), child.exited]);
  await until("native read tool, following verified CUDA startup", async () => {
    if (await Bun.file(join(root, "reading")).exists()) return true;
    if (child.exitCode != null || child.signalCode) { const [out, err] = await finished; throw new Error(`${err.slice(-3500)}\n${out.slice(-4000)}`); }
  }, 210000);
  const processes = await descendants(child.pid);
  let engine;
  for (const pid of processes) if (await liveFile(`/proc/${pid}/exe`) === exe) engine = pid;
  assert.ok(engine); owner = await parentOf(engine); assert.equal(await parentOf(owner), child.pid);
  tree = [owner, engine, ...await descendants(engine)];
  const workspace = await readlink(`/proc/${engine}/cwd`);
  assert.ok(workspace.startsWith(`${tmp}/agent-ondemand-`)); const socket = join(workspace, "engine.sock");
  const http = (path, body) => fetch(`http://localhost${path}`, { unix: socket, redirect: "error", signal: AbortSignal.timeout(15000),
    ...(body && { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }) });
  const ready = await (await http("/ondemand/ready")).json(); assert.equal(ready.model_path, model);
  assert.equal(ready.context, registered.contextWindow); assert.equal(ready.architecture, "qwen35"); assert.equal(ready.warmup_tokens, 1);
  loaded = await memory(); assert.ok(loaded > before + 100); assert.equal(await free(), false);
  const foreign = await fetch(`http://127.0.0.1:${port}/ondemand/ready`); assert.equal(foreign.status, 404); await foreign.body.cancel();
  const body = { model: ready.model_id, messages: [{ role: "user", content: "Say yes." }], max_tokens: 1, stream: true };
  const count = async payload => { const r = await http("/v1/chat/completions/input_tokens", payload); assert.equal(r.status, 200); return (await r.json()).input_tokens; };
  const plain = await count(body);
  body.tools = [{ type: "function", function: { name: "read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } } } } }];
  const schemaCount = await count(body); assert.ok(schemaCount > plain);
  body.messages.push({ role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "read", arguments: '{"path":"a"}' } }] },
    { role: "tool", tool_call_id: "c", content: "local tool result" });
  const toolCount = await count(body); assert.ok(toolCount > schemaCount);
  const response = await http("/v1/chat/completions", body); assert.equal(response.status, 200); assert.match(response.headers.get("content-type"), /text\/event-stream/);
  const data = (await response.text()).split(/\r?\n/).filter(l => l.startsWith("data: ")).map(l => l.slice(6));
  assert.equal(data.pop(), "[DONE]"); const usage = JSON.parse(data.at(-1)).usage;
  assert.equal(usage.prompt_tokens, toolCount); assert.equal(usage.completion_tokens, 1);
  if (killParent) child.kill("SIGKILL"); else await Bun.write(join(root, "release"), "ok");
  const [out, err, status] = await finished;
  const records = err.split("\n").filter(l => l.startsWith('{"source":"agent-ondemand"')).map(l => JSON.parse(l));
  assert.ok(records.some(e => e.event === "ready" && e.verifiedModel === basename(model)));
  if (killParent) assert.equal(child.signalCode, "SIGKILL");
  else {
    assert.equal(status, 0, err); const messages = out.trim().split("\n").map(l => JSON.parse(l)).filter(e => e.type === "message_end").map(e => e.message);
    assert.ok(messages.some(m => m.role === "toolResult" && m.toolName === "read" && !m.isError && JSON.stringify(m.content).includes(marker)));
    const reply = messages.at(-1); assert.equal(reply.provider, "ondemand"); assert.equal(reply.model, id); assert.equal(reply.stopReason, "stop");
    assert.ok(reply.content.some(c => c.type === "text" && c.text.includes(marker)), JSON.stringify(reply.content));
    console.log(`OMP shutdown diagnostics: ${JSON.stringify(records.filter(e => e.event === "shutdown"))}`);
    assert.ok(records.some(e => e.event === "shutdown" && e.scope === "owned-tree" && ["stopped", "force-killed"].includes(e.outcome)), `Missing successful shutdown: ${JSON.stringify(records)}; stderr tail: ${err.slice(-2000)}`);
  }
  summary = `${version} ondemand/${id}: ${basename(model)}; ${ready.device}, ${ready.context} context; counts ${plain}/${schemaCount}/${toolCount}, streamed usage ${usage.prompt_tokens}; ${killParent ? "parent SIGKILL" : "native read and final marker delivered"}.`;
} catch (error) {
  // Preserve the primary evidence if a later, independent cleanup check also fails.
  console.error(error.message);
  throw error;
} finally {
  if (child && child.exitCode == null && !child.signalCode) child.kill("SIGTERM");
  if (finished) await finished;
  try {
    if (child) {
      await until("owned processes, socket, workspace and port release", async () => {
        for (const pid of tree) {
          if (await liveFile(`/proc/${pid}/exe`)) return false;
          if (pid !== owner && await Bun.file(`/proc/${pid}/stat`).exists()) return false;
        }
        for (const pid of await readdir("/proc")) if (/^\d+$/.test(pid) && await liveFile(`/proc/${pid}/exe`) === exe) return false;
        if ((await readdir(tmp)).some(name => name.startsWith("agent-ondemand-"))) return false;
        return free();
      }, 10000);
      const after = await until("VRAM recovery", async () => { const m = await memory(); return m <= before + 8 ? { m } : null; }, 15000);
      console.log(`${summary ?? "Failed qualification."} Cleanup before namespace exit: owned tree stopped, workspace removed, port rebound, VRAM ${before}/${loaded ?? "not sampled"}/${after.m} MiB.`);
    }
  } finally { await rm(root, { recursive: true, force: true }); }
}
