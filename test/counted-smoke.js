import assert from "node:assert/strict";
import { createServer } from "node:net";
import { mkdtemp, mkdir, readdir, readlink, realpath, rm, stat } from "node:fs/promises";
import { networkInterfaces, tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";

const maya = process.argv.includes("--maya");
const kind = maya ? "maya" : "tqllm", prefix = `AGENT_ONDEMAND_${kind.toUpperCase()}`;
assert.equal(process.pid, 1, `Use bun run test:${kind} (private PID and network namespaces)`);
assert.deepEqual(Object.keys(networkInterfaces()), ["lo"]);
const killParent = process.argv.includes("--kill"), killEngine = process.argv.includes("--kill-engine");
assert.ok(!killEngine || (maya && !killParent), "--kill-engine is only for Maya and cannot be combined with --kill");
const config = process.env[`${prefix}_CONFIG`], id = process.env[`${prefix}_PRESET`], expectedVersion = process.env.AGENT_ONDEMAND_TEST_OMP_VERSION;
assert.ok(config && id && expectedVersion, `Set ${prefix}_CONFIG, ${prefix}_PRESET and AGENT_ONDEMAND_TEST_OMP_VERSION`);
const p = Bun.YAML.parse(await Bun.file(config).text()).presets[id];
assert.equal(p?.engine, kind);
const model = await realpath(p.model), exe = await realpath(p.executable), omp = Bun.which("omp");
assert.ok(omp, "OMP executable not found on PATH");
const nativeExe = maya ? await realpath(resolve(p.executable, "../../../build/maya-ik2")) : exe;
const nativeArgs = p.args?.flat() ?? [], draftArg = nativeArgs.indexOf("--draft");
const draft = maya && draftArg >= 0 ? await realpath(nativeArgs[draftArg + 1]) : null;
const root = await mkdtemp(join(tmpdir(), maya ? "aod-maya-" : "aod-tq-"));
const home = join(root, "home"), agent = join(home, ".omp/agent"), tmp = join(root, "tmp"), work = join(root, "work");
const repo = resolve(import.meta.dir, ".."), port = 38085, marker = `${maya ? "MAYA" : "TQ"}_${crypto.randomUUID().slice(0, 8)}`;
const env = { HOME: home, PI_CODING_AGENT_DIR: agent, TMPDIR: tmp, PATH: process.env.PATH, LANG: "C.UTF-8", AOD_TEST_DIR: root,
  AGENT_ONDEMAND_DIAGNOSTICS: "1", ...(process.env.LD_LIBRARY_PATH && { LD_LIBRARY_PATH: process.env.LD_LIBRARY_PATH }),
  ...(process.env.CUDA_VISIBLE_DEVICES !== undefined && { CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES }) };
// Try a conflicting resident-mode override without requesting the pinned host allocator.
if (maya) Object.assign(env, { AOD_TEST_MAYA: "1", IK2_FAST: "0" });
const flags = [omp, "--cwd", work, "--no-extensions", "--extension", repo];
const put = (f, v) => Bun.write(f, JSON.stringify(v));
let child, finished, before, loaded, device, owner, bridge, engine, tree = [], workspace, socket, summary;
async function until(label, check, ms) {
  const end = performance.now() + ms;
  do { const v = await check(); if (v) return v; await Bun.sleep(75); } while (performance.now() < end);
  throw new Error(`Timeout: ${label}`);
}
async function ifPresent(read) {
  try { return await read(); } catch (e) { if (e.code !== "ENOENT" && e.code !== "ESRCH") throw e; }
}
const liveFile = path => ifPresent(() => readlink(path));
const procText = (pid, name) => Bun.file(`/proc/${pid}/${name}`).text();
const argvOf = async pid => (await procText(pid, "cmdline")).split("\0").slice(0, -1);
async function procState(pid) {
  const text = await ifPresent(() => procText(pid, "stat"));
  if (text) {
    const [state, parent] = text.slice(text.lastIndexOf(") ") + 2).split(" ", 3);
    return { state, parent: Number(parent) };
  }
}
const parentOf = async pid => (await procState(pid))?.parent;
const pciKey = bus => bus.toLowerCase().replace(/^0+(?=[\da-f]+:)/, "");
function memory() {
  const query = maya ? "pci.bus_id,memory.used" : "memory.used";
  const s = Bun.spawnSync(["nvidia-smi", `--query-gpu=${query}`, "--format=csv,noheader,nounits"], { env, timeout: 15000 });
  assert.equal(s.exitCode, 0, `VRAM sample unavailable (${s.signalCode ?? s.exitCode}): ${s.stderr.toString()}`);
  const rows = s.stdout.toString().trim().split("\n");
  const gpus = new Map();
  let total = 0;
  for (const row of rows) {
    const [bus, used] = maya ? row.split(",").map(value => value.trim()) : [null, row.trim()];
    assert.match(used ?? "", /^\d+$/, `Invalid nvidia-smi sample: ${row}`);
    total += Number(used);
    if (bus) gpus.set(pciKey(bus), Number(used));
  }
  return { total, gpus };
}
function selectedMemory(sample) {
  if (!device) return sample.total;
  const used = sample.gpus.get(pciKey(device));
  assert.ok(Number.isFinite(used), `No nvidia-smi sample for the attested device ${device}`);
  return used;
}
async function free() {
  const s = createServer(); return new Promise((res, rej) => { s.once("error", e => e.code === "EADDRINUSE" ? res(false) : rej(e));
    s.listen(port, "127.0.0.1", () => s.close(() => res(true))); });
}
async function descendants(pid) {
  const result = new Set();
  async function walk(root) {
    for (const thread of await ifPresent(() => readdir(`/proc/${root}/task`)) ?? []) {
      const list = await ifPresent(() => procText(root, `task/${thread}/children`));
      for (const id of list?.match(/\d+/g)?.map(Number) ?? []) if (!result.has(id)) { result.add(id); await walk(id); }
    }
  }
  await walk(pid); return [...result];
}

const countRoute = "/v1/chat/completions/input_tokens", chatRoute = "/v1/chat/completions";
function request(base, path, { method = "GET", body, unix } = {}) {
  return fetch(`${base}${path}`, {
    method, unix, redirect: "error", signal: AbortSignal.timeout(15000),
    ...(body && { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }),
  });
}
const privateRequest = (path, body) => request("http://localhost", path, { method: body ? "POST" : "GET", body, unix: socket });
const publicRequest = (path, init) => request(`http://127.0.0.1:${port}`, path, init);
async function count(body) {
  const r = await privateRequest(countRoute, body);
  assert.equal(r.status, 200, `Native count: ${r.status} ${r.ok ? "" : await r.text()}`);
  const { input_tokens: tokens } = await r.json();
  assert.ok(Number.isSafeInteger(tokens) && tokens > 0, `Invalid native count: ${tokens}`);
  return tokens;
}
async function checkUsage(body, expected) {
  const r = await privateRequest(chatRoute, body);
  assert.equal(r.status, 200, `Native decode: ${r.status} ${r.ok ? "" : await r.text()}`);
  assert.match(r.headers.get("content-type"), /text\/event-stream/);
  const data = (await r.text()).split(/\r?\n/).filter(l => l.startsWith("data: ")).map(l => l.slice(6));
  assert.equal(data.pop(), "[DONE]");
  const { usage } = JSON.parse(data.at(-1));
  assert.equal(usage.prompt_tokens, expected);
  assert.equal(usage.completion_tokens, 1);
}
async function listeners(pid) {
  const fds = await readdir(`/proc/${pid}/fd`);
  const handles = new Set(await Promise.all(fds.map(fd => liveFile(`/proc/${pid}/fd/${fd}`))));
  const tcp = [];
  for (const table of ["tcp", "tcp6"]) {
    for (const row of (await procText(pid, `net/${table}`)).trimEnd().split("\n").slice(1)) {
      const fields = row.trim().split(/\s+/);
      if (fields[3] === "0A" && parseInt(fields[1].split(":")[1], 16) === port) {
        assert.ok(handles.has(`socket:[${fields[9]}]`), `Public listener is not owned by bridge PID ${pid}`);
        tcp.push(fields[1]);
      }
    }
  }
  assert.deepEqual(tcp, [`0100007F:${port.toString(16).toUpperCase()}`], "Public listener must bind only to IPv4 loopback");
  const listener = (await procText(pid, "net/unix")).split("\n").some(line => {
    if (!line.endsWith(` ${socket}`)) return false;
    const fields = line.trim().split(/\s+/, 7);
    return fields[3] === "00010000" && handles.has(`socket:[${fields[6]}]`);
  });
  assert.ok(listener, `Private listener is not owned by bridge PID ${pid}`);
}
async function checkMaya(ready, body) {
  assert.deepEqual({
    protocol: ready.protocol, source: ready.source, architecture: ready.architecture, modelName: ready.model_name,
    modelId: ready.model_id, tokenizer: ready.tokenizer_path, draft: ready.draft_path, enginePid: ready.engine_pid,
    gpus: ready.gpus, slots: ready.slots, resident: ready.resident,
  }, {
    protocol: 1, source: "e819852f822479af783638a467bfdfe2ed6882ec", architecture: "inkling2", modelName: "Inkling-2-Mini",
    modelId: basename(model), tokenizer: model, draft, enginePid: engine, gpus: 1, slots: 1, resident: true,
  });
  assert.match(ready.device, /^[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i);
  device = ready.device;
  const contextArg = nativeArgs.findIndex(arg => arg === "--max-context" || arg === "--ctx");
  if (contextArg >= 0) assert.equal(ready.context, Number(nativeArgs[contextArg + 1]));
  const nativeEnv = (await procText(engine, "environ")).split("\0");
  assert.ok(nativeEnv.includes("IK2_HOST=mmap"), "Native process must use the mapped host path");
  assert.ok(!nativeEnv.includes("IK2_FAST=0"), "Native process inherited OMP's disabled resident-mode override");
  assert.ok(!nativeEnv.some(entry => entry.startsWith("IK2_CPU=") && entry !== "IK2_CPU=0"), "Native process enabled the CPU lane");
  const map = (await procText(engine, "maps")).split("\n").find(line => /^\S+\s+\S+\s+\S+\s+\S+\s+\d+\s+(.+)$/.exec(line)?.[1] === model);
  assert.ok(map, `Native PID ${engine} does not map ${model}`);
  const status = await procText(engine, "status");
  const hostMemory = status.match(/^Vm(?:Lck|Pin):\s+\d+\s+kB$/gm);
  assert.equal(hostMemory?.length, 2, `Cannot read VmLck/VmPin from native PID ${engine}`);
  console.log(`Owned PIDs: OMP ${child.pid}, lease ${owner}, bridge ${bridge}, native ${engine}; native map: ${map}`);
  console.log(`Native /proc host memory (not GPU VRAM or a CUDA pin total): ${hostMemory.map(field => field.replace(/\s+/g, " ")).join(", ")}`);
  console.log(`Maya ${ready.source}: ${ready.gpus} resident GPU (${ready.device}), ${ready.context} context, warmup decoded ${ready.warmup_tokens} token; draft ${ready.draft_path ?? "none"}.`);
  await listeners(bridge);
  const statusPage = await publicRequest("/");
  assert.equal(statusPage.status, 200);
  assert.match(await statusPage.text(), /\bready\b/i);
  for (const [method, path] of [
    ["GET", "/ondemand/ready"], ["POST", countRoute], ["POST", chatRoute], ["POST", "/v1/completions"],
    ["POST", "/v1/messages"], ["POST", "/shutdown"], ["POST", "/reset"], ["POST", "/"],
  ]) {
    const r = await publicRequest(path, { method, body: method === "POST" ? body : undefined });
    await r.body?.cancel();
    assert.equal(r.status, 404, `Public ${method} ${path} must not be served`);
  }
}
async function checkOverflow(body, context, input) {
  const overflow = { ...body, max_tokens: context - input + 1 };
  assert.ok(overflow.max_tokens > 0);
  for (const path of [countRoute, chatRoute]) {
    const r = await privateRequest(path, overflow);
    assert.equal(r.status, 400, `${path} accepted a request exceeding context by one token`);
    assert.equal((await r.json()).error?.code, "context_length_exceeded");
  }
}

try {
  await Promise.all([mkdir(agent, { recursive: true }), mkdir(tmp), mkdir(work)]);
  const version = Bun.spawnSync([omp, "--version"], { env }).stdout.toString().trim();
  assert.equal(version, `omp/${expectedVersion}`);
  await put(join(agent, "config.yml"), { setupVersion: 3, models: { offline: true }, retry: { enabled: false, modelFallback: false },
    compaction: { enabled: false }, task: { workerThreads: 0 }, update: { auto: false } });
  await put(join(agent, "agent-ondemand.yml"), { presets: { [id]: { ...p, port } } });
  const catalog = Bun.spawnSync([omp, "models", "ondemand", "--no-extensions", "--extension", repo, "--json"], { env, cwd: work, timeout: 15000 });
  assert.equal(catalog.exitCode, 0, catalog.stderr.toString());
  const registered = JSON.parse(catalog.stdout.toString()).models.find(m => m.selector === `ondemand/${id}`);
  assert.ok(registered && !catalog.stderr.toString().includes('"event":"starting"')); assert.ok(await free());
  await Bun.write(join(work, "proof.txt"), marker);
  before = memory();
  child = Bun.spawn([...flags, "--extension", join(import.meta.dir, "fixtures/counted-read-gate.js"), "--no-context-files", "--no-title",
    "--no-prewalk", "--no-session", "--no-skills", "--no-rules", "--no-lsp", "--tools", "read", "--thinking", "off", "--max-time", "230",
    "--mode", "json", "--model", `ondemand/${id}`, "--system-prompt", "Use the read tool to answer file questions. Report only what you read.",
    "-p", "Call read on proof.txt. Return only the marker from that file."], { env, cwd: work, stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: 240000 });
  finished = Promise.all([child.stdout.text(), child.stderr.text(), child.exited]);
  const reading = Bun.file(join(root, "reading"));
  const readId = await until("native read tool, following verified CUDA startup", async () => {
    const gate = await ifPresent(() => reading.text());
    if (gate) return gate;
    if (child.exitCode != null || child.signalCode) { const [out, err] = await finished; throw new Error(`${err.slice(-3500)}\n${out.slice(-4000)}`); }
  }, 210000);
  if (maya) {
    const message = await Bun.file(join(root, "assistant")).json();
    assert.equal(message.provider, "ondemand");
    assert.equal(message.model, id);
    assert.ok(message.content.some(c => c.type === "toolCall" && c.name === "read" && c.id === readId),
      "Finalized native assistant message did not issue the gated read call");
  }
  const processes = await descendants(child.pid), nativePids = [];
  for (const pid of processes) if (await liveFile(`/proc/${pid}/exe`) === nativeExe) nativePids.push(pid);
  assert.equal(nativePids.length, 1, `Expected one ${nativeExe} under OMP, got PIDs ${nativePids}`);
  [engine] = nativePids;
  if (maya) {
    bridge = await parentOf(engine);
    assert.equal(await liveFile(`/proc/${bridge}/exe`), exe);
    assert.equal((await argvOf(bridge))[0], p.executable, "Bridge was not launched through the configured venv");
  }
  owner = await parentOf(bridge ?? engine);
  assert.equal(await parentOf(owner), child.pid);
  assert.equal(await liveFile(`/proc/${owner}/exe`), await realpath(Bun.which("python3")));
  assert.deepEqual((await argvOf(owner)).slice(1, 4), ["-I", "-S", "-c"], "Expected the foreground Linux lease");
  tree = await descendants(owner);
  workspace = await readlink(`/proc/${engine}/cwd`);
  assert.ok(workspace.startsWith(`${tmp}/agent-ondemand-`));
  if (maya) assert.equal(await readlink(`/proc/${bridge}/cwd`), workspace);
  socket = join(workspace, "engine.sock");
  assert.ok((await stat(socket)).isSocket(), `${socket} is not a Unix socket`);
  const receipt = await privateRequest("/ondemand/ready");
  assert.equal(receipt.status, 200);
  const ready = await receipt.json();
  assert.equal(ready.model_path, model);
  assert.equal(ready.context, registered.contextWindow);
  assert.equal(ready.warmup_tokens, 1);
  const body = { model: ready.model_id, messages: [{ role: "user", content: "Say yes." }], max_tokens: 1, stream: true };
  if (maya) {
    body.stream_options = { include_usage: true };
    await checkMaya(ready, body);
  } else {
    assert.equal(ready.architecture, "qwen35");
    const foreign = await publicRequest("/ondemand/ready");
    assert.equal(foreign.status, 404);
    await foreign.body?.cancel();
  }
  loaded = memory();
  assert.ok(selectedMemory(loaded) > selectedMemory(before) + 100, "Expected CUDA VRAM growth on load");
  assert.equal(await free(), false);
  const withSchema = { ...body, tools: [{ type: "function", function: { name: "read", description: "Read a file",
    parameters: { type: "object", properties: { path: { type: "string" } } } } }] };
  const withHistory = { ...withSchema, messages: [...body.messages,
    { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "read", arguments: '{"path":"a"}' } }] },
    { role: "tool", tool_call_id: "c", content: "local tool result" }] };
  const plain = await count(body), schemaCount = await count(withSchema), toolCount = await count(withHistory);
  assert.ok(schemaCount > plain && toolCount > schemaCount, `Native counts did not include tool schema and history: ${plain}/${schemaCount}/${toolCount}`);
  if (maya) {
    await checkUsage(body, plain);
    await checkUsage(withSchema, schemaCount);
    await checkOverflow(withHistory, ready.context, toolCount);
  }
  await checkUsage(withHistory, toolCount);
  if (killParent) child.kill("SIGKILL");
  else {
    if (killEngine) {
      process.kill(engine, "SIGKILL");
      await until("native process stopped following SIGKILL", async () => !await liveFile(`/proc/${engine}/exe`), 5000);
      assert.ok(child.exitCode == null && !child.signalCode, "OMP must survive the native engine crash until the gate is released");
    }
    await Bun.write(join(root, "release"), "ok");
  }
  const [out, err, status] = await finished;
  const records = err.split("\n").filter(l => l.startsWith('{"source":"agent-ondemand"')).map(l => JSON.parse(l));
  assert.ok(records.some(e => e.event === "ready" && e.verifiedModel === basename(model)));
  const messages = killParent ? [] : out.trim().split("\n").map(l => JSON.parse(l)).filter(e => e.type === "message_end").map(e => e.message);
  if (maya) {
    assert.equal(records.filter(e => e.event === "starting").length, 1, "Expected exactly one engine launch");
    assert.equal(records.filter(e => e.event === "ready").length, 1, "Expected exactly one verified engine");
    const assistants = messages.filter(m => m.role === "assistant");
    assert.ok(assistants.every(m => m.provider === "ondemand" && m.model === id), "Unexpected provider or model in Maya turn");
  }
  if (killParent) assert.equal(child.signalCode, "SIGKILL");
  else {
    if (!killEngine) assert.equal(status, 0, err);
    assert.ok(messages.some(m => m.role === "toolResult" && m.toolName === "read" && (!maya || m.toolCallId === readId)
      && !m.isError && JSON.stringify(m.content).includes(marker)), "Native read did not return the file marker");
    const reply = messages.at(-1);
    assert.equal(reply.provider, "ondemand"); assert.equal(reply.model, id);
    if (killEngine) {
      assert.equal(reply.stopReason, "error", JSON.stringify(reply));
      assert.ok(reply.errorMessage, "Expected a provider error after native engine SIGKILL");
    } else {
      assert.equal(reply.stopReason, "stop");
      assert.ok(reply.content.some(c => c.type === "text" && c.text.includes(marker)), JSON.stringify(reply.content));
    }
    const shutdown = records.filter(e => e.event === "shutdown");
    console.log(`OMP shutdown diagnostics: ${JSON.stringify(shutdown)}`);
    const outcomes = killEngine ? ["already-exited", "stopped", "force-killed"] : ["stopped", "force-killed"];
    assert.ok(shutdown.some(e => e.scope === "owned-tree" && outcomes.includes(e.outcome)), `Missing successful shutdown: ${JSON.stringify(records)}; stderr tail: ${err.slice(-2000)}`);
  }
  const outcome = killParent ? "parent SIGKILL" : killEngine ? "native SIGKILL failed the turn without restart or fallback" : "native read and final marker delivered";
  summary = `${version} ondemand/${id}: ${basename(model)}; ${ready.device}, ${ready.context} context; counts ${plain}/${schemaCount}/${toolCount}, streamed usage ${toolCount}+1; ${outcome}.`;
} catch (error) {
  // Preserve the primary evidence if a later, independent cleanup check also fails.
  console.error(error.message);
  throw error;
} finally {
  if (child && child.exitCode == null && !child.signalCode) child.kill("SIGTERM");
  if (finished) await finished;
  try {
    if (child) {
      let adoptedLease = false, cleanupProblem;
      await until("owned processes, socket, workspace and port release", async () => {
        for (const pid of tree) {
          const state = await procState(pid);
          if (state) {
            cleanupProblem = `engine-tree PID ${pid} still present (${state.state}, parent ${state.parent})`;
            return false; // A dead but unreaped bridge, engine or descendant is a failure.
          }
        }
        const lease = owner && await procState(owner);
        if (killParent && lease?.state === "Z" && lease.parent === process.pid) {
          // The observer is init for this namespace. Reap the adopted lease, not its engine children.
          const { dlopen } = await import("bun:ffi");
          const libc = dlopen("libc.so.6", { waitpid: { args: ["i32", "ptr", "i32"], returns: "i32" } });
          try { adoptedLease = libc.symbols.waitpid(owner, null, 1) === owner; } finally { libc.close(); }
        }
        if (lease) {
          cleanupProblem = `lease PID ${owner} still present (${lease.state}, parent ${lease.parent})`;
          return false;
        }
        for (const name of await readdir("/proc")) {
          if (!/^\d+$/.test(name)) continue;
          const pid = Number(name);
          const survivor = maya
            ? pid !== process.pid && await procState(pid)
            : await liveFile(`/proc/${pid}/exe`) === nativeExe;
          if (survivor) {
            cleanupProblem = maya ? `unexpected remaining PID ${pid} (${survivor.state}, parent ${survivor.parent})`
              : `native executable still running as PID ${pid}`;
            return false;
          }
        }
        if (socket && await ifPresent(() => stat(socket))) { cleanupProblem = `socket still exists: ${socket}`; return false; }
        if ((workspace && await ifPresent(() => stat(workspace))) || (await readdir(tmp)).some(name => name.startsWith("agent-ondemand-"))) {
          cleanupProblem = `workspace still exists under ${tmp}`;
          return false;
        }
        cleanupProblem = `port ${port} not released`;
        return free();
      }, 10000).catch(error => { throw new Error(`${error.message}: ${cleanupProblem}`, { cause: error }); });
      const baseline = selectedMemory(before), peak = loaded && selectedMemory(loaded);
      const after = await until("VRAM recovery", () => {
        const used = selectedMemory(memory());
        return used <= baseline + 8 ? { used } : null;
      }, 15000);
      const leaseState = adoptedLease ? "adopted lease reaped by PID 1" : "lease gone";
      console.log(`${summary ?? "Failed qualification."} Cleanup before namespace exit: ${leaseState}, engine tree reaped, `
        + `socket and workspace removed, port rebound, VRAM ${baseline}/${peak ?? "not sampled"}/${after.used} MiB.`);
    }
  } finally { await rm(root, { recursive: true, force: true }); }
}
