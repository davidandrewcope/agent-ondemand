import assert from "node:assert/strict";
import { createServer } from "node:net";
import { mkdtemp, mkdir, readdir, readlink, realpath, rm, stat } from "node:fs/promises";
import { networkInterfaces, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";

const maya = process.argv.includes("--maya"), strata = process.argv.includes("--strata");
assert.ok(!maya || !strata, "Select only one counted engine");
const bridgeEngine = maya || strata;
const kind = strata ? "strata" : maya ? "maya" : "tqllm", prefix = `AGENT_ONDEMAND_${kind.toUpperCase()}`;
assert.equal(process.pid, 1, `Use bun run test:${kind} (private PID and network namespaces)`);
assert.deepEqual(Object.keys(networkInterfaces()), ["lo"]);
const killParent = process.argv.includes("--kill"), killEngine = process.argv.includes("--kill-engine"), cancel = process.argv.includes("--cancel");
assert.ok(!killEngine || (bridgeEngine && !killParent), "--kill-engine requires Maya or Strata and cannot be combined with --kill");
assert.ok(!cancel || (strata && !killParent && !killEngine), "--cancel requires Strata and cannot be combined with either kill option");
const config = process.env[`${prefix}_CONFIG`], id = process.env[`${prefix}_PRESET`], expectedVersion = process.env.AGENT_ONDEMAND_TEST_OMP_VERSION;
assert.ok(config && id && expectedVersion, `Set ${prefix}_CONFIG, ${prefix}_PRESET and AGENT_ONDEMAND_TEST_OMP_VERSION`);
const p = Bun.YAML.parse(await Bun.file(config).text()).presets[id];
assert.equal(p?.engine, kind);
const model = await realpath(p.model), exe = await realpath(p.executable), omp = Bun.which("omp");
assert.ok(omp, "OMP executable not found on PATH");
const terminal = strata ? dirname(dirname(dirname(p.executable))) : null;
const nativeExe = strata ? await realpath(join(terminal, "engine/strata"))
  : maya ? await realpath(resolve(p.executable, "../../../build/maya-ik2")) : exe;
const nativeArgs = p.args?.flat() ?? [], draftArg = nativeArgs.indexOf("--draft");
const draft = maya && draftArg >= 0 ? await realpath(nativeArgs[draftArg + 1]) : null;
const root = await mkdtemp(join(tmpdir(), `aod-${strata ? "strata" : maya ? "maya" : "tq"}-`));
const home = join(root, "home"), agent = join(home, ".omp/agent"), tmp = join(root, "tmp"), work = join(root, "work");
const repo = resolve(import.meta.dir, ".."), port = 38085, marker = `${strata ? "STRATA" : maya ? "MAYA" : "TQ"}_${crypto.randomUUID().slice(0, 8)}`;
const env = { HOME: home, PI_CODING_AGENT_DIR: agent, TMPDIR: tmp, PATH: process.env.PATH, LANG: "C.UTF-8", AOD_TEST_DIR: root,
  AGENT_ONDEMAND_DIAGNOSTICS: "1", ...(process.env.LD_LIBRARY_PATH && { LD_LIBRARY_PATH: process.env.LD_LIBRARY_PATH }),
  ...(process.env.CUDA_VISIBLE_DEVICES !== undefined && { CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES }) };
// Try a conflicting resident-mode override without requesting the pinned host allocator.
if (maya) Object.assign(env, { AOD_TEST_MAYA: "1", IK2_FAST: "0" });
if (strata) Object.assign(env, { AOD_TEST_STRATA: "1", STRATA_ROUTE_TAIL_SKIP: "7",
  OMP_DAEMON_DIR: join(root, "omp-daemon"), OMP_DAEMON_IDLE_EXIT_GRACE_MS: "750",
  ...(process.env.CUDA_DEVICE_ORDER !== undefined && { CUDA_DEVICE_ORDER: process.env.CUDA_DEVICE_ORDER }) });
const flags = [omp, "--cwd", work, "--no-extensions", "--extension", repo];
const put = (f, v) => Bun.write(f, JSON.stringify(v));
let child, finished, before, loaded, device, owner, bridge, engine, tree = [], workspace, socket, summary;
// Native tree bound, then allowance for workspace removal and the host's receipt.
// These observer deadlines are not passed to the lease or launcher.
const reapMs = 10000, receiptMs = reapMs + 1200;
const timedRecords = [], rpcReplies = new Map();
let adoptedStatus, verifiedLease = false;
const outsideLease = new Map();
const isDiagnostic = line => line.startsWith('{"source":"agent-ondemand"');
const decodeRecords = text => text.split("\n").filter(isDiagnostic).map(line => JSON.parse(line));

async function capture(stream, onLine) {
  let text = "", pending = "";
  for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
    text += chunk;
    pending += chunk;
    const lines = pending.split("\n");
    pending = lines.pop();
    for (const line of lines) onLine(line);
  }
  if (pending) onLine(pending);
  return text;
}

async function rpc(type, fields) {
  child.stdin.write(JSON.stringify({ type, ...fields }) + "\n");
  await child.stdin.flush();
}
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
    const fields = text.slice(text.lastIndexOf(") ") + 2).split(" ");
    return { state: fields[0], parent: Number(fields[1]), start: fields[19], name: text.slice(text.indexOf("(") + 1, text.lastIndexOf(") ")) };
  }
}
const parentOf = async pid => (await procState(pid))?.parent;
async function noteOtherChildren(liveLease) {
  // RPC can start OMP's own detached broker. Identify the test's specific broker before
  // adoption; never signal it or reap any engine descendant on the lease's behalf.
  for (const entry of await readdir("/proc")) {
    if (!/^\d+$/.test(entry)) continue;
    const pid = Number(entry);
    if (pid === process.pid || pid === owner || pid === child.pid || tree.includes(pid)) continue;
    const state = await procState(pid);
    if (state?.name === "omp daemon" && (state.parent === child.pid || (liveLease && state.parent === process.pid)) &&
        await liveFile(`/proc/${pid}/cwd`) === env.OMP_DAEMON_DIR && await liveFile(`/proc/${pid}/exe`) === await realpath(omp)) {
      outsideLease.set(pid, state);
    }
  }
}
const pciKey = bus => bus.toLowerCase().replace(/^0+(?=[\da-f]+:)/, "");
function memory() {
  const query = bridgeEngine ? "pci.bus_id,memory.used" : "memory.used";
  const s = Bun.spawnSync(["nvidia-smi", `--query-gpu=${query}`, "--format=csv,noheader,nounits"], { env, timeout: 15000 });
  assert.equal(s.exitCode, 0, `VRAM sample unavailable (${s.signalCode ?? s.exitCode}): ${s.stderr.toString()}`);
  const rows = s.stdout.toString().trim().split("\n");
  const gpus = new Map();
  let total = 0;
  for (const row of rows) {
    const [bus, used] = bridgeEngine ? row.split(",").map(value => value.trim()) : [null, row.trim()];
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
function request(base, path, { method = "GET", body, unix, signal } = {}) {
  const timeout = AbortSignal.timeout(15000);
  return fetch(`${base}${path}`, {
    method, unix, redirect: "error", signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    ...(body && { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }),
  });
}
const privateRequest = (path, body, signal) => request("http://localhost", path, { method: body ? "POST" : "GET", body, unix: socket, signal });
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
  if (strata) assert.equal(usage.total_tokens, expected + usage.completion_tokens);
  if (strata && body.max_tokens > 1) {
    assert.ok(Number.isSafeInteger(usage.completion_tokens) && usage.completion_tokens > 0 && usage.completion_tokens <= body.max_tokens);
    return data.map(line => JSON.parse(line));
  }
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
  await checkPublic(body);
}
async function checkPublic(body) {
  await listeners(bridge);
  const statusPage = await publicRequest("/");
  assert.equal(statusPage.status, 200);
  assert.match(await statusPage.text(), strata ? /\(GPU \+ CPU experts\): ready\b/ : /\bready\b/i);
  for (const [method, path] of [
    ["GET", "/ondemand/ready"], ["POST", countRoute], ["POST", chatRoute], ["POST", "/v1/completions"],
    ["POST", "/v1/messages"], ["POST", "/shutdown"], ["POST", "/reset"], ["POST", "/"],
    ...(strata ? [["GET", "/v1/models"], ["POST", "/v1/responses"], ["POST", "/api/chat"], ["POST", "/api/generate"],
      ["POST", "/stop"], ["POST", "/api/stop"], ["POST", "/api/reset"]] : []),
  ]) {
    const r = await publicRequest(path, { method, body: method === "POST" ? body : undefined });
    await r.body?.cancel();
    assert.equal(r.status, 404, `Public ${method} ${path} must not be served`);
  }
}
async function checkOverflow(body, context, input, reserve = 0) {
  const budget = context - input - reserve;
  assert.ok(budget > 0);
  const boundary = { ...body, max_tokens: budget };
  if (reserve) assert.equal(await count(boundary), input, "Exact context boundary changed the token count");
  const overflow = { ...body, max_tokens: budget + 1 };
  for (const path of [countRoute, chatRoute]) {
    const r = await privateRequest(path, overflow);
    assert.equal(r.status, 400, `${path} accepted a request exceeding context by one token`);
    assert.equal((await r.json()).error?.code, "context_length_exceeded");
  }
  return boundary;
}
async function checkStrata(ready, body) {
  const first = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
  assert.equal(basename(model), first);
  const second = await realpath(join(dirname(model), first.replace("-00001-", "-00002-")));
  const artifact = flag => realpath(nativeArgs[nativeArgs.indexOf(flag) + 1]);
  const [pack, profile, mtp] = await Promise.all(["--pack", "--expert-profile", "--mtp"].map(artifact));
  const source = "6e38f588a646c0ee6948a74afbe670eb75896106";
  const engineSha = "ce8b7e2dde79f27ab5cca73db849da63fc601016eebe49afeb6ef8aec73b2504";
  const expected = {
    protocol: 1, source, engine_version: "0.1.64", engine_sha256: engineSha, placement: "hybrid",
    model_path: model, shards: [model, second], pack_path: pack, profile_path: profile, mtp_path: mtp,
    tokenizer_path: await realpath(join(pack, "tokenizer")), model_id: first, engine_pid: engine,
    context: 131072, slots: 1, experts: 24576,
  };
  assert.deepEqual(Object.fromEntries(Object.keys(expected).map(key => [key, ready[key]])), expected);
  assert.match(ready.device, /^[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i);
  device = ready.device;
  const minima = { pool_workers: 1, expert_slots: 1, warmup_tokens: 2, warmup_hits: 1, warmup_lookups: 1, warmup_offloaded: 0 };
  for (const [field, min] of Object.entries(minima)) {
    assert.ok(Number.isSafeInteger(ready[field]) && ready[field] >= min,
      `Invalid Strata readiness ${field}: ${ready[field]}`);
  }
  assert.ok(ready.expert_slots < ready.experts, "Expected partial GPU expert residency with a native CPU pool");
  assert.ok(ready.warmup_hits < ready.warmup_lookups, "Native warmup did not demonstrate a CPU miss as well as a CUDA hit");
  const nativeEnv = new Set((await procText(engine, "environ")).split("\0"));
  assert.ok(nativeEnv.has("STRATA_ROUTE_TAIL_SKIP=0"), "Inherited setting dropped routed experts");
  assert.ok(nativeEnv.has(`CUDA_DEVICE_ORDER=${env.CUDA_DEVICE_ORDER ?? "PCI_BUS_ID"}`));
  assert.ok(nativeEnv.has(`CUDA_VISIBLE_DEVICES=${env.CUDA_VISIBLE_DEVICES ?? "0"}`));

  const hasher = new Bun.CryptoHasher("sha256");
  for await (const chunk of Bun.file(`/proc/${engine}/exe`).stream()) hasher.update(chunk);
  assert.equal(hasher.digest("hex"), engineSha, "Kernel's running native executable did not match the pinned binary");
  const { dev, ino } = await stat(model, { bigint: true });
  // Linux's dev_t encodes a split major/minor; /proc maps prints them separately in hex.
  const major = ((dev >> 8n) & 0xfffn) | ((dev >> 32n) & 0xfffff000n);
  const minor = (dev & 0xffn) | ((dev >> 12n) & 0xffffff00n);
  const map = (await procText(engine, "maps")).split("\n").find(line => {
    const row = /^\S+\s+r\S+\s+\S+\s+([\da-f]+):([\da-f]+)\s+(\d+)(?:\s|$)/i.exec(line);
    return row && BigInt(row[3]) === ino && BigInt(`0x${row[1]}`) === major && BigInt(`0x${row[2]}`) === minor;
  });
  assert.ok(map, `Native PID ${engine} does not map the canonical first shard's device and inode: ${model}`);

  const [bridgeArgv, engineArgv, pipe] = await Promise.all([argvOf(bridge), argvOf(engine), liveFile(`/proc/${owner}/fd/0`)]);
  assert.deepEqual(bridgeArgv.slice(1, 4), ["-I", "-B", "-c"]);
  assert.deepEqual(bridgeArgv.slice(5), [terminal, model, socket, String(port), ...nativeArgs]);
  const channel = /^(pipe|socket):\[(\d+)\]$/.exec(pipe ?? "");
  assert.ok(channel, "Lease stdin is neither a pipe nor a Unix socketpair");
  let writer = pipe;
  if (channel[1] === "socket") {
    // Bun can implement stdin:"pipe" with a socketpair. Its two endpoints have distinct inodes.
    const sockets = Bun.spawnSync(["ss", "-xanH"], { env, timeout: 3000 });
    assert.equal(sockets.exitCode, 0, sockets.stderr.toString());
    const peers = sockets.stdout.toString().split("\n").map(line => line.trim().split(/\s+/))
      .filter(row => row[0] === "u_str" && row[1] === "ESTAB" && row[4] === "*" && row[5] === channel[2] && row[6] === "*");
    assert.equal(peers.length, 1, "Cannot identify the connected Unix peer of lease stdin");
    assert.match(peers[0][7], /^[1-9]\d*$/);
    writer = `socket:[${peers[0][7]}]`;
  }
  async function accessMode(pid, fd) {
    const info = await procText(pid, `fdinfo/${fd}`);
    const flags = /^flags:\s+([0-7]+)/m.exec(info);
    assert.ok(flags, `Cannot inspect access mode for PID ${pid} fd ${fd}`);
    return (Number.parseInt(flags[1], 8) & 3);
  }
  assert.notEqual(await accessMode(owner, 0), 1, "Lease stdin must be readable");
  const fds = await readdir(`/proc/${child.pid}/fd`);
  const writers = await Promise.all(fds.map(async fd => {
    return await liveFile(`/proc/${child.pid}/fd/${fd}`) === writer && await accessMode(child.pid, fd) !== 0;
  }));
  assert.ok(writers.includes(true), "OMP must hold the write end of the exact lease pipe");
  const unownedPipe = await Promise.all(tree.map(async pid => {
    const fds = await readdir(`/proc/${pid}/fd`);
    return (await Promise.all(fds.map(fd => liveFile(`/proc/${pid}/fd/${fd}`)))).some(handle => handle === pipe || handle === writer);
  }));
  assert.ok(!unownedPipe.includes(true), "An engine descendant inherited the OMP lease pipe");

  assert.equal(await realpath(engineArgv[0]), nativeExe);
  const nativeOptions = new Map();
  for (let i = 1; i < engineArgv.length; ++i) {
    const flag = engineArgv[i];
    assert.ok(flag.startsWith("--") && !nativeOptions.has(flag), `Unexpected native argument: ${flag}`);
    nativeOptions.set(flag, engineArgv[i + 1]?.startsWith("--") ? undefined : engineArgv[++i]);
  }
  const nativeInputs = [
    ["--pack", pack, ["dense.bin", "native_experts.txt", "conversions.json", "tokenizer/tokenizer.json"]],
    ["--mtp", mtp, ["dense.bin", "experts.bin", "draft_vocab.bin"]],
    ["--expert-profile", profile], ["--native", model], ["--ple-gguf", model],
  ];
  async function sameFile(actual, expected) {
    const [a, b] = await Promise.all([stat(actual, { bigint: true }), stat(expected, { bigint: true })]);
    assert.ok(a.dev === b.dev && a.ino === b.ino, `Native input ${actual} is not the original inode of ${expected}`);
  }
  for (const [flag, path, members] of nativeInputs) {
    const staged = nativeOptions.get(flag);
    assert.ok(staged?.startsWith(`${workspace}/`), `Native ${flag} was not staged in the lease workspace`);
    if (members) await Promise.all(members.map(member => sameFile(join(staged, member), join(path, member))));
    else await sameFile(staged, path);
    nativeOptions.delete(flag);
  }
  await sameFile(join(dirname(engineArgv[engineArgv.indexOf("--native") + 1]), basename(second)), second);
  assert.deepEqual(nativeOptions, new Map([
    ["--serve", undefined], ["--max-context", "131072"], ["--expert-cache", "auto"], ["--prefill", "auto"], ["--spec", "4"],
    ["--kv", "int8"], ["--kv-resident", "32768"], ["--spec-min-p", "0.5"], ["--adapt-every", "1"], ["--adapt-swaps", "160"],
    ["--adapt-decay", "0.97"], ["--pcie-frac", "0.36"], ["--prompt-cache-spread", undefined], ["--conversation-spill-mib", "0"],
  ]));
  console.log(`Owned PIDs: OMP ${child.pid}, lease ${owner}, bridge ${bridge}, native ${engine}; native map: ${map}`);
  console.log(`Strata ${ready.engine_version}: hybrid ${ready.expert_slots}/${ready.experts} GPU expert slots at ${device}, `
    + `${ready.pool_workers} CPU workers, native warmup ${ready.warmup_tokens} tokens and ${ready.warmup_hits}/${ready.warmup_lookups} GPU cache hits.`);
  await checkPublic(body);
}

async function checkDisconnect(boundary, next, nextCount) {
  const controller = new AbortController();
  const r = await privateRequest(chatRoute, boundary, controller.signal);
  assert.equal(r.status, 200, `Decode refused the exact 8-position boundary: ${r.status} ${r.ok ? "" : await r.text()}`);
  assert.match(r.headers.get("content-type"), /text\/event-stream/);
  const reader = r.body.getReader(), decoder = new TextDecoder();
  let pending = "", decoding = false;
  try {
    while (!decoding) {
      const { value, done } = await reader.read();
      assert.ok(!done, "SSE ended before a native token could be cancelled");
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6).trimEnd();
        assert.notEqual(data, "[DONE]", "Native decode finished before disconnect");
        const frame = JSON.parse(data);
        assert.ok(!frame.error, JSON.stringify(frame.error));
        for (const choice of frame.choices) {
          assert.equal(choice.finish_reason ?? null, null, "Native decode finished before disconnect");
          decoding ||= Boolean(choice.delta.content || choice.delta.reasoning_content);
        }
      }
    }
    await reader.cancel();
  } finally {
    controller.abort();
    reader.releaseLock();
  }
  await checkUsage(next, nextCount);
  const receipt = await privateRequest("/ondemand/ready");
  assert.equal(receipt.status, 200);
  assert.equal((await receipt.json()).engine_pid, engine, "The same native process must serve again after disconnect");
  assert.equal(await parentOf(engine), bridge);
  console.log(`Disconnected during native decode at the 8-position boundary; native PID ${engine} served another prompt.`);
}

async function checkStrataReap(started, orphan = false) {
  const { dlopen } = orphan ? await import("bun:ffi") : {};
  const libc = dlopen?.("libc.so.6", { waitpid: { args: ["i32", "ptr", "i32"], returns: "i32" } });
  const status = orphan ? new Int32Array(1) : null;
  let treeAt, receiptAt, receipt;
  try {
    for (;;) {
      if (orphan && adoptedStatus === undefined && child.signalCode === "SIGKILL") {
        // PID 1 can reap the orphaned lease, but must never reap its native children to make this pass.
        const pid = libc.symbols.waitpid(owner, status, 1);
        assert.ok(pid >= 0, `waitpid could not observe the adopted lease PID ${owner}`);
        if (pid === owner) {
          adoptedStatus = status[0];
          assert.ok([21 << 8, 22 << 8].includes(adoptedStatus),
            `Adopted lease PID ${owner} did not report successful cleanup (wait status ${adoptedStatus})`);
          receipt = `lease exit ${adoptedStatus >> 8}`;
          receiptAt = performance.now();
        }
      } else if (!orphan && receiptAt === undefined) {
        const record = timedRecords.find(event => event.event === "shutdown");
        if (record) {
          const outcomes = killEngine ? ["stopped", "force-killed", "already-exited"] : ["stopped", "force-killed"];
          assert.ok(record.scope === "owned-tree" && outcomes.includes(record.outcome), JSON.stringify(record));
          receipt = `OMP ${record.outcome}`;
          receiptAt = record.at;
        }
      }
      if (treeAt === undefined && !(await Promise.all(tree.map(procState))).some(Boolean)) treeAt = performance.now();
      const now = performance.now();
      assert.ok((treeAt ?? now) <= started + reapMs, "Strata engine tree did not reap within the 10 s total bound");
      assert.ok((receiptAt ?? now) <= started + receiptMs, "Strata lease did not report success within the 11.2 s observer bound");
      if (treeAt !== undefined && receiptAt !== undefined && !await procState(owner)) {
        assert.equal(await ifPresent(() => stat(socket)), undefined, "Successful Strata receipt left the private socket");
        assert.equal(await ifPresent(() => stat(workspace)), undefined, "Successful Strata receipt left the workspace");
        assert.ok(performance.now() <= started + receiptMs, "Strata lease was not reaped within the observer bound");
        verifiedLease = true;
        if (!orphan) await noteOtherChildren(false);
        console.log(`Native tree reaped by ${Math.round(treeAt - started)} ms; ${receipt} by ${Math.round(receiptAt - started)} ms.`);
        return;
      }
      assert.ok(now <= started + receiptMs, `Strata lease PID ${owner} was not reaped`);
      await Bun.sleep(25);
    }
  } finally { libc?.close(); }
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
  if (strata) {
    assert.equal(registered.contextWindow, 131072);
    assert.match(registered.name, /\(CUDA \+ CPU experts\)$/);
  }
  await Bun.write(join(work, "proof.txt"), marker);
  before = memory();
  const prompt = "Call read on proof.txt. Return only the marker from that file.";
  child = Bun.spawn([...flags, "--extension", join(import.meta.dir, "fixtures/counted-read-gate.js"), "--no-context-files", "--no-title",
    "--no-prewalk", "--no-session", "--no-skills", "--no-rules", "--no-lsp", "--tools", "read", "--thinking", "off", "--max-time", "230",
    "--mode", cancel ? "rpc" : "json", "--model", `ondemand/${id}`, "--system-prompt", "Use the read tool to answer file questions. Report only what you read.",
    ...(cancel ? [] : ["-p", prompt])], { env, cwd: work, stdin: cancel ? "pipe" : "ignore", stdout: "pipe", stderr: "pipe", timeout: 240000 });
  const stdout = cancel ? capture(child.stdout, line => {
    const frame = JSON.parse(line);
    if (frame.type === "response") rpcReplies.set(frame.id, frame);
  }) : child.stdout.text();
  const stderr = strata ? capture(child.stderr, line => {
    if (isDiagnostic(line)) timedRecords.push({ ...JSON.parse(line), at: performance.now() });
  }) : child.stderr.text();
  finished = Promise.all([stdout, stderr, child.exited]);
  if (cancel) await rpc("prompt", { id: "strata-prompt", message: prompt });
  const reading = Bun.file(join(root, "reading"));
  const readId = await until("native read tool, following verified CUDA startup", async () => {
    const gate = await ifPresent(() => reading.text());
    if (gate) return gate;
    if (child.exitCode != null || child.signalCode) { const [out, err] = await finished; throw new Error(`${err.slice(-3500)}\n${out.slice(-4000)}`); }
  }, 210000);
  if (bridgeEngine) {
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
  if (bridgeEngine) {
    bridge = await parentOf(engine);
    assert.equal(await liveFile(`/proc/${bridge}/exe`), exe);
    assert.equal((await argvOf(bridge))[0], p.executable, "Bridge was not launched through the configured venv");
  }
  owner = await parentOf(bridge ?? engine);
  assert.equal(await parentOf(owner), child.pid);
  assert.equal(await liveFile(`/proc/${owner}/exe`), await realpath(Bun.which("python3")));
  assert.deepEqual((await argvOf(owner)).slice(1, 4), ["-I", "-S", "-c"], "Expected the foreground Linux lease");
  tree = await descendants(owner);
  if (strata) await noteOtherChildren(true);
  workspace = await readlink(`/proc/${engine}/cwd`);
  assert.ok(workspace.startsWith(`${tmp}/agent-ondemand-`));
  if (bridgeEngine) assert.equal(await readlink(`/proc/${bridge}/cwd`), workspace);
  socket = join(workspace, "engine.sock");
  assert.ok((await stat(socket)).isSocket(), `${socket} is not a Unix socket`);
  const receipt = await privateRequest("/ondemand/ready");
  assert.equal(receipt.status, 200);
  const ready = await receipt.json();
  assert.equal(ready.model_path, model);
  assert.equal(ready.context, registered.contextWindow);
  if (!strata) assert.equal(ready.warmup_tokens, 1);
  const body = { model: ready.model_id, messages: [{ role: "user", content: strata ? "Read proof.txt if possible. Otherwise, say yes." : "Say yes." }],
    max_tokens: 1, stream: true };
  if (bridgeEngine) body.stream_options = { include_usage: true };
  if (strata) body.chat_template_kwargs = { enable_thinking: false };
  if (strata) await checkStrata(ready, body);
  else if (maya) await checkMaya(ready, body);
  else {
    assert.equal(ready.architecture, "qwen35");
    const foreign = await publicRequest("/ondemand/ready");
    assert.equal(foreign.status, 404);
    await foreign.body?.cancel();
  }
  loaded = memory();
  assert.ok(selectedMemory(loaded) > selectedMemory(before) + 100, "Expected CUDA VRAM growth on load");
  assert.equal(await free(), false);
  const withSchema = { ...body, tools: [{ type: "function", function: { name: "read", description: "Read a file",
    parameters: { type: "object", properties: { path: { type: "string" } }, ...(strata && { required: ["path"] }) } } }] };
  const withHistory = { ...withSchema, messages: [...body.messages,
    { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "read", arguments: '{"path":"a"}' } }] },
    { role: "tool", tool_call_id: "c", content: "local tool result" }] };
  const plain = await count(body), schemaCount = await count(withSchema), toolCount = await count(withHistory);
  assert.ok(schemaCount > plain && toolCount > schemaCount, `Native counts did not include tool schema and history: ${plain}/${schemaCount}/${toolCount}`);
  if (bridgeEngine) {
    await checkUsage(body, plain);
    await checkUsage(withSchema, schemaCount);
  }
  if (maya) await checkOverflow(withHistory, ready.context, toolCount);
  await checkUsage(withHistory, toolCount);
  let forcedCount;
  if (strata) {
    const forced = { ...withSchema, max_tokens: 64, tool_choice: { type: "function", function: { name: "read" } } };
    forcedCount = await count(forced);
    assert.ok(forcedCount > schemaCount, "Native count missed the forced-tool prefix");
    const frames = await checkUsage(forced, forcedCount);
    const choices = frames.flatMap(frame => frame.choices);
    assert.ok(choices.some(choice => choice.finish_reason === "tool_calls"), "Forced tool did not finish as a tool call");
    const deltas = choices.flatMap(choice => choice.delta.tool_calls ?? []);
    const calls = deltas.filter(delta => delta.id);
    assert.equal(calls.length, 1, "Expected one forced tool call ID");
    assert.equal(calls[0].function.name, "read");
    assert.equal(resolve(work, JSON.parse(deltas.map(delta => delta.function.arguments ?? "").join("")).path), join(work, "proof.txt"));

    const long = cancel ? { ...body, messages: [{ role: "user", content: "Print every integer from 1 to 2000, separated by commas. Do not stop early." }] }
      : withHistory;
    const boundary = await checkOverflow(long, ready.context, cancel ? await count(long) : toolCount, 8);
    if (cancel) {
      const next = { ...body, messages: [{ role: "user", content: "Say blue." }] };
      await checkDisconnect(boundary, next, await count(next));
    }
  }
  if (strata) await noteOtherChildren(true);
  if (cancel) {
    assert.equal(rpcReplies.get("strata-prompt")?.success, true, "OMP did not accept the RPC prompt");
    const started = performance.now();
    await rpc("abort", { id: "strata-abort" });
    await checkStrataReap(started);
    assert.ok(child.exitCode == null && !child.signalCode, "OMP must remain alive after the cancelled turn's lease exits");
    await Bun.write(join(root, "release"), "ok");
    const reply = await until("OMP RPC abort response", () => rpcReplies.get("strata-abort"), 10000);
    assert.equal(reply.command, "abort");
    assert.equal(reply.success, true, JSON.stringify(reply));
    child.stdin.end();
  } else if (killParent) {
    const started = performance.now();
    child.kill("SIGKILL");
    if (strata) await checkStrataReap(started, true);
  } else {
    if (killEngine) {
      const started = performance.now();
      process.kill(engine, "SIGKILL");
      if (strata) await checkStrataReap(started);
      else await until("native process stopped following SIGKILL", async () => !await liveFile(`/proc/${engine}/exe`), 5000);
      assert.ok(child.exitCode == null && !child.signalCode, "OMP must survive the native engine crash until the gate is released");
    }
    await Bun.write(join(root, "release"), "ok");
    if (strata && !killEngine) {
      const lastInference = await until("second OMP inference finished", () => timedRecords.filter(e => e.event === "inference-end")[1], 60000);
      assert.equal(lastInference.outcome, "completed", JSON.stringify(lastInference));
      await checkStrataReap(lastInference.at);
    }
  }
  const [out, err, status] = await finished;
  const records = decodeRecords(err);
  assert.ok(records.some(e => e.event === "ready" && e.verifiedModel === basename(model)));
  const messages = killParent ? [] : out.trim().split("\n").map(l => JSON.parse(l)).filter(e => e.type === "message_end").map(e => e.message);
  if (bridgeEngine) {
    assert.equal(records.filter(e => e.event === "starting").length, 1, "Expected exactly one engine launch");
    assert.equal(records.filter(e => e.event === "ready").length, 1, "Expected exactly one verified engine");
    const assistants = messages.filter(m => m.role === "assistant");
    assert.ok(assistants.every(m => m.provider === "ondemand" && m.model === id), `Unexpected provider or model in ${kind} turn`);
  }
  if (killParent) assert.equal(child.signalCode, "SIGKILL");
  else if (cancel) {
    assert.equal(status, 0, err);
    assert.equal(records.filter(e => e.event === "inference-end").length, 1, "A cancelled tool wait must not start follow-up inference");
    assert.ok(!messages.some(m => m.role === "assistant" && m.stopReason === "stop"), "OMP returned a normal answer after abort");
  } else {
    if (!killEngine) assert.equal(status, 0, err);
    assert.ok(messages.some(m => m.role === "toolResult" && m.toolName === "read" && (!bridgeEngine || m.toolCallId === readId)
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
  const outcome = cancel ? "OMP RPC abort during tool wait" : killParent ? "parent SIGKILL"
    : killEngine ? "native SIGKILL failed the turn without restart or fallback" : "native read and final marker delivered";
  const counts = `${plain}/${schemaCount}/${toolCount}${strata ? `/${forcedCount}` : ""}`;
  summary = `${version} ondemand/${id}: ${basename(model)}; ${ready.device}, ${ready.context} context; counts ${counts}, streamed usage ${toolCount}+1; ${outcome}.`;
} catch (error) {
  // Preserve the primary evidence if a later, independent cleanup check also fails.
  console.error(error.message);
  throw error;
} finally {
  if (child && child.exitCode == null && !child.signalCode) {
    child.kill("SIGTERM");
    if (strata) await Bun.write(join(root, "release"), "cleanup");
  }
  try {
    if (finished) await finished;
    if (child) {
      let adoptedLease = adoptedStatus !== undefined, cleanupProblem;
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
          const survivor = bridgeEngine
            ? pid !== process.pid && await procState(pid)
            : await liveFile(`/proc/${pid}/exe`) === nativeExe;
          if (survivor) {
            const known = outsideLease.get(pid);
            if (strata && verifiedLease && survivor.state === "Z" && survivor.parent === process.pid && known?.start === survivor.start) {
              const { dlopen } = await import("bun:ffi");
              const libc = dlopen("libc.so.6", { waitpid: { args: ["i32", "ptr", "i32"], returns: "i32" } });
              let reaped;
              try { reaped = libc.symbols.waitpid(pid, null, 1); } finally { libc.close(); }
              if (reaped === 0) {
                cleanupProblem = `detached OMP broker ${pid} is exiting but is not yet waitable`;
                return false;
              }
              assert.equal(reaped, pid);
              console.log(`Namespace init reaped ${survivor.name} PID ${pid}, previously observed outside the lease with parent ${known.parent}.`);
              continue;
            }
            cleanupProblem = bridgeEngine ? `unexpected remaining PID ${pid} (${survivor.name}, ${survivor.state}, parent ${survivor.parent})`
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
