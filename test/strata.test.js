import { expect, test } from "bun:test";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import * as strata from "../src/engines/strata.js";

const linux = test.skipIf(process.platform !== "linux" || process.arch !== "x64");
const first = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", second = first.replace("00001-of", "00002-of");
function swift(root) {
  return { engine: "strata", executable: join(root, "terminal/.venv/bin/python"), model: join(root, first), port: 8080, maxTokens: 1024,
    args: ["--pack", join(root, "model pack"), "--expert-profile", join(root, "profile.bin"), "--mtp", join(root, "draft"),
      "--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768",
      "--spec-min-p", "0.5", "--adapt-every", "1", "--adapt-swaps", "160", "--adapt-decay", "0.97", "--pcie-frac", "0.36", "--prompt-cache-spread"] };
}

linux("Swift's catalog describes the intentional CPU/GPU split before touching a model or executable", () => {
  expect(strata.describe(swift("/not-installed"))).toMatchObject({ placement: "hybrid", contextWindow: 131072 });
});

test.each([p => ({ ...p, model: p.model.replace(first, second) }), p => ({ ...p, executable: "/bin/sh" }),
  p => ({ ...p, args: p.args.filter(a => a !== "--prompt-cache-spread") }), p => ({ ...p, args: [...p.args, "--pcie-frac", "1"] }),
  p => ({ ...p, args: [...p.args, "--native", "/other.gguf"] }), p => ({ ...p, args: [...p.args, "--no-pool"] }),
  p => ({ ...p, args: [...p.args, "--conversation-spill-dir", "/outside"] }), p => ({ ...p, args: p.args.map(a => a === "131072" ? "524288" : a) })])(
  "an unqualified Swift variant cannot launch", async change => {
    const preset = change(swift("/not-installed"));
    expect(strata.describe(preset).unavailableReason).toContain("Strata");
    await expect(strata.prepare(preset, { workspace: "/unused" })).rejects.toThrow("refusing launch");
  });

linux("Swift readiness requires the pinned native work and all configured artifacts on its own socket", async () => {
  const root = await mkdtemp(join(tmpdir(), "aod-swift-")), preset = swift(root), metadata = strata.describe(preset);
  const socket = join(root, "engine.sock"), tokenizer = join(metadata.pack, "tokenizer");
  let unix, tcpHits = 0;
  const tcp = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch() { tcpHits++; return new Response("not ours"); } });
  try {
    await Promise.all([mkdir(tokenizer, { recursive: true }), mkdir(metadata.mtp), writeFile(metadata.profile, "profile"),
      writeFile(preset.model, "one"), writeFile(join(root, second), "two")]);
    const plan = await strata.prepare({ ...preset, port: tcp.port }, { workspace: root, metadata });
    expect(plan.args.slice(4)).toEqual([join(root, "terminal"), preset.model, socket, String(tcp.port), ...preset.args]);
    const receipt = { protocol: 1, source: "6e38f588a646c0ee6948a74afbe670eb75896106", engine_version: "0.1.64",
      engine_sha256: "ce8b7e2dde79f27ab5cca73db849da63fc601016eebe49afeb6ef8aec73b2504", placement: "hybrid", model_path: preset.model,
      shards: [preset.model, join(root, second)], model_id: first, pack_path: metadata.pack, tokenizer_path: tokenizer,
      profile_path: metadata.profile, mtp_path: metadata.mtp, device: "0000:41:00.0", slots: 1, engine_pid: 44,
      context: 131072, experts: 24576, expert_slots: 8655, pool_workers: 15, warmup_tokens: 3, warmup_hits: 6820, warmup_lookups: 9868, warmup_offloaded: 1172 };
    const probe = () => strata.probe({ request: plan.request, preset, metadata });
    expect(await probe()).toEqual({ ready: false, retry: true });
    let current = receipt;
    unix = Bun.serve({ unix: socket, fetch(req) { return new URL(req.url).pathname === "/redirect" ? Response.redirect(tcp.url) : Response.json(current); } });
    expect(await probe()).toEqual({ ready: true, model: first, modelId: first });
    for (const diff of [{ source: "other" }, { engine_sha256: "other" }, { engine_version: "0.2.18" }, { model_path: "/another/first.gguf" },
      { shards: [preset.model] }, { shards: [preset.model, "/another/second.gguf"] }, { pack_path: "/other-pack" }, { profile_path: null },
      { tokenizer_path: "/other-tokenizer" }, { mtp_path: null }, { context: 32768 }, { slots: 2 }, { expert_slots: 0 }, { experts: 0 },
      { warmup_tokens: 0 }, { warmup_hits: 0 }, { warmup_lookups: 1 }, { warmup_offloaded: -1 }, { placement: "cpu" }, { pool_workers: 0 }, { device: "cpu" }]) {
      current = { ...receipt, ...diff };
      expect(await probe()).toMatchObject({ ready: false, reason: expect.any(String) });
    }
    await expect(plan.request("/redirect")).rejects.toThrow();
    expect(tcpHits).toBe(0);
  } finally { unix?.stop(true); tcp.stop(true); await rm(root, { recursive: true, force: true }); }
});

linux("slow reaping can succeed for Strata, but escalation is prompt and a missed deadline still fails", () => {
  const proc = Bun.spawnSync(["python3", "-IBS", join(import.meta.dir, "fixtures/lease-clock.py"), join(dirname(import.meta.dir), "src/linux-lease.py")]);
  expect(proc.exitCode, proc.stderr.toString()).toBe(0);
  const [short, hybrid, stuck] = JSON.parse(proc.stdout.toString());
  expect(short.outcome).toBe("timeout"); expect(short.elapsed).toBeCloseTo(2.8, 1);
  expect(hybrid.outcome).toBe("reaped after SIGKILL"); expect(hybrid.elapsed).toBeCloseTo(7.5, 1);
  expect(stuck.outcome).toBe("timeout"); expect(stuck.elapsed).toBeCloseTo(10, 1);
  for (const r of [short, hybrid, stuck]) { expect(r.term).toBe(0); expect(r.kill).toBeCloseTo(0.8, 1); }
});
