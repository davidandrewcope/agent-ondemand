// Mark a real read call and pause it while the integration observer compares
// tqserve's exact count with its own streamed usage on the same owned engine.
export default function readGate(pi) {
  pi.on("tool_call", async event => {
    if (event.toolName !== "read") return;
    const dir = process.env.AOD_TEST_DIR;
    await Bun.write(`${dir}/reading`, "1");
    const released = Bun.file(`${dir}/release`), end = performance.now() + 20000;
    while (!await released.exists()) {
      if (performance.now() >= end) throw new Error("tqLLM observation deadline");
      await Bun.sleep(25);
    }
  });
}
