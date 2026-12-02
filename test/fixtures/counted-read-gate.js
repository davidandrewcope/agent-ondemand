// Pause a real read while the observer compares that owned engine's exact
// prompt count with its streamed usage.
export default function readGate(pi) {
  const strata = process.env.AOD_TEST_STRATA === "1";
  const countedRead = strata || process.env.AOD_TEST_MAYA === "1";
  let assistant;
  if (countedRead) pi.on("assistant_message", ({ message }) => { assistant = message; });
  pi.on("tool_call", async event => {
    if (event.toolName !== "read") return;
    const dir = process.env.AOD_TEST_DIR;
    // A killed print-mode parent may never flush its JSON transcript.
    if (countedRead) await Bun.write(`${dir}/assistant`, JSON.stringify(assistant));
    await Bun.write(`${dir}/reading`, countedRead ? event.toolCallId : "1");
    const released = Bun.file(`${dir}/release`);
    const end = performance.now() + (strata ? 90000 : countedRead ? 60000 : 20000);
    while (!await released.exists()) {
      if (performance.now() >= end) throw new Error("Counted-engine observation deadline");
      await Bun.sleep(25);
    }
  });
}
