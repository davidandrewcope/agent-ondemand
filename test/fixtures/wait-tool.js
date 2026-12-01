import { setTimeout as sleep } from "node:timers/promises";

export default function waitTool(pi) {
  pi.registerTool({ name: "fixture_wait", label: "Fixture wait", description: "Hold the test tool until interrupted.",
    parameters: { type: "object", properties: {} },
    async execute(_call, _params, signal) {
      await Bun.write(`${process.env.AOD_TEST_DIR}/tool`, "started");
      const release = Bun.file(`${process.env.AOD_TEST_DIR}/release-tool`);
      while (!await release.exists()) await sleep(50, undefined, { signal });
      return { content: [{ type: "text", text: "finished" }] };
    },
  });
}
