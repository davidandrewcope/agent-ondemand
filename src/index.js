import { bindProvider } from "./provider.js";

async function loadHelpers() {
  const [ai, transport, utils] = await Promise.all([
    import("@oh-my-pi/pi-ai"),
    import("@oh-my-pi/pi-ai/providers/openai-completions"),
    import("@oh-my-pi/pi-utils"),
  ]);
  return { createAssistantMessageEventStream: ai.createAssistantMessageEventStream,
    streamOpenAICompletions: transport.streamOpenAICompletions, registerCleanup: utils.postmortem?.register };
}

export default async function agentOnDemand(pi) {
  const reason = await bindProvider(pi, loadHelpers);
  if (reason) console.error(reason);
}
