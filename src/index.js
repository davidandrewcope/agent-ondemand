import { createAssistantMessageEventStream } from "@oh-my-pi/pi-ai";
import { streamOpenAICompletions } from "@oh-my-pi/pi-ai/providers/openai-completions";
import { postmortem } from "@oh-my-pi/pi-utils";
import { loadConfig } from "./config.js";
import { bindProvider } from "./provider.js";

export default async function agentOnDemand(pi) {
  const presets = await loadConfig(pi.pi.getAgentDir());
  if (presets.size !== 0) await bindProvider(pi, presets, {
    createAssistantMessageEventStream, streamOpenAICompletions,
    onProcessExit: close => postmortem.register("agent-ondemand", close, { exitOnly: true }),
  });
}
