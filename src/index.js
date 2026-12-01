import { createAssistantMessageEventStream } from "@oh-my-pi/pi-ai";
import { streamOpenAICompletions } from "@oh-my-pi/pi-ai/providers/openai-completions";
import { loadConfig } from "./config.js";
import { bindProvider } from "./provider.js";

export default async function agentOnDemand(pi) {
  const presets = await loadConfig(pi.pi.getAgentDir());
  if (presets.size !== 0) await bindProvider(pi, presets, { createAssistantMessageEventStream, streamOpenAICompletions });
}
