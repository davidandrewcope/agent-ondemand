// Add an exact release only after qualifying its executable. These API shapes
// alone cannot attest hook ordering, provider confinement or awaited teardown.
const verifiedVersions = ["19.4.0", "19.4.1"];

function requireFunction(value, name) {
  if (typeof value !== "function") throw new Error(`Missing required OMP API: ${name}.`);
}

export async function loadCompatibleHost(api, loadHelpers) {
  const version = api?.pi?.VERSION;
  if (!verifiedVersions.includes(version)) {
    throw new Error(`Unverified OMP version ${version ?? "(unknown)"}. Verified versions: ${verifiedVersions.join(", ")}.`);
  }
  requireFunction(api.on, "extension.on");
  requireFunction(api.registerProvider, "extension.registerProvider");
  requireFunction(api.pi.getAgentDir, "pi.getAgentDir");
  requireFunction(api.pi.settings?.rawValue, "pi.settings.rawValue");
  const helpers = await loadHelpers();
  requireFunction(helpers?.createAssistantMessageEventStream, "pi-ai.createAssistantMessageEventStream");
  requireFunction(helpers?.streamOpenAICompletions, "pi-ai/providers/openai-completions.streamOpenAICompletions");
  requireFunction(helpers?.registerCleanup, "pi-utils.postmortem.register");
  return helpers;
}
