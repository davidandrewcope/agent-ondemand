// These engines count a serialized OpenAI chat request before streaming that same payload.
export async function complete({ request, metadata, body, signal, modelId }) {
  const { max_completion_tokens, ...params } = body;
  const maxTokens = Math.min(max_completion_tokens ?? params.max_tokens ?? metadata.maxTokens, metadata.maxTokens);
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) throw new Error("Invalid local output token budget.");
  const payload = JSON.stringify({
    ...params, model: modelId, max_tokens: maxTokens, stream: true, stream_options: { include_usage: true },
  });
  const init = { method: "POST", signal, headers: { "content-type": "application/json" }, body: payload };
  const count = await request("/v1/chat/completions/input_tokens", init);
  if (!count.ok) {
    await count.body?.cancel();
    throw new Error(`Could not count local prompt tokens (HTTP ${count.status}).`);
  }
  const { input_tokens: inputTokens } = await count.json();
  if (!Number.isSafeInteger(inputTokens) || inputTokens < 0) throw new Error("The local engine did not report a valid prompt token count.");
  if (inputTokens + maxTokens > metadata.contextWindow) {
    throw new Error(`Local context is ${metadata.contextWindow} tokens; this request needs ${inputTokens} input plus ${maxTokens} output tokens.`);
  }
  return request("/v1/chat/completions", init);
}
