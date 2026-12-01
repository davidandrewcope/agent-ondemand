// Only the parent is scripted. OMP must resolve, launch and run the worker itself.
export function driverResponse(body) {
  const returned = body.messages.some(message => message.role === "tool");
  const delta = returned ? { content: "Native task returned." } : { tool_calls: [{
    index: 0, id: "ondemand_test_task", type: "function",
    function: { name: "task", arguments: JSON.stringify({
      context: "Read a marker from a dedicated local smoke-test workspace.",
      tasks: [{ name: "LocalProof", model: "ondemand/qwen", agent: "scout",
        task: "Call the read tool on proof.txt, then report exactly the marker it contains.",
        solutionSpace: "One file, one known read tool call." }],
    }) },
  }] };
  const chunk = (delta, finish_reason) => `data: ${JSON.stringify({
    id: "fixture", object: "chat.completion.chunk", model: "driver", choices: [{ index: 0, delta, finish_reason }],
  })}\n\n`;
  return new Response(chunk({ role: "assistant", ...delta }, null)
    + chunk({}, returned ? "stop" : "tool_calls") + "data: [DONE]\n\n", {
    headers: { "content-type": "text/event-stream" },
  });
}
