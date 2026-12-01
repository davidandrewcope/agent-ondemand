import { writeFile } from "node:fs/promises";
import { serve } from "bun";

const [socket, stoppedFile, model, mode] = process.argv.slice(2);
let count = 0;

function driverResponse(body) {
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
const server = serve({
  unix: socket,
  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/health") return new Response("ok");
    if (url.pathname === "/model") return Response.json({ model, device: mode === "cpu" ? "CPU" : "GPU" });
    if (url.pathname === "/v1/chat/completions" && request.method === "POST") {
      count++;
      if (mode === "fail") return new Response("fixture failure", { status: 503 });
      const body = await request.json();
      return mode === "driver" ? driverResponse(body) : Response.json(body);
    }
    return new Response("not found", { status: 404 });
  },
});

process.on("SIGTERM", async () => {
  server.stop(true);
  await writeFile(stoppedFile, String(count));
  process.exit(0);
});
