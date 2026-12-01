import { createServer } from "node:net";
import { join } from "node:path";
import { writeFileSync } from "node:fs";

if (process.argv[2] === "--listener") {
  // No inherited log descriptors: exit or EOF of the leader alone proves nothing about this listener.
  process.on("SIGTERM", () => {});
  createServer(socket => socket.end()).listen(Number(process.argv[3]), "127.0.0.1", () => console.log("listening"));
} else {
  const [socket, stateDir, model, mode, port] = process.argv.slice(2);
  const phase = mode.slice("lifecycle:".length);
  const listener = Bun.spawn([process.execPath, import.meta.path, "--listener", port], {
    stdin: "ignore", stdout: "pipe", stderr: "ignore", detached: phase === "escaped",
  });
  const reader = listener.stdout.getReader();
  if ((await reader.read()).done) throw new Error("listener failed to start");
  reader.releaseLock();
  const mark = name => writeFileSync(join(stateDir, name), "");
  Bun.serve({ unix: socket, async fetch(req) {
    const path = new URL(req.url).pathname;
    if (path === "/health") return new Response(null, { status: phase === "startup" ? 503 : 200 });
    if (path === "/model") return Response.json({ model, device: "GPU" });
    if (path !== "/v1/chat/completions") return new Response(null, { status: 404 });
    mark("inference");
    if (phase === "inference") return new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(": waiting\n\n")); } }), { headers: { "content-type": "text/event-stream" } });
    const body = await req.json();
    const tool = phase === "tool" && !body.messages.some(m => m.role === "tool");
    const delta = tool ? { tool_calls: [{ index: 0, id: "wait-1", type: "function", function: { name: "fixture_wait", arguments: "{}" } }] } : { content: "FIXTURE_COMPLETE" };
    const frame = (delta, finish_reason) => `data: ${JSON.stringify({ id: "fixture", object: "chat.completion.chunk", model, choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
    while (!await Bun.file(join(stateDir, "go")).exists()) await Bun.sleep(10);
    return new Response(frame({ role: "assistant", ...delta }, null) + frame({}, tool ? "tool_calls" : "stop") + "data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } });
  } });
  writeFileSync(join(stateDir, "owned.json"), JSON.stringify({ owner: process.ppid, engine: process.pid, descendant: listener.pid, socket }));
}
