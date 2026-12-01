import { writeFile } from "node:fs/promises";
import { serve } from "bun";
import { driverResponse } from "./task-driver.js";

const [socket, stoppedFile, model, mode] = process.argv.slice(2);
let count = 0;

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
      if (mode === "hold") return new Response(new ReadableStream({
        start(controller) { controller.enqueue(new TextEncoder().encode("stream started\n")); },
      }), { headers: { "content-type": "text/event-stream" } });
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
