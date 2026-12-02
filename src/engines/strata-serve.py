"""Lease transport for the qualified Strata Swift CPU/GPU engine."""
import contextlib
import http.server
import os
import re
import select
import sys
import threading
from pathlib import Path

STRATA_CHAT_FIELDS = frozenset((
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format",
    "max_tokens", "n", "stream", "stream_options", "reasoning_effort", "chat_template_kwargs",
    "temperature", "top_p", "frequency_penalty", "presence_penalty", "seed", "stop",
))
STRATA_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def strata_function_name(item):
    fn = item.get("function") if isinstance(item, dict) and item.get("type") == "function" else None
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str) or not STRATA_FUNCTION_NAME.fullmatch(name):
        raise ValueError("Tools and tool calls must name a function using 1–64 letters, digits, underscores or hyphens")
    return name


def prepare_strata_chat(svc, upstream, req, cancel):
    if not isinstance(req, dict) or req.keys() - STRATA_CHAT_FIELDS:
        raise ValueError("Expected a supported OpenAI Chat Completions object")
    if req.get("model") != svc.model:
        raise ValueError("Requested model is not the resident Strata model")
    n = req.get("n", 1)
    if type(n) is not int or n != 1 or req.get("stream") is not True:
        raise ValueError("The private endpoint requires one streaming choice")
    budget = req.get("max_tokens")
    if type(budget) is not int or budget < 1:
        raise ValueError("The output token budget must be a positive integer (max_tokens)")

    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else None
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Each message must have a supported role")
        content = msg.get("content")
        if not (isinstance(content, str) or (role == "assistant" and content is None) or (
            isinstance(content, list) and all(isinstance(part, dict) and part.get("type") in ("text", "input_text")
                                              and isinstance(part.get("text"), str) for part in content)
        )):
            raise ValueError("Strata accepts only text message content")
        reasoning = msg.get("reasoning_content")
        if reasoning is not None and (role != "assistant" or not isinstance(reasoning, str)):
            raise ValueError("reasoning_content must be text in an assistant message")
        if role == "tool" and (not isinstance(msg.get("tool_call_id"), str) or not msg["tool_call_id"]):
            raise ValueError("Each tool result must have a tool_call_id")
        calls = msg.get("tool_calls")
        if calls is not None:
            if role != "assistant" or not isinstance(calls, list):
                raise ValueError("tool_calls must be an array in an assistant message")
            for call in calls:
                strata_function_name(call)
                if not isinstance(call.get("id"), str) or not call["id"]:
                    raise ValueError("Each historical tool call must have an id")

    tools = req.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be an array of function declarations")
    names = set()
    for tool in tools or ():
        name = strata_function_name(tool)
        if name in names:
            raise ValueError("Function names in tools must be unique")
        names.add(name)
    choice = req.get("tool_choice")
    kind, name = upstream.tool_choice_of(choice)
    if kind == "unknown" or (kind == "named" and name not in names) or (kind == "required" and not names):
        raise ValueError("tool_choice must be auto, none, required with tools, or name a declared function")
    if "parallel_tool_calls" in req and not isinstance(req["parallel_tool_calls"], bool):
        raise ValueError("parallel_tool_calls must be a boolean")
    options = req.get("stream_options")
    if options is not None and (not isinstance(options, dict) or not isinstance(options.get("include_usage", False), bool)):
        raise ValueError("stream_options must be an object with a boolean include_usage")

    # The converter uses declaration schemas for historical arguments and matches results to the original calls.
    messages, tools, kwargs = upstream.openai_to_messages(req)
    if kind == "none":
        tools = None
    force = svc.force_text(upstream.forced_call(choice, tools))
    response_format = req.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        from serve.structured import jsonschema_modules
        if jsonschema_modules() is None:
            raise ValueError("response_format json_schema requires the local jsonschema package")
    messages, validator = upstream.prepare_format(response_format, messages, with_tools=bool(tools))
    upstream.check_request_sampling(req)
    upstream.stop_strings(req)
    # With thinking off, the forced opening is appended and counted by Service.prepare. Otherwise
    # Service.run inserts it after thinking and debits its tokens from the same completion budget.
    ids, thinking, budget = svc.prepare(messages, tools, kwargs, budget, force=force, req=req, cancel=cancel)
    return ids, thinking, tools, budget, force, validator


@contextlib.contextmanager
def watch_strata_disconnect(connection, cancel):
    done = threading.Event()
    poll = select.poll()
    # Do not read the socket: the request body was read by Handler, and no later bytes are needed.
    poll.register(connection, select.POLLRDHUP | select.POLLHUP | select.POLLERR)

    def watch():
        while not done.is_set():
            if poll.poll(0):
                cancel.set()
                return
            done.wait(0.1)

    worker = threading.Thread(target=watch, name="strata-client-watch", daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


def strata_chunks(svc, upstream, req, prepared, cancel):
    ids, thinking, tools, budget, force, validator = prepared
    include_usage = (req.get("stream_options") or {}).get("include_usage", False)
    try:
        with contextlib.closing(svc.run(ids, thinking, tools, budget, req, cancel, force=force,
                                        declared_only=True)) as events:
            # Give the native formatter the same forced prefix and own the run explicitly: closing
            # an HTTP stream must unwind the native generation, sending STOP and draining its DONE.
            chunks = upstream.openai_chunks(svc, req, ids, thinking, tools, budget, cancel, run=events, force=force)
            if validator is not None:
                chunks = upstream.structured_chunks(chunks, validator)
            with contextlib.closing(chunks):
                for chunk in chunks:
                    if chunk is None:
                        yield None
                        continue
                    chunk.pop("timings", None)
                    chunk.pop("strata_rejected_tool_calls", None)
                    chunk.pop("strata_unread_tool_markup", None)
                    choice = chunk["choices"][0]
                    if choice["finish_reason"] not in (None, "stop", "length", "tool_calls"):
                        raise RuntimeError("Strata returned an invalid finish reason")
                    calls = choice["delta"].get("tool_calls")
                    if req.get("parallel_tool_calls") is False and calls and calls[-1]["index"] != 0:
                        raise RuntimeError("Strata attempted more than one function call")
                    usage = chunk.pop("usage", None)
                    yield chunk
                    if include_usage and usage is not None:
                        yield {**chunk, "choices": [], "usage": usage}
    except Exception as exc:
        # An abort closes the iterators on purpose. Even a failed native drain must not try
        # to yield an error while Python is closing this generator.
        if cancel.is_set():
            return
        if isinstance(exc, upstream.EngineDied):
            yield error_payload("The lease-owned Strata engine stopped during inference; it will not be restarted",
                                "server_error", "engine_unavailable")
        elif isinstance(exc, upstream.StructuredOutputError):
            yield error_payload(exc, "structured_output_failed", "structured_output_failed")
        else:
            print(f"Strata bridge: stream failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            yield error_payload("The Strata engine failed while answering", "server_error")


def bind_strata_chat(private, svc, upstream):
    from jinja2 import TemplateError

    def post(handler):
        try:
            if not svc.engine.alive():
                return handler.error(503, "The lease-owned Strata engine is unavailable", "engine_unavailable")
            try:
                req = handler.body(upstream.BadBody)
            except upstream.BadBody as exc:
                return handler.error(exc.status, exc)
            except (ValueError, RecursionError):
                return handler.error(400, "Invalid JSON body")

            cancel = threading.Event()
            with watch_strata_disconnect(handler.connection, cancel):
                try:
                    prepared = prepare_strata_chat(svc, upstream, req, cancel)
                except upstream.ContextOverflow as exc:
                    room = max(0, exc.context - upstream.CTX_SLACK - exc.prompt)
                    return handler.error(400, f"Input ({exc.prompt} tokens) plus max_tokens ({exc.max_new}) does not fit "
                                             f"the {exc.context}-token context with {upstream.CTX_SLACK} reserved; "
                                             f"at most {room} output tokens fit", "context_length_exceeded")
                except (upstream.EngineDied, upstream.EngineStarting):
                    return handler.error(503, "The lease-owned Strata engine is unavailable", "engine_unavailable")
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, TemplateError) as exc:
                    return handler.error(400, exc)
                if cancel.is_set():
                    return
                if handler.path == COUNT:
                    return handler.reply(200, {"input_tokens": len(prepared[0])})

                handler.sse_start()
                with contextlib.closing(strata_chunks(svc, upstream, req, prepared, cancel)) as chunks:
                    try:
                        for chunk in chunks:
                            if cancel.is_set():
                                return
                            handler.sse(chunk)
                        if not cancel.is_set():
                            handler.sse_done()
                    except (ValueError, RecursionError):
                        handler.sse(error_payload("The Strata engine produced invalid stream data", "server_error"))
                        handler.sse_done()
                    finally:
                        cancel.set()
        except OSError:
            pass  # Client vanished (read, headers, or stream write).

    private.post = post


def strata_main():
    terminal, model, socket_path, port, *args = sys.argv[1:]
    workspace = Path.cwd()
    socket_path = Path(socket_path)
    workspace_stat = workspace.stat()
    if (not socket_path.is_absolute() or socket_path.parent.resolve(strict=True) != workspace
            or socket_path.name != "engine.sock" or workspace_stat.st_uid != os.geteuid()
            or workspace_stat.st_mode & 0o077):
        raise ValueError("Expected engine.sock in the private lease workspace")
    os.umask(0o077)
    engine = None

    def status():
        state = "loading" if engine is None else "ready" if engine.alive() else "unavailable"
        return f"Strata Swift (GPU + CPU experts): {state}\n".encode()

    with http.server.HTTPServer(("127.0.0.1", int(port)), Handler) as public:
        public.status = status
        threading.Thread(target=public.serve_forever, daemon=True).start()
        with open_strata_engine(Path(terminal), Path(model), args, workspace) as (svc, receipt, upstream):
            with PrivateServer(str(socket_path), Handler) as private:
                private.service, private.receipt = svc, receipt
                bind_strata_chat(private, svc, upstream)
                engine = svc.engine
                while engine.alive():
                    private.handle_request()
                raise upstream.EngineDied("The lease-owned Strata engine exited; it will not be restarted")


if __name__ == "__main__":
    try:
        strata_main()
    except Exception as exc:
        print(f"Strata bridge: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
