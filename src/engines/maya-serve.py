"""Lease-owned transport for the pinned Linux Inkling-2-Mini engine."""
import contextlib
import http.server
import json
import math
import os
import re
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import threading
from pathlib import Path

SOURCE = "e819852f822479af783638a467bfdfe2ed6882ec"
VERSION = "1.1.70"
MODEL_NAME = "Inkling-2-Mini"
MODEL_FILE = MODEL_NAME + "-UD-Q4_K_XL.gguf"
CHAT = "/v1/chat/completions"
COUNT = CHAT + "/input_tokens"
READY = "/ondemand/ready"
MAX_BODY = 16 << 20
MAX_HEADER = 16 << 20


def verify_source(root):
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], env=env, text=True).strip()

    if (git("rev-parse", "--show-toplevel", "--verify", "HEAD").splitlines() != [str(root), SOURCE]
            or (root / "VERSION").read_text(encoding="utf-8").strip() != VERSION
            or git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")):
        raise ValueError(f"Maya needs an unmodified source checkout at {SOURCE} (v{VERSION})")


def qualified_args(args):
    context, draft, gpu = None, None, None
    for flag, value in zip(args[::2], args[1::2], strict=True):
        if flag in ("--max-context", "--ctx") and context is None:
            if not re.fullmatch(r"[0-9]{1,6}", value) or not 2048 <= int(value) <= 131072:
                raise ValueError("Maya context must be between 2048 and 131072")
            context = int(value)
        elif flag == "--draft" and draft is None and Path(value).is_absolute():
            draft = Path(value).resolve(strict=True)
        elif flag == "--gpus" and gpu is None and value == "1":
            gpu = value
        else:
            raise ValueError(f"Unsupported or duplicate Maya argument: {flag}")
    if context is None:
        raise ValueError("Missing Maya --max-context")
    return context, draft


def regular_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    file = os.fdopen(fd, "rb")
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        file.close()
        raise ValueError(f"Not a regular file: {path}")
    return file


def signature(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def pinned_path(file):
    return f"/proc/{os.getpid()}/fd/{file.fileno()}"


def model_tokenizer(model, model_stat, context, gguf_class, tokenizer_class):
    class HeaderOnly:
        def __init__(self, file):
            self.file = file

        def read(self, size):
            if not 0 <= size <= MAX_HEADER - self.tell():
                raise ValueError("Inkling GGUF header exceeds its read budget")
            return self.file.read(size)

        def tell(self):
            return self.file.tell()

    class BoundedGGUF(gguf_class):
        def _parse(self, file):
            return super()._parse(HeaderOnly(file))

    magic, version, tensors, metadata = struct.unpack("<4sIQQ", model.peek(24)[:24])
    if magic != b"GGUF" or version != 3 or not (0 < tensors <= 1024 and 0 < metadata <= 256):
        raise ValueError("Not a qualified Inkling GGUF header")
    header = BoundedGGUF(Path(pinned_path(model)))
    md = header.metadata
    expected = {"general.architecture": "inkling2", "general.name": MODEL_NAME, "general.type": "model",
                "general.file_type": 7, "inkling2.embedding_length": 2304, "inkling2.block_count": 48,
                "inkling2.vocab_size_unpadded": 200058, "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "inkling2"}
    trained_context = md.get("inkling2.context_length")
    if (any(md.get(k) != v for k, v in expected.items()) or md.get("split.count", 1) != 1
            or type(trained_context) is not int or trained_context < context
            or header.alignment <= 0 or header.alignment & (header.alignment - 1)):
        raise ValueError("GGUF is not the qualified Inkling-2-Mini model")
    end = 0
    for tensor in sorted(header.tensors, key=lambda item: item.offset):
        size = tensor.expected_bytes()
        if (not 1 <= len(tensor.shape) <= 4 or not size or tensor.offset < end
                or tensor.offset % header.alignment or header.data_start + tensor.offset + size > model_stat.st_size):
            raise ValueError(f"Invalid Inkling GGUF tensor bounds: {tensor.name}")
        end = tensor.offset + size

    # Same inputs as Tokenizer.from_gguf, without reading the header a second time.
    tokens, merges, types = (md[f"tokenizer.ggml.{key}"] for key in ("tokens", "merges", "token_type"))
    special = {k: int(v) for k, v in md.items() if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    if len(tokens) != 200058 or len(types) != len(tokens) or not all(0 <= i < len(tokens) for i in special.values()):
        raise ValueError("Invalid Inkling GGUF tokenizer bounds")
    return tokenizer_class(tokens, merges, types, md["tokenizer.ggml.pre"], special)


def mapped_model(pid, model_stat):
    dev = os.major(model_stat.st_dev), os.minor(model_stat.st_dev)
    with open(f"/proc/{pid}/maps", "rb") as maps:
        return any(int(inode) == model_stat.st_ino and tuple(int(n, 16) for n in device.split(b":")) == dev
                   for _, _, _, device, inode, *_ in (line.split(None, 5) for line in maps))


def device_address(pid):
    minors = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            match = re.fullmatch(r"/dev/nvidia([0-9]+)", os.readlink(fd))
        except FileNotFoundError:
            continue  # Native transient FDs can close while enumerating.
        if match:
            minors.add(int(match[1]))
    gpu_info = Path("/proc/driver/nvidia/gpus")
    addresses = []
    for info in gpu_info.glob("*/information"):
        text = info.read_text(encoding="utf-8")
        minor = re.search(r"^Device Minor:\s*([0-9]+)$", text, re.M)
        bus = re.search(r"^Bus Location:\s*([0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])$", text, re.M | re.I)
        if minor and bus and int(minor[1]) in minors:
            addresses.append(bus[1].lower())
    if len(minors) != 1 or len(addresses) != 1:
        raise ValueError("Could not identify the native Maya child's single active NVIDIA GPU")
    return addresses[0]


def attest(engine, svc, context, model_path, model_stat, draft_path, draft_stat):
    expected = {"engine": "ik2", "engine_kind": "ik2", "model": "Inkling-2", "kv": "fp8",
                "ctx": context, "gpus": 1, "resident": 1}
    if (engine.max_context != context or not engine.can_stop or engine.multi != 0
            or any(engine.info.get(k) != v for k, v in expected.items())):
        raise ValueError("Maya did not start at the requested context in resident single-GPU, single-slot mode")
    ids, _, _ = svc.prepare([{"role": "user", "content": "Hello"}], None, {"enable_thinking": False}, 1)
    before = engine.last
    with contextlib.closing(engine.generate(ids, 1, {"temperature": 0}, threading.Event())) as generated:
        tokens = [t for t in generated if t is not None]
    last = engine.last
    if (len(tokens) != 1 or not 0 <= tokens[0] < len(svc.tok.tokens) or last is before
            or last["generated"] != 1 or last["prompt_tokens"] != len(ids) or last["finish"] not in ("stop", "length")):
        raise ValueError("Maya warmup did not return one real token and DONE")
    pid = engine.proc.pid
    if signature(model_path.stat()) != signature(model_stat) or not mapped_model(pid, model_stat):
        raise ValueError("Native Maya did not map the configured GGUF")
    if draft_path is not None and signature(draft_path.stat()) != signature(draft_stat):
        raise ValueError("Configured Maya draft changed during startup")
    address = device_address(pid)
    svc.ensure_engine()
    return {"protocol": 1, "source": SOURCE, "architecture": "inkling2", "model_name": MODEL_NAME,
            "model_path": str(model_path), "tokenizer_path": str(model_path), "model_id": model_path.name,
            "draft_path": str(draft_path) if draft_path is not None else None, "device": address,
            "gpus": 1, "slots": 1, "resident": True, "context": context, "warmup_tokens": 1, "engine_pid": pid}


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def error_payload(message, kind, code=None):
    return {"error": {"message": str(message), "type": kind, "code": code}}


def finite_number(value):
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("JSON numbers must be finite")
    return num


class Handler(http.server.BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, *_):
        pass  # Never log request contents or paths.

    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = encode_json(body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message, code=None):
        kind = "server_error" if status >= 500 else "invalid_request_error"
        self.reply(status, error_payload(message, kind, code))

    def send_error(self, code, message=None, explain=None):
        # All unsupported methods are rejected, without echoing anything the client supplied.
        self.error(404 if code == 501 else code, "Not found" if code == 501 else "Invalid HTTP request")

    def do_GET(self):
        if isinstance(self.server, PrivateServer):
            if self.path == READY and self.server.service.engine.alive():
                return self.reply(200, self.server.receipt)
        elif self.path == "/":
            engine = self.server.engine
            status = "loading" if engine is None else "ready" if engine.alive() else "unavailable"
            return self.reply(200, f"Project Maya — {MODEL_NAME}: {status}\n".encode(), "text/plain; charset=utf-8")
        self.error(404, "Not found")

    def do_POST(self):
        if not isinstance(self.server, PrivateServer) or self.path not in (COUNT, CHAT):
            return self.error(404, "Not found")
        self.server.post(self)

    def body(self, bad_body):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise bad_body(400, "Expected a single Content-Length and no Transfer-Encoding")
        length = int(lengths[0])
        if length > MAX_BODY:
            raise bad_body(413, f"Request body exceeds the {MAX_BODY >> 20} MiB limit")
        data = self.rfile.read(length)
        if len(data) != length:
            raise bad_body(400, "Incomplete JSON body")
        return json.loads(data.decode("utf-8"), parse_float=finite_number, parse_constant=finite_number)

    def sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def sse(self, value):
        self.wfile.write(b": keep-alive\n\n" if value is None else b"data: " + encode_json(value) + b"\n\n")


class PrivateServer(socketserver.TCPServer):
    address_family = socket.AF_UNIX
    timeout = 0.2


def prepare(svc, req, openai_to_messages):
    if not isinstance(req, dict) or any(key.startswith("_") for key in req):
        raise ValueError("Expected an OpenAI Chat Completions object")
    if req.get("model") != svc.model:
        raise ValueError("Requested model is not the resident Maya model")
    if req.get("n", 1) != 1 or req.get("stream") is not True:
        raise ValueError("The private endpoint requires one streaming choice")
    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object")
        content = msg.get("content")
        if content is not None and not isinstance(content, str) and not (
            isinstance(content, list) and all(isinstance(part, dict) and part.get("type") in ("text", "input_text")
                                              and isinstance(part.get("text"), str) for part in content)
        ):
            raise ValueError("Maya accepts only text message content")
    max_new = req.get("max_tokens")
    if type(max_new) is not int or max_new < 1:
        raise ValueError("The output token budget must be a positive integer")
    svc.check_request(req)
    # This converter option preserves tool call IDs; the Inkling template uses them to name tool results.
    messages, tools, kwargs = openai_to_messages(req, glm_dsa=True)
    force = kwargs.get("_force_tool")
    if force and (not isinstance(force, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", force)
                  or not any(tool.get("name") == force for tool in tools)):
        raise ValueError("tool_choice must name a declared function")
    ids, thinking, budget = svc.prepare(messages, tools, kwargs, max_new, guard=svc._loop_guard_on(req))
    req.update({key: kwargs.get(key) for key in ("_prefill", "_blocked", "_think_resume", "_think_max")})
    return ids, thinking, tools, budget


def bind_chat(private, svc, upstream, openai_to_messages, template_error):
    def post(handler):
        try:
            svc.ensure_engine()
            req = handler.body(upstream.BadBody)
            ids, thinking, tools, budget = prepare(svc, req, openai_to_messages)
        except upstream.BadBody as exc:
            return handler.error(exc.status, exc)
        except upstream.EngineDied as exc:
            return handler.error(503, exc)
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError, template_error) as exc:
            return handler.error(400, exc, getattr(exc, "code", None))
        if handler.path == COUNT:
            return handler.reply(200, {"input_tokens": len(ids)})

        cancel = threading.Event()
        upstream.watch_client(handler, cancel)
        handler.sse_start()
        try:
            with contextlib.closing(svc.run(ids, thinking, tools, budget, req, cancel)) as events:
                with contextlib.closing(upstream.openai_chunks(svc, req, ids, thinking, tools, budget, cancel,
                                                               run=events)) as chunks:
                    try:
                        for chunk in chunks:
                            handler.sse(chunk)
                        handler.wfile.write(b"data: [DONE]\n\n")
                    finally:
                        cancel.set()  # Upstream closes and drains this request before the next one starts.
        except (ConnectionError, TimeoutError):
            return  # Client went away.
        except Exception as exc:  # An admitted inference failure is not a successful end of stream.
            handler.sse(error_payload(exc, "server_error"))
            handler.wfile.write(b"data: [DONE]\n\n")

    private.post = post


def main():
    source, model, socket_path, port, *args = sys.argv[1:]
    workspace = Path.cwd()
    root = Path(source).resolve(strict=True)
    model_path = Path(model)
    socket_path = Path(socket_path)
    if (model_path.name != MODEL_FILE or model_path.resolve(strict=True) != model_path
            or socket_path.parent.resolve(strict=True) != workspace or socket_path.name != "engine.sock"):
        raise ValueError("Expected the canonical qualified model and engine.sock in the lease workspace")
    context, draft_path = qualified_args(args)
    os.umask(0o077)
    for name in tuple(os.environ):
        if name.startswith(("MAYA", "STRATA", "IK2")):
            del os.environ[name]
    verify_source(root)
    exe = root / "build/maya-ik2"
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"Maya build does not supply {exe}")
    os.environ.update({k: str(workspace) for k in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")})
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(workspace)
    sys.path[:0] = [str(root), str(root / "tools")]
    from gguf_reader import GGUFFile
    from jinja2 import TemplateError
    from serve import server as upstream
    from serve.frontend import ChatTemplate, openai_to_messages
    from strata_tokenizer import Tokenizer

    class LeaseService(upstream.Service):
        def ensure_engine(self):
            if not self.engine.alive():
                raise upstream.EngineDied("The lease-owned Maya engine exited; it will not be restarted")

    native_env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "HOME", "TMPDIR") if k in os.environ}
    native_env.update(CUDA_CACHE_DISABLE="1", CUDA_DEVICE_ORDER=os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
                      CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0],
                      IK2_HOST="mmap", IK2_KV="fp8", IK2_GATE_TILE="64", IK2_GATE_BF16="1",
                      IK2_Q8_UNROLL="1", IK2_BATCH_PREFILL="1")
    with contextlib.ExitStack() as stack:
        public = stack.enter_context(http.server.HTTPServer(("127.0.0.1", int(port)), Handler))
        public.engine = None
        threading.Thread(target=public.serve_forever, daemon=True).start()
        model_file = stack.enter_context(regular_file(model_path))
        model_stat = os.fstat(model_file.fileno())
        tok = model_tokenizer(model_file, model_stat, context, GGUFFile, Tokenizer)
        template = ChatTemplate(root / "tools/ik2/chat_template.jinja")
        if not template.inkling:
            raise ValueError("Not the pinned Inkling chat template")
        native_args = ["--model", model, *args]
        draft_stat = None
        if draft_path is not None:
            draft = stack.enter_context(regular_file(draft_path))
            draft_stat = os.fstat(draft.fileno())
            # Keep the inode pinned while Maya opens it repeatedly. The pinned native source
            # cannot reach READY if either draft load or fold fails (ik2_main.cu:4916-4949).
            native_args[native_args.index("--draft") + 1] = pinned_path(draft)
            native_env.update(IK2_DRAFT_CTX="65536", IK2_DRAFT_WIDTH="8", IK2_DRAFT_ADAPT="1", IK2_STATS="1")
        engine = upstream.StrataEngine(str(exe), native_args, cwd=str(workspace), log="maya-native.log", env=native_env)
        svc = LeaseService(engine, tok, template, model_name=model_path.name, fit_max_tokens=False)
        receipt = attest(engine, svc, context, model_path, model_stat, draft_path, draft_stat)
        private = stack.enter_context(PrivateServer(str(socket_path), Handler))
        private.service, private.receipt = svc, receipt
        bind_chat(private, svc, upstream, openai_to_messages, TemplateError)
        public.engine = engine
        while engine.alive():
            private.handle_request()
        raise upstream.EngineDied(f"The lease-owned Maya engine exited ({engine.proc.poll()})")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Maya bridge: {exc}", file=sys.stderr, flush=True)
        # The v3 lease reaps the entire owned tree before removing this workspace.
        try:
            with open("maya-native.log", "rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 2048))
                print(log.read().decode("utf-8", "replace"), file=sys.stderr, flush=True)
        except FileNotFoundError:
            pass
        sys.exit(1)
