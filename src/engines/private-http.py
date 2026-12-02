"""HTTP transport for lease-owned, single-slot local engines."""
import http.server
import json
import math
import re
import socket
import socketserver

CHAT = "/v1/chat/completions"
COUNT = CHAT + "/input_tokens"
READY = "/ondemand/ready"
MAX_BODY = 16 << 20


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
            return self.reply(200, self.server.status(), "text/plain; charset=utf-8")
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

    def sse_done(self):
        self.wfile.write(b"data: [DONE]\n\n")


class PrivateServer(socketserver.TCPServer):
    address_family = socket.AF_UNIX
    timeout = 0.2
