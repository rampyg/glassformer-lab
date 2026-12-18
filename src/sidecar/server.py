"""
Standard-library HTTP proxy for the sidecar (no extra installs).

    GET  /health      -> {"status": "ok", "gate": ..., "worker": ...}
    POST /v1/govern   -> {"decision", "tool_call", "reason", "audit"}

Binds to 127.0.0.1 by default. Raw request bodies are never logged.
"""
from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 1_000_000


def make_server(sidecar, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = "GlassFormerSidecar/0.1"

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                gate = getattr(sidecar.gate, "arch", None)
                self._send(200, {"status": "ok", "gate": gate, "worker": sidecar.worker.name})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/govern":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                return self._send(413, {"decision": "DENY", "reason": "body_too_large_or_bad_length"})
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"decision": "DENY", "reason": "malformed_request_json"})
            if not isinstance(req, dict):
                return self._send(400, {"decision": "DENY", "reason": "request_must_be_object"})
            try:
                self._send(200, sidecar.govern(req))
            except Exception as e:                             # fail closed, never crash the proxy
                self._send(500, {"decision": "DENY", "reason": "internal_error", "type": type(e).__name__})

        def log_message(self, fmt, *args):                      # quiet: no payloads in logs
            pass

    return ThreadingHTTPServer((host, port), Handler)
