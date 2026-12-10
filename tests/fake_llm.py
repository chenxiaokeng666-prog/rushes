"""A fake local OpenAI-compatible LLM server (llama.cpp ``llama-server`` shape) for tier tests.

``GET /v1/models`` lists one model; ``POST /v1/chat/completions`` answers with the next queued reply (the last one
repeats). Every request's path, headers and JSON body are recorded on ``server.requests``.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    def __init__(self, replies: list[str] | None = None, model: str = "fake-local", models_doc: dict | None = None):
        self.replies = list(replies or [])
        self.model = model
        self.models_doc = models_doc  # override the /v1/models answer (an unrelated service, a malformed list)
        self.thinks = False  # a reasoning model: thinks (empty content) unless chat_template_kwargs turns it off
        self.requests: list[dict] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code: int, doc: dict) -> None:
                body = json.dumps(doc).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                fake.requests.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
                if self.path == "/v1/models":
                    doc = fake.models_doc
                    self._send(
                        200, doc if doc is not None else {"object": "list", "data": [{"id": fake.model, "object": "model"}]}
                    )
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                fake.requests.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body})
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": "not found"})
                    return
                reply = fake.replies.pop(0) if len(fake.replies) > 1 else (fake.replies[0] if fake.replies else "{}")
                if fake.thinks and (body.get("chat_template_kwargs") or {}).get("enable_thinking") is not False:
                    msg = {"role": "assistant", "content": "", "reasoning_content": "Thinking Process: ..."}
                    self._send(200, {"choices": [{"message": msg, "finish_reason": "length"}]})
                    return
                self._send(200, {"choices": [{"message": {"role": "assistant", "content": reply}}]})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.02), daemon=True).start()

    @property
    def completions(self) -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def closed_port_url() -> str:
    """A loopback URL nothing listens on (connection refused at once)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}/v1"
