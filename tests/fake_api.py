"""A local stand-in for the Messages API that plays scripted answers."""

import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PREFIX = "mcp__langchain-tools__"
_ids = itertools.count(1)


def text(value):
    return {"type": "text", "text": value}


def use(name, args=None, id=None, prefix=PREFIX):
    return {"type": "tool_use", "id": id or f"toolu_{next(_ids):06d}", "name": prefix + name, "input": args or {}}


def results(body):
    """The tool results in a request, as {id: text}."""
    found = {}
    for message in body["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") == "tool_result":
                content = block["content"]
                found[block["tool_use_id"]] = content if isinstance(content, str) else "".join(
                    part.get("text", f"[{part['type']}]") for part in content
                )
    return found


class FakeApi:
    """Calls ``script(body)`` per request; it returns blocks, or an HTTP status, or a
    tuple of status, headers and message.
    """

    def __init__(self, script):
        self.requests, self.times, self.input_tokens = [], [], 100
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, value, headers={}):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for name, header in headers.items():
                    self.send_header(name, header)
                self.end_headers()
                self.wfile.write(data)

            def do_HEAD(self):
                self.send_response(200)
                self.end_headers()

            def do_GET(self):
                self.reply(404, {"type": "error", "error": {"type": "not_found_error", "message": "none"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                if not self.path.startswith("/v1/messages") or "count_tokens" in self.path:
                    return self.reply(200, {"input_tokens": 1})
                outer.requests.append(body)
                outer.times.append(time.monotonic())
                blocks = script(body)
                if isinstance(blocks, int):
                    blocks = blocks, {}
                if isinstance(blocks, tuple):
                    status, headers, *said = blocks
                    kind = "invalid_request_error" if status == 400 else "api_error"
                    error = {"type": kind, "message": said[0] if said else "scripted"}
                    return self.reply(status, {"type": "error", "error": error}, headers)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self.event("message_start", message={
                    "id": f"msg_{next(_ids)}", "type": "message", "role": "assistant", "model": body["model"],
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": outer.input_tokens, "cache_read_input_tokens": 20,
                              "cache_creation_input_tokens": 3, "output_tokens": 1},
                })
                reason = "tool_use" if any(block["type"] == "tool_use" for block in blocks) else "end_turn"
                last = {"usage": {"input_tokens": None, "output_tokens": 7}}
                for index, block in enumerate(blocks):
                    if block["type"] == "break off":
                        return
                    if block["type"] == "stop":
                        reason, last = block["reason"], block.get("last", last)
                        break
                    if block["type"] == "overloaded":
                        return self.event("error", error={"type": "overloaded_error", "message": "Overloaded"})
                    if block["type"] == "text":
                        start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
                    else:
                        raw = block.get("raw") or json.dumps(block["input"])
                        start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                        delta = {"type": "input_json_delta", "partial_json": raw}
                    self.event("content_block_start", index=index, content_block=start)
                    self.event("content_block_delta", index=index, delta=delta)
                    self.event("content_block_stop", index=index)
                self.event("message_delta", delta={"stop_reason": reason, "stop_sequence": None}, **last)
                self.event("message_stop")

            def event(self, kind, **data):
                self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
