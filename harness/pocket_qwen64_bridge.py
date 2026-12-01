"""Narrow Responses-to-Chat bridge for Pocket Explorer's existing free Qwen route.

The official Codex SDK retains the thread. Only public text and the action schema
cross this bridge; native Qwen reasoning is retained in raw evidence, not replayed.
No retries, model fallback, credential logging, or built-in model tools.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pocket_explorer.codex_runner import ACTION_SCHEMA, POLICY
from pocket_explorer.environment import strict_json
from pocket_explorer.prepare import digest, save

MODEL = "internal/Qwen3.6-35B-A3B"
ENDPOINT = "https://llmproxy.cs.washington.edu/v1/chat/completions"
MAX_TOKENS = 65536
TEMPERATURE = 0.6


def load_key():
    key = os.environ.get("LLMPROXY_API_KEY", "").strip()
    if not key:
        key = (Path(__file__).resolve().parents[1] / "llmproxy-key").read_text().strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Missing or malformed existing llmproxy credential")
    return key


def chat_payload(body):
    if body.get("model") != MODEL or body.get("tools"):
        raise ValueError("Unexpected model or built-in tools")
    if body.get("previous_response_id"):
        raise ValueError("Expected explicit full message history")
    if body.get("text", {}).get("format", {}).get("schema") != ACTION_SCHEMA:
        raise ValueError("Unexpected action schema")
    messages = []
    if body.get("instructions"):
        if body["instructions"].strip() != POLICY.strip():
            raise ValueError("Unexpected top-level instructions")
        messages.append({"role": "system", "content": body["instructions"]})
    for item in body.get("input", []):
        if item.get("type", "message") != "message":
            raise ValueError("Only text messages may cross the bridge")
        role = item.get("role")
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Unexpected message role")
        parts = item.get("content")
        if not isinstance(parts, list) or not parts:
            raise ValueError("Expected text content blocks")
        if any(p.get("type") not in ("input_text", "output_text") or
               not isinstance(p.get("text"), str) for p in parts):
            raise ValueError("Non-text input is unsupported")
        content = "\n".join(p["text"] for p in parts)
        if role in ("system", "developer"):
            if content.strip() != POLICY.strip():
                raise ValueError("Unexpected inherited instructions")
            role = "system"
        messages.append({"role": role, "content": content})
    if not messages or messages[0]["role"] != "system" or messages[-1]["role"] != "user":
        raise ValueError("Missing policy or final observation")
    return {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE, "stream": True,
            "stream_options": {"include_usage": True}, "tools": [], "tool_choice": "none",
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "pocket_action", "strict": True, "schema": ACTION_SCHEMA}}}


def assemble_sse(text):
    content, reasoning, usage, finish, role, model, done = [], [], None, None, None, None, False
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        if done:
            raise ValueError("Data after completed stream")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        chunk = json.loads(data)
        if chunk.get("error"):
            raise ValueError("Provider returned a stream error")
        if chunk.get("model"):
            if chunk["model"] != MODEL:
                raise ValueError("Provider returned another model")
            model = chunk["model"]
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if len(choices) > 1:
            raise ValueError("Expected one choice")
        for choice in choices:
            if choice.get("index", 0) != 0:
                raise ValueError("Unexpected choice index")
            delta = choice.get("delta") or {}
            if delta.get("tool_calls") or delta.get("function_call"):
                raise ValueError("Unexpected native tool call")
            if delta.get("role"):
                if delta["role"] != "assistant":
                    raise ValueError("Unexpected response role")
                role = delta["role"]
            for value, target in ((delta.get("content"), content),
                                  (delta.get("reasoning_content") or delta.get("reasoning"), reasoning)):
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError("Non-text model output")
                    target.append(value)
            if choice.get("finish_reason"):
                if finish:
                    raise ValueError("Repeated finish reason")
                finish = choice["finish_reason"]
    if not done or not finish or model != MODEL or role != "assistant":
        raise ValueError("Incomplete or unidentified upstream stream")
    if not usage or not all(k in usage for k in ("prompt_tokens", "completion_tokens")):
        raise ValueError("Missing provider usage")
    return {"model": model, "content": "".join(content), "reasoning_content": "".join(reasoning),
            "finish_reason": finish, "usage": usage}


def responses_result(raw, request_id):
    if raw["finish_reason"] != "stop":
        raise ValueError("Generation did not finish normally; preserve for review")
    u = raw["usage"]
    usage = {"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
             "total_tokens": u.get("total_tokens", u["prompt_tokens"] + u["completion_tokens"])}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if cached is not None:
        usage["input_tokens_details"] = {"cached_tokens": cached}
    if reasoning is not None:
        usage["output_tokens_details"] = {"reasoning_tokens": reasoning}
    message = {"type": "message", "id": "msg_" + request_id, "role": "assistant",
               "status": "completed", "content": [{"type": "output_text",
               "text": raw["content"], "annotations": []}]}
    return {"id": "resp_" + request_id, "object": "response", "status": "completed",
            "model": MODEL, "output": [message], "usage": usage}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Bridge:
    def __init__(self, root, key, *, endpoint=ENDPOINT):
        self.root, self.key, self.endpoint = Path(root), key, endpoint
        self.root.mkdir(parents=True, exist_ok=True)
        self.token, self.lock = secrets.token_urlsafe(32), threading.Lock()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if (self.path != "/v1/responses" or self.headers.get("Origin") or
                        self.headers.get("X-Pocket-Bridge-Token") != bridge.token):
                    self.send_error(403)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4_000_000:
                    self.send_error(413)
                    return
                raw_body = self.rfile.read(length).decode()
                try:
                    body = strict_json(raw_body)
                    payload = chat_payload(body)
                except (ValueError, TypeError, KeyError) as error:
                    fingerprint = hashlib.sha256(raw_body.encode()).hexdigest()
                    save(bridge.root / ("rejected-" + fingerprint + ".json"), {
                        "error": str(error), "sdk_wire": raw_body.replace(bridge.key, "[redacted]")})
                    self.send_error(400, "Rejected bridge contract")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def emit(value):
                    self.wfile.write(("data: " + json.dumps(value) + "\n\n").encode())
                    self.wfile.flush()

                def heartbeat():
                    self.wfile.write(b": upstream progress\n\n")
                    self.wfile.flush()

                try:
                    with bridge.lock:
                        result = bridge.request(body, payload, heartbeat)
                    msg = result["output"][0]
                    for event in [
                        {"type": "response.created", "response": dict(result, status="in_progress", output=[])},
                        {"type": "response.output_item.added", "output_index": 0, "item": msg},
                        {"type": "response.output_item.done", "output_index": 0, "item": msg},
                        {"type": "response.completed", "response": result},
                    ]:
                        emit(event)
                except Exception as error:
                    # Details and raw bytes stay in private evidence. Never echo credentials.
                    try:
                        emit({"type": "error", "code": "pocket_bridge_error",
                              "message": "Qwen bridge interrupted: " + type(error).__name__ + "; inspect bridge receipts"})
                    except (BrokenPipeError, ConnectionResetError):
                        pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def request(self, body, payload, heartbeat=lambda: None):
        fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        previous = sorted(self.root.glob("request-*/started.json"))
        for marker in previous:
            directory = marker.parent
            receipt_path, result_path = directory / "receipt.json", directory / "response.json"
            if not receipt_path.exists() or not result_path.exists():
                raise RuntimeError("Unresolved upstream request; no automatic retry")
            receipt = json.loads(receipt_path.read_text())
            for name, value in receipt["hashes"].items():
                if digest(directory / name) != value:
                    raise RuntimeError("Upstream evidence changed")
            if json.loads(marker.read_text())["fingerprint"] == fingerprint:
                return json.loads(result_path.read_text())
        directory = self.root / f"request-{len(previous):04d}"
        directory.mkdir()
        save(directory / "sdk-wire.json", body)
        save(directory / "upstream-wire.json", payload)
        save(directory / "started.json", {"fingerprint": fingerprint, "unix": time.time()})
        started, status, request_id = time.monotonic(), None, None
        try:
            request = Request(self.endpoint, data=json.dumps(payload).encode(), headers={
                "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                "Accept": "text/event-stream"})
            with build_opener(NoRedirect()).open(request, timeout=90) as response:
                status, request_id = response.status, response.headers.get("x-request-id")
                with (directory / "upstream.sse").open("x") as stream:
                    for line in response:
                        stream.write(line.decode().replace(self.key, "[redacted]"))
                        stream.flush()
                        heartbeat()
                        if time.monotonic() - started > 1800:
                            raise TimeoutError("Upstream wall limit")
            raw = assemble_sse((directory / "upstream.sse").read_text())
            save(directory / "upstream-response.json", raw)
            result = responses_result(raw, fingerprint[:24])
            save(directory / "response.json", result)
        except Exception as error:
            if isinstance(error, HTTPError):
                status = error.code
                request_id = error.headers.get("x-request-id")
                (directory / "error-body.txt").write_text(
                    error.read().decode(errors="replace").replace(self.key, "[redacted]"))
            save(directory / "error.json", {"type": type(error).__name__, "http_status": status,
                 "request_id": request_id, "elapsed_seconds": time.monotonic() - started,
                 "automatic_retries": 0})
            raise
        save(directory / "receipt.json", {"http_status": status, "request_id": request_id,
             "elapsed_seconds": time.monotonic() - started, "automatic_retries": 0,
             "hashes": {p.name: digest(p) for p in directory.iterdir() if p.is_file()}})
        return result

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

