"""Loopback-only chat playground for the Allen School's free Qwen model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit

import httpx
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.serving import make_server

HERE = Path(__file__).resolve().parent
KEY_FILE = HERE.parent / "llmproxy-key"
MODEL = "internal/Qwen3.6-35B-A3B"
ENDPOINT = "https://llmproxy.cs.washington.edu/v1/chat/completions"
DEFAULT_SYSTEM = "You are a helpful assistant. Give clear, direct answers."


def load_key():
    key = os.environ.get("LLMPROXY_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text().strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Add your key to the project's llmproxy-key file or set LLMPROXY_API_KEY, then refresh.")
    return key


def build_payload(data):
    if not isinstance(data, dict):
        raise ValueError("Send a JSON object.")
    if data.get("model", MODEL) != MODEL:
        raise ValueError("This playground only uses the free internal Qwen model.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 100:
        raise ValueError("A conversation must contain between 1 and 100 messages. Start a new chat if it is full.")
    clean = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            raise ValueError("Only user and assistant messages are accepted.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Messages must contain text.")
        # Deliberately do not replay reasoning, metadata, or client-supplied tool fields.
        clean.append({"role": message["role"], "content": content})
    if clean[-1]["role"] != "user":
        raise ValueError("The last message must be from you.")
    if sum(len(m["content"]) for m in clean) > 200_000:
        raise ValueError("This chat is too long. Start a new conversation.")
    system = data.get("system_prompt", DEFAULT_SYSTEM)
    if not isinstance(system, str) or len(system) > 8000:
        raise ValueError("The system prompt must be text, up to 8,000 characters.")
    cap = data.get("max_tokens", 8192)
    if type(cap) is not int or cap not in (4096, 8192, 16384):
        raise ValueError("Choose a token limit of 4,096, 8,192, or 16,384.")
    temperature = data.get("temperature", 0.6)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 1.5:
        raise ValueError("Temperature must be between 0 and 1.5.")
    return {
        "model": MODEL,
        "messages": ([{"role": "system", "content": system}] if system.strip() else []) + clean,
        "max_tokens": cap,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def sse_data(lines):
    """Decode SSE records, including records split across multiple data lines."""
    data = []
    for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield "\n".join(data)


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"


def upstream_events(payload, key):
    start = time.monotonic()
    first_token = first_answer = None
    usage = None
    finish = None
    model = MODEL
    completed = False
    yield event("start", model=MODEL)
    try:
        with httpx.Client(timeout=httpx.Timeout(90, connect=10), follow_redirects=False) as client:
            with client.stream("POST", ENDPOINT,
                               headers={"Authorization": f"Bearer {key}"}, json=payload) as response:
                if response.status_code != 200:
                    response.read()
                    detail = ""
                    try:
                        detail = str(response.json().get("error", {}).get("message", ""))
                    except (ValueError, AttributeError):
                        pass
                    detail = detail.replace(key, "[redacted]")[:500]
                    yield event("error", message=f"The model server returned HTTP {response.status_code}. {detail}".strip())
                    return
                for raw in sse_data(response.iter_lines()):
                    elapsed = time.monotonic() - start
                    if elapsed > 300:
                        yield event("error", message="Stopped after five minutes. Your partial response is kept.")
                        return
                    if raw == "[DONE]":
                        completed = True
                        break
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        yield event("error", message="The model server reported an error. Your partial response is kept.")
                        return
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("model"):
                        model = chunk["model"]
                    for choice in chunk.get("choices", []):
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        content = delta.get("content")
                        for kind, text in (("thinking", reasoning), ("content", content)):
                            if not isinstance(text, str) or not text:
                                continue
                            if first_token is None:
                                first_token = elapsed
                            if kind == "content" and first_answer is None:
                                first_answer = elapsed
                            yield event(kind, text=text, elapsed=round(elapsed, 3))
        if not completed:
            yield event("error", message="The connection ended before the model finished. Your partial response is kept.")
            return
        total = time.monotonic() - start
        count = (usage or {}).get("completion_tokens")
        speed = round(count / (total - first_token), 1) if count and first_token is not None and total > first_token else None
        yield event("done", elapsed=round(total, 3), first_token=first_token,
                    first_answer=first_answer, usage=usage, finish_reason=finish,
                    tokens_per_second=speed, model=model)
    except httpx.TimeoutException:
        yield event("error", message="The model server timed out. Your partial response is kept; you can try again.")
    except (httpx.HTTPError, ValueError, TypeError):
        yield event("error", message="The model connection failed. Your partial response is kept; you can try again.")


def create_app():
    app = Flask(__name__, static_folder=str(HERE / "web"), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 1_000_000
    token = secrets.token_urlsafe(32)
    busy = threading.Lock()

    @app.before_request
    def local_only():
        if urlsplit("//" + request.host).hostname not in ("localhost", "127.0.0.1", "::1"):
            return jsonify(error="This is a local-only playground."), 403
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and origin != request.host_url.rstrip("/"):
                return jsonify(error="Requests must come from this playground."), 403
            if not secrets.compare_digest(request.headers.get("X-Chat-Token", ""), token):
                return jsonify(error="Refresh the playground and try again."), 403

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
        )
        return response

    @app.get("/")
    def index():
        return send_from_directory(HERE / "web", "index.html")

    @app.get("/api/config")
    def config():
        try:
            load_key()
            ready, message = True, None
        except (ValueError, OSError) as exc:
            ready, message = False, str(exc) if isinstance(exc, ValueError) else "Could not read the API key file."
        return jsonify(model=MODEL, ready=ready, error=message, token=token, system_prompt=DEFAULT_SYSTEM)

    @app.post("/api/chat")
    def chat():
        try:
            payload = build_payload(request.get_json(silent=True))
            key = load_key()
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except OSError:
            return jsonify(error="Could not read the API key file."), 503
        if not busy.acquire(blocking=False):
            return jsonify(error="Another reply is already running in this playground. Stop it or wait for it to finish."), 409

        def generate():
            try:
                yield from upstream_events(payload, key)
            finally:
                # Closing the browser stream also closes the upstream HTTP response.
                busy.release()

        return Response(generate(), content_type="application/x-ndjson; charset=utf-8",
                        headers={"X-Accel-Buffering": "no"})

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    server = make_server("127.0.0.1", args.port, create_app(), threaded=True)
    print(f"Qwen playground: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
