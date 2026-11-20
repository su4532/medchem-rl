"""Audited, tool-free Codex subscription transport for the frontier benchmark."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from benchmark import digest, save
from codex_client import parse_events

HERE = Path(__file__).resolve().parent
MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.1-sol")
ARMS = [("luna-high", "gpt-6-luna", "high"), ("terra-high", "gpt-6.1-terra", "high"),
        ("sol-low", "gpt-6.1-sol", "low"), ("sol-medium", "gpt-6.1-sol", "medium"),
        ("sol-high", "gpt-6.1-sol", "high"), ("sol-xhigh", "gpt-6.1-sol", "xhigh")]
TIMEOUT = 900
RECONNECT = re.compile(r"^Reconnecting\.\.\. \d+/\d+ \((?:stream disconnected before completion: .+|request timed out)\)$")


def parse_completed_events(events, returncode):
    # CLI transport notifications are not model/tool events. Accept them only
    # alongside the same single completed answer/usage contract checked below.
    filtered = [e for e in events if not (e.get("type") == "error" and RECONNECT.fullmatch(e.get("message", "")))]
    return parse_events(filtered, returncode)


def executable(runtime):
    return json.loads((runtime / "executable.json").read_text())["path"]


def clean_env():
    # Saved ChatGPT authentication is used in place; never extract/copy credentials.
    return {k: v for k, v in os.environ.items()
            if k not in {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"}}


def command(runtime, schema, model, effort, overrides=None):
    config = json.loads((runtime / "settings.json").read_text())
    config.update({"model_reasoning_effort": effort, "model_reasoning_summary": "none"})
    if overrides:
        config.update(overrides)
    args = [executable(runtime), "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
            "--skip-git-repo-check", "--json", "--output-schema", str(schema), "-m", model, "-s", "read-only"]
    for key, value in config.items():
        args.extend(["-c", key + "=" + json.dumps(value)])
    return args + ["-"]


def identity(runtime):
    binary = executable(runtime)
    return {"version": subprocess.check_output([binary, "--version"], text=True).strip(),
            "executable_sha256": digest(binary), "transport_sha256": digest(__file__),
            "files": {n: digest(runtime / n) for n in ("settings.json", "model-catalog.json", "instructions.txt", "executable.json")}}


def check(runtime):
    audit = json.loads((runtime / "isolation-audit.json").read_text())
    if audit["runtime"] != identity(runtime) or len(audit["arms"]) != 6 or any(a["offered_tool_count"] for a in audit["arms"]):
        raise ValueError("Runtime audit is stale or incomplete")
    login = subprocess.run([executable(runtime), "login", "status"], capture_output=True, text=True, env=clean_env())
    if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
        raise ValueError("ChatGPT subscription authentication is required; API fallback is disabled")
    return audit["runtime"]


def setup(runtime, binary=None):
    runtime.mkdir(parents=True, exist_ok=False)
    save(runtime / "executable.json", {"path": str(Path(binary or shutil.which("codex")).resolve())})
    cache = json.loads((Path.home() / ".codex/models_cache.json").read_text())
    models = [m for m in cache["models"] if m["slug"] in MODELS]
    if {m["slug"] for m in models} != set(MODELS):
        raise ValueError("Requested model is absent from the account catalog")
    for model in models:
        model.update(shell_type="disabled", apply_patch_tool_type=None, experimental_supported_tools=[],
                     supports_search_tool=False, tool_mode="direct", multi_agent_version="disabled")
    save(runtime / "model-catalog.json", {"models": models})
    save(runtime / "catalog-provenance.json", {"fetched_at": cache.get("fetched_at"),
        "client_version": cache.get("client_version"), "source": "existing account model cache",
        "requested_luna_name": "gpt-6.1-luna", "available_luna_name": "gpt-6-luna"})
    (runtime / "instructions.txt").write_text((HERE / "codex-runtime/instructions.txt").read_text())
    config = json.loads((HERE / "codex-runtime/settings.json").read_text())
    config.update({"model_catalog_json": str(runtime / "model-catalog.json"),
        "model_instructions_file": str(runtime / "instructions.txt"), "forced_login_method": "chatgpt",
        "model_provider": "openai", "service_tier": "priority"})
    save(runtime / "settings.json", config)
    audit(runtime)


def audit(runtime):
    reports = []
    for arm, model, effort in ARMS:
        bodies = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(400); self.end_headers()
                self.wfile.write(b'{"error":{"message":"Intentional local audit; no inference"}}')

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="frontier-audit-") as directory:
                schema = Path(directory) / "schema.json"
                schema.write_text(json.dumps({"type": "object", "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"], "additionalProperties": False}))
                cfg = {"model_provider": "local_probe", "model_providers.local_probe.name": "No-inference audit",
                    "model_providers.local_probe.base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "model_providers.local_probe.wire_api": "responses",
                    "model_providers.local_probe.requires_openai_auth": False,
                    "model_providers.local_probe.supports_standalone_web_search": True,
                    "model_providers.local_probe.request_max_retries": 0,
                    "model_providers.local_probe.stream_max_retries": 0}
                result = subprocess.run(command(runtime, schema, model, effort, cfg),
                    input='Return {"ok":true}.', text=True, cwd=directory, capture_output=True,
                    timeout=60, env=clean_env())
        finally:
            server.shutdown(); server.server_close()
        (runtime / (arm + ".audit.stderr.txt")).write_text(result.stderr)
        if len(bodies) != 1 or result.returncode == 0:
            raise ValueError(f"{arm}: expected one rejected local audit request, got {len(bodies)}")
        body = bodies[0]
        tools = body.get("tools", []) + [t for item in body["input"] if item["type"] == "additional_tools" for t in item.get("tools", [])]
        if tools or body["model"] != model or body.get("reasoning", {}).get("effort") != effort:
            raise ValueError(f"{arm}: model, effort, or tool registration mismatch")
        save(runtime / (arm + ".wire.json"), body)
        reports.append({"arm": arm, "model": model, "effort": effort, "offered_tool_count": 0,
                        "wire_sha256": digest(runtime / (arm + ".wire.json"))})
    save(runtime / "isolation-audit.json", {"runtime": identity(runtime), "arms": reports,
        "inference_calls": 0, "scope": "Actual client serialization; server-returned model snapshots are unavailable"})
    print(json.dumps({"audit": "PASS", "arms": len(reports), "tools": 0}), flush=True)


def call(runtime, request, prefix):
    model, effort = request["model"], request["reasoning"]["effort"]
    if model not in MODELS or request["tools"] or request["tool_choice"] != "none":
        raise ValueError("Unsupported model or tool configuration")
    prompt = request["instructions"] + "\n\nPublic episode context:\n" + json.dumps(request["input"], ensure_ascii=False)
    response_path = Path(str(prefix) + ".response.json")
    if response_path.exists():
        return json.loads(response_path.read_text())
    # Retry only transport failures with no completed answer, retaining every attempt.
    # Successful model decisions are never resampled to improve their score.
    for attempt in range(3):
        stem = Path(str(prefix) + f".attempt-{attempt}")
        events_path = Path(str(stem) + ".events.jsonl")
        receipt_path = Path(str(stem) + ".receipt.json")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
        elif events_path.exists():
            raise RuntimeError("Unresolved interrupted request; inspect existing events before resume")
        else:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="frontier-policy-") as directory:
                schema = Path(directory) / "schema.json"
                schema.write_text(json.dumps(request["text"]["format"]["schema"]))
                args = command(runtime, schema, model, effort)
                save(Path(str(stem) + ".command.json"), args)
                with events_path.open("x") as out, Path(str(stem) + ".stderr.txt").open("x") as err:
                    try:
                        proc = subprocess.run(args, input=prompt, text=True, cwd=directory,
                            stdout=out, stderr=err, env=clean_env(), timeout=TIMEOUT)
                        rc = proc.returncode
                    except subprocess.TimeoutExpired:
                        rc = -1
                receipt = {"returncode": rc, "elapsed_seconds": time.monotonic()-started,
                           "timeout_seconds": TIMEOUT, "attempt": attempt}
                save(receipt_path, receipt)
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        try:
            answer, usage = parse_completed_events(events, receipt["returncode"])
        except ValueError:
            has_answer = any(e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message" for e in events)
            tool_event = any(e.get("type", "").startswith("item.") and e.get("item", {}).get("type") not in
                             {"agent_message", "reasoning", "error"} for e in events)
            text = events_path.read_text() + Path(str(stem) + ".stderr.txt").read_text()
            terminal = any(x in text.lower() for x in ("model_not_found", "invalid_request_error", "unsupported", "not supported"))
            transient = not terminal and (any(x in text.lower() for x in ("429", "rate limit", "timed out", "timeout", "stream disconnected", "502", "503", "connection")) or receipt["returncode"] == -1 or receipt.get("operator_interrupted", False))
            if has_answer or tool_event or not transient or attempt == 2:
                raise
            time.sleep(10 * (attempt+1))
            continue
        record = {"response": {"status": "completed", "model": None, "usage": usage,
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": answer}]}]},
            "transport": {"route": "codex_cli_chatgpt_sign_in", "requested_model": model,
                "requested_effort": effort, "returned_model": None, "tool_events": 0,
                "elapsed_seconds": receipt["elapsed_seconds"], "attempt": attempt,
                "reconnect_notifications": sum(e.get("type") == "error" and bool(RECONNECT.fullmatch(e.get("message", ""))) for e in events),
                "thread_id": next(e["thread_id"] for e in events if e["type"] == "thread.started")}}
        save(response_path, record)
        return record
    raise RuntimeError("Transport attempts exhausted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup", "audit", "check"])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    value = setup(args.runtime.resolve(), args.binary) if args.command == "setup" else globals()[args.command](args.runtime.resolve())
    if value:
        print(json.dumps(value))
