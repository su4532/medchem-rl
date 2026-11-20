"""Tool-free selection through the installed Codex CLI and its normal sign-in.

The local model catalog changes tool registration, not the requested model ID.
No credentials are read, copied, or passed to a replacement inference service.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent / "codex-runtime"
MODEL = "gpt-5.6-luna"
VERSION = "codex-cli 0.157.0"
KNOWN_WARNING = "Ignoring unknown `features` requirement `ultrafast_mode` from enterprise-managed requirements Ultra Fast mode access (rbac-ultrafast-mode)"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_identity():
    executable = shutil.which("codex")
    if not executable:
        raise ValueError("Codex CLI is not installed")
    version = subprocess.check_output([executable, "--version"], text=True).strip()
    if version != VERSION:
        raise ValueError("Codex version changed; repeat the tool-registration audit")
    identity = {"version": version, "executable_sha256": sha(executable),
                "files": {name: sha(RUNTIME / name) for name in
                          ("settings.json", "model-catalog.json", "instructions.txt")}}
    audit = json.loads((RUNTIME / "isolation-audit.json").read_text())
    if audit["runtime"] != identity or audit["offered_tool_count"] != 0:
        raise ValueError("Codex tool audit is stale or did not pass")
    return identity


def command(schema_path, effort="medium", extra_config=None):
    config = json.loads((RUNTIME / "settings.json").read_text())
    config["model_reasoning_effort"] = effort
    if extra_config:
        config.update(extra_config)
    args = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
            "--skip-git-repo-check", "--json", "--output-schema", str(schema_path),
            "-m", MODEL, "-s", "read-only"]
    for key, value in config.items():
        args += ["-c", key + "=" + json.dumps(value)]
    return args + ["-"]


def parse_events(events, returncode):
    """Fail closed on every tool/event type outside a plain completed answer."""
    answers, usage = [], None
    for event in events:
        kind = event.get("type")
        if kind in ("thread.started", "turn.started"):
            continue
        if kind == "turn.completed":
            if usage is not None:
                raise ValueError("Unexpected additional Codex turn")
            usage = event.get("usage", {})
            continue
        if kind in ("item.started", "item.updated", "item.completed"):
            item = event.get("item", {})
            if item.get("type") == "error" and item.get("message") == KNOWN_WARNING:
                continue
            if item.get("type") == "reasoning":
                continue
            if item.get("type") == "agent_message":
                if kind == "item.completed":
                    answers.append(item["text"])
                continue
        raise ValueError("Forbidden tool activity or unexpected Codex event; inspect saved transcript")
    if returncode or usage is None or len(answers) != 1:
        raise ValueError("Codex did not return exactly one completed answer")
    return answers[0], usage


def call_codex(request, prefix):
    runtime_identity()
    if request["model"] != MODEL or request["tools"] or request["tool_choice"] != "none":
        raise ValueError("Unexpected model or tool configuration")
    prompt = (request["instructions"] + "\n\nBelow is the complete public episode transcript. "
              "Use the final observation to choose your next action.\n" + json.dumps(request["input"], ensure_ascii=False))
    started = time.monotonic()
    # No dataset or project files are put in this fresh working directory.
    with tempfile.TemporaryDirectory(prefix="medchem-policy-") as directory:
        schema = Path(directory) / "action-schema.json"
        schema.write_text(json.dumps(request["text"]["format"]["schema"]))
        summary_setting = request["reasoning"].get("summary", "none")
        args = command(schema, request["reasoning"]["effort"], {"model_reasoning_summary": summary_setting})
        Path(str(prefix) + ".command.json").write_text(json.dumps(args, indent=2) + "\n")
        with Path(str(prefix) + ".events.jsonl").open("w") as events_file, \
             Path(str(prefix) + ".stderr.txt").open("w") as stderr:
            try:
                result = subprocess.run(args, input=prompt, text=True, cwd=directory,
                                        stdout=events_file, stderr=stderr, timeout=120)
            except subprocess.TimeoutExpired:
                raise RuntimeError("Codex request timed out; transcript retained, no automatic retry") from None
    events = [json.loads(line) for line in Path(str(prefix) + ".events.jsonl").read_text().splitlines()]
    answer, usage = parse_events(events, result.returncode)
    summaries = [{"type": "summary_text", "text": event["item"]["text"]}
                 for event in events if event.get("type") == "item.completed"
                 and event.get("item", {}).get("type") == "reasoning" and event["item"].get("text")]
    reasoning_output = [{"type": "reasoning", "summary": summaries}] if summaries else []
    return {"response": {"status": "completed", "model": None, "usage": usage,
             "output": reasoning_output + [{"type": "message", "role": "assistant",
                         "content": [{"type": "output_text", "text": answer}]}]},
            "transport": {"route": "codex_cli_chatgpt_sign_in", "requested_model": MODEL,
              "returned_model": None, "model_identity_note": "CLI events do not expose a server-returned model snapshot.",
              "elapsed_seconds": time.monotonic() - started, "tool_events": 0,
              "reasoning_summary": summary_setting,
              "output_token_cap": None, "timeout_seconds": 120,
              "thread_id": next(e["thread_id"] for e in events if e["type"] == "thread.started")}}
