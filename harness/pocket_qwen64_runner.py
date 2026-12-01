"""Run a fresh Pocket Explorer episode with free Qwen via the official Codex SDK.

Launch with isolated_codex.py --exclude-instructions. The frozen Codex runner,
environment, preparation and scoring files are reused without modification.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from pocket_explorer import codex_runner as original
from pocket_explorer.environment import Episode, evaluate
from pocket_explorer.prepare import digest, save
import pocket_qwen64_bridge as transport

PROTOCOL = "pocket-qwen-sdk-bridge-64k-v1"


def implementation():
    files = [Path(__file__), Path(transport.__file__),
             Path(__file__).with_name("isolated_codex.py"),
             Path(__file__).with_name("pose_contacts_llm.py"),
             Path(__file__).parent / "clean-frontier-20261113/runtime/model-catalog.json",
             Path(__file__).parent / "clean-frontier-20261113/runtime/settings.json"]
    return {**original.implementation_hashes(), **{str(p.resolve()): digest(p) for p in files}}


def identity():
    return {"protocol": PROTOCOL, "model": transport.MODEL, "endpoint": transport.ENDPOINT,
            "thinking": "provider native; no enable_thinking or reasoning_effort sent upstream",
            "reasoning_replay": False, "sdk_effort": "high (transport metadata only)",
            "max_output_tokens": transport.MAX_TOKENS, "temperature": transport.TEMPERATURE,
            "sdk_context_window": 131072, "schema": original.ACTION_SCHEMA,
            "openai_codex_version": version("openai-codex"), "implementation": implementation()}


def catalog(path):
    source = Path(__file__).parent / "clean-frontier-20261113/runtime/model-catalog.json"
    models = json.loads(source.read_text())["models"]
    model = next(m for m in models if m["slug"] == "gpt-6-astra")
    model.update(slug=transport.MODEL, display_name="Qwen Pocket Explorer",
                 description="Existing free Qwen via audited local bridge", model_messages=None,
                 base_instructions=original.POLICY,
                 context_window=131072, max_context_window=131072, input_modalities=["text"],
                 use_responses_lite=False, supports_experimental_context=False,
                 supports_image_detail_original=False, node_repl_disabled=True)
    value = {"models": [model]}
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Qwen model catalog changed")
    save(path, value)


async def run(root, *, audit_report=None, mock_endpoint=None):
    # Serialize the complete model/action loop, not just individual shell actions.
    with (Path(root) / "qwen-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return await _run(root, audit_report=audit_report, mock_endpoint=mock_endpoint)


async def _run(root, *, audit_report=None, mock_endpoint=None):
    original.isolation.require_isolation()
    root = Path(root).resolve()
    expected = identity()
    if mock_endpoint is None:
        if audit_report is None:
            raise ValueError("Run requires a matching offline wire audit")
        audit = json.loads(Path(audit_report).read_text())
        if audit.get("status") != "PASS" or audit.get("identity") != expected:
            raise ValueError("Missing or stale Qwen wire audit")
    adapter = root / "qwen"
    manifest = adapter / "identity.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != expected:
            raise ValueError("Cannot change a resumable Qwen rollout")
    elif (root / "sdk").exists():
        raise ValueError("Use a fresh episode; do not migrate a previous model run")
    save(manifest, expected)
    catalog(adapter / "model-catalog.json")
    key = "offline-test-credential" if mock_endpoint else transport.load_key()
    # Keep an environment-supplied key out of the SDK subprocess's environment.
    os.environ.pop("LLMPROXY_API_KEY", None)
    with transport.Bridge(adapter / "bridge", key, endpoint=mock_endpoint or transport.ENDPOINT) as bridge:
        prefix = "model_providers.pocket_qwen."
        overrides = {
            "model_provider": "pocket_qwen", "forced_login_method": "chatgpt",
            # Give disabled desktop entries a valid inert transport in this
            # child process; the pinned SDK still validates disabled entries.
            "mcp_servers.node_repl.command": "/usr/bin/false",
            "mcp_servers.node_repl.args": [], "mcp_servers.node_repl.env": {},
            "mcp_servers.node_repl.env_vars": [],
            "mcp_servers.computer-use.command": "/usr/bin/false",
            "mcp_servers.computer-use.args": [],
            "model_catalog_json": str(adapter / "model-catalog.json"),
            prefix + "name": "Pocket Qwen bridge", prefix + "wire_api": "responses",
            prefix + "base_url": f"http://127.0.0.1:{bridge.server.server_port}/v1",
            prefix + "http_headers.X-Pocket-Bridge-Token": bridge.token,
            prefix + "requires_openai_auth": False, prefix + "supports_websockets": False,
            prefix + "request_max_retries": 0, prefix + "stream_max_retries": 0,
            prefix + "stream_idle_timeout_ms": 1850000,
        }
        await original.run(root, model=transport.MODEL, effort="high", overrides=overrides)
    score = evaluate(root)
    save(adapter / "result.json", {"identity": expected, "episode": Episode(root).observation(),
                                   "score": score})
    return score


async def audit(root):
    """Two actual SDK turns through the bridge to a local Chat SSE mock."""
    root = Path(root).resolve()
    bodies = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            action = ({"type": "shell", "command":
                       'cat "$POCKET_INPUT/protein.fasta"; cp "$POCKET_INPUT/initial_contacts.json" answer.json',
                       "path": None} if len(bodies) == 1 else
                      {"type": "submit", "command": None, "path": "answer.json"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"model": transport.MODEL, "choices": [{"index": 0, "delta": {
                    "role": "assistant", "reasoning_content": "private mock thinking",
                    "content": json.dumps(action)}, "finish_reason": None}]},
                {"model": transport.MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}},
            ]
            for chunk in chunks:
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        original_action = Episode.action

        def interrupt_before_submit(episode, action_id, action):
            if action["type"] == "submit":
                raise InterruptedError("Offline audit: interruption after saved model answer")
            return original_action(episode, action_id, action)

        with patch.object(Episode, "action", interrupt_before_submit):
            try:
                await run(root, mock_endpoint=endpoint)
            except InterruptedError:
                save(root / "audit/interruption.json", {"injected_after_saved_answer": True})
            else:
                raise AssertionError("Expected audit interruption")
        assert Episode(root).state()["status"] == "active"
        assert Episode(root).state()["actions_used"] == 1
        score = await run(root, mock_endpoint=endpoint)
        assert len(bodies) == 2
        for body in bodies:
            assert body["model"] == transport.MODEL and not body["tools"]
            assert body["response_format"]["json_schema"]["schema"] == original.ACTION_SCHEMA
            assert body["max_tokens"] == transport.MAX_TOKENS
            assert "reasoning_effort" not in body and "enable_thinking" not in body
            systems = [m for m in body["messages"] if m["role"] == "system"]
            assert systems and all(m["content"].strip() == original.POLICY.strip() for m in systems)
            text = json.dumps(body)
            for forbidden in ("AGENTS.md", "Global compute access", "crystal_interactions", "ccd_atom_names",
                              "private mock thinking", "offline-test-credential"):
                assert forbidden not in text, forbidden
        assert any(m["role"] == "assistant" for m in bodies[1]["messages"])
        fasta = (root / "input/protein.fasta").read_text().strip()
        assert fasta in bodies[1]["messages"][-1]["content"].replace("\\n", "\n")
        assert Episode(root).state()["termination_reason"] == "submitted"
        assert score["reward"] == 0
        # Terminal replay must neither run another command nor call the provider.
        await run(root, mock_endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
        assert len(bodies) == 2 and Episode(root).state()["actions_used"] == 2
        report = {"status": "PASS", "identity": identity(), "mock_requests": 2,
                  "inference_calls": 0, "persistent_history": True, "terminal_replay": True,
                  "active_disk_resume": True, "sequence_visible": True, "baseline_reward": score["reward"]}
        save(root / "audit/result.json", report)
        return report
    finally:
        save(root / "audit/upstream-wire-bodies.json", bodies)
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "run"))
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path)
    args = parser.parse_args()
    result = asyncio.run(audit(args.episode) if args.command == "audit" else
                         run(args.episode, audit_report=args.audit_report))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
