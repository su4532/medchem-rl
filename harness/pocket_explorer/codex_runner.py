"""Official AsyncCodex adapter: persistent reasoning across JSON environment actions.

The model has no built-in host tools. A schema-constrained action is executed by
Episode's isolated backend, then its public result becomes the next SDK turn.
"""
import argparse
import asyncio
import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from openai_codex import AsyncCodex
import memory_history_sdk as sdk
import numeric_tool_codex as isolation
from .environment import Episode, strict_json
from .prepare import INSTRUCTIONS, save, digest

ACTION_SCHEMA = {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["shell", "submit", "stop"]},
    "command": {"type": ["string", "null"]}, "path": {"type": ["string", "null"]}},
    "required": ["type", "command", "path"], "additionalProperties": False}
POLICY = INSTRUCTIONS + """\nOn each turn return one action JSON with type, command and path.
For shell, supply command and set path=null. For submit, supply a relative work
path and set command=null. For stop, set both to null. The environment executes
your action and supplies its result on the next turn. Reason before choosing an
action. Built-in host tools are disabled; your shell action is the exploration tool.
"""


def implementation_hashes():
    files = list(Path(__file__).parent.glob("*.py")) + [Path(sdk.__file__), Path(isolation.__file__)]
    return {str(p.resolve()): digest(p) for p in sorted(files)}


def decode(text):
    obj = strict_json(text)
    if not isinstance(obj, dict) or set(obj) != {"type", "command", "path"}:
        raise ValueError("Action fields must be type, command, path")
    kind = obj["type"]
    if kind == "shell" and obj["path"] is None: return {"type": kind, "command": obj["command"]}
    if kind == "submit" and obj["command"] is None: return {"type": kind, "path": obj["path"]}
    if kind == "stop" and obj["path"] is None and obj["command"] is None: return {"type": kind}
    raise ValueError("Unused action fields must be null")


async def run(root, model="gpt-6-astra", effort="high", overrides=None):
    isolation.require_isolation()
    root = Path(root).resolve(); ep = Episode(root); ep.verify_inputs()
    runtime, evidence = root / "sdk-runtime", root / "sdk"
    isolation.prepare_runtime(runtime)
    (runtime / "instructions.txt").write_text(POLICY)
    identity = {"model": model, "effort": effort, "schema": ACTION_SCHEMA,
                "policy_sha256": digest(runtime / "instructions.txt"), "implementation": implementation_hashes()}
    if (evidence / "identity.json").exists():
        if json.loads((evidence / "identity.json").read_text()) != identity:
            raise ValueError("Cannot change a resumable rollout's model, effort or policy")
    else: save(evidence / "identity.json", identity)
    if ep.state()["status"] == "terminated": return ep.observation()
    cfg = isolation.configuration(runtime, evidence, overrides)
    async with AsyncCodex(cfg) as client:
        thread_path = evidence / "thread.json"
        if thread_path.exists():
            from openai_codex.api import AsyncThread
            thread = AsyncThread(client, json.loads(thread_path.read_text())["thread_id"])
        else:
            if (evidence / "thread-started.json").exists():
                raise RuntimeError("Unresolved thread creation; inspect evidence")
            save(evidence / "thread-started.json", identity)
            thread = await sdk.start_thread(client, model, runtime, POLICY)
            save(thread_path, {"thread_id": thread.id})
        index = 0
        feedback = {"task": (root / "input/TASK.txt").read_text(), "episode": ep.observation()}
        while ep.state()["status"] == "active":
            prefix = evidence / f"turn-{index:04d}"
            request = {"prompt": json.dumps(feedback), "schema": ACTION_SCHEMA}
            # Save every request/receipt and refuse automatic retries of uncertain calls.
            response = Path(str(prefix) + ".response.json")
            if response.exists():
                answer = json.loads(response.read_text())
            else:
                events_path = Path(str(prefix) + ".events.jsonl")
                if Path(str(prefix) + ".started.json").exists():
                    raise RuntimeError("Unfinished model turn: review raw events; do not resubmit")
                save(Path(str(prefix) + ".request.json"), {**request, **identity})
                save(Path(str(prefix) + ".started.json"), {"thread_id": thread.id})
                records = []
                with events_path.open("x") as stream:
                    handle = await thread.turn(request["prompt"], effort=effort, summary="none", output_schema=ACTION_SCHEMA)
                    save(Path(str(prefix) + ".turn.json"), {"thread_id": thread.id, "turn_id": handle.id})
                    async for event in handle.stream():
                        record = {"method": event.method, "params": event.payload.model_dump(mode="json", by_alias=True)}
                        stream.write(json.dumps(record) + "\n"); stream.flush(); records.append(record)
                        isolation.guard_event(record)
                from pose_contacts_llm import answer as extract
                answer = extract(records)
                answer["events_sha256"] = digest(events_path)
                save(response, answer)
            if digest(Path(str(prefix) + ".events.jsonl")) != answer["events_sha256"]:
                raise RuntimeError("Saved model evidence changed")
            try: action = decode(answer["text"])
            except ValueError as e: action = {"type": "invalid", "error": str(e)}
            feedback = await asyncio.to_thread(ep.action, f"sdk-{index:04d}", action)
            save(Path(str(prefix) + ".feedback.json"), feedback)
            index += 1
    save(evidence / "completion.json", ep.observation())
    return ep.observation()


async def audit(root):
    """Two real SDK turns against loopback only; sandbox action between requests."""
    root = Path(root).resolve(); bodies = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); bodies.append(body)
            value = ({"type": "shell", "command": 'cp "$POCKET_INPUT/initial_contacts.json" answer.json', "path": None}
                     if len(bodies) == 1 else {"type": "submit", "command": None, "path": "answer.json"})
            msg = {"type": "message", "id": f"msg_{len(bodies)}", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": json.dumps(value), "annotations": []}]}
            r = {"id": f"resp_{len(bodies)}", "object": "response", "status": "completed", "model": body["model"],
                 "output": [msg], "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                 "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}
            events = [{"type": "response.created", "response": dict(r, status="in_progress", output=[])},
                      {"type": "response.output_item.added", "output_index": 0, "item": msg},
                      {"type": "response.output_item.done", "output_index": 0, "item": msg},
                      {"type": "response.completed", "response": r}]
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for event in events: self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    overrides = {"model_provider": "local_probe", "forced_login_method": "chatgpt",
        "model_providers.local_probe.name": "Offline pocket audit",
        "model_providers.local_probe.base_url": f"http://127.0.0.1:{server.server_port}/v1",
        "model_providers.local_probe.wire_api": "responses",
        "model_providers.local_probe.requires_openai_auth": False,
        "model_providers.local_probe.supports_websockets": False,
        "model_providers.local_probe.request_max_retries": 0,
        "model_providers.local_probe.stream_max_retries": 0}
    try:
        await run(root, overrides=overrides)
        assert len(bodies) == 2
        for b in bodies:
            assert b["model"] == "gpt-6-astra" and b["reasoning"]["effort"] == "high"
            assert not b.get("tools")
            text = json.dumps(b)
            for forbidden in ["AGENTS.md", "Global compute access", "crystal_interactions", "pdb_id", "ccd_atom_names"]:
                assert forbidden not in text, forbidden
            assert b["text"]["format"]["schema"] == ACTION_SCHEMA
            developers = [m for m in b["input"] if m.get("role") == "developer"]
            assert developers
            assert all(len(m["content"]) == 1 and m["content"][0]["type"] == "input_text"
                       and m["content"][0]["text"].strip() == POLICY.strip()
                       for m in developers)
        assert '"role": "assistant"' in json.dumps(bodies[1])
        assert Episode(root).state()["termination_reason"] == "submitted"
        save(root / "audit/result.json", {"status": "PASS", "mock_requests": len(bodies),
             "inference_calls": 0, "persistent_thread": True, "sandbox_actions": 1,
             "implementation": implementation_hashes(), "model": "gpt-6-astra", "effort": "high"})
    finally:
        save(root / "audit/wire-bodies.json", bodies); server.shutdown(); server.server_close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "audit"]); p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--model", default="gpt-6-astra"); p.add_argument("--effort", default="high")
    p.add_argument("--audit-report", type=Path)
    a = p.parse_args()
    if a.command == "audit": asyncio.run(audit(a.episode))
    else:
        if not a.audit_report: p.error("run requires --audit-report from the offline SDK audit")
        report = json.loads(a.audit_report.read_text())
        if report.get("status") != "PASS" or report.get("implementation") != implementation_hashes():
            p.error("Audit missing or stale; run a new offline audit for this implementation")
        if (a.model, a.effort) != (report["model"], report["effort"]):
            p.error("This wire audit covers gpt-6-astra/high; audit changes before using them")
        print(json.dumps(asyncio.run(run(a.episode, a.model, a.effort))))


if __name__ == "__main__": main()
