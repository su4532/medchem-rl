"""Inspect actual CLI request serialization against a local, non-inference stub."""
import json
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from codex_client import RUNTIME, VERSION, command, sha


def audit():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            # Never save headers. This mock provider explicitly requires no auth.
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Intentional local request inspection; no inference."}}')

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="medchem-audit-") as directory:
            schema = Path(directory) / "schema.json"
            schema.write_text(json.dumps({"type": "object", "properties": {"ok": {"type": "boolean"}},
                                          "required": ["ok"], "additionalProperties": False}))
            config = {"model_provider": "local_probe", "model_providers.local_probe.name": "Tool inventory probe",
                "model_providers.local_probe.base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "model_providers.local_probe.wire_api": "responses",
                "model_providers.local_probe.requires_openai_auth": False,
                "model_providers.local_probe.supports_standalone_web_search": True,
                "model_providers.local_probe.request_max_retries": 0,
                "model_providers.local_probe.stream_max_retries": 0}
            result = subprocess.run(command(schema, extra_config=config), input='Return {"ok":true}.',
                text=True, cwd=directory, capture_output=True, timeout=60)
    finally:
        server.shutdown()
        server.server_close()
    if len(bodies) != 1 or result.returncode == 0:
        raise ValueError("Expected one request and deliberate mock rejection")
    body = bodies[0]
    tools = body.get("tools", []) + [tool for item in body["input"] if item["type"] == "additional_tools"
                                     for tool in item.get("tools", [])]
    if tools:
        raise ValueError("Codex still offers tools")
    executable = shutil.which("codex")
    version = subprocess.check_output([executable, "--version"], text=True).strip()
    if version != VERSION:
        raise ValueError("Unsupported version")
    runtime = {"version": version, "executable_sha256": sha(executable),
               "files": {name: sha(RUNTIME / name) for name in
                         ("settings.json", "model-catalog.json", "instructions.txt")}}
    (RUNTIME / "audited-request.json").write_text(json.dumps(body, indent=2) + "\n")
    report = {"runtime": runtime, "offered_tool_count": 0,
              "request_sha256": sha(RUNTIME / "audited-request.json"),
              "request_model": body["model"], "inference_calls": 0,
              "method": "Actual CLI request captured by a local mock Responses provider; no credentials used by mock.",
              "limitation": "Mock verifies client serialization. Live probe and each production transcript are separately checked for tool events; live server internals are not observable."}
    (RUNTIME / "isolation-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"model": body["model"], "offered_tools": 0}))


if __name__ == "__main__":
    audit()
