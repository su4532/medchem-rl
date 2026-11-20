"""Offline official-SDK wire audit for the exact-jump two-stage protocol."""
from __future__ import annotations

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from benchmark import digest, save
import exact_jump_codex as codex
from exact_jump_benchmark import MODELS, pilot_manifest, source_paths
from exact_jump_protocol import (ExactJumpEpisode, POLICY_INSTRUCTIONS, branch_decision,
    branch_public, render_input, selection_decision, selection_public, tools)


async def audit(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = out / "runtime"
    codex.prepare_runtime(runtime)
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            save(out / "request-bodies.json", bodies)
            text = [item for item in body["input"] if item.get("role") == "user"][-1]["content"][0]["text"]
            state = json.loads(text.split("```json\n", 1)[1].rsplit("\n```", 1)[0])
            stage = state["stage"]
            offered = [tool for item in body["input"] if item.get("type") == "additional_tools"
                       for namespace in item["tools"] if namespace.get("name") == "medchem"
                       for tool in namespace["tools"]]
            if stage == "branch":
                option = state["branch_options"][0]
                args = dict(branch_compound_id=option["compound_id"],
                            exact_jumps=option["available_exact_jumps"][-1],
                            rationale="OFFLINE_BRANCH_RATIONALE")
                name = "branch"
            else:
                args = dict(compound_id=state["available_choices"][0]["id"],
                            rationale="OFFLINE_SELECTION_RATIONALE")
                name = "assay"
            assert name in {tool["name"] for tool in offered}
            index = len(bodies)
            output = [dict(type="reasoning", id=f"rs_{index}", summary=[],
                           encrypted_content=f"OFFLINE_OPAQUE_{index}"),
                      dict(type="function_call", id=f"fc_{index}", call_id=f"call_{index}",
                           name=name, namespace="medchem", arguments=json.dumps(args), status="completed")]
            response = dict(id=f"resp_{index}", object="response", status="completed", model=body["model"],
                output=output, usage=dict(input_tokens=100 + index, output_tokens=30,
                    total_tokens=130 + index, input_tokens_details=dict(cached_tokens=0),
                    output_tokens_details=dict(reasoning_tokens=10)))
            events = [dict(type="response.created", response=dict(response, status="in_progress", output=[]))]
            for position, item in enumerate(output):
                events.extend([dict(type="response.output_item.added", output_index=position, item=item),
                               dict(type="response.output_item.done", output_index=position, item=item)])
            events.append(dict(type="response.completed", response=response))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in events:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    overrides = {"model_provider": "local_probe", "forced_login_method": "chatgpt",
        "model_providers.local_probe.name": "Offline exact jump audit",
        "model_providers.local_probe.base_url": f"http://127.0.0.1:{server.server_port}/v1",
        "model_providers.local_probe.wire_api": "responses",
        "model_providers.local_probe.requires_openai_auth": False,
        "model_providers.local_probe.supports_websockets": False,
        "model_providers.local_probe.request_max_retries": 0,
        "model_providers.local_probe.stream_max_retries": 0}
    reports = []
    try:
        row = next(iter(pilot_manifest()["environments"].values()))
        for model in MODELS:
            ep = ExactJumpEpisode(row)
            first = branch_public(ep, [])
            response = await codex.call(runtime, out / model / "branch", first, model,
                                        overrides, timeout=45, effort="high")
            branch = branch_decision(response["calls"], ep)
            second = selection_public(ep, [], branch)
            response2 = await codex.call(runtime, out / model / "selection", second, model,
                                         overrides, timeout=45, effort="high")
            selected = selection_decision(response2["calls"], ep, branch)
            transition = ep.assay(branch["branch_compound_id"], branch["exact_jumps"], selected["compound_id"])
            reports.append(dict(model=model, exact_jumps=branch["exact_jumps"],
                                candidates=len(second["available_choices"]),
                                measured_result=transition["measurement"]))
        assert len(bodies) == 4
        for body in bodies:
            assert body["reasoning"]["effort"] == "high"
            assert not body.get("previous_response_id")
            text = json.dumps(body)
            assert "AGENTS.md" not in text and "OFFLINE_OPAQUE" not in text
            messages = [item for item in body["input"] if item.get("type") == "message"]
            assert messages[-1]["role"] == "user"
            assert any(item["content"] == [dict(type="input_text", text=POLICY_INSTRUCTIONS)]
                       for item in messages[:-1])
            namespaces = [item for item in body["input"] if item.get("type") == "additional_tools"]
            assert len(namespaces) == 1
            stage_text = messages[-1]["content"][0]["text"]
            stage = "branch" if '"stage": "branch"' in stage_text else "selection"
            actual = namespaces[0]["tools"][0]["tools"]
            assert [item["name"] for item in actual] == [item["name"] for item in tools(stage)]
        save(out / "audit.json", dict(status="PASS", inference_calls=0,
            conditions=[dict(model=model, effort="high") for model in MODELS],
            source_files={str(path): digest(path) for path in source_paths()},
            sdk_executable_sha256=digest(codex.base.sdk.executable()),
            fresh_threads=4, wire_requests=4, reports=reports,
            assertions=dict(exact_distance=True, intermediates_unmeasured=True,
                            stage_specific_tools=True, prior_hidden_reasoning=0,
                            inherited_instructions=0)))
        print(json.dumps(dict(status="PASS", output=str(out), requests=4)))
    finally:
        save(out / "request-bodies.json", bodies)
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(audit(args.output))
