"""Isolated official AsyncCodex calls with exact, validated wire evidence.

The loopback broker forwards unmodified JSON to the existing Codex backend.
Authentication headers stay in memory; neither credentials nor headers are saved.
Every stage/attempt starts a fresh durable thread. Uncertain calls are not retried.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openai_codex import AsyncCodex, ApprovalMode, CodexConfig, Sandbox
from openai_codex.client import _resolve_codex_bin

from protocol import REPO, SYSTEM, canonical, digest, render, save, forward_wire, cache_key

MODEL, EFFORT = "gpt-6-astra", "high"
UPSTREAM = "https://chatgpt.com/backend-api/codex/responses"


class Admission:
    """One shared upstream admission clock; honor explicit provider rejection."""
    lock = threading.Lock()
    next_allowed = 0.0
    cooldown_until = 0.0

    @classmethod
    def wait(cls):
        while True:
            with cls.lock:
                now = time.monotonic()
                delay = max(cls.next_allowed, cls.cooldown_until)-now
                if delay <= 0 and shutil.disk_usage(REPO).free >= 4*1024**3:
                    cls.next_allowed = now+1.0
                    return
            time.sleep(min(max(delay, .1), 1.0))

    @classmethod
    def rejected(cls, retry_after):
        delay = 60.0
        if retry_after:
            try:
                advised = float(retry_after)
            except ValueError:
                advised = parsedate_to_datetime(retry_after).timestamp()-time.time()
            delay = max(delay, advised)
        with cls.lock:
            cls.cooldown_until = max(cls.cooldown_until, time.monotonic()+delay)
        return delay


def isolated_home():
    home = Path(os.environ.get("CODEX_HOME", "")).resolve()
    marker = home / "benchmark-state.json"
    if (not marker.is_file() or json.loads(marker.read_text()).get("inherit_instructions") is not False
            or home == (Path.home() / ".codex").resolve()
            or any((home / n).exists() for n in ("AGENTS.md", "AGENTS.override.md"))):
        raise RuntimeError("Use isolated_codex.py --exclude-instructions --freeze-config")
    return home


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError("Saved evidence differs: " + str(path))
    else:
        save(path, value)


def prepare_runtime(runtime):
    isolated_home()
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "empty").mkdir(exist_ok=True)
    template = REPO / "gepa_elite_recall5_20261202_v2"
    settings = json.loads((template / "reviewer-settings.json").read_text())
    catalog = json.loads((template / "reviewer-model-catalog.json").read_text())
    if not any(m["slug"] == MODEL for m in catalog["models"]):
        raise RuntimeError("Requested Astra model missing from runtime catalog")
    immutable(runtime / "model-catalog.json", catalog)
    settings.update(model_catalog_json=str(runtime / "model-catalog.json"),
                    model_reasoning_effort=EFFORT, model_reasoning_summary="none")
    immutable(runtime / "settings.json", settings)
    path = runtime / "instructions.txt"
    if path.exists() and path.read_text() != SYSTEM + "\n":
        raise RuntimeError("Policy instructions changed")
    path.write_text(SYSTEM + "\n")


def validate_wire(body, value):
    if body.get("model") != MODEL or body.get("reasoning", {}).get("effort") != EFFORT:
        raise ValueError("Model/effort mismatch")
    if body.get("tools") or body.get("previous_response_id"):
        raise ValueError("Unexpected tools or continuation")
    messages = [x for x in body["input"] if x.get("type") == "message"]
    # This app-server emits the explicit base policy both as base instructions
    # and as a developer message. Accept only exact repetitions of our policy;
    # additional or altered instruction text still fails before forwarding.
    policy_count = sum(x.get("role") == "developer" for x in messages)
    if policy_count not in (1, 2):
        raise ValueError("Unexpected policy message count")
    expected = [("developer", SYSTEM)]*policy_count + [("user", render(value))]
    if [(x["role"], x["content"]) for x in messages] != [
            (role, [dict(type="input_text", text=text)]) for role, text in expected]:
        raise ValueError("Unexpected inherited instructions or altered public observation")
    others = [x for x in body["input"] if x.get("type") != "message"]
    if any(x != dict(type="configuration_update", reasoning=dict(effort=EFFORT)) for x in others):
        raise ValueError("Unexpected context, tools, or hidden reasoning")


def mock_response(body):
    texts=[x['content'][0]['text'] for x in body['input'] if x.get('type')=='message']
    state=next(v for text in reversed(texts) if text.startswith('{') and (v:=json.loads(text)).get('record')=='current_state')
    action=dict(action='assay',compound_id=state['available_choices'][0]['compound_id'],rationale='Measure this legal frontier endpoint.')
    item = dict(type="message", id="msg_audit", role="assistant", status="completed",
                content=[dict(type="output_text", text=canonical(action), annotations=[])])
    reason = dict(type="reasoning", id="rs_audit", summary=[], encrypted_content="CATALOG_AUDIT_PRIVATE_REASONING")
    response = dict(id="resp_audit", object="response", status="completed", model=MODEL, output=[reason, item],
                    usage=dict(input_tokens=2000, output_tokens=40, total_tokens=2040,
                               input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=10)))
    events = [dict(type="response.created", response=dict(response, status="in_progress", output=[]))]
    for i, x in enumerate(response["output"]):
        events.extend([dict(type="response.output_item.added", output_index=i, item=x),
                       dict(type="response.output_item.done", output_index=i, item=x)])
    events.append(dict(type="response.completed", response=response))
    return "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()


class Broker:
    def __init__(self, directory, value, mock=False):
        self.count, self.errors = 0, []
        self.upstream_attempts = []
        self.auth_rejections = []
        self.accepted = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_):
                pass

            def do_POST(self):
                owner.count += 1
                try:
                    if (owner.count != 1+len(owner.auth_rejections) or owner.count>3 or owner.accepted
                            or self.path != "/backend-api/codex/responses"):
                        raise ValueError("Unexpected path or repeated delivery")
                    if self.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Compressed wire request")
                    raw = self.rfile.read(int(self.headers["Content-Length"]))
                    body = json.loads(raw)
                    validate_wire(body, value)
                    if owner.count==1:
                        immutable(directory / "sdk-wire-request.json", body)
                    else:
                        immutable(directory/f'auth-redelivery-{owner.count}-sdk-wire-request.json',body)
                    # After a definite 401 the SDK may regenerate transport IDs.
                    # Retain its new receipt but resend the exact audited first
                    # upstream payload with the SDK's refreshed auth headers.
                    forwarded=forward_wire(json.loads((directory/'sdk-wire-request.json').read_text()),value)
                    immutable(directory/'upstream-wire-request.json',forwarded)
                    forwarded_bytes=json.dumps(forwarded,ensure_ascii=False,separators=(',',':')).encode()
                    (directory / "upstream-wire-request.bin").write_bytes(forwarded_bytes)
                    immutable(directory / "wire-validation.json", dict(status="PASS", model=MODEL, effort=EFFORT,
                        full_observation_preserved=True, inherited_instructions=False, tools=0,
                        full_frontier_entries=len(value['available_choices']),text_preserved=True,
                        current_state_role='developer',cache_key=cache_key(value),
                        upstream_request_sha256=digest(directory / "upstream-wire-request.bin")))
                    if mock:
                        save(directory / "upstream-attempts.json", [])
                        response_bytes = mock_response(forwarded)
                        owner.accepted=True
                        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                        with (directory / "upstream-response.sse").open("xb") as out:
                            out.write(response_bytes)
                        self.wfile.write(response_bytes)
                        return

                    class NoRedirect(urllib.request.HTTPRedirectHandler):
                        def redirect_request(self, *_args, **_kwargs):
                            return None

                    headers = {k: v for k, v in self.headers.items() if k.lower() not in
                               {"host", "content-length", "connection", "content-encoding", "accept-encoding",'session-id','session_id'}}
                    headers["Accept-Encoding"] = "identity"
                    headers['session-id']=cache_key(value)
                    immutable(directory/'cache-routing.json',dict(cache_key=cache_key(value),authentication_values_persisted=False))
                    request = urllib.request.Request(UPSTREAM, data=forwarded_bytes, headers=headers)
                    upstream_response = None
                    for attempt in range(1, 7):
                        Admission.wait()
                        entry = dict(attempt=attempt, started=time.time(), request_sha256=digest(directory / "upstream-wire-request.bin"))
                        owner.upstream_attempts.append(entry)
                        save(directory / "upstream-attempts.json", owner.upstream_attempts)
                        try:
                            upstream_response = urllib.request.build_opener(NoRedirect()).open(request, timeout=900)
                            entry.update(status=upstream_response.status, accepted=time.time())
                            save(directory / "upstream-attempts.json", owner.upstream_attempts)
                            break
                        except urllib.error.HTTPError as exc:
                            if exc.code != 429:
                                raise
                            retry_after = exc.headers.get("Retry-After")
                            entry.update(status=429, rejected=time.time(), body=exc.read(8192).decode(errors="replace"),
                                headers={k:v for k,v in exc.headers.items() if k.lower()=="retry-after" or k.lower().startswith("x-ratelimit-")})
                            delay = Admission.rejected(retry_after)
                            entry['global_backoff_seconds'] = delay
                            save(directory / "upstream-attempts.json", owner.upstream_attempts)
                            if attempt == 6 or delay > 300:
                                raise RuntimeError("Explicit 429 admission retries exhausted; preserve incomplete request")
                    if upstream_response is None:
                        raise RuntimeError("No accepted upstream response")
                    with upstream_response as response:
                        owner.accepted=True
                        self.send_response(response.status)
                        self.send_header("Content-Type", response.headers.get("Content-Type", "text/event-stream"))
                        self.end_headers()
                        with (directory / "upstream-response.sse").open("xb") as out:
                            while chunk := response.read1(65536):
                                out.write(chunk); out.flush()
                                self.wfile.write(chunk); self.wfile.flush()
                except Exception as exc:
                    detail = dict(type=type(exc).__name__, status=getattr(exc, "code", None))
                    if isinstance(exc, ValueError):
                        detail["message"] = str(exc)
                    if isinstance(exc, urllib.error.HTTPError):
                        detail["response"] = exc.read(8192).decode(errors="replace")
                        if exc.code==401:
                            # A definitive auth rejection is safe to return to the
                            # official SDK for its normal credential refresh.
                            owner.auth_rejections.append(detail)
                            save(directory/'auth-rejections.json',owner.auth_rejections)
                            body_bytes=detail['response'].encode()
                            self.send_response(401)
                            self.send_header('Content-Type','application/json')
                            self.send_header('Content-Length',str(len(body_bytes)))
                            self.end_headers();self.wfile.write(body_bytes)
                            return
                    owner.errors.append(detail)
                    save(directory / "forwarding-errors.json", owner.errors)
                    self.send_error(502, "Observation broker failed; inspect saved receipts")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.overrides = {
            "model_provider": "catalog_broker", "features.enable_request_compression": False,
            "model_providers.catalog_broker.name": "OpenAI",
            "model_providers.catalog_broker.base_url": f"http://127.0.0.1:{self.server.server_port}/backend-api/codex",
            "model_providers.catalog_broker.wire_api": "responses",
            "model_providers.catalog_broker.requires_openai_auth": not mock,
            "model_providers.catalog_broker.supports_websockets": False,
            "model_providers.catalog_broker.request_max_retries": 0,
            "model_providers.catalog_broker.stream_max_retries": 0,
        }

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.worker.join(timeout=2)


async def call(runtime, directory, value, *, mock=False):
    home = isolated_home()
    directory.mkdir(parents=True, exist_ok=True)
    request = dict(model=MODEL, effort=EFFORT, input=value, input_text=render(value), offline_mock=mock)
    immutable(directory / "request.json", request)
    if (directory / "response.json").exists():
        result = json.loads((directory / "response.json").read_text())
        for name, expected in result["evidence_sha256"].items():
            if digest(directory / name) != expected:
                raise RuntimeError("Saved response evidence changed: " + name)
        validate_wire(json.loads((directory / "sdk-wire-request.json").read_text()), value)
        return result
    if (directory / "started.json").exists():
        raise RuntimeError("Uncertain SDK attempt requires evidence review; no automatic resubmission")
    save(directory / "started.json", dict(time=time.time()))
    broker = Broker(directory, value, mock)
    settings = json.loads((runtime / "settings.json").read_text())
    settings.update(broker.overrides)
    args = [str(_resolve_codex_bin(CodexConfig()))]
    for key, x in settings.items():
        args += ["-c", key + "=" + json.dumps(x)]
    args += ["app-server", "--listen", "stdio://"]
    config = CodexConfig(launch_args_override=tuple(args), cwd=str(runtime / "empty"),
        env={k: "" for k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")},
        client_name="medchem_astra_frontier_sweep", client_title="Astra high full-frontier comparison")
    events, began = [], time.monotonic()
    try:
        async with AsyncCodex(config) as client:
            thread = await client.thread_start(model=MODEL, approval_mode=ApprovalMode.deny_all,
                sandbox=Sandbox.read_only, cwd=str(runtime / "empty"), ephemeral=False,
                base_instructions=SYSTEM, developer_instructions="", service_tier="priority")
            metadata = (await thread.read(include_turns=False)).thread
            rollout = Path(metadata.path).resolve()
            if not rollout.is_relative_to(home):
                raise RuntimeError("Thread escaped isolated state")
            save(directory / "thread.json", dict(thread_id=thread.id, rollout_path=str(rollout)))
            with (directory / "events.jsonl").open("x") as out:
                turn = await thread.turn(render(value), effort=EFFORT, summary="none")
                save(directory / "turn.json", dict(thread_id=thread.id, turn_id=turn.id))
                async with asyncio.timeout(1000):
                    async for event in turn.stream():
                        record = dict(method=event.method, params=event.payload.model_dump(mode="json", by_alias=True))
                        out.write(json.dumps(record) + "\n"); out.flush(); events.append(record)
                        if event.method in ("model/rerouted", "thread/compacted"):
                            raise RuntimeError("Model rerouting or compaction changes the protocol")
            await thread.read(include_turns=True)
            shutil.copy2(rollout, directory / "rollout.jsonl")
        completed = [e["params"]["turn"] for e in events if e["method"] == "turn/completed"]
        items = [e["params"]["item"] for e in events if e["method"] == "item/completed"]
        usage = [e["params"]["tokenUsage"] for e in events if e["method"] == "thread/tokenUsage/updated"]
        if len(completed) != 1 or completed[0]["status"] != "completed" or not usage:
            raise RuntimeError("Incomplete SDK response; preserve as infrastructure interruption")
        if any(x["type"] not in ("userMessage", "agentMessage", "reasoning") for x in items):
            raise RuntimeError("Unexpected tool activity")
        answers = [x for x in items if x["type"] == "agentMessage"]
        if len(answers) != 1 or broker.count != 1+len(broker.auth_rejections) or broker.errors:
            raise RuntimeError("Unexpected response or forwarding count")
        paths = ("sdk-wire-request.json", "upstream-wire-request.json", "upstream-wire-request.bin", "upstream-response.sse", "events.jsonl", "rollout.jsonl", "upstream-attempts.json", "wire-validation.json")
        paths+=tuple(p.name for p in directory.glob('auth-*.json'))
        result = dict(text=answers[0]["text"], usage=usage[-1], elapsed_seconds=time.monotonic()-began,
                      thread_id=thread.id, application_retries=0,
                      rejected_429_attempts=sum(a.get('status')==429 for a in broker.upstream_attempts),
                      sdk_auth_rejections=len(broker.auth_rejections),
                      evidence_sha256={p: digest(directory / p) for p in paths})
        save(directory / "response.json", result)
        return result
    finally:
        await asyncio.to_thread(broker.close)
