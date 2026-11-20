"""Triplicate-only, individually reviewed startup interruption recovery.

Every retry invokes the original Codex command, including workspace policy
loading. This adapter never bypasses configuration, authentication or policy.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import frontier_codex as codex
from benchmark import digest, save

CONFIG_UNAVAILABLE = 'Error: Failed to load cloud config bundle (workspace-managed policies).'
ROUTING_UNAVAILABLE = 'workspace routing discovery failed'
ROUTING_FALLBACK = 'Falling back from WebSockets to HTTPS transport. workspace routing discovery failed'
TOKEN_REVOKED = 'Your access token could not be refreshed because you have since logged out or signed in to another account. Please sign in again.'
MISSING_AUTH = re.compile(r'unexpected status 401 Unauthorized: Missing bearer or basic authentication in header, url: (?:https|wss)://api\.openai\.com/v1/responses, cf-ray: [A-Za-z0-9-]+(?:, request id: req_[A-Za-z0-9]+)?')


def authentication_error(message):
    if message == TOKEN_REVOKED or MISSING_AUTH.fullmatch(message):return True
    if message.startswith('Falling back from WebSockets to HTTPS transport. '):
        return bool(MISSING_AUTH.fullmatch(message.removeprefix('Falling back from WebSockets to HTTPS transport. ')))
    match = re.fullmatch(r'Reconnecting\.\.\. \d+/\d+ \((.*)\)', message)
    return bool(match and MISSING_AUTH.fullmatch(match[1]))


def recovery_attempts(runtime, request, prefix):
    marker = Path(str(prefix) + '.codex-interruption-recovery.json')
    if not marker.exists():
        return set()
    review = json.loads(marker.read_text())
    if (review['version'], review['cause']) not in {
        ('reviewed-codex-startup-interruption-v1', 'local_clamshell_sleep'),
        ('reviewed-codex-account-interruption-v1', 'account_switch_and_runner_exit')}:
        raise ValueError('Unrecognized Codex interruption review')
    request_path = Path(str(prefix) + '.request.json')
    if digest(request_path) != review['request_sha256'] or json.loads(request_path.read_text()) != request:
        raise ValueError('Reviewed Codex request changed')
    attempts = set(); completed = set(); reviewed = set()
    for entry in review['interrupted_attempts']:
        i = entry['attempt']
        if not isinstance(i, int) or i < 0 or i in reviewed:
            raise ValueError('Invalid reviewed Codex attempt')
        reviewed.add(i)
        stem = str(prefix) + f'.attempt-{i}'
        for suffix in ('receipt.json', 'events.jsonl', 'stderr.txt', 'command.json'):
            if digest(Path(stem + '.' + suffix)) != entry['sha256'][suffix]:
                raise ValueError('Reviewed Codex evidence changed')
        receipt = json.loads(Path(stem + '.receipt.json').read_text())
        process_absent = (receipt['returncode'] is None and receipt.get('process_absent') is True
                          and receipt.get('elapsed_seconds') is None)
        if receipt['returncode'] != 1 and not process_absent:
            raise ValueError('Only failed Codex startup attempts can be retried')
        if process_absent and entry['kind'] not in ('completed_without_process_receipt','process_exit_without_answer'):
            raise ValueError('Unknown process status requires an explicit process review')
        args = json.loads(Path(stem + '.command.json').read_text())
        schema = args[args.index('--output-schema') + 1]
        if args != codex.command(runtime, schema, request['model'], request['reasoning']['effort']):
            raise ValueError('Reviewed Codex command differs')
        events = [json.loads(s) for s in Path(stem + '.events.jsonl').read_text().splitlines()]
        if entry['kind'] == 'completed_without_process_receipt':
            if not process_absent:raise ValueError('Missing explicit unknown process status')
            # Validate the completed answer/usage/tool contract. None remains
            # the recorded exit status; no successful process exit is invented.
            codex.parse_completed_events(events, None)
            if sum(e['type']=='turn.completed' for e in events)!=1:raise ValueError('Missing completed turn')
            completed.add(i)
        elif entry['kind'] == 'process_exit_without_answer':
            if not process_absent or [e['type'] for e in events] != ['thread.started','turn.started']:
                raise ValueError('Not a reviewed unanswered process exit')
        elif entry['kind'] == 'authentication_unavailable':
            if receipt['returncode'] != 1 or sum(e['type']=='turn.failed' for e in events)!=1:
                raise ValueError('Missing failed authentication turn')
            for e in events:
                if e['type'] in ('thread.started','turn.started'):continue
                message = e.get('message') if e['type']=='error' else e.get('error',{}).get('message') if e['type']=='turn.failed' else e.get('item',{}).get('message') if e['type']=='item.completed' and e.get('item',{}).get('type')=='error' else None
                if not isinstance(message,str) or not authentication_error(message):
                    raise ValueError('Model output or non-authentication event cannot be skipped')
        elif entry['kind'] == 'cloud_config_unavailable':
            if events or Path(stem + '.stderr.txt').read_text().strip() != CONFIG_UNAVAILABLE:
                raise ValueError('Not the exact empty startup failure')
        elif entry['kind'] == 'routing_discovery_unavailable':
            if sum(e['type'] == 'turn.failed' for e in events) != 1:
                raise ValueError('Missing routing failure terminal event')
            for e in events:
                kind = e['type']
                if kind in ('thread.started', 'turn.started'):
                    continue
                if kind == 'turn.failed' and e.get('error') == {'message': ROUTING_UNAVAILABLE}:
                    continue
                if kind == 'error' and (e.get('message') == ROUTING_UNAVAILABLE or
                    re.fullmatch(r'Reconnecting\.\.\. \d+/\d+ \(workspace routing discovery failed\)', e.get('message', ''))):
                    continue
                if kind == 'item.completed' and e.get('item', {}).get('type') == 'error' and e['item'].get('message') == ROUTING_FALLBACK:
                    continue
                raise ValueError('Model output or unknown event in reviewed startup failure')
        else:
            raise ValueError('Unknown Codex startup failure kind')
        if i not in completed:attempts.add(i)
    if not reviewed or reviewed != set(range(max(reviewed) + 1)):
        raise ValueError('Every skipped Codex attempt must be reviewed')
    if completed and (len(completed)!=1 or max(completed)!=max(reviewed)):
        raise ValueError('A completed answer must be the final reviewed attempt')
    return attempts


def require_completed_review(prefix, attempt):
    marker=Path(str(prefix)+'.codex-interruption-recovery.json')
    if not marker.exists():raise ValueError('Unreviewed unknown process exit')
    entries=json.loads(marker.read_text())['interrupted_attempts']
    if not any(e['attempt']==attempt and e['kind']=='completed_without_process_receipt' for e in entries):
        raise ValueError('This completed attempt was not reviewed')


def call(runtime, request, prefix):
    model, effort = request["model"], request["reasoning"]["effort"]
    if model not in codex.MODELS or request["tools"] or request["tool_choice"] != "none":
        raise ValueError("Unsupported model or tool configuration")
    prompt = request["instructions"] + "\n\nPublic episode context:\n" + json.dumps(request["input"], ensure_ascii=False)
    interrupted = recovery_attempts(runtime, request, prefix)
    first = max(interrupted) + 1 if interrupted else 0
    response_path = Path(str(prefix) + ".response.json")
    if response_path.exists():
        return json.loads(response_path.read_text())
    # Retry only transport failures with no completed answer, retaining every attempt.
    # Successful model decisions are never resampled to improve their score.
    for attempt in range(first, first + 3):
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
                args = codex.command(runtime, schema, model, effort)
                save(Path(str(stem) + ".command.json"), args)
                with events_path.open("x") as out, Path(str(stem) + ".stderr.txt").open("x") as err:
                    try:
                        proc = subprocess.run(args, input=prompt, text=True, cwd=directory,
                            stdout=out, stderr=err, env=codex.clean_env(), timeout=codex.TIMEOUT)
                        rc = proc.returncode
                    except subprocess.TimeoutExpired:
                        rc = -1
                receipt = {"returncode": rc, "elapsed_seconds": time.monotonic()-started,
                           "timeout_seconds": codex.TIMEOUT, "attempt": attempt}
                save(receipt_path, receipt)
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        if receipt['returncode'] is None:require_completed_review(prefix,attempt)
        try:
            answer, usage = codex.parse_completed_events(events, receipt["returncode"])
        except ValueError:
            has_answer = any(e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message" for e in events)
            tool_event = any(e.get("type", "").startswith("item.") and e.get("item", {}).get("type") not in
                             {"agent_message", "reasoning", "error"} for e in events)
            text = events_path.read_text() + Path(str(stem) + ".stderr.txt").read_text()
            terminal = any(x in text.lower() for x in ("model_not_found", "invalid_request_error", "unsupported", "not supported"))
            transient = not terminal and (any(x in text.lower() for x in ("429", "rate limit", "timed out", "timeout", "stream disconnected", "502", "503", "connection")) or receipt["returncode"] == -1 or receipt.get("operator_interrupted", False))
            if has_answer or tool_event or not transient or attempt == first + 2:
                raise
            time.sleep(10 * (attempt-first+1))
            continue
        record = {"response": {"status": "completed", "model": None, "usage": usage,
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": answer}]}]},
            "transport": {"route": "codex_cli_chatgpt_sign_in", "requested_model": model,
                "requested_effort": effort, "returned_model": None, "tool_events": 0,
                "elapsed_seconds": receipt["elapsed_seconds"], "attempt": attempt,
                "reconnect_notifications": sum(e.get("type") == "error" and bool(codex.RECONNECT.fullmatch(e.get("message", ""))) for e in events),
                "thread_id": next(e["thread_id"] for e in events if e["type"] == "thread.started")}}
        save(response_path, record)
        return record
    raise RuntimeError("Transport attempts exhausted")

