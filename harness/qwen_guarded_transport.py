"""Prepared conservative Qwen transport; NOT enabled in the frozen run.

At most four concurrent requests. A transport failure opens a shared circuit
and requires review; there are no automatic retries. Existing recorded answers
are returned unchanged. Serialization and normalization reuse frozen helpers.
"""
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from benchmark import digest, save
from frontier_extension import QWEN, ENDPOINT, key, normalize_qwen, InfrastructureError, ModelFailure, payload
from frontier_qwen_stream import stream_payload, assemble

SLOTS = threading.BoundedSemaphore(4)


def call(root, request, prefix, *, opener=None):
    response_path = Path(str(prefix) + '.response.json')
    if response_path.exists():
        return json.loads(response_path.read_text())
    circuit = root.parent / 'QWEN_CIRCUIT_OPEN.json'
    with SLOTS:
        if circuit.exists():
            raise InfrastructureError('Qwen circuit is open; review before resuming')
        if list(prefix.parent.glob(prefix.name + '.attempt-*')):
            raise InfrastructureError('Existing unanswered attempt requires individual review')
        expected = stream_payload(request, root / 'runtime')
        save(Path(str(prefix) + '.wire.json'), payload(request, root / 'runtime'))
        stem = str(prefix) + '.attempt-0'
        wire, sse, raw_path = [Path(stem + suffix) for suffix in ['.wire.json', '.sse', '.raw.json']]
        save(wire, expected)
        secret = key()
        req = urllib.request.Request(ENDPOINT, data=json.dumps(expected, ensure_ascii=False).encode(),
            headers={'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
        start = time.monotonic()
        status, first_chunk, request_id, body, error = 0, None, None, None, None
        try:
            with (opener or urllib.request.urlopen)(req, timeout=600) as response:
                status = response.status
                request_id = response.headers.get('x-request-id')
                with sse.open('x') as output:
                    for line in response:
                        if first_chunk is None:
                            first_chunk = time.monotonic() - start
                        output.write(line.decode().replace(secret, '[redacted]'))
                        output.flush()
        except urllib.error.HTTPError as exc:
            status = exc.code
            body = exc.read().decode(errors='replace').replace(secret, '[redacted]')
            request_id = exc.headers.get('x-request-id')
        except Exception as exc:
            # Include malformed/abrupt stream reads; retain the partial bytes
            # and open the circuit instead of allowing another request.
            error = type(exc).__name__
        receipt = dict(status_code=status, attempt=0, streaming=True,
            elapsed_seconds=time.monotonic() - start, first_chunk_seconds=first_chunk,
            request_id=request_id, wire_sha256=digest(wire), transport_error=error)
        if sse.exists():
            receipt['sse_sha256'] = digest(sse)
        if body is not None:
            raw_path.write_text(body)
            receipt['raw_sha256'] = digest(raw_path)
        save(Path(stem + '.receipt.json'), receipt)
        if status in (400, 403) and any(s in (body or '').lower() for s in ['content_filter', 'usage policy', 'safety policy']):
            raise ModelFailure('Provider policy rejection', 'provider_rejection')
        try:
            if status != 200 or error:
                raise InfrastructureError(f'Qwen transport failure: HTTP {status}, error={error}; no automatic retry')
            raw = assemble(sse.read_text(), QWEN)
        except Exception as exc:
            # Exclusive creation preserves the first failure when several calls
            # already in flight fail together. No waiting request passes it.
            try:
                with circuit.open('x') as f:
                    json.dump(dict(unix=time.time(), prefix=str(prefix), status_code=status,
                                   error=str(exc), automatic_retries=0), f, indent=2)
            except FileExistsError:
                pass
            raise
        save(raw_path, raw)
        receipt['raw_sha256'] = digest(raw_path)
        save(Path(stem + '.receipt.json'), receipt)
        normalized, finish = normalize_qwen(raw)
        rec = dict(response=normalized, transport=dict(route='allen_school_free_llmproxy',
            requested_model=QWEN, requested_effort='native', returned_model=QWEN,
            tool_events=0, attempt=0, streaming=True, elapsed_seconds=receipt['elapsed_seconds'],
            finish_reason=finish, raw_sha256=digest(raw_path), sse_sha256=digest(sse),
            reasoning_characters=len(raw['choices'][0]['message']['reasoning_content'])))
        save(response_path, rec)
        return rec
