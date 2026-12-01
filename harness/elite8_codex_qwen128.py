"""Next-run SDK adapter: cacheable history messages and unchanged task text.

SDK 0.168.0 owns authentication, persistent threads, native tools and receipts.
A one-request loopback forwarder supplies message boundaries and stable routing.
Credentials are forwarded in memory only to the existing OpenAI Codex backend.
"""
from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from benchmark import digest, save
import gap95_sdk as sdk
from gap95_cache import cache_key, transform as original_transform
import elite8_qwen128 as qwen
VERSION = "elite8-qwen-complete-user-state-128k-v3"


def transform(body, public, model, effort):
    if model == qwen.MODEL:
        # The SDK uses conventional top-level namespaces for a non-GPT model.
        # Normalize only that framing, then apply the same strict contract.
        if any(x.get('type') == 'additional_tools' for x in body['input']):
            raise ValueError('Unexpected duplicate tool framing')
        body = json.loads(json.dumps(body))
        namespaces = body.pop('tools', None)
        if not namespaces or any(x.get('type') != 'namespace' for x in namespaces):
            raise ValueError('Missing Qwen dynamic-tool namespace')
        body['input'].insert(1, dict(type='additional_tools', tools=namespaces))
    return original_transform(body, public, model, effort)

UPSTREAM = 'https://chatgpt.com/backend-api/codex/responses'
prepare_runtime = sdk.prepare_runtime
require_isolation = sdk.require_isolation


class Forwarder:
    def __init__(self, directory, public, model, effort, *, mock=None):
        self.directory, self.public = directory, public
        self.model, self.effort, self.mock = model, effort, mock
        self.count = 0
        self.errors = []
        self.finished = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.0'

            def log_message(self, *_):
                pass  # Never log authorization headers.

            def do_POST(self):
                owner.count += 1
                if self.path != '/backend-api/codex/responses' or owner.count != 1:
                    self.send_error(409, 'No duplicate or unrelated requests accepted')
                    return
                try:
                    if self.headers.get('Content-Encoding', 'identity') != 'identity':
                        raise ValueError('Unexpected compressed SDK request')
                    raw = self.rfile.read(int(self.headers['Content-Length']))
                    original = json.loads(raw)
                    save(directory / 'sdk-wire-request.json', original)
                    body = transform(original, public, model, effort)
                    save(directory / 'upstream-wire-request.json', body)
                    # Only these two cache-affinity headers are archived. Auth,
                    # account, cookies and other header values are never saved.
                    affinity = cache_key(public, model, effort)
                    headers = {k: v for k, v in self.headers.items()
                               if k.lower() not in {'host', 'content-length', 'connection',
                                                   'content-encoding', 'accept-encoding',
                                                   'session_id', 'session-id'}}
                    headers['session-id'] = affinity
                    headers['Content-Type'] = 'application/json'
                    headers['Accept-Encoding'] = 'identity'
                    save(directory / 'forwarding-receipt.json', dict(
                        version=VERSION, upstream=(qwen.ENDPOINT if model == qwen.MODEL else UPSTREAM) if mock is None else 'offline mock',
                        sdk_session_id=self.headers.get('session-id'), session_id=affinity,
                        thread_id=self.headers.get('thread-id'),
                        authentication_present=bool(self.headers.get('Authorization')),
                        sdk_prompt_cache_key=original.get('prompt_cache_key'),
                        prompt_cache_key=body['prompt_cache_key'], credentials_persisted=False,
                        sdk_request_sha256=digest(directory / 'sdk-wire-request.json'),
                        upstream_request_sha256=digest(directory / 'upstream-wire-request.json')))
                    if model == qwen.MODEL or mock is not None:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.end_headers()
                        def heartbeat():
                            self.wfile.write(b': upstream progress\n\n'); self.wfile.flush()
                        response_bytes = qwen.request(body, directory, mock, heartbeat) if model == qwen.MODEL else mock(body)
                        self.wfile.write(response_bytes)
                        (directory / 'upstream-response.sse').write_bytes(response_bytes)
                        return
                    # Fixed HTTPS destination, normal certificate verification,
                    # no redirects and no automatic inference retries.
                    class NoRedirect(urllib.request.HTTPRedirectHandler):
                        def redirect_request(self, *_args, **_kwargs):
                            return None
                    opener = urllib.request.build_opener(NoRedirect())
                    request = urllib.request.Request(UPSTREAM, data=json.dumps(body).encode(), headers=headers)
                    with opener.open(request, timeout=900) as response:
                        self.send_response(response.status)
                        self.send_header('Content-Type', response.headers.get('Content-Type', 'text/event-stream'))
                        self.end_headers()
                        with (directory / 'upstream-response.sse').open('xb') as receipt:
                            while chunk := response.read1(65536):
                                receipt.write(chunk)
                                receipt.flush()
                                self.wfile.write(chunk)
                                self.wfile.flush()
                except Exception as error:
                    # Exceptions include no request headers; record only safe
                    # status/type here. The SDK receives a generic failure.
                    detail = dict(type=type(error).__name__, status=getattr(error, 'code', None))
                    if isinstance(error, ValueError):
                        detail['message'] = str(error)
                    if isinstance(error, urllib.error.HTTPError):
                        # Backend rejection diagnostics contain no sent headers.
                        detail['response'] = error.read(16384).decode('utf-8', errors='replace')
                    owner.errors.append(detail)
                    save(directory / 'forwarding-errors.json', owner.errors)
                    self.send_error(502, 'Cache forwarder failed; inspect local receipt')
                finally:
                    owner.finished.set()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.worker.start()
        return dict(
            model_provider='cache_forwarder', forced_login_method='chatgpt',
            **{'features.enable_request_compression': False,
               'model_providers.cache_forwarder.name': 'OpenAI',
               'model_providers.cache_forwarder.base_url':
                   f'http://127.0.0.1:{self.server.server_port}/backend-api/codex',
               'model_providers.cache_forwarder.wire_api': 'responses',
               'model_providers.cache_forwarder.requires_openai_auth': self.mock is None and self.model != qwen.MODEL,
               'model_providers.cache_forwarder.supports_websockets': False,
               'model_providers.cache_forwarder.request_max_retries': 0,
               'model_providers.cache_forwarder.stream_max_retries': 0,
               'model_providers.cache_forwarder.stream_idle_timeout_ms': 7250000})

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=2)


async def call(runtime, directory, public, model, overrides=None, timeout=7250, *, effort='high', _mock=None):
    sdk.require_isolation()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    configuration = dict(version=VERSION, model=model, effort=effort,
                         key=cache_key(public, model, effort), live=_mock is None)
    config_path = directory / 'cache-configuration.json'
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise RuntimeError('Saved cache configuration differs')
    if (directory / 'response.json').exists():
        validation = json.loads((directory / 'cache-validation.json').read_text())
        if digest(directory / 'upstream-response.sse') != validation['upstream_response_sha256']:
            raise RuntimeError('Saved upstream response evidence changed')
        receipt = json.loads((directory / 'forwarding-receipt.json').read_text())
        for key, filename in [('sdk_request_sha256', 'sdk-wire-request.json'),
                              ('upstream_request_sha256', 'upstream-wire-request.json')]:
            if digest(directory / filename) != receipt[key]:
                raise RuntimeError('Saved wire evidence changed')
        return sdk.cached_result(directory)
    if (directory / 'started.json').exists():
        raise RuntimeError('Unfinished cache attempt requires review; no automatic resubmission')
    if overrides:
        raise ValueError('Provider overrides require a separate transport audit')
    save(config_path, configuration)
    forwarder = Forwarder(directory, public, model, effort, mock=_mock)
    settings = forwarder.start()
    try:
        result = await sdk.call(runtime, directory, public, model, settings, timeout, effort=effort)
        finished = await asyncio.to_thread(forwarder.finished.wait, 5)
        if not finished or forwarder.count != 1 or forwarder.errors:
            raise RuntimeError('Unexpected forwarding count or failure')
        original = json.loads((directory / 'sdk-wire-request.json').read_text())
        forwarded = json.loads((directory / 'upstream-wire-request.json').read_text())
        if forwarded != transform(original, public, model, effort):
            raise RuntimeError('Actual forwarded request differs from audited transformation')
        save(directory / 'cache-validation.json', dict(version=VERSION, requests=1,
            upstream_response_sha256=digest(directory / 'upstream-response.sse'),
            prior_hidden_reasoning=0, text_unchanged=True, current_state_role='developer'))
        return result
    finally:
        await asyncio.to_thread(forwarder.close)
