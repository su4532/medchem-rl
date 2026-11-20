"""One-generation native tool transport for an explicitly selected local Qwen server.

The server applies Qwen's original chat template and qwen3_coder parser. No UW
proxy, automatic retries, weights download, or GPU launch is performed here.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from benchmark import digest, save
from state_tool_protocol import qwen_calls


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def call(base_url, request, directory, timeout=900):
    parsed = urlparse(base_url)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1') or parsed.username:
        raise ValueError('Use an explicitly configured loopback Qwen endpoint (or authorized SSH tunnel)')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request_path, result_path = directory / 'request.json', directory / 'response.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError('Saved Qwen request changed')
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if digest(directory / 'raw-response.json') != result['raw_response_sha256']:
            raise RuntimeError('Saved Qwen response evidence changed')
        return result
    if (directory / 'started.json').exists():
        raise RuntimeError('Unfinished Qwen attempt requires review; no automatic retry')
    save(request_path, request)
    save(directory / 'started.json', {'started_at_unix': time.time()})
    req = Request(base_url.rstrip('/') + '/chat/completions', data=json.dumps(request).encode(),
                  headers={'Content-Type': 'application/json'})
    # A configured loopback endpoint must not redirect through a remote service.
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
        raw = response.read()
    (directory / 'raw-response.json').write_bytes(raw)
    document = json.loads(raw)
    # Raw response survives even when parsing fails or generation is truncated.
    result = dict(status='decision_captured', calls=qwen_calls(document), usage=document.get('usage'),
                  assistant_message=document['choices'][0]['message'],
                  application_retries=0, raw_response_sha256=digest(directory / 'raw-response.json'))
    save(result_path, result)
    return result
