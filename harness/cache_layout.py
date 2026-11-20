"""Cacheable history messages for fresh rationale-only requests.

All original text is preserved verbatim. Immutable chronological history is
split into user messages. The final evaluator-owned state is a developer
message, leaving the last history message as the implicit cache-write boundary.
"""
from __future__ import annotations

import copy
import json
import uuid

from luna_retry_protocol import POLICY_INSTRUCTIONS, canonical, render_input
from hybrid_tool_protocol import STATE_MARKER

VERSION = 'hybrid-cacheable-history-v9'


def content_blocks(public):
    text = render_input(public)
    opening = STATE_MARKER + '{\n  "assay_history": ['
    end = text.index(opening) + len(opening)
    pieces = [text[:end]]
    for index, row in enumerate(public['assay_history']):
        piece = (',\n' if index else '\n') + '    ' + json.dumps(row, ensure_ascii=False, allow_nan=False)
        if not text.startswith(piece, end):
            raise ValueError('History rendering changed; cache layout needs re-auditing')
        pieces.append(piece)
        end += len(piece)
    pieces.append(text[end:])
    assert ''.join(pieces) == text
    return [dict(type='input_text', text=piece) for piece in pieces]


def cache_key(public, model, effort):
    identity = canonical(dict(version=VERSION, model=model, effort=effort,
                              task=public['original_prompt'], start=public['assay_history'][0]))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def transform(body, public, model, effort):
    """Fail closed on extra instructions, historical reasoning or continuations."""
    if body.get('model') != model or body.get('reasoning', {}).get('effort') != effort:
        raise ValueError('Model/effort mismatch')
    if body.get('previous_response_id') or body.get('tools'):
        raise ValueError('Unexpected continuation or tools')
    inputs = body['input']
    messages = [x for x in inputs if x.get('type') == 'message']
    updates = [x for x in inputs if x.get('type') == 'configuration_update']
    if updates and updates != [dict(type='configuration_update', reasoning=dict(effort=effort))]:
        raise ValueError('Unexpected runtime configuration update')
    if len(inputs) != 3 + len(updates) or len(messages) != 2:
        raise ValueError('Expected only tool definitions, policy, and fresh user state')
    developers = [x for x in messages if x.get('role') == 'developer']
    users = [x for x in messages if x.get('role') == 'user']
    if len(developers) != 1 or len(users) != 1:
        raise ValueError('Unexpected message roles')
    if developers[0]['content'] != [dict(type='input_text', text=POLICY_INSTRUCTIONS)]:
        raise ValueError('Unexpected developer instructions')
    if users[0]['content'] != [dict(type='input_text', text=render_input(public))]:
        raise ValueError('SDK user input differs from public state')
    tool_items = [x for x in inputs if x.get('type') == 'additional_tools']
    if len(tool_items) != 1:
        raise ValueError('Missing native tools')
    namespaces = tool_items[0]['tools']
    if len(namespaces) != 1 or namespaces[0].get('name') != 'medchem':
        raise ValueError('Unexpected tool namespace')
    if {x['name'] for x in namespaces[0]['tools']} != {'assay', 'stop'}:
        raise ValueError('Unexpected tool set')
    result = copy.deepcopy(body)
    # These SDK-generated item IDs are transport identifiers, not task data.
    # Requests are self-contained (store=false), so no stored item is referenced.
    for item in result['input']:
        item.pop('id', None)
    result['prompt_cache_key'] = cache_key(public, model, effort)
    user = next(x for x in result['input'] if x.get('role') == 'user')
    pieces = content_blocks(public)
    position = result['input'].index(user)
    result['input'][position:position+1] = [dict(type='message', role='user', content=[part]) for part in pieces]
    result['input'][position + len(pieces) - 1]['role'] = 'developer'
    # The live Astra backend rejects prompt_cache_options. Use its native
    # automatic prefix cache; do not silently retry with a different request.
    return result
