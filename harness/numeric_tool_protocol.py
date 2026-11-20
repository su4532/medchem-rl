"""Version 4: stable environment-local integer IDs over the unchanged assay task."""
from __future__ import annotations

import copy
import hashlib
import hmac

import compact_tool_protocol as previous
from compact_tool_protocol import (InvalidToolCall, MODES, POLICY_INSTRUCTIONS,
    canonical, fingerprint, qwen_calls, strict_json)

VERSION = 'native-tools-numeric-ids-v4'
ID_VERSION = 'environment-integer-permutation-v1'


def numeric_mapping(environment_id, id_key, opaque_ids):
    """Rank keyed hashes; no potency, graph topology, or display order is read."""
    ids = list(opaque_ids)
    if len(ids) != len(set(ids)):
        raise ValueError('Compound identities must be unique')
    def rank(value):
        text = canonical([ID_VERSION, environment_id, value])
        return hmac.new(id_key.encode(), text.encode(), hashlib.sha256).digest(), value
    return {value: i for i, value in enumerate(sorted(ids, key=rank), 1)}


class CleanContextEpisode(previous.CleanContextEpisode):
    def __init__(self, row):
        super().__init__(row)
        self.numeric_by_opaque = numeric_mapping(row['environment_id'], row['id_key'], self.inner.menu._ids.values())
        self.opaque_by_numeric = {n: opaque for opaque, n in self.numeric_by_opaque.items()}

    def observation(self):
        obs = super().observation()
        for item in obs['observed']:
            item['id'] = self.numeric_by_opaque[item['id']]
        for item in obs['candidates']:
            item['id'] = self.numeric_by_opaque[item['id']]
            item['parent_id'] = self.numeric_by_opaque[item['parent_id']]
        obs['available_actions']['measure'] = [c['id'] for c in obs['candidates']]
        return obs

    def step(self, request):
        if not isinstance(request, dict) or set(request) != {'action'}:
            raise InvalidToolCall('Expected one action')
        action = request['action']
        if action == 'STOP':
            translated = action
        else:
            if type(action) is not int or action not in {c['id'] for c in self.observation()['candidates']}:
                raise InvalidToolCall('Compound is not currently available')
            translated = self.opaque_by_numeric[action]
        result = super().step({'action': translated})
        result['action'] = action
        return result

    def state(self):
        result = super().state()
        result['numeric_identity'] = dict(version=ID_VERSION, mapping_sha256=fingerprint(self.numeric_by_opaque))
        return result


def public_input(obs, references=(), prior_rationales=(), *, mode='rationale_only'):
    value = previous.public_input(obs, references, prior_rationales, mode=mode)
    if any(type(c['id']) is not int for c in value['available_choices'] + value['assay_history']):
        raise ValueError('Numeric protocol requires integer IDs throughout the public state')
    return value


def tools():
    result = previous.tools()
    result[0]['inputSchema']['properties']['compound_id'] = dict(
        type='integer', description='An ID from available_choices.')
    return result


def chat_tools():
    return [dict(type='function', function=dict(name=t['name'], description=t['description'],
                 parameters=t['inputSchema'])) for t in tools()]


def decision(calls, obs):
    if obs['terminated'] or len(calls) != 1:
        raise InvalidToolCall('Exactly one tool call is required in a nonterminal state')
    call = calls[0]
    name, args = call.get('name'), call.get('arguments')
    if isinstance(args, str):
        try:
            args = strict_json(args)
        except (ValueError, TypeError) as exc:
            raise InvalidToolCall('Malformed tool argument JSON') from exc
    expected = {'compound_id', 'rationale'} if name == 'assay' else {'rationale'}
    if name not in ('assay', 'stop') or not isinstance(args, dict) or set(args) != expected:
        raise InvalidToolCall('Unknown tool or invalid argument fields')
    rationale = args['rationale']
    if (not isinstance(rationale, str) or not rationale.strip()
            or len(rationale) > 600 or len(rationale.split()) > 60):
        raise InvalidToolCall('Invalid brief rationale')
    action = 'STOP'
    if name == 'assay':
        action = args['compound_id']
        if type(action) is not int or action not in {c['id'] for c in obs['candidates']}:
            raise InvalidToolCall('Compound is not currently available')
    return dict(action=action, rationale=rationale, tool=name)


def qwen_request(obs, references, model, *, prior_rationales=(), mode='rationale_only',
                 max_tokens=8192, enable_thinking=True):
    request = previous.qwen_request(obs, references, model, prior_rationales=prior_rationales,
        mode=mode, max_tokens=max_tokens, enable_thinking=enable_thinking)
    request['tools'] = chat_tools()
    request['messages'][-1]['content'] = canonical(public_input(obs, references, prior_rationales, mode=mode))
    return request
