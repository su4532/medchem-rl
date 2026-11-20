"""Version 6: prose task/context followed by JSON state and native tools.

The validated public state and environment are inherited from v5. Rendering is
separate from canonical JSON used for evidence hashes and replay.
"""
from __future__ import annotations

import json

import cost005_tool_protocol as previous
from cost005_tool_protocol import (ASSAY_COST, REWARD_VERSION, CleanContextEpisode,
    InvalidToolCall, MODES, POLICY_INSTRUCTIONS, canonical, chat_tools, decision,
    fingerprint, public_input, qwen_calls, strict_json, tools)

VERSION = 'native-tools-hybrid-v6'
STATE_MARKER = '## Current state\n\n```json\n'


def readable_json(value):
    """Keep each structured record on one line, without changing values/order."""
    def encode(item):
        return json.dumps(item, ensure_ascii=False, allow_nan=False)
    lines = []
    for key, item in value.items():
        if isinstance(item, list) and item:
            encoded = '[\n' + ',\n'.join('    ' + encode(row) for row in item) + '\n  ]'
        else:
            encoded = encode(item)
        lines.append('  ' + encode(key) + ': ' + encoded)
    return '{\n' + ',\n'.join(lines) + '\n}'


def render_input(public):
    """Render only v5's allowlisted public fields; never inspect private state."""
    task = public['original_prompt']
    objective, actions = task['instructions'].split(' Choose any ID in available_choices.', 1)
    actions = 'Choose any ID in available_choices.' + actions
    actions, history = actions.split(' Reference compounds, when supplied,', 1)
    history = 'Reference compounds, when supplied,' + history
    sections = [
        '# Medicinal chemistry optimization',
        '## Objective and reward\n\n' + objective,
        '## Available actions\n\n' + actions,
        '## History and measurements\n\n' + history,
    ]
    # Field labels retain their identity; all source text stays verbatim.
    context = []
    for key, value in task['assay_context'].items():
        if key == 'context':
            for label, text in value.items():
                context.append(label.replace('_', ' ').capitalize() + ': ' + text)
        else:
            context.append(key.replace('_', ' ').capitalize() + ': ' + str(value))
    sections.append('## Assay context\n\n' + '\n\n'.join(context))
    if task['reference_ligands']:
        sections.append('## Reference ligands\n\n```json\n' +
                        readable_json({'reference_ligands': task['reference_ligands']}) + '\n```')
    state = {key: public[key] for key in (
        'assay_history', 'available_choices', 'best_activity', 'assay_cost',
        'remaining_assay_budget')}
    sections.append(STATE_MARKER + readable_json(state) + '\n```')
    return '\n\n'.join(sections)


def qwen_request(obs, references, model, *, prior_rationales=(), mode='rationale_only',
                 max_tokens=8192, enable_thinking=True):
    request = previous.qwen_request(obs, references, model, prior_rationales=prior_rationales,
        mode=mode, max_tokens=max_tokens, enable_thinking=enable_thinking)
    request['messages'][-1]['content'] = render_input(public_input(
        obs, references, prior_rationales, mode=mode))
    return request
