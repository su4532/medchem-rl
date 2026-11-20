"""Version 3 prompt view: joined assay history without the indication disclaimer.

Only the public representation changes. The frozen v1 formatter still performs
its allowlist/history checks, and the environment continues to score its original
full-precision measurements. Native tools and both history modes are unchanged.
"""
from __future__ import annotations

import copy
import math

import state_tool_protocol as previous
from state_tool_protocol import (CleanContextEpisode, InvalidToolCall, MODES,
    POLICY_INSTRUCTIONS, canonical, chat_tools, decision, fingerprint, qwen_calls,
    strict_json, tools)

VERSION = 'native-tools-joined-assay-history-v3'
HISTORY_INSTRUCTIONS = (
    'assay_history joins each selection with its structure, prospective rationale, '
    'and subsequent assay result. Entry 0 is the free starting compound and has '
    'no decision rationale. Rationales were written before their associated results '
    'were revealed. In p_activity, relation = denotes a reported point value; '
    '<, <=, >, and >= denote bounds. A two-sided interval supplies both lower and '
    'upper relations. Relations are already in pActivity coordinates. Only reported '
    'point values count as exact improvements; no bound is converted into a point.')


def compact_activity(measurement):
    """Combine each bound with its strictness flag; never round or impute values."""
    def constraint(value, relation):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Activity values must be finite numbers')
        return dict(relation=relation, value=value)

    exact = measurement.get('p_activity')
    bounds = {}
    for side, inclusive, strict in (('lower', '>=', '>'), ('upper', '<=', '<')):
        value = measurement.get('p_activity_' + side)
        if value is not None:
            flag = measurement.get('p_activity_' + side + '_strict', False)
            if not isinstance(flag, bool):
                raise ValueError('Bound strictness must be boolean')
            bounds[side] = constraint(value, strict if flag else inclusive)
    if exact is not None:
        # Supplemental bounds, if present in future data, are not discarded.
        return dict(constraint(exact, '='), **bounds)
    if len(bounds) == 1:
        return next(iter(bounds.values()))
    if len(bounds) == 2:
        return bounds
    raise ValueError('An activity needs a reported point value or censoring bound')


def compact_input(public):
    """Convert an already validated v1 public state without mutating it."""
    result = copy.deepcopy(public)
    # Older immutable manifests retain their original context. Remove the retired
    # sentence only from the new public view, without rewriting saved evidence.
    context = result['original_prompt']['assay_context'].get('context', {})
    if 'program_goal' in context:
        context['program_goal'] = context['program_goal'].replace(
            'A therapeutic indication is not documented in the supplied context.', '').strip()
    measured = result.pop('measured_chemicals')
    rationales = result.pop('prior_rationales')
    if len(measured) != len(rationales) + 1:
        raise ValueError('Assays and rationale history must align')
    history = []
    for index, item in enumerate(measured):
        entry = dict(decision=index, id=item['id'], smiles=item['smiles'])
        if index:
            record = rationales[index - 1]
            if record['decision'] != index or record['action'] != item['id']:
                raise ValueError('A rationale must belong to its measured compound')
            entry['rationale'] = record['rationale']
        entry['p_activity'] = compact_activity(item['measurement'])
        history.append(entry)
    result['assay_history'] = history
    result['original_prompt']['instructions'] += ' ' + HISTORY_INSTRUCTIONS
    return result


def public_input(obs, references=(), prior_rationales=(), *, mode='rationale_only'):
    return compact_input(previous.public_input(obs, references, prior_rationales, mode=mode))


def qwen_request(obs, references, model, *, prior_rationales=(), mode='rationale_only',
                 max_tokens=8192, enable_thinking=True):
    request = previous.qwen_request(obs, references, model, prior_rationales=prior_rationales,
        mode=mode, max_tokens=max_tokens, enable_thinking=enable_thinking)
    request['messages'][-1]['content'] = canonical(public_input(obs, references, prior_rationales, mode=mode))
    return request
