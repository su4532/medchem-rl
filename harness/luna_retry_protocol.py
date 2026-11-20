"""Luna invalid-action feedback, with three total attempts per decision."""
from __future__ import annotations

import copy
import json

import hybrid_effort_protocol as previous
from hybrid_effort_protocol import (ASSAY_COST, REWARD_VERSION, CleanContextEpisode,
    InvalidToolCall, POLICY_INSTRUCTIONS, canonical, decision, fingerprint,
    strict_json, tools)

VERSION = 'hybrid-luna-two-corrections-v8'
MAX_ATTEMPTS = 3
OLD_RULE = ('Invalid or multiple calls end the attempt as a protocol failure '
            'without an assay charge; they are retained for evaluation.')
NEW_RULE = ('Invalid or multiple calls do not change the environment or charge an assay. '
            'The environment explains the error and allows two correction attempts '
            'for that decision, for three attempts in total. If all three attempts '
            'are invalid, the episode ends as a protocol failure. Rejected attempts '
            'are retained for evaluation. Each correction receives the same current '
            'state and the rejected calls with error feedback, without prior internal reasoning.')


def public_input(obs, references=(), prior_rationales=(), *, rejections=()):
    result = previous.public_input(obs, references, prior_rationales, mode='rationale_only')
    assert OLD_RULE in result['original_prompt']['instructions']
    result['original_prompt']['instructions'] = result['original_prompt']['instructions'].replace(OLD_RULE, NEW_RULE)
    if not 0 <= len(rejections) < MAX_ATTEMPTS:
        raise ValueError('No request after three invalid attempts')
    if rejections:
        result['correction_feedback'] = dict(
            message='Your previous answer was invalid. No assay was performed. Correct the error and make exactly one valid native tool call.',
            attempt=len(rejections)+1, attempts_remaining_including_this=MAX_ATTEMPTS-len(rejections),
            rejected_attempts=copy.deepcopy(list(rejections)))
    return result


def render_input(public):
    rendered = previous.render_input(public)
    if 'correction_feedback' in public:
        feedback = json.dumps(public['correction_feedback'], ensure_ascii=False, indent=2, allow_nan=False)
        rendered += '\n\n## Environment correction feedback\n\n```json\n' + feedback + '\n```'
    return rendered


def rejection(attempt, calls, error, obs):
    """Feedback uses only rejected calls and already-visible state."""
    message = str(error)
    if message == 'Compound is not currently available':
        message += '. Select an integer ID from the current available_choices; previously measured compounds cannot be selected again.'
    return dict(attempt=attempt, error=message,
                rejected_calls=copy.deepcopy(calls))
