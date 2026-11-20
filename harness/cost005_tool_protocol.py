"""Version 5: numeric IDs, 0.005 assay cost, and reduced context boilerplate.

Historical protocols and evidence remain immutable. Numeric identity and action
eligibility are inherited unchanged; this module owns the new reward contract.
"""
from __future__ import annotations

import numeric_tool_protocol as previous
from numeric_tool_protocol import (InvalidToolCall, MODES, POLICY_INSTRUCTIONS,
    canonical, chat_tools, decision, fingerprint, qwen_calls, strict_json, tools)
from frontier_protocol import STOP_RULE as OLD_STOP_RULE
from full_frontier import FullFrontierMenu, FullFrontierStopEpisode
from menu import InvalidAction

VERSION = 'native-tools-numeric-cost005-v5'
REWARD_VERSION = 'full-frontier-cost005-v1'
ASSAY_COST = 0.005
STOP_RULE = OLD_STOP_RULE.replace('0.01', '0.005')
CONDITION_PLACEHOLDERS = (
    'Use the method excerpt where supplied. Additional structured assay conditions are not documented in this context.',
    'Additional structured assay conditions are unspecified.',
)


def clean_context(context):
    """Remove scope boilerplate; retain substantive reviewed conditions."""
    context.pop('scope', None)
    conditions = context.get('assay_conditions', '')
    base, separator, reviewed = conditions.partition(' Reviewed source context: ')
    if base in CONDITION_PLACEHOLDERS:
        # This particular note repeats the target and inhibition method already
        # given in the TTK description. Other construct/cofactor notes stay.
        if not separator or reviewed == 'TTK/MPS1 kinase inhibition.':
            context.pop('assay_conditions', None)
        else:
            context['assay_conditions'] = reviewed
    return context


class Cost005StopEpisode(FullFrontierStopEpisode):
    def observation(self):
        obs = super().observation()
        state = obs['reward_state']
        paid = ASSAY_COST * obs['query_count']
        obs.update(frontier_protocol=REWARD_VERSION, stopping_rule=STOP_RULE)
        state.update(cost_per_measurement=ASSAY_COST, assay_cost_paid=paid,
                     current_net_reward=state['best_p_activity_improvement'] - paid)
        return obs

    def step(self, action):
        if self.observation()['terminated']:
            raise InvalidAction('Episode already terminated')
        if action == {'action': 'STOP'}:
            self.stopped = True
            return dict(action='STOP', reward=0.0, observation=self.observation())
        result = self.menu.step(action)
        result['potency_gain_reward'] = result['reward']
        result['assay_cost'] = ASSAY_COST
        result['reward'] -= ASSAY_COST
        result['observation'] = self.observation()
        return result

    def state(self):
        result = super().state()
        result.update(frontier_protocol=REWARD_VERSION, assay_cost=ASSAY_COST)
        return result

    @classmethod
    def restore(cls, pool, state):
        if state.get('frontier_protocol') != REWARD_VERSION or state.get('assay_cost') != ASSAY_COST:
            raise ValueError('Saved reward protocol differs')
        obj = cls(FullFrontierMenu.restore(pool, state['menu']))
        if type(state['stopped']) is not bool:
            raise ValueError('Invalid STOP checkpoint')
        if state['stopped'] and obj.menu.observation()['terminated']:
            raise ValueError('STOP cannot follow automatic termination')
        obj.stopped = state['stopped']
        return obj

    def evaluation(self):
        result = super().evaluation()
        count = result['query_count']
        result.update(frontier_protocol=REWARD_VERSION,
            assay_cost_per_measurement=ASSAY_COST, assay_cost_paid=ASSAY_COST * count,
            net_reward=result['improvement'] - ASSAY_COST * count,
            net_reward_curve_0_to_budget=[
                value - result['initial_p_activity'] - ASSAY_COST * min(index, count)
                for index, value in enumerate(result['terminal_value_curve_0_to_budget'])])
        return result


class CleanContextEpisode(previous.CleanContextEpisode):
    def __init__(self, row):
        super().__init__(row)
        self.inner = Cost005StopEpisode(self.inner.menu)


def public_input(obs, references=(), prior_rationales=(), *, mode='rationale_only'):
    result = previous.public_input(obs, references, prior_rationales, mode=mode)
    clean_context(result['original_prompt']['assay_context'].get('context', {}))
    return result


def qwen_request(obs, references, model, *, prior_rationales=(), mode='rationale_only',
                 max_tokens=8192, enable_thinking=True):
    request = previous.qwen_request(obs, references, model, prior_rationales=prior_rationales,
        mode=mode, max_tokens=max_tokens, enable_thinking=enable_thinking)
    request['messages'][-1]['content'] = canonical(public_input(obs, references, prior_rationales, mode=mode))
    return request
