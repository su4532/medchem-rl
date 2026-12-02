"""Per-assay elite rewards over the preserved three-hop staged interface."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from legacy_environment import (Episode as LegacyEpisode, InvalidAction, parse,
                                SYSTEM, BINARY_REWARD_INSTRUCTIONS)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_activity(node):
    measurement = node['measurement']
    value = measurement.get('p_activity')
    return value if measurement.get('relation') == '=' and value is not None else None


class Episode(LegacyEpisode):
    def __init__(self, data, row):
        super().__init__(row, data)
        values = [exact_activity(n) for n in self.nodes.values()]
        self.threshold = max(v for v in values if v is not None)-math.log10(3)
        self.elite = {n for n,node in self.nodes.items()
                      if (v := exact_activity(node)) is not None and v >= self.threshold-1e-10}
        self.rewards = []
        self.transitions = []

    def observation(self, feedback=()):
        value = super().observation(feedback)
        original = value['task']
        original = original.replace('Recover at least one elite compound within the assay budget.',
            'Recover as many DISTINCT elite compounds as possible within the fixed assay budget; continue after the first elite hit.')
        assert BINARY_REWARD_INSTRUCTIONS in original
        value['task'] = original.replace(BINARY_REWARD_INSTRUCTIONS,
            'The rollout score is the percentage of ALL full-pool exact elite compounds that you measure, counting each distinct compound once. Additional elite discoveries all count; there is no potency-improvement reward, assay penalty or early-stopping bonus.')
        legacy_budget = 'The total measurement allowance is floor(0.05*N), including one already measured starting compound.'
        assert value['task'].count(legacy_budget) == 1
        value['task'] = value['task'].replace(legacy_budget,
            f'The total measurement allowance is {self.row["total_budget"]}, including one already measured starting compound; '
            f'{self.row["total_budget"]-1} new assays are available at the start.')
        return value

    def step(self, action):
        before = len(self.measured)
        branch = copy.deepcopy(self.branch)
        super().step(action)
        if len(self.measured) == before:
            return None
        node = self.measured[-1]
        reward = int(node in self.elite)
        transition = dict(assay_index=len(self.rewards),compound_id=self.to_id[node],node_id=node,
            selected_branch_compound_id=branch['branch_compound_id'],exact_jumps=branch['exact_jumps'],
            immediate_reward=reward)
        self.rewards.append(reward)
        self.transitions.append(transition)
        return transition

    def score(self):
        recovered = set(self.measured).intersection(self.elite)
        start_elites = int(self.row['start_id'] in self.elite)
        values = [exact_activity(self.nodes[n]) for n in self.measured]
        exact = [v for v in values if v is not None]
        return dict(environment_id=self.row['environment_id'], target=self.row['target'],
            elite_count=len(self.elite), recovered_elite_count=len(recovered),
            recovered_elite_node_ids=sorted(recovered), elite_recall_percent=100*len(recovered)/len(self.elite),
            starting_elite_count=start_elites, starting_elite_recall_percent=100*start_elites/len(self.elite),
            newly_recovered_elites=sum(self.rewards), any_elite_hit=bool(recovered),
            immediate_rewards=list(self.rewards), measured_node_ids=list(self.measured),
            new_assays_used=len(self.rewards), measurements_used=len(self.measured),
            total_measurements_allowed=self.row['total_budget'], termination=self.terminal,
            pactivity_gain=max(exact)-values[0])


def reward_to_go(rewards, gamma):
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must lie in [0, 1]')
    result = [0.] * len(rewards)
    running = 0.
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        result[t] = running
    return result


def turn_advantages(results, episodes, gamma):
    """Other independent rollouts give an action-independent baseline at each assay index."""
    if len(results) != len(episodes) or len(results) < 2:
        raise ValueError('Need at least two independent rollouts')
    returns = [reward_to_go(result['immediate_rewards'], gamma) for result in results]
    def at(lane, t):
        return returns[lane][t] if t < len(returns[lane]) else 0.
    advantages, details = [], []
    for i, records in enumerate(episodes):
        lane, audit = [], []
        for record in records:
            t = record['assay_index']
            baseline = statistics.mean(at(j, t) for j in range(len(returns)) if j != i)
            value = at(i, t) - baseline
            lane.append(value)
            audit.append(dict(turn=record['turn'], assay_index=t, return_to_go=at(i, t),
                              leave_one_out_baseline=baseline, advantage=value))
        advantages.append(lane)
        details.append(audit)
    return advantages, dict(gamma=gamma, assay_returns=returns, turns=details,
                           baseline='leave-one-out mean at same assay index; zero after termination')


def summarize(results):
    return dict(rollouts=len(results), environment_id=results[0]['environment_id'],
        target=results[0]['target'], elite_count=results[0]['elite_count'],
        total_measurements_allowed=results[0]['total_measurements_allowed'],
        new_assays_allowed=results[0]['total_measurements_allowed']-1,
        mean_elite_recall_percent=statistics.mean(r['elite_recall_percent'] for r in results),
        starting_elite_count=results[0]['starting_elite_count'],
        starting_elite_recall_percent=results[0]['starting_elite_recall_percent'],
        recovered_elite_counts=[r['recovered_elite_count'] for r in results],
        mean_recovered_elites=statistics.mean(r['recovered_elite_count'] for r in results),
        any_elite_hit_rate=statistics.mean(r['any_elite_hit'] for r in results),
        any_elite_in_evaluation_batch=any(r['any_elite_hit'] for r in results),
        mean_new_assays_used=statistics.mean(r['new_assays_used'] for r in results),
        mean_pactivity_gain=statistics.mean(r['pactivity_gain'] for r in results),
        protocol_failures=sum(r['termination']=='protocol_failure' for r in results),
        output_limits=sum(r['termination']=='output_limit' for r in results),
        model_stops=sum(r['termination']=='model_stop' for r in results),
        aggregation='arithmetic mean of per-rollout distinct recovered / full-pool elite count')


def random_rollout(data, row, seed):
    rng = random.Random(seed)
    ep = Episode(data, row)
    while not ep.terminal:
        pairs = [(o['compound_id'],k) for o in ep.options() for k in o['available_exact_jumps']]
        branch,k = rng.choice(pairs)
        ep.step(dict(action='branch',branch_compound_id=branch,exact_jumps=k,rationale='Random legal branch.'))
        choice = rng.choice(ep.observation()['available_choices'])['compound_id']
        ep.step(dict(action='assay',compound_id=choice,rationale='Random legal assay.'))
    return ep.score()
