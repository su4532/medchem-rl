"""Offline replay of the frozen one-hop rules, oracle route and random baseline."""
from collections import Counter, deque
from copy import deepcopy
import math
from pathlib import Path

from common import observation, read
from credit import turn_advantages
from environment import Episode, canonical, digest, random_episode, save
from native import make_datum
from provider import advance, render
from schedule import training_seeds
from tml_renderers import renderers


ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEEDS = range(512)


def oracle_route(ep, elites):
    """Extend the assayed component along shortest legal paths to remaining elites."""
    measured = set(ep.measured)
    while remaining := elites - measured:
        queue = deque(sorted(measured))
        parent = dict.fromkeys(measured)
        while queue:
            node = queue.popleft()
            if node in remaining:
                break
            for neighbor in sorted(ep.adj[node]):
                if neighbor not in parent:
                    parent[neighbor] = node
                    queue.append(neighbor)
        else:
            raise AssertionError('Elite unreachable on the graph')
        path = []
        while parent[node] is not None:
            path.append(node)
            node = parent[node]
        measured.update(path)
        yield from reversed(path)


def step(ep, node, weight):
    action = {'action': 'assay', 'compound_id': ep.to_id[node],
              'rationale': 'Replay a graph witness.'}
    record = {'ended_with_eos': True, 'text': canonical(action)}
    advance(ep, record, [], 0, weight)
    return record


def main():
    c = read(ROOT / 'configuration.json')
    row = read(ROOT / 'private/row.json')
    data = read(ROOT / 'private/environment.json')
    ep = Episode(row, data)
    assert len(ep.nodes) == 406 and row['total_budget'] == 29 and row['additional_budget'] == 28
    assert ep.score()['elite_count'] == 16 and ep.score()['elite_recovered'] == 0
    exact = {node: v['measurement']['p_activity'] for node, v in ep.nodes.items()
             if v['measurement'].get('relation', '=') == '=' and v['measurement'].get('p_activity') is not None}
    best = max(exact.values())
    elites = {node for node, value in exact.items() if value >= best - math.log10(3) - 1e-10}
    route = list(oracle_route(ep, elites))
    assert len(route) < row['total_budget']

    obs = observation(ep, [], c['contract'])
    altered = deepcopy(data)
    for node in altered['nodes']:
        if node['id'] != row['start_id']:
            node['measurement']['p_activity'] = 123.456789
    assert obs == observation(Episode(row, altered), [], c['contract'])
    assert set(choice['compound_id'] for choice in obs['available_choices']) == {
        ep.to_id[node] for node in ep.adj[row['start_id']]}
    blocked = next(node for node in ep.nodes if node not in ep.frontier() and node not in ep.measured)
    rejected = step(ep, blocked, c['auxiliary_progress_weight'])
    assert rejected['error'] and not rejected['assay_committed'] and rejected['immediate_reward'] == 0
    assert len(ep.measured) == 1

    renderer = renderers.Inkling2(effort=c['effort'])
    messages, prompt, _ = render(renderer, obs, c)
    seq = row['public_context']['assayed_protein']['chains'][0]['amino_acid_sequence']
    assert len(seq) == 518 and seq in messages[0]['content']
    assert 'AGENTS.md' not in canonical(messages) and '123.456789' not in canonical(messages)
    assert 'unverified' in messages[0]['content']
    assert 'branch_compound_id' not in canonical(messages) and 'exact_jumps' not in canonical(messages)
    assert obs['total_measurements_allowed'] == 29 and obs['measurements_remaining'] == 28
    p = prompt.to_ints()
    tensor = make_datum({'input_ids': p, 'output_ids': p[-2:], 'sampling_logps': [-2., -3.]},
                        0.25, c['loss_divisor']).loss_fn_inputs['advantages'].to_torch()
    assert tensor[:-2].count_nonzero().item() == 0
    assert tensor[-2:].tolist() == [0.25 / c['loss_divisor']] * 2

    rewards = []
    for i, target in enumerate(route):
        record = step(ep, target, c['auxiliary_progress_weight'])
        assert 'error' not in record and record['assay_committed'] and record['assay_index'] == i
        rewards.append(record['immediate_reward'])
        if i == 0:
            retry = step(ep, target, c['auxiliary_progress_weight'])
            assert 'error' in retry and not retry['assay_committed'] and len(ep.measured) == 2
            next_messages, _, _ = render(renderer, observation(ep, [], c['contract']), c)
            assert next_messages[0] == messages[0] and 'Replay a graph witness.' in next_messages[1]['content']
    assert ep.score()['elite_recall_percent'] == 100
    assert math.isclose(sum(rewards), 1.05, abs_tol=1e-10)
    while not ep.terminal:
        assert step(ep, ep.frontier()[0], c['auxiliary_progress_weight'])['immediate_reward'] == 0
    assert ep.terminal == 'budget_exhausted' and ep.score()['measurements'] == 29

    data_for_credit = [dict(environment_id=row['environment_id'], immediate_rewards=lane)
                       for lane in [rewards, [0.] * len(rewards)]]
    turns = [[dict(turn=i, assay_index=i) for i in range(len(rewards))]] * 2
    advantages, _ = turn_advantages(data_for_credit, turns, gamma=1.)
    assert math.isclose(advantages[0][0], 1.05, abs_tol=1e-10)
    assert all(math.isclose(a + b, 0., abs_tol=1e-10) for a, b in zip(*advantages, strict=True))
    train = {seed for group in range(c['max_groups']) for seed in training_seeds(c, group)}
    selection = set(c['selection_seeds'])
    confirmation = set(c['confirmation_seeds'])
    assert not ((train & selection) or (train & confirmation) or (selection & confirmation))

    histogram = Counter(random_episode(row, data, seed)['elite_recovered'] for seed in RANDOM_SEEDS)
    save(ROOT / 'private/all-elites-route.json', {'start': row['start_id'], 'legal_single_hop_assays': route})
    save(ROOT / 'preflight.json', {
        'status': 'passed', 'model_calls': 0, 'protocol': 'canonical full single-hop frontier',
        'measurements_total': 29, 'new_assays': 28, 'elite_count': len(elites),
        'route_measurements_total': 1 + len(route), 'route_elite_recall_percent': 100,
        'random_seed_range_inclusive': [0, 511], 'random_rollouts': len(RANDOM_SEEDS),
        'random_policy': 'Uniform over the current legal single-hop frontier at each assay',
        'random_histogram_by_elites_recovered': {str(k): histogram[k] for k in range(len(elites)+1)},
        'random_any_elite_count': len(RANDOM_SEEDS) - histogram[0],
        'random_mean_elite_recall_percent': 100 * sum(k*v for k,v in histogram.items()) / (len(RANDOM_SEEDS)*len(elites)),
        'first_prompt_tokens': len(p), 'assayed_protein_sequence_length': len(seq),
        'checks': ['Frontier legality, repeat rejection, assay allowance',
                   'Hidden outcome isolation and actual renderer retention',
                   'Exact reward decomposition and RTG', 'PPO prompt masking and loss divisor',
                   'Disjoint rollout and evaluation seeds'],
    })
    print((ROOT / 'preflight.json').read_text())


if __name__ == '__main__':
    main()
