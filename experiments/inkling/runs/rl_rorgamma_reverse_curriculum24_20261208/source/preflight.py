"""Replay legal successes and verify both training schedules and budgets."""
import random
import statistics

from common import observation, read
from environment import Episode, InvalidAction, save
from native import make_datum
from provider import render
from run import C, PLAN, ROOT, early_hit, tier_at, train_seeds
from tml_renderers import renderers


def assay(ep, target):
    ep.step(dict(action='assay', compound_id=ep.to_id[target], rationale='Assay a legal frontier choice.'))


def main():
    row = read(ROOT / 'private/row.json')
    graph = read(ROOT / 'private/environment.json')
    starts = read(ROOT / 'private/starts.json')
    source_route = read(ROOT / 'private/canonical-route-source.json')['legal_single_hop_assays']
    levels = ['near', 'intermediate', 'canonical']
    assert [tier_at('curriculum', i) for i in range(20)] == ['near']*5 + ['intermediate']*5 + ['canonical']*10
    assert {tier_at('fixed_start', i) for i in range(20)} == {'canonical'}
    assert not set(PLAN['eval_seeds']).intersection(seed for g in range(C['max_groups']) for seed in train_seeds(g))
    assert len(PLAN['eval_seeds']) == 64 and C['max_new_tokens'] == 8192
    renderer = renderers.Inkling2(effort=C['effort'])
    report, witnesses = {}, {}
    for i, tier in enumerate(levels):
        entry = dict(row, start_id=starts[tier])
        ep = Episode(entry, graph)
        assert ep.score()['elite_count'] == 16 and ep.score()['elite_recovered'] == 0
        obs = observation(ep, [], C['contract'])
        assert obs['response_token_limit'] == 8192
        assert obs['measurements_remaining'] == 24 and obs['total_measurements_allowed'] == 25
        messages, prompt, _ = render(renderer, obs, C)
        assert row['public_context']['assayed_protein']['chains'][0]['amino_acid_sequence'] in messages[0]['content']
        assert 'AGENTS.md' not in str(messages)
        assert not any(field in str(messages) for field in ('branch_compound_id','exact_jumps','elite_count'))
        start_tokens = prompt.to_ints()
        datum = make_datum({'input_ids': start_tokens,'output_ids': start_tokens[-2:],
                            'sampling_logps': [-2.,-3.]}, 0.25, C['loss_divisor'])
        weights = datum.loss_fn_inputs['advantages'].to_torch()
        assert weights[:-2].count_nonzero().item() == 0
        assert weights[-2:].tolist() == [0.25 / C['loss_divisor']] * 2
        blocked = next(node for node in ep.nodes if node not in ep.frontier() and node not in ep.measured)
        try:
            assay(ep, blocked)
        except InvalidAction:
            assert len(ep.measured) == 1
        else:
            raise AssertionError('Single-hop frontier accepted a nonneighbor')

        for target in [starts[k] for k in levels[i+1:]] + source_route:
            if target not in ep.measured:
                assay(ep, target)
        assert ep.score()['elite_recovered'] == 16 and len(ep.measured) == 24
        witnesses[tier] = list(ep.measured)
        assay(ep, ep.frontier()[0])
        assert ep.terminal == 'budget_exhausted' and len(ep.measured) == 25

        rng_episodes = []
        for seed in range(512):
            rng = random.Random(seed)
            e = Episode(entry, graph)
            while not e.terminal:
                assay(e, rng.choice(e.frontier()))
            rng_episodes.append(e.score())
        report[tier] = dict(
            route_measurements_total=len(witnesses[tier]),
            initial_prompt_tokens=len(start_tokens),
            random_rollouts=512,
            random_with_elite_by_new_assay5=sum(early_hit(v) for v in rng_episodes),
            random_mean_elite_recall_percent=statistics.mean(v['elite_recall_percent'] for v in rng_episodes))
    assert report['near']['random_with_elite_by_new_assay5'] > report['intermediate']['random_with_elite_by_new_assay5'] > report['canonical']['random_with_elite_by_new_assay5']
    save(ROOT/'private/route-witnesses.json', witnesses)
    save(ROOT/'preflight.json', dict(status='pass', model_calls=0, output_cap=8192,
         new_assays=24, total_measurements=25, elite_count=16, stages=report,
         checks=['Same single-hop frontier with cap reflected in actual prompt',
                 'All elites recoverable from each non-elite start',
                 'Fixed per-arm update counts and separate 64-seed evaluation',
                 'Native PPO masks prompts and uses unchanged normalization']))
    print((ROOT/'preflight.json').read_text())


if __name__ == '__main__':
    main()
