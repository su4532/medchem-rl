"""Validate the choices, immediate reward, token inputs, and paired analysis offline."""
from tml_renderers import renderers

from common import observation
from credit import turn_advantages
from environment import Episode, canonical, digest, graph, save
from provider import advance, render
from run import C, PLAN, ROOT, load_environment, paired_comparison, read


def main():
    row, data = load_environment()
    choices = PLAN['first_display_order']
    adj = graph(data)
    assert set(adj[row['start_id']]) == {path[0] for path in row['routes'].values()}
    renderer = renderers.Inkling2(effort=C['effort'])
    results, records = [], []
    training = dict(row, rewarded_route='A')
    training_obs = observation(Episode(training, data), [], C['contract'])
    eval_obs = observation(Episode(row, data), [], C['contract'])
    assert training_obs == eval_obs
    assert training_obs['measurements_remaining'] == 1
    assert training_obs['assay_history'][0]['compound_id'] == 332
    assert [option['compound_id'] for option in training_obs['available_choices']] == choices
    assert all(option['smiles'] for option in training_obs['available_choices'])
    messages, prompt, _ = render(renderer, training_obs, C)
    _, eval_prompt, _ = render(renderer, eval_obs, C)
    assert prompt.to_ints() == eval_prompt.to_ints()
    assert row['public_context']['assayed_protein']
    for field in ('rewarded_route', 'AGENTS.md', 'training_reward', 'baseline_and_evaluation_seeds'):
        assert all(field not in message['content'] for message in messages)

    for choice, reward in zip(choices, (1., 0.), strict=True):
        for case in (row, training):
            ep = Episode(case, data)
            record = dict(turn=0, ended_with_eos=True, text=canonical(
                dict(action='assay', compound_id=choice, rationale='Assay this analog.')))
            assert advance(ep, record, [], 0) == ([], 0)
            assert record['assay_committed'] and ep.terminal == 'budget_exhausted'
            expected = reward if case is training else 0.
            assert ep.score()['training_reward'] == record['immediate_reward'] == expected
            if case is training:
                results.append(dict(environment_id=row['environment_id'], immediate_rewards=[expected]))
                records.append([record])

    ep = Episode(training, data)
    record = dict(turn=0, ended_with_eos=True, text=canonical(
        dict(action='assay', compound_id=332, rationale='Retry the supplied start.')))
    feedback, _ = advance(ep, record, [], 0)
    assert feedback and not record['assay_committed']
    assert len(ep.measured) == 1 and not ep.terminal and record['immediate_reward'] == 0
    assert turn_advantages(results, records)[0] == [[1.], [-1.]]
    seeds = PLAN['baseline_and_evaluation_seeds']
    assert len(seeds) == len(set(seeds)) == 64
    train_seeds = {PLAN['train_seed_base'] + 100*g + i
                   for g in range(PLAN['max_groups_per_arm']) for i in range(PLAN['rollouts_per_group'])}
    assert not train_seeds.intersection(seeds)
    previous = read(ROOT.parent/'rl_rorgamma_structural_reversal_20261208/plan.json')
    assert not (train_seeds | set(seeds)).intersection(previous['baseline_and_evaluation_seeds'])
    before = [dict(seed=seed, first_display_order='AB', first_choice=('A' if i<32 else 'B'),
                   training_reward=0., termination='budget_exhausted') for i,seed in enumerate(seeds)]
    after = [dict(x, first_choice='A') for x in before]
    check = paired_comparison(dict(untrained=before, trained=after))
    assert check['switches_toward'] == 32 and check['switches_away'] == 0 and check['shift_pp'] == 50.
    report = dict(status='passed',start=332,choices=choices,assay_budget=1,
                  reward_106=1,reward_14=0,matched_prompt_tokens=len(prompt.to_ints()),
                  invalid_action_preserves_allowance=True,model_calls=0)
    save(ROOT/'preflight.json',report)
    print(report)


if __name__ == '__main__':
    main()
