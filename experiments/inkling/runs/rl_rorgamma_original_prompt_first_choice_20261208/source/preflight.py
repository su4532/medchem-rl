"""Verify exact reproduction of the known first decision and scoring offline."""
from tml_renderers import renderers

from common import observation
from credit import turn_advantages
from environment import Episode, canonical, save
from provider import advance, render
from run import C, PLAN, ROOT, load_environment, read


def main():
    row, data = load_environment()
    training = dict(row, rewarded_route='A')
    ep = Episode(training, data)
    renderer = renderers.Inkling2(effort=C['effort'])
    obs = observation(ep, [], C['contract'])
    assert obs == observation(Episode(row, data), [], C['contract'])
    messages, prompt, _ = render(renderer, obs, C)
    assert obs['measurements_remaining'] == 3
    assert [x['compound_id'] for x in obs['available_choices']] == [106,14]
    previous = ROOT.parent/'rl_rorgamma_structural_reversal_20261208'
    matches = 0
    for path in (previous/'results/baseline/untrained').glob('batch-*/sample-*/turn-000.json'):
        saved = read(path)
        if saved['observation']['available_choices'][0]['compound_id'] != 106:
            continue
        assert saved['messages'] == messages and saved['input_ids'] == prompt.to_ints()
        matches += 1
    assert matches == 32
    results, records = [], []
    for compound, reward in ((106,1.),(14,0.)):
        episode = Episode(training, data)
        record = dict(turn=0, ended_with_eos=True, text=canonical(dict(
            action='assay', compound_id=compound, rationale='Assay this analog.')))
        advance(episode, record, [], 0)
        assert record['assay_committed'] and record['immediate_reward']==reward
        assert episode.terminal=='budget_exhausted' and len(episode.measured)==2
        results.append(dict(environment_id=row['environment_id'],immediate_rewards=[reward]))
        records.append([record])
    assert turn_advantages(results,records)[0] == [[1.],[-1.]]
    seeds=set(PLAN['baseline_and_evaluation_seeds'])
    train={PLAN['train_seed_base']+100*g+i for g in range(PLAN['max_groups_per_arm'])
           for i in range(PLAN['rollouts_per_group'])}
    assert len(seeds)==64 and not seeds.intersection(train)
    report=dict(status='passed',matching_archived_prompts=matches,prompt_length=len(prompt.to_ints()),
                first_choices=[106,14],observed_assays=1,prompt_assay_allowance=3,
                reward_106=1,reward_14=0,model_calls=0)
    save(ROOT/'preflight.json',report)
    print(report)


if __name__=='__main__':
    main()
