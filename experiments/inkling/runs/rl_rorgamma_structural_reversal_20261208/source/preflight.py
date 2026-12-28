"""Offline route tests, rendered prompt comparison, and walkthrough evidence."""
import json

from tml_renderers import renderers

from common import observation
from credit import turn_advantages
from environment import Episode, canonical, row_with_order, save
from provider import advance, render
from run import C, PLAN, ROOT, balanced, load_environment, summarize


def main():
    row, graph = load_environment()
    renderer = renderers.Inkling2(effort=C['effort'])
    rollout_records = {}
    cases = {}
    walkthrough = {}

    def visible(ep):
        obs = observation(ep, [], C['contract'])
        return dict(
            choices=[a['compound_id'] for a in obs['available_choices']],
            history=[dict(compound=a['compound_id'], p_activity=a['measurement']['p_activity'])
                     for a in obs['assay_history']],
            new_assays_used=obs['measurements_used'] - 1)

    for paid in ('A','B'):
        for picked in ('A','B'):
            ep = Episode(dict(row,rewarded_route=paid),graph)
            states = [visible(ep)]
            turns, records, reward = [], [], []
            assert states[0]['choices'] == [106,14]
            for i,node in enumerate(row['routes'][picked]):
                obs=observation(ep,[],C['contract'])
                messages,prompt,_=render(renderer,obs,C)
                assert obs['response_token_limit']==C['max_new_tokens']
                assert all('rewarded_route' not in message['content'] for message in messages)
                turns.append(prompt.to_ints())
                if i==1:
                    other='B' if picked=='A' else 'A'
                    illegal=dict(ended_with_eos=True,text=canonical(
                        dict(action='assay',compound_id=ep.to_id[row['routes'][other][0]],rationale='Try switching routes.')))
                    advance(ep,illegal,[],0)
                    assert illegal['error'] and illegal['immediate_reward']==0 and len(ep.measured)==2
                record=dict(turn=i,ended_with_eos=True,text=canonical(
                    dict(action='assay',compound_id=ep.to_id[node],rationale='Measure the listed route compound.')))
                advance(ep,record,[],0)
                assert record['assay_committed']
                records.append(record)
                reward.append(record['immediate_reward'])
                states.append(visible(ep))
            assert ep.terminal=='budget_exhausted' and ep.first_choice==picked
            assert reward==[0,0,int(paid==picked)]
            assert [len(s['choices']) for s in states]==[2,1,1,0]
            assert ep.score()['training_reward']==sum(reward)
            # An interrupted route never pays, regardless of its first choice.
            partial=Episode(dict(row,rewarded_route=paid),graph)
            advance(partial,dict(records[0]),[],0)
            advance(partial,dict(ended_with_eos=False,text=''),[],0)
            assert partial.score()['training_reward']==0
            rollout_records[paid,picked]=(records,reward)
            if paid=='A':
                cases[picked]=turns
                walkthrough[picked]=states
            else:
                assert turns==cases[picked], 'Reward label changed model-visible tokens'

    for paid in ('A','B'):
        records,reward=zip(*(rollout_records[paid,pick] for pick in ('A','B')))
        ds=[dict(environment_id=row['environment_id'],immediate_rewards=r) for r in reward]
        advantages,_=turn_advantages(ds,records,gamma=1.)
        assert advantages==([[1.]*3,[-1.]*3] if paid=='A' else [[-1.]*3,[1.]*3])
    seeds=set(PLAN['baseline_and_evaluation_seeds'])
    assert len(seeds)==64
    assert not any(PLAN['train_seed_base']+100*g+i in seeds
                   for g in range(PLAN['max_groups_per_arm']) for i in range(8))
    fixture=[]
    for i, seed in enumerate(sorted(seeds)):
        item=row_with_order(row, seed)
        a=observation(Episode(item,graph),[],C['contract'])
        b=observation(Episode(row,graph),[],C['contract'])
        if i%2:b['available_choices'].reverse()
        assert a==b
        assert [v['compound_id'] for v in a['available_choices']]==([106,14] if i%2==0 else [14,106])
        fixture.append(dict(first_display_order=item['first_display_order'],
            first_choice='A' if i%4<2 else 'B',termination='budget_exhausted',training_reward=0.))
    assert balanced(summarize(fixture))
    pure_order=[dict(e,first_choice=e['first_display_order'][0]) for e in fixture]
    assert not balanced(summarize(pure_order))
    report=dict(status='passed',model_calls=0,real_graph_nodes=7,verified_edges=6,
         tested_reward_routes=4,illegal_switch_rejected=True,partial_rollouts_pay_zero=True,
         same_rendered_inputs_across_reward_arms=True,terminal_payoff_propagates_to_first_choice=True,
         counterbalanced_order_and_balance_gate_verified=True,
         training_launched=False,baseline_balance_measured=False,
         first_choices=walkthrough['A'][0]['choices'])
    save(ROOT/'preflight.json',report)
    save(ROOT/'web/walkthrough.json',walkthrough)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
