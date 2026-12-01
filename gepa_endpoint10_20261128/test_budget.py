"""Independent budget/reward checks, valid elite paths, and invalid actions."""
from collections import deque
import math
import experiment
from experiment import Endpoint, Episode, InvalidAction, shaped_score, SEED, render, Adapter
from budget import budget_row, observation, task_rules


def main():
    endpoint=Endpoint();cases=0
    for env,row in endpoint.rows.items():
        data=endpoint.data[env]
        exact={n['id']:n['measurement']['p_activity'] for n in data['nodes']}
        threshold=max(v for v in exact.values() if v is not None)-math.log10(3)
        elites={n for n,v in exact.items() if v is not None and v>=threshold-1e-10}
        for percent in (5,10):
            ep=Episode(budget_row(row,percent),data);limit=len(data['nodes'])*percent//100
            assert len(ep.measured)==1 and not shaped_score(ep)['success']
            start_obs=observation(ep,[],percent)
            assert start_obs['total_measurements_allowed']==limit
            assert start_obs['measurements_remaining']==limit-1
            assert f'floor({percent/100:.2f}*N)' in start_obs['task']
            # A shortest valid path to a private elite is a positive verifier control.
            parent={row['start_id']:None};queue=deque(parent)
            while queue:
                n=queue.popleft()
                if n in elites:break
                for x in ep.adj[n]:
                    if x not in parent:parent[x]=n;queue.append(x)
            path=[]
            while n is not None:path.append(n);n=parent[n]
            path.reverse();at=0
            while at<len(path)-1:
                nxt=min(at+3,len(path)-1)
                ep.step(dict(action='branch',branch_compound_id=ep.to_id[path[at]],exact_jumps=nxt-at,rationale='Known valid path.'))
                ep.step(dict(action='assay',compound_id=ep.to_id[path[nxt]],rationale='Known valid endpoint.'))
                at=nxt
            assert shaped_score(ep)['success'] and len(ep.measured)<=limit
            # Spend remaining allowance; early elite recovery must not terminate.
            while not ep.terminal:
                obs=observation(ep,[],percent)
                assert obs['measurements_remaining']==limit-len(ep.measured)
                b=obs['branch_options'][0]
                ep.step(dict(action='branch',branch_compound_id=b['compound_id'],exact_jumps=b['available_exact_jumps'][0],rationale='Valid branch.'))
                endpoint_id=ep.observation()['available_choices'][0]['compound_id']
                ep.step(dict(action='assay',compound_id=endpoint_id,rationale='Valid endpoint.'))
            assert len(ep.measured)==limit and ep.terminal=='budget_exhausted'
            s=shaped_score(ep)
            expected=max(exact[n] for n in ep.measured if exact[n] is not None)-exact[row['start_id']]+5
            assert abs(s['training_reward']-expected)<1e-10
            for bad in [dict(action='assay',compound_id=ep.to_id[row['start_id']],rationale='Repeat assay.'),
                        dict(action='branch',branch_compound_id=999999,exact_jumps=1,rationale='Unknown anchor.')]:
                fresh=Episode(budget_row(row,percent),data)
                try:fresh.step(bad)
                except InvalidAction:pass
                else:raise AssertionError('Illegal action admitted')
                assert fresh.measured==[row['start_id']]
            cases+=1
    # Reflection must describe the actual budget of each mixed-budget episode.
    from gepa.core.adapter import EvaluationBatch
    trajectories=[]
    for pct in (5,10):
        trajectories.append(dict(result=dict(item=dict(assay_budget_percent=pct),training_reward=1.,
            pactivity_gain=1.,success=False,measurements=4,termination='budget'),
            trace=[dict(observation=dict(task=task_rules(pct)))]))
    records=Adapter(None).make_reflective_dataset({'strategy':SEED},
        EvaluationBatch(outputs=[],scores=[],trajectories=trajectories),['strategy'])['strategy']
    assert [x['Inputs']['fixed_task_contract'] for x in records]==[task_rules(5),task_rules(10)]
    assert all(render(SEED,pct).endswith(task_rules(pct)) for pct in (5,10))
    assert sum(x['assay_budget_percent']==10 for x in experiment.protocol()['train'])==15
    print(f'PASS: {cases} target/budget cases; reachable elite controls, exact reward and allowance, illegal actions, and mixed-budget reviewer contracts.')


if __name__=='__main__':main()
