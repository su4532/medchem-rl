"""Independent reachability controls and replay audit of retained model evidence."""
import argparse
import math
from collections import deque

from objective import ROOT, Episode, digest, random_rollout, read, save, summarize, turn_advantages


def preflight():
    data = read(ROOT/'environment.json')
    row = read(ROOT/'selection.json')['row']
    config = read(ROOT/'configuration.json')
    ep = Episode(data,row)
    # Build trusted search independently of Episode.frontier()/step().
    adj = {n['id']:set() for n in data['nodes']}
    for edge in data['edges']:
        adj[edge['source']].add(edge['target'])
        adj[edge['target']].add(edge['source'])
    activities = {n['id']:n['measurement'].get('p_activity') for n in data['nodes']
                  if n['measurement'].get('relation')=='=' and n['measurement'].get('p_activity') is not None}
    elite = {n for n,v in activities.items() if v >= max(activities.values())-math.log10(3)-1e-10}
    assert elite == ep.elite and row['start_id'] not in elite
    distances = {row['start_id']:0}
    queue = deque([row['start_id']])
    while queue:
        n = queue.popleft()
        for other in adj[n]:
            if other not in distances:
                distances[other] = distances[n]+1
                queue.append(other)
    reach = {}
    for root in adj:
        d = {root:0}; q = deque([root])
        while q:
            n = q.popleft()
            if d[n] == 3: continue
            for other in sorted(adj[n]):
                if other not in d:
                    d[other] = d[n]+1; q.append(other)
        reach[root] = {n:k for n,k in d.items() if 1 <= k <= 3}
    states = {frozenset([row['start_id']]):[]}
    best = (0,[])
    state_counts = []
    for depth in range(row['total_budget']-1):
        following = {}
        for measured,path in states.items():
            options = {}
            for branch in sorted(measured):
                for choice,k in sorted(reach[branch].items()):
                    if choice not in measured:
                        options.setdefault(choice,(branch,k))
            for choice,(branch,k) in options.items():
                new = measured|{choice}
                step = dict(branch_node_id=branch,exact_jumps=k,node_id=choice)
                following.setdefault(new,path+[step])
                score = len(new&elite)
                if score > best[0]: best = score,path+[step]
        states = following
        state_counts.append(len(states))
    assert best[0] > 0, 'Elite unreachable in the actual action space and budget'
    witness = Episode(data,row)
    for step in best[1]:
        witness.step(dict(action='branch',branch_compound_id=witness.to_id[step['branch_node_id']],
                         exact_jumps=step['exact_jumps'],rationale='Trusted oracle branch.'))
        witness.step(dict(action='assay',compound_id=witness.to_id[step['node_id']],rationale='Trusted oracle assay.'))
    assert witness.score()['recovered_elite_count'] == best[0]
    controls = [random_rollout(data,row,config['seed']+900000+i) for i in range(1024)]
    value = dict(status='passed',elite_count=len(elite),elite_shortest_distances=sorted(distances.get(n) for n in elite),
        total_budget=row['total_budget'],new_assays=row['total_budget']-1,
        maximum_recoverable_elites=best[0],maximum_reachable_recall_percent=100*best[0]/len(elite),
        trusted_witness_steps=best[1],states_by_assay=state_counts,
        random_control=summarize(controls),
        control_note='Privileged evaluator-only reachability ceiling, not a policy result; random chooses measured-branch/distance uniformly then an endpoint uniformly.')
    save(ROOT/'offline-preflight.json',value)
    print({k:v for k,v in value.items() if k not in ('trusted_witness_steps','random_control')})
    print({'random_mean_elite_recall_percent':value['random_control']['mean_elite_recall_percent']})


def postrun():
    from run import CONFIG, Runner, advance, render
    runner = Runner()
    frozen = read(ROOT/'experiment.json')
    assert digest(ROOT/'configuration.json') == frozen['configuration_sha256']
    assert digest(ROOT/'environment.json') == frozen['environment_sha256']
    for name,sha in frozen['sources'].items():
        assert digest(ROOT/'source'/name) == sha, name
    all_results = {}
    records_count = 0
    for path in sorted(ROOT.glob('**/sample-*/result.json')):
        ep = Episode(runner.data,runner.row)
        records = [read(p) for p in sorted(path.parent.glob('turn-*.json'))]
        feedback,rejected = [],0
        for turn,record in enumerate(records):
            assert record['turn'] == turn
            expected = ep.observation(feedback)
            expected['response_token_limit'] = CONFIG['max_tokens']
            assert record['observation'] == expected
            messages,prompt,_ = render(runner.renderer,expected)
            assert record['input_ids'] == prompt.to_ints() and record['messages'] == messages
            request = read(path.parent/f'request-{turn:03d}.json')
            assert request['messages'] == messages
            assert request['prompt'] == prompt.model_dump(mode='json')
            assert request['assay_index'] == record['assay_index']
            assert request['sampling_params'] == record['sampling_params']
            before = dict(record)
            feedback,rejected = advance(ep,record,feedback,rejected)
            assert record == before
            records_count += 1
        assert ep.terminal
        result = read(path)
        for key,value in ep.score().items():
            assert result[key] == value,(path,key)
        all_results[str(path.parent)] = result,records
    groups = 0
    informative = 0
    for folder in sorted((ROOT/'training').glob('group-*')):
        results,episodes = zip(*(all_results[str(p)] for p in sorted(folder.glob('sample-*'))))
        _,expected = turn_advantages(results,episodes,CONFIG['gamma'])
        assert read(folder/'advantages.json') == expected
        metric = read(folder/'update.json')
        informative += int(metric['optimizer_step'])
        groups += 1
        assert len({r['seed'] for r in results}) == CONFIG['group_size']
        if metric['optimizer_step']:
            assert math.isfinite(metric['gradient']) and metric['gradient'] > 0
            audits = list(folder.glob('attempts/*/likelihood-audit.json'))
            assert audits and all(read(p)['pass_guard'] for p in audits)
    progress = read(ROOT/'progress.json')
    assert informative == progress['updates'] and groups == progress['completed_groups']
    report = read(ROOT/'report.json')
    for label in ('baseline',f'final-update-{progress["updates"]:03d}'):
        values = [r for p,(r,_) in all_results.items() if f'/evaluation/{label}/' in p]
        expected = summarize(values)
        actual = read(ROOT/'evaluation'/label/'summary.json')
        for key,value in expected.items():
            assert actual[key] == value,(label,key)
    value = dict(status='passed',replayed_rollouts=len(all_results),verified_wire_records=records_count,
                 training_groups=groups,optimizer_updates=informative,
                 source_hashes_verified=True,per_turn_advantages_verified=True,
                 private_labels_excluded_from_messages=True)
    save(ROOT/'postrun-audit.json',value)
    print(value)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--postrun',action='store_true')
    args = parser.parse_args()
    postrun() if args.postrun else preflight()
