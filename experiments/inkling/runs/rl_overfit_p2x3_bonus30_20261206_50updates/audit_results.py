"""Independently replay saved assay actions and elite scores; makes no API calls."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def audit_episode(folder, row, data):
    nodes = {n['id']: n for n in data['nodes']}
    ordered = sorted(nodes, key=lambda n: hashlib.sha256((row['id_key']+n).encode()).digest())
    ids = {i+1: n for i, n in enumerate(ordered)}
    adj = {n: set() for n in nodes}
    for edge in data['edges']:
        a,b = edge['source'],edge['target']; adj[a].add(b); adj[b].add(a)
    exact = {n: v['measurement']['p_activity'] for n,v in nodes.items()
             if v['measurement'].get('relation','=') == '=' and v['measurement'].get('p_activity') is not None}
    best = max(exact.values())
    elites = {n for n,v in exact.items() if v >= best-math.log10(3)-1e-10}
    measured = [row['start_id']]
    branch = None
    total_reward = 0.
    cache = {}
    for file in sorted(folder.glob('turn-*.json')):
        rec = read(file)
        assert rec['observation']['measurements_used'] == len(measured)
        assert len(rec['observation']['assay_history']) == len(measured)
        assert [ids[v['compound_id']] for v in rec['observation']['assay_history']] == measured
        assert rec['assay_index'] == len(measured)-1
        action = rec.get('action')
        if not action:
            assert rec.get('error') or rec.get('parse_error')
            assert not rec['assay_committed']
            continue
        if action['action'] == 'branch':
            assert branch is None
            b = ids[action['branch_compound_id']]
            k = action['exact_jumps']
            assert b in measured and k in (1,2,3)
            if b not in cache:
                dist={b:0}; q=deque([b])
                while q:
                    a=q.popleft()
                    for z in adj[a]-dist.keys():dist[z]=dist[a]+1;q.append(z)
                cache[b]=dist
            branch=(b,k)
            assert not rec['assay_committed'] and rec['immediate_reward']==0
        else:
            assert action['action']=='assay' and branch is not None
            target=ids[action['compound_id']]
            assert target not in measured and cache[branch[0]].get(target)==branch[1]
            assert len(measured)<row['total_budget']
            before=max(exact[n] for n in measured if n in exact)
            measured.append(target)
            after=max(exact[n] for n in measured if n in exact)
            elite_reward=int(target in elites)/len(elites)
            auxiliary=.05*(after-before)/(best-exact[row['start_id']])
            assert math.isclose(rec['elite_immediate_reward'],elite_reward,abs_tol=1e-10)
            assert math.isclose(rec['auxiliary_immediate_reward'],auxiliary,abs_tol=1e-10)
            assert math.isclose(rec['immediate_reward'],elite_reward+auxiliary,abs_tol=1e-10)
            total_reward+=elite_reward+auxiliary
            branch=None
    result=read(folder/'result.json')
    assert result['measured_node_ids']==measured
    assert result['elite_count']==len(elites)
    assert result['elite_recovered']==len(set(measured)&elites)
    assert result['measurements']==len(measured)<=row['total_budget']
    assert math.isclose(result['elite_recall_percent'],100*len(set(measured)&elites)/len(elites),abs_tol=1e-10)
    assert math.isclose(result['training_reward'],total_reward,abs_tol=1e-10)
    if result['termination']=='budget_exhausted':assert len(measured)==row['total_budget']
    return dict(path=str(folder.relative_to(ROOT)),measurements=len(measured),elite_recall_percent=result['elite_recall_percent'])


if __name__=='__main__':
    row=read(ROOT/'private/row.json');data=read(ROOT/'private/environment.json')
    results=[audit_episode(f.parent,row,data) for f in sorted((ROOT/'results').rglob('result.json'))]
    output=dict(status='pass',completed_episodes=len(results),results=results,
                scope='Independent graph-distance, distinct acquisition, reward decomposition and elite-count replay; incomplete episodes excluded.')
    (ROOT/'results/independent-replay.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(status='pass',completed_episodes=len(results))))
