"""Independent raw-label/graph checks and paired, within-target comparisons."""
from collections import Counter,deque
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from common import load_panel,read,save


def inspect(output,rows,data):
    r=output['result'];item=r['item'];row=rows[item['environment_id']]
    nodes={n['id']:n for n in data[item['environment_id']]['nodes']}
    ordered=sorted(nodes,key=lambda n:hashlib.sha256((row['id_key']+n).encode()).digest())
    to_node={i+1:n for i,n in enumerate(ordered)}
    to_id={n:i for i,n in to_node.items()}
    values={n:x['measurement'].get('p_activity') for n,x in nodes.items()}
    elite={n for n,v in values.items() if v is not None and v>=max(x for x in values.values() if x is not None)-math.log10(3)-1e-10}
    measured=[row['start_id']];branch=None;actions=[];words=[];texts=[]
    adj={n:set() for n in nodes}
    for e in data[item['environment_id']]['edges']:
        adj[e['source']].add(e['target']);adj[e['target']].add(e['source'])
    history=[]
    for t in output['trace']:
        obs=t['observation']
        assert [to_node[x['compound_id']] for x in obs['assay_history']]==measured
        assert obs['prior_decisions']==history
        for x in obs['assay_history']:
            expected=nodes[to_node[x['compound_id']]]['measurement']
            assert all(v==expected.get(k) for k,v in x['measurement'].items())
        assert obs['measurements_used']==len(measured) and obs['measurements_remaining']==len(nodes)//20-len(measured)
        text=t['response'];texts.append(text)
        words.append(len(text.split('<think>',1)[-1].split('</think>',1)[0].split()) if '</think>' in text else 0)
        a=t.get('action')
        if a is None:continue
        assert a['action'] in ('branch','assay')
        history.append(a);actions.append({k:v for k,v in a.items() if k!='rationale'})
        if a['action']=='branch':
            source=to_node[a['branch_compound_id']]
            assert source in measured and a['exact_jumps'] in (1,2,3)
            branch=a
        elif a['action']=='assay':
            assert branch is not None
            source=to_node[branch['branch_compound_id']];target=to_node[a['compound_id']]
            distances={source:0};q=deque([source])
            while q:
                n=q.popleft()
                for nxt in adj[n]:
                    if nxt not in distances:distances[nxt]=distances[n]+1;q.append(nxt)
            assert target not in measured and distances[target]==branch['exact_jumps']
            measured.append(target);branch=None
    assert measured==r['measured_node_ids'] and len(measured)<=len(nodes)//20
    assert r['termination']!='model_stop'
    hit=bool(set(measured)&elite)
    gain=max(values[n] for n in measured if values[n] is not None)-values[measured[0]]
    assert r['success']==hit and r['binary_reward']==int(hit)
    assert abs(r['pactivity_gain']-gain)<1e-10 and abs(r['training_reward']-(gain+5*hit))<1e-10
    return dict(key=f"{item['environment_id']}:{item['seed']}",target=row['target'],seed=item['seed'],
        success=int(hit),gain=gain,reward=gain+5*hit,start=values[measured[0]],final=values[measured[0]]+gain,
        path=[to_id[n] for n in measured],measurements=len(measured),termination=r['termination'],
        actions=actions,reasoning_words=words,first_response=texts[0],responses=texts,
        output_tokens=r['output_tokens'])


def summarize(episodes):
    return dict(n=len(episodes),hits=sum(e['success'] for e in episodes),
        pass_rate=np.mean([e['success'] for e in episodes]).item(),
        mean_start_pactivity=np.mean([e['start'] for e in episodes]).item(),
        mean_final_pactivity=np.mean([e['final'] for e in episodes]).item(),
        mean_gain=np.mean([e['gain'] for e in episodes]).item(),
        mean_reward=np.mean([e['reward'] for e in episodes]).item(),
        mean_measurements=np.mean([e['measurements'] for e in episodes]).item(),
        terminations=dict(Counter(e['termination'] for e in episodes)),
        jump_counts=dict(Counter(a['exact_jumps'] for e in episodes for a in e['actions'] if a['action']=='branch')),
        mean_reasoning_words_per_turn=np.mean([w for e in episodes for w in e['reasoning_words']]).item())


def paired(a,b):
    b={e['key']:e for e in b};pairs=[(x,b[x['key']]) for x in a];assert len(pairs)==len(b)
    improved=sum(y['success']>x['success'] for x,y in pairs)
    regressed=sum(y['success']<x['success'] for x,y in pairs)
    discordant=improved+regressed
    p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(improved,regressed)+1))/2**discordant) if discordant else 1.
    rng=np.random.default_rng(20261126);deltas={}
    for metric in ('success','gain','reward'):
        by_target={t:np.array([y[metric]-x[metric] for x,y in pairs if x['target']==t]) for t in sorted({x['target'] for x,y in pairs})}
        boot=np.mean([rng.choice(v,size=(10000,len(v)),replace=True).mean(1) for v in by_target.values()],axis=0)
        deltas[metric]=dict(mean=float(np.mean([y[metric]-x[metric] for x,y in pairs])),
            within_target_paired_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
    return dict(n=len(pairs),new_successes=improved,lost_successes=regressed,exact_mcnemar_p=p,
        changed_paths=sum(x['path']!=y['path'] for x,y in pairs),
        changed_action_sequences=sum(x['actions']!=y['actions'] for x,y in pairs),
        changed_first_response=sum(x['first_response']!=y['first_response'] for x,y in pairs),
        changed_full_responses=sum(x['responses']!=y['responses'] for x,y in pairs),deltas=deltas)


def main():
    rows,data=load_panel();conditions={};summaries={}
    for p in sorted((ROOT/'evaluations').glob('*.json')):
        raw=read(p);eps=[inspect(o,rows,data) for o in raw['outputs']]
        conditions[p.stem]=eps
        summaries[p.stem]=dict(overall=summarize(eps),per_target={t:summarize([e for e in eps if e['target']==t]) for t in sorted({e['target'] for e in eps})})
    comparisons={}
    if all(k in conditions for k in ('matched-original-off','matched-original-on')):
        comparisons['original_on_minus_off']=paired(conditions['matched-original-off'],conditions['matched-original-on'])
    for baseline in ('shaped-contract-base','shaped-contract-original-adapter'):
        if baseline not in conditions:continue
        for label in conditions:
            if label.startswith(('gepa-','shaped-rl-')):
                comparisons[label+'_minus_'+baseline]=paired(conditions[baseline],conditions[label])
    save(ROOT/'analysis/results.json',dict(conditions=summaries,paired=comparisons,
        interpretation='Paired seed variation on the same five training targets and starts; not new-target generalization.',
        independent_raw_label_graph_audit_episodes=sum(len(v) for v in conditions.values())))
    save(ROOT/'analysis/episodes.json',conditions)
    lines=['Condition | Hits / episodes | Mean pActivity gain | Mean shaped reward']
    for label,value in summaries.items():
        s=value['overall'];lines.append(f"{label} | {s['hits']}/{s['n']} | {s['mean_gain']:.4f} | {s['mean_reward']:.4f}")
    (ROOT/'analysis/REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
