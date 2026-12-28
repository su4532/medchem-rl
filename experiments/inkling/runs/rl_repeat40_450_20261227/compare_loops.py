"""Post-evaluation only. Consume fixed files with no model calls."""
from pathlib import Path
from statistics import mean, median
import gzip,json,hashlib,itertools
from repeat_cost import detect
root=Path(__file__).resolve().parent
control=root.parent/'rl_async32_450_20261227'/'heldout'
experiment=root/'heldout'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(folder,plan):
    verification=read(folder/'verified.json')
    assert all(digest(folder/f)==v for f,v in verification['hashes'].items())
    result=read(folder/'report.json')
    assert verification['checkpoint']==result['checkpoint'] and result['assay_budget_percent']==20
    actual=read(folder/'plan.json')
    for key in ['targets','seeds','assay_budget','max_active_requests']:
        assert actual[key]==plan[key]
    assert all(actual['config'][k]==v for k,v in plan['config'].items() if k!='display_name')
    scores=result['evaluation']['targets']
    lengths=[];heavy=cuts=heavycuts=rep=valid=0; per_target={}
    for target in plan['targets']:
        rows=scores[target]['episodes']
        assert len(rows)==8 and [e['seed'] for e in rows]==plan['seeds'][target]
        per_target[target]=mean(e['elite_recall_percent'] for e in rows)
        for j,e in enumerate(rows):
            valid+=e['new_assays']
            for i in range(e['turns']):
                file=folder/'evaluation/update-500'/target/f'sample-{j:02d}'/f'raw-{i:03d}.json.gz'
                r=json.loads(gzip.decompress(file.read_bytes()))['sequences'][0]
                regions,n,h,s=detect(r['tokens'])
                cut=r['stop_reason']=='length'
                assert cut==(i+1==e['turns'] and e['termination']=='output_limit')
                lengths.append(n)
                rep+=sum(b-a for a,b in regions)
                heavy+=int(2*h>s)
                cuts+=cut
                heavycuts+=int(cut and 2*h>s)
    return dict(rollouts=64,turns=len(lengths),repeated40_tokens=rep,reasoning_tokens=sum(lengths),
        mean_reasoning=mean(lengths),median_reasoning=median(lengths),heavy_turns=heavy,cutoffs=cuts,
        heavy_cutoffs=heavycuts,assays=valid,macro_recall_pct=mean(per_target.values()),targets=per_target)
if __name__=='__main__':
    assert not (root/'STOP').exists()
    assert digest(control/'report.json')=='09bdefeb9edc8a0439cd6afafe03614e6fa1a1ed4e2e73f41c4558e21a0c17c8'
    plan=read(control/'plan.json')
    old,new=[summary(f,plan) for f in (control,experiment)]
    assert (old['cutoffs'],old['heavy_cutoffs'])==(62,53)
    delta=[new['targets'][k]-old['targets'][k] for k in plan['targets']]
    p=mean(abs(sum(a*b for a,b in zip(delta,sign)))>=abs(sum(delta))-1e-10 for sign in itertools.product((-1,1),repeat=8))
    summary=dict(original_500=old,repeat40_500=new,macro_delta_pp=mean(delta),target_p=p)
    q=experiment/'repetition-summary.json'
    if q.exists():assert read(q)==summary
    else:
        tmp=q.with_suffix('.tmp')
        tmp.write_text(json.dumps(summary,indent=2)+'\n')
        tmp.replace(q)
    print(json.dumps(summary),flush=True)
