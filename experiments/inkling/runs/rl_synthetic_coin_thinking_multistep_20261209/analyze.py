"""Audit multistep outcomes and replay on-policy provenance from saved records."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'execution_v2/results'

def load(path):return json.loads(path.read_text())
def rows(path):return [load(p) for p in sorted(path.glob('[0-9]*.json'))]

def wilson(k,n):
    z=1.959963984540054
    middle=(k/n+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return [100*(middle-radius),100*(middle+radius)]

def main():
    report=load(OUT/'report.json');plan=load(OUT/'plan.json')
    assert hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest()==plan['source_sha256']
    assert hashlib.sha256((ROOT/'execution_v2/run.py').read_bytes()).hexdigest()==plan['execution_wrapper_sha256']
    table=[]
    for result in report['results']:
        mode,target=result['mode'],result['rewarded']
        folder=OUT/mode/f'reward-{target}'
        before=rows(Path(plan['baseline'])/mode/'baseline');after=rows(folder/'evaluation')
        assert [r['seed'] for r in before]==[r['seed'] for r in after]==plan['evaluation_seeds']
        assert all(r['input_ids']==before[0]['input_ids'] for r in before+after)
        n=len(before);start=sum(r['label']==target for r in before);final=sum(r['label']==target for r in after)
        towards=sum(a['label']!=target and b['label']==target for a,b in zip(before,after,strict=True))
        away=sum(a['label']==target and b['label']!=target for a,b in zip(before,after,strict=True))
        discordant=towards+away
        p=min(1.,2*sum(math.comb(discordant,i) for i in range(min(towards,away)+1))/2**discordant)
        delta=100*(final-start)/n
        assert delta==result['comparison']['change_pp'] and abs(p-result['comparison']['paired_exact_p'])<1e-12
        version=plan['initial']['state'];max_error=0.;sample_count=0;training_curve=[]
        for step in range(1,result['optimizer_steps']+1):
            dest=folder/'training'/f'step-{step:02d}'
            b=load(dest/'batch.json');batch=[r for g in b['groups'] for r in g]
            assert len(batch)==32 and len(b['groups'])==4
            assert all(r['behavior_version']==version for r in batch)
            assert not set(r['seed'] for r in batch)&set(plan['evaluation_seeds'])
            credits=load(dest/'credit.json')['advantages']
            assert all((a[0]>0)==(r['label']==target) for r,a in zip(batch,credits,strict=True))
            assert abs(sum(a[0] for a in credits))<1e-12
            metrics=load(dest/'metrics.json')
            max_error=max(max_error,metrics['max_likelihood_error'])
            assert metrics['grad_l2']>0
            version=load(dest/'sampler.json')['version']
            sample_count+=len(batch)
            training_curve.append(metrics)
        assert all(r['behavior_version']==version for r in after)
        row=dict(mode=mode,rewarded=target,optimizer_steps=result['optimizer_steps'],ending=result['ending'],
            start_count=start,final_count=final,n=n,start_percent=100*start/n,final_percent=100*final/n,
            change_pp=delta,paired_exact_p=p,start_wilson95=wilson(start,n),final_wilson95=wilson(final,n),
            invalid_before=sum(r['label'] is None for r in before),invalid_after=sum(r['label'] is None for r in after),
            thinking_before=sum(r['has_thinking'] for r in before),thinking_after=sum(r['has_thinking'] for r in after),
            mean_thinking_tokens_before=statistics.mean(r['thinking_tokens'] for r in before),
            mean_thinking_tokens_after=statistics.mean(r['thinking_tokens'] for r in after),
            trained_completions=sample_count,max_likelihood_error=max_error,
            training_curve=training_curve,checkpoint=result['checkpoint'])
        table.append(row)
    output=dict(rows=table,audit='Raw outcomes and all optimizer steps verified; every training batch matches its immediately preceding policy snapshot; holdout seeds disjoint',
        caveat='One training run per condition; paired evaluation uncertainty excludes optimizer-run variation and prompt-selection uncertainty')
    (OUT/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='rows'},indent=2))
    for r in table:print(json.dumps({k:v for k,v in r.items() if k!='training_curve'}))

if __name__=='__main__':main()
