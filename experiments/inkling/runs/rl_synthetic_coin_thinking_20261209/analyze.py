"""Recompute the completed comparison from immutable sample records."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
EXECUTION=ROOT/'execution_v2'
OUT=EXECUTION/'results'

def load(path):
    return json.loads(path.read_text())

def rows(folder):
    return [load(p) for p in sorted(folder.glob('[0-9]*.json'))]

def wilson(k,n):
    z=1.959963984540054
    center=(k/n+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return [100*(center-radius),100*(center+radius)]

def main():
    report=load(OUT/'report.json')
    plan=load(OUT/'plan.json')
    assert hashlib.sha256((EXECUTION/'run.py').read_bytes()).hexdigest()==plan['source_sha256']
    table=[]
    for result in report['results']:
        mode,target=result['mode'],result['rewarded']
        if result['status']!='complete':
            table.append(result);continue
        before=rows(OUT/mode/'baseline')
        after=rows(OUT/mode/f'reward-{target}'/'evaluation')
        assert len(before)==len(after)==plan['eval_n']
        assert [r['seed'] for r in before]==[r['seed'] for r in after]
        assert all(r['input_ids']==before[0]['input_ids'] for r in before+after)
        start=sum(r['label']==target for r in before)
        final=sum(r['label']==target for r in after)
        towards=sum(a['label']!=target and b['label']==target for a,b in zip(before,after,strict=True))
        away=sum(a['label']==target and b['label']!=target for a,b in zip(before,after,strict=True))
        delta=100*(final-start)/len(before)
        assert delta==result['comparison']['change_pp']
        assert (towards,away)==(result['comparison']['towards'],result['comparison']['away'])
        batch=load(OUT/mode/'batch.json')
        training=[r for g in batch['groups'] for r in g]
        assert len(training)==32
        assert not set(r['seed'] for r in training)&set(r['seed'] for r in before)
        credit_a=load(OUT/mode/'reward-A/credit.json')['advantages']
        credit_b=load(OUT/mode/'reward-B/credit.json')['advantages']
        assert all(abs(a[0]+b[0])<1e-12 for a,b in zip(credit_a,credit_b,strict=True))
        row=dict(mode=mode,rewarded=target,n=len(before),start_count=start,final_count=final,
            start_percent=100*start/len(before),final_percent=100*final/len(after),change_pp=delta,
            start_wilson95=wilson(start,len(before)),final_wilson95=wilson(final,len(after)),
            paired_exact_p=result['comparison']['paired_exact_p'],towards=towards,away=away,
            invalid_before=sum(r['label'] is None for r in before),invalid_after=sum(r['label'] is None for r in after),
            thinking_before=sum(r['has_thinking'] for r in before),thinking_after=sum(r['has_thinking'] for r in after),
            mean_thinking_tokens_before=statistics.mean(r['thinking_tokens'] for r in before),
            mean_thinking_tokens_after=statistics.mean(r['thinking_tokens'] for r in after),
            mean_training_thinking_tokens=statistics.mean(r['thinking_tokens'] for r in training),
            training_counts=dict(Counter(r['label'] for r in training)),
            max_likelihood_error=result['max_likelihood_error'],
            checkpoint=result.get('checkpoint'))
        table.append(row)
    improvements={mode:statistics.mean(r['change_pp'] for r in table if r['mode']==mode)
                  for mode in ['thinking','direct'] if all('change_pp' in r for r in table if r['mode']==mode)}
    output=dict(rows=table,mean_rewarded_choice_change_pp=improvements,
        thinking_minus_direct_change_pp=improvements.get('thinking',0)-improvements.get('direct',0),
        inference_scope='Evaluation sampling uncertainty only; one training realization per cell',
        audit='Raw saved outcomes reproduce reported counts and changes; train and evaluation seeds disjoint',
        plan_sha256=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest())
    (OUT/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
