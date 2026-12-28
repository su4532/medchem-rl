"""Descriptive comparison conditional on the number measured. Never rescore a partial batch as an official round."""
import csv, json
from pathlib import Path
s=json.load(open('../external_acquisition_check.WwIhiV/screen-1985.json'))
labels=dict(zip(s['relevance_genes'],s['hit'],strict=True))
official=list(csv.DictReader(open('comparison.csv')))
rows=[]
for arm in ('real','hidden'):
    sequences={}
    for policy in ('base','rl300'):
        ordered=[]
        for k in range(1,11):
            d=Path('branches')/policy/('shared' if k==1 else arm)
            dec=json.load(open(d/f'{k:02}-summary.json'))
            ordered.extend(labels[g] for g in dec['selected'] if g in labels)
        sequences[policy]=ordered
        summary=next(r for r in official if r['protocol']=='retry' and r['model']==policy and r['feedback']==arm)
        assert (len(ordered),sum(ordered))==(int(summary['measured']),int(summary['hits']))
    n=min(map(len,sequences.values()))
    rows.append(dict(feedback=arm,first_n_valid_measurements=n,base_hits=sum(sequences['base'][:n]),rl300_hits=sum(sequences['rl300'][:n])))
with open('matched-counts.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
print(rows)
