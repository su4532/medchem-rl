import csv,json
from statistics import median,mean
from pathlib import Path
from collections import defaultdict,Counter
from math import comb,isclose
cases=list(csv.DictReader(open('minos-seeded.csv')))
index=json.load(open('minos-manifest.json'))
stats=json.load(open('minos-scores.json'))
assert len(stats)==34 and all(s['n']==1021880 for s in stats)
by=defaultdict(list)
total=0
for r in cases:
 by[r['screen']].append(r)
 n=int(r['library'])-5
 b=int(r['strictly_better'])
 assert 0<b<n
 assert isclose(1-comb(n-b,100)/comb(n,100),float(r['random_improve_at_100']),abs_tol=1e-12)
assert len(by)==29 and all(len(a)==5 for a in by.values())
chance=lambda a:mean(float(r['random_improve_at_100']) for r in a)
v=[int(r['strictly_better']) for r in cases]
rows=['# Minos public data check','',
'The [Minos Strelka 1.0.0 release](https://huggingface.co/datasets/Leash-Biosciences/minos/tree/556491767f3b661a3c53a4a45c82f6755d3f9327/minos-strelka-1.0.0) can be accessed without a login. All 34 score tables downloaded and passed SHA-256 verification against the release manifest. Each has 1,021,880 distinct molecule IDs and a score for every row. The molecule catalog has the same digest across screens. The 34,743,920 rows therefore reuse a single benzimidazole library across screens. A row with a score is not necessarily a confirmed hit.',
'',
'The seeded family contains 145 instances on 29 screens. Each instance provides five confirmed hits and a budget of 100 additional tests. The cold-start family has 34 tasks. Report the families separately. For seeded results, average starts within screens before averaging screens. Several screens are variants or close relatives, including seven PDE4 screens. GSK3B also appears in the LeadOptBench held-out panel. Consider a sensitivity analysis grouped by target family and one excluding GSK3B.',
'',
'## How much room is there to improve?','',
f'All 145 sets have stronger confirmed hits. Across starts the count ranges from {min(v):,} to {max(v):,} with median {median(v):,}. The exact probability of beating the best starting hit at least once under uniform random selection averages {chance(cases):.2%}. This diagnostic uses 100 distinct compounds drawn without replacement from the library excluding the five starts. It is a mathematical reference, independent of the search interface. It is not the official score or an observed model result.',
'',
'The official score is the positive gain over the best starting score divided by the gap to the best confirmed score in the screen. Values are clipped to [0,1]. Only rows marked hit = 1 count. The count below is the number of confirmed hits strictly above the best supplied score. The range covers the five starts.',
'',
'| Screen | Confirmed hits | Stronger hits, min–max | Chance of improvement in 100 tests, mean |',
'|---|---:|---:|---:|']
for t,x in sorted(by.items(),key=lambda e:chance(e[1]),reverse=True):
 b=[int(r['strictly_better']) for r in x]
 rows.append(f"| {t} | {int(x[0]['confirmed']):,} | {min(b):,}–{max(b):,} | {chance(x):.1%} |")
rows.extend(['','[Per-instance CSV](minos-seeded.csv) · [Aggregate verification](minos-scores.json) · [Official release manifest](minos-manifest.json) · [Starting sets](seeded-provenance.json) · [Public documentation](https://huggingface.co/datasets/Leash-Biosciences/minos)'])
Path('Minos.md').write_text('\n'.join(rows)+'\n')
