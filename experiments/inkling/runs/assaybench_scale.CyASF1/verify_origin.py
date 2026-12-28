"""Audit which user-visible decisions came from cache and which used fresh calls."""
import csv,json,sys,gzip,hashlib
from pathlib import Path
from collections import Counter
from report import root,read,plan,screens,table_file
parent=root.parent/'assaybench_retry_caps.5S477P'
assert hashlib.sha256((parent/'results.json').read_bytes()).hexdigest()==plan['parent_results']
assert len(screens)==13 and list(plan['modes'])==['unrestricted']
cached={'U_1736_dec','2462'}
draws={}
for x in (root/'events.jsonl').read_text().splitlines():
    if not x.endswith('}'):continue
    e=json.loads(x)
    if e['action']=='return':draws[e['turn'],e['attempt']]=e['tokens']
rows=[]
for f in sorted((root/'results').glob('*/*/*/*/*/decision.json')):
    d=read(f)
    tag=str(f.parent.relative_to(root/'results'))
    source='saved' if d['screen'] in cached else 'new'
    if source=='saved':assert d==read(parent/'results'/tag/f.name)
    for i,a in enumerate(d['attempts']):
        if source=='saved':
            for file in ('sample.json.gz','request.json.gz'):
                p=f.parent/str(i)/file
                assert gzip.decompress(p.read_bytes())==gzip.decompress((parent/p.relative_to(root)).read_bytes())
            assert (tag,i) not in draws
        else:assert draws[tag,i]==a['tokens']
    rows.append(dict(screen=d['screen'],model=d['model'],feedback=d['arm'],round=d['turn'],origin=source,draws=len(d['attempts']),valid=d['measured'],new_hits=d['new_hits']))
counts=Counter(r['origin'] for r in rows)
print(counts)
if '--final' in sys.argv:
    assert counts=={'new':418,'saved':76}
    assert sum(r['draws'] for r in rows if r['origin']=='new')==len(draws)
    assert len(read('results.json'))==26
    table_file('origins.csv',rows)
