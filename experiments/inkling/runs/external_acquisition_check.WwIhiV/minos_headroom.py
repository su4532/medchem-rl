import json,math,csv,statistics,hashlib
from pathlib import Path
exec(Path("minos_check.py").read_text().split("def audit(f):")[0])
provenance=json.load(open("seeded-provenance.json"))['screens']
inventory={x['screen']:x for x in json.load(open('minos-scores.json'))}
def headroom(f):
 t=f['path'].split('/')[1]
 if t not in seeded:return []
 cases=[x for x in provenance if x['screen']==t]
 assert len(cases)==5 and len(set(i for x in cases for i in x['seed_molecule_ids']))==25
 for i in range(3):
  try:
   p=Path('scores_brd4.parquet')
   data=p.read_bytes() if t=='brd4' else urllib.request.urlopen(u+f['path'],timeout=25).read()
   assert len(data)==f["size"] and hashlib.sha256(data).hexdigest()==f["sha256"]
   with tempfile.NamedTemporaryFile(suffix='.parquet',dir='.') as tmp:
    tmp.write(data)
    tmp.flush()
    d=duckdb.connect(config={'threads':'1','memory_limit':'256MB'})
    hits=dict(d.execute('select molecule_id,hit_score from read_parquet(?) where hit=1',[tmp.name]).fetchall())
    d.close()
   assert len(hits)==inventory[t]['confirmed']
   out=[]
   for x in cases:
    start=max(hits[j] for j in x['seed_molecule_ids'])
    better=sum(v>start for v in hits.values())
    n=inventory[t]['n']-5
    random100=1-math.prod((n-better-k)/(n-k) for k in range(100))
    out.append(dict(screen=t,instance=x['instance_digest'],library=n+5,confirmed=len(hits),strictly_better=better,random_improve_at_100=random100))
   return out
  except Exception:
   if i==2:raise
   time.sleep(i+2)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
 rows=[r for batch in pool.map(headroom,files) for r in batch]
assert len(rows)==145
with open('minos-seeded.csv','w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=list(rows[0]))
 w.writeheader();w.writerows(rows)
for k in ['confirmed','strictly_better','random_improve_at_100']:
 vals=[r[k] for r in rows]
 print(k,min(vals),statistics.median(vals),max(vals),statistics.mean(vals))
