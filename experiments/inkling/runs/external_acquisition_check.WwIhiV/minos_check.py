from pathlib import Path
import hashlib,json,time,urllib.request,duckdb,tempfile,concurrent.futures,statistics
s=json.load(open("minos-manifest.json"))
u=Path("minos-url").read_text()
files=[x for x in s['files'] if "/store/scores_" in x['path'] and x['path'].endswith('.parquet')]
assert len(files)==34
seeded={x['screen'] for x in s['families']['seeded']['tasks']}
assert len(seeded)==29
assert len(set(x['sha256'] for x in s['files'] if x['path'].endswith('molecules.parquet')))==1
def audit(f):
 t=f['path'].split('/')[1]
 for i in range(3):
  try:
   p=Path("scores_brd4.parquet")
   data=p.read_bytes() if t=='brd4' else urllib.request.urlopen(u+f['path'],timeout=25).read()
   assert len(data)==f["size"] and hashlib.sha256(data).hexdigest()==f["sha256"]
   with tempfile.NamedTemporaryFile(suffix='.parquet',dir='.') as tmp:
    tmp.write(data)
    tmp.flush()
    d=duckdb.connect(config={'threads':'1','memory_limit':'256MB'})
    n,unique,scored,hits,zero,other=d.execute('select count(*),count(distinct molecule_id),count(hit_score),countif(hit=1),countif(hit=0),countif(hit=-1) from read_parquet(?)',[tmp.name]).fetchone()
    d.close()
   assert n==unique==scored==hits+zero+other
   return dict(screen=t,seeded=t in seeded,n=n,confirmed=hits,zero=zero,minus_one=other,sha256=f['sha256'])
  except Exception:
   if i==2:raise
   time.sleep(i+2)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
 res=[]
 for r in pool.map(audit,files):
  res.append(r)
  print(r['screen'],r['n'],r['confirmed'],flush=True)
  Path('minos-scores.json').write_text(json.dumps(res,indent=1))
print('rows',sum(x['n']for x in res))
print('confirmed range for seeded', sorted(r["confirmed"]for r in res if r['seeded']))
