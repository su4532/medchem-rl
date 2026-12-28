"""Independently check trial scores, starting sets, inputs, and in-budget oracle observations."""
import gzip,json,math,subprocess,sys,csv,time
from pathlib import Path
sys.path.insert(0,'deps')
import duckdb
def read(p):
 p=Path(p)
 return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
t=Path('release/families/seeded/tasks/brd4-12e6db8f')
con=duckdb.connect(config={'threads':2})
con.execute("create view scores as select * from read_parquet('release/screens/brd4/store/scores_brd4.parquet')")
ceiling=con.sql('select max(hit_score) from scores where hit=1').fetchone()[0]
rows=[]
initial=[]
for model in ('base','ppo300'):
 p=Path(model) if model=='base' else Path('format_feedback')/model
 f=read(p/'oracle_facts.json')
 assert f['instance_digest']=='12e6db8f' and f['baseline']=='best_seed'
 initial.append(f['seed_molecule_ids'])
 assert len(set(initial[-1]))==5 and f['ceiling']==ceiling
 seed_scores=con.execute('select hit_score from scores where hit=1 and molecule_id in (select unnest(?))',[initial[-1]]).fetchall()
 assert len(seed_scores)==5
 best=start=max(s[0] for s in seed_scores)
 assert f['base']==start
 row=read(p/'result.json')
 got=float(subprocess.check_output([sys.executable,'-B',str(t/'tests/reward.py'),str(p/'oracle_facts.json')]))
 count=hits=0
 top_seen=set()
 for folder in sorted(p.glob('[0-9][0-9][0-9][0-9]')):
  for request in folder.glob('*/request.json.gz'):
   q=read(request)
   assert q['visible'][1]['content']==(t/'instruction.md').read_text()
   assert q['params']['temperature']==1 and q['params']['top_k']==-1 and q['params']['top_p']==1
   if request.parent.name=='1':
    assert read(folder/'0/response.json.gz')['stop_reason']=='length'
    first=read(folder/'0/request.json.gz')
    assert q==dict(first,params=dict(first['params'],seed=first['params']['seed']+1000000))
  if not (folder/'exchange.json').exists():continue
  exchange=read(folder/'exchange.json')
  last=sorted(folder.glob('*/response.json.gz'))[-1]
  assert read(last)['returned']<=read(p/'start.json')['time']+1200
  for msg in exchange['messages'][1:]:
   v=json.loads(msg['content'])
   assert 'ceiling' not in v and v.get('top_metric_value_in_library') is None
   for rec in v.get('results',[]):
    if rec.get('error'):continue
    mid=rec['molecule_id']
    actual=con.execute('select hit,hit_score from scores where molecule_id=?',[mid]).fetchone()
    assert actual and actual[0]==rec['hit'] and abs(actual[1]-rec['score'])<0.00501
    count+=1;top_seen.add(mid)
    if actual[0]==1:
     hits+=1
     best=max(best,actual[1])
  assert count==exchange['tests']
 assert count==f['molecules_tested']<=100 and f['searches_performed']<=200
 assert math.isclose(best,f['best_hit'],abs_tol=1e-7)
 exact=max(0.,min(1.,(best-start)/(ceiling-start)))
 assert math.isclose(exact,got,abs_tol=1e-7) and math.isclose(row['score'],got)
 rows.append(dict(model=model,starting_hit=start,best_hit=best,reward=got,tests=count,unique_tests=len(top_seen),hits=hits,searches=f['searches_performed'],end=row['reason']))
assert initial[0]==initial[1]
with open('format_feedback/summary.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Validated input parity and official task scores',rows)
