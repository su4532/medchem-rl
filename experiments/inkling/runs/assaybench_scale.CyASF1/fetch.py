import urllib.request, os, json, duckdb, pathlib, time
base='https://huggingface.co/datasets/Genentech/assaybench/resolve/fa2ed4195d2eea1e5ed570d1a67c21e47650962d/biogrid/train-00000-of-00001.parquet'
size=1092438556
p=pathlib.Path('biogrid.sparse')
def get(a,b):
 for i in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(base,headers={'Range':f'bytes={a}-{b-1}'}),timeout=30) as r:
    assert r.status==206 and r.headers['content-range']==f'bytes {a}-{b-1}/{size}'
    d=r.read()
    assert len(d)==b-a
    with p.open('r+b') as w:
     w.seek(a)
     w.write(d)
    return
  except Exception:
   if i==2:raise
   time.sleep(1)
if not p.exists():
 with p.open('wb') as f:
  f.truncate(size)
  f.seek(0)
  f.write(b'PAR1')
get(size-77000-8,size)
d=duckdb.connect()
rows=d.sql("select row_group_id,row_group_num_rows,path_in_schema,coalesce(dictionary_page_offset,data_page_offset),total_compressed_size from parquet_metadata('biogrid.sparse')").fetchall()

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(3) as pool:
 list(pool.map(lambda x:get(x[3],x[3]+x[4]),(x for x in rows if x[2]=='dataset_name')))
import hashlib
tasks=json.loads(pathlib.Path('screens.json').read_text())
fields=['dataset_name','yearfold0','cell_line','cell_type','library_type','library_methodology','experimental_setup','duration','condition_clause','phenotype','significance_criteria','ranking_rationale','notes']
cols=fields+['condition_name','relevance_genes','hit']
locations=d.sql("select dataset_name,file_row_number from read_parquet('biogrid.sparse',file_row_number=True) where dataset_name in ('1985', 'U_1736_dec', '2462', '1953', '2054', '1900', 'U_2423_merged', 'U_1733_merged', 'U_2422_merged', 'U_2427_dec', 'U_1735_dec', '1905', '2404')").fetchall()
print('targets',locations,flush=True)
assert len(locations)==len(tasks) and set(x[0] for x in locations)==set(tasks)
downloaded=set()
for task,idx in locations:
 pos=0
 for group,sz,col,_,_ in rows:
  if col!='dataset_name': continue
  if pos<=idx<pos+sz:
   gid=group
   break
  pos+=sz
 if gid not in downloaded:
  chunks=sorted((x[3],x[3]+x[4]) for x in rows if x[0]==gid and x[2].split(',')[0] in cols[1:])
  spans=[]
  for a,b in chunks:
   if spans and a-spans[-1][1]<=65000:spans[-1][1]=b
   else:spans.append([a,b])
  print('fetching group',gid,'bytes',sum(b-a for a,b in spans),flush=True)
  for a,b in spans:get(a,b)
  downloaded.add(gid)
 x=d.sql("select "+','.join(cols)+" from read_parquet('biogrid.sparse',file_row_number=True) where file_row_number="+str(idx)).fetchall()[0]
 rec=dict(zip(cols,x))
 ref=tasks[task]
 assert rec['dataset_name']==task and rec['yearfold0']=='test' and rec['cell_line']==ref['cell_line']
 assert len(set(rec['relevance_genes']))==len(rec['hit'])==len(rec['relevance_genes'])==ref['num_genes']
 assert sum(rec['hit'])==ref['num_hits'] and all(b in (0,1) for b in rec['hit'])
 assert all(isinstance(rec[f],str) for f in fields)
 where=pathlib.Path('inputs')/task
 where.mkdir(parents=True,exist_ok=True)
 for name,obj in [('context',{k:rec[k] for k in fields}),('labels',dict(url=base,row=idx,dataset_name=task,genes=rec['relevance_genes'],hits=rec['hit']))]:
  f=where/(name+'.json')
  if f.exists(): assert json.loads(f.read_text())==obj
  else:f.write_text(json.dumps(obj,sort_keys=True))
 print(task,ref['num_genes'],ref['num_hits'],flush=True)
d.close()
p.unlink()
