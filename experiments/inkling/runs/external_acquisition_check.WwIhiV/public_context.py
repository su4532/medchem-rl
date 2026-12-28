import urllib.request, os, json, duckdb, pathlib, time
base='https://huggingface.co/datasets/Genentech/assaybench/resolve/fa2ed4195d2eea1e5ed570d1a67c21e47650962d/biogrid/train-00000-of-00001.parquet'
size=1092438556
p=pathlib.Path('context.sparse')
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
rows=d.sql("select row_group_id,row_group_num_rows,path_in_schema,coalesce(dictionary_page_offset,data_page_offset),total_compressed_size from parquet_metadata('context.sparse')").fetchall()

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(3) as pool:
 list(pool.map(lambda x:get(x[3],x[3]+x[4]),(x for x in rows if x[2]=='dataset_name')))
found=d.sql("select file_row_number from read_parquet('context.sparse',file_row_number=True) where dataset_name='1985'").fetchall()
print(found,flush=True)
assert len(found)==1
idx=found[0][0]
pos=0
for group,sz,col,_,_ in rows:
 if col!='dataset_name':continue
 if pos<=idx<pos+sz:
  gid=group
  break
 pos+=sz

cols=['dataset_name','yearfold0','cell_line','cell_type','library_type','library_methodology','experimental_setup','duration','condition_clause','phenotype','significance_criteria','ranking_rationale','notes']
seg=[(x[3],x[3]+x[4]) for x in rows if x[0]==gid and x[2] in cols[1:]]
get(min(x[0] for x in seg),max(x[1] for x in seg))
record=d.sql("select "+','.join(cols)+" from read_parquet('context.sparse',file_row_number=True) where file_row_number="+str(idx)).fetchall()[0]
assert record[:3]==('1985','test','NALM-6')
pathlib.Path('context-1985.json').write_text(json.dumps(dict(zip(cols,record)),indent=1))
d.close()
p.unlink()
