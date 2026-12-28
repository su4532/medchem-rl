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
found=d.sql("select file_row_number from read_parquet('biogrid.sparse',file_row_number=True) where dataset_name='1985'").fetchall()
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
cols=['relevance_genes','hit','yearfold0','cell_line','phenotype','condition_name','library_methodology']
for fieldset in [['relevance_genes'],cols[1:]]:
 seg=[(x[3],x[3]+x[4]) for x in rows if x[0]==gid and x[2].split(',')[0] in fieldset]
 get(min(x[0] for x in seg),max(x[1] for x in seg))
record=d.sql("select "+','.join(cols)+" from read_parquet('biogrid.sparse',file_row_number=True) where file_row_number="+str(idx)).fetchall()[0]
print(record[2:],len(record[0]),sum(record[1]),flush=True)
assert record[2]=='test' and record[3]=='NALM-6' and len(set(record[0]))==18873 and sum(record[1])==216
pathlib.Path('screen-1985.json').write_text(json.dumps(dict(dataset_name='1985',url=base,**dict(zip(cols,record))),sort_keys=True))
d.close()
p.unlink()
