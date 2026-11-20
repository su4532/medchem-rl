#!/usr/bin/env python3
"""Dry-run-first repair of the verified Human/Homo sapiens split in one P2X7 assay.

This is a source-specific regrouping, not global species normalization. It must
precede source interval transforms. A later downstream change is rejected rather
than overwritten. Both original JSON files and exact affected SQLite rows are
archived before any production mutation. No builder or ingest code is changed.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, sqlite3, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OLD_IDS={'bindingdb_patents_d630c4acab99b194','bindingdb_patents_574b292a07b9ca44'}
CONTINUATION='bindingdb_patents_ec61cfccc42e6475'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encoded(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
def atomic_write(path,raw):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(raw);tmp.replace(path)
def immutable_write(path,raw):
 if path.exists():
  if path.read_bytes()!=raw:raise ValueError('Backup differs: '+str(path))
 else:atomic_write(path,raw)
def stored_pool(db,pid):
 row=db.execute('SELECT source,metadata FROM pools WHERE id=?',(pid,)).fetchone()
 records=db.execute('SELECT record_id,payload FROM measurements WHERE pool=? ORDER BY record_id',(pid,)).fetchall()
 if row is None and records:raise ValueError('Orphan SQLite records: '+pid)
 return {'source':row[0],'metadata':json.loads(row[1]),'records':{k:json.loads(v) for k,v in records}} if row else None

def prepare(root,spec_path):
 spec_raw=spec_path.read_bytes();spec=json.loads(spec_raw)
 if set(x['pool_id'] for x in spec['inputs'])!=OLD_IDS or spec['continuation']['pool_id']!=CONTINUATION:
  raise ValueError('This repair is restricted to the reviewed three P2X7 pools')
 if spec['scope']!={'patent':'US10774051','assay_key':'9358_1','endpoint':'IC50 (nM)'}:
  raise ValueError('Unexpected source-assay scope')
 if spec['canonical_organism']!='Homo sapiens':raise ValueError('Unexpected organism normalization')
 backup=root/'data/source_adjudication_backups'/('p2x7_organism_merge_'+sha(spec_raw)[:16]);originals=[]
 for item in spec['inputs']:
  pid=item['pool_id'];path=root/'data/curated_pools'/(pid+'.json');archived=backup/(pid+'.json')
  raw=path.read_bytes() if path.exists() else archived.read_bytes()
  if sha(raw)!=item['sha256']:raise ValueError('Source hash mismatch: '+pid)
  obj=json.loads(raw);meta=obj['metadata']
  if obj['pool_id']!=pid or obj['source']!='bindingdb_patents':raise ValueError('Pool identity mismatch')
  if any(meta.get(k)!=v for k,v in spec['scope'].items()):raise ValueError('Source-assay precondition failed')
  if meta.get('organism')!=item['original_organism'] or item['original_organism'] not in ['Human','Homo sapiens']:
   raise ValueError('Organism precondition failed')
  if len(obj['records'])!=item['rows']:raise ValueError('Source row count differs')
  originals.append((item,path,raw,obj))
 before=[o[3]['metadata'] for o in originals]
 diffs={k for k in before[0].keys()|before[1].keys() if before[0].get(k)!=before[1].get(k)}
 if diffs!={'organism'}:raise ValueError('Non-organism metadata differs: '+repr(diffs))
 rows=[];ids=set();rsids=set()
 for item,_,_,obj in originals:
  for record in obj['records']:
   rid=record['id'];rsid=str(record['bindingdb_reactant_set_id'])
   if rid in ids or rsid in rsids:raise ValueError('Overlapping source IDs or RSIDs')
   ids.add(rid);rsids.add(rsid)
   if 'source_organism_provenance' in record:raise ValueError('Unexpected existing organism correction')
   rows.append({**record,'source_organism_provenance':{'original_organism':item['original_organism'],'original_pool_id':item['pool_id']}})
 if len(rows)!=1232:raise ValueError('Expected exactly1232 source records')
 meta={**before[0],'organism':spec['canonical_organism'],'organism_source_reconciliation':spec['metadata_annotation']}
 key=encoded(meta);new_id='bindingdb_patents_'+sha(key.encode())[:16]
 merged={'pool_id':new_id,'source':'bindingdb_patents','metadata':meta,'records':sorted(rows,key=lambda r:r['id'])}
 output=root/'data/curated_pools'/(new_id+'.json');desired=encoded(merged).encode()
 if output.exists() and json.loads(output.read_bytes())!=merged:
  raise ValueError('Merged pool changed downstream; refusing to overwrite it')
 c=spec['continuation'];cp=root/'data/curated_pools'/(c['pool_id']+'.json');cr=cp.read_bytes()
 if sha(cr)!=c['sha256']:raise ValueError('Continuation changed; re-review before regrouping')
 continuation=json.loads(cr)
 if len(continuation['records'])!=1232 or continuation['metadata']['assay_key']!='10156_1':raise ValueError('Continuation identity mismatch')
 for ev in spec['evidence']:
  if sha((root/ev['file']).read_bytes())!=ev['sha256']:raise ValueError('Source evidence changed: '+ev['file'])
 return spec,sha(spec_raw),backup,originals,merged,output,desired,continuation

def validate_database(db,originals,merged,continuation):
 states=[]
 for _,_,_,obj in originals:
  s=stored_pool(db,obj['pool_id']);expected={'source':obj['source'],'metadata':obj['metadata'],'records':{r['id']:r for r in obj['records']}}
  if s is not None and s!=expected:raise ValueError('Original SQLite rows differ from pinned JSON')
  states.append(s is not None)
 if len(set(states))!=1:raise ValueError('Partially retired original SQLite pools')
 s=stored_pool(db,merged['pool_id']);expected={r['id']:r for r in merged['records']}
 if s is not None:
  if s['source']!=merged['source'] or s['metadata']!=merged['metadata']:raise ValueError('Merged SQLite metadata differs')
  if any(k not in expected or v!=expected[k] for k,v in s['records'].items()):raise ValueError('Merged SQLite payload changed downstream')
 if not any(states) and s is None:raise ValueError('Neither originals nor merged pool present in SQLite')
 c=stored_pool(db,continuation['pool_id'])
 if c!={'source':continuation['source'],'metadata':continuation['metadata'],'records':{r['id']:r for r in continuation['records']}}:
  raise ValueError('Continuation SQLite differs from pinned JSON')
 return {'originals_present':all(states),'merged_present':s is not None,'merged_complete':s is not None and s['records']==expected}

def retire_originals(originals):
 for _,path,raw,_ in originals:
  if path.exists():
   if path.read_bytes()!=raw:raise ValueError('Original input changed during repair')
   path.unlink()

def repair(root,spec_path,execute=False):
 root=root.resolve();spec_path=spec_path.resolve();spec,spec_sha,backup,originals,merged,output,desired,continuation=prepare(root,spec_path)
 dbpath=root/'data/curated.sqlite';db=sqlite3.connect('file:'+str(dbpath)+'?mode='+('rw' if execute else 'ro'),uri=True)
 try:
  state=validate_database(db,originals,merged,continuation)
  report={'created_at_unix':time.time(),'mode':'apply' if execute else 'dry_run','spec_sha256':spec_sha,'old_pool_ids':[i[0]['pool_id'] for i in originals],'new_pool_id':merged['pool_id'],'source_rows':len(merged['records']),'unique_rsids':len({r['bindingdb_reactant_set_id'] for r in merged['records']}),'organism_counts':dict(collections.Counter(r['source_organism_provenance']['original_organism'] for r in merged['records'])),'merged_sha256':sha(desired),'backup_directory':str(backup.relative_to(root)),'continuation_unchanged':True,'previous_state':state,'post_repair_required':'Refresh inventories/provenance, retire obsolete graph/report outputs, then apply separately reviewed source-bin corrections to the new pool before rebuilding. This regrouping does not validate reward precision or establish one chemical series.'}
  if not execute:return report
  # Persist immutable evidence first. The SQLite snapshot is exact affected rows,
  # not a copy of the unrelated multi-GB corpus database.
  for item,_,raw,_ in originals:immutable_write(backup/(item['pool_id']+'.json'),raw)
  immutable_write(backup/'spec.json',spec_path.read_bytes())
  snap=backup/'sqlite_original_rows.json'
  if not snap.exists():
   if not state['originals_present']:raise ValueError('Missing original SQLite backup after partial repair')
   saved={'pools':[],'measurements':[]}
   for item,_,_,_ in originals:
    saved['pools']+=db.execute('SELECT id,source,metadata FROM pools WHERE id=?',(item['pool_id'],)).fetchall()
    saved['measurements']+=db.execute('SELECT pool,record_id,payload FROM measurements WHERE pool=? ORDER BY record_id',(item['pool_id'],)).fetchall()
   immutable_write(snap,encoded(saved).encode())
  saved=json.loads(snap.read_bytes())
  if len(saved['pools'])!=2 or len(saved['measurements'])!=1232:raise ValueError('Incomplete original SQLite backup')
  original_by_id={o[3]['pool_id']:o[3] for o in originals}
  if {x[0] for x in saved['pools']}!=set(original_by_id):raise ValueError('SQLite backup pool IDs differ')
  for pid,source,meta in saved['pools']:
   obj=original_by_id[pid]
   if source!=obj['source'] or json.loads(meta)!=obj['metadata']:raise ValueError('SQLite backup metadata differs')
  if {(pid,rid):json.loads(payload) for pid,rid,payload in saved['measurements']}!={(pid,r['id']):r for pid,obj in original_by_id.items() for r in obj['records']}:
   raise ValueError('SQLite backup records differ')
  with db:
   db.execute('BEGIN IMMEDIATE');validate_database(db,originals,merged,continuation)
   db.execute('INSERT OR REPLACE INTO pools VALUES (?,?,?)',(merged['pool_id'],merged['source'],encoded(merged['metadata'])))
   db.execute('DELETE FROM measurements WHERE pool=?',(merged['pool_id'],))
   db.executemany('INSERT INTO measurements VALUES (?,?,?)',[(merged['pool_id'],r['id'],encoded(r)) for r in merged['records']])
   for item,_,_,_ in originals:
    db.execute('DELETE FROM measurements WHERE pool=?',(item['pool_id'],));db.execute('DELETE FROM pools WHERE id=?',(item['pool_id'],))
  # DB commit precedes file retirement. An interruption at either boundary is
  # recoverable from immutable originals and the checked deterministic result.
  atomic_write(output,desired);retire_originals(originals)
  final=validate_database(db,originals,merged,continuation)
  if not final['merged_complete'] or final['originals_present']:raise ValueError('Post-repair SQLite check failed')
  report['status']='complete';report['sqlite_backup_sha256']=sha(snap.read_bytes())
  atomic_write(root/'reports/P2X7_organism_merge_application.json',json.dumps(report,indent=2).encode())
  return report
 finally:db.close()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--spec',type=Path);p.add_argument('--apply',action='store_true');a=p.parse_args();root=a.root.resolve();spec=a.spec or root/'reports/P2X7_organism_merge_spec.json';print(json.dumps(repair(root,spec,a.apply),indent=2))
if __name__=='__main__':main()
