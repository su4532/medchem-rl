"""Quarantine source assays with documented unresolved label/condition defects.

Keeps archive evidence and every extracted row; the existing builder excludes
source_condition_qualification records. This is an explicit disposition, not a
claim that the underlying source has been exhaustively corrected.
"""
import argparse,hashlib,json,sqlite3,time
from pathlib import Path
from apply_patent_bins import save
ROOT=Path(__file__).resolve().parents[1]

def apply(root,spec_path):
    spec_raw=spec_path.read_bytes();spec=json.loads(spec_raw);changes=[]
    db=sqlite3.connect(root/'data/curated.sqlite')
    for hold in spec:
        path=root/hold['input_file'];raw=path.read_bytes();pool=json.loads(raw)
        if pool['pool_id']!=hold['pool_id']:raise ValueError('pool identity mismatch')
        for k,v in hold['expected_metadata'].items():
            if pool['metadata'].get(k)!=v:raise ValueError('source identity mismatch '+k)
        changed=0;matched=0;matched_rsids=set()
        field=hold.get('qualification_field','source_condition_qualification')
        if field not in ['source_condition_qualification','structure_qualification','cross_source_discrepancy','unit_qualification']:
            raise ValueError('unsupported qualification field')
        for row in pool['records']:
            rsid=str(row.get('bindingdb_reactant_set_id') or row.get('raw_fields',{}).get('BindingDB Reactant_set_id',''))
            if hold.get('rsids') is not None and rsid not in hold['rsids']:continue
            matched+=1;matched_rsids.add(rsid)
            if row.get('source_pool_hold')==hold and row.get(field)==hold['reason']:continue
            if row.get(field):
                row[field+'_before_pool_hold']=row[field]
            row[field]=hold['reason']
            row['source_pool_hold']=hold;changed+=1
        if not matched:raise ValueError('no rows matched source hold')
        if hold.get('rsids') is not None and set(hold['rsids'])!=matched_rsids:
            raise ValueError('requested source RSIDs absent from pool: '+str(sorted(set(hold['rsids'])-matched_rsids)))
        db_changed=False
        if path.parent.name=='curated_pools':
            stored={rid:json.loads(payload) for rid,payload in db.execute('SELECT record_id,payload FROM measurements WHERE pool=?',(pool['pool_id'],))}
            db_changed=stored!={r['id']:r for r in pool['records']}
        if not changed and not db_changed:continue
        before=hashlib.sha256(raw).hexdigest();backup=root/'data/source_adjudication_backups'/(pool['pool_id']+'__'+before[:16]+'.json')
        backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists():backup.write_bytes(raw)
        if path.parent.name=='curated_pools' and db_changed:
            with db:
                if not db.execute('SELECT 1 FROM pools WHERE id=?',(pool['pool_id'],)).fetchone():raise ValueError('missing SQLite pool')
                db.execute('DELETE FROM measurements WHERE pool=?',(pool['pool_id'],))
                db.executemany('INSERT INTO measurements VALUES (?,?,?)',[(pool['pool_id'],row['id'],json.dumps(row,separators=(',',':'))) for row in pool['records']])
        save(path,pool)
        changes.append({'pool_id':pool['pool_id'],'records':changed,'sqlite_repair_needed':db_changed,'before_sha256':before,
                        'after_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'backup':str(backup.relative_to(root))})
    db.close()
    report={'created_at_unix':time.time(),'spec':str(spec_path),'spec_sha256':hashlib.sha256(spec_raw).hexdigest(),'changes':changes}
    save(root/'reports'/(spec_path.stem+'_applied.json'),report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    print(json.dumps(apply(ROOT,a.spec),indent=2))
