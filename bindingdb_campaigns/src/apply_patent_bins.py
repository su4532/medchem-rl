"""Apply independently source-verified patent bins to current extracted pools.

An original binned activity cell becomes one or two concentration constraints,
never an imputed point. Separately verified numerical cells retain their exact
values. Immutable source archives and a per-pool before-image remain.
Unmapped/ambiguous rows in the adjudicated patent assay are quarantined. Run
after ingestion/export and before final build/validation closure; changed pool
hashes invalidate prior outputs. Default is a dry run, --apply commits repairs.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, sqlite3, time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False))
    tmp.replace(path)
def endpoint(value):return str(value).split(' (')[0]
def identity(record):return str(record['source_compound_id']).removeprefix('BDBM')

def action(correction):
    return correction.get('action','replace_with_source_bounds')

def validate_mapping(correction):
    """Validate all proposed actions before writing any pool or SQLite row."""
    kind=action(correction)
    if kind=='quarantine':
        if not correction.get('reason'):raise ValueError('source quarantine requires a reason')
    elif kind=='retain_verified_numeric':
        expected=correction['bindingdb_reported_measurement']
        value=correction['source_value_nM']
        if not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
            raise ValueError('verified numerical source value must be positive and finite')
        if expected.get('unit')!='nM' or expected.get('relation')!='=' or expected.get('exact') is not True:
            raise ValueError('verified numerical retention requires an exact nM source mapping')
        if not math.isclose(float(expected['value']),value,rel_tol=1e-12):
            raise ValueError('verified numerical source and expected export value disagree')
        if correction.get('recommended_bound_records'):
            raise ValueError('verified numerical retention must not also specify bounds')
    elif kind=='replace_with_source_bounds':
        if not correction.get('recommended_bound_records'):raise ValueError('source bounds are missing')
        for bound in correction['recommended_bound_records']:
            if bound['relation'] not in ['<','<=','>','>='] or bound.get('exact') or bound.get('p_activity') is not None or not math.isfinite(bound['value']) or bound['value']<=0:
                raise ValueError('invalid source constraint')
    else:raise ValueError('unsupported source adjudication action: '+str(kind))

MANAGED_FIELDS={'id','value','unit','relation','exact','p_activity','original_value_text',
    'bindingdb_original_record','bindingdb_reported_measurement','source_original_record_id',
    'source_adjudication_id','source_adjudication_action','source_patent_bin','source_patent_alias',
    'source_adjudication_evidence','source_bin_quarantine_reason','measurement_representation'}
def external_annotations(record):
    """Keep later independent holds when re-expanding the immutable before-image."""
    original=record.get('bindingdb_original_record',record);out={}
    for k,v in record.items():
        if k in MANAGED_FIELDS:continue
        if k=='cross_source_discrepancy' and record.get('source_adjudication_action')=='quarantine' and record.get('source_pool_hold',{}).get('qualification_field')!='cross_source_discrepancy':
            continue  # This script's own old quarantine is recomputed below.
        if k not in original or original[k]!=v:out[k]=copy.deepcopy(v)
    return out

def repair_record(record, correction, evidence, reason=None):
    original=copy.deepcopy(record.get('bindingdb_original_record',record))
    base={**original,**external_annotations(record)}
    aid='patent-bin:'+evidence['patent']+':'+evidence['assay_key']
    if correction:
        validate_mapping(correction)
        expected=correction['bindingdb_reported_measurement']
        if identity(original)!=str(correction['monomer']):reason='source monomer identity disagrees with verified mapping'
        elif any(original.get(k)!=expected.get(k) for k in ['unit','relation']):reason='upstream measurement unit/relation disagrees with verified mapping'
        elif not math.isclose(float(original['value']),float(expected['value']),rel_tol=1e-12):reason='upstream measurement value disagrees with verified mapping'
        if not reason and action(correction)=='retain_verified_numeric':
            p=original.get('p_activity')
            if original.get('exact') is not True or not isinstance(p,(int,float)) or not math.isfinite(p) or not math.isclose(p,9-math.log10(float(original['value'])),abs_tol=1e-10):
                reason='upstream exact activity representation disagrees with verified numeric source'
        if not reason and action(correction)=='quarantine':reason=correction['reason']
    if reason or not correction:
        r=copy.deepcopy(base)
        quarantine_reason=reason or 'no unique verified source-table mapping; measurement cannot become a reward'
        r.update(bindingdb_original_record=original,source_adjudication_id=aid,
                 source_original_record_id=original['id'],source_adjudication_action='quarantine',
                 source_adjudication_evidence={**evidence,**(correction.get('source_evidence',{}) if correction else {})},
                 source_bin_quarantine_reason=quarantine_reason,
                 cross_source_discrepancy=base.get('cross_source_discrepancy') or quarantine_reason)
        return [r]
    if action(correction)=='retain_verified_numeric':
        r=copy.deepcopy(base)
        r.update(bindingdb_original_record=original,source_original_record_id=original['id'],
                 source_adjudication_id=aid,source_adjudication_action='retain_verified_numeric',
                 source_patent_alias=correction['source_alias'],
                 source_adjudication_evidence={**evidence,**correction['source_evidence']})
        return [r]
    out=[]
    for i,bound in enumerate(correction['recommended_bound_records'],1):
        if bound['relation'] not in ['<','<=','>','>='] or bound.get('exact') or bound.get('p_activity') is not None or bound['value']<=0:
            raise ValueError('invalid source constraint')
        r=copy.deepcopy(base);r.update(bound)
        r.update(id=original['id']+':patent-bound-'+str(i),bindingdb_original_record=original,
                 bindingdb_reported_measurement={k:original[k] for k in ['value','unit','relation','exact','p_activity','raw_value','original_value_text'] if k in original},
                 source_original_record_id=original['id'],source_adjudication_id=aid,
                 source_adjudication_action='replace_with_source_bounds',
                 source_patent_bin=correction['source_patent_bin'],source_patent_alias=correction['source_alias'],
                 source_adjudication_evidence={**evidence,**correction['source_evidence']},
                 measurement_representation='One constraint of a source-reported activity bin; not an independent experiment. Numeric bound text is normalized to the declared unit.')
        out.append(r)
    return out

def run(root,mapping_paths,apply=False):
    mappings={};targets={};evidence_files=[]
    for path in mapping_paths:
        raw=path.read_bytes();data=json.loads(raw);evidence_files.append({'file':str(path),'sha256':sha(raw)})
        for c in data.get('corrections',[])+data.get('holds',[]):
            validate_mapping(c)
            key=(c['patent'],c['assay_key'],endpoint(c['endpoint']),str(c['rsid']))
            if key in mappings and mappings[key]!=c:
                # Validation/current mappings may carry different occurrence IDs.
                if action(mappings[key])!=action(c):raise ValueError('conflicting independent mapping action '+str(key))
                for field in ['monomer','source_alias','source_patent_bin','recommended_bound_records','source_value_nM','reason']:
                    if mappings[key].get(field)!=c.get(field):raise ValueError('conflicting independent mapping '+str(key))
                for field in ['value','unit','relation','exact']:
                    if mappings[key]['bindingdb_reported_measurement'].get(field)!=c['bindingdb_reported_measurement'].get(field):raise ValueError('conflicting expected export measurement '+str(key))
            mappings[key]=c
            targets[key[:3]]={'patent':c['patent'],'assay_key':c['assay_key'],'endpoint':endpoint(c['endpoint'])}
    changes=[];counts=Counter();db=sqlite3.connect(root/'data/curated.sqlite') if apply else None
    for path in sorted(list((root/'data/pools').glob('*.json'))+list((root/'data/curated_pools').glob('*.json'))):
        raw=path.read_bytes();pool=json.loads(raw);meta=pool['metadata'];group=meta.get('grouping',{})
        key=(meta.get('patent') or meta.get('document') or group.get('publication'),meta.get('assay_key') or group.get('assay_key'),endpoint(meta.get('endpoint')))
        if key not in targets:continue
        original={}
        for record in pool['records']:
            r=record.get('bindingdb_original_record',record)
            if r['id'] in original:
                previous=original[r['id']]
                if previous.get('bindingdb_original_record',previous)!=r or external_annotations(previous)!=external_annotations(record):
                    raise ValueError('conflicting original record or later annotations '+r['id'])
            original[r['id']]=record
        new=[];per=Counter()
        for r in original.values():
            rsid=str(r.get('bindingdb_reactant_set_id') or r.get('raw_fields',{}).get('BindingDB Reactant_set_id',''))
            correction=mappings.get((*key,rsid));repaired=repair_record(r,correction,targets[key])
            new.extend(repaired);per['original_cells']+=1
            if repaired[0]['source_adjudication_action']=='quarantine':per['quarantined_original_cells']+=1
            elif repaired[0]['source_adjudication_action']=='retain_verified_numeric':per['retained_verified_numeric_cells']+=1
            else:
                per['corrected_original_cells']+=1;per['derived_constraint_rows']+=len(repaired)
                per['removed_midpoint_exact_cells']+=bool(r.get('bindingdb_original_record',r).get('exact'))
        counts.update(per)
        file_changed=new!=pool['records'];db_changed=False
        if db and path.parent.name=='curated_pools':
            stored={rid:json.loads(payload) for rid,payload in db.execute('SELECT record_id,payload FROM measurements WHERE pool=?',(pool['pool_id'],))}
            db_changed=stored!={r['id']:r for r in new}
        if not file_changed and not db_changed:continue
        backup=root/'data/source_adjudication_backups'/(pool['pool_id']+'__'+sha(raw)[:16]+'.json')
        entry={'pool_id':pool['pool_id'],'input_file':str(path.relative_to(root)),'before_sha256':sha(raw),
               'before_records':len(pool['records']),'after_constraint_or_quarantine_records':len(new),
               'file_changed':file_changed,'sqlite_repair_needed':db_changed,**per}
        if apply:
            if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes(raw)
            pool['records']=new
            if path.parent.name=='curated_pools' and db_changed:
                # Keep the intermediate index and exported input exactly aligned.
                if db.execute('SELECT 1 FROM pools WHERE id=?',(pool['pool_id'],)).fetchone() is None:raise ValueError('missing SQLite pool')
                with db:
                    db.execute('DELETE FROM measurements WHERE pool=?',(pool['pool_id'],))
                    db.executemany('INSERT INTO measurements VALUES (?,?,?)',[(pool['pool_id'],r['id'],json.dumps(r,separators=(',',':'))) for r in new])
            save(path,pool);entry['after_sha256']=sha(path.read_bytes());entry['backup']=str(backup.relative_to(root))
        changes.append(entry)
    if db:db.close()
    report={'created_at_unix':time.time(),'applied':apply,'mapping_files':evidence_files,'counts':dict(counts),
            'changed_pools':changes,'note':'Counts are source occurrences across overlapping collections. Derived interval constraints are not additional experimental measurements. Raw ingestion counts continue to describe original archive cells.'}
    save(root/'reports'/('patent_bin_repairs.json' if apply else 'patent_bin_repairs_dry_run.json'),report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mapping',type=Path,action='append',required=True);p.add_argument('--apply',action='store_true');p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args();r=run(a.root.resolve(),a.mapping,a.apply)
    print(json.dumps({'applied':r['applied'],'counts':r['counts'],'changed_pools':len(r['changed_pools'])},indent=2))
