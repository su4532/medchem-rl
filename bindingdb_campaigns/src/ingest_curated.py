"""Enumerate every row of BindingDB's own articles/patents, preserving assay joins.

Raw ZIPs are immutable evidence. SQLite is an intermediate index. Pool JSONs
contain observations grouped by source, explicit assay ID, target construct,
endpoint, and reported pH/temperature. No activity-dependent selection is used.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import math
import re
import sqlite3
import time
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'curated_raw'
DB = ROOT / 'data' / 'curated.sqlite'
ENDPOINTS = ['Ki (nM)', 'IC50 (nM)', 'Kd (nM)', 'EC50 (nM)']
csv.field_size_limit(100_000_000)

def normalize_condition(value, temperature=False):
    text=str(value or '').strip()
    numeric=text
    if temperature:
        numeric=re.sub(r'\s*(?:°\s*C|℃|C)\s*$','',numeric)
    if re.fullmatch(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?',numeric):
        return format(Decimal(numeric).normalize(),'f')
    return text

def source_condition_quality(metadata):
    problems=[]
    for field,low,high in [('temperature_c',-100,200),('pH',-2,16)]:
        try:value=float(metadata.get(field,''))
        except (ValueError,TypeError):continue
        if not low<=value<=high:
            problems.append(f'{field}={metadata[field]} lies outside a broad assay-condition range; source units/field require adjudication')
    return '; '.join(problems)

def rows(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith('.tsv')]
        if len(names) != 1:
            raise ValueError(f'Unexpected ZIP members: {path}: {names}')
        with z.open(names[0]) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig'), delimiter='\t', quoting=csv.QUOTE_NONE)
            header = next(reader)
            seen = Counter(); unique = []
            for field in header:
                seen[field] += 1
                unique.append(field if seen[field] == 1 else field + ' [chain ' + str(seen[field]) + ']')
            for index, values in enumerate(reader, 2):
                row = dict(zip(unique, values + [''] * max(0, len(unique)-len(values))))
                row['_source_field_count'] = len(values)
                row['_expected_field_count'] = len(unique)
                if len(values)>len(unique): row['_extra_fields'] = values[len(unique):]
                yield index, row

def parse_activity(raw):
    text = html.unescape(raw).strip().replace('≤', '<=').replace('≥', '>=')
    m = re.fullmatch(r'\s*(<=|>=|<|>|=)?\s*([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)\s*', text)
    if not m:
        return None, 'unparsed_or_approximate_endpoint'
    value = float(m.group(2))
    if not math.isfinite(value) or value <= 0:
        return None, 'nonpositive_or_nonfinite_endpoint'
    relation = m.group(1) or '='
    p = 9 - math.log10(value)
    return {'value': value, 'unit': 'nM', 'relation': relation, 'exact': relation == '=',
            'p_activity': p if relation == '=' else None, 'original_value_text': raw}, None

def connect():
    db = sqlite3.connect(DB)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.executescript('''
      CREATE TABLE IF NOT EXISTS assays (key TEXT PRIMARY KEY, name TEXT, description TEXT);
      CREATE TABLE IF NOT EXISTS links (rsid TEXT PRIMARY KEY, assay_key TEXT);
      CREATE TABLE IF NOT EXISTS pools (id TEXT PRIMARY KEY, source TEXT, metadata TEXT);
      CREATE TABLE IF NOT EXISTS measurements (pool TEXT, record_id TEXT, payload TEXT,
        PRIMARY KEY(pool, record_id));
      CREATE TABLE IF NOT EXISTS ingested (file TEXT PRIMARY KEY, report TEXT);
    ''')
    return db

def ingest_maps(db):
    if db.execute('SELECT count(*) FROM links').fetchone()[0]:
        return
    for _, row in rows(RAW / 'BindingDB_Assays_202610_tsv.zip'):
        db.execute('INSERT OR REPLACE INTO assays VALUES (?,?,?)',
                   (row['ENTRYID'] + '_' + row['ASSAYID'], row['ASSAY_NAME'], html.unescape(row['DESCRIPTION'])))
    batch=[]
    for _, row in rows(RAW / 'BindingDB_rsid_eaids_202610_tsv.zip'):
        batch.append((row['REACTANT_SET_ID'], row['ENTRYID_ASSAYID']))
        if len(batch) == 20000:
            db.executemany('INSERT OR REPLACE INTO links VALUES (?,?)', batch);batch=[]
    db.executemany('INSERT OR REPLACE INTO links VALUES (?,?)', batch)
    db.commit()
    print(json.dumps({'stage': 'assay_maps', 'links': db.execute('SELECT count(*) FROM links').fetchone()[0],
                      'assays': db.execute('SELECT count(*) FROM assays').fetchone()[0]}), flush=True)

def ingest_file(db, name, source):
    if db.execute('SELECT 1 FROM ingested WHERE file=?', (name,)).fetchone():
        return
    counts = Counter(); started = time.time(); groups=set()
    override_file = ROOT/'data'/'source_assay_overrides.json'
    overrides = json.loads(override_file.read_text()) if override_file.exists() else []
    record_override_file = ROOT/'data'/'source_record_overrides.json'
    record_overrides = json.loads(record_override_file.read_text()) if record_override_file.exists() else []
    errors = ROOT / 'reports' / (source + '_row_dispositions.jsonl')
    with errors.open('w') as rejects:
        for line, row in rows(RAW / name):
            counts['source_rows'] += 1
            if row['_source_field_count'] < 40 or row.get('_extra_fields'):
                counts['malformed_rows'] += 1
                rejects.write(json.dumps({'file':name, 'row':line,
                    'issues':['malformed_row'], 'observed_fields':row['_source_field_count'],
                    'expected_fields':row['_expected_field_count'], 'raw_fields':row})+'\n')
                continue
            rsid = row['BindingDB Reactant_set_id']
            quarantine = next((o for o in record_overrides if o['patent']==row['Patent Number']
                               and str(o['rsid'])==rsid and o['action']=='quarantine'), None)
            if quarantine:
                counts['source_audited_identity_quarantine_rows'] += 1
                counts['source_audited_identity_quarantine_cells'] += sum(bool(row.get(k)) for k in ENDPOINTS)
                rejects.write(json.dumps({'file':name,'row':line,'rsid':rsid,
                    'issues':['source_audited_identity_quarantine'], 'override':quarantine,
                    'measurements':{k:row.get(k) for k in ENDPOINTS if row.get(k)}})+'\n')
                continue
            link = db.execute('SELECT assay_key FROM links WHERE rsid=?', (rsid,)).fetchone()
            assay_key = link[0] if link else None
            assay = db.execute('SELECT name,description FROM assays WHERE key=?', (assay_key,)).fetchone() if assay_key else None
            sequences = [v for k,v in row.items() if k and k.startswith('BindingDB Target Chain Sequence') and v]
            uniprots = [v for k,v in row.items() if k and 'Primary ID of Target Chain' in k and v]
            document = row['Patent Number'] or row['Article DOI'] or row['PMID'] or row['BindingDB Entry DOI']
            meta = {'collection_id': source, 'document': document, 'patent': row['Patent Number'],
                    'article_doi': row['Article DOI'], 'pmid': row['PMID'],
                    'assay_key': assay_key, 'assay': assay[0] if assay else None,
                    'assay_description': assay[1] if assay else None, 'target': row['Target Name'],
                    'organism': row['Target Source Organism According to Curator or DataSource'],
                    'uniprot': uniprots, 'target_sequences': sequences,
                    'pH': normalize_condition(row['pH']), 'temperature_c': normalize_condition(row['Temp (C)'],True),
                    'source_url': ('https://patents.google.com/patent/' + row['Patent Number'] + '/en') if row['Patent Number'] else
                                  ('https://doi.org/' + row['Article DOI']) if row['Article DOI'] else
                                  ('https://doi.org/' + row['BindingDB Entry DOI']) if row['BindingDB Entry DOI'] else
                                  ('https://www.bindingdb.org/rwd/jsp/dbsearch/PrimarySearch_ki.jsp?tag=entry&entryid='+assay_key.split('_')[0]) if assay_key else '',
                    'qualification': 'BindingDB human-curated source extraction; campaign and chemical-series identity not yet established',
                    'chronology': 'publication/curation dates are not experimental result-availability dates'}
            unsupported=[]; emitted=0
            for endpoint in ENDPOINTS:
                raw=(row.get(endpoint) or '').strip()
                if not raw:continue
                counts['nonempty_endpoints'] += 1
                activity, reason = parse_activity(raw)
                if reason:
                    unsupported.append({'endpoint': endpoint, 'raw': raw, 'reason': reason}); counts[reason]+=1;continue
                if not assay_key or not assay:
                    unsupported.append({'endpoint': endpoint, 'raw': raw, 'reason': 'missing_explicit_assay_join'});counts['missing_explicit_assay_join']+=1;continue
                if not row['Ligand SMILES']:
                    unsupported.append({'endpoint': endpoint, 'raw': raw, 'reason': 'missing_smiles'});counts['missing_smiles']+=1;continue
                emeta={**meta, 'endpoint': endpoint}
                for override in overrides:
                    if override['patent']==meta['patent'] and override['endpoint']==endpoint:
                        emeta['bindingdb_reported_assay'] = {k:meta[k] for k in ['assay_key','assay','assay_description']}
                        emeta['bindingdb_reported_target_sequences'] = meta['target_sequences']
                        emeta.update(override['metadata'])
                        counts['source_verified_assay_corrections'] += 1
                key=json.dumps(emeta, sort_keys=True, separators=(',',':'))
                pool_id=source+'_'+hashlib.sha256(key.encode()).hexdigest()[:16]
                if pool_id not in groups:
                    db.execute('INSERT OR IGNORE INTO pools VALUES (?,?,?)', (pool_id, source, key));groups.add(pool_id)
                payload={'id': f'{source}:{rsid}:{line}:{endpoint}', 'smiles': row['Ligand SMILES'],
                         'source_compound_id': 'BDBM'+row['BindingDB MonomerID'],
                         'provided_inchikey': row['Ligand InChI Key'], 'bindingdb_reactant_set_id': rsid,
                         'source_file': str((RAW/name).relative_to(ROOT)), 'source_row': line,
                         'source_url': meta['source_url'], 'endpoint': endpoint,
                         'date_publication': row['Date of publication'], 'date_curation': row['Date in BindingDB'],
                         'source_conditions':{'pH':row['pH'],'temperature_c':row['Temp (C)']},
                         **activity}
                condition_issue=source_condition_quality(emeta)
                if condition_issue:payload['source_condition_qualification']=condition_issue
                db.execute('INSERT OR REPLACE INTO measurements VALUES (?,?,?)', (pool_id, payload['id'], json.dumps(payload,separators=(',',':'))))
                counts['exact' if activity['exact'] else 'bounded']+=1;emitted+=1
            if not emitted:counts['rows_without_eligible_measurements']+=1
            if unsupported or not emitted:
                rejects.write(json.dumps({'file':name, 'row':line,'rsid':rsid,'monomer':row['BindingDB MonomerID'],
                    'smiles':row['Ligand SMILES'],'issues':unsupported or ['no_supported_potency_endpoint'],
                    'other_endpoints': {k:row[k] for k in ['kon (M-1-s-1)','koff (s-1)'] if row.get(k)}})+'\n')
            if counts['source_rows']%20000==0:
                db.commit();print(json.dumps({'source':source, **counts,'pools':len(groups),'seconds':round(time.time()-started,1)}),flush=True)
    report={'source':source, 'file':name, **counts,'pools':len(groups),'seconds':time.time()-started}
    db.execute('INSERT OR REPLACE INTO ingested VALUES (?,?)',(name,json.dumps(report)))
    db.commit();print(json.dumps(report),flush=True)

def normalize_existing_conditions(db):
    changes=[]
    for old_id,source,encoded in list(db.execute('SELECT id,source,metadata FROM pools')):
        meta=json.loads(encoded)
        original={k:meta.get(k,'') for k in ['pH','temperature_c']}
        meta['pH']=normalize_condition(original['pH'])
        meta['temperature_c']=normalize_condition(original['temperature_c'],True)
        if original=={k:meta[k] for k in original}:continue
        key=json.dumps(meta,sort_keys=True,separators=(',',':'))
        new_id=source+'_'+hashlib.sha256(key.encode()).hexdigest()[:16]
        existed=bool(db.execute('SELECT 1 FROM pools WHERE id=?',(new_id,)).fetchone())
        db.execute('INSERT OR IGNORE INTO pools VALUES (?,?,?)',(new_id,source,key))
        records=list(db.execute('SELECT record_id,payload FROM measurements WHERE pool=?',(old_id,)))
        for rid,payload in records:
            record=json.loads(payload);record['source_conditions']=original
            db.execute('INSERT OR REPLACE INTO measurements VALUES (?,?,?)',
                       (new_id,rid,json.dumps(record,separators=(',',':'))))
        db.execute('DELETE FROM measurements WHERE pool=?',(old_id,))
        db.execute('DELETE FROM pools WHERE id=?',(old_id,))
        old_path=ROOT/'data'/'curated_pools'/(old_id+'.json')
        if old_path.exists():old_path.unlink()
        changes.append({'old_pool':old_id,'new_pool':new_id,'merged_with_existing':existed,
                        'rows':len(records),'original_conditions':original,
                        'normalized_conditions':{k:meta[k] for k in original}})
    db.commit()
    for file,report in list(db.execute('SELECT file,report FROM ingested')):
        data=json.loads(report)
        data.setdefault('pools_before_condition_normalization',data['pools'])
        data['pools']=db.execute('SELECT count(*) FROM pools WHERE source=?',(data['source'],)).fetchone()[0]
        db.execute('UPDATE ingested SET report=? WHERE file=?',(json.dumps(data),file))
    db.commit()
    (ROOT/'reports'/'condition_normalization.json').write_text(json.dumps(changes,indent=2))
    print(json.dumps({'stage':'normalize_conditions','changed_pools':len(changes),
                      'merged_pools':sum(x['merged_with_existing'] for x in changes)}),flush=True)

def apply_current_source_overrides(db):
    overrides=json.loads((ROOT/'data'/'source_assay_overrides.json').read_text())
    changes=[];condition_rows=0
    for old_id,source,encoded in list(db.execute('SELECT id,source,metadata FROM pools')):
        meta=json.loads(encoded);before=dict(meta)
        for override in overrides:
            if meta.get('patent')==override['patent'] and meta.get('endpoint')==override['endpoint']:
                meta.setdefault('bindingdb_reported_assay',{k:meta.get(k) for k in ['assay_key','assay','assay_description']})
                meta.setdefault('bindingdb_reported_target_sequences',meta.get('target_sequences',[]))
                meta.update(override['metadata'])
        condition_issue=source_condition_quality(meta)
        if meta==before and not condition_issue:continue
        key=json.dumps(meta,sort_keys=True,separators=(',',':'))
        new_id=source+'_'+hashlib.sha256(key.encode()).hexdigest()[:16]
        db.execute('INSERT OR IGNORE INTO pools VALUES (?,?,?)',(new_id,source,key))
        records=list(db.execute('SELECT record_id,payload FROM measurements WHERE pool=?',(old_id,)))
        for rid,payload in records:
            record=json.loads(payload)
            if condition_issue:record['source_condition_qualification']=condition_issue;condition_rows+=1
            db.execute('INSERT OR REPLACE INTO measurements VALUES (?,?,?)',(new_id,rid,json.dumps(record,separators=(',',':'))))
        if new_id!=old_id:
            db.execute('DELETE FROM measurements WHERE pool=?',(old_id,))
            db.execute('DELETE FROM pools WHERE id=?',(old_id,))
            old_path=ROOT/'data'/'curated_pools'/(old_id+'.json')
            if old_path.exists():old_path.unlink()
        changes.append({'old_pool':old_id,'new_pool':new_id,'rows':len(records),'condition_quarantine':condition_issue})
    db.commit()
    (ROOT/'reports'/'source_override_application.json').write_text(json.dumps(changes,indent=2))
    print(json.dumps({'stage':'apply_source_overrides','changed_pools':len(changes),'condition_quarantined_rows':condition_rows}),flush=True)

def export(db):
    output=ROOT/'data'/'curated_pools';output.mkdir(exist_ok=True)
    inventory=[]
    for pool_id,source,metadata in db.execute('SELECT id,source,metadata FROM pools ORDER BY id'):
        records=[json.loads(r[0]) for r in db.execute('SELECT payload FROM measurements WHERE pool=? ORDER BY record_id',(pool_id,))]
        meta=json.loads(metadata)
        obj={'pool_id':pool_id,'source':source,'metadata':meta,'records':records}
        (output/(pool_id+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
        inventory.append({'pool_id':pool_id,'source':source,'document':meta['document'],'assay_key':meta['assay_key'],
                          'target':meta['target'],'endpoint':meta['endpoint'],'rows':len(records),
                          'distinct_source_ids':len({r['source_compound_id'] for r in records}),
                          'input':str((output/(pool_id+'.json')).relative_to(ROOT))})
    (ROOT/'reports'/'curated_pool_inventory.json').write_text(json.dumps(inventory,indent=2))
    (ROOT/'reports'/'curated_ingest_summary.json').write_text(json.dumps([json.loads(x[0]) for x in db.execute('SELECT report FROM ingested')],indent=2))
    print(json.dumps({'stage':'export','pools':len(inventory)}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',choices=['articles','patents','all'],default='all');parser.add_argument('--rebuild-source',action='store_true');parser.add_argument('--normalize-existing-conditions',action='store_true');parser.add_argument('--reapply-source-overrides',action='store_true');args=parser.parse_args()
    db=connect();ingest_maps(db)
    if args.rebuild_source:
        for kind in ['articles','patents'] if args.source=='all' else [args.source]:
            source='bindingdb_'+kind
            db.execute('DELETE FROM measurements WHERE pool IN (SELECT id FROM pools WHERE source=?)',(source,))
            db.execute('DELETE FROM pools WHERE source=?',(source,))
            db.execute('DELETE FROM ingested WHERE file=?',('BindingDB_BindingDB_Articles_202610_tsv.zip' if kind=='articles' else 'BindingDB_Patents_202610_tsv.zip',))
            for stale in (ROOT/'data'/'curated_pools').glob(source+'_*.json'):stale.unlink()
        db.commit()
    if args.source in ['articles','all']:ingest_file(db,'BindingDB_BindingDB_Articles_202610_tsv.zip','bindingdb_articles')
    if args.source in ['patents','all']:ingest_file(db,'BindingDB_Patents_202610_tsv.zip','bindingdb_patents')
    if args.normalize_existing_conditions:normalize_existing_conditions(db)
    if args.reapply_source_overrides:apply_current_source_overrides(db)
    export(db);db.close()
