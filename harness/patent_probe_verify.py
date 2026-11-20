"""Post-response evidence; never imported by memory probe transport."""
from pathlib import Path
import argparse,collections,concurrent.futures,csv,fcntl,hashlib,importlib.util,io,json,re,sqlite3,time,zipfile
from urllib.parse import quote
import requests
from rdkit import RDLogger
from patent_target_probe_audit import ROOT,BASE,save,sha
spec=importlib.util.spec_from_file_location('verify_utils',BASE/'harness/target-memory-20261112/verification_tools.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
VR=ROOT/'verification';VR.mkdir(exist_ok=True)

class TaskHTTP(v.CachedHTTP):
    """Shared <=3.33 requests/s, with dynamic service-load backoff.

    PubChem permits <=5 requests/s and <=400/min. All verification processes
    use this same lock; the service's own lower dynamic limits take precedence.
    https://pubchem.ncbi.nlm.nih.gov/docs/dynamic-request-throttling
    """
    def _throttle(self,host):
        path=self.cache/(host+'.rate-lock');backoff=self.cache/(host+'.backoff.json')
        with path.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);previous=float(f.read() or '0');interval=.3
            if backoff.exists():
                b=json.loads(backoff.read_text())
                if b['until']>time.time():interval=max(interval,b['interval'])
            time.sleep(max(0,previous+interval-time.time()));f.seek(0);f.truncate();f.write(str(time.time()));f.flush()
    def get(self,url,params=None):
        r=super().get(url,params)
        status=(r.get('throttling') or '').lower()
        if 'red' in status or 'yellow' in status or r.get('status')=='rate_limited':
            from urllib.parse import urlsplit
            backoff=self.cache/(urlsplit(url).netloc+'.backoff.json')
            with backoff.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                save(backoff,dict(until=time.time()+60,interval=5 if 'red' in status or r.get('status')=='rate_limited' else .6))
        return r
v.CachedHTTP=TaskHTTP

def build_references():
    targets=json.loads((ROOT/'recall/public/targets.json').read_text())['targets']
    accs={a for t in targets for a in t['uniprot_accessions']}|{'P06730'}
    db=sqlite3.connect(VR/'bindingdb-articles.sqlite')
    db.executescript('CREATE TABLE IF NOT EXISTS evidence(rsid TEXT PRIMARY KEY,cid TEXT,inchikey TEXT,record TEXT); CREATE INDEX IF NOT EXISTS by_cid ON evidence(cid); CREATE INDEX IF NOT EXISTS by_ik ON evidence(inchikey); CREATE TABLE IF NOT EXISTS aliases(alias TEXT,rsid TEXT); CREATE INDEX IF NOT EXISTS by_alias ON aliases(alias);')
    p=BASE/'bindingdb_campaigns/data/curated_raw/BindingDB_BindingDB_Articles_202610_tsv.zip';count=0;total=0
    csv.field_size_limit(10000000)
    with zipfile.ZipFile(p) as z:
        reader=csv.reader(io.TextIOWrapper(z.open(z.namelist()[0])),delimiter='\t');header=next(reader)
        for cells in reader:
            total+=1
            if len(cells)<50:continue
            n=int(cells[39] or 1)
            chains=[dict(accession=cells[44+12*i],trembl=cells[49+12*i],name=cells[42+12*i]) for i in range(n) if 49+12*i<len(cells)]
            if not any(c['accession'] in accs or c['trembl'] in accs for c in chains):continue
            rec=dict(rsid=cells[0],smiles=cells[1],inchikey=cells[3],monomer_id=cells[4],names=cells[5].split('::'),target=cells[6],organism=cells[7],ki=cells[8],ic50=cells[9],kd=cells[10],ec50=cells[11],doi=cells[17],pmid=cells[19],patent=cells[21],cid=cells[31],chembl=cells[34],chains=chains,source_archive=p.name)
            if db.execute('SELECT 1 FROM evidence WHERE rsid=?',(rec['rsid'],)).fetchone():continue
            db.execute('INSERT INTO evidence VALUES(?,?,?,?)',(rec['rsid'],rec['cid'],rec['inchikey'],json.dumps(rec)))
            db.executemany('INSERT INTO aliases VALUES(?,?)',[(v.name_key(n),rec['rsid']) for n in rec['names']]);count+=1
    db.commit();db.close();save(VR/'reference-corpus.json',dict(source=str(p),sha256=sha(p),scanned=total,added=count,rule='Candidate evidence only. Require exact identity, target/species/variant and endpoint review; database labels alone are not primary-source adjudication.'))
    print('reference_records',count,flush=True)

def identity_path(name):return VR/'identities'/(hashlib.sha256(v.name_key(name).encode()).hexdigest()+'.json')
def identity(name):
    path=identity_path(name)
    if path.exists():return json.loads(path.read_text())
    url=v.PUBCHEM+'compound/name/'+quote(name,safe='')+'/property/SMILES,ConnectivitySMILES,InChIKey,Title/JSON?name_type=complete'
    # Cross-worker throttle retained from utility; response pinned independently.
    http=v.CachedHTTP(VR/'http',timeout=30,attempts=2);resp=http.get(url)
    rec=dict(name=name,status=resp['status'],request=v.provenance(resp),candidates=[])
    for row in (resp.get('data') or {}).get('PropertyTable',{}).get('Properties',[]):
        item=dict(cid=row['CID'],smiles=row.get('SMILES'),inchikey=row.get('InChIKey'),title=row.get('Title'))
        try:item['keys']=v.structure_keys(item['smiles'])
        except ValueError as exc:item['error']=str(exc)
        rec['candidates'].append(item)
    save(path,rec);return rec

def outputs():
    out=[]
    for p in sorted((ROOT/'recall/responses').glob('T*/rep-*.json')):
        d=json.loads(p.read_text());response_hash=sha(p)
        for i,c in enumerate(d['compounds']):out.append(dict(target_id=d['target_id'],replicate=int(p.stem.split('-')[1]),entry_index=i,compound=c,response_path=str(p),response_sha256=response_hash))
    return out

def collect(watch=False):
    seen=set()
    while True:
        entries=outputs();names={c['compound']['name'] for c in entries}
        # Resolve aliases only where a completed main-name lookup has no
        # candidate. Unchecked alias text is never presented as verified.
        for c in entries:
            p=identity_path(c['compound']['name'])
            if p.exists() and not json.loads(p.read_text())['candidates']:
                names.update(a for a in c['compound']['aliases'] if a and len(a)<250)
        todo=sorted(n for n in names if not identity_path(n).exists() and n not in seen)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for rec in pool.map(identity,todo):
                seen.add(rec['name']);print(json.dumps(dict(name=rec['name'],status=rec['status'],candidates=len(rec['candidates']))),flush=True)
        save(VR/'collection-progress.json',dict(responses=len(list((ROOT/'recall/responses').glob('T*/rep-*.json'))),entries=len(entries),names=len(names),identity_files=len(list((VR/'identities').glob('*.json')))))
        completion=ROOT/'recall/completion.json'
        if not watch:break
        if completion.exists() and json.loads(completion.read_text())['status']=='completed':
            # One more pass may discover fallback aliases from this batch.
            fallback={a for c in entries if identity_path(c['compound']['name']).exists() and not json.loads(identity_path(c['compound']['name']).read_text())['candidates'] for a in c['compound']['aliases'] if a and len(a)<250}
            if all(identity_path(n).exists() for n in names|fallback):
                save(VR/'identities-complete.json',dict(status='complete',responses=216,names=len(names|fallback),completed_unix=time.time()))
                break
        time.sleep(10)

def assay_summary(cid):
    path=VR/'assay-summaries'/f'{cid}.json'
    if path.exists():return json.loads(path.read_text())
    http=v.CachedHTTP(VR/'http',timeout=45,attempts=2)
    resp=http.get(v.PUBCHEM+f'compound/cid/{cid}/assaysummary/JSON')
    table=(resp.get('data') or {}).get('Table',{});cols=table.get('Columns',{}).get('Column',[])
    rows=[dict(zip(cols,r['Cell'])) for r in table.get('Row',[])]
    obj=dict(cid=cid,status=resp['status'],request=v.provenance(resp),rows=rows)
    save(path,obj);return obj

def assay_summary_batch(cids):
    if len(cids)==1:return [assay_summary(cids[0])]
    http=v.CachedHTTP(VR/'http',timeout=60,attempts=2)
    resp=http.get(v.PUBCHEM+'compound/cid/'+','.join(map(str,cids))+'/assaysummary/JSON')
    if resp['status']!='ok':return [assay_summary(cid) for cid in cids]
    table=(resp.get('data') or {}).get('Table',{});cols=table.get('Columns',{}).get('Column',[])
    rows=[dict(zip(cols,r['Cell'])) for r in table.get('Row',[])];out=[]
    for cid in cids:
        obj=dict(cid=cid,status='ok',request=v.provenance(resp),batch_cids=cids,rows=[r for r in rows if r.get('CID')==str(cid)])
        save(VR/'assay-summaries'/f'{cid}.json',obj);out.append(obj)
    return out

def collect_assays(watch=False):
    while True:
        cids={c['cid'] for p in (VR/'identities').glob('*.json') for c in json.loads(p.read_text())['candidates']}
        todo=sorted(c for c in cids if not (VR/'assay-summaries'/f'{c}.json').exists())
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for batch in pool.map(assay_summary_batch,[todo[i:i+5] for i in range(0,len(todo),5)]):
                for rec in batch:print(json.dumps(dict(cid=rec['cid'],status=rec['status'],assays=len(rec['rows']))),flush=True)
        if not watch:break
        if (ROOT/'recall/completion.json').exists() and json.loads((ROOT/'recall/completion.json').read_text())['status']=='completed':
            progress=VR/'identities-complete.json'
            if progress.exists() and json.loads(progress.read_text())['status']=='complete':break
        time.sleep(10)

def score_candidates():
    db=sqlite3.connect(VR/'bindingdb-articles.sqlite');targets={t['target_id']:t for t in json.loads((ROOT/'recall/public/targets.json').read_text())['targets']};out=[]
    for entry in outputs():
        c=entry['compound'];target=targets[entry['target_id']];ids=[]
        for name in [c['name']]+c['aliases']:
            p=identity_path(name)
            if p.exists():ids.append(json.loads(p.read_text()))
        candidates=[x for d in ids for x in d['candidates']];keys=None
        if c['isomeric_smiles']:
            try:keys=v.structure_keys(c['isomeric_smiles'])
            except ValueError:pass
        if not c['isomeric_smiles']:status='structure_not_recalled'
        elif keys is None:status='invalid_structure'
        elif any(x.get('keys',{}).get('strict')==keys['strict'] for x in candidates):status='exact_name_structure_match'
        elif candidates:status='name_structure_mismatch_review'
        else:status='identity_unresolved'
        refs={}
        for cand in candidates:
            for row in db.execute('SELECT record FROM evidence WHERE cid=? OR inchikey=?',(str(cand['cid']),cand['inchikey'])):
                r=json.loads(row[0]);refs[r['rsid']]=r
        for name in [c['name']]+c['aliases']:
            for row in db.execute('SELECT record FROM evidence JOIN aliases USING(rsid) WHERE alias=?',(v.name_key(name),)):
                r=json.loads(row[0]);refs[r['rsid']]=r
        wanted=set(target['uniprot_accessions']) or {'P06730'}
        refs=[r for r in refs.values() if any(x['accession'] in wanted or x['trembl'] in wanted for x in r['chains'])]
        for r in refs:
            try:rk=v.structure_keys(r['smiles']);r['model_strict_match']=bool(keys and rk['strict']==keys['strict']);r['reference_identity_match']=any(x.get('keys',{}).get('strict')==rk['strict'] for x in candidates)
            except ValueError:r['model_strict_match']=r['reference_identity_match']=False
            r['strong_endpoints']={}
            for ep in ['ki','kd','ic50','ec50']:
                m=re.fullmatch(r'\s*([<>=]*)\s*([\d.]+)\s*',r[ep])
                if m and m[1] in ('','=','<','<=') and float(m[2])<=100:r['strong_endpoints'][ep]=r[ep].strip()
        out.append(dict(**entry,structure_status=status,model_structure_keys=keys,identity_evidence=ids,activity_candidates=refs,pharmacology_status='requires_primary_source_and_context_review'))
    save(VR/'candidate-assessment.json',out)
    print(json.dumps(dict(entries=len(out),structure_status=collections.Counter(x['structure_status'] for x in out),entries_with_article_evidence=sum(any(r['strong_endpoints'] for r in x['activity_candidates']) for x in out))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['references','collect','assays','score']);p.add_argument('--watch',action='store_true');a=p.parse_args()
    if a.command=='references':build_references()
    elif a.command=='collect':collect(a.watch)
    elif a.command=='assays':collect_assays(a.watch)
    else:score_candidates()
