"""Retrieve original deposited assay descriptions and compound rows for verification."""
import argparse,collections,concurrent.futures,functools,json,re,time
from patent_probe_verify import ROOT,VR,v,save,identity_path,outputs

@functools.lru_cache(maxsize=1)
def target_maps():
    ts={t['target_id']:t for t in json.loads((ROOT/'recall/public/targets.json').read_text())['targets']}
    us=json.loads((VR/'uniprot-gene-mapping.json').read_text())['data']['results']
    for t in ts.values():
        t['verification_accessions']=t['uniprot_accessions'] or ['P06730']
        # Component-only evidence for the partner does not establish binding
        # to the catalytic target used by these complex assays.
        if t['target_id']=='T029':t['verification_accessions']=['O14744']
        if t['target_id']=='T061':t['verification_accessions']=['P50750']
        t['gene_ids']={x['id'] for u in us if u['primaryAccession'] in t['verification_accessions'] for x in u.get('uniProtKBCrossReferences',[]) if x['database']=='GeneID'}
    return ts

def identities(c,target_id=None):
    manual=VR/'manual-adjudications.json'
    if target_id and manual.exists():
        for m in json.loads(manual.read_text()):
            if m['target_id']==target_id and v.name_key(c['name']) in {v.name_key(n) for n in m['names']}:
                return [m['identity']],m['identity_basis']
    if re.fullmatch(r'(?:compound|example|cmpd\.?|ligand)\s*[#-]?\s*\d+[a-z]?',c['name'],re.I):
        # A generic example number is not a globally unique chemical identity.
        return [],'ambiguous_unqualified_compound_code'
    out=[]
    for name in [c['name']]+c['aliases']:
        p=identity_path(name)
        if p.exists():out.append(json.loads(p.read_text()))
    # Main name is authoritative when it resolves. Aliases must not silently replace it.
    if out and out[0]['candidates'] and v.name_key(out[0]['name'])==v.name_key(c['name']):return out[0]['candidates'],'main_name'
    return [x for d in out for x in d['candidates']],'alias_only'

def summary_matches(row,t):
    accs=set(re.split(r'[,;\s|]+',row.get('Target Accession','')))
    gids=set(re.split(r'[,;\s|]+',row.get('Target GeneID','')))
    return bool(accs&set(t['verification_accessions']) or gids&t['gene_ids'])

def candidates():
    ts=target_maps();pairs={}
    for e in outputs():
        tid=e['target_id'];cs,basis=identities(e['compound'],tid);t=ts[tid]
        for c in cs:
            key=(tid,c['cid']);p=VR/'assay-summaries'/f"{c['cid']}.json"
            if key in pairs or not p.exists():continue
            d=json.loads(p.read_text());rows=[r for r in d['rows'] if summary_matches(r,t)]
            strong=[]
            for row in rows:
                try:val=float(row.get('Activity Value [uM]',''))
                except ValueError:continue
                if row.get('Activity Name','').upper() in ['KI','KD','IC50','EC50'] and 0<val<=0.1000001:strong.append(row)
            # Retain all summary measurements including weaker/conflicting values.
            pairs[key]=dict(target_id=tid,cid=c['cid'],identity=c,identity_basis=basis,all_target_rows=rows,strong_rows=strong)
    return list(pairs.values())

def assay(cid,aid):
    path=VR/'assay-details'/f'{cid}-{aid}.json'
    if path.exists():return json.loads(path.read_text())
    http=v.CachedHTTP(VR/'http',timeout=45,attempts=2)
    response=http.get(v.PUBCHEM+f'assay/aid/{aid}/JSON',{'cid':cid})
    result=dict(cid=cid,aid=aid,status=response['status'],request=v.provenance(response),data=response.get('data'))
    save(path,result);return result

def assay_batch(cids,aid):
    if len(cids)==1:return [assay(cids[0],aid)]
    http=v.CachedHTTP(VR/'http',timeout=60,attempts=2)
    response=http.get(v.PUBCHEM+f'assay/aid/{aid}/JSON',{'cid':','.join(map(str,cids))})
    if response['status']!='ok':return [assay(cid,aid) for cid in cids]
    obj=(response.get('data') or {}).get('PC_AssaySubmit',{});out=[]
    for cid in cids:
        summ=json.loads((VR/'assay-summaries'/f'{cid}.json').read_text())
        sids={r['SID'] for r in summ['rows'] if r['AID']==str(aid)}
        data={'PC_AssaySubmit':{**obj,'data':[r for r in obj.get('data',[]) if str(r.get('sid')) in sids]}}
        result=dict(cid=cid,aid=aid,status='ok',request=v.provenance(response),batch_cids=cids,subset_rule='Only SID rows belonging to this CID in the deposited assay summary are retained.',data=data)
        save(VR/'assay-details'/f'{cid}-{aid}.json',result);out.append(result)
    return out

def selected_rows(p):
    # At most 4 assays per pair for initial source review, prioritizing Ki/Kd,
    # publications and explicit variant/domain matches. All rows remain saved.
    t=target_maps()[p['target_id']];context=' '.join(x['description'] for x in t['contexts'])
    tokens=[x for x in ['V600E','G12C','C118A','D688N','del746','MTA','MEP50','BD1','cyclin T1','GAC','gammaT'] if x.lower() in context.lower()]
    def rank(r):
        title=r['Assay Name'];tid=p['target_id']
        incompatible=(tid=='T013' and bool(re.search(r'P2X2\s*[/_-]\s*(?:P2X)?3|heteromer',title,re.I))) or (tid=='T032' and bool(re.search('C797S|T790M|L858R',title,re.I)))
        explicit=sum(x.lower() in title.lower() for x in tokens)
        if tid=='T032' and re.search(r'746.{0,12}750|exon.?19|ex19',title,re.I):explicit+=1
        return (incompatible,bool(re.search(r'unknown origin|viability|proliferation|cytotoxic|growth inhibition',title,re.I)),-explicit,r['Activity Name'].upper() not in ['KI','KD'],not bool(r.get('PubMed ID')),float(r['Activity Value [uM]']))
    rows=sorted(p['strong_rows'],key=rank)
    chosen=[];seen=set()
    for r in rows:
        if r['AID'] in seen:continue
        seen.add(r['AID']);chosen.append(r)
        if len(chosen)>=4:break
    return chosen

def collect(watch=False):
    from patent_probe_filter import evaluate_pair
    while True:
        ps=candidates();save(VR/'pubchem-activity-candidates.json',ps)
        # A verified supporting measurement settles the acceptance predicate.
        # Retrieve the next prioritized source only for unresolved pairs, up to
        # the same four-source limit. All weak/conflicting summary rows remain.
        jobs=set()
        for p in ps:
            if evaluate_pair(p)['accepted_evidence']:continue
            r=next((r for r in selected_rows(p) if not (VR/'assay-details'/f"{p['cid']}-{r['AID']}.json").exists()),None)
            if r:jobs.add((p['cid'],r['AID']))
        by_aid=collections.defaultdict(list)
        for cid,aid in sorted(jobs):by_aid[aid].append(cid)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(assay_batch,cids[i:i+10],aid) for aid,cids in by_aid.items() for i in range(0,len(cids),10)]
            for f in concurrent.futures.as_completed(futures):
                for r in f.result():print(json.dumps({k:r[k] for k in ['cid','aid','status']}),flush=True)
        save(VR/'activity-progress.json',dict(target_cid_pairs=len(ps),with_strong_summary=sum(bool(p['strong_rows']) for p in ps),details=len(list((VR/'assay-details').glob('*.json')))))
        if not watch and not jobs:break
        if not jobs and (VR/'identities-complete.json').exists():
            cids={c['cid'] for path in (VR/'identities').glob('*.json') for c in json.loads(path.read_text())['candidates']}
            if all((VR/'assay-summaries'/f'{cid}.json').exists() for cid in cids):
                save(VR/'activity-complete.json',dict(status='complete',target_cid_pairs=len(ps),completed_unix=time.time()))
                break
        time.sleep(15)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');a=ap.parse_args();collect(a.watch)
