"""Independent source-cell checks and conservative frozen-environment comparison."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,re,shutil,statistics,time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal,localcontext
from pathlib import Path
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parent/'patent-all-low-20261113'
FACTORS={'pM':Decimal('.001'),'nM':Decimal(1),'uM':Decimal(1000),'mM':Decimal(1000000),'M':Decimal(1000000000)}

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def numeric(s):
    s=s.strip().replace(',','').replace('−','-').replace('≤','<=').replace('≥','>=').replace('≦','<=').replace('≧','>=')
    m=re.fullmatch(r'([<>]=?|=)?\s*([+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?)',s)
    return (m[1] or '=',Decimal(m[2])) if m else None

def label(s):return re.sub(r'^(?:Compound|Example|Cmpd\s+ID|Cpd\.?|Ex\.?)\s+','',s.strip(),flags=re.I).strip()
def endpoint(s):
    s=re.sub('[^a-z0-9]','',s.lower())
    for name in ['ic50','ec50','ki','kd']:
        if s in [name,'p'+name] or s.startswith(name) or s.startswith('p'+name):return name
    return s

def normalized(r):
    v=Decimal(str(r['value']));rel=r['relation'];unit=r['unit']
    if unit=='pActivity':
        if not -30<v<30:return None
        with localcontext() as ctx:ctx.prec=40;nm=Decimal(10)**(9-v)
        return ({'>':'<','>=':'<=','<':'>','<=':'>='}.get(rel,rel),nm)
    if unit not in FACTORS:return None
    return rel,v*FACTORS[unit]
def signatures(rows):return sorted(set(n for r in rows if (n:=normalized(r)) is not None))
def pactivity(rows):
    ns=[normalized(r) for r in rows]
    if not ns or any(n is None or n[1]<=0 for n in ns):return None
    exact=sorted(set(9-math.log10(float(n[1])) for n in ns if n[0]=='='))
    return statistics.median(exact) if exact else None

def validate_source(selected):
    pat=selected['patent'];d=ROOT/pat;out=ROOT/'source-integrity'/f'{pat}.json'
    if out.exists():
        old=json.loads(out.read_text())
        assert old['html_sha256']==sha(d/'public/patent.html') and old['tables_sha256']==sha(d/'public/tables.json')
        return old
    soup=BeautifulSoup((d/'public/patent.html').read_bytes(),'html.parser');tables=[]
    for table in soup.select('section[itemprop="description"] table'):
        cells=[[c.get_text(' ',strip=True) for c in tr.find_all(['td','th'],recursive=False)] for tr in table.find_all('tr')]
        tables.append([r for r in cells if r])
    cached=json.loads((d/'public/tables.json').read_text());assert len(tables)==len(cached),pat
    for i,t in enumerate(tables):assert i==cached[i]['table_index'] and t==cached[i]['rows'],(pat,i)
    result=dict(patent=pat,status='PASS',table_count=len(tables),source_rows=sum(len(t) for t in tables),html_sha256=sha(d/'public/patent.html'),tables_sha256=sha(d/'public/tables.json'))
    save(out,result);return result

def controls():
    a=dict(value='10',unit='nM',relation='=');b=dict(a,value='.01',unit='uM')
    assert signatures([a])==signatures([b])
    assert signatures([a])!=signatures([dict(a,relation='>')])
    assert signatures([a])!=signatures([dict(a,value='10.0001')])
    assert pactivity([a,a,dict(a,value='100')])==7.5
    assert normalized(dict(a,value='8',unit='pActivity'))==('=',Decimal(10))
    assert normalized(dict(a,value='8',unit='pActivity',relation='>'))==('<',Decimal(10))
    assert normalized(dict(a,unit='percent')) is None
    assert pactivity([dict(a,relation='>')]) is None
    assert pactivity([dict(a,value='9.4'),dict(a,relation='<')])==9-math.log10(9.4)
    assert numeric('A') is None and numeric('1-10') is None
    assert endpoint('pIC50')=='ic50' and endpoint('Ki')!='kd'

def token_receipt(d):
    for name in ['result.json','interruption.json']:
        if (d/name).exists():
            r=json.loads((d/name).read_text())
            if r.get('token_usage'):return r['token_usage']['total']
    if (d/'events.jsonl').exists():
        last=None
        for line in (d/'events.jsonl').open():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['method']=='thread/tokenUsage/updated':last=r['params']['tokenUsage']['total']
        return last
    return None

def row_key(r):return (r['table_index'],r['row_index'],r['label_column'],r['value_column'],r['target'],r['target_relation'],r['endpoint'],r['unit'],r['parse_mode'])

def evaluate(selected,require_complete=False):
    pat=selected['patent'];d=ROOT/'runs/low'/pat;expected_endpoint=endpoint(selected['endpoint'])
    if not d.exists():return None,[]
    complete=(d/'result.json').exists();failed=(d/'error.json').exists()
    if not complete and not failed:return None,[]
    integrity=validate_source(selected)
    if complete:
        r=json.loads((d/'result.json').read_text());assert sha(d/'events.jsonl')==r['events_sha256'] and sha(d/'rollout.jsonl')==r['rollout_sha256']
    tables=json.loads((ROOT/pat/'public/tables.json').read_text());extra=json.loads((d/'extractions.json').read_text()) if (d/'extractions.json').exists() else {}
    rows=[];skipped=[]
    for xid,ex in extra.items():
        a=ex['configuration']
        for raw in ex['rows']:
            r=dict(raw,extraction_id=xid);cs=tables[r['table_index']]['rows'][r['row_index']]
            assert cs[r['label_column']]==r['raw_label'] and cs[r['value_column']]==r['raw_value'],(pat,xid)
            v=r['raw_value']
            if r['parse_mode']=='trailing_replicate_count':v=re.sub(r'\s+\(\d+\)$','',v)
            if r['parse_mode']=='mean_sd':v=re.split(r'\s*(?:±|\+/-)\s*',v,maxsplit=1)[0]
            assert numeric(v)==(r['relation'],Decimal(r['value']))
            rows.append(r)
        for sk in ex['skipped']:
            cs=sk['cells'];lc,vc=a['label_column'],a['value_column']
            if 0<=lc<len(cs) and cs[lc].strip() and 0<=vc<len(cs):
                skipped.append(dict(compound=label(cs[lc]),raw_label=cs[lc],raw_value=cs[vc],row_index=sk['row_index'],table_index=a['table_index'],value_column=vc,label_column=lc,target=a['target'],target_relation=a['target_relation'],endpoint=a['endpoint'],assay=a['assay'],unit=a['unit'],extraction_id=xid))
    unique={row_key(r):r for r in rows};duplicates=len(rows)-len(unique);rows=list(unique.values())
    requested=[r for r in rows if r['target_relation']=='requested' and endpoint(r['endpoint'])==expected_endpoint]
    related=[r for r in rows if r['target_relation'] in ('related','uncertain') and endpoint(r['endpoint'])==expected_endpoint]
    found=defaultdict(list);nonnum=defaultdict(list)
    for r in requested:found[r['compound']].append(r)
    for r in skipped:
        if r['target_relation']=='requested' and endpoint(r['endpoint'])==expected_endpoint:nonnum[r['compound']].append(r)
    truth=json.loads((ROOT/pat/'ground-truth.private.json').read_text());by_node=defaultdict(list)
    for t in truth:by_node[t['node_id']].append(t)
    groups=defaultdict(list)
    for r in related:groups[(r['target'],r['target_relation'],r['endpoint'],r['assay'])].append(r)
    group_index={}
    for key,rr in groups.items():
        by=defaultdict(list)
        for r in rr:by[r['compound']].append(r)
        group_index[key]=by
    requested_by_assay={}
    for r in requested:
        key=(r['target'],r['endpoint'],r['assay'])
        requested_by_assay.setdefault(key,defaultdict(list))[r['compound']].append(r)
    nodes=[]
    for node,recs in by_node.items():
        aliases=sorted({a for t in recs for a in t['compound_aliases']});missing_db_alias=any(not t['compound_aliases'] for t in recs)
        candidates=[r for a in aliases for r in found.get(a,[])];nonnumeric=[r for a in aliases for r in nonnum.get(a,[])];missing=[a for a in aliases if a not in found]
        dbrows=[]
        for t in recs:
            n=numeric(t['database_value_text']);assert n is not None,(pat,t['database_value_text'])
            dbrows.append(dict(value=str(n[1]),relation=n[0],unit=t['unit']))
        expected=signatures(dbrows);actual=signatures(candidates);same=bool(candidates) and not missing_db_alias and not missing and len([r for r in candidates if normalized(r) is not None])==len(candidates) and expected==actual
        p=pactivity(candidates);dbp=recs[0]['node_measurement']['p_activity'];samep=(p is not None and dbp is not None and abs(p-dbp)<1e-12) or (bool(candidates) and p is None and dbp is None and any(r['relation']!='=' for r in candidates))
        if not complete:status='interrupted_partial_evidence'
        elif missing_db_alias:status='missing_database_patent_alias'
        elif not requested:status='no_numeric_requested_target_endpoint'
        elif not candidates:status='nonnumeric_source' if nonnumeric else 'label_not_recovered'
        elif missing:status='partial_label_coverage'
        elif any(normalized(r) is None for r in candidates):status='unresolved_units'
        elif same and samep:status='exact_values_and_aggregate'
        elif same:status='exact_values_aggregate_differs'
        else:status='numeric_values_differ'
        other_matches=[]
        if aliases and not missing_db_alias:
            for (target_,relation_,ep,assay),by in group_index.items():
                cc=[r for a in aliases for r in by.get(a,[])]
                if all(a in by for a in aliases) and signatures(cc)==expected:other_matches.append(dict(target=target_,target_relation=relation_,endpoint=ep,assay=assay))
        requested_assay_matches=[]
        if aliases and not missing_db_alias:
            for (target_,ep,assay),by in requested_by_assay.items():
                cc=[r for a in aliases for r in by.get(a,[])]
                if all(a in by for a in aliases) and signatures(cc)==expected:requested_assay_matches.append(dict(target=target_,endpoint=ep,assay=assay))
        nodes.append(dict(requested_assay_value_matches=requested_assay_matches,patent=pat,environment_id=selected['environment_id'],node_id=node,requested_target=selected['target'],endpoint=selected['endpoint'],status=status,aliases=' | '.join(aliases),database_values_nM='; '.join(rel+str(v) for rel,v in expected),patent_values_nM='; '.join(rel+str(v) for rel,v in actual),database_pactivity=dbp,patent_pactivity=p,source_record_count=len(recs),multiple_aliases_in_database=any(len(t['compound_aliases'])>1 for t in recs),multiple_source_rows_for_alias=any(len(found[a])>1 for a in aliases),source_assays=sorted({r['assay'] for r in candidates}),source_targets=sorted({r['target'] for r in candidates}),source_cells=[dict(table=r['table_index'],row=r['row_index'],column=r['value_column']) for r in candidates],nonnumeric_cells=nonnumeric,nonrequested_target_value_matches=other_matches))
    usage=token_receipt(d);cost=None
    if usage:
        assert usage.get('cacheWriteInputTokens',0)==0
        cost=((usage['inputTokens']-usage['cachedInputTokens'])*10+usage['cachedInputTokens']+usage['outputTokens']*50)/1000000
    counts=Counter(n['status'] for n in nodes)
    interpretation=json.loads((d/'interpretation.json').read_text()) if (d/'interpretation.json').exists() else None
    result=dict(patent=pat,environment_id=selected['environment_id'],target=selected['target'],endpoint=selected['endpoint'],run_status='complete' if complete else 'interrupted',agent_status=interpretation['status'] if interpretation else None,environment_compounds=len(nodes),source_records=len(truth),extracted_numeric_rows=len(rows),requested_numeric_rows=len(requested),nonnumeric_skipped_rows=len(skipped),duplicate_extraction_rows=duplicates,source_cells_verified=len(rows),exact_compounds=counts['exact_values_and_aggregate'],exact_values_aggregate_differs=counts['exact_values_aggregate_differs'],numeric_values_differ=counts['numeric_values_differ'],unresolved_compounds=len(nodes)-counts['exact_values_and_aggregate']-counts['numeric_values_differ']-counts['exact_values_aggregate_differs'],status_counts=dict(counts),nonrequested_target_exact_compounds=sum(bool(n['nonrequested_target_value_matches']) for n in nodes),requested_assay_exact_compounds=sum(bool(n['requested_assay_value_matches']) for n in nodes),multiple_source_assay_compounds=sum(len(n['source_assays'])>1 for n in nodes),requested_extraction_targets=sorted({r['target'] for r in requested}),all_extraction_configs=[e['configuration'] for e in extra.values()],token_usage=usage,estimated_standard_usd=cost)
    save(d/'evaluation.json',result)
    with (d/'node-comparisons.jsonl').open('w') as f:
        for n in nodes:f.write(json.dumps(n,ensure_ascii=False)+'\n')
    with (d/'extracted-measurements.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(dict(patent=pat,**r),ensure_ascii=False)+'\n')
    return result,nodes

def run(action):
    controls();m=json.loads((ROOT/'manifest.private.json').read_text())
    if action=='validate-sources':
        with ProcessPoolExecutor(max_workers=4) as pool:
            rs=list(pool.map(validate_source,m['selected']))
        save(ROOT/'source-integrity.json',dict(status='PASS',patents=len(rs),results=rs));print('Source HTML integrity PASS',len(rs));return
    summaries=[];allnodes=[]
    for selected in m['selected']:
        result,nodes=evaluate(selected)
        if result:summaries.append(result);allnodes.extend(nodes)
    totals=Counter()
    for r in summaries:totals.update(r['status_counts'])
    usage={k:sum((r['token_usage'] or {}).get(k,0) for r in summaries) for k in ['inputTokens','cachedInputTokens','outputTokens','reasoningOutputTokens','totalTokens']}
    s=dict(protocol=m['protocol'],model=m['model'],effort='low',service_tier='default',completed=sum(r['run_status']=='complete' for r in summaries),interrupted=sum(r['run_status']=='interrupted' for r in summaries),not_yet_evaluated=100-len(summaries),evaluated_compounds=len(allnodes),status_counts=dict(totals),token_usage=usage,estimated_standard_usd=sum(r['estimated_standard_usd'] or 0 for r in summaries),results=summaries,controls_passed=True,limitations=['Exactness refers to source values assigned to the requested target by the extraction agent and joined through existing patent-specific BindingDB aliases.','No independent structure recovery or OPSIN conversion. No claim that every table/assay in every patent was independently audited for completeness or target identity.','Related-target numerical agreement is diagnostic only; never used to choose the primary target or overwrite database values.','Potency bins and untested entries are preserved without inventing numerical values.','One Low run per patent. Incomplete/infrastructure outcomes kept separate from scientific disagreements.','Costs are Standard API-equivalent estimates from receipts, not verified subscription charges; desktop orchestration excluded.'])
    save(ROOT/'summary.json',s)
    simple=[{k:v for k,v in r.items() if k not in ['all_extraction_configs','token_usage']}|{f'tokens_{k}':v for k,v in (r['token_usage'] or {}).items()} for r in summaries]
    if simple:
        with (ROOT/'patent-results.csv').open('w') as f:
            fields=list(dict.fromkeys(k for r in simple for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(simple)
    with (ROOT/'node-comparisons.jsonl').open('w') as f:
        for n in allnodes:f.write(json.dumps(n,ensure_ascii=False)+'\n')
    with (ROOT/'node-comparisons.csv').open('w') as f:
        if allnodes:
            w=csv.DictWriter(f,fieldnames=list(allnodes[0]));w.writeheader();w.writerows(allnodes)
    with (ROOT/'extracted-measurements.jsonl').open('w') as f:
        for r in summaries:
            for line in (ROOT/'runs/low'/r['patent']/'extracted-measurements.jsonl').open():f.write(line)
    print(json.dumps({k:v for k,v in s.items() if k not in ['results','limitations']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['validate-sources','evaluate']);run(p.parse_args().action)
