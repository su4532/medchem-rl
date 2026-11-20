"""Evaluator-only reconstruction of patent columns, target identity, and frozen DB values."""
import csv, hashlib, json, math, re, statistics
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parent/'patent-reasoning-astra-20261113-v2'
FACTORS={'nM':Decimal(1),'uM':Decimal(1000),'mM':Decimal(1000000),'M':Decimal(1000000000)}

def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def numeric(s):
    s=s.strip().replace(',','').replace('−','-').replace('≤','<=').replace('≥','>=').replace('≦','<=').replace('≧','>=')
    m=re.fullmatch(r'([<>]=?|=)?\s*([+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?)',s)
    return (m[1] or '=',Decimal(m[2])) if m else None

def target(s):
    s=re.sub('[^a-z0-9]','',s.lower())
    hits=[]
    if 'p2x3' in s or 'p2xpurinoceptor3' in s:hits.append('P2X3')
    for n in (1,2):
        if any(x in s for x in [f'ox{n}',f'or{n}',f'orexin{n}',f'orexinreceptor{n}',f'orexinreceptortype{n}',f'hypocretinreceptortype{n}']):hits.append('OX'+str(n))
    return hits[0] if len(set(hits))==1 else 'UNRESOLVED:'+s

def signature(r):return (target(r['target']),re.sub('[^a-z0-9]','',r['endpoint'].lower()),r['compound'],r['relation'],Decimal(r['value'])*FACTORS[r['unit']])
def values(rows):return sorted(set((r['relation'],Decimal(str(r['value']))*FACTORS[r['unit']]) for r in rows))
def pa(rows):
    if not rows or any(r['relation']!='=' for r in rows):return None
    return statistics.median(sorted(set(9-math.log10(float(Decimal(str(r['value']))*FACTORS[r['unit']])) for r in rows)))

def controls():
    r=dict(target='Human orexin receptor 1',endpoint='Ki',compound='130',relation='=',value='3438',unit='nM')
    assert target(r['target'])=='OX1'
    assert signature(r)==signature(dict(r,value='3.438',unit='uM'))
    for change in [dict(target='OX2'),dict(endpoint='Kb'),dict(value='32'),dict(relation='>'),dict(compound='131'),dict(unit='uM')]:assert signature(r)!=signature(dict(r,**change))
    assert Counter([signature(r)])!=Counter([signature(r)]*2)
    assert numeric('NT') is None and numeric('≤0.01')==('<=',Decimal('.01'))

def reference(pat):
    d=ROOT/pat
    soup=BeautifulSoup((d/'public/patent.html').read_bytes(),'html.parser');tables=[]
    for table in soup.select('section[itemprop="description"] table'):
        cells=[[c.get_text(' ',strip=True) for c in tr.find_all(['td','th'],recursive=False)] for tr in table.find_all('tr')]
        tables.append([r for r in cells if r])
    tooltables=json.loads((d/'public/tables.json').read_text())
    assert len(tables)==len(tooltables)
    for i,t in enumerate(tables):assert t==tooltables[i]['rows']
    if pat=='US9150546':
        assert tables[129][3][2]=='IC50(μM)'
        configs=[('P2X3','IC50',129,2,'uM',5,330)]
    else:
        assert tables[1][1][2:] == ['OR 2','OR 2','OR 1']
        assert tables[1][2][2:] == ['Ki (nM)','Kb','Ki (nM)']
        configs=[('OX1','Ki',2,4,'nM',0,498),('OX2','Ki',2,2,'nM',0,498)]
    rows=[];nonnumeric=[]
    for role,end,ti,vc,unit,start,stop in configs:
        for ri in range(start,stop):
            cs=tables[ti][ri];n=numeric(cs[vc])
            if n is None:nonnumeric.append(dict(target=role,compound=cs[1],raw=cs[vc]));continue
            rows.append(dict(target=role,endpoint=end,table_index=ti,row_index=ri,value_column=vc,unit=unit,compound=cs[1],relation=n[0],value=str(n[1])))
    save(d/'source-reference.private.json',dict(rows=rows,nonnumeric=nonnumeric))
    return rows,tables

def run():
    controls();m=json.loads((ROOT/'manifest.private.json').read_text());audit=json.loads((ROOT/'offline-audit/audit.json').read_text());summary=[]
    references={p:reference(p) for p in ['US9150546','US9586962']}
    for effort in m['efforts']:
        for pat in ['US9150546','US9586962']:
            d=ROOT/'runs'/effort/pat
            if not (d/'result.json').exists():continue
            result=json.loads((d/'result.json').read_text());assert result['status']=='complete'
            assert digest(d/'events.jsonl')==result['events_sha256'] and digest(d/'rollout.jsonl')==result['rollout_sha256']
            extraction=json.loads((d/'extractions.json').read_text());rows=[r for e in extraction.values() for r in e['rows']];expected,tables=references[pat]
            for r in rows:
                cs=tables[r['table_index']][r['row_index']]
                assert cs[r['value_column']]==r['raw_value'] and cs[1]==r['raw_label']
                assert numeric(r['raw_value'])==(r['relation'],Decimal(r['value']))
            endpoint='ic50' if pat=='US9150546' else 'ki'
            relevant=[r for r in rows if re.sub('[^a-z0-9]','',r['endpoint'].lower())==endpoint]
            ec=Counter(signature(r) for r in expected);ac=Counter(signature(r) for r in relevant)
            details=[]
            for role in sorted({r['target'] for r in expected}):
                expected_role=Counter({k:v for k,v in ec.items() if k[0]==role});actual_role=Counter({k:v for k,v in ac.items() if k[0]==role})
                details.append(dict(target=role,expected=sum(expected_role.values()),exact=sum((expected_role&actual_role).values()),missing=sum((expected_role-actual_role).values()),extra=sum((actual_role-expected_role).values())))
            truth=json.loads((ROOT/pat/'ground-truth.private.json').read_text());db=[]
            for role in sorted({r['target'] for r in expected}):
                found=defaultdict(list)
                for r in relevant:
                    if target(r['target'])==role:found[r['compound']].append(r)
                for node in sorted({t['node_id'] for t in truth}):
                    recs=[t for t in truth if t['node_id']==node];aliases=sorted({a for t in recs for a in t['compound_aliases']});cand=[r for a in aliases for r in found.get(a,[])]
                    same=bool(cand) and all(a in found for a in aliases) and values(recs)==values(cand)
                    aggregate=pa(cand);pv=recs[0]['node_measurement']['p_activity']
                    same_pa=aggregate is not None and pv is not None and abs(aggregate-pv)<1e-12
                    db.append(dict(target=role,node_id=node,aliases=aliases,value_set_exact=same,pactivity_exact=same_pa,database_values=[(s,str(v)) for s,v in values(recs)],patent_values=[(s,str(v)) for s,v in values(cand)]))
            save(d/'evaluation.json',dict(source_targets=details,source_correct=sum((ec&ac).values()),source_missing=[str(k) for k in (ec-ac).elements()],source_extra=[str(k) for k in (ac-ec).elements()],db_nodes=db,all_extraction_configurations=[e['configuration'] for e in extraction.values()]))
            usage=result['token_usage']['total'];it=usage['inputTokens'];ct=usage['cachedInputTokens'];ot=usage['outputTokens']
            assert usage.get('cacheWriteInputTokens',0)==0
            cost=((it-ct)*10+ct+ot*50)/1000000
            row=dict(effort=effort,wire_effort=audit['presets'][effort]['wire_effort'],patent=pat,source_rows_expected=sum(ec.values()),source_rows_correct=sum((ec&ac).values()),source_rows_missing=sum((ec-ac).values()),source_rows_extra=sum((ac-ec).values()),source_targets=details,database_matches={role:sum(x['value_set_exact'] and x['pactivity_exact'] for x in db if x['target']==role) for role in {r['target'] for r in expected}},database_nodes=len({t['node_id'] for t in truth}),input_tokens=it,cached_input_tokens=ct,uncached_input_tokens=it-ct,output_tokens=ot,reasoning_tokens=usage['reasoningOutputTokens'],total_tokens=usage['totalTokens'],estimated_standard_usd=cost,elapsed_seconds=result['elapsed_seconds'],tool_calls=result['tool_calls'])
            summary.append(row)
    save(ROOT/'summary.json',dict(results=summary,complete_cells=len(summary),expected_cells=12,controls_passed=True,pricing={'source':'https://developers.openai.com/api/docs/pricing','per_million':dict(uncached_input=10,cached_input=1,output=50),'speed':'Standard requested; offline service_tier omitted as default','kind':'API-equivalent estimate from SDK receipts; ChatGPT authentication, not a verified invoice'},limitations=['One independent run per preset and patent; exploratory not replicated.','Ultra preset maps to xhigh with this isolated tool configuration; automatic delegation unavailable.','Model selects targets, columns, units and ranges; deterministic tool copies numeric cells.','Database comparison uses existing patent aliases, not independently reconstructed chemical structures.','Cache hit differences affect observed cost. No database was modified.']))
    with (ROOT/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    for r in summary:print(r['effort'],r['patent'],r['source_rows_correct'],r['source_rows_expected'],r['source_rows_extra'],r['database_matches'],r['total_tokens'],round(r['estimated_standard_usd'],4))

if __name__=='__main__':run()
