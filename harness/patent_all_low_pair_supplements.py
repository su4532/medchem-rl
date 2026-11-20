"""Deterministically implement paired-cell layouts explicitly identified by Astra Low."""
import csv,json
from pathlib import Path
from collections import Counter,defaultdict
from patent_all_low_evaluate import numeric,signatures,pactivity,sha,save
ROOT=Path(__file__).resolve().parent/'patent-all-low-20261113'
PATS=['US11697636','US9452980','US9302989']

def one(pat):
    ts_path=ROOT/pat/'public/tables.json';ts=json.loads(ts_path.read_text());rows=ts[1]['rows'];ip=ROOT/'runs/low'/pat/'interpretation.json';report=json.loads(ip.read_text());assert report['status']=='unrecoverable'
    emitted=[];missing=[];ambiguous=[]
    def emit(compound,part,fragment,ri,lc,vc,label_row):
        fragment=fragment.strip();common=dict(patent=pat,compound=compound,assay_part=part,unit='uM',table_index=1,row_index=ri,label_row=label_row,label_column=lc,value_column=vc,raw_fragment=fragment,raw_cell=rows[ri][vc],endpoint='IC50' if pat=='US9302989' else 'Ki',target='human NAMPT' if pat=='US9302989' else 'Trace amine-associated receptor 1',provenance='Deterministic supplement compiled from original Astra source interpretation; zero new model calls')
        if fragment.casefold() in ['—','-','–','nd']:missing.append(common);return
        if ',' in fragment:ambiguous.append(dict(common,reason='Ambiguous decimal separator; no numeric value inferred'));return
        n=numeric(fragment);assert n is not None,(pat,ri,fragment)
        emitted.append(dict(common,value=str(n[1]),relation=n[0]))
    if pat=='US11697636':
        assert ts[0]['rows'][2]==['Example','mouse/rat','Example','mouse/rat','Example','mouse/rat']
        for lc,vc in [(0,1),(2,3),(4,5)]:
            for i in range(0,216,2):
                assert rows[i][lc].isdigit() and rows[i+1][lc]==''
                mouse=rows[i][vc];assert mouse.endswith('/') or rows[i][lc] in ['114','118','247']
                emit(rows[i][lc],'Mus musculus',mouse.removesuffix('/'),i,lc,vc,i)
                emit(rows[i][lc],'Rattus norvegicus',rows[i+1][vc],i+1,lc,vc,i)
        assert len(emitted)==624 and len(ambiguous)==1 and len(missing)==23
        assert ambiguous[0]['compound']=='124' and ambiguous[0]['raw_fragment']=='0,0036'
    elif pat=='US9452980':
        assert ts[0]['rows'][2][1:]==['Example','mouse/rat']
        for i,cs in enumerate(rows[:324]):
            assert cs[1].isdigit();parts=cs[2].split('/');assert len(parts)==2
            for species,part in zip(['Mus musculus','Rattus norvegicus'],parts):emit(cs[1],species,part,i,1,2,i)
        assert len(emitted)==625 and len(missing)==23
    else:
        assert ts[0]['rows'][3]==['Example','probe 1, probe 2']
        for i,cs in enumerate(rows[:1560]):
            assert cs[0]==str(i+1);parts=cs[1].split(',');assert len(parts)==2,(i,cs)
            for part,value in zip(['probe 1: A-1251667.0','probe 2: A-1287128.0'],parts):emit(cs[0],part,value,i,0,1,i)
        assert len(emitted)+len(missing)+len(ambiguous)==3120
    m=json.loads((ROOT/'manifest.private.json').read_text());selected=next(r for r in m['selected'] if r['patent']==pat);e=json.loads(Path(selected['environment_path']).read_text());organism=e['metadata']['organism'];wanted_parts=sorted({r['assay_part'] for r in emitted}) if pat=='US9302989' else [organism]
    truth=json.loads((ROOT/pat/'ground-truth.private.json').read_text());by=defaultdict(list)
    for r in truth:by[r['node_id']].append(r)
    groups={part:defaultdict(list) for part in wanted_parts}
    for r in emitted:
        if r['assay_part'] in groups:groups[r['assay_part']][r['compound']].append(r)
    comparisons=[]
    for node,recs in by.items():
        aliases=sorted({a for r in recs for a in r['compound_aliases']});expected=[]
        for r in recs:
            n=numeric(r['database_value_text']);expected.append(dict(value=str(n[1]),relation=n[0],unit=r['unit']))
        choices=[]
        for part,found in groups.items():
            cand=[r for a in aliases for r in found.get(a,[])];p=pactivity(cand);pv=recs[0]['node_measurement']['p_activity'];same=bool(aliases) and all(a in found for a in aliases) and signatures(cand)==signatures(expected)
            aggregate=(p is not None and pv is not None and abs(p-pv)<1e-12) or (bool(cand) and p is None and pv is None and any(r['relation']!='=' for r in cand))
            choices.append(dict(part=part,value_set_exact=same,aggregate_exact=aggregate,source_values_nM=[(rel,str(v)) for rel,v in signatures(cand)]))
        comparisons.append(dict(node_id=node,aliases=aliases,requested_organism=organism,database_values_nM=[(rel,str(v)) for rel,v in signatures(expected)],assay_comparisons=choices))
    out=ROOT/'supplements'/pat;out.mkdir(parents=True,exist_ok=True);save(out/'measurements.json',emitted);save(out/'missing.json',missing);save(out/'ambiguous.json',ambiguous);save(out/'node-comparisons.json',comparisons)
    with (out/'measurements.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(emitted[0]));w.writeheader();w.writerows(emitted)
    summary=dict(patent=pat,status='validated_deterministic_supplement',new_model_calls=0,original_agent_status=report['status'],numeric_occurrences=len(emitted),part_counts=dict(Counter(r['assay_part'] for r in emitted)),missing_count=len(missing),ambiguous_count=len(ambiguous),requested_organism_from_frozen_metadata=organism,environment_compounds=len(comparisons),per_assay_exact_values_and_aggregate={part:sum(any(x['part']==part and x['value_set_exact'] and x['aggregate_exact'] for x in r['assay_comparisons']) for r in comparisons) for part in wanted_parts},at_least_one_assay_exact_values_and_aggregate=sum(any(x['value_set_exact'] and x['aggregate_exact'] for x in r['assay_comparisons']) for r in comparisons),tables_sha256=sha(ts_path),original_interpretation_sha256=sha(ip),parser_sha256=sha(Path(__file__)),baseline_changed=False,notes=['Original source-only request provided target name and endpoint, but not organism; organism is used only for separate evaluator comparison.','Original agent outcome and primary 100-run score remain unchanged. Separate assay matches are diagnostic, not a value-based choice of intended assay.','Printed unusual values retained. Ambiguous decimal punctuation is left unresolved rather than silently normalized.'])
    save(out/'summary.json',summary);(out/'parser.py').write_text(Path(__file__).read_text());print(json.dumps(summary,indent=2))

if __name__=='__main__':
    for pat in PATS:one(pat)
