"""Compile Astra's documented mouse/rat wrapped-row interpretation without new model calls."""
import csv,json,hashlib
from collections import Counter,defaultdict
from decimal import Decimal
from pathlib import Path
from patent_all_low_evaluate import numeric,signatures,pactivity,sha,save
ROOT=Path(__file__).resolve().parent/'patent-all-low-20261113'
PAT='US10501411'

def run():
    source=ROOT/PAT/'public/tables.json';tables=json.loads(source.read_text());report_path=ROOT/'runs/low'/PAT/'interpretation.json';interpretation=json.loads(report_path.read_text())
    assert interpretation['status']=='unrecoverable' and 'SAME source column' in interpretation['report']
    assert tables[0]['rows'][1][1]=='Ki (μM)' and tables[0]['rows'][2]==['Example','mouse/rat']
    emitted=[];missing=[];label_rows=[];rows=tables[1]['rows'];i=0
    def emit(compound,species,fragment,source_row,label_row):
        n=numeric(fragment)
        if n is None:
            assert fragment.strip() in ['—','-','–'],(compound,species,fragment)
            missing.append(dict(compound=compound,species=species,raw_value=fragment,source_row=source_row,label_row=label_row));return
        emitted.append(dict(patent=PAT,compound=compound,target='Trace amine-associated receptor 1',species=species,endpoint='Ki',value=str(n[1]),relation=n[0],unit='uM',raw_fragment=fragment,raw_cell=rows[source_row][1],table_index=1,row_index=source_row,value_column=1,label_row=label_row,label_column=0,provenance='Deterministic supplement compiled from original Astra source interpretation; not an additional model extraction tool call'))
    while i<len(rows):
        cs=rows[i]
        if not any(x.strip() for x in cs):i+=1;continue
        assert len(cs)==2 and cs[0].isdigit() and '/' in cs[1],(i,cs)
        compound=cs[0];label_rows.append((compound,i));mouse,rat=cs[1].split('/',1);emit(compound,'Mus musculus',mouse,i,i)
        if rat.strip():emit(compound,'Rattus norvegicus',rat,i,i);i+=1
        else:
            assert i+1<len(rows) and rows[i+1][0]=='' and len(rows[i+1])==2
            emit(compound,'Rattus norvegicus',rows[i+1][1],i+1,i);i+=2
    assert len(emitted)==625 and Counter(r['species'] for r in emitted)==Counter({'Mus musculus':305,'Rattus norvegicus':320})
    assert Counter(r['species'] for r in missing)==Counter({'Mus musculus':19,'Rattus norvegicus':4})
    assert len(label_rows)==324 and {c for c,n in Counter(c for c,i in label_rows).items() if n>1}=={'134'}
    assert next(r for r in emitted if r['compound']=='318' and r['species']=='Mus musculus')['raw_fragment']=='12909'
    manifest=json.loads((ROOT/'manifest.private.json').read_text());sel=next(r for r in manifest['selected'] if r['patent']==PAT);env=json.loads(Path(sel['environment_path']).read_text());organism=env['metadata']['organism'];assert organism=='Rattus norvegicus'
    found=defaultdict(list)
    for r in emitted:
        if r['species']==organism:found[r['compound']].append(r)
    truth=json.loads((ROOT/PAT/'ground-truth.private.json').read_text());groups=defaultdict(list)
    for r in truth:groups[r['node_id']].append(r)
    comparisons=[]
    for node,rs in groups.items():
        aliases=sorted({a for r in rs for a in r['compound_aliases']});cand=[r for a in aliases for r in found.get(a,[])];expected=[]
        for r in rs:
            n=numeric(r['database_value_text']);expected.append(dict(value=str(n[1]),relation=n[0],unit=r['unit']))
        match=bool(aliases) and all(a in found for a in aliases) and signatures(cand)==signatures(expected)
        p=pactivity(cand);dbp=rs[0]['node_measurement']['p_activity'];aggregate=p is not None and dbp is not None and abs(p-dbp)<1e-12
        comparisons.append(dict(node_id=node,aliases=aliases,requested_organism=organism,value_set_exact=match,aggregate_exact=aggregate,source_values_nM=[(rel,str(v)) for rel,v in signatures(cand)],database_values_nM=[(rel,str(v)) for rel,v in signatures(expected)]))
    out=ROOT/'supplements'/PAT;out.mkdir(parents=True,exist_ok=True)
    save(out/'measurements.json',emitted);save(out/'missing.json',missing);save(out/'node-comparisons.json',comparisons)
    with (out/'measurements.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(emitted[0]));w.writeheader();w.writerows(emitted)
    summary=dict(patent=PAT,status='validated_deterministic_supplement',new_model_calls=0,original_agent_status=interpretation['status'],numeric_occurrences=625,unique_numeric_species_example_value_pairs=len({(r['species'],r['compound'],r['value'],r['relation']) for r in emitted}),original_prose_species_counts={'Mus musculus':306,'Rattus norvegicus':319},species_counts=dict(Counter(r['species'] for r in emitted)),missing_counts=dict(Counter(r['species'] for r in missing)),requested_organism_from_frozen_metadata=organism,environment_compounds=len(comparisons),exact_values_and_aggregate=sum(r['value_set_exact'] and r['aggregate_exact'] for r in comparisons),tables_sha256=sha(source),original_interpretation_sha256=sha(report_path),parser_sha256=sha(Path(__file__)),baseline_changed=False,notes=['Original source-only request provided target name and endpoint, but not organism; the environment organism is used only for this separate evaluator comparison.','This mechanical supplement does not change the original model outcome or the primary 100-run agreement score.','Example 134 duplicate source rows and the printed 12909 mouse value were preserved.','Independent parser corrects the model prose species counts: 305 mouse and 320 rat numeric occurrences, totaling the correctly reported 625.'])
    save(out/'summary.json',summary);(out/'parser.py').write_text(Path(__file__).read_text());print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
