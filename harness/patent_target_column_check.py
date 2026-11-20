"""Locate candidate source columns by compound identifier and numerical agreement.

This is a diagnostic, not automatic target adjudication. Preserve matched and
unmatched evidence; manually interpret table headers, units, and assay meaning.
"""
import collections,json,math,re
from pathlib import Path
from patent_target_probe_audit import ROOT,save

def num(s):
    # Replicate counts in KAT6A table are annotations, not part of Ki.
    s=re.sub(r'\s+\(\d+\)$','',s)
    s=s.strip().replace(',','').replace('−','-').replace('≤','<=').replace('≥','>=')
    m=re.fullmatch(r'([<>]=?|=)?\s*([+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?)',s)
    return (m[1] or '=',float(m[2])) if m else None

def labelnorm(s):
    return re.sub(r'^(?:Compound|Example|Cmpd\s+ID|Cpd\.?|Ex\.?\s*#?)\s+','',s.strip(),flags=re.I).strip()

def run():
    allrows=json.loads((ROOT/'private/original-source-rows.json').read_text());out=[]
    for r in json.loads((ROOT/'private/environments.json').read_text()):
        p=ROOT/'sources'/f"{r['patent']}.fulltables.json"
        if not p.exists():continue
        tables=json.loads(p.read_text())
        env=json.loads(Path(r['environment_path']).read_text())
        wanted={s.split(':')[1] for n in env['nodes'] for s in n['source_ids']}
        records=[]
        for source in allrows[str(r['index'])]:
            if source['reactant_set_id'] not in wanted:continue
            aliases=source['name'].split('::');alias=next((a for a in aliases if a.startswith(r['patent']+',')),None)
            if alias is None:continue
            label=labelnorm(alias.split(',',1)[1])
            val=next((num(source[k]) for k in ['ki','ic50','kd','ec50'] if source[k].strip()),None)
            if val:records.append(dict(label=label,value=val,record_id=source['reactant_set_id']))
        # All rows in the frozen environment, not unrelated rows of the source pool.
        labelmap=collections.defaultdict(list)
        for v in records:labelmap[v['label']].append(v)
        hits=collections.defaultdict(dict);denoms=collections.defaultdict(set)
        for ti,t in enumerate(tables):
            for rownum,cells in enumerate(t['rows']):
                for idcol,cell in enumerate(cells):
                    label=labelnorm(cell)
                    if label not in labelmap:continue
                    for v in labelmap[label]:
                        for valuecol,candidate in enumerate(cells):
                            if valuecol==idcol:continue
                            n=num(candidate)
                            if n is None:continue
                            for scale in ['nM','uM','pActivity']:
                                key=(ti,idcol,valuecol,scale)
                                denoms[key].add(v['record_id'])
                                x=n[1]
                                if scale=='uM':x*=1000
                                if scale=='pActivity':
                                    if abs(x)>30:continue
                                    x=10**(9-x)
                                if n[0]!=v['value'][0]:continue
                                if math.isclose(x,v['value'][1],rel_tol=.006,abs_tol=.00001):
                                    hits[key][v['record_id']]=dict(compound=label,source_value=candidate,
                                        recorded_value=v['value'],table_row=rownum,id_column=idcol,value_column=valuecol)
        candidates=[]
        for (ti,ic,vc,scale),examples in hits.items():
            if len(examples)<3:continue
            headers=[]
            for tt in tables[max(0,ti-1):ti+1]:
                headers.append(dict(table_index=tt['table_index'],first_rows=tt['rows'][:8]))
            candidates.append(dict(table_index=ti,id_column=ic,value_column=vc,unit_transform=scale,
                matches=len(examples),tested=len(denoms[(ti,ic,vc,scale)]),headers=headers,
                examples=list(examples.items())[:10],matched_record_ids=sorted(examples)))
        candidates.sort(key=lambda c:(-c['matches'],c['tested']-c['matches']))
        out.append(dict(index=r['index'],environment_id=r['environment_id'],recorded_target=r['recorded_target'],
             patent=r['patent'],environment_source_records=len(wanted),named_numeric_records=len(records),
             candidates=candidates[:12]))
    save(ROOT/'private/column-diagnostics.json',out)
    for r in out:
        print(r['index'],r['recorded_target'],r['named_numeric_records'],
            [(c['table_index'],c['value_column'],c['unit_transform'],c['matches'],c['tested']) for c in r['candidates'][:3]])

if __name__=='__main__':run()
