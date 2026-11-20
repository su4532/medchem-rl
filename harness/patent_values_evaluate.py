"""Independent post-run source integrity and environment-value reconstruction."""
from collections import Counter, defaultdict
import csv, json, math, statistics
from decimal import Decimal
from pathlib import Path
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parent/'patent-values-astra-20261113-v2'
FACTORS={'nM':Decimal(1),'uM':Decimal(1000),'mM':Decimal(1000000),'M':Decimal(1000000000)}

def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def nm(row):return Decimal(str(row['value']))*FACTORS[row['unit']]
def signatures(rows):return sorted(set((r['relation'],nm(r)) for r in rows))
def pactivity(rows):
    if not rows or any(r['relation']!='=' for r in rows):return None
    return statistics.median(sorted(set(9-math.log10(float(nm(r))) for r in rows)))

def controls():
    a=dict(value='10',unit='nM',relation='=')
    b=dict(value='0.01',unit='uM',relation='=')
    assert signatures([a])==signatures([b])
    assert signatures([a])!=signatures([dict(a,relation='>')])
    assert signatures([a])!=signatures([dict(a,value='10.0001')])
    assert signatures([a,a])==signatures([a])
    assert pactivity([a,a,dict(a,value='100')])==7.5
    assert pactivity([dict(a,relation='>')]) is None

def run():
    controls();manifest=json.loads((ROOT/'manifest.private.json').read_text());summaries=[];exceptions=[]
    for selected in manifest['selected']:
        d=ROOT/selected['patent'];result=json.loads((d/'result.json').read_text());assert result['status']=='complete'
        extra=json.loads((d/'extractions.json').read_text());rows=[r for e in extra.values() for r in e['rows']]
        # Reparse the original HTML independently of the agent's table tool.
        soup=BeautifulSoup((d/'public/patent.html').read_bytes(),'html.parser')
        tables=[]
        for table in soup.select('section[itemprop="description"] table'):
            cells=[[c.get_text(' ',strip=True) for c in tr.find_all(['td','th'],recursive=False)] for tr in table.find_all('tr')]
            tables.append([r for r in cells if r])
        for ext in extra.values():
            cfg=ext['configuration']
            assert cfg['endpoint'].lower()==selected['endpoint'].split()[0].lower()
            for r in ext['rows']:
                cells=tables[r['table_index']][r['row_index']]
                assert cells[cfg['label_column']]==r['raw_label'] and cells[cfg['value_column']]==r['raw_value']
        source=defaultdict(list)
        for r in rows:source[r['compound']].append(r)
        assert all(len(v)==1 for v in source.values()),'Multiple source values for one alias need manual assay resolution'
        truth=json.loads((d/'ground-truth.private.json').read_text());groups=defaultdict(list)
        for t in truth:groups[t['node_id']].append(t)
        nodes=[]
        for node_id,records in groups.items():
            aliases=sorted({a for t in records for a in t['compound_aliases']})
            candidates=[r for a in aliases for r in source.get(a,[])]
            missing=[a for a in aliases if a not in source]
            expected=signatures(records);actual=signatures(candidates)
            database_p=records[0]['node_measurement']['p_activity'];source_p=pactivity(candidates)
            # No experimental-value tolerance: Decimal signatures must be exact.
            # Tolerance below only accommodates floating point log arithmetic.
            same_signatures=not missing and expected==actual
            same_p=source_p is not None and database_p is not None and abs(source_p-database_p)<1e-12
            status='exact_value_set_and_aggregate' if same_signatures and same_p else 'mismatch_or_mapping_unresolved'
            row=dict(patent=selected['patent'],node_id=node_id,compound_aliases=' | '.join(aliases),status=status,
                database_values_nM='; '.join(rel+str(v) for rel,v in expected),patent_values_nM='; '.join(rel+str(v) for rel,v in actual),
                database_pactivity=database_p,patent_reconstructed_pactivity=source_p,source_record_count=len(records),
                alias_mapping_ambiguous=any(len(t['compound_aliases'])>1 for t in records),
                source_rows='; '.join(f"table {r['table_index']} row {r['row_index']} column {r['value_column']}" for r in candidates))
            nodes.append(row)
            if status!='exact_value_set_and_aggregate' or row['alias_mapping_ambiguous']:exceptions.append(row)
        with (d/'environment-value-comparison.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(nodes[0]));w.writeheader();w.writerows(nodes)
        save(d/'environment-value-comparison.json',nodes)
        counts=Counter(r['status'] for r in nodes)
        summaries.append(dict(patent=selected['patent'],target=selected['target'],endpoint=selected['endpoint'],environment_compounds=len(nodes),
            matching_value_set_and_aggregate=counts['exact_value_set_and_aggregate'],mismatch_or_mapping_unresolved=counts['mismatch_or_mapping_unresolved'],
            matching_but_individual_alias_assignment_ambiguous=sum(r['status']=='exact_value_set_and_aggregate' and r['alias_mapping_ambiguous'] for r in nodes),
            extracted_patent_rows=len(rows),raw_database_source_records=len(truth),html_cells_verified=len(rows),token_usage=result['token_usage'],elapsed_seconds=result['elapsed_seconds']))
    save(ROOT/'verified-summary.json',dict(model='gpt-6-astra',requested_reasoning_preset='ultra',offline_observed_wire_effort='xhigh',
        results=summaries,exceptions=exceptions,controls_passed=True,
        limitations=['This is patent-assisted extraction, not unaided model recall or independent experimental replication.',
            'The model selects the assay and columns; a deterministic extraction tool copies and parses the chosen source cells.',
            'Existing BindingDB patent aliases map source cells to environment compounds. Chemical structure identity was not independently redrawn or validated.',
            'Distinct concentration/inequality pairs must match exactly; the only tolerance is 1e-12 for floating point logarithms.',
            'Two purposively chosen patents do not establish accuracy across the full 100-environment panel.']))
    print(json.dumps(dict(results=summaries,exceptions=exceptions),indent=2))

if __name__=='__main__':run()
