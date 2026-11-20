"""Attach reconciled measured labels to a structure-only, fixed-core series graph."""
import argparse
import json
import math
import statistics
from pathlib import Path
from medchem_env.graph import graph_metrics,validate_reconstructions

ROOT=Path(__file__).resolve().parent

def measurement(rows):
    # Same extracted structure can conceal two distinct unresolved isomers. Only
    # repeated measurements of the SAME source compound are eligible to aggregate.
    if len({r['source_compound_id'] for r in rows})>1:
        return None,'multiple_source_compound_ids_for_one_structure'
    unique={ (r['source_compound_id'],r['value'],r['relation'],r['exact']):r for r in rows }
    usable=list(unique.values())
    exact=[r['p_activity'] for r in usable if r['exact']]
    lower=[];upper=[]
    for r in usable:
        if not r['exact'] and r['relation'] in ['>','>=','<','<=']:
            p=(9 if r['unit']=='nM' else 6)-math.log10(r['value'])
            (upper if r['relation'].startswith('>') else lower).append(p)
    lo=max(lower) if lower else None;hi=min(upper) if upper else None
    if lo is not None and hi is not None and lo>hi:return None,'contradictory_censoring_bounds'
    if exact and max(exact)-min(exact)>1:return None,'repeated_exact_values_disagree_by_more_than_1_log10'
    value=statistics.median(exact) if exact else None
    if value is not None and ((lo is not None and value<lo) or (hi is not None and value>hi)):
        return None,'exact_value_conflicts_with_censoring_bound'
    if value is None and lo is None and hi is None:return None,'no_exact_value_or_explicit_bound'
    r=usable[0]
    provenance=[]
    for row in rows:
        provenance.append({k:v for k,v in row.items() if k in ['source_file','source_line','source_url','source_compound_id','value','unit','relation','exact','semiquant','ci_lower_um','ci_upper_um','hill_slope','curve_class','structure_audit','value_audit']})
    result={'p_activity':value,'relation':'=' if value is not None else 'interval' if lo is not None and hi is not None else '>=' if lo is not None else '<=',
       'p_activity_lower':lo,'p_activity_upper':hi,'endpoint':r['endpoint'],
       'original_value':r['value'] if len(usable)==1 else None,'original_unit':r['unit'],
       'source_url':r['source_url'],'source_compound_id':r['source_compound_id'],
       'aggregation':'median of distinct exact log activities for the same source compound' if len(exact)>1 else 'single exact source value' if value is not None else 'explicit assay censoring bound; no point imputation',
       'source_records':provenance}
    return result,None

def build(pool_path,graph_path,out_path,title,target):
    pool=json.loads(pool_path.read_text());g=json.loads(graph_path.read_text())
    rows={r['id']:r for r in pool['records']};nodes=[];exclusions=[]
    for node in g['nodes']:
        selected=[rows[s] for s in node['source_ids'] if s in rows]
        if not selected:
            exclusions.append({'node_id':node['id'],'reason':'no_source_measurements'});continue
        m,reason=measurement(selected)
        if reason:exclusions.append({'node_id':node['id'],'reason':reason,'source_ids':node['source_ids']});continue
        nodes.append({**node,'measurement':m,'additional_experimental_endpoints':[r['joint_experimental_endpoints'] for r in selected if 'joint_experimental_endpoints' in r]})
    keep={n['id'] for n in nodes};edges=[e for e in g['edges'] if e['source'] in keep and e['target'] in keep]
    metrics=graph_metrics(nodes,edges)
    if not metrics['components']:raise ValueError('No eligible graph component')
    # Keep ALL qualifying nodes in this audited series, including disconnected
    # ones, so private full-series vs reachable performance remains measurable.
    comp=metrics['components'][0];root=comp['structure_only_peripheral_root']
    others=sorted(comp['node_ids'],key=lambda n:(__import__('hashlib').sha256(('start:'+n).encode()).hexdigest()))
    starts=[root]+[n for n in others if n!=root][:4]
    meta={'title':title,'target':target,'assay':pool['records'][0].get('assay_description',pool.get('metadata',{}).get('assay')),
      'endpoint':pool['records'][0]['endpoint'],'unit':pool['records'][0]['unit'],
      'objective':'Maximize experimentally measured pActivity; preserve censored failures without point imputation.',
      'source_type':pool['source'],'chronology_status':'Synthetic graph replay; historical result-availability order is not established.',
      'source_pool_id':pool['pool_id'],'source_pool_record_count':len(pool['records']),
      'seed_policy':'First root is lexicographically tie-broken graph-peripheral root; four sensitivity roots chosen by fixed hash of structure ID. No assay magnitudes used.',
      'graph_rules':g['rules'],'series_audit':g.get('series_audit',{}),'assay_contexts':pool.get('assay_contexts',{}),
      'program_metadata':pool.get('program_metadata',{}),'qualification':pool.get('metadata',{}).get('structure_validation','Author-curated measured source export, exact row provenance retained.'),
      'known_limitations':['Final historical candidate catalog is visible through frontier topology; this can leak where chemists invested effort.','Graph paths are synthetic selection histories, not synthesis routes or original human decisions.','Only primary potency is revealed/rewarded in this pilot; joint source endpoint records remain provenance.','Public data may have appeared in model pretraining.']}
    out={'schema_version':'1.0','environment_id':out_path.stem,'metadata':meta,'nodes':nodes,'edges':edges,'starts':starts}
    out_path.parent.mkdir(exist_ok=True,parents=True);out_path.write_text(json.dumps(out,indent=2,allow_nan=False))
    audit={'environment_id':out_path.stem,'input_pool':str(pool_path),'input_graph':str(graph_path),
      'nodes':len(nodes),'exact_nodes':sum(n['measurement']['p_activity'] is not None for n in nodes),
      'censored_nodes':sum(n['measurement']['p_activity'] is None for n in nodes),
      'exclusions':exclusions,'metrics':metrics,'edge_validation':validate_reconstructions({'nodes':nodes,'edges':edges}),
      'source_rows_retained':sum(len(n['measurement']['source_records']) for n in nodes)}
    out_path.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps({k:v for k,v in audit.items() if k not in ['metrics','exclusions'] }|{'excluded_nodes':len(exclusions),'largest_component':comp['nodes'],'diameter':comp['diameter'],'starts':starts}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--title',required=True);p.add_argument('--target',required=True);a=p.parse_args();build(a.pool,a.graph,a.output,a.title,a.target)
