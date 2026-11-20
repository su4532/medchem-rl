"""Build all source/assay-compatible, fixed-core measured selection environments.

Every source row is accounted for. No compound is chosen by potency. Singletons
and unsupported identities remain in extraction/disposition artifacts. Small
connected series are retained and flagged rather than silently size-filtered.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import gzip
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'pilot'))
import networkx as nx
import rdkit
from rdkit import Chem, RDLogger
from medchem_env.graph import build_graph,graph_metrics,normalize_structure,canonical_structure,heavy_atoms
from medchem_env.series import infer_common_core,filter_series
from medchem_env.runtime import MeasuredPool
from medchem_env import graph as graph_module
from fragment_cache import install as install_fragment_cache
from ingest_curated import source_condition_quality

install_fragment_cache(graph_module,ROOT/'data'/'fragment_cache.sqlite')

VERSION='bindingdb-environments-v5'
FILTER_TIMEOUTS=(10,60,180)

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False));tmp.replace(path)

def reconcile(rows):
    """Same source identity only. Keep bounds and every original record."""
    if len({r['source_compound_id'] for r in rows})!=1:
        return None,'multiple_source_compound_ids_for_one_structure'
    exact=[];lower=[];upper=[]
    for r in rows:
        value=r.get('value');unit=r.get('unit');relation=r.get('relation')
        if value is None or not math.isfinite(float(value)) or float(value)<=0:
            return None,'invalid_measurement'
        exponent={'nM':9,'uM':6,'µM':6,'μM':6,'mM':3,'M':0,'pM':12}.get(unit)
        if exponent is None:return None,'unsupported_unit'
        p=exponent-math.log10(float(value))
        if r.get('exact') and relation=='=':
            if r.get('p_activity') is None or abs(p-r['p_activity'])>1e-8:return None,'source_pactivity_conversion_mismatch'
            exact.append(p)
        elif relation in ['>','>=']:upper.append(p)
        elif relation in ['<','<=']:lower.append(p)
        else:return None,'unsupported_measurement_relation'
    lo=max(lower) if lower else None;hi=min(upper) if upper else None
    lower_strict=any(r['relation']=='<' and abs(({'nM':9,'uM':6,'µM':6,'μM':6,'mM':3,'M':0,'pM':12}[r['unit']]-math.log10(float(r['value'])))-(lo if lo is not None else math.inf))<1e-10 for r in rows)
    upper_strict=any(r['relation']=='>' and abs(({'nM':9,'uM':6,'µM':6,'μM':6,'mM':3,'M':0,'pM':12}[r['unit']]-math.log10(float(r['value'])))-(hi if hi is not None else math.inf))<1e-10 for r in rows)
    if lo is not None and hi is not None and (lo>hi or (lo==hi and (lower_strict or upper_strict))):return None,'contradictory_censoring_bounds'
    if exact and max(exact)-min(exact)>1:return None,'replicate_disagreement_over_1_log10'
    if any((lo is not None and (v<lo or (v==lo and lower_strict))) or (hi is not None and (v>hi or (v==hi and upper_strict))) for v in exact):
        return None,'replicate_conflicts_with_censoring_bound'
    unique=sorted(set(exact));value=statistics.median(unique) if unique else None
    return {'p_activity':value,'relation':'=' if value is not None else 'interval' if lo is not None and hi is not None else ('>' if lower_strict else '>=') if lo is not None else ('<' if upper_strict else '<='),
            'p_activity_lower':lo,'p_activity_upper':hi,'p_activity_lower_strict':lower_strict,'p_activity_upper_strict':upper_strict,'endpoint':rows[0]['endpoint'],
            'original_value':rows[0]['value'] if len(rows)==1 else None,'original_unit':rows[0]['unit'],
            'source_compound_id':rows[0]['source_compound_id'],'source_url':rows[0].get('source_url'),
            'aggregation':'median of distinct exact log activities for the same source compound' if len(unique)>1 else 'single exact source value' if value is not None else 'explicit assay censoring bound; no point imputation',
            'source_records':copy.deepcopy(rows)},None

def propose_core(nodes):
    proposal=infer_common_core(nodes,timeout_seconds=3)
    if not proposal.get('core_smarts'):return None,proposal
    mol=Chem.MolFromSmarts(proposal['core_smarts'])
    if mol is None:return None,proposal
    # Never retain an atom from a partially represented ring as a faux side chain.
    rw=Chem.RWMol(mol)
    for i in sorted(proposal['partial_ring_core_atom_indices'],reverse=True):rw.RemoveAtom(i)
    parts=Chem.GetMolFrags(rw.GetMol(),asMols=True,sanitizeFrags=False)
    if not parts:return None,proposal
    core=max(parts,key=lambda m:m.GetNumAtoms())
    if core.GetNumAtoms()<3:return None,proposal
    proposal['disconnected_core_components']=len(parts)
    proposal['qualified_core_atoms']=core.GetNumAtoms()
    return Chem.MolToSmarts(core),proposal

def fallback_cores(graph):
    """Source-independent exact cores for components without a usable global core."""
    candidates=defaultdict(set)
    for edge in graph['edges']:
        for w in edge['edit'].get('witnesses',[]):
            mol=Chem.MolFromSmiles(w['shared_core'])
            rw=Chem.RWMol(mol)
            for a in sorted([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()==0],reverse=True):rw.RemoveAtom(a)
            core=rw.GetMol()
            try:Chem.SanitizeMol(core)
            except Exception:continue
            if core.GetNumAtoms()<3:continue
            smarts=Chem.MolToSmarts(core)
            candidates[smarts].update([edge['source'],edge['target']])
    out=[]
    for core,ids in sorted(candidates.items(),key=lambda kv:(-len(kv[1]),kv[0])):
        out.append((core,sorted(ids)))
    return out

def subgraph(g,ids):
    keep=set(ids)
    return {**{k:v for k,v in g.items() if k not in ['nodes','edges','metrics']},
            'nodes':[n for n in g['nodes'] if n['id'] in keep],
            'edges':[e for e in g['edges'] if e['source'] in keep and e['target'] in keep]}

def connected(g):
    net=nx.Graph();net.add_nodes_from(n['id'] for n in g['nodes']);net.add_edges_from((e['source'],e['target']) for e in g['edges'])
    return sorted((sorted(c) for c in nx.connected_components(net)),key=lambda x:(-len(x),x[0]))

def emit(pool,graph,ids,core_proposal,source_series,ordinal):
    g=subgraph(graph,ids);series=copy.deepcopy(g['series_audit']);keep=set(ids)
    series['R_group_rows']={k:v for k,v in series['R_group_rows'].items() if k in keep}
    series['retained_nodes']=len(ids);series['retained_edges']=len(g['edges']);series['reconstruction_verified_nodes']=len(ids)
    g['series_audit']=series
    metrics=graph_metrics(g['nodes'],g['edges']);component=metrics['components'][0]
    eid=pool['pool_id']+'__'+hashlib.sha256(json.dumps([source_series,series['core_smarts'],ids],separators=(',',':')).encode()).hexdigest()[:12]
    roots=[component['structure_only_peripheral_root']]
    roots += [n for n in sorted(ids,key=lambda n:hashlib.sha256(('start:'+n).encode()).hexdigest()) if n not in roots][:4]
    meta=pool.get('metadata',{})
    exact=[n['measurement']['p_activity'] for n in g['nodes'] if n['measurement']['p_activity'] is not None]
    limitations=['Synthetic graph replay; historical human experimental order is not established.',
        'Candidate-pool membership and graph topology encode historical selection; activity labels are hidden until queried.',
        'Source provenance is retained; automated chemical qualification is not independent remeasurement.',
        'Scaffold proposal is algorithmic; source-defined series labels are retained when available.']
    out={'schema_version':'1.0','environment_id':eid,'metadata':{
          'title':str(meta.get('target','Unspecified target'))+' / '+str(meta.get('endpoint','potency')),
          'target':meta.get('target'),'organism':meta.get('organism'), 'variant':meta.get('variant'),
          'assay':meta.get('assay'),'assay_description':meta.get('assay_description'),
          'endpoint':meta.get('endpoint'),'unit':meta.get('unit',g['nodes'][0]['measurement']['original_unit']),
          'objective':'Select measured compounds to improve best observed exact pActivity; retain bounds without point imputation.',
          'optimization_role':'unassigned; assay potency is not automatically therapeutic lead quality',
          'source_type':pool['source'],'source_pool_id':pool['pool_id'],'source_metadata':meta,
          'source_series':source_series,'chronology_status':'Synthetic graph replay; true assay-result availability chronology unknown.',
          'graph_rules':g['rules'],'series_audit':series,'core_proposal':core_proposal,
          'qualification':'automated_structure_and_assay_grouping; pending_independent_environment_audit',
          'known_limitations':limitations,'builder_version':VERSION,
          'program_group':meta.get('document') or meta.get('grouping',{}).get('publication') or meta.get('collection_id') or pool['pool_id'],
          'fitness_flags':{'at_least_50_nodes':len(ids)>=50,'at_least_100_nodes':len(ids)>=100,
             'exact_node_count':len(exact),'censored_node_count':len(ids)-len(exact),
             'has_exact_potency_variation':len(set(exact))>=2,
             'pactivity_range':max(exact)-min(exact) if exact else None}},
          'nodes':g['nodes'],'edges':g['edges'],'starts':roots}
    MeasuredPool(out)
    save(ROOT/'environments'/(eid+'.json'),out)
    return {'environment_id':eid,'file':'environments/'+eid+'.json','nodes':len(ids),'edges':len(g['edges']),
            'diameter':component.get('diameter'),'exact_nodes':len(exact),'censored_nodes':len(ids)-len(exact),
            'source_series':source_series,'core_atoms':series['core_atoms'],'core_search_complete':core_proposal.get('search_complete')}

def process(path_string):
    RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
    path=Path(path_string);pool=json.loads(path.read_text());pid=pool['pool_id']
    output=ROOT/'reports'/'pool_builds'/(pid+'.json');sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if output.exists():
        old=json.loads(output.read_text())
        if old.get('input_sha256')==sha and old.get('builder_version')==VERSION and old.get('status')=='complete' and all((ROOT/e['file']).exists() for e in old['environments']):return old
        for e in old.get('environments',[]):
            oldpath=ROOT/e['file']
            if oldpath.exists():oldpath.unlink()
    # An interrupted worker may have emitted files before saving its final report.
    # Only this pool's generated files are replaced; source evidence is retained.
    for incomplete in (ROOT/'environments').glob(pid+'__*.json'):
        incomplete.unlink()
    started=time.time();report={'pool_id':pid,'input_file':str(path.relative_to(ROOT)),'input_sha256':sha,'builder_version':VERSION,
        'source':pool['source'],'source_rows':len(pool['records']),'environments':[],'exclusions':[],'series_attempts':[],
        'computational_failures':[],'status':'running','filter_timeout_budgets_seconds':list(FILTER_TIMEOUTS)}
    source_groups=defaultdict(list)
    metadata=pool.get('metadata',{})
    grouping=metadata.get('grouping',{})
    condition_issue=source_condition_quality({'pH':metadata.get('pH',grouping.get('pH','')),
        'temperature_c':metadata.get('temperature_c',grouping.get('temperature',''))})
    for r in pool['records']:
        issue=condition_issue or None
        if 'missing_assay' in pool.get('metadata',{}).get('qualification',''):
            issue='missing_explicit_assay_identity'
        for field in ['structure_qualification','cross_source_structure_discrepancy','cross_source_discrepancy','unit_qualification','source_condition_qualification']:
            if r.get(field):issue=field+': '+str(r[field])
        if issue:
            report['exclusions'].append({'reason':'source_qualification_quarantine','detail':issue,'source_ids':[r['id']]})
            continue
        if '.' in r['smiles'].split('|')[0]:
            try:
                _,normalization=normalize_structure(r['smiles'])
                if normalization['largest_fragment_size_tie']:
                    report['exclusions'].append({'reason':'ambiguous_equal_size_parent_fragments','source_ids':[r['id']]})
                    continue
            except (ValueError,RuntimeError):
                pass  # The ordinary graph parser records invalid structures below.
        s=r.get('chemical_series')
        source_groups[str(s) if s is not None and str(s).strip() else 'unspecified'].append(r)
    for source_series,records in sorted(source_groups.items()):
        repeated=[rid for rid,count in Counter(r['id'] for r in records).items() if count>1]
        if repeated:
            report['exclusions'].append({'source_series':source_series,'reason':'duplicate_input_record_ids_require_source_repair','source_ids':repeated})
            continue
        try:
            g=build_graph([{'id':r['id'],'smiles':r['smiles']} for r in records],compute_metrics=False)
        except Exception as exc:
            report['computational_failures'].append({'source_series':source_series,'stage':'graph_construction','detail':repr(exc),'source_ids':[r['id'] for r in records]});continue
        report.setdefault('structure_exclusions',[]).extend(g['exclusions'])
        rows_by_id={r['id']:r for r in records};nodes=[]
        for node in g['nodes']:
            rows=[rows_by_id[s] for s in node['source_ids']]
            measurement,reason=reconcile(rows)
            if reason:
                report['exclusions'].append({'node_id':node['id'],'reason':reason,'source_ids':node['source_ids']});continue
            molecule=Chem.MolFromSmiles(node['smiles'])
            potential=Chem.FindMolChiralCenters(molecule,includeUnassigned=True,useLegacyImplementation=False)
            node['identity_flags']={'unspecified_tetrahedral_centers':sum(label=='?' for _,label in potential),
                                    'enhanced_stereo':bool(molecule.GetStereoGroups())}
            node['measurement']=measurement;nodes.append(node)
        g['nodes']=nodes;keep={n['id'] for n in nodes};g['edges']=[e for e in g['edges'] if e['source'] in keep and e['target'] in keep]
        raw_graph_path=ROOT/'graphs'/(pid+'__'+hashlib.sha256(source_series.encode()).hexdigest()[:8]+'.json.gz')
        with gzip.open(raw_graph_path,'wt') as stream:json.dump(g,stream,separators=(',',':'),allow_nan=False)
        report.setdefault('raw_graphs',[]).append(str(raw_graph_path.relative_to(ROOT)))
        retained=set()
        for c_index,ids in enumerate(connected(g)):
            if len(ids)<2:continue
            local=subgraph(g,ids)
            try:core,proposal=propose_core(local['nodes'])
            except Exception as exc:
                core=None;proposal={'error':repr(exc),'search_complete':False}
                report['computational_failures'].append({'source_series':source_series,'component':c_index,'stage':'core_proposal','detail':repr(exc)})
            proposals=[(core,ids,proposal)] if core else []
            proposals += [(c,ci,{**proposal,'fallback':'exact_shared_local_edit_cores_for_unrepresented_nodes'})
                          for c,ci in fallback_cores(local) if c!=core]
            accepted_edges=0
            for proposal_index,(candidate_core,core_ids,candidate_proposal) in enumerate(proposals):
                if candidate_proposal.get('fallback') and not set(core_ids)-retained:
                    continue
                attempt={'source_series':source_series,'component':c_index,'nodes':len(core_ids),'core_smarts':candidate_core,'proposal':candidate_proposal}
                filtered=None
                for timeout in FILTER_TIMEOUTS:
                    try:
                        filtered=filter_series(local,candidate_core,node_ids=core_ids,compute_metrics=False,timeout_seconds=timeout,
                                               series_name=pid+':'+source_series)
                        attempt['successful_timeout_budget']=timeout
                        break
                    except Exception as exc:
                        attempt.setdefault('failed_tries',[]).append({'timeout_seconds':timeout,'detail':repr(exc)})
                        if 'tim' not in str(exc).lower() and 'incomplete' not in str(exc).lower():break
                if filtered is None:
                    attempt['error']=attempt['failed_tries'][-1]['detail']
                    report['computational_failures'].append({'source_series':source_series,'component':c_index,
                        'stage':'fixed_core_decomposition','core_smarts':candidate_core,'detail':attempt['error']})
                    report['series_attempts'].append(attempt)
                    continue
                try:
                    attempt['node_exclusions']=filtered['series_audit']['node_exclusions']
                    attempt['edge_rejection_counts']=filtered['series_audit']['edge_rejection_counts']
                    for component in connected(filtered):
                        if len(component)<2:continue
                        record=emit(pool,filtered,component,candidate_proposal,source_series,len(report['environments']))
                        report['environments'].append(record);retained.update(component);accepted_edges+=record['edges']
                except Exception as exc:
                    attempt['error']=repr(exc)
                    report['computational_failures'].append({'source_series':source_series,'component':c_index,'stage':'environment_emission','detail':repr(exc)})
                report['series_attempts'].append(attempt)
            if not accepted_edges:
                report['exclusions'].append({'component':c_index,'source_series':source_series,'node_ids':ids,
                    'reason':'no_fixed_core_single_site_component','proposal':proposal})
        report.setdefault('unrepresented_normalized_nodes',[]).extend(
            {'node_id':n['id'],'source_ids':n['source_ids'],'edit_exclusion_reason':n.get('edit_exclusion_reason'),
             'reason':'no_qualified_connected_series'} for n in g['nodes'] if n['id'] not in retained)
        report.setdefault('normalization',[]).append({'source_series':source_series,'input_rows':len(records),
            'valid_measured_nodes':len(nodes),'local_edges':len(g['edges']),'represented_nodes':len(retained)})
    report['status']='needs_retry' if report['computational_failures'] else 'complete';report['seconds']=time.time()-started;save(output,report)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',action='append');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int);p.add_argument('--match');p.add_argument('--minimum-source-ids',type=int,default=1)
    p.add_argument('--order',choices=['source','largest-first'],default='source')
    p.add_argument('--run-name',default='build');a=p.parse_args()
    paths=[]
    for directory in a.input_dir or ['data/pools','data/curated_pools']:
        for f in sorted((ROOT/directory).glob('*.json')):
            if a.match and a.match not in f.stem:continue
            if a.minimum_source_ids>1:
                d=json.loads(f.read_text())
                if len({r['source_compound_id'] for r in d['records']})<a.minimum_source_ids:continue
            paths.append(str(f))
    if a.order=='largest-first':paths.sort(key=lambda path:(-Path(path).stat().st_size,path))
    if a.limit:paths=paths[:a.limit]
    producer_paths=[Path(__file__),ROOT/'src'/'fragment_cache.py',ROOT/'src'/'ingest_curated.py',
                    ROOT.parent/'pilot'/'medchem_env'/'graph.py',ROOT.parent/'pilot'/'medchem_env'/'series.py',
                    ROOT.parent/'pilot'/'medchem_env'/'runtime.py']
    manifest={'builder_version':VERSION,'inputs':paths,'parameters':vars(a),'started_at':time.time(),
        'software':{'python':sys.version,'rdkit':rdkit.__version__,'networkx':nx.__version__},
        'producer_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in producer_paths}}
    save(ROOT/'reports'/(a.run_name+'_manifest.json'),manifest)
    statuses=Counter();unresolved=[]
    with (ROOT/'reports'/(a.run_name+'_progress.jsonl')).open('a') as log, concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as executor:
        futures={executor.submit(process,path):path for path in paths}
        for index,f in enumerate(concurrent.futures.as_completed(futures),1):
            try:
                result=f.result();item={'pool_id':result['pool_id'],'status':result['status'],'environments':len(result['environments']),
                    'nodes':sum(e['nodes'] for e in result['environments']),'seconds':result['seconds']}
            except Exception as exc:item={'input':futures[f],'status':'error','error':repr(exc)}
            statuses[item['status']]+=1
            if item['status']!='complete':unresolved.append({**item,'input':futures[f]})
            log.write(json.dumps(item)+'\n');log.flush()
            if index%25==0 or item['status']!='complete':print(json.dumps({'completed':index,'total':len(paths),**item}),flush=True)
    manifest.update(finished_at=time.time(),statuses=dict(statuses),unresolved=unresolved)
    save(ROOT/'reports'/(a.run_name+'_manifest.json'),manifest)
    return 1 if unresolved else 0

if __name__=='__main__':raise SystemExit(main())
