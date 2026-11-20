#!/usr/bin/env python3
"""Render a small diverse selection from the strictly audited catalog.

Reuses pilot/inspect_environments.py drawing and interactive curator template.
No policy/model calls, no embedded baseline results from earlier pilot tasks.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
from audit_evidence import resolve_audit
ROOT=Path(__file__).resolve().parents[1]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def source_notice_text(row):
 notices=row.get('source_review_notices',row.get('source_review_holds',[]))
 return ' | '.join(('Recommendation held: ' if notice.get('exclude_from_reward_recommendation') else 'Source qualification: ')+notice.get('reason',notice.get('status','')) for notice in notices) or None
def source_validation_text(row):
 check=row.get('source_validation',{})
 label=check.get('display_label') or ('Numeric values, units, and aliases checked; selected drawings checked' if check.get('numeric_alias_unit_audit') else 'Scoped source review; see source review notices' if row.get('source_review_notices') else 'Original source not individually audited')
 if 'represented_original_structure_spot_checks' in check:
  count=len(check['represented_original_structure_spot_checks'])
  label='Source-assay review: '+label+f'; {count} of those original-drawing spot checks lie in this environment'
 return label
def verify_global_evidence(root,catalog):
 hold=root/'reports/catalog_source_review_overrides.json';holdraw=hold.read_bytes() if hold.exists() else b'{}'
 if sha(holdraw)!=catalog['source_review_overrides_sha256']:raise ValueError('Source-review holds changed; regenerate catalog.')
 if sha((root/'reports/provenance_groups.json').read_bytes())!=catalog['provenance_sha256']:raise ValueError('Provenance mapping changed; regenerate catalog.')
 for item in catalog.get('source_validation_evidence',[]):
  if sha((root/item['file']).read_bytes())!=item['sha256']:raise ValueError('Source validation evidence changed; regenerate catalog.')
def select(rows,limit,max_nodes,include=()):
 rows=[r for r in rows if r['nodes']<=max_nodes and not r.get('source_review_required') and r.get('exact_nodes',0)>=2 and r.get('pactivity_range',0)>0]
 def score(r):return (r['potential_sequential_training'],r['nodes']>=50,r['diameter'] or 0,r['exact_nodes'],r['nodes'])
 rows.sort(key=score,reverse=True);chosen=[];used_groups=set()
 if len(set(include))>limit:raise ValueError('Requested environments exceed display limit.')
 for eid in include:
  row=next((r for r in rows if r['environment_id']==eid),None)
  if row is None:raise ValueError('Requested environment is absent from eligible current audited catalog: '+eid)
  if row['provenance_group'] in used_groups:raise ValueError('Requested environments overlap a provenance group.')
  chosen.append(row);used_groups.add(row['provenance_group'])
 # First preserve available source-type diversity, then add different programs.
 for source in sorted({r['source'] for r in rows}):
  if any(r['source']==source for r in chosen):continue
  eligible=[r for r in rows if r['source']==source and r['provenance_group'] not in used_groups]
  if source=='D3R_CSAR':eligible.sort(key=lambda r:(r.get('source_defined_series',False),score(r)),reverse=True)
  hit=eligible[0] if eligible else None
  if hit and len(chosen)<limit:chosen.append(hit);used_groups.add(hit['provenance_group'])
 for r in rows:
  if len(chosen)>=limit:break
  if r['provenance_group'] not in used_groups:chosen.append(r);used_groups.add(r['provenance_group'])
 return chosen

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--limit',type=int,default=6);p.add_argument('--max-nodes',type=int,default=1200);p.add_argument('--include',action='append',default=[],help='Pin a current audited eligible environment; all source holds and display limits still apply.');p.add_argument('--output',type=Path);a=p.parse_args();root=a.root.resolve()
 catalog_path=root/'reports/environment_catalog.json';catalog_raw=catalog_path.read_bytes();catalog=json.loads(catalog_raw);verify_global_evidence(root,catalog);chosen=select(catalog['environments'],a.limit,a.max_nodes,a.include)
 spec=importlib.util.spec_from_file_location('pilot_curator_inspector',root.parent/'pilot/inspect_environments.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
 data=[];retained=[];skipped=[];validator_hash=sha((root/'src/validate_environments.py').read_bytes())
 for row in chosen:
  try:
   env_raw=(root/row['environment_file']).read_bytes();audit_raw=(root/row['audit_file']).read_bytes();pool_raw=(root/row['pool_file']).read_bytes();report_raw=(root/'reports/pool_builds'/(row['pool_id']+'.json')).read_bytes()
   if sha(env_raw)!=row['environment_sha256'] or sha(audit_raw)!=row['audit_sha256'] or sha(pool_raw)!=row['pool_sha256'] or sha(report_raw)!=row['build_report_sha256'] or validator_hash!=catalog['validator_sha256']:raise ValueError('catalog evidence changed; regenerate catalog')
   audit_resolution=resolve_audit(root,environment_file=row['environment_file'],pool_file=row['pool_file'],report_file='reports/pool_builds/'+row['pool_id']+'.json',audit_file=row['audit_file'],version=catalog['builder_version'],expected=row.get('audit_resolution'))
   env=base.load_environment(root/row['environment_file']);env['metadata']['catalog_review']=row
   env['metadata']['builder_qualification']=env['metadata'].get('qualification')
   env['metadata']['qualification']='Independent automated chemistry, measurement, and runtime audits passed for these bytes; source semantic review remains incomplete.'
   if audit_resolution['mode']!='canonical':env['metadata']['qualification']='Composite audit evidence: original chemistry/runtime passed, and an explicitly approved full measurement replay passed. The original baseline measurement audit remains failed; its original errors and supplemental evidence are retained in catalog_review. Source semantic review remains separate.'
   sourcecheck=row.get('source_validation',{})
   if sourcecheck.get('display_label'):
    env['metadata']['qualification']+=' '+sourcecheck.get('qualification','')
   elif sourcecheck.get('numeric_alias_unit_audit'):
    env['metadata']['qualification']+=' Original numeric values, units, and aliases were audited; only selected chemical drawings were checked. This is not a source-gold set.'
   env['metadata']['known_limitations']=list(env['metadata'].get('known_limitations',[]))+row.get('core_confidence',{}).get('warnings',[])
   core=row.get('core_confidence',{});fractions=[core.get(k) for k in ['minimum_core_fraction_of_molecule_heavy_atoms','median_core_fraction_of_molecule_heavy_atoms']]
   env['metadata']['catalog_display']={'source_validation':source_validation_text(row),
    'audit_evidence':audit_resolution['mode'].replace('_',' ')+'; original baseline '+('passed' if audit_resolution['baseline_passed'] else 'remains failed'),
    'original_measurement_errors':' | '.join(str(e) for e in audit_resolution['original_measurement_errors']) or None,
    'source_review_notices':source_notice_text(row),
    'source_target':sourcecheck.get('experimental_context',{}).get('target_isoform') or sourcecheck.get('experimental_context',{}).get('target'),
    'core_coverage':' / '.join(f'{x:.1%}' if x is not None else 'unavailable' for x in fractions),
    'series_confidence':core.get('series_confidence','unavailable').replace('_',' ')}
   env['metadata']['title']=env['metadata'].get('title',row['environment_id'])+' · '+row['source']+' · '+str(row['nodes'])+' compounds'
   data.append(env);retained.append(row)
  except (OSError,ValueError) as e:skipped.append({'environment_id':row['environment_id'],'reason':str(e)})
 payload=json.dumps({'environments':data,'results':[],'comparison':[]},ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
 template=base.TEMPLATE.replace('Experimental acquisition pilot','BindingDB curator selection').replace('Explore the chemical neighborhoods, inspect their source measurements, and examine how much room each starting point leaves for sequential decisions.','A small selection with current source hashes and successful independent chemistry, measurement, and runtime audits. Source-type diversity and declared structural/reward thresholds guide selection; these are candidates for review, not a gold standard.')
 template=template.replace("['Chronology',m.chronology_status]","['Provenance group',m.catalog_review?.provenance_group],['Sequential screen',m.catalog_review?.potential_sequential_training?'Passes declared thresholds':'Below one or more thresholds'],['Distinct exact pActivity values',m.catalog_review?.exact_unique_count],['Source validation',m.catalog_display?.source_validation],['Source review notices',m.catalog_display?.source_review_notices],['Source-specific target',m.catalog_display?.source_target],['Core atoms',m.catalog_review?.core_confidence?.core_heavy_atoms],['Core fraction (minimum / median)',m.catalog_display?.core_coverage],['Series confidence',m.catalog_display?.series_confidence],['Undefined tetrahedral stereo nodes',m.catalog_review?.undefined_tetrahedral_stereo_nodes],['Chronology',m.chronology_status]")
 template=template.replace("['pActivity lower',m.p_activity_lower],['pActivity upper',m.p_activity_upper]","['pActivity lower',m.p_activity_lower==null?undefined:(m.p_activity_lower_strict?'> ':'≥ ')+fmt(m.p_activity_lower)],['pActivity upper',m.p_activity_upper==null?undefined:(m.p_activity_upper_strict?'< ':'≤ ')+fmt(m.p_activity_upper)]")
 template=template.replace("['Provenance group',m.catalog_review?.provenance_group]","['Audit evidence',m.catalog_display?.audit_evidence],['Original measurement errors',m.catalog_display?.original_measurement_errors],['Provenance group',m.catalog_review?.provenance_group]")
 verify_global_evidence(root,catalog)
 output=a.output or root/'inspect_curated_selection.html';output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.html.tmp');tmp.write_text(template.replace('__DATA__',payload));tmp.replace(output)
 manifest={'created_at_unix':time.time(),'catalog_sha256':sha(catalog_raw),'builder_version':catalog['builder_version'],'validator_sha256':validator_hash,'selection_rule':'At most one environment per provenance group; retain explicitly requested eligible IDs, maximize remaining source-type diversity (prefer a source-defined D3R/CSAR series), then favor sequential-fitness screen, depth, exact count. Exclude source-review flagged rewards, constant/no exact rewards, and views above max_nodes. This is a curator display selection, not a train/eval split.','requested_environment_ids':a.include,'limit':a.limit,'max_nodes':a.max_nodes,'selected':retained,'skipped_after_catalog_changed':skipped,'output':str(output.relative_to(root)) if output.is_relative_to(root) else str(output),'output_sha256':sha(output.read_bytes()),'bytes':output.stat().st_size,'embeds_full_measurements':True,'safe_as_model_observation':False}
 mp=root/'reports/curator_inspector_selection.json'
 if mp.exists():
  old=mp.read_bytes();prior=json.loads(old);snap=mp.parent/'snapshots'/(mp.stem+'__'+str(int(prior.get('created_at_unix',mp.stat().st_mtime)))+'__'+sha(old)[:12]+'.json');snap.parent.mkdir(exist_ok=True)
  if not snap.exists():snap.write_bytes(old)
 mp.write_text(json.dumps(manifest,indent=2));print(json.dumps({'output':str(output),'environments':len(data),'nodes':sum(len(e['nodes']) for e in data),'bytes':output.stat().st_size,'skipped':skipped}))
if __name__=='__main__':main()
