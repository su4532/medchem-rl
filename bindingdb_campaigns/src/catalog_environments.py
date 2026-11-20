#!/usr/bin/env python3
"""Catalog current audited environments; no graph, label, or builder mutations.

A passing entry needs a current input hash, completed requested-version build,
current validator hash, matching environment hash, successful independent checks,
and exact equality of every embedded source record to its current pool record.
The optional sequential view is a configurable fitness screen, not a gold set.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,math,re,time
from pathlib import Path
from catalog_qualifications import load_source_validation,source_validation,core_confidence
from audit_evidence import resolve_audit,AuditEvidenceError
ROOT=Path(__file__).resolve().parents[1]
QUAL_FIELDS=('structure_qualification','cross_source_structure_discrepancy','cross_source_discrepancy','unit_qualification','source_condition_qualification')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):
 if path.exists():
  raw=path.read_bytes();prior=json.loads(raw);stamp=int(prior.get('created_at_unix',path.stat().st_mtime));archive=path.parent/'snapshots'/(path.stem+'__'+str(stamp)+'__'+sha(raw)[:12]+'.json')
  if not archive.exists():archive.parent.mkdir(exist_ok=True);archive.write_bytes(raw)
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False));tmp.replace(path)
def thresholds(args):return {'min_nodes':args.min_nodes,'min_exact_nodes':args.min_exact_nodes,'min_exact_fraction':args.min_exact_fraction,'min_diameter':args.min_diameter,'min_pactivity_range':args.min_pactivity_range}
def fitness(n,exact,diameter,p_range,criteria):
 flags={'enough_nodes':n>=criteria['min_nodes'],'enough_exact_nodes':exact>=criteria['min_exact_nodes'],
  'enough_exact_fraction':exact/n>=criteria['min_exact_fraction'] if n else False,
  'enough_graph_depth':diameter is not None and diameter>=criteria['min_diameter'],
  'enough_exact_reward_variation':p_range is not None and p_range>=criteria['min_pactivity_range']}
 return flags,all(flags.values())
def reward_resolution(values):
 """Heuristic for rounded decade-bin representatives; never relabel data here."""
 counts=collections.Counter(values);n=len(values)
 midpoint=sum(abs((9-v-math.log10(5.5))-round(9-v-math.log10(5.5)))<1e-7 for v in values)
 fraction=midpoint/n if n else 0.;maximum=max(counts.values())/n if n else None
 suspicious=n>=10 and fraction>=.5 and maximum>=.1
 low_cardinality=n>=20 and len(counts)<=5
 return {'exact_unique_count':len(counts),'maximum_exact_value_frequency_fraction':maximum,
  'decade_midpoint_exact_node_count':midpoint,'decade_midpoint_exact_node_fraction':fraction,
  'suspicious_decade_midpoints':suspicious,'low_cardinality_exact_values':low_cardinality,'source_review_required':suspicious or low_cardinality,
  'reward_resolution_flag_definition':'Review heuristics: (1) at least10 exact nodes, at least50% equal5.5*10^integer nM, and at least10% at one exact value; or (2) at least20 exact nodes and at most5 unique values, regardless of the numerical pattern. These can flag interval representatives or limited source precision; neither proves binning or changes labels.'}
def source_notices(group,notices,assay_key=None):
 """Preserve scoped source evidence even after an explicitly reviewed hold release."""
 keys=set(group.get('source_document_keys',[]))
 return [h for h in notices if 'patent:'+re.sub(r'[A-Z]\d?$','',h['patent'].upper()) in keys and (not h.get('assay_keys') or assay_key in h['assay_keys'])]
def source_holds(group,holds,assay_key=None):
 return [h for h in source_notices(group,holds,assay_key) if h.get('exclude_from_reward_recommendation')]
def catalog(root,version,criteria):
 start=time.time();source_evidence,source_evidence_files=load_source_validation(root);validator_hash=sha((root/'src/validate_environments.py').read_bytes());prov_path=root/'reports/provenance_groups.json';prov_raw=prov_path.read_bytes();prov=json.loads(prov_raw);mapping=prov['pool_id_to_group'];groups={x['group_id']:x for x in prov['groups']}
 paths=sorted(list((root/'data/pools').glob('*.json'))+list((root/'data/curated_pools').glob('*.json')))
 hold_path=root/'reports/catalog_source_review_overrides.json';hold_raw=hold_path.read_bytes() if hold_path.exists() else b'{}';holds=json.loads(hold_raw).get('holds',[])
 records=[];rejected=collections.Counter();examples=collections.defaultdict(list);builds=collections.Counter();current_envs=0;seen=set();input_paths={};duplicates=set()
 def reject(reason,identifier):
  rejected[reason]+=1
  if len(examples[reason])<15:examples[reason].append(identifier)
 for p in paths:
  if p.stem in input_paths:duplicates.add(p.stem)
  input_paths[p.stem]=p
 for pid,path in input_paths.items():
  if pid in duplicates:reject('duplicate_input_pool_id',pid);continue
  rp=root/'reports/pool_builds'/(pid+'.json')
  try:rb=rp.read_bytes();report=json.loads(rb)
  except FileNotFoundError:builds['missing_report']+=1;continue
  except (OSError,json.JSONDecodeError):builds['unreadable_report']+=1;continue
  if report.get('builder_version')!=version:builds['different_builder_version']+=1;continue
  if report.get('status')!='complete':builds['not_complete']+=1;continue
  if report.get('computational_failures'):builds['complete_report_with_computational_failures']+=1;continue
  try:pool_raw=path.read_bytes();pool=json.loads(pool_raw)
  except (OSError,json.JSONDecodeError):builds['input_changed_during_scan']+=1;continue
  pool_hash=sha(pool_raw)
  if report.get('input_sha256')!=pool_hash:builds['stale_input_hash']+=1;continue
  if report.get('pool_id')!=pid or pool.get('pool_id')!=pid or report.get('input_file')!=str(path.relative_to(root)):builds['pool_identity_mismatch']+=1;continue
  source_rows={r['id']:r for r in pool['records']}
  if len(source_rows)!=len(pool['records']):builds['duplicate_source_record_ids']+=1;continue
  builds['current_complete']+=1
  if not report.get('environments'):builds['current_complete_without_environment']+=1
  for item in report.get('environments',[]):
   eid=item.get('environment_id','');current_envs+=1
   if eid in seen:reject('duplicate_environment_id',eid);continue
   seen.add(eid)
   ep=root/'environments'/(eid+'.json');ap=root/'audits/chemistry/full'/(eid+'.validation.json')
   if item.get('file')!=str(ep.relative_to(root)):reject('unexpected_environment_path',eid);continue
   try:env_raw=ep.read_bytes();env=json.loads(env_raw)
   except (OSError,json.JSONDecodeError):reject('missing_or_unreadable_environment',eid);continue
   env_hash=sha(env_raw);m=env.get('metadata',{})
   if env.get('environment_id')!=eid or m.get('builder_version')!=version or m.get('source_pool_id')!=pid:reject('environment_identity_or_version_mismatch',eid);continue
   try:audit_raw=ap.read_bytes();audit=json.loads(audit_raw)
   except FileNotFoundError:reject('missing_independent_audit',eid);continue
   except (OSError,json.JSONDecodeError):reject('unreadable_independent_audit',eid);continue
   if audit.get('sha256')!=env_hash:reject('stale_environment_audit_hash',eid);continue
   if audit.get('validator_sha256')!=validator_hash:reject('stale_validator_hash',eid);continue
   if audit.get('environment_id')!=eid:reject('audit_identity_mismatch',eid);continue
   try:resolution=resolve_audit(root,environment_file=str(ep.relative_to(root)),pool_file=str(path.relative_to(root)),report_file=str(rp.relative_to(root)),audit_file=str(ap.relative_to(root)),version=version)
   except (AuditEvidenceError,OSError):reject('failed_independent_audit',eid);continue
   nodes=env['nodes'];n=len(nodes);edge_count=len(env['edges']);embedded=[r for node in nodes for r in node['measurement'].get('source_records',[])]
   if not embedded or any(source_rows.get(r.get('id'))!=r for r in embedded):reject('embedded_source_record_mismatch',eid);continue
   if 'missing_assay' in pool.get('metadata',{}).get('qualification','') or any(any(r.get(k) for k in QUAL_FIELDS) for r in embedded):reject('quarantined_source_record_represented',eid);continue
   if pid not in mapping or mapping[pid] not in groups:reject('missing_provenance_group',eid);continue
   exact_values=[node['measurement'].get('p_activity') for node in nodes if node['measurement'].get('p_activity') is not None]
   if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in exact_values):reject('invalid_exact_pactivity',eid);continue
   exact=len(exact_values);censored=n-exact
   if any(item.get(k)!=v for k,v in [('nodes',n),('edges',edge_count),('exact_nodes',exact),('censored_nodes',censored)]):reject('build_environment_count_mismatch',eid);continue
   cc=audit['chemistry'].get('counts',{});mc=resolution['effective_measurements'].get('counts',{})
   if cc.get('nodes_checked')!=n or cc.get('edges_checked')!=edge_count or cc.get('connected_components')!=1 or mc.get('nodes_checked')!=n:reject('audit_coverage_count_mismatch',eid);continue
   undefined=sum(node.get('identity_flags',{}).get('unspecified_tetrahedral_centers',0)>0 for node in nodes)
   if undefined!=cc.get('nodes_with_undefined_tetrahedral_stereo',0):reject('undefined_stereo_count_mismatch',eid);continue
   audit_resolution=resolution;diameter=item.get('diameter');p_range=max(exact_values)-min(exact_values) if exact_values else None;flags,potential=fitness(n,exact,diameter,p_range,criteria);resolution=reward_resolution(exact_values);flags['source_review_required']=resolution['source_review_required'];potential=potential and not resolution['source_review_required'];group=groups[mapping[pid]];sm=pool.get('metadata',{});series=m.get('source_series','unspecified');proposal=m.get('core_proposal',{})
   flag_extra={'at_least_100_nodes':n>=100,'at_least_300_nodes':n>=300,'at_least_600_nodes':n>=600,'diameter_at_least_8':diameter is not None and diameter>=8,'diameter_at_least_12':diameter is not None and diameter>=12,'all_nodes_exact':exact==n,'has_exact_reward':exact>0,'has_exact_reward_variation':len(set(exact_values))>1,'fully_specified_tetrahedral_stereo':undefined==0}
   row={'environment_id':eid,'environment_file':str(ep.relative_to(root)),'environment_sha256':env_hash,'pool_id':pid,'pool_file':str(path.relative_to(root)),'pool_sha256':pool_hash,'build_report_sha256':sha(rb),'audit_file':str(ap.relative_to(root)),'audit_sha256':sha(audit_raw),'source':pool['source'],'collection_id':sm.get('collection_id'),'provenance_group':mapping[pid],'patent_family_status':group.get('related_patent_family_status'),'target':m.get('target'),'assay_key':sm.get('assay_key'),'endpoint':m.get('endpoint'),'unit':m.get('unit'),'document':sm.get('document') or sm.get('grouping',{}).get('publication'),'nodes':n,'edges':edge_count,'exact_nodes':exact,'censored_nodes':censored,'exact_fraction':exact/n if n else 0,'distinct_exact_pactivities':len(set(exact_values)),'pactivity_range':p_range,'diameter':diameter,'diameter_is_exact':n<=3000,'diameter_provenance':'builder BFS metric; above3000nodes the value is a lower bound','fallback':bool(proposal.get('fallback')),'fallback_method':proposal.get('fallback'),'core_search_complete':proposal.get('search_complete'),'core_atoms':m.get('series_audit',{}).get('core_atoms'),'source_series':series,'source_defined_series':series!='unspecified','undefined_tetrahedral_stereo_nodes':undefined,'undefined_tetrahedral_centers':sum(node.get('identity_flags',{}).get('unspecified_tetrahedral_centers',0) for node in nodes),'enhanced_stereo_nodes':sum(bool(node.get('identity_flags',{}).get('enhanced_stereo')) for node in nodes),'stereo_flag_scope':'Tetrahedral center assignment only; this catalog does not infer absence of unassigned E/Z stereo','fitness_flags':{**flags,**flag_extra},'potential_sequential_training':potential,'audit_warnings':{k:len(audit[k].get('warnings',[])) for k in ['chemistry','measurements','runtime']},'starts':len(env.get('starts',[])),'chronology':'unknown; synthetic graph replay'}
   alignment=m.get('series_audit',{})
   row['audit_resolution']=audit_resolution;row['audit_evidence_mode']=audit_resolution['mode'];row['baseline_audit_passed']=audit_resolution['baseline_passed'];row['original_measurement_errors']=audit_resolution['original_measurement_errors']
   row.update(alignment_strategy=alignment.get('matching_strategy','GreedyChunks'),alignment_strategy_explicit='matching_strategy' in alignment,alignment_recovery_used=bool(alignment.get('alignment_recovery')),alignment_qualification='Recorded recovery alignment can change edge coverage; passing chemical validity does not establish exhaustive alignment.' if alignment.get('alignment_recovery') else 'Fixed-core alignment follows the frozen v5 GreedyChunks convention unless explicitly recorded otherwise.')
   exact_node_ids={node['id'] for node in nodes if node['measurement'].get('p_activity') is not None};exact_starts=[s for s in env.get('starts',[]) if s in exact_node_ids]
   row.update(exact_declared_starts=len(exact_starts),exact_declared_start_ids=exact_starts,censored_declared_starts=len(env.get('starts',[]))-len(exact_starts),sequential_start_rule='The adapter samples only declared exact starts, or accepts an explicitly requested declared exact start; a fixed exact baseline is required for cumulative-improvement reward.')
   row['fitness_flags']['has_declared_exact_start']=bool(exact_starts);potential=potential and bool(exact_starts)
   source_check=source_validation(sm,group,embedded,source_evidence,pool_id=pid,pool_sha256=pool_hash)
   if source_check.get('held_rsids_represented'):reject('source_audit_quarantined_rsid_represented',eid);continue
   row['source_validation']=source_check;row['core_confidence']=core_confidence(env)
   applied_notices=source_notices(group,holds,sm.get('assay_key') or sm.get('grouping',{}).get('assay_key'));applied_holds=[h for h in applied_notices if h.get('exclude_from_reward_recommendation')]
   resolution['source_review_required']=resolution['source_review_required'] or bool(applied_holds) or bool(source_check.get('unmapped_rsids'))
   row.update(resolution);row['source_review_notices']=applied_notices;row['source_review_holds']=applied_holds;row['fitness_flags']['source_review_required']=resolution['source_review_required'];row['potential_sequential_training']=potential and not resolution['source_review_required']
   # Fail closed if a live rebuild replaced evidence during this entry scan.
   try:
    if sha(path.read_bytes())!=pool_hash or sha(ep.read_bytes())!=env_hash or sha(rp.read_bytes())!=sha(rb):reject('evidence_changed_during_scan',eid);continue
   except OSError:reject('evidence_changed_during_scan',eid);continue
   records.append(row)
 records.sort(key=lambda x:x['environment_id']);potential=[r for r in records if r['potential_sequential_training']];source_summary={s:{'valid_environments':sum(r['source']==s for r in records),'potential_sequential_environments':sum(r['source']==s for r in potential),'provenance_groups':len({r['provenance_group'] for r in records if r['source']==s})} for s in sorted({r['source'] for r in records})}
 common={'schema_version':'1.1','created_at_unix':time.time(),'builder_version':version,'validator_sha256':validator_hash,'provenance_sha256':sha(prov_raw),'source_review_overrides_sha256':sha(hold_raw),'source_validation_evidence':source_evidence_files,'snapshot_only':True,'selection_thresholds':criteria,'limitations':['Automated structural/measurement/runtime integrity is not independent experimental remeasurement or a gold label.','Environment counts include overlapping views; provenance groups are conservative split units, not independent campaigns.','Unknown chronology and historical candidate-pool/topology leakage remain.','The sequential view is a configurable size/depth/exact-reward screen; retained graph depth is not historical optimization depth.','Undefined tetrahedral stereo is flagged, not silently assigned. Other stereochemical uncertainty needs source review.','The source_review_required flag combines declared source holds and a limited reward-resolution heuristic; false does not mean every original source has been manually cleared.']}
 status={'input_pools':len(paths),'build_dispositions':dict(builds),'environments_in_current_complete_builds':current_envs,'valid_audited_environments':len(records),'potential_sequential_environments':len(potential),'valid_provenance_groups':len({r['provenance_group'] for r in records}),'by_source':source_summary,'rejection_counts':dict(rejected),'rejection_examples':dict(examples),'seconds':time.time()-start}
 save(root/'reports/environment_catalog.json',{**common,'summary':status,'environments':records})
 save(root/'reports/potential_sequential_training.json',{**common,'summary':{'environments':len(potential),'provenance_groups':len({r['provenance_group'] for r in potential})},'environments':potential})
 return status

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--builder-version',default='bindingdb-environments-v5');p.add_argument('--min-nodes',type=int,default=50);p.add_argument('--min-exact-nodes',type=int,default=20);p.add_argument('--min-exact-fraction',type=float,default=.5);p.add_argument('--min-diameter',type=int,default=4);p.add_argument('--min-pactivity-range',type=float,default=1.)
 a=p.parse_args();print(json.dumps(catalog(a.root.resolve(),a.builder_version,thresholds(a)),indent=2))
if __name__=='__main__':main()
