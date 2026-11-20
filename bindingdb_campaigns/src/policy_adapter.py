#!/usr/bin/env python3
"""Catalog-gated local JSON-lines runtime adapter; never invokes a model.

Example: python policy_adapter.py --environment <catalog ID> --budget 20
prints the initial observation, then accepts {"action":"mol_..."} lines.
Only acquired outcomes appear in observations; curator JSON/HTML remains private.
This protocol boundary is not a filesystem sandbox. Pool degree/topology remain
visible and can disclose historical exploration. No source-gold claim is made.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'pilot'))
from medchem_env.runtime import Episode,MeasuredPool,InvalidAction
from audit_evidence import resolve_audit,AuditEvidenceError
PUBLIC_METADATA=('target','organism','variant','endpoint','unit','objective')
class EvidenceChanged(ValueError):pass
def sha(data):return hashlib.sha256(data).hexdigest()
def select_start(pool,seed,start_id,require_sequential):
 """A fixed exact baseline makes cumulative improvement independent of query order."""
 if not require_sequential:return start_id
 exact_starts=[s for s in pool.starts if pool.nodes[s]['measurement'].get('p_activity') is not None]
 if start_id is not None:
  if start_id not in exact_starts:raise EvidenceChanged('Sequential exact-reward mode requires a declared start with an exact measurement.')
  return start_id
 if not exact_starts:raise EvidenceChanged('No declared exact start is available for a fixed improvement-reward baseline.')
 return random.Random(seed).choice(exact_starts)
def compact(observation):
 """Explicit allowlist; strict interval booleans survive unchanged."""
 o=observation
 result={k:o[k] for k in ['query_count','remaining_budget','best_p_activity','terminated','termination_reason','reward_definition']}
 result['environment_id']='env_'+sha(o['environment_id'].encode())[:20]
 result['metadata']={k:copy.deepcopy(o['metadata'][k]) for k in PUBLIC_METADATA if k in o['metadata']}
 result['observed']=[]
 for node in o['observed']:
  m=node['measurement'];result['observed'].append({'id':node['id'],'smiles':node['smiles'],
   **{k:m.get(k) for k in ['p_activity','relation','p_activity_lower','p_activity_upper']},
   'p_activity_lower_strict':m.get('p_activity_lower_strict',False),
   'p_activity_upper_strict':m.get('p_activity_upper_strict',False)})
 result['available_actions']=[{'id':n['id'],'smiles':n['smiles'],'pool_degree':n['pool_degree'],
  'observed_neighbors':sorted({e['source'] for e in n['edits_from_observed']})} for n in o['available_actions']]
 return result

def current_entry(root,eid,*,require_sequential=True):
 cat=json.loads((root/'reports/environment_catalog.json').read_text());row=next((r for r in cat['environments'] if r['environment_id']==eid),None)
 if row is None:raise EvidenceChanged('Environment is absent from the current audited catalog; regenerate catalog after validation.')
 if row.get('source_review_required') or row.get('source_review_holds'):raise EvidenceChanged('Environment has an unresolved source-semantic recommendation hold.')
 if require_sequential and not row.get('potential_sequential_training'):raise EvidenceChanged('Environment does not pass the declared sequential fitness screen.')
 builder=(root/'src/build_environments.py').read_text();match=re.search(r"VERSION='([^']+)'",builder)
 if not match or match.group(1)!=cat['builder_version']:raise EvidenceChanged('Current builder version differs from catalog.')
 if sha((root/'src/validate_environments.py').read_bytes())!=cat['validator_sha256']:raise EvidenceChanged('Validator changed after catalog construction.')
 holdpath=root/'reports/catalog_source_review_overrides.json';holdraw=holdpath.read_bytes() if holdpath.exists() else b'{}'
 if sha(holdraw)!=cat['source_review_overrides_sha256']:raise EvidenceChanged('Source-review holds changed; regenerate catalog.')
 if sha((root/'reports/provenance_groups.json').read_bytes())!=cat['provenance_sha256']:raise EvidenceChanged('Provenance mapping changed; regenerate catalog.')
 for item in cat.get('source_validation_evidence',[]):
  path=root/item['file']
  if not path.resolve().is_relative_to(root.resolve()) or sha(path.read_bytes())!=item['sha256']:raise EvidenceChanged('Source validation evidence changed; regenerate catalog.')
 evidence=[(root/row['environment_file'],row['environment_sha256']),(root/row['pool_file'],row['pool_sha256']),
  (root/row['audit_file'],row['audit_sha256']),(root/'reports/pool_builds'/(row['pool_id']+'.json'),row['build_report_sha256'])]
 for path,expected in evidence:
  if not path.resolve().is_relative_to(root.resolve()) or sha(path.read_bytes())!=expected:raise EvidenceChanged('Current environment/source/audit/build evidence differs from catalog.')
 try:resolve_audit(root,environment_file=row['environment_file'],pool_file=row['pool_file'],report_file='reports/pool_builds/'+row['pool_id']+'.json',audit_file=row['audit_file'],version=cat['builder_version'],expected=row.get('audit_resolution'))
 except AuditEvidenceError as exc:raise EvidenceChanged('Current audit evidence is not admitted: '+str(exc)) from exc
 return row,cat

class CatalogEpisode:
 def __init__(self,root,eid,budget=20,seed=0,start_id=None,*,require_sequential=True):
  self.root=Path(root).resolve();self.eid=eid;self.require_sequential=require_sequential
  row,_=current_entry(self.root,eid,require_sequential=require_sequential);self.environment_hash=row['environment_sha256']
  data=json.loads((self.root/row['environment_file']).read_text());pool=MeasuredPool(data);chosen=select_start(pool,seed,start_id,require_sequential)
  self.episode=Episode(pool,budget=budget,seed=seed,start_id=chosen)
  self._verify()
 def _verify(self):
  row,_=current_entry(self.root,self.eid,require_sequential=self.require_sequential)
  if row['environment_sha256']!=self.environment_hash:raise EvidenceChanged('This episode was created from different environment bytes.')
 def observation(self):self._verify();return compact(self.episode.observation())
 def step(self,action):
  self._verify()
  if action not in self.episode.frontier:raise InvalidAction('Select a compound from available_actions')
  try:result=self.episode.step(action)
  except InvalidAction:raise InvalidAction('Select a compound from available_actions') from None
  return {'action':result['action'],'reward':result['reward'],'observation':compact(result['observation'])}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--environment',required=True);p.add_argument('--budget',type=int,default=20);p.add_argument('--seed',type=int,default=0);p.add_argument('--start-id');p.add_argument('--diagnostic-all-valid',action='store_true',help='Allow structurally audited below-fitness entries for runtime inspection; source-semantic holds still always block.')
 a=p.parse_args()
 try:episode=CatalogEpisode(a.root,a.environment,a.budget,a.seed,a.start_id,require_sequential=not a.diagnostic_all_valid)
 except (EvidenceChanged,OSError,ValueError) as e:print(json.dumps({'error':str(e),'started':False}));return 2
 print(json.dumps({'observation':episode.observation()},allow_nan=False),flush=True)
 for line in sys.stdin:
  try:
   if len(line)>10000:raise ValueError('Action request exceeds10000characters.')
   request=json.loads(line)
   if not isinstance(request,dict) or set(request)!={'action'} or not isinstance(request['action'],str):raise ValueError('Expected exactly one string action field.')
   print(json.dumps(episode.step(request['action']),allow_nan=False),flush=True)
  except EvidenceChanged as e:print(json.dumps({'error':str(e),'stopped':True}),flush=True);return 2
  except (ValueError,KeyError,InvalidAction) as e:print(json.dumps({'error':str(e)}),flush=True)
 return 0
if __name__=='__main__':raise SystemExit(main())
