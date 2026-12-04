"""Budget-only diagnostic on validation: immutable base vs old selected weights.
No new holdout evaluation, optimizer, or training client. Reuses audited transport.
"""
import asyncio,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
sys.path.insert(0,str(REPO/'analysis/rtg_confirmation_20261203'))
from run import paired_comparison
sys.path.insert(0,str(REPO/'rl_rtg_full_20261203/source'))
from train import Meter,aggregate,load_panel,read
from environment import save,digest
from provider import Backend
import tinker

async def main(output):
 output.mkdir(parents=True,exist_ok=True);plan=read(ROOT/'queue-plan.json');c=read(ROOT/'multicampaign.json')
 c.update(assay_budget_percent=10,group_size=8)
 rows,data,splits=load_panel(ROOT/'panel')
 for eid,row in rows.items():
  total=len(data[eid]['nodes'])//10;row.update(total_budget=total,additional_budget=total-1)
 meter=Meter(output/'usage.json',c);backend=Backend(c,meter)
 policies={'base':plan['initial_checkpoint'],'selected':plan['diagnostic_old_best_checkpoint']}
 backend.sampler_paths={policies['base']:plan['initial_sampler'],policies['selected']:plan['diagnostic_old_best_sampler']}
 os.environ['TINKER_API_KEY']=(Path.home()/'.config/tinker/api-key').read_text().strip()
 caps=(await meter.wait(tinker.RestClient().get_server_capabilities())).model_dump(mode='json')
 if c['model'] not in str(caps):raise RuntimeError('Free model unavailable')
 usage=(await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
 if usage['effective_rate_usd_per_gigabyte_month']!=0:raise RuntimeError('Storage is not free')
 save(output/'experiment.json',dict(model=c['model'],budget_percent=10,policies=policies,seeds=plan['screen_evaluation_seeds'],panel_manifest_sha256=digest(ROOT/'panel/manifest.json'),source_sha256=digest(Path(__file__)),scope='Validation-only allowance diagnostic; old trained policy is NOT eligible for new holdout.'))
 backend.service=tinker.ServiceClient(display_name='Medchem ten-percent allowance control')
 success=False
 try:
  clients={a:await backend.sampler_at(p) for a,p in policies.items()}
  labels=[];jobs=[]
  for eid in splits['validation']:
   for arm,checkpoint in policies.items():
    phase='base-validation' if arm=='base' else 'old-best-validation'
    folder=output/'evaluations'/phase
    save(folder/'receipt.json',dict(split='validation',checkpoint=checkpoint))
    labels.append(arm);jobs.append(backend.batch(clients[arm],folder/eid,plan['screen_evaluation_seeds'],checkpoint,rows[eid],data[eid]))
  pending=asyncio.gather(*jobs,return_exceptions=True)
  while not pending.done():
   save(output/'monitor.json',dict(status='running',updated_at=time.time(),completed_episodes=len(list((output/'evaluations').glob('*/*/sample-*/result.json'))),expected_episodes=40,usage=meter.state))
   await asyncio.sleep(15)
  batches=await pending;arms={'base':[],'selected':[]}
  for a,b in zip(labels,batches):
   if isinstance(b,BaseException):raise b
   arms[a].extend(b[0])
  for a,rs in arms.items():save(output/'evaluations'/('base-validation' if a=='base' else 'old-best-validation')/'summary.json',aggregate(rs))
  comparison=paired_comparison(arms);comparison.update(assay_allowance_percent=10,scope='Frozen-weight budget-only comparison on validation; not a new-training result.')
  save(output/'comparison.json',comparison);save(output/'monitor.json',dict(status='finished',updated_at=time.time(),completed_episodes=40,base_recall=comparison['base']['mean_elite_recall_percent'],old_best_recall=comparison['selected']['mean_elite_recall_percent'],usage=meter.state));success=True
 finally:await backend.close(success)

if __name__=='__main__':
 try:asyncio.run(main(Path(sys.argv[1])))
 except BaseException as exc:
  p=Path(sys.argv[1]);save(p/'interruption.json',dict(type=type(exc).__name__,reason=str(exc)));raise
