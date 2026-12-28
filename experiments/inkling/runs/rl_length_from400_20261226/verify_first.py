"""Read-only comparison between the first live PPO step and the revised rule."""
from pathlib import Path
import json,math
from collections import Counter
from statistics import mean
import continue_training as t

root=t.ROOT
plan=t.read(root/'plan.json')
origin=t.read(root/'origin.json')
prev=t.read(t.PREV/'plan.json')
assert origin==t.read(t.PREV/'results/resume.json')==plan['origin']
for k in ['cost','cost_sha256','original_runtime','panel_sha256','selection_sha256','pipeline_depth','sequence_notes']:
    assert plan[k]==prev[k]
cfg=plan['original_config']
assert {k for k in cfg if cfg[k]!=prev['original_config'][k]}=={'eval_checkpoints','target_updates','display_name'}
session=t.read(t.OUT/'provider-info.json')['model_info']['model_id']
g=plan['first_group']
assert g==origin['groups']+1 and origin['updates']==400
folder=t.OUT/'sessions'/session.replace(':','-')/f'group-{g:03d}'
m=t.read(folder/'metrics.json')
assert m['group']==g and m['updates']==401 and m['signal']
assert m['target']==t.read(t.OUT/'selection.json')['training_targets'][(g-1)%8]
scores=[];lanes=[]
for i in range(8):
    d=folder/f'sample-{i:02d}'
    s=t.read(d/'result.json')
    assert s['behavior_version']==session+'/update-400'
    assert s['seed']==t.read(t.SRC/'panel-plan.json')['seed_domains']['training']+(g-1)*8+i
    scores.append(s)
    lanes.append([t.provider.read_trace(f) for f in sorted(d.glob('turn-*.json.gz'))])
values,credit,audit,metrics=t.training_credit(scores,lanes)
assert credit==t.read(folder/'credit.json') and audit==t.read(folder/'applied.json')
assert all(m[k]==v for k,v in metrics.items())
charged=[]
for i,lane in enumerate(audit):
    for x in lane:
        amount=x['local_cost']*scores[i]['elite_count']
        want=.5 if x['cutoff'] else .10*min(1.,max(0.,(x['reasoning']-8192)/8192))
        assert math.isclose(want,amount) and math.isclose(x['original']-want/scores[i]['elite_count'],x['applied'],abs_tol=1e-12)
        if amount:
            assert x['applied']!=0
            charged.append(dict(lane=i,turn=x['turn'],cost_elites=amount,reasoning=x['reasoning'],cutoff=x['cutoff'],original=x['original'],applied=x['applied']))
native=t.read(folder/'native-ppo.json')
active=[(r,v) for lane,vals in zip(lanes,values) for r,v in zip(lane,vals) if v!=0]
assert [len(r['output_ids']) for r,v in active]==[x['tokens'] for x in native['audits']]
assert native['pipeline_depth']==plan['pipeline_depth']==4
optim=t.read(folder/'optimizer.json')['metrics']
assert optim['unclipped_grad_l2:mean']==m['gradient_norm'] and math.isfinite(m['gradient_norm'])
record=dict(origin=origin['checkpoint'],session=session,group=g,updates=m['updates'],target=m['target'],
            active_turns=len(active),charged=charged,cutoffs=m['cutoffs'],turns=m['turns'],
            optimizer_gradient_norm=m['gradient_norm'],pipeline_depth=native['pipeline_depth'],
            evidence={f.name:t.digest(f) for f in (folder/'metrics.json',folder/'optimizer.json',folder/'applied.json',folder/'native-ppo.json')})
t.save(root/'first-live-step.json',record)
print('Verified',m['updates'],m['target'],m['turns'],'turns,',len(charged),'charged,',m['cutoffs'],'cutoffs.',len(active),'active advantages matched the native likelihood audits.')
