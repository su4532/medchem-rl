"""Run via stdin in the existing workspace. Read archived summaries only."""
from pathlib import Path
from statistics import mean
import json, math
def read(p):return json.loads(p.read_text())
orig,first,last=[Path(s) for s in ('rl_multitarget20_ppo400_20261223','rl_length_from350_20261225','rl_length_from365_20261225')]
sel=read(orig/'results/selection.json')
cfg=read(orig/'panel-plan.json')
assert cfg['assay_budget_percent']==20 and cfg['config']['max_new_tokens']==16384
assert all(read(d/'plan.json')['original_config']==cfg['config'] for d in [first,last])
latest = Path('rl_length_from400_20261226')
config = read(latest/'plan.json')['original_config']
assert {k for k in set(config)|set(cfg['config']) if config.get(k)!=cfg['config'].get(k)} <= {'target_updates','eval_checkpoints','display_name'}
assert config['target_updates']==450
assert read(latest/'results/selection.json')==sel
starts=[(orig,1,361),(first,362,376),(last,377,411),(latest,412,461)]
def aggregate(episodes):
    tokens=sum(x['output_tokens'] for x in episodes)
    turns=sum(x['turns'] for x in episodes)
    return dict(rollouts=len(episodes),turns=turns,output_tokens=tokens,mean_tokens=tokens/turns,cutoffs=sum(x['termination']=='output_limit' for x in episodes))
def validated(m,es):
    v=aggregate(es)
    assert math.isclose(m['mean_tokens_per_completion'],v['mean_tokens'],rel_tol=1e-10)
    if 'total_tokens' in m:assert (m['total_tokens'],m['turns'])==(v['output_tokens'],v['turns'])
    return v
groups=[]
u=0
for d,lo,hi in starts:
    root=d/'results'
    end=read(root/'resume.json')
    assert end['groups']==hi
    final_session=end['checkpoint'].split('/')[2]
    history=read(root/'owned-checkpoints.json')
    for g in range(lo,hi+1):
        # Update 361 initially ran before a rollback to 360. Select the session that produced checkpoint 365.
        session=final_session
        if d==first and g<=371:session=next(a['model_id'] for a in history if a['path'].endswith('length350-update-360'))
        path=root/'sessions'/session.replace(':','-')/f'group-{g:03d}'
        m=read(path/'metrics.json')
        assert m['group']==g and m['target']==sel['training_targets'][(g-1)%8]
        es=[read(path/f'sample-{j:02d}/result.json') for j in range(8)]
        assert all(e['behavior_version']==session+'/update-'+str(u) for e in es)
        assert all(e['seed']==cfg['seed_domains']['training']+(g-1)*8+i for i,e in enumerate(es))
        assert m['updates']==u+int(m['signal'])
        groups.append(dict(group=g,policy_update=u,optimizer_update=m['updates'] if m['signal'] else None,target=m['target'],**validated(m,es)))
        u=m['updates']
    assert u==end['updates']
assert [g['optimizer_update'] for g in groups if g['optimizer_update'] is not None]==list(range(1,451))
held=[]; per_target=[]; seeds={}; reference={}
complete=[t for t in sel['heldout_targets'] if (latest/'results/evaluation/update-450'/t/'summary.json').is_file()]
assert 0<len(complete)<=8
for step in (0,100,200,300,400,450):
    p=({400:last,450:latest}.get(step,orig))/'results/evaluation'/('base' if step==0 else f'update-{step}')
    full=[]
    for target in complete:
        s=read(p/target/'summary.json')
        es=s['episodes']
        assert len(es)==8 and all(e['behavior_version']==s['policy'] for e in es)
        assert s['policy'].endswith(f'update-{step}') if step else s['policy']==cfg['config']['model']
        ids=[e['seed'] for e in es]
        assert len(set(ids))==8 and ids==seeds.setdefault(target,ids)
        metadata=[(e['environment_id'],e['total_budget'],e['elite_count']) for e in es]
        assert metadata==reference.setdefault(target,metadata)
        per_target.append(dict(checkpoint=step,target=target,**validated(s,es)))
        full+=es
    assert len(full)==8*len(complete)
    held.append(dict(checkpoint=step,**aggregate(full)))
print(json.dumps(dict(groups=groups,heldout=held,heldout_by_target=per_target,complete_targets=complete)))
