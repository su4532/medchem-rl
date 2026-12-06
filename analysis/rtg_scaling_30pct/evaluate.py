"""Read-only paired evaluation, using the sweep's frozen public observation code."""
import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
import numpy as np
from environment import save, digest
from train import Meter, aggregate, configured_rows, load_panel, read, validate_config
from provider import Backend


def compare(arms, draws=20000):
    ix={a:{(r['environment_id'],r['seed']):r for r in records} for a,records in arms.items()}
    if any(len(ix[a])!=len(arms[a]) for a in arms) or set(ix['base'])!=set(ix['selected']):
        raise ValueError('Duplicate or unmatched paired episodes')
    envs=sorted({e for e,s in ix['base']});changes=[];per=[]
    for eid in envs:
        keys=sorted(k for k in ix['base'] if k[0]==eid)
        delta=[ix['selected'][k]['elite_recall_percent']-ix['base'][k]['elite_recall_percent'] for k in keys]
        changes.append(delta);per.append(dict(environment_id=eid,change_pp=float(np.mean(delta))))
    if len({len(v) for v in changes})!=1:raise ValueError('Unbalanced paired repeats')
    m=np.array(changes);n,k=m.shape;rng=np.random.default_rng(20261204)
    clusters=rng.integers(n,size=(draws,n));seeds=rng.integers(k,size=(draws,n,k))
    samples=m[clusters[:,:,None],seeds].mean(axis=(1,2))
    return dict(base=aggregate(arms['base']),selected=aggregate(arms['selected']),
                change_pp=float(m.mean()),paired_hierarchical_bootstrap95=np.quantile(samples,[.025,.975]).tolist(),
                per_environment=per,confirmation_pass=float(m.mean())>0,
                uncertainty='Resample campaigns, then paired rollout seeds. Ten campaigns; exploratory validation selection, one training seed; no significance claim.')


def receipt(c, checkpoint, ids, seeds, split):
    return dict(checkpoint=checkpoint, split=split, environments=sorted(ids), seeds=seeds,
        allowance_percent=c['assay_budget_percent'],strategy_hint=c.get('strategy_hint',''),
        effort=c['effort'],temperature=c['temperature'],top_p=c['top_p'],top_k=c['top_k'],
        max_new_tokens=c['max_new_tokens'],max_sequence_tokens=c['max_sequence_tokens'],
        auxiliary_progress_weight=c.get('auxiliary_progress_weight',0),
        panel_sha256=digest(HERE/'panel/manifest.json'),splits_sha256=digest(HERE/'panel/splits.json'))


async def evaluate(config, output, policies, samplers, split, seeds):
    import tinker
    c=read(config);validate_config(c);output.mkdir(parents=True,exist_ok=True)
    rows,pools,splits=load_panel(HERE/'panel');rows=configured_rows(rows,pools,c)
    meter=Meter(output/'usage.json',c);backend=Backend(c,meter);backend.sampler_paths=samplers
    metadata=dict(configuration=c,policies=policies,samplers=samplers,split=split,seeds=seeds,
                  sources={p.name:digest(p) for p in sorted((HERE/'source').glob('*.py'))},evaluation_code_sha256=digest(Path(__file__)))
    if (output/'experiment.json').exists() and read(output/'experiment.json')!=metadata:raise ValueError('Evaluation drift')
    save(output/'experiment.json',metadata)
    caps=(await meter.wait(tinker.RestClient().get_server_capabilities())).model_dump(mode='json')
    if c['model'] not in str(caps):raise RuntimeError('Free model not advertised')
    storage=(await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
    if storage['effective_rate_usd_per_gigabyte_month']!=0:raise RuntimeError('Storage not free')
    backend.service=tinker.ServiceClient(display_name='Medchem matched sweep evaluation')
    success=False
    try:
        arms={}
        for arm,checkpoint in policies.items():
            folder=output/arm;expected=receipt(c,checkpoint,splits[split],seeds,split)
            if (folder/'receipt.json').exists() and read(folder/'receipt.json')!=expected:raise ValueError('Evaluation receipt mismatch')
            save(folder/'receipt.json',expected)
            client=await backend.sampler_at(checkpoint)
            batches=await asyncio.gather(*(backend.batch(client,folder/eid,seeds,checkpoint,rows[eid],pools[eid]) for eid in splits[split]),return_exceptions=True)
            results=[]
            for batch in batches:
                if isinstance(batch,BaseException):raise batch
                results.extend(batch[0])
            if len(results)!=len(splits[split])*len(seeds):raise ValueError('Incomplete evaluation')
            save(folder/'summary.json',aggregate(results));arms[arm]=results
        if set(arms)=={'base','selected'}:save(output/'comparison.json',compare(arms))
        save(output/'complete.json',dict(status='complete'));success=True
    finally:await backend.close(success)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();plan=read(a.plan)
    try:asyncio.run(evaluate(a.config,a.output,plan['policies'],plan['samplers'],plan['split'],plan['seeds']))
    except BaseException as exc:
        save(a.output/'interruption.json',dict(type=type(exc).__name__,reason=str(exc)));raise
