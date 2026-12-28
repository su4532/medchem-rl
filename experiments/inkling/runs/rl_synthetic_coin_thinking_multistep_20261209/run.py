"""Eight on-policy PPO steps for each coin thinking/reward condition."""
import argparse
import asyncio
from collections import Counter
import fcntl
import importlib.util
import json
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
ONE=ROOT.parent/'rl_synthetic_coin_thinking_20261209'
SPEC=importlib.util.spec_from_file_location('one_step_coin',ONE/'execution_v2/run.py')
m=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
UPDATES=8
TRAIN_SEED=913000000
EVAL_SEEDS=list(range(912100000,912100128))


def save(path,value):m.save(path,value)


def status(phase,**details):
    d=dict(phase=phase,at=time.time(),**details)
    save(OUT/'progress.json',d)
    print(json.dumps(d),flush=True)


def configuration():
    index=m.coin.read(ONE/'results/screen/report.json')['selected_index']
    return dict(index=index,initial=m.INITIAL,config=m.CONFIG,updates=UPDATES,
        group_size=m.GROUP_SIZE,mixed_groups=m.GROUPS,max_groups_per_step=m.GROUP_LIMIT,
        evaluation_seeds=EVAL_SEEDS,training_seed_base=TRAIN_SEED,
        conditions=[['thinking','A'],['thinking','B'],['direct','A'],['direct','B']],
        behavior='New immutable sampler snapshot and fresh on-policy batch after each optimizer step',
        first_batch='Reuse the exact one-step control batch within each mode',
        baseline=str(ONE/'results'),
        stop='Eight actual optimizer steps, or no mixed all-valid reward groups within 96 draws at a step',
        reward='One for the target final letter, zero for the other; target hidden from model',
        token_credit='Leave-one-out scalar sequence advantage on every generated token; prompt masked',
        evaluation='Unfiltered final choices, same 128 held-out seeds as starting policy; no mid-training held-out evaluations',
        checkpoint_strategy='Ephemeral immutable snapshots; persistent optimizer save only if free checkpoint headroom appears',
        source_sha256=m.coin.digest(Path(__file__)),utility_sha256=m.coin.digest(ONE/'execution_v2/run.py'),
        versions=m.VERSIONS)


async def batch(sampler,index,mode,target,step,version,folder):
    if step==1:
        b=m.coin.read(ONE/'results'/mode/'batch.json')
        assert b['status']=='ready'
        save(folder/'batch.json',dict(**b,source=str(ONE/'results'/mode/'batch.json')))
        return b['groups'],b['drawn']
    groups=[];drawn=[]
    for attempt in range(m.GROUP_LIMIT):
        status('collecting-on-policy',mode=mode,rewarded=target,step=step,
               groups_accepted=len(groups),draw=attempt)
        seeds=range(TRAIN_SEED+step*10000+attempt*8,TRAIN_SEED+step*10000+attempt*8+8)
        rows=await m.sample(sampler,index,mode,seeds,folder/'draws'/f'{attempt:02d}',version)
        s=m.summary(rows);drawn.append(s)
        if not s['invalid'] and s['counts'].get('A',0)>0 and s['counts'].get('B',0)>0:
            groups.append(rows)
        if len(groups)==m.GROUPS:break
    save(folder/'batch.json',dict(groups=groups,drawn=drawn,status='ready' if len(groups)==m.GROUPS else 'insufficient_mixed_groups'))
    return groups,drawn


async def run_condition(service,client,index,mode,target):
    folder=OUT/mode/f'reward-{target}'
    # A previous partial arm needs inspection, not an automatic replay of optimizers.
    if (folder/'state.json').exists():raise RuntimeError('Existing partial condition; inspect its live session and checkpoints')
    status('resetting-initial-weights-and-adam',mode=mode,rewarded=target)
    reset=await m.wait(client.load_state_with_optimizer(m.INITIAL['state']))
    save(folder/'reset.json',m.json_value(reset))
    version=m.INITIAL['state']
    sampler=await m.wait(service.create_sampling_client(model_path=m.INITIAL['sampler']))
    history=[];ending='optimizer_budget';completed=0
    for step in range(1,UPDATES+1):
        dest=folder/'training'/f'step-{step:02d}'
        groups,drawn=await batch(sampler,index,mode,target,step,version,dest)
        if len(groups)!=m.GROUPS:
            ending='insufficient_reward_diversity'
            save(dest/'no-update.json',dict(reason=ending,drawn=drawn,groups=len(groups)))
            break
        episodes,advantages,audits=m.coin.credit_batch(groups,target)
        assert all(r['behavior_version']==version for g in groups for r in g)
        chunks=m.native.split_records(episodes,advantages,m.CONFIG['backward_token_budget'],m.CONFIG['backward_max_records'])
        save(dest/'credit.json',dict(groups=audits,advantages=advantages,chunk_sizes=[len(c) for c in chunks]))
        async def abort(checkpoint):
            save(dest/'guard-failure.json',dict(version=checkpoint,optimizer_forbidden=True))
        async def received(i,result,local_audits):
            save(dest/'backward'/f'{i:02d}.json',dict(result=m.json_value(result),audits=local_audits))
        save(folder/'state.json',dict(phase='before-optimizer',step=step,version=version,model_id=client.model_id))
        status('ppo-update',mode=mode,rewarded=target,step=step)
        backward,optim=await m.native.guarded_update(client,chunks,m.CONFIG,version,abort,
            pipeline_depth=m.CONFIG['pipeline_depth'],await_call=m.wait,on_result=received)
        save(dest/'backward.json',backward)
        save(dest/'optimizer.json',m.json_value(optim))
        completed=step
        status('publishing-on-policy-snapshot',mode=mode,rewarded=target,step=step)
        sampler=await m.wait(client.save_weights_and_get_sampling_client(kind='snapshot'))
        version=f'{client.model_id}/{mode}-reward-{target}/after-step-{step}'
        save(dest/'sampler.json',dict(version=version,handle=sampler.get_sampler_handle(),persistent=False))
        selected=[r for g in groups for r in g]
        selected_counts=Counter(r['label'] for r in selected)
        all_counts=Counter()
        for d in drawn:all_counts.update(d['counts'])
        metric=dict(step=step,training_selected_counts=dict(selected_counts),all_drawn_counts=dict(all_counts),
                    training_reward=sum(r['label']==target for r in selected)/len(selected),
                    all_drawn_reward=all_counts[target]/sum(all_counts.values()),
                    mean_thinking_tokens=statistics.mean(r['thinking_tokens'] for r in selected),
                    max_likelihood_error=max(a['max'] for a in backward['audits']),
                    grad_l2=optim.metrics['unclipped_grad_l2:mean'],version=version)
        history.append(metric)
        save(dest/'metrics.json',metric)
        save(folder/'state.json',dict(phase='after-optimizer',step=step,version=version,model_id=client.model_id,history=history))
    status('final-evaluation',mode=mode,rewarded=target,completed_updates=completed,ending=ending)
    rows=await m.sample(sampler,index,mode,EVAL_SEEDS,folder/'evaluation',version)
    before=m.read_rows(ONE/'results'/mode/'baseline')
    result=dict(status='complete',mode=mode,rewarded=target,optimizer_steps=completed,ending=ending,
        before=m.summary(before),after=m.summary(rows),comparison=m.paired(before,rows,target),history=history,
        checkpoint=None,checkpoint_note='Ephemeral weights; raw evidence and sampler receipts retained')
    if mode=='direct':
        prompt,_,_=m.rendering(index,mode)
        result['direct_probability']=await m.coin.score(sampler,type('Wait',(),{'wait':staticmethod(m.wait)})(),prompt['input_ids'],prompt['token_ids'])
    usage=(await m.wait(m.tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
    if usage['effective_rate_usd_per_gigabyte_month']==0 and sum(x['checkpoint_count'] for x in usage['data'])<98:
        ckpt=await m.wait(client.save_state(f'coin-multistep-{mode}-{target}',ttl_seconds=604800))
        result['checkpoint']=ckpt.path;result['checkpoint_note']='Seven-day optimizer checkpoint'
    save(folder/'result.json',result)
    save(folder/'state.json',dict(phase='complete',step=completed,version=version,model_id=client.model_id))
    return result


async def run():
    config=configuration()
    plan=OUT/'plan.json'
    if plan.exists() and m.coin.read(plan)!=config:raise RuntimeError('Frozen multistep configuration changed')
    save(plan,config)
    if (OUT/'report.json').exists():return
    m.check_dependencies()
    save(OUT/'offline-audit.json',m.offline_check(config['index']))
    await m.safety_receipt(OUT/'access.json')
    await m.coin.require_training_slot()
    service=m.tinker.ServiceClient(display_name='Eight-step coin RL with thinking comparison')
    ok=False
    try:
        status('creating-trainer')
        client=await m.wait(service.create_training_client_from_state_with_optimizer(m.INITIAL['state']))
        info=client.get_info().model_dump(mode='json')
        assert info['model_data']['model_name']==m.coin.FREE_MODEL and info['lora_rank']==m.CONFIG['rank']
        save(OUT/'model.json',dict(model_id=client.model_id,info=info))
        results=[]
        for mode,target in config['conditions']:
            existing=OUT/mode/f'reward-{target}'/'result.json'
            result=m.coin.read(existing) if existing.exists() else await run_condition(service,client,config['index'],mode,target)
            results.append(result);save(OUT/'partial-report.json',dict(results=results))
        save(OUT/'report.json',dict(status='complete',results=results,scope='Up to eight on-policy updates per cell; one training run per condition'))
        status('complete');ok=True
    finally:
        await m.wait(service.close('success' if ok else 'errored'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.run:asyncio.run(run())
        else:
            m.check_dependencies()
            print(json.dumps(dict(plan=configuration(),audit=m.offline_check(configuration()['index'])),indent=2))
