"""Isolate a native PPO sign reversal on the saved heads-only coin batch."""
import argparse
import asyncio
import fcntl
import importlib.util
from pathlib import Path
from statistics import mean
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
CONTROL=ROOT.parent/'rl_synthetic_coin_positive_control_balanced_20261208'
spec=importlib.util.spec_from_file_location('coin_control',CONTROL/'run.py')
coin=importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
import integration


def status(phase, trial):
    coin.save(OUT/'progress.json',dict(phase=phase,trial=trial,updated_at=time.time()))


async def trial(name, initial, batch, baseline, **overrides):
    folder=OUT/name
    completed=folder/'result.json'
    if completed.is_file():
        return coin.read(completed)
    receipt_path=folder/'checkpoint.json'
    config=dict(coin.C,display_name=f'Synthetic coin optimizer diagnostic: {name}',**overrides)
    assert config['model']==coin.FREE_MODEL
    backend=coin.NativeBackend(config,coin.Meter(folder/'usage.json',1))
    ok=False
    try:
        if receipt_path.is_file():
            receipt=coin.read(receipt_path)
            backend.service=coin.tinker.ServiceClient(display_name=config['display_name']+' rescore')
        else:
            status('restoring-original-optimizer-state',name)
            await coin.require_training_slot()
            info=await backend.connect(initial['state'])
            coin.save(folder/'provider-info.json',info)
            episodes, advantages, groups=coin.credit_batch(batch['groups'],'A')
            assert advantages==coin.read(CONTROL/'results/reward-heads/credit.json')['advantages']
            coin.save(folder/'credit.json',dict(advantages=advantages,groups=groups))
            coin.save(folder/'settings.json',{k:config[k] for k in
                ('learning_rate','adam_beta1','adam_beta2','adam_eps','grad_clip_norm','weight_decay','loss_divisor','backward_max_records')})
            status('one-native-optimizer-step-with-serial-backward',name)
            await backend.update(episodes,advantages,folder)
            status('publishing-saved-checkpoint',name)
            state=await backend.save_state('after-one-heads-update')
            await backend.sampler_at(state)
            receipt=dict(state=state,sampler=backend.sampler_paths[state])
            coin.save(receipt_path,receipt)
        status('rescoring-checkpoint',name)
        sampler=await backend.meter.wait(backend.service.create_sampling_client(model_path=receipt['sampler']))
        ids,tokens=batch['candidate']['prompt_ids'],batch['candidate']['token_ids']
        results=[]
        for _ in range(3):
            results.append(await coin.score(sampler,backend.meter,ids,tokens))
            coin.save(folder/'scores.json',results)
        odds=mean(r['log_odds_heads'] for r in results)
        delta=odds-baseline['mean_log_odds_heads']['initial']
        metrics=coin.read(folder/'forward-backward.json')
        assert metrics['pipeline_depth']==1 and metrics['active_records']==32
        optimizer=coin.read(folder/'optimizer.json')['metrics']
        p=mean(r['conditional_heads'] for r in results)
        result=dict(conditional_heads=p,head_log_odds=odds,head_log_odds_delta=delta,
            learning_rate=config['learning_rate'],backward_chunks=metrics['chunks'],pipeline_depth=1,
            grad_norm=optimizer['unclipped_grad_l2:mean'],checkpoint=receipt)
        coin.save(completed,result)
        status('scored',name)
        ok=True
    finally:
        await coin.close_completed(backend,ok,folder)
    return result


async def main():
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for name,h in coin.read(ROOT/'frozen-hashes.json').items():
            assert coin.digest(ROOT/name)==h,name
        for folder in (CONTROL,coin.REFERENCE):
            for name,h in coin.read(folder/'frozen-hashes.json').items():
                assert coin.digest(folder/name)==h,name
        source=CONTROL/'results'
        baseline=coin.read(source/'report.json')
        callback=coin.read(source/'heads-callback-diagnostic/report.json')
        batch=coin.read(source/'starting-batch.json')
        initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
        assert baseline['status']=='failed_directional_check' and callback['callback_moves_toward_reward']
        old=coin.read(source/'reward-heads/forward-backward.json')
        assert old['chunks']==2 and old['active_records']==32 and old['pipeline_depth']==4
        integration.PIPELINE_DEPTH=1
        threshold=baseline['threshold']
        comparisons={}
        comparisons['serial_two_chunks']=await trial('serial_two_chunks',initial,batch,baseline)
        if comparisons['serial_two_chunks']['head_log_odds_delta']<=threshold:
            comparisons['serial_one_chunk']=await trial('serial_one_chunk',initial,batch,baseline,
                backward_max_records=32)
            if comparisons['serial_one_chunk']['head_log_odds_delta']<=threshold:
                comparisons['serial_one_chunk_small_step']=await trial('serial_one_chunk_small_step',initial,batch,baseline,
                    backward_max_records=32,learning_rate=coin.C['learning_rate']/10)
        report=dict(status='complete',threshold=threshold,starting_p_heads=baseline['conditional_heads']['initial'],
            previous_native_pipelined=dict(conditional_heads=baseline['conditional_heads']['A'],
                head_log_odds_delta=baseline['change_log_odds_heads']['A']),
            original_callback=dict(conditional_heads=callback['callback_conditional_heads'],
                head_log_odds_delta=callback['callback_shift']),
            comparisons=comparisons)
        coin.save(OUT/'report.json',report)
        status('complete',None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.parse_args()
    try:
        asyncio.run(main())
    except BaseException as exc:
        coin.save(OUT/'interruption.json',dict(error=type(exc).__name__,reason=str(exc),updated_at=time.time()))
        raise
