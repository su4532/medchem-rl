"""Isolate native PPO request boundaries on the saved one-token coin batch."""
import argparse
import asyncio
from collections import Counter
import fcntl
import importlib.util
import math
from pathlib import Path
from statistics import mean
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
CONTROL=ROOT.parent/'rl_synthetic_coin_positive_control_balanced_20261208'
PRIOR=ROOT.parent/'rl_synthetic_coin_optimizer_probe_20261208'
spec=importlib.util.spec_from_file_location('coin_control',CONTROL/'run.py')
coin=importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
import native

TESTS=('first_chunk_only','last_chunk_only','reversed_chunks')


def save(relative,data):
    coin.save(OUT/relative,data)


def status(phase,trial=None,**details):
    save('progress.json',dict(phase=phase,trial=trial,updated_at=time.time(),**details))


def inputs():
    base=coin.read(CONTROL/'results/starting-batch.json')
    groups=base['groups']
    batch,advantages,_=coin.credit_batch(groups,'A')
    old=coin.read(CONTROL/'results/reward-heads/credit.json')
    assert old['advantages']==advantages and len(batch)==32
    c=coin.C
    chunks=native.split_records(batch,advantages,c['backward_token_budget'],c['backward_max_records'])
    assert list(map(len,chunks))==[24,8]
    for chunk in chunks:
        assert all(record['label']=='A' if advantage>0 else record['label']=='B' for record,advantage in chunk)
        assert math.isclose(sum(advantage for _,advantage in chunk),0.,abs_tol=1e-10)
    return base,chunks


async def test(name,chunks,initial,batch,baseline):
    folder=OUT/name
    result_path=folder/'result.json'
    if result_path.is_file():
        return coin.read(result_path)
    config=dict(coin.C,display_name=f'Synthetic PPO chunk isolation: {name}')
    meter=coin.Meter(folder/'usage.json',1)
    backend=coin.NativeBackend(config,meter)
    receipt_path=folder/'sampler.json'
    ok=False
    try:
        if receipt_path.is_file():
            receipt=coin.read(receipt_path)
            backend.service=coin.tinker.ServiceClient(display_name=config['display_name']+' scoring')
        else:
            status('restoring-shared-optimizer',name)
            await coin.require_training_slot()
            info=await backend.connect(initial['state'])
            coin.save(folder/'provider-info.json',info)
            plan=[dict(count=len(chunk),labels=dict(Counter(record['label'] for record,_ in chunk)),
                     reward_advantage_sum=sum(a for r,a in chunk if r['label']=='A'),
                     seeds=[record['seed'] for record,_ in chunk]) for chunk in chunks]
            coin.save(folder/'chunk-plan.json',plan)

            async def retire_and_restore(path):
                await backend.close(False)
                backend.service=None
                await backend.connect(path)

            def on_result(index,response,audits):
                coin.save(folder/f'backward-{index:02d}.json',
                          dict(completion_likelihood_audits=audits,metrics=response.metrics))
                status('serial-backward-completed',name,requests_completed=index+1,requests=len(chunks))

            status('serial-backward',name,requests=len(chunks))
            summary,optimizer=await native.guarded_update(backend.training,chunks,config,initial['state'],
                retire_and_restore,pipeline_depth=1,await_call=meter.wait,on_result=on_result)
            coin.save(folder/'optimizer.json',optimizer.model_dump(mode='json'))
            coin.save(folder/'backward-summary.json',summary)
            status('saving-sampler-weights',name)
            snapshot=await meter.wait(backend.training.save_weights_for_sampler('one-heads-update'))
            receipt=dict(sampler=snapshot.path)
            coin.save(receipt_path,receipt)
        status('rescoring-published-weights',name)
        sampler=await meter.wait(backend.service.create_sampling_client(model_path=receipt['sampler']))
        ids,tokens=batch['candidate']['prompt_ids'],batch['candidate']['token_ids']
        scores=[await coin.score(sampler,meter,ids,tokens) for _ in range(3)]
        coin.save(folder/'scores.json',scores)
        odds=mean(x['log_odds_heads'] for x in scores)
        log=coin.read(folder/'backward-summary.json')
        delta=odds-baseline['mean_log_odds_heads']['initial']
        norm=coin.read(folder/'optimizer.json')['metrics']['unclipped_grad_l2:mean']
        output=dict(heads_probability=mean(x['conditional_heads'] for x in scores),
            heads_log_odds_delta=delta,request_sizes=list(map(len,chunks)),grad_l2=norm,
            max_completion_likelihood_error=max(a['max'] for a in log['audits']),
            repeated_log_odds_range=max(x['log_odds_heads'] for x in scores)-min(x['log_odds_heads'] for x in scores),
            sampler=receipt['sampler'])
        coin.save(result_path,output)
        ok=True
    finally:
        await coin.close_completed(backend,ok,folder)
    return output


async def main():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for base in (ROOT,CONTROL,coin.REFERENCE,PRIOR):
            for path,wanted in coin.read(base/'frozen-hashes.json').items():
                assert coin.digest(base/path)==wanted,path
        initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
        baseline=coin.read(CONTROL/'results/report.json')
        earlier=coin.read(PRIOR/'results/report.json')
        batch,chunks=inputs()
        first,last=chunks
        assignments=dict(zip(TESTS,([first],[last],[last,first]),strict=True))
        results={}
        for name,requests in assignments.items():
            results[name]=await test(name,requests,initial,batch,baseline)
        save('report.json',dict(status='complete',initial=baseline['conditional_heads']['initial'],
            prior_serial_forward_order=earlier['comparisons']['serial_two_chunks']['conditional_heads'],
            prior_single_combined_request=earlier['comparisons']['serial_one_chunk']['conditional_heads'],
            results=results,threshold=baseline['threshold']))
        status('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run:
        try:
            asyncio.run(main())
        except BaseException as exc:
            save('interruption.json',dict(error=type(exc).__name__,reason=str(exc),updated_at=time.time()))
            raise
    else:
        batch,chunks=inputs()
        print('Verified reuse of batch and heads advantages:',[len(c) for c in chunks])
