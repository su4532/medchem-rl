"""Live positive control for the shared callback entry point."""
import argparse
import asyncio
import importlib.util
from pathlib import Path
from statistics import mean
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SHARED=ROOT.parent/'post_step_probe'/'tinker_ppo.py'
COIN=ROOT.parent/'rl_synthetic_coin_positive_control_balanced_20261208'
spec=importlib.util.spec_from_file_location('coin_history',COIN/'run.py')
coin=importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
spec=importlib.util.spec_from_file_location('shared_ppo',SHARED)
ppo=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppo)


def status(phase):
    coin.save(OUT/'progress.json',dict(phase=phase,updated_at=time.time()))


async def main(max_records, zero_step=False):
    if (OUT/'report.json').exists():
        return
    status('restoring-starting-weights-and-optimizer')
    baseline=coin.read(COIN/'results/report.json')
    data=coin.read(COIN/'results/starting-batch.json')
    earlier=coin.read(ROOT.parent/'rl_synthetic_coin_exact_callback_probe_20261208/results/report.json')
    config=dict(coin.C, learning_rate=0. if zero_step else earlier['lr'],
                display_name='Synthetic coin validation of shared callback')
    initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
    episodes,advantages,_=coin.credit_batch(data['groups'][:3],'A')
    chunks=ppo.split_records(episodes,advantages,config['backward_token_budget'],max_records)
    sizes=list(map(len,chunks))
    assert sizes==([16,8] if max_records==16 else [24])
    assert [record['seed'] for chunk in chunks for record,_ in chunk]==coin.read(
        ROOT.parent/'rl_synthetic_coin_exact_callback_probe_20261208/results/batch-receipt.json')['seeds']
    meter=coin.Meter(OUT/'usage.json',1)
    backend=coin.NativeBackend(config,meter)

    async def retire_and_restore(path):
        await backend.close(False)
        backend.service=None
        await backend.connect(path)

    ok=False
    try:
        receipt_path=OUT/'sampler.json'
        if receipt_path.is_file():
            receipt=coin.read(receipt_path)
            backend.service=coin.tinker.ServiceClient(display_name=config['display_name']+' evaluation')
        else:
            await coin.require_training_slot()
            await backend.connect(initial['state'])
            status('one-guarded-ppo-update')
            try:
                summary,optimizer=await ppo.guarded_update(backend.training,chunks,config,initial['state'],
                    retire_and_restore,pipeline_depth=4,await_call=meter.wait)
            except ppo.RejectedOptimizerUpdate as exc:
                assert exc.restored and backend.current_checkpoint==initial['state']
                coin.save(OUT/'report.json',dict(status='rejected_and_restored',loss_before=exc.loss_before,
                    loss_after=exc.loss_after, batch_sizes=sizes, learning_rate=config['learning_rate'],
                    source=coin.digest(SHARED)))
                status('complete')
                ok=True
                return
            if zero_step:
                raise AssertionError('Zero learning rate control unexpectedly passed the post-step guard')
            assert summary['transport']=='ppo_callback' and summary['pipeline_depth']==1
            assert len(summary['audits'])==24 and summary['ppo_improvement']>0.
            coin.save(OUT/'update.json',dict(summary=summary,optimizer=optimizer.model_dump(mode='json')))
            status('publishing-weights')
            snap=await meter.wait(backend.training.save_weights_for_sampler('shared-callback-step'))
            receipt=dict(sampler=snap.path)
            coin.save(receipt_path,receipt)
        status('measuring-heads-probability')
        client=await meter.wait(backend.service.create_sampling_client(model_path=receipt['sampler']))
        ids,tokens=data['candidate']['prompt_ids'],data['candidate']['token_ids']
        scores=[await coin.score(client,meter,ids,tokens) for _ in range(3)]
        shift=mean(x['log_odds_heads'] for x in scores)-baseline['mean_log_odds_heads']['initial']
        coin.save(OUT/'report.json',dict(status='passed' if shift>baseline['threshold'] else 'failed',
            batch_sizes=sizes,learning_rate=config['learning_rate'],source=coin.digest(SHARED),
            baseline_heads=baseline['conditional_heads']['initial'],
            updated_heads=mean(x['conditional_heads'] for x in scores),log_odds_shift=shift,
            prior_native_heads=earlier['native']['heads_probability'],scores=scores))
        status('complete')
        ok=True
    finally:
        await coin.close_completed(backend,ok,OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-records',type=int,choices=(16,24),required=True)
    parser.add_argument('--zero-step', action='store_true')
    args=parser.parse_args()
    OUT=OUT/('zero-step' if args.zero_step else 'split' if args.max_records==16 else 'single')
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        asyncio.run(main(args.max_records, args.zero_step))
    except BaseException as exc:
        coin.save(OUT/'interruption.json',dict(error=type(exc).__name__,reason=str(exc),updated_at=time.time()))
        raise
