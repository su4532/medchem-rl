"""Compare native and custom PPO on the exact failing 24-record batch."""
import argparse
import asyncio
import fcntl
import importlib.util
from pathlib import Path
from statistics import mean
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
PRECEDING=ROOT.parent/'rl_synthetic_coin_chunk_isolation_20261208'
STEP_PROBE=ROOT.parent/'rl_synthetic_coin_step_size_probe_20261208'
spec=importlib.util.spec_from_file_location('coin_isolation',PRECEDING/'run.py')
isolation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(isolation)
coin=isolation.coin
from provider import Backend


def save(path,data):
    coin.save(OUT/path,data)


def status(phase):
    save('progress.json',dict(phase=phase,updated_at=time.time()))


async def main():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for folder in (ROOT,PRECEDING,STEP_PROBE):
            for path,wanted in coin.read(folder/'frozen-hashes.json').items():
                assert coin.digest(folder/path)==wanted,path
        prior=coin.read(STEP_PROBE/'results/report.json')
        matched=prior['repeat_outcomes']['tenth_lr']
        settings=coin.read(STEP_PROBE/'results/tenth_lr/settings.json')
        baseline=coin.read(isolation.CONTROL/'results/report.json')
        initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
        batch,chunks=isolation.inputs()
        episodes=[[record] for record,_ in chunks[0]]
        advantages=[[a] for _,a in chunks[0]]
        assert len(episodes)==24 and matched['request_sizes']==[24]
        assert matched['heads_log_odds_delta']<0.
        actual=coin.read(STEP_PROBE/'results/tenth_lr/chunk-plan.json')
        assert [record['seed'] for record,_ in chunks[0]]==actual[0]['seeds']
        config=dict(coin.C,display_name='Coin original callback on 16 plus 8 records',backward_max_records=16,**settings)
        backend=Backend(config,coin.Meter(OUT/'usage.json',1))
        ok=False
        try:
            checkpoint_path=OUT/'sampler.json'
            if checkpoint_path.is_file():
                receipt=coin.read(checkpoint_path)
                backend.service=coin.tinker.ServiceClient(display_name=config['display_name']+' scoring')
            else:
                status('restoring-identical-starting-state')
                await coin.require_training_slot()
                info=await backend.connect(initial['state'])
                save('provider-info.json',info)
                save('settings.json',settings)
                save('batch-receipt.json',dict(count=len(episodes),seeds=actual[0]['seeds'],advantages=advantages))
                status('one-original-callback-optimizer-step')
                await backend.update(episodes,advantages,OUT)
                status('publishing-updated-sampler-weights')
                snapshot=await backend.meter.wait(backend.training.save_weights_for_sampler('after-one-step'))
                receipt=dict(sampler=snapshot.path)
                save('sampler.json',receipt)
            status('rescoring-updated-sampler')
            sampler=await backend.meter.wait(backend.service.create_sampling_client(model_path=receipt['sampler']))
            ids,tokens=batch['candidate']['prompt_ids'],batch['candidate']['token_ids']
            scores=[await coin.score(sampler,backend.meter,ids,tokens) for _ in range(3)]
            save('scores.json',scores)
            odds=mean(x['log_odds_heads'] for x in scores)
            shift=odds-baseline['mean_log_odds_heads']['initial']
            audits=coin.read(OUT/'likelihood-audit.json')
            assert audits['pass_guard'] and len(audits['records'])==24
            metrics=coin.read(OUT/'forward-backward.json')
            assert metrics['chunks']==2 and metrics['active_records']==24
            save('report.json',dict(status='complete',native=matched,
                starting_heads_probability=baseline['conditional_heads']['initial'],
                callback_updated_heads_probability=mean(x['conditional_heads'] for x in scores),
                callback_log_odds_delta=shift,callback_pass=shift>baseline['threshold'],
                lr=settings['learning_rate'],records=len(episodes)))
            status('complete')
            ok=True
        finally:
            await coin.close_completed(backend,ok,OUT)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true',required=True)
    p.parse_args()
    try:
        asyncio.run(main())
    except BaseException as exc:
        save('interruption.json',dict(error=type(exc).__name__,reason=str(exc),updated_at=time.time()))
        raise
