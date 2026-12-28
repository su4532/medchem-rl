"""Check repeatability and step-size sensitivity of the isolated 24-record update."""
import argparse
import asyncio
import fcntl
import importlib.util
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
PRECEDING=ROOT.parent/'rl_synthetic_coin_chunk_isolation_20261208'
spec=importlib.util.spec_from_file_location('coin_isolation',PRECEDING/'run.py')
isolation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(isolation)
coin=isolation.coin
isolation.OUT=OUT


async def main():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for folder in (ROOT,PRECEDING):
            for path,wanted in coin.read(folder/'frozen-hashes.json').items():
                assert coin.digest(folder/path)==wanted,path
        preceding=coin.read(PRECEDING/'results/report.json')
        first=preceding['results']['first_chunk_only']
        baseline=coin.read(isolation.CONTROL/'results/report.json')
        assert first['heads_log_odds_delta'] < -baseline['threshold']
        batch,chunks=isolation.inputs()
        initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
        settings=coin.C
        outcomes={}
        for name,multiplier in (('exact_repeat',1.),('tenth_lr',.1)):
            if multiplier!=1. and outcomes['exact_repeat']['heads_log_odds_delta']>=-baseline['threshold']:
                break
            config=dict(settings,learning_rate=settings['learning_rate']*multiplier)
            coin.C=config
            coin.save(OUT/name/'settings.json',{key:config[key] for key in
                ('learning_rate','adam_beta1','adam_beta2','adam_eps','weight_decay','grad_clip_norm','loss_divisor')})
            outcomes[name]=await isolation.test(name,[chunks[0]],initial,batch,baseline)
        coin.save(OUT/'report.json',dict(status='complete',original_lr=settings['learning_rate'],
            prespecified_threshold=baseline['threshold'],original_outcome=first,repeat_outcomes=outcomes))
        isolation.status('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.parse_args()
    try:
        asyncio.run(main())
    except BaseException as exc:
        coin.save(OUT/'interruption.json',dict(error=type(exc).__name__,reason=str(exc),updated_at=time.time()))
        raise
