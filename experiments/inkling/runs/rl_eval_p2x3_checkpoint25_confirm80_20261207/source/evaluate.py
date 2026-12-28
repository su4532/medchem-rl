"""Collect exactly80 fresh paired rollouts, with sampling clients only."""
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import tinker
from provider import Backend,FREE_MODEL
from environment import digest,save
from common import read
from maintenance import compress_episode

ROOT=Path(__file__).resolve().parents[1]


class Meter:
    def __init__(self,path,config):
        self.path,self.config=path,config
        self.state=read(path) if path.exists() else dict(started_at=time.time(),sample_calls=0,completion_tokens=0,reserved_tokens=0)
        self.state['completion_tokens']+=self.state['reserved_tokens'];self.state['reserved_tokens']=0
        save(path,self.state)
    def check(self):
        if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('Insufficient local disk headroom')
        if self.state['sample_calls']>=60000:raise RuntimeError('Bounded sampling-call limit reached')
        if self.state['completion_tokens']+self.state['reserved_tokens']>=245760000:raise RuntimeError('Bounded completion-token limit reached')
    async def wait(self,operation):return await asyncio.wait_for(operation,self.config['operation_timeout_seconds'])
    def reserve(self,tokens):
        self.check();self.state['sample_calls']+=1;self.state['reserved_tokens']+=tokens;save(self.path,self.state)
    def settle(self,reserved,used):
        self.state['reserved_tokens']-=reserved;self.state['completion_tokens']+=used;save(self.path,self.state)


class SamplingOnlyBackend(Backend):
    async def connect(self,*args,**kwargs):raise RuntimeError('Training client creation forbidden in confirmation')
    async def update(self,*args,**kwargs):raise RuntimeError('Optimizer/training forbidden in confirmation')
    async def save_state(self,*args,**kwargs):raise RuntimeError('Training checkpoint writes forbidden in confirmation')


def verify_frozen():
    for rel,expected in read(ROOT/'frozen-hashes.json').items():
        if digest(ROOT/rel)!=expected:raise RuntimeError('Frozen confirmation input changed: '+rel)


async def main():
    lock=(ROOT/'results/run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_frozen();plan=read(ROOT/'plan.json');config=read(ROOT/'configuration.json');pairs=read(ROOT/'pairs.json')
    if (ROOT/'results/report.json').exists():return
    assert config['model']==FREE_MODEL and len(pairs)==plan['paired_seeds']==80
    versions={name:importlib.metadata.version(name) for name in ['tinker','tml-renderers','torch','numpy']}
    assert versions==read(ROOT/'runtime.json'),'Runtime dependency drift'
    meter=Meter(ROOT/'results/usage.json',config);meter.check()
    rest=tinker.RestClient();caps=await meter.wait(rest.get_server_capabilities())
    if FREE_MODEL not in str(caps):raise RuntimeError('Free route unavailable; no paid fallback')
    usage=await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    if usage.effective_rate_usd_per_gigabyte_month!=0:raise RuntimeError('Checkpoint storage is not free')
    backend=SamplingOnlyBackend(config,meter);backend.semaphore=asyncio.Semaphore(plan['max_concurrent_episodes'])
    backend.service=tinker.ServiceClient(display_name=config['display_name']);ok=False;active={}
    def update_progress(phase):
        folders=list((ROOT/'results/pairs').glob('pair-*'))
        completed_pairs=sum(all((folder/('sample-'+c)/'result.json').exists() for c in ['baseline','checkpoint25']) for folder in folders)
        completed_rollouts=sum(len(list(folder.glob('sample-*/result.json'))) for folder in folders)
        save(ROOT/'results/progress.json',dict(phase=phase,total_pairs=80,total_rollouts=160,
            completed_pairs=completed_pairs,completed_rollouts=completed_rollouts,active=dict(active),
            training_clients_created=0,updated_at=time.time()))
    try:
        update_progress('creating-sampling-clients');clients={}
        for condition,policy in plan['policies'].items():
            info=await meter.wait(rest.get_weights_info_by_tinker_path(policy['sampler']))
            if info.base_model!=FREE_MODEL:raise RuntimeError('Copied policy is not the free model')
            client=await meter.wait(backend.service.create_sampling_client(model_path=policy['sampler']))
            clients[condition]=backend.limit(client)
        row,data=read(ROOT/'private/row.json'),read(ROOT/'private/environment.json')
        queue=asyncio.Queue()
        for pair in pairs:
            folder=ROOT/'results/pairs'/f"pair-{pair['pair']:03d}"
            if not all((folder/('sample-'+c)/'result.json').exists() for c in ['baseline','checkpoint25']):queue.put_nowait(pair)
        async def worker(index):
            while not queue.empty():
                try:pair=queue.get_nowait()
                except asyncio.QueueEmpty:return
                folder=ROOT/'results/pairs'/f"pair-{pair['pair']:03d}"
                for condition in pair['order']:
                    active[str(index)]=dict(pair=pair['pair'],condition=condition,seed=pair['seed'])
                    update_progress('collecting')
                    sample=folder/('sample-'+condition)
                    await backend.episode(clients[condition],sample,pair['seed'],plan['policies'][condition]['sampler'],row,data)
                    await asyncio.to_thread(compress_episode,sample,ROOT)
                    update_progress('collecting')
                save(folder/'pair-complete.json',dict(pair=pair['pair'],seed=pair['seed'],completed_at=time.time()))
                active.pop(str(index),None);update_progress('collecting')
        tasks=[asyncio.create_task(worker(i)) for i in range(plan['max_concurrent_episodes'])]
        try:await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True);raise
        update_progress('independent-replay')
        replay=subprocess.run([sys.executable,str(ROOT/'audit_results.py')],cwd=ROOT,text=True,capture_output=True)
        (ROOT/'results/replay.log').write_text(replay.stdout+replay.stderr)
        if replay.returncode:raise RuntimeError('Independent episode replay failed')
        verify_frozen();update_progress('analyzing')
        import analyze
        await asyncio.to_thread(analyze.main)
        update_progress('complete');ok=True
    finally:
        await backend.close(ok);lock.close()


if __name__=='__main__':
    try:asyncio.run(main())
    except BaseException as error:
        save(ROOT/'results/interruption.json',dict(type=type(error).__name__,reason=str(error),updated_at=time.time()))
        raise
