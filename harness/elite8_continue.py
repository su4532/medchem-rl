"""Disjoint continuation after the original controller's GPT-provider hold.

Frozen inference code, prompts, settings, threads and evidence are unchanged.
Only a fully evidenced missing usage notification is reconciled without inference.
The original controller retains its active episodes and Qwen queue.
"""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import time

from benchmark import save,digest
from elite8_run import ARMS,episode,freeze,report,verify,summarize
from elite8_usage_recovery import recover
from gap95_run import immutable


async def run(root):
    freeze(root)
    lock=(root/'continuation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert 'INFRASTRUCTURE HOLD codex' in (root/'controller.log').read_text()
    rows=json.loads((root/'manifest.private.json').read_text())['environments']
    plan_path=root/'continuation-plan.json'
    if plan_path.exists():plan=json.loads(plan_path.read_text())
    else:
        jobs=[];original_active=[]
        for rep in range(1,9):
            for eid in rows:
                for arm in ARMS:
                    if arm[0]=='qwen-native':continue
                    folder=root/'episodes'/arm[0]/f'repeat-{rep}'/eid
                    if (folder/'evaluation.private.json').exists():continue
                    if folder.exists() and not (folder/'infrastructure-interruption.json').exists():
                        original_active.append(str(folder));continue
                    jobs.append(dict(arm=arm[0],eid=eid,rep=rep))
        plan=dict(jobs=jobs,original_active=original_active,
            source_files={str(Path(__file__).resolve()):digest(__file__),
                          str(Path(__file__).with_name('elite8_usage_recovery.py').resolve()):digest(Path(__file__).with_name('elite8_usage_recovery.py'))},
            inference_transport_changed=False,maximum_combined_codex_concurrency=12,
            original_hold='Original controller holds all new GPT work; active episodes and Qwen remain its responsibility.')
        immutable(plan_path,plan)
    assert all(digest(p)==h for p,h in plan['source_files'].items())
    queue=asyncio.Queue();hold=asyncio.Event();active=0
    for job in plan['jobs']:queue.put_nowait(job)
    def original_count():
        return sum(not (Path(p)/'evaluation.private.json').exists() and
                   not (Path(p)/'infrastructure-interruption.json').exists() for p in plan['original_active'])
    def status():
        results=[json.loads(p.read_text()) for p in (root/'episodes').glob('*/*/*/evaluation.private.json')]
        save(root/'continuation-summary.json',summarize(rows,results))
    async def worker():
        nonlocal active
        while not queue.empty() and not hold.is_set():
            while active+original_count()>=12 and not hold.is_set():await asyncio.sleep(1)
            if hold.is_set() or queue.empty():break
            job=queue.get_nowait();arm=next(a for a in ARMS if a[0]==job['arm'])
            folder=root/'episodes'/arm[0]/f"repeat-{job['rep']}"/job['eid']
            if (folder/'evaluation.private.json').exists():continue
            active+=1
            try:
                # Recover only requests that completed and were already stopped by the original runner.
                for p in folder.glob('cycle-*/*/attempt-*'):
                    if (p/'started.json').exists() and not (p/'response.json').exists():recover(p)
                while True:
                    try:
                        result=await episode(root,rows[job['eid']],arm,job['rep']);break
                    except RuntimeError as error:
                        if str(error)!='Incomplete or multiple SDK generations':raise
                        candidates=[p for p in folder.glob('cycle-*/*/attempt-*') if (p/'started.json').exists() and not (p/'response.json').exists()]
                        assert len(candidates)==1
                        recover(candidates[0])
                        print('RECONCILED USAGE',str(candidates[0]),flush=True)
                print(json.dumps(dict(arm=arm[0],repeat=job['rep'],target=rows[job['eid']]['target'],passed=result['pass'],assays=result['metrics']['additional_assays'])),flush=True)
            except Exception as error:
                hold.set();save(folder/'continuation-interruption.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
                print('CONTINUATION HOLD',type(error).__name__,str(error),flush=True)
            finally:active-=1
            status()
    save(root/'continuation-controller.json',dict(pid=os.getpid(),jobs=len(plan['jobs']),original_active=original_count(),started_at_unix=time.time()))
    await asyncio.gather(*(worker() for _ in range(12)))
    status()
    # Avoid overlapping writes to the original controller's atomic report paths.
    with (root/'controller.lock').open('a') as old_lock:
        try:fcntl.flock(old_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:verify(root);report(root)
    save(root/'continuation-finished.json',dict(held=hold.is_set(),remaining=queue.qsize(),finished_at_unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    asyncio.run(run(p.parse_args().output.resolve()))
