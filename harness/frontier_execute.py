"""Run the model suite and local baselines, then replay and report completion."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--baseline-workers',type=int,default=3)
    args=p.parse_args();root=args.root.resolve();here=Path(__file__).resolve().parent
    if (root/'PAUSE_REQUESTED').exists():
        raise RuntimeError('Run is paused; do not start inference')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    jobs={}
    for label,command,workers in [('models','run',args.workers),('baselines','baselines',args.baseline_workers)]:
        cmd=[sys.executable,'-B',str(here/'frontier_benchmark.py'),command,'--root',str(root),'--workers',str(workers)]
        with (root/(label+'.log')).open('a') as log:
            process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        jobs[label]=process
    started=time.time()
    while True:
        codes={label:process.poll() for label,process in jobs.items()}
        save(root/'execution.json',dict(status='running' if any(v is None for v in codes.values()) else 'workers_finished',
             pid=os.getpid(),worker_pids={k:v.pid for k,v in jobs.items()},returncodes=codes,started_at_unix=started,updated_at_unix=time.time()))
        if all(v is not None for v in codes.values()):
            break
        time.sleep(5)
    if any(codes.values()) or (root/'PAUSE_REQUESTED').exists():
        save(root/'execution.json',dict(status='paused' if (root/'PAUSE_REQUESTED').exists() else 'failed',returncodes=codes,finished_at_unix=time.time()))
        raise SystemExit(1)
    save(root/'execution.json',dict(status='replaying_and_reporting',returncodes=codes,pid=os.getpid(),updated_at_unix=time.time()))
    with (root/'report.log').open('a') as log:
        result=subprocess.run([sys.executable,'-B',str(here/'frontier_report.py'),'--root',str(root),'--require-complete'],
                              stdout=log,stderr=subprocess.STDOUT,env=env)
    save(root/'execution.json',dict(status='complete' if result.returncode==0 else 'report_failed',
         returncodes={**codes,'report':result.returncode},finished_at_unix=time.time()))
    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
