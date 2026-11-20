"""Run, verify and package the two-arm extension, retaining the parent experiment."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from benchmark import digest,save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--astra-workers',type=int,default=16);p.add_argument('--qwen-workers',type=int,default=8)
    a=p.parse_args();root=a.root.resolve();base=a.base.resolve();here=Path(__file__).resolve().parent
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    stages=[('models',[str(here/'frontier_extension.py'),'--root',str(root),'--base',str(base),
                     '--astra-workers',str(a.astra_workers),'--qwen-workers',str(a.qwen_workers)]),
            ('report',[str(here/'frontier_extension_report.py'),'--root',str(root),'--workers','4'])]
    started=time.time()
    for stage,command in stages:
        with (root/(stage+'.log')).open('a') as stream:
            proc=subprocess.Popen([sys.executable,'-B',*command],stdout=stream,stderr=subprocess.STDOUT,env=env)
        while proc.poll() is None:
            save(root/'execution.json',dict(status=stage,pid=os.getpid(),worker_pid=proc.pid,started_at_unix=started,updated_at_unix=time.time()))
            time.sleep(5)
        if proc.returncode:
            save(root/'execution.json',dict(status='failed',stage=stage,returncode=proc.returncode,finished_at_unix=time.time()))
            raise SystemExit(proc.returncode)
    results=json.loads((root/'results.json').read_text())
    with (base/'preflight/environments.csv').open() as stream:
        bounds={r['environment']:(float(r['worst_reward_lower_bound']),float(r['best_reward_upper_bound'])) for r in csv.DictReader(stream)}
    checked=0
    for pth in (root/'runs').glob('*/*/evaluation.private.json'):
        record=json.loads(pth.read_text());m=record['metrics'];lo,hi=bounds[record['environment']]
        assert lo-1e-10<=m['net_reward']<=hi+1e-10
        assert abs(m['net_reward']-(m['improvement']-.01*m['query_count']))<1e-10
        checked+=1
    assert checked==200
    save(root/'final-audit.json',dict(status='PASS',extension_episodes=checked,extension_failures=len(results['extension_failures']),
        responses=results['extension_responses'],executed_decisions=results['extension_executed_decisions'],
        menu_relaxed_reward_bounds='PASS',results_sha256=digest(root/'results.json')))
    save(root/'execution.json',dict(status='complete',started_at_unix=started,finished_at_unix=time.time()))
    files=sorted(f for f in root.rglob('*') if f.is_file() and f.suffix!='.lock' and not f.name.endswith('.log')
                 and f.name not in ('archive-files.json','archive-receipt.json'))
    save(root/'archive-files.json',dict(files=[dict(file=str(f.relative_to(root)),size=f.stat().st_size,sha256=digest(f)) for f in files]))
    archive=here.parent/'output'/(root.name+'-results.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as stream:
        for f in files+[root/'archive-files.json']:stream.add(f,arcname=root.name+'/'+str(f.relative_to(root)),recursive=False)
    save(root/'archive-receipt.json',dict(path=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,files=len(files)+1))
    print(json.dumps(dict(status='complete',archive=str(archive),episodes=200)),flush=True)


if __name__=='__main__':main()
