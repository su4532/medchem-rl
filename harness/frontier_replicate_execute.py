"""Execute, replay, archive and independently verify the two fresh repeats."""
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


def archive_payload(root):
    """Exclude only this run's mutable receipts/logs, retaining nested evidence."""
    root=Path(root)
    excluded={'archive-files.json','archive-receipt.json','archive-and-relocation-verification.json'}
    files=[]
    for path in root.rglob('*'):
        if not path.is_file():continue
        relative=path.relative_to(root)
        if len(relative.parts)==1 and (path.name in excluded or path.suffix in ('.log','.lock')):continue
        files.append(path)
    cfg=json.loads((root/'benchmark.json').read_text())
    required=set(cfg['evidence_sha256'])|set(cfg.get('transport_amendment_files_sha256',{}))
    missing=required-{str(path.relative_to(root)) for path in files}
    if missing:raise ValueError('Archive omits required evidence: '+repr(sorted(missing)))
    return sorted(files)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--codex-workers',type=int,default=24);p.add_argument('--qwen-workers',type=int,default=16)
    p.add_argument('--postprocess-only',action='store_true',help='Replay saved complete episodes, then archive and verify; never launch model workers.')
    a=p.parse_args();root=a.root.resolve();here=Path(__file__).resolve().parent;started=time.time()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def stage(name,args):
        with (root/(name+'.log')).open('a') as output:proc=subprocess.Popen([sys.executable,'-B',*args],stdout=output,stderr=subprocess.STDOUT,env=env)
        while proc.poll() is None:
            save(root/'execution.json',dict(status=name,pid=os.getpid(),worker_pid=proc.pid,started_at_unix=started,updated_at_unix=time.time()));time.sleep(5)
        if proc.returncode:
            save(root/'execution.json',dict(status='failed',stage=name,returncode=proc.returncode,finished_at_unix=time.time()));raise SystemExit(proc.returncode)
    if not a.postprocess_only:
        stage('models',[str(here/'frontier_replicate.py'),'run','--root',str(root),'--codex-workers',str(a.codex_workers),'--qwen-workers',str(a.qwen_workers)])
    stage('report',[str(here/'frontier_replicate_report.py'),'--root',str(root),'--workers','4'])
    results=json.loads((root/'results.json').read_text())
    with (root/'preflight/environments.csv').open() as f:bounds={r['environment']:(float(r['worst_reward_lower_bound']),float(r['best_reward_upper_bound'])) for r in csv.DictReader(f)}
    checked=0
    for rep in (2,3):
        for path in (root/f'replicate-{rep}/runs').glob('*/*/evaluation.private.json'):
            r=json.loads(path.read_text());m=r['metrics'];lo,hi=bounds[r['environment']]
            assert lo-1e-10<=m['net_reward']<=hi+1e-10
            assert abs(m['net_reward']-(m['improvement']-.01*m['query_count']))<1e-10
            checked+=1
    assert checked==1600
    save(root/'final-audit.json',dict(status='PASS',new_episodes=1600,total_episodes=2400,
        new_responses=results['new_responses'],new_executed_decisions=results['new_executed_decisions'],
        menu_relaxed_reward_bounds='PASS',results_sha256=digest(root/'results.json')))
    save(root/'execution.json',dict(status='archiving',pid=os.getpid(),started_at_unix=started,updated_at_unix=time.time()))
    files=archive_payload(root)
    save(root/'archive-files.json',{'files':[dict(file=str(p.relative_to(root)),size=p.stat().st_size,sha256=digest(p)) for p in files]})
    archive=here.parent/'output'/(root.name+'-results.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as output:
        for path in files+[root/'archive-files.json']:output.add(path,arcname=root.name+'/'+str(path.relative_to(root)),recursive=False)
    save(root/'archive-receipt.json',dict(path=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,files=len(files)+1))
    stage('verify',[str(here/'verify_frontier_replicates.py'),'--root',str(root)])
    save(root/'execution.json',dict(status='complete',started_at_unix=started,finished_at_unix=time.time()))
    print(json.dumps({'status':'complete','episodes':2400,'archive':str(archive)}),flush=True)


if __name__=='__main__':main()
