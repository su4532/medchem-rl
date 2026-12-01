"""Launch only after the saved-failure GPU replay passes; never duplicate a worker."""
from pathlib import Path
import datetime,hashlib,json,os,shlex,subprocess,time
root=Path(__file__).resolve().parents[1];repo=root.parent
record=root/'aws-run.json';run=json.loads(record.read_text())
env=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='',PYTHONUNBUFFERED='1')
helper='/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'
def command(args):
 p=subprocess.run(args,env=env,capture_output=True,text=True,timeout=90)
 if p.returncode:raise RuntimeError(p.stderr)
 return p.stdout.strip()
assert not run.get('command_id') and not run.get('controller_pid')
for _ in range(120):
 state=json.loads(command(['aws','ssm','get-command-invocation','--instance-id',run['instance_id'],'--command-id',run['diagnosis_command_id'],'--query','{status:Status,code:ResponseCode}','--output','json']))
 if state['status'] not in ('Pending','InProgress','Delayed'):break
 time.sleep(10)
else:raise TimeoutError('Diagnosis did not complete within the bounded wait')
assert state['status']=='Success',state
command(['aws','s3','cp',run['s3_prefix']+'/results/diagnosis.jsonl',str(root/'audit/diagnosis.jsonl'),'--only-show-errors'])
rows=[json.loads(s) for s in (root/'audit/diagnosis.jsonl').read_text().splitlines()]
assert rows[-1]['event']=='complete' and rows[-1]['status']=='passed'
fixed=next(x for x in rows if x['event']=='fp32_both_paths')
assert all(x['mean']<=.05 and x['max']<=1 for x in fixed['lanes'])
assert all(x['max']==0 for x in next(x for x in rows if x['event']=='original_bf16_cached_vs_sample')['lanes'])
assert hashlib.sha256((root/'bundle.tar.gz').read_bytes()).hexdigest()==run['active_bundle_sha256']
for name,sha in json.loads((root/'source-checksums.json').read_text()).items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
script='\n'.join(['set -euo pipefail','cd /opt/medchem-rl-resume',
 'aws s3 cp '+shlex.quote(run['s3_prefix']+'/code/bundle.tar.gz')+' bundle.tar.gz --only-show-errors',
 'python3 -c '+shlex.quote("import hashlib; assert hashlib.sha256(open('bundle.tar.gz','rb').read()).hexdigest()=="+repr(run['active_bundle_sha256'])),
 'tar -xzf bundle.tar.gz','bash run_aws.sh '+shlex.quote(run['s3_prefix'])+' > results/run-setup.log 2>&1'])
cid=command([helper,'run-bg',run['instance_id'],'bash -lc '+shlex.quote(script)])
run.update(command_id=cid,status='running_repaired_precision',diagnosis_passed=True,repair_worst_logprob_difference=max(x['max'] for x in fixed['lanes']))
record.write_text(json.dumps(run,indent=2)+'\n');print('worker_submitted',cid,flush=True)
print(command(['python3',str(root/'operations/start_controller.py')]),flush=True)
run=json.loads(record.read_text())
with (root/'operations/finalizer.log').open('ab') as log:
 p=subprocess.Popen(['/usr/bin/caffeinate','-i','python3',str(root/'operations/finalize.py')],cwd=str(repo),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
run['finalizer_pid']=p.pid
record.write_text(json.dumps(run,indent=2)+'\n')
monitor='\n'.join(['cd /opt/medchem-rl-resume','/opt/medchem-resume-venv/bin/python operations/status_remote.py '+shlex.quote(run['s3_prefix'])+' > results/status-monitor.log 2>&1'])
run['monitor_command_id']=command([helper,'run-bg',run['instance_id'],'bash -lc '+shlex.quote(monitor)])
record.write_text(json.dumps(run,indent=2)+'\n')
command(['aws','s3','cp',str(record),run['s3_prefix']+'/operations/current-run-record.json','--only-show-errors'])
print(json.dumps(dict(status='restarted',instance_id=run['instance_id'],controller_pid=run['controller_pid'],finalizer_pid=run['finalizer_pid'],fp32_max_difference=run['repair_worst_logprob_difference'])),flush=True)
