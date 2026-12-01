"""Local read-only monitor; does not launch or alter the experiment."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent.parent
state=json.loads((ROOT/"aws-run.json").read_text())
env=dict(os.environ,AWS_REGION="us-east-1",AWS_DEFAULT_REGION="us-east-1",AWS_PAGER="")
script="""python3 - <<'PY'
import json
from pathlib import Path
p=Path('/opt/medchem-elite-precision/results');out={}
for phase in ['baseline','final','train']:
 rows=[json.loads(f.read_text()) for f in (p/phase).glob('**/result.json')]
 out[phase]={'episodes':len(rows),'hits':sum(r['reward'] for r in rows),'output_limit':sum(r['termination']=='output_limit' for r in rows),'protocol_failures':sum(r['termination']=='protocol_failure' for r in rows)}
metrics=[json.loads(f.read_text()) for f in (p/'train').glob('group-*/metrics.json')]
out['groups']=len(metrics)
out['optimizer_updates']=sum(x['optimizer_step'] for x in metrics)
out['precision_retries']=sum(x.get('precision_retries',0) for x in metrics)
for name in ['precision-fit-probe','complete']:
 f=p/(name+'.json')
 if f.exists():out[name]=json.loads(f.read_text())
f=p/'interruption.json'
if f.exists() and (p/'experiment.json').exists() and f.stat().st_mtime>=(p/'experiment.json').stat().st_mtime:
 out['interruption']=json.loads(f.read_text())
f=p/'train.log'
if not (p/'precision-fit-probe.json').exists():
 f=p/'precision-fit-probe.log' if (p/'precision-fit-probe.log').exists() else p/'precision-tests.log'
if f.exists():
 lines=f.read_text(errors='replace').splitlines()
 out['last_log']=lines[-3:]
f=p/'precision-driver-exit-code.txt'
if f.exists():out['driver_exit']=f.read_text().strip()
print(json.dumps(out))
PY"""

def aws(args):
 p=subprocess.run(["aws",*args,"--region","us-east-1","--output","json"],env=env,capture_output=True,text=True,timeout=40)
 if p.returncode:raise RuntimeError(p.stderr)
 return json.loads(p.stdout)

previous=None
for iteration in range(600):
 try:
  job=aws(["ssm","get-command-invocation","--instance-id",state['instance_id'],"--command-id",state['command_id']])
  sent=aws(["ssm","send-command","--instance-ids",state['instance_id'],"--document-name","AWS-RunShellScript","--parameters",json.dumps({'commands':[script],'executionTimeout':['30']})])
  cid=sent['Command']['CommandId'];data={}
  for _ in range(15):
   time.sleep(2)
   probe=aws(["ssm","get-command-invocation","--instance-id",state['instance_id'],"--command-id",cid])
   if probe['Status'] not in ['Pending','InProgress','Delayed']:
    if probe['Status']=='Success':data=json.loads(probe['StandardOutputContent'])
    else:data={'monitor_error':probe.get('StandardErrorContent')}
    break
  data['ssm_status']=job['Status'];data['checked_unix']=time.time()
  (ROOT/'monitor-status.json').write_text(json.dumps(data,indent=2)+'\n')
  key=(data.get('baseline',{}).get('episodes',0)//5,data.get('train',{}).get('episodes',0)//8,
       data.get('final',{}).get('episodes',0)//5,data.get('groups',0),'precision-fit-probe' in data,'interruption' in data,job['Status'])
  if key!=previous:
   print(json.dumps(data),flush=True);previous=key
  if job['Status'] not in ['Pending','InProgress','Delayed']:break
 except Exception as e:
  print(json.dumps({'monitor_error':str(e)}),flush=True)
 time.sleep(45)
