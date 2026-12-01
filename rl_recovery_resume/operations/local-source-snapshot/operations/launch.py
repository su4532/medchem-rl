import datetime,json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
env=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')
helper='/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'
name='medchem-rl-resume-20261127-v3'
attempts=[]
for spot,subnet in [(True,'subnet-0fff77aa25a54fa06'),(True,'subnet-032db7a2f06a87dd8'),(True,'subnet-0041b310cf1ac5213'),(False,'subnet-032db7a2f06a87dd8')]:
 command=[helper,'up','--type','g7e.2xlarge','--hours','27','--disk-gb','120','--name',name,'--subnet-id',subnet]+(['--spot'] if spot else [])
 print('launch_attempt',spot,subnet,flush=True)
 attempt=len(attempts)+1;log=root/'operations'/f'launch-{attempt}.log'
 with log.open('w') as f:
  process=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT)
  while process.poll() is None:
   text=log.read_text();ids=[s for s in text.split() if s.startswith('i-') and len(s)==19]
   if ids:
    (root/'operations/launched-instance.json').write_text(json.dumps(dict(instance_id=ids[0],spot=spot,subnet=subnet,hours=27,launch_log=str(log),helper_pid=process.pid),indent=2)+'\n')
   time.sleep(2)
 output=log.read_text();print(output,flush=True)
 attempts.append(dict(spot=spot,subnet=subnet,exit_code=process.returncode,log=str(log)))
 (root/'operations/launch-attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
 if process.returncode==0:break
 if 'InsufficientInstanceCapacity' not in output:raise RuntimeError('Launch failure needs inspection')
 q=subprocess.run(['aws','ec2','describe-instances','--filters',f'Name=tag:Name,Values={name}','Name=instance-state-name,Values=pending,running,stopping,stopped','--query','Reservations[].Instances[].InstanceId','--output','json'],env=env,capture_output=True,text=True,check=True)
 assert json.loads(q.stdout)==[],q.stdout
 q=subprocess.run(['aws','ec2','describe-spot-instance-requests','--filters','Name=state,Values=open,active','--query','SpotInstanceRequests[].SpotInstanceRequestId','--output','json'],env=env,capture_output=True,text=True,check=True)
 assert json.loads(q.stdout)==[],q.stdout
else:raise RuntimeError('All authorized capacity options failed')
print('launched', (root/'operations/launched-instance.json').read_text(),flush=True)
