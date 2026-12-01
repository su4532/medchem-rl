import json,time,subprocess
from pathlib import Path
root=Path('/opt/medchem-precision-compare')
for tick in range(330):
    row={'time':time.time(),'exit_code':None,'phases':{}}
    for name in ['bf16','fp16','fp32']:
        phase={}
        for kind in ['replay','update']:
            path=root/'results'/name/(kind+'.json')
            if path.exists():
                value=json.loads(path.read_text())
                if kind=='replay':
                    phase[kind]={k:v for k,v in value.items() if k!='lanes'}
                    phase[kind]['worst_error']=max((r['max'] for r in value['lanes'] if r['max'] is not None),default=None)
                else: phase[kind]={k:v for k,v in value.items() if k!='discrepancy'}
        phase['saved_turns']=len(list((root/'results'/name/'fresh').glob('sample-*/turn-*.json')))
        phase['completed_episodes']=len(list((root/'results'/name/'fresh').glob('sample-*/result.json')))
        log=root/'results'/(name+'.log')
        if log.exists(): phase['log_tail']=log.read_text(errors='replace')[-1000:]
        row['phases'][name]=phase
    path=root/'results/exit-code.txt'
    if path.exists():row['exit_code']=path.read_text().strip()
    row['gpu']=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
    local=root/'progress.json';local.write_text(json.dumps(row))
    subprocess.run(['aws','s3','cp',str(local),'s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-compare-20261127-v1/progress.json','--only-show-errors'],check=True)
    if row['exit_code'] is not None:break
    time.sleep(30)
