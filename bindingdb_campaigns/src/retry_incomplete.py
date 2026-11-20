"""Retry only completed failed pool jobs with a larger decomposition time budget.

Scientific graph/series rules are unchanged. Do not run against a pool still
owned by another worker. Every selected pool must have a saved needs_retry
report; input/version hashes are checked by the ordinary builder.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import build_environments as builder

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',action='append',required=True);p.add_argument('--seconds',type=int,default=900);a=p.parse_args()
    if a.seconds<=180:raise ValueError('recovery budget must exceed original180seconds')
    builder.FILTER_TIMEOUTS=(10,60,a.seconds);results=[]
    for pid in a.pool:
        report_path=builder.ROOT/'reports/pool_builds'/(pid+'.json');raw=report_path.read_bytes();previous=json.loads(raw)
        if previous.get('status')!='needs_retry':raise ValueError('pool does not have a saved retry disposition: '+pid)
        backup=builder.ROOT/'reports/retry_history'/(pid+'__'+hashlib.sha256(raw).hexdigest()[:16]+'.json')
        backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists():backup.write_bytes(raw)
        result=builder.process(str(builder.ROOT/previous['input_file']))
        item={'pool_id':pid,'status':result['status'],'environments':len(result['environments']),
              'seconds':result['seconds'],'timeout_budgets':list(builder.FILTER_TIMEOUTS),'prior_report':str(backup.relative_to(builder.ROOT))}
        results.append(item);print(json.dumps(item),flush=True)
    builder.save(builder.ROOT/'reports'/'retry_last_run.json',{'created_at_unix':time.time(),'results':results})
    return 1 if any(r['status']!='complete' for r in results) else 0

if __name__=='__main__':sys.exit(main())
