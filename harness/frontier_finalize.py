"""Wait for verified completion, audit usage/bounds, and archive the saved run."""
from __future__ import annotations
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from benchmark import digest, save
from frontier_usage import analyze


def finalize(root, output, wait=False):
    root=Path(root).resolve();output=Path(output).resolve()
    deadline=time.monotonic()+8*3600
    while True:
        status=json.loads((root/'execution.json').read_text())['status']
        if status=='complete':
            break
        if status=='failed' and wait:
            # Keep the launcher failure intact. A separate analysis may account
            # for verified provider rejections without rerunning any model call.
            save(root/'analysis-execution.json',dict(status='replaying_with_provider_failure_rule',started_at_unix=time.time()))
            with (root/'report.log').open('a') as stream:
                result=subprocess.run([sys.executable,'-B',str(Path(__file__).parent/'frontier_report.py'),
                    '--root',str(root),'--require-complete','--workers','6'],stdout=stream,stderr=subprocess.STDOUT)
            save(root/'analysis-execution.json',dict(status='complete' if result.returncode==0 else 'failed',
                report_returncode=result.returncode,finished_at_unix=time.time()))
            if result.returncode:
                raise RuntimeError('Failure-aware replay did not account for the full suite')
            break
        if not wait or status in ('failed','report_failed','paused') or time.monotonic()>deadline:
            raise RuntimeError('Verified run has not completed: '+status)
        time.sleep(5)
    results=json.loads((root/'results.json').read_text())
    assert results['status'] in ('complete','complete_with_provider_failures')
    assert results['accounted_model_episodes']==600
    assert results['audit']['baseline_episodes_replayed']==4100
    with (root/'preflight/environments.csv').open() as stream:
        bounds={r['environment']:(float(r['worst_reward_lower_bound']),float(r['best_reward_upper_bound'])) for r in csv.DictReader(stream)}
    checked={'models':0,'baselines':0}
    for path in (root/'runs').glob('*/*/evaluation.private.json'):
        record=json.loads(path.read_text());lo,hi=bounds[record['environment']]
        assert lo-1e-10<=record['net_reward']<=hi+1e-10
        assert abs(record['net_reward']-(record['improvement']-.01*record['query_count']))<1e-10
        checked['models']+=1
    for path in (root/'provider-failures').glob('*/*.json'):
        record=json.loads(path.read_text());lo,hi=bounds[record['environment']]
        metrics=record['metrics']
        assert record['external_terminal'] and not metrics['stopped_by_model']
        assert lo-1e-10<=metrics['net_reward']<=hi+1e-10
        assert abs(metrics['net_reward']-(metrics['improvement']-.01*metrics['query_count']))<1e-10
        checked['models']+=1
    for name in bounds:
        record=json.loads((root/'baselines'/f'{name}.json').read_text());lo,hi=bounds[name]
        for replicate in record['records']:
            assert lo-1e-10<=replicate['metrics']['net_reward']<=hi+1e-10
            checked['baselines']+=1
    assert checked==dict(models=600,baselines=4100)
    save(root/'reward-envelope-audit.json',dict(status='PASS',checked_episodes=checked,checked_at_unix=time.time(),
        scope='All completed model and baseline episode rewards lie inside the precomputed menu-relaxed cost-aware bounds.'))
    usage=analyze(root,require_complete=True)
    assert usage['counts']['responses']==results['audit']['replayed_decisions']
    for key in ('single_user_message_inputs','zero_offered_tools','zero_tool_events'):
        assert usage['counts'][key]==usage['counts']['responses']
    for script in ('frontier_usage.py','frontier_finalize.py'):
        shutil.copy2(Path(__file__).parent/script,root/'source'/script)
    save(root/'final-audit.json',dict(status='PASS',completed_at_unix=time.time(),
        model_episodes_completed=sum(results['model_episodes'].values()),
        provider_failed_episodes=sum(results['provider_failed_episodes'].values()),
        accounted_model_episodes=600,baseline_episodes=4100,model_decisions=results['audit']['replayed_decisions'],
        results_sha256=digest(root/'results.json'),context_usage_sha256=digest(root/'context-window-usage.json'),
        source_scripts={n:digest(root/'source'/n) for n in ('frontier_usage.py','frontier_finalize.py')}))
    output.parent.mkdir(parents=True,exist_ok=True)
    # Outputs only; the separate frozen input archive contains data and dependencies.
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix!='.lock' and not p.name.endswith('.log')
                 and p.name not in ('result-archive-files.json','result-archive-receipt.json'))
    save(root/'result-archive-files.json',{'files':[dict(file=str(p.relative_to(root)),size=p.stat().st_size,sha256=digest(p)) for p in files]})
    with tarfile.open(output,'w:gz',compresslevel=3) as tar:
        for path in files+[root/'result-archive-files.json']:
            tar.add(path,arcname=root.name+'/'+str(path.relative_to(root)),recursive=False)
    save(root/'result-archive-receipt.json',dict(archive=str(output),sha256=digest(output),bytes=output.stat().st_size,files=len(files)+1))
    print(json.dumps({'status':'finalized','archive':str(output),'bytes':output.stat().st_size}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args();finalize(a.root,a.output,a.wait)
