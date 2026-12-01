"""Operational retry wrapper; executes the unchanged controller and SDK transport."""
import datetime
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import rpc

original=rpc.GPU.aws


def retryable(message):
    text=message.lower()
    return any(word in text for word in (
        'expired', 'error when retrieving credentials', 'tokenretrievalerror',
        'invalidtoken', 'bad request', 'requesttimeout', 'connection',
        'temporarily unavailable', 'slowdown', 'serviceunavailable',
        'internalerror', 'endpoint', 'timed out', 'createoauth2token',
        'aws_io_', 'could not resolve', 'name resolution', 'failed to resolve'))


def resilient_aws(self,*args,check=True):
    run=json.loads((ROOT/'aws-run.json').read_text())
    deadline=datetime.datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp()+3600
    attempt=0
    while True:
        try:
            result=original(self,*args,check=False)
        except subprocess.TimeoutExpired:
            result=subprocess.CompletedProcess(['aws'],124,'','AWS command timed out')
        if not result.returncode or not retryable(result.stderr):
            if check and result.returncode:raise RuntimeError(result.stderr)
            return result
        attempt+=1
        if time.time()>deadline:raise TimeoutError('AWS access did not recover before the run deadline')
        if attempt==1 or attempt%10==0:
            print(json.dumps(dict(event='aws_access_retry',attempt=attempt,
                time=time.time(),message='Preserving request ID and waiting for AWS access to recover')),flush=True)
        time.sleep(min(60,10*attempt))


rpc.GPU.aws=resilient_aws
if __name__=='__main__':
    runpy.run_path(str(ROOT/'controller.py'),run_name='__main__')
