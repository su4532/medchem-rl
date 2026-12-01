"""Read-only status publication from the instance role, independent of local auth."""
import json
import os
from pathlib import Path
import subprocess
import time
import boto3

ROOT = Path(__file__).resolve().parent
bucket, key = os.environ['RUN_S3_PREFIX'].removeprefix('s3://').split('/', 1)
s3 = boto3.client('s3', region_name='us-east-1')
while True:
    try:
        path = ROOT / 'results/progress.json'
        status = json.loads(path.read_text()) if path.exists() else dict(phase='loading', optimizer_updates=100)
        checkpoint = ROOT / 'results/training/checkpoint/metadata.json'
        if checkpoint.exists():
            metadata = json.loads(checkpoint.read_text())
            status['optimizer_updates'] = metadata.get('optimizer_updates', 100)
            status['completed_groups'] = metadata['completed_groups']
        status.update(time=time.time(), precision=os.environ['PAIR_PRECISION'],
            training_turns=len(list((ROOT / 'results/training/train').glob('*/sample-*/turn-*.json'))),
            training_episodes=len(list((ROOT / 'results/training/train').glob('*/sample-*/result.json'))),
            complete=(ROOT / 'results/complete.json').exists())
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        status['gpu'] = gpu.stdout.strip()
        s3.put_object(Bucket=bucket, Key=key + '/live-status.json', Body=json.dumps(status).encode())
    except Exception as exc:
        print(type(exc).__name__ + ': ' + str(exc), flush=True)
    time.sleep(45)
