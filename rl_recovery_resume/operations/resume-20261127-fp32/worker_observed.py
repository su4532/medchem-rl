"""Run the frozen worker with per-group wall-time and memory measurements."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import torch

ROOT=Path('/opt/medchem-rl-resume')
sys.path.insert(0,str(ROOT/'source'))
import train_parent

original=train_parent.Runner.train_group


def measured_group(self,index):
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    completed=False
    try:
        value=original(self,index)
        completed=True
        return value
    finally:
        try:
            row=dict(group=index,completed=completed,seconds=time.monotonic()-started,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                total_cuda_bytes=torch.cuda.get_device_properties(0).total_memory,
                base_dtype=str(self.model.get_input_embeddings().weight.dtype))
            path=ROOT/'training/telemetry'/f'group-{index:03d}.json'
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(row,indent=2)+'\n')
            subprocess.run(['aws','s3','cp',str(path),os.environ['RUN_S3_PREFIX']+
                f'/results/telemetry/group-{index:03d}.json','--only-show-errors'],check=True)
            print(json.dumps(dict(event='group_resources',**row)),flush=True)
        except Exception as exc:
            print(json.dumps(dict(event='telemetry_error',error=type(exc).__name__)),flush=True)


train_parent.Runner.train_group=measured_group
runpy.run_path(str(ROOT/'source/worker.py'),run_name='__main__')
