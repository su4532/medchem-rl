import importlib.util
from pathlib import Path
import sys,time,subprocess
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controller_resilient import retryable
spec=importlib.util.spec_from_file_location('task_finalizer',ROOT/'operations/finalize.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
original=f.aws
def resilient(*args,check=True):
    for attempt in range(120):
        try:r=original(*args,check=False)
        except subprocess.TimeoutExpired:
            time.sleep(10);continue
        if r.returncode and retryable(r.stderr):
            time.sleep(min(60,5*(attempt+1)));continue
        if check and r.returncode:raise RuntimeError(r.stderr)
        return r
    raise TimeoutError('AWS did not recover during finalization')
f.aws=resilient
f.main()
