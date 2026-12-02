"""Run five-round search, then paired test, recording durable pipeline status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();directory=args.run_dir.resolve();directory.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['MEDCHEM_GEPA_RUN_DIR']=str(directory)
    with (directory/'driver.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=directory/'lifecycle.json'
        old=json.loads(path.read_text()) if path.exists() else {}
        value=dict(status='running',phase='search',started=old.get('started',time.time()),
                   driver_pid=os.getpid(),max_gepa_proposals=5,paired_test_after_search=True)
        write(path,value)
        try:
            for phase in ('search','test'):
                value.update(phase=phase,phase_started=time.time());write(path,value)
                print(json.dumps(dict(event='phase_started',phase=phase)),flush=True)
                subprocess.run(['/bin/bash',str(ROOT/'launch.sh'),phase],cwd=ROOT.parent,env=env,check=True)
            value.update(status='complete',phase='complete',finished=time.time());write(path,value)
            print(json.dumps(dict(event='pipeline_complete')),flush=True)
        except BaseException as exc:
            value.update(status='interrupted',finished=time.time(),error_type=type(exc).__name__,error=str(exc))
            write(path,value)
            raise


if __name__=='__main__':
    main()
