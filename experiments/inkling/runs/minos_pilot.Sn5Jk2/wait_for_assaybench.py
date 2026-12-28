"""Release the training-client slot before starting the second fixed evaluation."""
import os,sys,time,subprocess,fcntl,json
from pathlib import Path
root=Path(__file__).resolve().parent
ab=root.parent/'assaybench_scale.CyASF1'
lock=(root/'queue.lock').open('a')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
os.chdir(root)
def active(prefix):
 try:os.kill(int((prefix/'worker.pid').read_text()),0);return True
 except (FileNotFoundError,ProcessLookupError):return False
def status(msg):
 stamp=time.strftime('%Y-%m-%d %H:%M:%S %Z')
 print(stamp,msg,flush=True)
 p=root/'queue.tmp'
 p.write_text(json.dumps(dict(state=msg,since=stamp)))
 p.replace(root/'queue.json')
def snapshot():
 subprocess.run([sys.executable,'-B','report.py'],cwd=ab,stdout=subprocess.DEVNULL,check=True)
def check():
 if (root/'STOP').exists() or (ab/'STOP').exists():
  status('Stopped by request')
  sys.exit(0)
status('Queued behind the active AssayBench sampling job')
while active(ab):
 check()
 time.sleep(10)
check()
if not (root/'DONE').exists():
 if not active(root):
  assert not (root/'base/start.json').exists() and not (root/'ppo300/start.json').exists()
  status('Loading BRD4 pilot after AssayBench client closed')
  subprocess.run([sys.executable,'-B','start.py'],cwd=root,check=True)
 while active(root):
  check()
  snapshot()
  time.sleep(12)
status('Verified' if (root/'DONE').exists() else 'Interrupted, inspect worker.log')
snapshot()
