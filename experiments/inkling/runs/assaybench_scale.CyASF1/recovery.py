"""Bounded recovery if the frozen sampling client actually exits with a transport error."""
import fcntl,time,sys,os,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
mi=root.parent/'minos_pilot.Sn5Jk2'
lock=open('recovery.lock','a')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
def note(text):print(time.strftime('%Y-%m-%d %H:%M:%S'),text,flush=True)
def alive(p):
 try:os.kill(int(p.read_text()),0);return True
 except (FileNotFoundError,ProcessLookupError):return False
def guards():
 if Path('DONE').exists() or Path('STOP').exists() or (mi/'STOP').exists():
  note('Finished or explicitly stopped');sys.exit(0)
def wait_exit(pidfile):
 while alive(pidfile):
  guards();time.sleep(20)
 guards()
note('Monitoring current evaluation and respecting the BRD4 queue')
wait_exit(Path('worker.pid'))
log=Path('worker.log').read_text()[-7000:]
if not any(x in log for x in ('TimeoutError','APIConnectionError','APITimeoutError','ConnectionResetError','ReadTimeout','RemoteProtocolError')):
 note('No recognized transport error. No extra model calls.');sys.exit(0)
if Path('results.json').exists() or Path('recovery-started').exists():sys.exit(0)
note('Transport failure after worker exit. Waiting for MINOS to finish first.')
wait_exit(mi/'queue.pid')
wait_exit(mi/'worker.pid')
guards()
if alive(Path('worker.pid')):sys.exit(0)
# Confirm the old request log is complete and the session closed before the next load.
events=[json.loads(row) for row in Path('events.jsonl').read_text().splitlines()]
assert any(e['action']=='sample' for e in events)
assert not any(e['action']=='finished' for e in events)
subprocess.run(['../.venv-tinker/bin/python','-B','evaluate.py','--check'],check=True)
subprocess.run([sys.executable,'-B','verify_origin.py'],check=True)
guards()
if alive(Path('worker.pid')):sys.exit(0)
with open('recovery-started','x') as f:f.write(str(time.time()))
subprocess.run([sys.executable,'-B','start.py'],check=True)
note('Resumed with pinned requests and preserved responses')
time.sleep(20)
if not alive(Path('watch.pid')):
 with open('watch.log','ab') as f:
  p=subprocess.Popen([sys.executable,'-B','report.py','--watch'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 Path('watch.pid').write_text(str(p.pid)+'\n')
