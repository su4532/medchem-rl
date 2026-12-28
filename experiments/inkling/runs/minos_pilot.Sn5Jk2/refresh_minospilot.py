"""Keep the dashboard in sync while the standalone pilot runs."""
import os,subprocess,time,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
ab=root.parent/'assaybench_scale.CyASF1'
def refresh(state):
 temp=root/'queue.tmp'
 temp.write_text(json.dumps(dict(state=state,updated=time.strftime('%Y-%m-%d %H:%M:%S %Z'))))
 temp.replace(root/'queue.json')
 subprocess.run([sys.executable,'-B','report.py'],cwd=ab,stdout=subprocess.DEVNULL,check=True)
while True:
 if (root/'DONE').exists():
  refresh('Verified');break
 try:os.kill(int((root/'worker.pid').read_text()),0)
 except ProcessLookupError:
  refresh('Interrupted, inspect worker.log');break
 refresh('Running' if (root/'base/start.json').exists() else 'Loading the saved checkpoint')
 time.sleep(10)
