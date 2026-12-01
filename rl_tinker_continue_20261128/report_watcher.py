"""Generate local milestone reports while the authorized worker runs."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
PLOT=[shutil.which('uv'),'run','--quiet','--isolated','--no-project',
      '--with','matplotlib==3.10.7','--python','3.11','python',str(ROOT/'plot.py')]
last=None
while True:
    status=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
    curve=ROOT/'learning-curve.json'
    signature=curve.read_bytes() if curve.exists() else None
    if signature is not None and signature!=last:
        subprocess.run([str(PROJECT/'.venv-tinker/bin/python'),str(ROOT/'analyze.py')],check=True)
        subprocess.run(PLOT,check=True)
        last=signature
    if status.get('phase') in ('complete','group_cap_reached','interrupted'):
        if status['phase']!='interrupted':
            subprocess.run([str(PROJECT/'.venv-tinker/bin/python'),str(ROOT/'analyze.py'),'--audit'],check=True)
            subprocess.run(PLOT,check=True)
        break
    time.sleep(30)
