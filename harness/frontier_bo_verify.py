"""Package BO evidence and verify all archived decisions after relocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from benchmark import digest,save
from verify_frontier_extension_archive import extract


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--input-archive',type=Path);a=p.parse_args();root=a.root.resolve();started=time.time()
    assert json.loads((root/'replay-audit.json').read_text())['status']=='PASS'
    excluded={'archive-files.json','archive-receipt.json','archive-and-relocation-verification.json'}
    files=sorted(p for p in root.rglob('*') if p.is_file() and not (
        p.parent==root and (p.name in excluded or p.suffix in ('.log','.lock'))))
    index=[dict(file=str(p.relative_to(root)),size=p.stat().st_size,sha256=digest(p)) for p in files]
    save(root/'archive-files.json',dict(files=index))
    archive=Path(__file__).resolve().parent.parent/'output'/(root.name+'-results.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as stream:
        for path in files+[root/'archive-files.json']:
            stream.add(path,arcname=root.name+'/'+str(path.relative_to(root)),recursive=False)
    receipt=dict(path=str(archive),bytes=archive.stat().st_size,sha256=digest(archive),files=len(files)+1)
    save(root/'archive-receipt.json',receipt)
    original=json.loads((root/'original-input-archive.json').read_text());inputs=a.input_archive or Path(original['archive'])
    if digest(inputs)!=original['sha256']:raise ValueError('Original input archive changed')
    with tempfile.TemporaryDirectory(prefix='frontier-bo-relocation-') as directory:
        scratch=Path(directory);project=scratch/'project';project.mkdir()
        extract(inputs,project)
        archived=extract(archive,scratch/'results',index={r['file']:r for r in index},prefix=root.name)
        relocated=scratch/'results'/root.name
        for source in (relocated/'source').glob('*.py'):shutil.copy2(source,project/'harness'/source.name)
        wrapper=project/'harness/replay_bo_offline.py'
        wrapper.write_text('''import sys,socket,urllib.request
from pathlib import Path
import frontier_bo_report as report
import frontier_codex
def forbidden(*a,**k):raise RuntimeError("External inference/network forbidden during BO replay")
socket.create_connection=forbidden
urllib.request.urlopen=forbidden
frontier_codex.call=forbidden
if __name__=="__main__":report.report(Path(sys.argv[1]),4,Path(sys.argv[2]))
''')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (root/'relocation-replay.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(wrapper),str(relocated),str(project)],cwd=project,
                           stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        identical={n:digest(root/n)==digest(relocated/n) for n in
                   ('results.json','per_episode.csv','per_environment_comparison.csv','rationales.jsonl','replay-audit.json')}
        if not all(identical.values()):raise ValueError('Relocated BO replay changed outputs')
    audit=dict(status='PASS',episodes=600,archive=archived,archive_sha256=receipt['sha256'],
               input_archive_sha256=original['sha256'],identical_outputs=identical,
               model_and_network_calls='blocked during replay',seconds=time.time()-started)
    save(root/'archive-and-relocation-verification.json',audit);print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
