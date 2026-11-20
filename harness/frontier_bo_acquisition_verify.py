"""Create a self-contained BO v2 archive and replay both phases after relocation."""
from __future__ import annotations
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
from frontier_bo_acquisition import DEPENDENCIES
from verify_frontier_extension_archive import extract


def verify(root):
    project=Path(__file__).resolve().parents[1];started=time.time()
    for phase in ('development','evaluation'):
        if json.loads((root/phase/'replay-audit.json').read_text())['status']!='PASS': raise ValueError('Replay required')
    inputs={}
    for phase in ('development','evaluation'):
        manifest=json.loads((root/phase/'manifest.private.json').read_text())
        for filename,sha in manifest['pins'].items():
            p=Path(filename);rel=str(p.relative_to(project))
            if rel in inputs and inputs[rel]!=sha: raise ValueError('Conflicting input pins')
            if digest(p)!=sha: raise ValueError('Input changed')
            inputs[rel]=sha
    extra=['harness/'+n for n in DEPENDENCIES]+[
        'harness/frontier_bo_acquisition_report.py','harness/frontier_bo_acquisition_verify.py',
        'harness/frontier_bo_v2_report.py','harness/frontier_bo_v2_verify.py',
        'harness/frontier_replay_portable.py','harness/frontier_report.py',
        'harness/frontier_bo_report.py','harness/verify_frontier_extension_archive.py']
    for relative in extra:
        sha=digest(project/relative)
        if relative in inputs and inputs[relative]!=sha: raise ValueError('Source conflicts with pinned evidence')
        inputs[relative]=sha
    save(root/'portable-inputs.json',dict(files=[dict(file=k,sha256=v) for k,v in sorted(inputs.items())],
        layout='project contains source and pinned inputs; results contains this run',
        secrets='Only explicit pinned project evidence and named source files; no auth/key/cache files.'))
    (root/'REPRODUCE.txt').write_text(
        'Extract this archive into a fresh directory. It includes project/ inputs, results/, and round1/. No external data archive or API is needed.\n'
        'Use Python and package versions recorded in protocol.json; set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1.\n'
        'Let ROOT be the absolute extracted results directory and PROJECT the absolute extracted project directory.\n'
        'python -B "$PROJECT/harness/frontier_bo_v2.py" replay --root "$ROOT/../round1" --phase development --project "$PROJECT" --workers 4\n'
        'python -B "$PROJECT/harness/frontier_bo_acquisition.py" replay --root "$ROOT" --phase development --project "$PROJECT" --workers 4\n'
        'python -B "$PROJECT/harness/frontier_bo_acquisition.py" replay --root "$ROOT" --phase evaluation --project "$PROJECT" --workers 4\n'
        'python -B "$PROJECT/harness/frontier_bo_acquisition_report.py" --root "$ROOT" --project "$PROJECT"\n'
        'All choices are regenerated using only the saved public observations and acquired labels; do not rerun selection on evaluation scores.\n'
        'For a new development study in the original project, use frontier_bo_acquisition.py prepare --root NEW, then run/replay development, select, run/replay evaluation.\n'
        'Freeze the analysis first with frontier_bo_acquisition_report.py --root NEW --freeze-only. The fixed named development and parent manifests are required for preparation.\n'
        'Retain selection.json: it records the grid, development means, tie rule, leave-one-group-out stability, and selection before evaluation.\n')
    excluded={'archive-files.json','archive-receipt.json','archive-and-relocation-verification.json'}
    files={}
    for p in sorted(root.rglob('*')):
        if p.is_file() and not (p.parent==root and (p.name in excluded or p.suffix in ('.log','.lock'))):
            files['results/'+str(p.relative_to(root))]=p
    first=project/'harness/frontier100-bo-v2-20261110'
    for p in sorted(first.rglob('*')):
        if p.is_file() and not (p.parent==first and (p.name in excluded or p.suffix in ('.log','.lock'))):
            files['round1/'+str(p.relative_to(first))]=p
    for rel in inputs:files['project/'+rel]=project/rel
    index=[dict(file=relative,size=path.stat().st_size,sha256=digest(path)) for relative,path in sorted(files.items())]
    save(root/'archive-files.json',dict(files=index))
    archive=project/'output'/(root.name+'-results.tar.gz')
    if archive.exists():raise ValueError('Archive already exists; inspect prior receipt before replacing it')
    with tarfile.open(archive,'w:gz',compresslevel=3) as stream:
        for relative,path in sorted(files.items()):stream.add(path,arcname=root.name+'/'+relative,recursive=False)
        stream.add(root/'archive-files.json',arcname=root.name+'/archive-files.json',recursive=False)
    receipt=dict(path=str(archive),bytes=archive.stat().st_size,sha256=digest(archive),files=len(files)+1)
    save(root/'archive-receipt.json',receipt)
    with tempfile.TemporaryDirectory(prefix='frontier-bo-v2-relocation-') as directory:
        scratch=Path(directory)
        archive_audit=extract(archive,scratch,index={r['file']:r for r in index},prefix=root.name)
        relocated=scratch/root.name/'results';portable=scratch/root.name/'project'
        wrapper=portable/'harness/replay_bo_v2_offline.py'
        wrapper.write_text('''import socket,sys,urllib.request
from pathlib import Path
import frontier_bo_acquisition as runner
import frontier_bo_v2 as first_runner
import frontier_bo_acquisition_report as report
import frontier_codex
def forbidden(*a,**k):raise RuntimeError("External inference/network forbidden in BO replay")
socket.create_connection=forbidden
urllib.request.urlopen=forbidden
frontier_codex.call=forbidden
if __name__=="__main__":
    root=Path(sys.argv[1]);project=Path(sys.argv[2])
    first_runner.run(root.parent/'round1','development',4,True,project)
    runner.run(root,'development',4,True,project)
    runner.run(root,'evaluation',4,True,project)
    report.report(root,project)
''')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        env.pop('OPENAI_API_KEY',None);env.pop('LLMPROXY_API_KEY',None)
        with (root/'relocation-replay.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(wrapper),str(relocated),str(portable)],cwd=portable,
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        names=['results.json','per_environment_comparison.csv','FINDINGS.txt','selection.json',
               'development/per_episode.csv','development/replay-audit.json',
               'evaluation/per_episode.csv','evaluation/replay-audit.json']
        identical={name:digest(root/name)==digest(relocated/name) for name in names}
        identical['first_round_replay_audit']=digest(first/'development/replay-audit.json')==digest(scratch/root.name/'round1/development/replay-audit.json')
        if not all(identical.values()):raise ValueError('Relocated output changed: '+str(identical))
    result=json.loads((root/'results.json').read_text())
    audit=dict(status='PASS',archive=archive_audit,archive_sha256=receipt['sha256'],
        replayed_episodes=result['first_round_development_episodes']+result['new_development_episodes']+result['new_evaluation_episodes'],
        identical_outputs=identical,model_and_network_calls='blocked during relocated replay',
        verifier_sha256=digest(__file__),elapsed_seconds=time.time()-started)
    save(root/'archive-and-relocation-verification.json',audit);print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    verify(p.parse_args().root.resolve())
