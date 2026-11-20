"""Verify every archived byte and rerun the extension analysis after relocation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from benchmark import digest,save


def extract(archive,destination,index=None,prefix=None):
    seen=set();total=0
    with tarfile.open(archive,'r|gz') as source:
        for entry in source:
            name=PurePosixPath(entry.name)
            if name.is_absolute() or '..' in name.parts or not entry.isfile():
                raise ValueError('Unsafe or unexpected archive entry: '+entry.name)
            if entry.name in seen:raise ValueError('Duplicate archive entry')
            seen.add(entry.name)
            target=destination/entry.name;target.parent.mkdir(parents=True,exist_ok=True)
            sha=hashlib.sha256();size=0
            with source.extractfile(entry) as reader,target.open('wb') as writer:
                while chunk:=reader.read(1024*1024):writer.write(chunk);sha.update(chunk);size+=len(chunk)
            if size!=entry.size:raise ValueError('Truncated archive entry')
            total+=size
            if index is not None:
                if name.parts[0]!=prefix:raise ValueError('Archive prefix changed')
                relative=str(PurePosixPath(*name.parts[1:]))
                if relative=='archive-files.json':
                    if json.loads(target.read_text())!={'files':list(index.values())}:raise ValueError('Archive index differs')
                else:
                    expected=index[relative]
                    if expected['size']!=size or expected['sha256']!=sha.hexdigest():raise ValueError('Archived bytes differ: '+relative)
    if index is not None and seen!={prefix+'/'+name for name in index}|{prefix+'/archive-files.json'}:
        raise ValueError('Missing or unexpected archived files')
    return dict(files=len(seen),uncompressed_bytes=total)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();started=time.time()
    receipt=json.loads((root/'archive-receipt.json').read_text());archive=Path(receipt['path'])
    if digest(archive)!=receipt['sha256']:raise ValueError('Result archive digest differs')
    cfg=json.loads((root/'benchmark.json').read_text());base=Path(cfg['base_root'])
    inputs=json.loads((base/'snapshot-receipt.json').read_text());input_archive=Path(inputs['archive'])
    if digest(input_archive)!=inputs['sha256']:raise ValueError('Input archive digest differs')
    index={r['file']:r for r in json.loads((root/'archive-files.json').read_text())['files']}
    with tempfile.TemporaryDirectory(prefix='frontier-extension-relocation-') as directory:
        scratch=Path(directory);project=scratch/'project';project.mkdir()
        extract(input_archive,project)
        archive_audit=extract(archive,scratch/'results',index=index,prefix=root.name)
        relocated=scratch/'results'/root.name
        for source in (relocated/'source').glob('*.py'):shutil.copy2(source,project/'harness'/source.name)
        wrapper=project/'harness/replay_without_inference.py'
        wrapper.write_text('''import sys,urllib.request
from pathlib import Path
import frontier_extension as extension
import frontier_extension_report as report
def forbidden(*args,**kwargs):raise RuntimeError("Inference/network attempted during read-only replay")
urllib.request.urlopen=forbidden
extension.call=forbidden
extension.qwen_call=forbidden
extension.key=forbidden
extension.codex.call=forbidden
if __name__=="__main__":
    root=Path(sys.argv[1]);project=Path(sys.argv[2])
    report.report(root,workers=4,project=project,base_override=root/"parent_evidence")
''')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        env.pop('LLMPROXY_API_KEY',None);env.pop('OPENAI_API_KEY',None)
        with (root/'relocation-replay.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(wrapper),str(relocated),str(project)],cwd=project,
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        same={name:digest(root/name)==digest(relocated/name) for name in ['results.json','per_environment.csv','rationales.jsonl','replay-audit.json']}
        if not all(same.values()):raise ValueError('Relocated replay changed outputs: '+str(same))
    value=dict(status='PASS',archive_sha256=receipt['sha256'],input_archive_sha256=inputs['sha256'],
        archive=archive_audit,relocated_replay_episodes=200,identical_outputs=same,
        model_and_network_calls='blocked during replay',seconds=time.time()-started,verifier_sha256=digest(__file__))
    save(root/'archive-and-relocation-verification.json',value);print(json.dumps(value),flush=True)


if __name__=='__main__':main()
