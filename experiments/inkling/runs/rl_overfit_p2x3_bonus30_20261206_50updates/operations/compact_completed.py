"""Losslessly archive committed request/raw files; leave replay records intact."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    result=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def verify(archive,manifest):
    if sha(archive)!=manifest['archive_sha256']:raise ValueError('Archive checksum mismatch')
    with tarfile.open(archive,'r:gz') as handle:
        members=handle.getmembers()
        if {m.name for m in members}!=set(manifest['files']):raise ValueError('Archive member mismatch')
        for member in members:
            if not member.isfile():raise ValueError('Unexpected non-file archive member')
            with handle.extractfile(member) as entry:raw=entry.read()
            expected=manifest['files'][member.name]
            if len(raw)!=expected['bytes'] or hashlib.sha256(raw).hexdigest()!=expected['sha256']:
                raise ValueError('Archived bytes differ from original')


def compact(folder):
    archive=folder/'requests-responses.tar.gz';index=folder/'requests-responses.index.json'
    paths=sorted(list(folder.glob('sample-*/request-*.json'))+list(folder.glob('sample-*/raw-*.json')))
    if index.exists():
        manifest=json.loads(index.read_text())
        if manifest.get('original_files_removed') and not paths:return 0
        verify(archive,manifest)
    elif paths:
        if any(p.is_symlink() or p.stat().st_nlink!=1 for p in paths):
            raise ValueError('Refusing to unlink inherited, shared or symlinked evidence')
        files={str(p.relative_to(folder)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
        temporary=archive.with_suffix('.partial')
        with tarfile.open(temporary,'w:gz',compresslevel=3) as handle:
            for p in paths:handle.add(p,arcname=str(p.relative_to(folder)),recursive=False)
        manifest=dict(files=files,archive_sha256=sha(temporary),original_files_removed=False)
        verify(temporary,manifest)
        temporary.replace(archive);save(index,manifest)
    else:return 0
    freed=0
    for name,expected in manifest['files'].items():
        p=folder/name
        if p.exists():
            if p.is_symlink() or p.stat().st_nlink!=1 or sha(p)!=expected['sha256']:
                raise ValueError('Original changed after archive validation; preserving it')
            freed+=p.stat().st_size;p.unlink()
    manifest.update(original_files_removed=True,verified_at=time.time());save(index,manifest)
    return freed


def alive(pid,script):
    value=subprocess.run(['ps','-p',str(pid),'-o','stat=,command='],capture_output=True,text=True).stdout.strip()
    return bool(value) and not value.split()[0].startswith('Z') and str(script) in value


def main(once=False):
    lock=(ROOT/'operations/compactor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    total=0
    try:
        while True:
            if (ROOT/'operations/stop-compaction').exists():return
            progress=json.loads((ROOT/'results/progress.json').read_text())
            inherited=json.loads((ROOT/'lineage.json').read_text())['inherited_groups']
            for group in sorted((ROOT/'results/training').glob('group-*')):
                number=int(group.name.split('-')[1])
                if inherited<=number<progress['completed_groups'] and (group/'metrics.json').exists():
                    total+=compact(group)
            save(ROOT/'operations/archiving-status.json',dict(status='running',source_bytes_archived_and_unlinked=total,updated_at=time.time()))
            if once or (ROOT/'results/report.json').exists():return
            supervisor=json.loads((ROOT/'results/supervisor.json').read_text()) if (ROOT/'results/supervisor.json').exists() else {}
            if supervisor.get('status')=='needs_attention':return
            pid=json.loads((ROOT/'supervisor-launch.json').read_text())['pid']
            if not alive(pid,ROOT/'watch_run.py'):return
            time.sleep(45)
    finally:
        lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args();main(args.once)
