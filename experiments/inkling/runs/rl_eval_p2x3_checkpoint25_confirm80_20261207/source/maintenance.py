"""Preserve ordinary JSON bytes while compressing completed episodes on APFS."""
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import tempfile


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def compress_episode(folder,root):
    assert folder.resolve().is_relative_to(root/'results') and (folder/'result.json').exists()
    files=[p for p in folder.glob('*.json') if p.stat().st_size>=4096 and not p.is_symlink()
           and p.stat().st_nlink==1 and not p.stat().st_flags&getattr(stat,'UF_COMPRESSED',0x20)]
    if not files:return
    staging=root/'operations/compression-staging';staging.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging) as temporary:
        copied=Path(temporary)/'copy'
        subprocess.run(['/usr/bin/ditto','--hfsCompression','--noclone','--nocache',str(folder),str(copied)],check=True)
        for path in files:
            old=path.stat();new=copied/path.name
            if new.stat().st_blocks>=old.st_blocks:continue
            expected=digest(path)
            if digest(new)!=expected:raise RuntimeError('Compression verification failed; original preserved')
            os.utime(new,ns=(old.st_atime_ns,old.st_mtime_ns));os.replace(new,path)
            if digest(path)!=expected:raise RuntimeError('Post-compression verification failed')
