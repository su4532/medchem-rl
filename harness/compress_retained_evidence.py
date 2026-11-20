"""Losslessly compress immutable text evidence with native APFS compression.

Logical bytes, mode, and mtime are checked before atomic replacement. No files
are deleted. For an active run use --completed-episodes, which selects only
step records and final evaluations in episodes with a final evaluation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def compress(roots, log, completed_episodes=False):
    candidates = []
    for root in roots:
        if completed_episodes:
            for final in root.glob('replicate-*/runs/*/*/evaluation.private.json'):
                candidates.extend(final.parent.glob('step-*'))
                candidates.append(final)
        else:
            candidates.extend(root.rglob('*'))
    count = saved = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as receipts:
        for path in candidates:
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix not in {'.json', '.jsonl', '.txt', '.sse', '.html', '.xml', '.csv'}:
                continue
            before = path.stat()
            if before.st_size < 16384 or before.st_flags & 0x20:
                continue
            original = sha(path)
            temp = path.with_name('.' + path.name + '.compress-' + uuid.uuid4().hex)
            try:
                subprocess.run(['/usr/bin/ditto', '--hfsCompression', '--noclone', str(path), str(temp)], check=True, capture_output=True)
                after = temp.stat()
                assert sha(temp) == original
                assert (after.st_size, after.st_mtime_ns, after.st_mode) == (before.st_size, before.st_mtime_ns, before.st_mode)
                current = path.stat()
                assert (current.st_ino, current.st_size, current.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
                assert sha(path) == original
                reclaimed = (before.st_blocks - after.st_blocks) * 512
                if reclaimed <= 0:
                    continue
                os.replace(temp, path)
                receipt = dict(path=str(path.resolve()), sha256=original, logical_bytes=before.st_size,
                               before_allocated_bytes=before.st_blocks * 512, after_allocated_bytes=after.st_blocks * 512,
                               mtime_ns=before.st_mtime_ns, mode=before.st_mode, unix=time.time())
                receipts.write(json.dumps(receipt) + '\n')
                receipts.flush()
                count += 1
                saved += reclaimed
                if count % 1000 == 0:
                    print(json.dumps(dict(files=count, reclaimed_GiB=round(saved / 2**30, 3))), flush=True)
            finally:
                if temp.exists():
                    temp.unlink()
    print(json.dumps(dict(status='complete', files=count, reclaimed_GiB=round(saved / 2**30, 3))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('roots', nargs='+', type=Path)
    p.add_argument('--log', required=True, type=Path)
    p.add_argument('--completed-episodes', action='store_true')
    args = p.parse_args()
    compress(args.roots, args.log, args.completed_episodes)
