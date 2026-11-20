"""Verify and install allowlisted files, backing up every changed destination."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    stage = Path(__file__).resolve().parent
    root = args.root.resolve()
    manifest = json.loads((stage / 'manifest.json').read_text())
    plan = []
    for row in manifest['files']:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise RuntimeError('Invalid payload path')
        source, target = stage / 'payload' / rel, root / rel
        if not target.resolve().is_relative_to(root):
            raise RuntimeError('Destination escapes project')
        if source.is_symlink() or sha(source) != row['sha256']:
            raise RuntimeError('Payload checksum mismatch: ' + str(rel))
        if target.is_symlink():
            raise RuntimeError('Refusing symlink destination: ' + str(rel))
        old = sha(target) if target.exists() else None
        if old not in (None, row['sha256'], row['prior_sha256']):
            raise RuntimeError('Remote file differs from known base; review before replacing: ' + str(rel))
        plan.append(dict(path=str(rel), old_sha256=old, new_sha256=row['sha256'],
                         action='unchanged' if old == row['sha256'] else 'add' if old is None else 'replace'))
    if args.apply:
        backup = root / 'deploy/hyak-20261118/replaced-files'
        for item in plan:
            if item['action'] == 'unchanged':
                continue
            rel = Path(item['path']); target = root / rel
            if item['old_sha256']:
                saved = backup / rel
                saved.parent.mkdir(parents=True, exist_ok=True)
                if saved.exists() and sha(saved) != item['old_sha256']:
                    raise RuntimeError('Backup conflict')
                if not saved.exists():
                    shutil.copy2(target, saved)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + '.deploying')
            shutil.copy2(stage / 'payload' / rel, temp)
            temp.replace(target)
        for row in manifest['files']:
            if sha(root / row['path']) != row['sha256']:
                raise RuntimeError('Post-install verification failed')
        log = root / 'deploy/hyak-20261118'
        (log / 'installation.json').write_text(json.dumps(dict(status='PASS', plan=plan), indent=2) + '\n')
        shutil.copy2(stage / 'manifest.json', log / 'installed-files.json')
    print(json.dumps(dict(applied=args.apply, files=len(plan),
        counts={action: sum(p['action'] == action for p in plan) for action in ['add', 'replace', 'unchanged']})))


if __name__ == '__main__':
    main()
