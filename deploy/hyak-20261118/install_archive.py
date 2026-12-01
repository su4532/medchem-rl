"""Install an authenticated archive without reopening every staged GPFS file."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    raw = args.archive.read_bytes()
    if sha(raw) != args.sha256:
        raise RuntimeError('Archive checksum mismatch')
    root = args.root.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        manifest = json.load(archive.extractfile('manifest.json'))
        payload = {}
        for row in manifest['files']:
            rel = Path(row['path'])
            if rel.is_absolute() or '..' in rel.parts:
                raise RuntimeError('Unsafe path')
            member = archive.getmember('payload/' + row['path'])
            if not member.isfile():
                raise RuntimeError('Nonregular payload member')
            content = archive.extractfile(member).read()
            if sha(content) != row['sha256']:
                raise RuntimeError('Member checksum mismatch')
            payload[row['path']] = (content, member.mode & 0o777)
    print('ARCHIVE_AND_ALL_MEMBERS_VERIFIED', flush=True)
    plan, old_contents, checked_parents = [], {}, set()
    for row in manifest['files']:
        rel = row['path']; target = root / rel
        if target.parent not in checked_parents:
            if not target.parent.resolve().is_relative_to(root):
                raise RuntimeError('Destination escapes root')
            checked_parents.add(target.parent)
        if target.is_symlink():
            raise RuntimeError('Refusing symlink destination')
        content = target.read_bytes() if target.exists() else None
        old = sha(content) if content is not None else None
        if old not in (None, row['sha256'], row['prior_sha256']):
            raise RuntimeError('Unexpected remote changes: ' + rel)
        action = 'unchanged' if old == row['sha256'] else 'add' if old is None else 'replace'
        if action == 'replace':
            old_contents[rel] = content
        plan.append(dict(path=rel, old_sha256=old, new_sha256=row['sha256'], action=action))
    print('ALL_DESTINATIONS_CHECKED', flush=True)
    backup = root / 'deploy/hyak-20261118/replaced-files'
    completed = 0
    for item in plan:
        if item['action'] == 'unchanged':
            continue
        rel = item['path']; target = root / rel
        if item['action'] == 'replace':
            saved = backup / rel
            saved.parent.mkdir(parents=True, exist_ok=True)
            if saved.exists():
                if sha(saved.read_bytes()) != item['old_sha256']:
                    raise RuntimeError('Backup conflict')
            else:
                saved.write_bytes(old_contents[rel])
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + '.deploying')
        data, mode = payload[rel]
        temp.write_bytes(data)
        temp.chmod(mode)
        temp.replace(target)
        completed += 1
        if completed % 100 == 0:
            print('FILES_WRITTEN', completed, flush=True)
    # Verify installed bytes, reading only the files actually changed.
    for item in plan:
        if item['action'] != 'unchanged' and sha((root / item['path']).read_bytes()) != item['new_sha256']:
            raise RuntimeError('Installed checksum mismatch')
    log = root / 'deploy/hyak-20261118'
    record = dict(status='PASS', archive_sha256=args.sha256,
                  installer_sha256=sha(Path(__file__).read_bytes()), plan=plan)
    (log / 'installation.json').write_text(json.dumps(record, indent=2) + '\n')
    (log / 'installed-files.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(status='PASS', files=len(plan), written=completed,
          counts={a: sum(p['action'] == a for p in plan) for a in ['add', 'replace', 'unchanged']})), flush=True)


if __name__ == '__main__':
    main()
