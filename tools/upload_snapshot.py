"""Upload completed snapshot groups to an existing private draft release.

Resume by comparing local receipts with GitHub's recorded asset size/digest.
The release remains a draft until the caller has reviewed final verification.
"""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def gh(*args):
    return subprocess.check_output(['gh', *args], text=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--skip-group', action='append', default=[])
    p.add_argument('--hold-finalization', action='store_true')
    a = p.parse_args(); out = a.out.resolve()
    lock = (out / 'upload.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(__import__('os').getpid())); lock.flush()
    release = json.loads(gh('release', 'view', a.tag, '--repo', a.repo, '--json', 'databaseId,isDraft,url'))
    assert release['isDraft'], 'Only stage uploads to an existing draft.'
    rid = release['databaseId']
    verified = {}

    def remote_assets():
        pages = gh('api', f'repos/{a.repo}/releases/{rid}/assets?per_page=100', '--paginate', '--slurp')
        return {x['name']: x for page in json.loads(pages) for x in page}

    def upload(item, remote):
        path = out / item['name']
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], item['name']
        if item['name'] not in remote:
            for attempt in range(3):
                result = subprocess.run(['gh', 'release', 'upload', a.tag, str(path), '--repo', a.repo], capture_output=True, text=True)
                if result.returncode == 0:
                    break
                actual = remote_assets().get(item['name'])
                if actual and actual['state'] == 'uploaded':
                    break
                if attempt == 2:
                    raise RuntimeError('Upload failed for ' + item['name'] + ': ' + result.stderr[:500])
                time.sleep(10)
        actual = remote_assets()[item['name']]
        assert actual['state'] == 'uploaded' and actual['size'] == item['bytes'], item['name']
        if actual.get('digest'):
            assert actual['digest'] == 'sha256:' + item['sha256'], item['name']
            method = 'github_sha256_digest'
        else:
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(['gh', 'release', 'download', a.tag, '--repo', a.repo,
                                '--pattern', item['name'], '--dir', td], check=True)
                assert sha(Path(td) / item['name']) == item['sha256'], item['name']
            method = 'downloaded_sha256'
        result = {**item, 'asset_id': actual['id'], 'verification': method}
        print(json.dumps({'uploaded_and_verified': item['name'], 'bytes': item['bytes']}), flush=True)
        return result

    while True:
        desired = {}
        for receipt in out.glob('*.receipt.json'):
            try:
                data = json.loads(receipt.read_text())
            except ValueError:
                continue
            if data['group'] in a.skip_group:
                continue
            desired.update({x['name']: x for x in data['assets']})
        final = out / 'bundle-index.json'
        if final.exists() and not a.skip_group and not a.hold_finalization:
            data = json.loads(final.read_text())
            desired = {x['name']: x for g in data['groups'] for x in g['assets']}
            for name in ['bundle-index.json', 'inventory-summary.json', 'snapshot-summary.json',
                         'inventory-full.jsonl.gz', 'gzip-screening.json', 'archive-recovery.json',
                         'sqlite-screening.json', 'structured-token-screening.json',
                         'peptide-token-screening.json', 'third-party-trace-screening.json',
                         'download-format-screening.json']:
                path = out / name
                if not path.exists():
                    continue
                desired[name] = {'name': name, 'bytes': path.stat().st_size, 'sha256': sha(path)}
            sums = out / 'SHA256SUMS'
            sums.write_text(''.join(f"{x['sha256']}  {x['name']}\n" for x in sorted(desired.values(), key=lambda x:x['name'])))
            desired[sums.name] = {'name': sums.name, 'bytes': sums.stat().st_size, 'sha256': sha(sums)}
        pending = [x for x in desired.values() if x['name'] not in verified]
        if pending:
            remote = remote_assets()
            with ThreadPoolExecutor(max_workers=2) as pool:
                for item in pool.map(lambda x: upload(x, remote), pending):
                    verified[item['name']] = item
            (out / 'upload-verification.json').write_text(json.dumps({'release_id': rid,
                'tag': a.tag, 'assets': list(verified.values()), 'complete': not a.skip_group and not a.hold_finalization and final.exists() and len(verified)==len(desired)}, indent=2)+'\n')
        if not a.skip_group and not a.hold_finalization and final.exists() and len(verified) == len(desired):
            print(json.dumps({'all_assets_verified': len(verified), 'release_id': rid,
                              'uploaded_bytes': sum(x['bytes'] for x in verified.values())}), flush=True)
            return
        time.sleep(10)


if __name__ == '__main__':
    main()
