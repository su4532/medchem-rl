"""Download declared BindingDB-curated exports and assay joins; retain source bytes."""
import concurrent.futures
import hashlib
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://www.bindingdb.org/rwd/bind/downloads/'
FILES = [
    'BindingDB_BindingDB_Articles_202610_tsv.zip',
    'BindingDB_Patents_202610_tsv.zip',
    'BindingDB_Assays_202610_tsv.zip',
    'BindingDB_rsid_eaids_202610_tsv.zip',
]

def download(name):
    folder = ROOT / 'data' / 'curated_raw'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    url = BASE + name
    if not path.exists():
        temp = path.with_suffix('.part')
        req = urllib.request.Request(url, headers={'User-Agent': 'medchem-campaign-audit/1.0'})
        with urllib.request.urlopen(req, timeout=180) as response, temp.open('wb') as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if not zipfile.is_zipfile(temp):
            raise ValueError(f'Expected ZIP, got {temp.stat().st_size} bytes: {name}')
        temp.replace(path)
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
    with zipfile.ZipFile(path) as archive:
        entries = [{'name': x.filename, 'bytes': x.file_size} for x in archive.infolist()]
        bad = archive.testzip()
        if bad:
            raise ValueError(f'Bad ZIP CRC: {name}: {bad}')
    result = {'source_url': url, 'file': str(path.relative_to(ROOT)),
              'bytes': path.stat().st_size, 'sha256': sha.hexdigest(), 'entries': entries,
              'downloaded_at_unix': time.time(), 'zip_crc_passed': True}
    print(json.dumps(result), flush=True)
    return result

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(download, FILES))
    (ROOT / 'reports' / 'curated_downloads.json').write_text(json.dumps(results, indent=2))
