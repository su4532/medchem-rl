"""Export a Tinker LoRA checkpoint to HuggingFace format and download it locally.

Produces a self-contained adapter directory that can be published anywhere
(HF Hub, a GitHub release, a lab server). Refuses to run if checkpoint storage
is not free.
"""
import argparse, json, os, urllib.request
from pathlib import Path
import tinker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--name', required=True, help='external checkpoint name')
    ap.add_argument('--out', required=True, help='local directory to download into')
    a = ap.parse_args()
    os.environ.setdefault('TINKER_API_KEY', (Path.home() / '.config/tinker/api-key').read_text().strip())

    usage = tinker.AdminClient().get_current_checkpoint_storage_usage().result().model_dump(mode='json')
    if usage['effective_rate_usd_per_gigabyte_month'] != 0:
        raise RuntimeError('Checkpoint storage is not free; refusing to export')

    svc = tinker.ServiceClient(display_name='Medchem weight export')
    tc = svc.create_training_client_from_state(a.state)
    resp = tc.save_weights_external(a.name).result()
    path = resp.path if hasattr(resp, 'path') else resp.model_dump(mode='json')['path']
    print('external checkpoint:', path)

    urls = tinker.RestClient().get_external_weights_urls(path).result().model_dump(mode='json')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    total = 0
    for rel, url in sorted(urls['urls'].items()):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        n = dest.stat().st_size; total += n
        print('  %-40s %8.2f MB' % (rel, n / 1e6))
    json.dump(dict(tinker_state=a.state, external_path=path, files=sorted(urls['urls']),
                   total_bytes=total), open(out / 'export.json', 'w'), indent=1)
    print('total %.1f MB -> %s' % (total / 1e6, out))


if __name__ == '__main__':
    main()
