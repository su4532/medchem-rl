"""Make the SFT sampler checkpoints loadable by collaborators' Tinker accounts.

Publishing lets any Tinker user who has the exact path sample from it; paths are
unguessable UUIDs. Reverse with --unpublish. Run by the checkpoint owner only.
"""
import argparse, os
from pathlib import Path
import tinker

SAMPLERS = {
    'oracle-sft-epoch1': 'tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch1-sampler',
    'oracle-sft-epoch2': 'tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch2-sampler',
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--unpublish', action='store_true'); a = ap.parse_args()
    os.environ.setdefault('TINKER_API_KEY', (Path.home() / '.config/tinker/api-key').read_text().strip())
    rc = tinker.RestClient()
    for name, path in SAMPLERS.items():
        fn = rc.unpublish_checkpoint_from_tinker_path if a.unpublish else rc.publish_checkpoint_from_tinker_path
        try:
            fn(path).result(); print(name, 'unpublished' if a.unpublish else 'published', path)
        except Exception as e:
            print(name, '->', str(e)[:200])


if __name__ == '__main__':
    main()
