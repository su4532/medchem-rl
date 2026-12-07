"""Upload exported oracle-SFT adapters to a private Hugging Face repo.

Each checkpoint goes to its own subfolder plus a top-level model card. Private by
default; add collaborators in the repo settings or pass --public.
"""
import argparse
from pathlib import Path
from huggingface_hub import HfApi

EXPORTS = Path.home() / 'cluster-results/local/medchem-rl/sft-20261207/exports'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='AdityaShah/inkling2-mini-medchem-oracle-sft')
    ap.add_argument('--public', action='store_true')
    a = ap.parse_args()
    api = HfApi()
    api.create_repo(a.repo, private=not a.public, exist_ok=True, repo_type='model')
    for d in sorted(EXPORTS.glob('oracle-sft-epoch*')):
        if not (d / 'adapter_model.safetensors').exists():
            print('skip (not exported yet):', d.name); continue
        api.upload_folder(folder_path=d, repo_id=a.repo, path_in_repo=d.name,
                          allow_patterns=['adapter_config.json', 'adapter_model.safetensors', 'README.md'],
                          commit_message=f'Add {d.name} LoRA adapter')
        print('uploaded', d.name)
    card = EXPORTS / 'oracle-sft-epoch1/README.md'
    if card.exists():
        api.upload_file(path_or_fileobj=card, path_in_repo='README.md', repo_id=a.repo,
                        commit_message='Model card')
    info = api.model_info(a.repo, files_metadata=True)
    print('private:', info.private)
    for s in info.siblings: print(' ', s.rfilename, s.size)
    print('https://huggingface.co/' + a.repo)


if __name__ == '__main__':
    main()
