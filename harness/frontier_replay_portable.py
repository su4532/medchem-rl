"""Replay saved outputs after relocation without rewriting their provenance files."""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path

import frontier_report
from run import load_manifest


def relocated_manifest(manifest_path, project):
    original=json.loads(Path(manifest_path).read_text())
    original_project=Path(next(iter(original['environments'].values()))['path']).parents[2]
    project=Path(project).resolve()
    old=str(original_project)+'/'
    def remap(value):
        if isinstance(value,str) and value.startswith(old):
            return str(project/value[len(old):])
        if isinstance(value,list):
            return [remap(v) for v in value]
        if isinstance(value,dict):
            return {remap(k):remap(v) for k,v in value.items()}
        return value
    mapped=remap(original)
    # Use the original verifier on remapped private paths. Bytes, pin hashes,
    # public prompts, saved responses, and the original manifest stay untouched.
    with tempfile.TemporaryDirectory(prefix='frontier-replay-paths-') as directory:
        path=Path(directory)/'manifest.json'
        path.write_text(json.dumps(mapped))
        verified=load_manifest(path)
    return verified


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    verified=relocated_manifest(args.root/'manifest.private.json',args.project)
    if args.check_only:
        print(json.dumps(dict(status='verified',environments=len(verified['environments']),pins=len(verified['pins']))))
        return
    frontier_report.load_manifest=lambda _:verified
    frontier_report.report(args.root,require_complete=True,workers=args.workers)


if __name__=='__main__':
    main()
