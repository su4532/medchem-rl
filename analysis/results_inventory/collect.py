"""Restore compact, hash-verified experiment evidence without model/cloud jobs.

Only release archives are downloaded; no code from them is executed. Large
checkpoints/token traces are not restored. Temporary part archives are deleted
after extraction; compact evidence remains in an external cache. Frozen repo
runs are never edited. Run from any directory; use --manifests-only to inspect.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
CACHE=Path(os.environ.get('MEDCHEM_RESULT_CACHE',str(Path.home()/'.cache/medchem-results-inventory-20261201')))
GROUPS=['rl_elite','rl_elite_analysis','rl_elite_batched','rl_elite_precision',
 'rl_followup','rl_recovery_followup','rl_recovery_resume','rl_precision_compare_20261127',
 'rl_precision_pair_20261130','gepa_strategy_20261127','gepa_endpoint_20261128','gepa_endpoint10_20261128',
 'rl_tinker_pilot_20261127','rl_tinker_pilot_20261127_v2','rl_tinker_pilot_20261127_low',
 'rl_tinker_continue_20261128','rl_tinker_budget_probe_20261128','rl_tinker_curriculum_20261128',
 'rl_tinker_fixed10pct_20261128','rl_tinker_fixed20pct_20261129','rl_tinker_audit_20261129',
 'harness_prefix','harness_1','harness_2','harness_3','harness_4']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def fetch(asset):
    dest=CACHE/'assets'/asset['name'];dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or sha(dest)!=asset['sha256']:
        temp=dest.with_suffix(dest.suffix+'.download')
        temp.unlink(missing_ok=True)
        subprocess.run(['gh','release','download','workspace-20261201','--repo','su4532/medchem-rl',
                        '--pattern',asset['name'],'--output',str(temp)],check=True,capture_output=True)
        if sha(temp)!=asset['sha256']:raise RuntimeError('Hash mismatch '+asset['name'])
        temp.replace(dest)
    return dest


def wanted(entry):
    p=PurePosixPath(entry['path']);s=str(p);name=p.name
    if entry['bytes']>8_000_000 or p.suffix not in ('.json','.jsonl','.txt','.csv','.md'):return False
    # No per-turn tokens, provider receipts, optimizer states, or copied code trees.
    if any(x in p.parts for x in ['decisions','turns','sessions','samplers','storage','checkpoints']):return False
    if '/source/' in s or '/vendor/' in s or '/references/' in s:return False
    if name in ('result.json','episode.json'):
        if s.startswith('harness/') and '/episodes/' in s:return False
        return not any(x in p.parts for x in ['train','training','traces','candidates'])
    if '/evaluations/' in s and name.endswith('.json'):return True
    if '/panel/' in s:
        return name in ('manifest.json','random-baseline.json') or '/environments/' in s
    if '/episodes/' in s or '/cycle-' in s or '/turn-' in s:return False
    # Aggregate reports/settings, recorded evaluation conditions, and small audits.
    return bool(re.search(r'(summary|report|analysis|comparison|learning.curve|configuration|experiment|progress|status|complete|lineage|random.control|behavior|diagnostic|weights\.json|trajectories\.json|episodes\.json|pool\.json|evaluation|bootstrap|audit|manifest|results|metrics|protocol|README|precision|checkpoint)',name,re.I))


def manifest(group):
    assets=group['assets'];a=next(x for x in assets if '.manifest.' in x['name'])
    path=fetch(a);entries=[]
    with tarfile.open(path,'r:gz') as t:
        for m in t:
            if m.isfile() and m.name.endswith('.jsonl'):
                entries.extend(json.loads(line) for line in t.extractfile(m))
    print('Manifest',group['group'],len(entries),'files',flush=True)
    return entries


def restore(task):
    asset,entries=task;todo=[];restored=[]
    for e in entries:
        dest=CACHE/'evidence'/e['path']
        if not dest.exists() or sha(dest)!=e['sha256']:todo.append(e)
        restored.append(e)
    if not todo:return restored
    archive=fetch(asset);selected={e['path']:e for e in todo};found=set()
    with tarfile.open(archive,'r:gz') as t:
        for m in t:
            name=m.name.removeprefix('./')
            if name not in selected:continue
            e=selected[name]
            if not m.isfile() or '..' in PurePosixPath(name).parts or PurePosixPath(name).is_absolute():
                raise RuntimeError('Unsafe member '+name)
            b=t.extractfile(m).read()
            if len(b)!=e['bytes'] or hashlib.sha256(b).hexdigest()!=e['sha256']:
                raise RuntimeError('Member hash mismatch '+name)
            dest=CACHE/'evidence'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
            found.add(name)
            if found==set(selected):break
    if found!=set(selected):raise RuntimeError('Missing archive members '+str(set(selected)-found))
    archive.unlink()
    print('Restored',asset['name'],len(todo),'compact files; deleted part archive',flush=True)
    return restored


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifests-only',action='store_true');args=p.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    index=json.loads((ROOT/'docs/snapshot-20261201/bundle-index.json').read_text())
    groups=[g for g in index['groups'] if g['group'] in GROUPS]
    all_entries=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for entries in pool.map(manifest,groups):all_entries.extend(entries)
    chosen=[e for e in all_entries if wanted(e)]
    (CACHE/'selected.json').write_text(json.dumps(chosen))
    assets={a['name']:a for g in index['groups'] for a in g['assets']}
    names=sorted({e['asset'] for e in chosen})
    print('Selected',len(chosen),'files; assets to scan',len(names),'compressed GB',round(sum(assets[n]['bytes'] for n in names)/1e9,3),flush=True)
    if args.manifests_only:return
    # Reuse identical files already present in the clone, including frozen copies
    # whose paths differ from canonical run results. All reuse is by byte hash.
    wanted_names={PurePosixPath(e['path']).name for e in chosen}
    local_by_hash={}
    for path in ROOT.rglob('*'):
        if path.is_file() and path.name in wanted_names and '.git' not in path.parts and path.stat().st_size<=8_000_000:
            local_by_hash.setdefault(sha(path),path)
    reused=0
    for e in chosen:
        dest=CACHE/'evidence'/e['path']
        if not dest.exists() and e['sha256'] in local_by_hash:
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(local_by_hash[e['sha256']],dest);reused+=1
    print('Reused',reused,'byte-identical local files',flush=True)
    tasks=[(assets[n],[e for e in chosen if e['asset']==n]) for n in names]
    restored=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for entries in pool.map(restore,tasks):restored.extend(entries)
    (CACHE/'recovery.json').write_text(json.dumps(dict(release='workspace-20261201',groups=[g['group'] for g in groups],
        selected_files=len(restored),selected_bytes=sum(e['bytes'] for e in restored),
        verified_assets=names,files=restored),indent=2))
    print('Complete. Compact evidence bytes:',sum(e['bytes'] for e in restored),flush=True)


if __name__=='__main__':main()
