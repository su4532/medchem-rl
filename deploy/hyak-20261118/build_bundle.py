"""Explicit code/input allowlist for the November 18 Hyak deployment."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = Path(__file__).resolve().parent
STAGE = ROOT / 'tmp/hyak-code-update-20261118'
PAYLOAD = STAGE / 'payload'
EXT = {'.py', '.sh', '.bash', '.js', '.ts', '.tsx', '.jsx', '.css', '.html', '.toml', '.yaml', '.yml'}
SKIP = {'__pycache__', 'node_modules', '.git', '.venv'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    PAYLOAD.mkdir(parents=True, exist_ok=True)
    chosen = {}

    def put(path, dest=None, kind='code'):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Nonregular payload file: ' + str(path))
        rel = str(dest or path.relative_to(ROOT))
        if any(x in SKIP for x in Path(rel).parts) or path.name in {'auth.json', 'credentials.json', 'llmproxy-key'}:
            raise RuntimeError('Disallowed payload file: ' + rel)
        target = PAYLOAD / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        chosen[rel] = kind

    def generated(rel, value, kind='input'):
        p = PAYLOAD / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        chosen[rel] = kind

    roots = ['harness', 'pilot', 'rl_smoke', 'bindingdb_campaigns', 'chembl_pubchem_mining', 'llmproxy_chat']
    for name in roots:
        base = ROOT / name
        for p in base.iterdir():
            if p.is_file() and (p.suffix in EXT or p.name.startswith('requirements') or p.name in {'README.md', 'README.txt'}):
                if p.name not in {'inspect.html', 'inspect_curated_selection.html'}:
                    put(p)
        for sub in ['tests', 'scripts', 'src', 'medchem_env', 'vendor', 'pocket_explorer',
                    'environment_viewer', 'bindingdb_audit_viewer', 'exact_jump_viewer', 'mimo_viewer']:
            d = base / sub
            if not d.is_dir():
                continue
            for p in d.rglob('*'):
                if any(x in SKIP for x in p.relative_to(d).parts):
                    continue
                if p.is_file() and (p.suffix in EXT or p.name in {'README.md', 'README.txt'}):
                    put(p)
    for p in DEPLOY.iterdir():
        if p.is_file() and p.suffix in {'.py', '.txt', '.slurm'}:
            put(p)
    put(ROOT / 'AGENTS.md')
    put(ROOT / 'harness/RL_ENVIRONMENT_LESSONS.md')
    # Catalogs are operational inputs to selection and inspection, not run results.
    for name in ['environment_catalog.json', 'potential_sequential_training.json', 'provenance_groups.json',
                 'source_environment_coverage.json', 'current_source_inventory_summary.json',
                 'curator_inspector_selection.json', 'data_provenance_and_coverage.md']:
        put(ROOT / 'bindingdb_campaigns/reports' / name, kind='catalog')
    spec = dict(source_root=str(ROOT), derived_environments=[], manifests=[], relocated_json=[])
    manifest_names = ['decile-start-under100um-20261116', 'frontier100-rationale-20261115',
                      'memory-rationale-pilot-20261113']
    for name in manifest_names:
        path = ROOT / 'harness' / name / 'manifest.private.json'
        value = json.loads(path.read_text())
        spec['manifests'].append(dict(destination=str(path.relative_to(ROOT)), value=value))
        if name.startswith('decile-'):
            for row in value['environments'].values():
                env = Path(row['path'])
                parent = row['start_policy_provenance']
                data = json.loads(env.read_text())
                spec['derived_environments'].append(dict(
                    parent=str(Path(parent['parent_path']).relative_to(ROOT)),
                    parent_sha256=parent['parent_sha256'], starts=data['starts'],
                    destination=str(env.relative_to(ROOT)), sha256=row['sha256']))
    runtime = ROOT / 'harness/clean-frontier-20261113/runtime'
    for name in ['instructions.txt', 'model-catalog.json']:
        put(runtime / name, kind='runtime_template')
    spec['relocated_json'].append(dict(destination=str((runtime / 'settings.json').relative_to(ROOT)),
                                      value=json.loads((runtime / 'settings.json').read_text())))
    # New source-linked draft datasets remain separate from production selection.
    drafts = ROOT / 'chembl_pubchem_mining/runs/2026-11-13'
    for p in (drafts / 'draft_environments').glob('*.json'):
        put(p, kind='draft_environment')
    spec['relocated_json'].append(dict(destination=str((drafts / 'draft_environment_manifest.json').relative_to(ROOT)),
                                      value=json.loads((drafts / 'draft_environment_manifest.json').read_text())))
    generated('deploy/hyak-20261118/input-spec.json', spec)
    # Minimal structural source needed by Pocket Explorer; no LLM traces, scores,
    # provider receipts, downloads or confidence arrays.
    poses = ROOT / 'harness/pose-contacts-20261115'
    dest = Path('runtime-data/hyak-20261118/pose-contacts')
    sets = json.loads((poses / 'ligand-role-review/task-sets.json').read_text())
    targets = json.loads((poses / 'fold-targets.private.json').read_text())
    index = json.loads((poses / 'private/task-index.json').read_text())
    active, missing = [], []
    wanted_folds = set()
    for tid in sets['provisional_retained']:
        target, = [x for x in targets if tid in x['task_ids']]
        folds = list((poses / 'fold-jobs').glob('*/artifacts/' + target['name'] + '.cif'))
        if not folds:
            missing.append(tid)
            continue
        if len(folds) != 1:
            raise RuntimeError('Ambiguous structural input')
        active.append(tid)
        wanted_folds.add(folds[0])
        for sub in ['tasks', 'initial-contacts']:
            p = poses / 'private' / sub / (tid + '.json')
            if sub == 'initial-contacts':
                record = json.loads(p.read_text())
                generated(str(dest / 'private' / sub / p.name),
                          {k: record[k] for k in ['interactions', 'mapping']}, 'structure_input')
            else:
                put(p, dest / p.relative_to(poses), 'structure_input')
    for p in wanted_folds:
        put(p, dest / p.relative_to(poses), 'structure_input')
    generated(str(dest / 'fold-targets.private.json'),
              [t for t in targets if any(tid in active for tid in t['task_ids'])], 'structure_input')
    generated(str(dest / 'private/task-index.json'), [t for t in index if t['task_id'] in active], 'structure_input')
    generated(str(dest / 'selection.json'), dict(active_task_ids=active, missing_fold_task_ids=missing,
        retained_pending_fold=len(missing), held_or_excluded_task_ids=sorted(set(sets['original'])-set(sets['provisional_retained'])),
        selection='Provisionally retained by local ligand-role review; only tasks with existing predicted structures. No new folds.'))
    assert len(active) == 113 and len(missing) == 2
    # Do not ship any actual credential, including a literal accidentally in code.
    secrets = [(ROOT / 'llmproxy-key').read_bytes().strip()]
    for rel in chosen:
        p = PAYLOAD / rel
        if p.suffix in {'.py', '.json', '.txt', '.toml', '.sh', '.slurm'}:
            data = p.read_bytes()
            if any(len(secret) >= 12 and secret in data for secret in secrets):
                raise RuntimeError('Credential detected in selected payload: ' + rel)
    baseline = {d['path']: d['sha256'] for d in map(json.loads,
                (ROOT / 'handoff/hyak-20261106/FILES.sha256.jsonl').open())}
    files = [dict(path=rel, sha256=sha(PAYLOAD / rel), bytes=(PAYLOAD / rel).stat().st_size,
                  kind=chosen[rel], prior_sha256=baseline.get(rel)) for rel in sorted(chosen)]
    (STAGE / 'manifest.json').write_text(json.dumps(dict(version=1, files=files,
        excluded='Run evidence, model/provider receipts, credentials, private Codex state, old run configurations, raw source downloads and base corpus copies.'), indent=2) + '\n')
    shutil.copy2(DEPLOY / 'install_payload.py', STAGE / 'install_payload.py')
    archive = STAGE / 'update.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=6) as tar:
        for rel in sorted(chosen):
            tar.add(PAYLOAD / rel, arcname='payload/' + rel, recursive=False)
        tar.add(STAGE / 'manifest.json', arcname='manifest.json')
        tar.add(STAGE / 'install_payload.py', arcname='install_payload.py')
    summary = dict(files=len(files), payload_bytes=sum(f['bytes'] for f in files),
                   archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
                   active_structure_tasks=len(active), predicted_structures=len(wanted_folds))
    (STAGE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
