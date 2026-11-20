"""Prepare, run, and replay the fixed-panel Bayesian-optimization extension."""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy
import rdkit
from benchmark import digest, save
from frontier_benchmark import create_episode
from frontier_protocol import StopEpisode, BUDGET, ASSAY_COST, request_for
from frontier_bo_policy import GPPolicy, ARMS, SETTINGS, VERSION
from menu import MenuEpisode
from run import load_manifest

HERE = Path(__file__).resolve().parent
DEPENDENCIES = ['frontier_bo.py', 'frontier_bo_policy.py', 'frontier_bo_report.py',
    'frontier_bo_verify.py', 'frontier_benchmark.py', 'frontier_protocol.py',
    'frontier_codex.py', 'benchmark.py', 'codex_client.py', 'menu.py', 'run.py',
    'context.py', 'frontier_replay_portable.py', 'verify_frontier_extension_archive.py']


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def compare_or_save(path, value, replay):
    if path.exists():
        original = json.loads(path.read_text())
        if path.name.endswith('.decision.json'):
            left, right = dict(original), dict(value)
            old_diagnostics, new_diagnostics = left.pop('diagnostics'), right.pop('diagnostics')
            match = left == right and diagnostics_equal(old_diagnostics, new_diagnostics)
        else:
            match = original == value
        if not match:
            raise ValueError('Saved transaction differs from replay: ' + str(path))
    elif replay:
        raise ValueError('Missing replay transaction: ' + str(path))
    else:
        save(path, value)


def diagnostics_equal(left, right, field=None):
    """Tolerate linear-algebra roundoff only in derived GP floating quantities."""
    derived = {'posterior_weight','mean','sd','expected_improvement',
               'log_expected_improvement','max_expected_improvement'}
    if isinstance(left,dict) and isinstance(right,dict):
        return set(left)==set(right) and all(diagnostics_equal(left[k],right[k],k) for k in left)
    if isinstance(left,list) and isinstance(right,list):
        return len(left)==len(right) and all(diagnostics_equal(a,b,field) for a,b in zip(left,right))
    if field in derived and isinstance(left,float) and isinstance(right,float):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-10)
    return left == right


def episode(root, row, arm, replicate, pool, replay=False):
    path = root / 'runs' / arm / f'replicate-{replicate}' / row['environment_id']
    if not replay:
        path.mkdir(parents=True, exist_ok=True)
    env = StopEpisode(MenuEpisode(pool, seed=row['seed'], start_id=row['start_id'], id_key=row['id_key'],
                                  budget=BUDGET, menu_size=8, task_context=row['task_context']))
    # Common tie seeds make the two acquisition variants identical until STOP.
    seed = f'bo-ties:20261110:{row["environment_id"]}:{replicate}'
    policy = GPPolicy(arm, seed)
    actions, rationales = [], []
    while not env.observation()['terminated']:
        obs = env.observation(); index = len(actions)
        choice = policy.choose(obs)
        if len(choice['rationale'].split()) > 60 or len(choice['rationale']) > 600:
            raise ValueError('Rationale exceeded shared limit')
        decision = dict(decision=index+1, observation=obs, **choice)
        # Persist the choice and rationale BEFORE revealing the selected assay.
        compare_or_save(path / f'step-{index:03d}.decision.json', decision, replay)
        transition = env.step({'action': choice['action']})
        after = transition.pop('observation')
        transition['post_observation_sha256'] = json_digest(after)
        compare_or_save(path / f'step-{index:03d}.transition.json', transition, replay)
        actions.append(choice['action'])
        rationales.append(dict(arm=arm, replicate=replicate, environment=row['environment_id'],
                               decision=index+1, action=choice['action'], rationale=choice['rationale']))
    result = dict(status='complete', arm=arm, replicate=replicate, environment=row['environment_id'],
                  group=row['provenance_group'], seed=seed, actions=actions, metrics=env.evaluation())
    compare_or_save(path / 'evaluation.private.json', result, replay)
    if len(list(path.glob('step-*.decision.json'))) != len(actions) or len(list(path.glob('step-*.transition.json'))) != len(actions):
        raise ValueError('Unexpected transactions after terminal state')
    m = result['metrics']
    record = dict(arm=arm, replicate=replicate, environment=row['environment_id'], group=row['provenance_group'],
                  net_reward=m['net_reward'], gain=m['improvement'], queries_used=m['query_count'],
                  stopped=int(m['stopped_by_model']), model_failed=0, decisions=len(actions),
                  censored_acquired=sum(v['measurement'].get('p_activity') is None for v in env.observation()['observed']),
                  **{f'net_reward_at_{n}':m['net_reward_curve_0_to_budget'][n] for n in (20,50,75)})
    return dict(record=record, rationales=rationales, actions=actions)


def environment_job(task):
    root, row, replay = task
    root = Path(root)
    template = create_episode(row)
    output = [episode(root, row, arm, rep, template.pool, replay) for rep in (1,2,3) for arm in ARMS]
    # The budget companion is an exact continuation, never an oracle-selected stop.
    for rep in (1,2,3):
        cost = next(v['actions'] for v in output if v['record']['replicate']==rep and v['record']['arm']=='gp-ei-cost')
        budget = next(v['actions'] for v in output if v['record']['replicate']==rep and v['record']['arm']=='gp-ei-budget')
        prefix = cost[:-1] if cost[-1] == 'STOP' else cost
        if budget[:len(prefix)] != prefix:
            raise ValueError('BO companion diverged before the stopping decision')
    return output


def check(root, project=None):
    cfg = json.loads((root/'benchmark.json').read_text())
    if cfg['settings'] != SETTINGS or cfg['version'] != VERSION:
        raise ValueError('BO settings changed')
    for name, sha in cfg['source_sha256'].items():
        if digest(HERE/name) != sha:
            raise ValueError('Frozen BO source changed: '+name)
    for name, sha in cfg['evidence_sha256'].items():
        if digest(root/name) != sha:
            raise ValueError('Frozen BO evidence changed: '+name)
    if project:
        from frontier_replay_portable import relocated_manifest
        manifest = relocated_manifest(root/'manifest.private.json', project)
    else:
        manifest = load_manifest(root/'manifest.private.json')
    if digest(root/'manifest.private.json') != cfg['manifest_sha256']:
        raise ValueError('Panel changed')
    return cfg, manifest


def prepare(root, parent, base):
    if root.exists():
        raise ValueError('Choose a new output directory; existing results are never overwritten')
    for filename in ('archive-and-relocation-verification.json', 'final-audit.json'):
        if json.loads((parent/filename).read_text())['status'] != 'PASS':
            raise ValueError('Unverified frontier parent')
    manifest = load_manifest(parent/'manifest.private.json')
    root.mkdir(parents=True); (root/'source').mkdir(); (root/'parent').mkdir(); (root/'preflight').mkdir()
    shutil.copy2(parent/'manifest.private.json', root/'manifest.private.json')
    for name in ('results.json', 'per_episode.csv', 'archive-and-relocation-verification.json'):
        shutil.copy2(parent/name, root/'parent'/name)
    shutil.copy2(base/'per_environment.csv', root/'parent/legacy-baselines.csv')
    shutil.copy2(parent/'original-input-archive.json', root/'original-input-archive.json')
    audit=[]
    for row in manifest['environments'].values():
        obs = create_episode(row).observation()
        original = json.loads((base/'runs/luna-high'/row['environment_id']/'step-000.request.json').read_text())
        if request_for(obs, 'gpt-6-luna', 'high') != original:
            raise ValueError('Initial BO state differs from frontier state')
        audit.append(dict(environment=row['environment_id'], initial_public_observation_sha256=json_digest(obs)))
    save(root/'preflight/initial-state-audit.json', dict(status='PASS', environments=len(audit), rows=audit))
    for name in DEPENDENCIES:
        shutil.copy2(HERE/name, root/'source'/name)
    (root/'source/tests').mkdir()
    shutil.copy2(HERE/'tests/test_frontier_bo.py', root/'source/tests/test_frontier_bo.py')
    shutil.copy2(HERE/'tests/test_menu.py', root/'source/tests/test_menu.py')
    shutil.copy2(HERE.parent/'output/bo-policy-tests-20261110.txt', root/'preflight/policy-tests.txt')
    cfg = dict(version=VERSION, status='frozen_before_baseline_evaluation', environments=100,
               arms=list(ARMS), repeats=3, episodes=600, budget=BUDGET, assay_cost=ASSAY_COST, settings=SETTINGS,
               manifest_sha256=digest(root/'manifest.private.json'),
               source_sha256={name:digest(HERE/name) for name in DEPENDENCIES},
               evidence_sha256={str(p.relative_to(root)):digest(p) for d in ('parent','preflight','source/tests') for p in (root/d).rglob('*') if p.is_file()},
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, rdkit=rdkit.__version__,
               analysis=dict(bootstrap_draws=50000, bootstrap_seed=20261110, primary_comparisons=12,
                             groups='100 provenance groups; keep all repeats and methods together'),
               repeat_interpretation='Only numerical acquisition ties are randomized; identical BO repeats are valid, not independent replicate evidence.',
               citations=['https://leojklarner.github.io/gauche/notebooks/bayesian_optimisation_over_molecules.html',
                          'https://botorch.readthedocs.io/en/latest/acquisition.html'],
               predeclared_at_unix=time.time(), external_model_calls=0)
    save(root/'benchmark.json', cfg)
    (root/'PROTOCOL.txt').write_text(
        'BAYESIAN OPTIMIZATION ON THE FROZEN FRONTIER PANEL\n\n'
        'Same 100 environments, starts, opaque IDs, menu algorithm, 75 decisions,\n'
        'and 0.01 pActivity cost. Only acquired structures/exact labels and current\n'
        'menu structures enter the policy. No private labels, full graph, prior\n'
        'LLM actions, external model calls or external training data enter it.\n\n'
        'GP: chiral Morgan radius-2 2048-bit fingerprints, Tanimoto covariance.\n'
        'Uniform prior over signal SD {0.25,0.5,1,2} x noise SD {0.01,0.1,0.3}.\n'
        'Integrate an unknown constant mean analytically; weight these 12 GP\n'
        'components by restricted marginal likelihood using acquired labels only.\n'
        'Predictive variance includes assay noise because the scored endpoint is\n'
        'the next recorded assay. Compute each component EI stably in log space,\n'
        'then marginalize EI across components. No model selection on held-out\n'
        'panel labels or final rewards; no free warmup assays.\n\n'
        'Primary gp-ei-cost stops iff max current-menu EI <= actual cost 0.01.\n'
        'This is a myopic rule: it ignores future information value and the value\n'
        'of unlocking later menus. gp-ei-budget uses identical acquisition and\n'
        'tie seeds but exhausts the budget/frontier. It is a declared diagnostic,\n'
        'not a retrospectively chosen optimal stopping point. Censored bounds are\n'
        'not used as exact GP labels; their assays still cost and reveal neighbors.\n\n'
        'Run three tie seeds per condition. The method is otherwise deterministic;\n'
        'repeat equality is expected when acquisition ties do not change actions.\n'
        'Retain all frontier failures. Compare means over three repeats on each\n'
        'environment; average legacy random/kNN baselines over their original 20\n'
        'repeats. Report raw three-repeat means and paired differences. Supplemental\n'
        '50,000 paired group-bootstrap draws use seed 20261110 with simultaneous\n'
        '95% Bonferroni intervals for 12 primary-BO comparisons. The curated panel\n'
        'is not a random sample of all medicinal-chemistry environments.\n\n'
        'The baseline was added after seeing frontier results. All settings above\n'
        'were frozen before running it. GP priors/grid and censor omission are\n'
        'modeling choices; this is one BO implementation, not a ceiling on BO.\n\n'
        'Commands: frontier_bo.py run --root ROOT --workers 4; then\n'
        'frontier_bo_report.py --root ROOT; frontier_bo_verify.py --root ROOT.\n'
        'Portable replay requires the original input archive identified in\n'
        'original-input-archive.json; verification extracts it into a fresh directory.\n')
    print(json.dumps(dict(status='prepared', root=str(root), episodes=600)), flush=True)


def run(root, workers):
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, manifest = check(root)
        completed=0; started=time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(environment_job, (str(root), row, False)) for row in manifest['environments'].values()]
            for future in concurrent.futures.as_completed(futures):
                rows=future.result(); completed += len(rows)
                value=dict(status='running', completed=completed, expected=cfg['episodes'],
                           last_environment=rows[0]['record']['environment'], updated_at_unix=time.time())
                save(root/'progress.json', value); print(json.dumps(value), flush=True)
        save(root/'completion.json', dict(status='complete', episodes=completed, started_at_unix=started, finished_at_unix=time.time()))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command', choices=['prepare','run'])
    p.add_argument('--root', type=Path, required=True); p.add_argument('--parent', type=Path); p.add_argument('--base', type=Path)
    p.add_argument('--workers', type=int, default=4); a=p.parse_args()
    if not 1 <= a.workers <= 4: raise ValueError('Use 1–4 local workers')
    if a.command == 'prepare': prepare(a.root.resolve(), a.parent.resolve(), a.base.resolve())
    else: run(a.root.resolve(), a.workers)
