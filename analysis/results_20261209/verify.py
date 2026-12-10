"""Offline integrity and arithmetic checks for the compact result snapshot."""
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / 'evidence'


def read(path):
    return json.loads(path.read_text())


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-7), (a, b)


def score_check(d):
    if not isinstance(d, dict):
        return 0
    keys = {'elite_count', 'elite_recovered', 'elite_recall_percent'}
    checked = 0
    if keys <= d.keys() and all(isinstance(d[k], (int, float)) for k in keys):
        assert 0 <= d['elite_recovered'] <= d['elite_count']
        if d['elite_count']:
            close(100 * d['elite_recovered'] / d['elite_count'], d['elite_recall_percent'])
            checked += 1
        if 'measured_node_ids' in d:
            assert len(d['measured_node_ids']) == len(set(d['measured_node_ids']))
        if 'total_budget' in d and 'measurements' in d:
            assert d['measurements'] <= d['total_budget']
    for v in d.values():
        if isinstance(v, dict):
            checked += score_check(v)
        elif isinstance(v, list):
            checked += sum(score_check(x) for x in v if isinstance(x, dict))
    return checked


def main():
    manifest = read(BASE / 'manifest.json')
    checked = 0
    spec = importlib.util.spec_from_file_location('screen', BASE.parents[1] / 'tools/github_snapshot.py')
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    for row in manifest['files']:
        path = BASE / row['path']
        data = path.read_bytes()
        assert len(data) == row['bytes'], path
        assert hashlib.sha256(data).hexdigest() == row['sha256'], path
        assert screen.scan(path, [], nested=False) is None, path
        if path.suffix == '.json':
            try:
                checked += score_check(json.loads(data))
            except AssertionError as exc:
                raise AssertionError(str(path.relative_to(BASE))) from exc

    canonical = EVIDENCE / 'medchem-rl/output/canonical-frontier30-final-20261207'
    panel_root = EVIDENCE / 'medchem-rl/output/canonical-frontier30-largest50-20261208'
    panel = read(panel_root / 'panel.private.json')
    receipt = read(panel_root / 'verified-replicates.private.json')
    assert hashlib.sha256((panel_root / 'panel.private.json').read_bytes()).hexdigest() == receipt['panel_sha256']
    by_arm = defaultdict(list)
    episode_rows = []
    for rel, sha in receipt['sha256_by_result'].items():
        path = canonical / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, rel
        d = read(path)
        assert d['status'] == 'complete', rel
        by_arm[d['arm']].append(d)
        episode_rows.append({k: d[k] for k in ['arm', 'seed', 'environment_id', 'elite_count',
            'elite_recovered', 'starting_elite_recall_percent', 'elite_recall_percent',
            'within_episode_recall_change_pp', 'measurements', 'total_budget', 'termination']})
    assert len(episode_rows) == 600
    canonical_rows = []
    for arm, episodes in sorted(by_arm.items()):
        assert len(episodes) == 150
        per_env = defaultdict(list)
        for d in episodes:
            per_env[d['environment_id']].append(d)
        assert len(per_env) == 50 and all(len(v) == 3 for v in per_env.values())
        assert all(sorted(d['seed'] for d in v) == panel['replicate_seeds'] for v in per_env.values())
        start = mean(mean(d['starting_elite_recall_percent'] for d in v) for v in per_env.values())
        final = mean(mean(d['elite_recall_percent'] for d in v) for v in per_env.values())
        canonical_rows.append({'arm': arm, 'environments': 50, 'repeats': 3, 'episodes': 150,
            'assay_budget_percent': 30, 'starting_recall_percent': start,
            'final_recall_percent': final, 'change_pp': final - start,
            'terminations': dict(Counter(d['termination'] for d in episodes))})
    with (BASE / 'canonical50-episodes.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(episode_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(episode_rows, key=lambda r: (r['arm'], r['environment_id'], r['seed'])))

    # Recompute historical benchmark macros from their retained environment rows.
    benchmark_rows = []
    for f in sorted((EVIDENCE / 'medchem-rl/output').glob('*/summary.json')):
        d = read(f)
        for b in d.get('budgets', []):
            if not isinstance(b, dict) or 'per_environment' not in b or 'final_elite_recall_percent' not in b:
                continue
            envs = b['per_environment']
            values = [x for x in envs if x.get('final_elite_recall_percent') is not None]
            if not values:
                continue
            start = mean(x['starting_elite_recall_percent'] for x in values)
            final = mean(x['final_elite_recall_percent'] for x in values)
            close(start, b['starting_elite_recall_percent'])
            close(final, b['final_elite_recall_percent'])
            benchmark_rows.append({'run': f.parent.name, 'budget_percent': b['budget_percent'],
                'status': b.get('status', d.get('status')), 'terminal': b.get('terminal_episodes'),
                'expected': b.get('expected_episodes'), 'environments': len(values),
                'starting_recall_percent': start, 'final_recall_percent': final,
                'change_pp': final - start, 'source': str(f.relative_to(BASE))})

    transfer = read(EVIDENCE / 'output/jesse-2-mini-benchmark50/evaluation-summary.json')
    assert transfer['completed'] == len(transfer['pairs']) == 49 and transfer['expected'] == 50
    heldout = [r for r in transfer['pairs'] if r['environment_id'] != transfer['plan']['training_environment']]
    assert len(heldout) == 48
    for records, key in [(transfer['pairs'], 'all_environments'), (heldout, 'excluding_training')]:
        close(mean(r['untrained_recall'] for r in records), transfer[key]['untrained_mean'])
        close(mean(r['overfit_recall'] for r in records), transfer[key]['overfit_mean'])
        for r in records:
            close(100 * r['untrained_elites'] / r['elites'], r['untrained_recall'])
            close(100 * r['overfit_elites'] / r['elites'], r['overfit_recall'])

    report = {'status': 'PASS', 'manifest_files': len(manifest['files']),
        'manifest_bytes': sum(r['bytes'] for r in manifest['files']),
        'elite_score_objects_checked': checked, 'canonical50_receipt_hashes_checked': 600,
        'historical_budget_aggregates_checked': len(benchmark_rows),
        'transfer_pairs_checked': 49, 'new_model_calls': 0,
        'limits': 'Checks establish byte integrity and recorded-count/aggregation consistency. No new provider calls, full raw-action replay, or independent reassignment of source assay labels.',
        'canonical50': canonical_rows, 'historical_benchmarks': benchmark_rows}
    (BASE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Canonical 50-environment results', '',
        '30% assay allowance, including the supplied start; three fixed rollout seeds per environment. '
        'Elite recall averages seeds within environments and weights the 50 environments equally. '
        'All 600 selected records match the previously saved verification receipt. '
        'Protocol failures and output-limit outcomes retain their actual acquired-compound scores.', '',
        '| Model condition | Episodes | Start recall % | Final recall % | Change pp | Terminations |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for r in canonical_rows:
        endings = ', '.join(f'{k}: {v}' for k, v in r['terminations'].items())
        lines.append(f"| {r['arm']} | {r['episodes']} | {r['starting_recall_percent']:.2f} | {r['final_recall_percent']:.2f} | {r['change_pp']:+.2f} | {endings} |")
    lines += ['', 'These are descriptive scores, not a paired significance claim. The remaining canonical roster '
              'is recorded separately and has uneven seed-3 coverage in this snapshot. '
              'Do not pool it into this complete, fixed panel.', '',
              'See [per-episode counts and budgets](canonical50-episodes.csv), '
              '[panel definition](evidence/medchem-rl/output/canonical-frontier30-largest50-20261208/panel.private.json), '
              'and [verification](verification.json).', '']
    (BASE / 'CANONICAL50.md').write_text('\n'.join(lines))
    print(json.dumps({k: v for k, v in report.items() if k not in ['historical_benchmarks', 'limits']}))


if __name__ == '__main__':
    main()
