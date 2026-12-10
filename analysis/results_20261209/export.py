"""Freeze compact existing result evidence; never launch or resume experiments.

Usage: python3 export.py /path/to/medchem-llm
The destination must be new; this exporter will not refresh a frozen snapshot.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path

TOP = {
    'README.md', 'README.txt', 'REPORT.txt', 'COMPARISON.txt',
    'summary.json', 'report.json', 'comparison.json', 'evaluation-summary.json',
    'configuration.json', 'plan.json', 'plan.private.json', 'lineage.json',
    'frozen-hashes.json', 'source-hashes.json', 'source-snapshot.json',
    'progress.json', 'lifecycle.json', 'status.private.json', 'completion.json', 'verified-completion.json',
    'analysis-validation.json', 'delivery-verification.json', 'replay-audit.json',
    'independent-replay.json', 'evaluation-history.json', 'stopping-decision.json',
    'interruption.json', 'superseded.json', 'superseded-by-10pct.json',
    'superseded-by-20env.json', 'baseline-10.json', 'checkpoint25-10.json',
    'baseline-summary.json', 'baseline.json', 'matched-recall.json',
    'verified-results.json', 'failures.json', 'partial-results.json',
    'partial-report.json', 'training-state.json', 'reward-provenance.json',
    'offline-audit.json', 'offline-loss-direction.json', 'sampling-verification.json',
    'paired-input-validation.json', 'dual-world-statistics.json',
    'all-runs-with-ci.json', 'subset-results.json', 'oracle-results.json',
    'interval-results.json', 'curves.json', 'inputs.json', 'zero-counts.json',
    'source-data.json', 'historical-comparators.json', 'matched-environment-audit.json',
    'manifest.json', 'panel.private.json', 'verified-replicates.private.json',
    'random.private.json', 'comparison.private.json', 'completion.private.json',
}
OUTPUT_PREFIXES = (
    'astra-', 'luna-', 'inkling-frontier-', 'inkling-recovery-sweep-',
    'random-frontier-', 'frontier-comparison-', 'catalog-visibility-',
    'elite-catalog-', 'elite-count-subsets-', 'recovery-', 'staged-',
    'all-runs-error-', 'memorization-', 'assay-batches-', 'assay-repeats-',
    'canonical-frontier30-',
)
EXCLUDED_OUTPUT_PARTS = ('aws-resume', 'prompt-preview', 'assay-corrections',
                         'assay-qc', 'eligibility', 'revised', 'timeout')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def select(root):
    runs = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and p.name.startswith(('rl_overfit_', 'rl_eval_', 'rl_rorgamma_', 'rl_synthetic_')):
            runs.append(p)
    for p in sorted((root / 'output').iterdir()):
        if p.is_dir() and p.name.startswith(('jesse-2-mini-', 'p2x3-training-', 'rtg-advantage-', 'assay-memorization-null-')):
            runs.append(p)
    for p in sorted((root / 'medchem-rl/output').iterdir()):
        if (p.is_dir() and p.name.startswith(OUTPUT_PREFIXES)
                and not any(x in p.name for x in EXCLUDED_OUTPUT_PARTS)):
            runs.append(p)
    for run in runs:
        candidates = set()
        for parent in [run, run / 'results']:
            if not parent.is_dir():
                continue
            candidates.update(p for p in parent.iterdir() if p.is_file() and
                              (p.name in TOP or p.suffix == '.csv'))
        # Finished analysis tables and figures; partial analyses stay out.
        for parent in [run / 'analysis', run / 'results/retrospective-significance-20261207']:
            if parent.is_dir():
                candidates.update(p for p in parent.iterdir() if p.is_file() and
                                  p.suffix in {'.json', '.csv', '.txt', '.png', '.svg'})
        # Collect small result records without walking model-call directories.
        patterns = [
            'results/evaluations/*/summary.json',
            'results/evaluations/*/sample-*/result.json',
            'results/paired-evaluation/*/batch-*/sample-*/result.json',
            'results/paired-evaluation/*/batch-*/summary.json',
            'episodes/*/result.json',
            'episodes/seed-*/*/*/result.private.json',
            'status/seed-*.json',
        ]
        for pattern in patterns:
            candidates.update(run.glob(pattern))
        yield run, sorted(candidates)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('workspace', type=Path)
    args = ap.parse_args()
    root = args.workspace.resolve()
    out = Path(__file__).resolve().parent
    if (out / 'manifest.json').exists():
        raise SystemExit('Snapshot already exists; use a separately versioned destination.')
    spec = importlib.util.spec_from_file_location('snapshot_screen', root / 'medchem-rl/tools/github_snapshot.py')
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    secrets = screen.known_secrets(root)
    rows, inventory, skipped = [], [], []
    for run, files in select(root):
        status = {}
        copied = 0
        for src in files:
            if src.is_symlink():
                raise ValueError(f'Symlink in evidence selection: {src}')
            data = src.read_bytes()
            if len(data) > 20 * 1024 * 1024:
                skipped.append({'source': str(src.relative_to(root)), 'reason': 'over compact file limit'})
                continue
            reason = screen.scan_stream(io.BytesIO(data), secrets)
            if reason:
                raise ValueError(f'Credential screening rejected {src.relative_to(root)}: {reason}')
            if src.suffix == '.json':
                value = json.loads(data)
                if isinstance(value, dict) and src.parent in {run, run / 'results'}:
                    fields = {k: value[k] for k in ['status', 'phase', 'completed', 'expected',
                              'terminal_episodes', 'expected_episodes', 'completed_pairs', 'total_pairs',
                              'completed_rollouts', 'total_rollouts'] if k in value}
                    if fields:
                        status[str(src.relative_to(run))] = fields
            rel = Path('evidence') / src.relative_to(root)
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            rows.append({'path': str(rel), 'source': str(src.relative_to(root)),
                         'bytes': len(data), 'sha256': digest(data)})
            copied += 1
        inventory.append({'run': str(run.relative_to(root)), 'files': copied,
                          'recorded_status': status,
                          'interpretation': 'Recorded snapshot only; status files can be stale. See the linked report and completion counts.'})
    write(out / 'inventory.json', inventory)
    write(out / 'manifest.json', {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Compact existing results and status evidence, not a full raw-trace backup or a live status check.',
        'new_model_calls': 0, 'new_training_jobs': 0,
        'files': rows, 'skipped': skipped,
        'excluded': ['credentials and authentication files', 'model weights and optimizer state',
                     'raw requests/responses, token arrays and traces', 'live Codex state',
                     'source trees and full environment graphs already published separately'],
    })
    print(json.dumps({'runs': len(inventory), 'files': len(rows),
                      'bytes': sum(r['bytes'] for r in rows), 'skipped': skipped}))


if __name__ == '__main__':
    main()
