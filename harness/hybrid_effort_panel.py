"""Matched 100-environment, four-condition, triplicate hybrid benchmark."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from benchmark import digest, save
from hybrid_effort_benchmark import DEFAULT_MANIFEST, check, immutable, prepare
from hybrid_effort_codex import require_isolation
from hybrid_effort_launch import launch
from hybrid_effort_run import report as arm_report
from hybrid_effort_verify import verify

ARMS = [
    dict(name='astra-low', model='gpt-6-astra', effort='low'),
    dict(name='astra-medium', model='gpt-6-astra', effort='medium'),
    dict(name='astra-high', model='gpt-6-astra', effort='high'),
    dict(name='luna-high', model='gpt-6-luna', effort='high'),
]


def prepare_panel(root, audit):
    if root.exists():
        raise FileExistsError('Use a new panel directory')
    source = json.loads(DEFAULT_MANIFEST.read_text())
    assert len(source['environments']) == 100
    root.mkdir(parents=True)
    for arm in ARMS:
        prepare(root / arm['name'], DEFAULT_MANIFEST, models=[arm['model']],
                effort=arm['effort'], repeats=3, references='none',
                mode='rationale_only', audit=audit)
    immutable(root / 'configuration.json', dict(
        protocol='hybrid-four-effort-panel-v1', arms=ARMS,
        environments=100, repeats=3, episodes_per_arm=300, total_episodes=1200,
        references='none', mode='rationale_only', assay_cost=0.005,
        assay_budget=75, concurrency_per_arm=2, total_concurrency=8,
        manifest_sha256=digest(DEFAULT_MANIFEST), start_policy=source['start_policy'],
        arm_configuration_hashes={a['name']: digest(root/a['name']/'configuration.json') for a in ARMS},
        audit=dict(path=str(audit), sha256=digest(audit))))
    (root / 'PROTOCOL.txt').write_text(
        '100 environments x four model/effort conditions x three independent repeats = 1,200 episodes.\n'
        'Conditions: Astra low, Astra medium, Astra high, Luna high.\n'
        'Each arm has a distinct immutable configuration and output directory.\n'
        'Matched starts: fixed seeded sample from each environment\'s weakest decile among exact measurements strictly below 100 uM, including boundary ties.\n'
        'The same starts, numeric ID mapping, candidate order and 75-additional-assay budget apply to every arm and repeat.\n'
        'Hybrid v6 prompt wording and rendering; v7 adds explicitly pinned reasoning effort.\n'
        'No reference ligands. Rationale-only: fresh persistent isolated SDK thread for every decision; carry only current public state and all prior brief rationales.\n'
        'Assay cost 0.005. Native assay and stop tools. Full unmeasured neighbor frontier.\n'
        'Invalid actions terminate the episode as a protocol failure without an assay charge. No action repair or retry.\n'
        'Any infrastructure interruption holds unstarted work across all four arms; active calls retain evidence.\n'
        'Eight concurrent episodes: two per arm. Existing historical runs remain paused.\n')
    check_panel(root)
    print(json.dumps(dict(status='prepared_not_run', output=str(root), episodes=1200)))


def check_panel(root):
    panel = json.loads((root / 'configuration.json').read_text())
    if panel['arms'] != ARMS:
        raise RuntimeError('Panel conditions changed')
    for arm in ARMS:
        path = root / arm['name']
        if digest(path/'configuration.json') != panel['arm_configuration_hashes'][arm['name']]:
            raise RuntimeError('Arm configuration changed')
        config = check(path)
        assert config['models'] == [arm['model']] and config['effort'] == arm['effort']
        assert config['references'] == 'none' and config['modes'] == ['rationale_only']
        assert config['repeats'] == 3 and config['assay_cost_per_measurement'] == 0.005
        assert config['manifest_sha256'] == panel['manifest_sha256']
    return panel


def report(root):
    counts, arms = Counter(), {}
    for arm in ARMS:
        path = root / arm['name']
        summary = arm_report(path)
        counts.update(summary['counts'])
        progress_path = path / 'progress.json'
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        arms[arm['name']] = dict(model=arm['model'], effort=arm['effort'],
            counts=summary['counts'], results=summary['models'][arm['model']],
            running=progress.get('counts', {}).get('running', 0),
            queued=progress.get('queued', 300), held=progress.get('held', False))
    finished = counts.get('complete', 0) + counts.get('protocol_failure', 0)
    held = (root / 'controller-hold.json').exists()
    value = dict(updated=datetime.now(timezone.utc).isoformat(),
        status='held' if held else 'finished' if finished == 1200 else 'running' if (root/'launch.json').exists() else 'prepared_not_run',
        total_episodes=1200, finished_episodes=finished, counts=dict(counts), arms=arms)
    save(root / 'summary.json', value)
    return value


async def run_panel(root):
    check_panel(root)
    home = require_isolation()
    hold = root / 'controller-hold.json'
    if hold.exists():
        raise RuntimeError('Panel held for evidence review; no automatic retry')
    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable(root / 'launch.json', dict(driver=str(Path(__file__).resolve()),
            driver_sha256=digest(__file__), configuration_sha256=digest(root/'configuration.json'),
            codex_home=str(home), concurrency_per_arm=2, total_concurrency=8))

        async def run_arm(arm):
            try:
                await launch(root / arm['name'], concurrency=2, panel_hold=hold)
                verify(root / arm['name'])
            except Exception as exc:
                if not hold.exists():
                    save(hold, dict(arm=arm['name'], error_type=type(exc).__name__, message=str(exc)))
                raise

        tasks = [asyncio.create_task(run_arm(arm)) for arm in ARMS]
        pending = set(tasks)
        while pending:
            _, pending = await asyncio.wait(pending, timeout=30)
            report(root)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        final = report(root)
        print(json.dumps(dict(event='panel_finished', **final)), flush=True)
        if any(isinstance(result, BaseException) for result in results):
            raise RuntimeError('An arm interrupted; inspect the preserved hold and logs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'report'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == 'prepare':
        if args.audit is None:
            parser.error('prepare requires --audit')
        prepare_panel(root, args.audit.resolve())
    elif args.command == 'run':
        asyncio.run(run_panel(root))
    else:
        print(json.dumps(report(root)))
