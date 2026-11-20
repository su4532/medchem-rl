"""Run or summarize the full-panel Astra/Luna rationale-only benchmark."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

from benchmark import digest, save
from compact_tool_benchmark import check, immutable
from compact_tool_launch import launch
from compact_tool_verify import verify


def report(root):
    config = json.loads((root / 'configuration.json').read_text())
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    records = []
    for repeat in range(1, config['repeats'] + 1):
        for model in config['models']:
            for eid in rows:
                directory = root / 'episodes/rationale_only' / f'repeat-{repeat}' / model / eid
                record = dict(model=model, repeat=repeat, environment=eid, status='pending')
                path = directory / 'evaluation.private.json'
                if path.exists():
                    value = json.loads(path.read_text())
                    record.update(status=value['status'], metrics=value['metrics'])
                elif (directory / 'infrastructure-interruption.json').exists():
                    record['status'] = 'interrupted'
                elif directory.exists():
                    record['status'] = 'started'
                records.append(record)
    counts = dict(Counter(r['status'] for r in records))
    by_model = {}
    for model in config['models']:
        group = [r for r in records if r['model'] == model]
        complete = [r for r in group if r['status'] == 'complete']
        by_model[model] = dict(expected=len(group), counts=dict(Counter(r['status'] for r in group)),
            completed_mean_net_reward=mean(r['metrics']['net_reward'] for r in complete) if complete else None,
            completed_mean_assays=mean(r['metrics']['query_count'] for r in complete) if complete else None)
    finished = counts.get('complete', 0) + counts.get('protocol_failure', 0) == len(records)
    value = dict(updated=datetime.now(timezone.utc).isoformat(),
        status='complete' if counts.get('complete') == len(records) else 'finished_with_protocol_failures' if finished else 'partial',
        protocol=config['protocol'], mode='rationale_only', environments=len(rows),
        repeats=config['repeats'], expected_episodes=len(records), counts=counts, models=by_model,
        interpretation='Means cover completed episodes only. Failures and interruptions remain explicit; partial means are not a full-panel comparison.',
        episodes=records)
    save(root / 'summary.json', value)
    lines = [f"Astra/Luna 100-environment rationale-only benchmark: {value['status']}",
        f"{len(rows)} environments, {config['repeats']} repeats, {len(records)} scheduled episodes.",
        f"Counts: {json.dumps(counts)}", '']
    for model, stats in by_model.items():
        lines.append(f"{model}: {json.dumps(stats)}")
    lines.extend(['', value['interpretation']])
    (root / 'SUMMARY.txt').write_text('\n'.join(lines) + '\n')
    return {k: v for k, v in value.items() if k != 'episodes'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'report'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=8)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == 'run':
        check(root)
        immutable(root / 'driver.json', dict(path=str(Path(__file__).resolve()), sha256=digest(__file__)))
        try:
            asyncio.run(launch(root, args.concurrency))
            verification = verify(root)
            print(json.dumps({k: v for k, v in verification.items() if k != 'episodes'}), flush=True)
        finally:
            print(json.dumps(report(root)), flush=True)
    else:
        print(json.dumps(report(root)))
