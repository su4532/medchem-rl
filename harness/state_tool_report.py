"""Read-only result and token-growth summaries for native-tool experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import mean, median
import time

from benchmark import save


def average(values):
    return mean(values) if values else None


def collect(root):
    config = json.loads((root / 'configuration.json').read_text())
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    records = []
    for mode in config['modes']:
        for repeat in range(1, config['repeats'] + 1):
            for model in config['models']:
                for eid in rows:
                    directory = root / 'episodes' / mode / f'repeat-{repeat}' / model.replace('/', '_') / eid
                    record = dict(mode=mode, repeat=repeat, model=model, environment=eid,
                        references=len(rows[eid]['all_references']), status='pending')
                    path = directory / 'evaluation.private.json'
                    if path.exists():
                        value = json.loads(path.read_text())
                        record.update(status=value['status'], metrics={k:value['metrics'].get(k) for k in (
                            'query_count','model_decisions','net_reward','improvement','reachable_simple_regret',
                            'initial_p_activity','best_p_activity','termination_reason')})
                    elif (directory / 'infrastructure-interruption.json').exists():
                        record['status'] = 'interrupted'
                    elif directory.exists():
                        record['status'] = 'running'
                    usage_path = directory / 'context-usage.json'
                    if usage_path.exists():
                        usage = json.loads(usage_path.read_text())['decisions']
                        inputs = [r['input_tokens'] for r in usage if r['input_tokens'] is not None]
                        if inputs:
                            record['tokens'] = dict(decisions=len(usage), first_input=inputs[0],
                                last_input=inputs[-1], peak_input=max(inputs), total_input=sum(inputs),
                                last_to_first=inputs[-1]/inputs[0] if inputs[0] else None,
                                total_cached_input=sum(r['cached_input_tokens'] or 0 for r in usage),
                                total_output=sum(r['output_tokens'] or 0 for r in usage),
                                total_reasoning_output=sum(r['reasoning_output_tokens'] or 0 for r in usage))
                            if record['status'] == 'complete' and len(usage) != record['metrics']['model_decisions']:
                                record['usage_warning'] = 'Usage-entry count differs from model-decision count'
                    records.append(record)
    modes = {}
    for mode in config['modes']:
        group = [r for r in records if r['mode'] == mode]
        completed = [r for r in group if r['status'] == 'complete']
        tokens = [r['tokens'] for r in completed if 'tokens' in r]
        modes[mode] = dict(counts=dict(Counter(r['status'] for r in group)),
            completed_mean={k:average([r['metrics'][k] for r in completed]) for k in (
                'net_reward','improvement','query_count','reachable_simple_regret')},
            completed_token_summary=dict(episodes=len(tokens),
                mean_first_input=average([t['first_input'] for t in tokens]),
                mean_final_input=average([t['last_input'] for t in tokens]),
                mean_peak_input=average([t['peak_input'] for t in tokens]),
                median_final_to_first=median([t['last_to_first'] for t in tokens]) if tokens else None,
                total_input=sum(t['total_input'] for t in tokens),
                total_reasoning_output=sum(t['total_reasoning_output'] for t in tokens)))
    by_key = {(r['model'],r['environment'],r['repeat'],r['mode']):r for r in records if r['status']=='complete'}
    pairs = []
    for model in config['models']:
        for eid in rows:
            for repeat in range(1,config['repeats']+1):
                a=by_key.get((model,eid,repeat,'continuous'))
                b=by_key.get((model,eid,repeat,'rationale_only'))
                if a and b:
                    pairs.append(dict(model=model,environment=eid,repeat=repeat,
                        continuous_minus_rationale_reward=a['metrics']['net_reward']-b['metrics']['net_reward'],
                        continuous_minus_rationale_assays=a['metrics']['query_count']-b['metrics']['query_count']))
    counts=dict(Counter(r['status'] for r in records))
    summary=dict(updated=datetime.now(timezone.utc).isoformat(),
        status='complete' if counts.get('complete')==len(records) else 'partial',
        expected_episodes=len(records), counts=counts, modes=modes,
        matched_pairs=dict(count=len(pairs),
            mean_reward_difference=average([p['continuous_minus_rationale_reward'] for p in pairs]),
            mean_assay_difference=average([p['continuous_minus_rationale_assays'] for p in pairs])),
        interpretation='Reward is exact pActivity improvement minus 0.01 per assay. Means exclude failures/interruption; counts are explicit. Token summaries cover completed episodes; unequal lengths affect final-context comparisons.',
        episodes=records,pairs=pairs)
    save(root/'comparison.json',summary)
    def fmt(value):
        return 'not available' if value is None else f'{value:,.3f}'
    lines=[f"Astra native-tool comparison: {summary['status']}",f"Updated: {summary['updated']}",
        f"Expected: {len(records)} episodes; counts: {json.dumps(counts)}",'']
    for mode,values in modes.items():
        lines += [mode, f"  Counts: {json.dumps(values['counts'])}",
            f"  Mean net reward (complete only): {fmt(values['completed_mean']['net_reward'])}",
            f"  Mean assays (complete only): {fmt(values['completed_mean']['query_count'])}",
            f"  Mean first/final input tokens: {fmt(values['completed_token_summary']['mean_first_input'])} / {fmt(values['completed_token_summary']['mean_final_input'])}",'']
    lines += [f"Matched completed pairs: {len(pairs)}",
        f"Mean continuous minus rationale-only reward: {fmt(summary['matched_pairs']['mean_reward_difference'])}",
        '',summary['interpretation']]
    (root/'comparison.txt').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    root=args.output.resolve()
    while True:
        summary=collect(root)
        if not args.watch or summary['status']=='complete':
            print(json.dumps(dict(status=summary['status'],counts=summary['counts'])),flush=True)
            return
        process=root/'process.json'
        if process.exists():
            try:
                os.kill(json.loads(process.read_text())['pid'],0)
            except ProcessLookupError:
                print(json.dumps(dict(status='runner_stopped',counts=summary['counts'])),flush=True)
                return
        time.sleep(30)


if __name__=='__main__':
    main()
