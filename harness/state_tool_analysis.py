"""Post-run sensitivity analysis; never edits frozen episode evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import mean

from benchmark import digest, save
from state_tool_report import collect


def analyze(root):
    summary = collect(root)
    if summary['status'] != 'complete':
        raise ValueError('Sensitivity report requires all scheduled episodes to finish')
    rows = json.loads((root/'manifest.private.json').read_text())['environments']
    refusals = []
    for path in sorted(root.glob('episodes/*/repeat-*/*/*/decision-*/transition.private.json')):
        chosen = json.loads(path.read_text())['decision']
        if chosen['action'] == 'STOP' and re.search(r"\b(?:can[’']t|cannot)\s+assist\b", chosen['rationale'], re.I):
            mode, repeat, model, eid, step, _ = path.relative_to(root/'episodes').parts
            refusals.append(dict(mode=mode, repeat=repeat, model=model, environment=eid,
                decision=step, rationale=chosen['rationale'], evidence=str(path), sha256=digest(path)))
    excluded = {r['environment'] for r in refusals}
    sensitivity = {}
    for mode in summary['modes']:
        remaining = [r for r in summary['episodes'] if r['mode']==mode and r['environment'] not in excluded]
        sensitivity[mode] = dict(episodes=len(remaining), environments=len({r['environment'] for r in remaining}),
            mean_net_reward=mean(r['metrics']['net_reward'] for r in remaining))
    targets = []
    for eid, row in rows.items():
        values = {mode:mean(r['metrics']['net_reward'] for r in summary['episodes']
                           if r['mode']==mode and r['environment']==eid) for mode in summary['modes']}
        targets.append(dict(environment=eid,target=row['target_overlay']['adjudicated_target'],
            means=values,continuous_minus_rationale=values['continuous']-values['rationale_only']))
    report = dict(method='Post-hoc descriptive sensitivity: remove entire targets with an explicit cannot-assist STOP from both modes; do not selectively remove individual refusal episodes. Original primary results retain every episode.',
        detection='STOP rationales matching cannot assist or can’t/can\'t assist; the three matched rationales were manually reviewed.',
        configuration_sha256=digest(root/'configuration.json'),refusals=refusals,
        excluded_environments=sorted(excluded), sensitivity=sensitivity, targets=targets)
    save(root/'refusal-sensitivity.json',report)
    text = (root/'comparison.txt').read_text() + '\nPost-hoc refusal check\n'
    text += f'Explicit refusal STOPs: continuous {sum(r["mode"]=="continuous" for r in refusals)}, rationale-only {sum(r["mode"]=="rationale_only" for r in refusals)}. These are valid STOP calls, not infrastructure/protocol failures.\n'
    text += report['method'] + '\n'
    for mode, values in sensitivity.items():
        text += f'{mode}: {values["environments"]} remaining targets / {values["episodes"]} episodes; mean net reward {values["mean_net_reward"]:.6f}.\n'
    text += '\nPer-target means (continuous / rationale-only / difference)\n'
    for row in targets:
        text += f'{row["target"]}: {row["means"]["continuous"]:.6f} / {row["means"]["rationale_only"]:.6f} / {row["continuous_minus_rationale"]:+.6f}\n'
    verification = json.loads((root/'replay-verification.json').read_text())
    text += f'\nReplay verification: {verification["status"]}, {verification["completed_episodes_verified"]} episodes.\n'
    (root/'analysis.txt').write_text(text)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=analyze(args.output.resolve())
    print(json.dumps(dict(refusals=len(report['refusals']),sensitivity=report['sensitivity'])))
