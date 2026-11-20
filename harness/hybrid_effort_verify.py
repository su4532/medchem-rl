"""Replay completed native-tool episodes without making model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import save
from hybrid_effort_benchmark import check
from hybrid_effort_codex import cached_result, generation_batches
from hybrid_effort_protocol import CleanContextEpisode, decision, public_input, render_input


def verify(root):
    config = check(root)
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    reports = []
    for path in sorted(root.glob('episodes/*/repeat-*/*/*/evaluation.private.json')):
        expected = json.loads(path.read_text())
        if expected['status'] != 'complete':
            continue
        directory = path.parent
        mode, repeat, model, eid = directory.relative_to(root / 'episodes').parts
        row = rows[eid]
        ep = CleanContextEpisode(row)
        refs = row['all_references'] if config['references'] == 'all' else []
        history = []
        if mode == 'continuous':
            receipt = cached_result(directory / 'session')
            batches = generation_batches(directory / 'session/rollout.jsonl')
            assert all(len(batch) == 1 for batch in batches), directory
            assert len(batches) == len(receipt['accepted_calls']), directory
        steps = sorted(directory.glob('decision-*'))
        for index, step in enumerate(steps):
            assert step.name == f'decision-{index:03d}', step
            obs = ep.observation()
            expected_input = public_input(obs, refs, history, mode=mode)
            input_name = 'public-state.json' if mode == 'continuous' else 'input.json'
            assert json.loads((step / input_name).read_text()) == expected_input, step
            if mode == 'continuous':
                calls = [json.loads((step / 'tool-call.json').read_text())]
            else:
                assert (step / 'input.txt').read_text() == render_input(expected_input), step
                request = json.loads((step / 'request.json').read_text())
                assert request['input_text'] == render_input(expected_input), step
                assert request['model'] == model and request['effort'] == config['effort'], step
                contexts = [json.loads(line)['payload'] for line in (step / 'rollout.jsonl').read_text().splitlines() if json.loads(line)['type'] == 'turn_context']
                assert len(contexts) == 1 and contexts[0]['model'] == model and contexts[0]['effort'] == config['effort'], step
                response = cached_result(step)
                assert len(generation_batches(step / 'rollout.jsonl')) == 1, step
                calls = response['calls']
            parsed = decision(calls, obs)
            result = ep.step({'action': parsed['action']})
            recorded = json.loads((step / 'transition.private.json').read_text())
            assert recorded['decision'] == parsed and recorded['transition'] == result, step
            history.append(dict(decision=index+1,action=parsed['action'],rationale=parsed['rationale']))
        assert ep.observation()['terminated'], directory
        assert ep.evaluation() == expected['metrics'], directory
        usage = json.loads((directory / 'context-usage.json').read_text())['decisions']
        assert len(usage) == len(steps) == expected['metrics']['model_decisions'], directory
        assert all(v['input_tokens'] is not None for v in usage), directory
        reports.append(dict(episode=str(directory.relative_to(root)), decisions=len(steps),
            assays=expected['metrics']['query_count'], net_reward=expected['metrics']['net_reward']))
    report = dict(status='PASS', inference_calls=0, completed_episodes_verified=len(reports), episodes=reports)
    save(root / 'replay-verification.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = verify(args.output.resolve())
    print(json.dumps({k:v for k,v in report.items() if k != 'episodes'}))
