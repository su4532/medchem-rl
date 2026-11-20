"""User-requested retry of usage-denied decisions, preserving every attempt."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import traceback

from benchmark import digest, save
from compact_tool_benchmark import check, immutable
from compact_tool_launch import launch
from compact_tool_verify import verify
from frontier100_rationale_run import report
from rationale_usage_recovery import require, load_lines, recovered_call
import state_tool_codex as codex
from state_tool_protocol import canonical


def review(step):
    """Accept only an explicitly denied turn with no generated model output."""
    require(not any((step / name).exists() for name in (
        'response.json', 'transition.private.json', 'protocol-failure.json', 'tool-requests.json')),
        'A captured or committed model action must not be retried')
    request = json.loads((step / 'request.json').read_text())
    thread = json.loads((step / 'thread.json').read_text())
    turn = json.loads((step / 'turn.json').read_text())
    events = load_lines(step / 'events.jsonl')
    records = load_lines(step / 'rollout.jsonl')
    require(digest(step / 'rollout.jsonl') == digest(thread['rollout_path']), 'SDK evidence changed')
    require(request['input'] == json.loads((step / 'input.json').read_text()), 'Saved input differs')
    require(request['effort'] == 'high' and request['tools'] == codex.tools(), 'Request protocol differs')
    require(turn['thread_id'] == thread['thread_id'], 'Turn/thread mismatch')
    errors = [e['params'] for e in events if e['method'] == 'error']
    completions = [e['params'] for e in events if e['method'] == 'turn/completed']
    require(len(errors) == len(completions) == 1, 'Expected one explicit denied turn')
    for value in errors + completions:
        require(value['threadId'] == thread['thread_id'], 'Event thread mismatch')
    require(errors[0]['turnId'] == turn['turn_id'] and not errors[0]['willRetry'], 'Unexpected error identity/retry')
    require(errors[0]['error']['codexErrorInfo'] == 'usageLimitExceeded', 'Not a usage denial')
    completed = completions[0]['turn']
    require(completed['id'] == turn['turn_id'] and completed['status'] == 'failed'
            and completed['error']['codexErrorInfo'] == 'usageLimitExceeded', 'Turn failure is not usage denial')
    contexts = [r['payload'] for r in records if r['type'] == 'turn_context']
    require(len(contexts) == 1 and contexts[0]['turn_id'] == turn['turn_id']
            and contexts[0]['model'] == request['model'] and contexts[0]['effort'] == 'high',
            'Saved model/effort mismatch')
    require(not any(r['type'] == 'token_usage_record' for r in records), 'Generation usage exists')
    items = [r['payload'] for r in records if r['type'] == 'response_item']
    require(all(r['type'] in ('message', 'additional_tools') for r in items)
            and all(r.get('role') in ('developer', 'user', 'system') for r in items),
            'Generated output exists; do not retry')
    users = [r for r in items if r.get('role') == 'user']
    require(len(users) == 1 and ''.join(p.get('text', '') for p in users[0]['content']) == canonical(request['input']),
            'Persisted model input differs')
    return dict(request=request, original_thread_id=thread['thread_id'], original_turn_id=turn['turn_id'],
        evidence={p.name: digest(p) for p in step.iterdir() if p.is_file()})


async def run(root, attempt):
    root = root.resolve()
    check(root)
    home = codex.require_isolation()
    prior = json.loads((root / 'launch.json').read_text())
    require(str(home) == prior['codex_home'], 'Use the original private state directory')
    require(attempt and all(c.isalnum() or c in '-_' for c in attempt), 'Invalid attempt label')
    amendment = root / 'recovery' / attempt
    require(not amendment.exists(), 'Use a new label; never overwrite a retry attempt')
    trial_successes = {}
    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = sorted(root.glob('episodes/*/repeat-*/*/*/infrastructure-interruption.json'))
        require(bool(failures) and (root / 'controller-hold.json').exists(), 'Expected held interrupted work')
        reviewed = []
        for failure in failures:
            steps = [p for p in failure.parent.glob('decision-*') if (p / 'started.json').exists()
                     and not (p / 'response.json').exists()]
            require(len(steps) == 1, 'Expected one unfinished decision per episode')
            reviewed.append((failure, steps[0], review(steps[0])))
        hold = json.loads((root / 'controller-hold.json').read_text())
        require(any(json.loads(f.read_text()) == hold for f, _, _ in reviewed), 'Hold not covered by review')
        amendment.mkdir(parents=True)
        shutil.copy2(__file__, amendment / Path(__file__).name)
        immutable(amendment / 'amendment.json', dict(
            authorization='User explicitly requested: try again',
            configuration_sha256=digest(root / 'configuration.json'), source_sha256=digest(__file__),
            original_codex_home=str(home), time=datetime.now(timezone.utc).isoformat(),
            policy='Retry only explicit usageLimitExceeded turns with no model output or usage. One access trial per model; successful trials become the original decision response and are never re-queried.',
            reviewed=[dict(episode=str(f.parent.relative_to(root)), decision=s.name, **{k:v for k,v in v.items() if k != 'request'})
                      for f,s,v in reviewed]))
        # Use actual pending decisions as the access check. Do not submit dummy inference.
        for model in config_models(root):
            found = next(((f,s,v) for f,s,v in reviewed if v['request']['model'] == model), None)
            if found is None:
                continue
            failure, step, evidence = found
            trial = amendment / 'trials' / model
            trial.mkdir(parents=True)
            immutable(trial / 'input.json', evidence['request']['input'])
            try:
                response = await recovered_call(root / 'runtime', trial, evidence['request']['input'], model)
            except Exception as exc:
                events = load_lines(trial / 'events.jsonl') if (trial / 'events.jsonl').exists() else []
                provider_errors = [e['params']['error'] for e in events if e['method'] == 'error']
                save(amendment / 'retry-status.json', dict(status='held', model=model,
                    error_type=type(exc).__name__, message=str(exc), provider_errors=provider_errors,
                    completed_trials=list(trial_successes), original_episodes_unchanged=True,
                    traceback=traceback.format_exc()))
                print(json.dumps(dict(event='retry_still_blocked', model=model, provider_errors=provider_errors,
                                      message=str(exc))), flush=True)
                return
            require(json.loads((trial / 'request.json').read_text()) == evidence['request'], 'Retry request differs')
            trial_successes[model] = (step, trial)
            print(json.dumps(dict(event='retry_decision_captured', model=model, decision=str(step))), flush=True)
        # Every original failed attempt is retained byte-for-byte before a retry.
        for failure, step, evidence in reviewed:
            archived = amendment / 'original-attempts' / step.relative_to(root)
            archived.parent.mkdir(parents=True, exist_ok=True)
            step.rename(archived)
            for name, sha in evidence['evidence'].items():
                require(digest(archived / name) == sha, 'Archive verification failed')
            success = trial_successes.get(evidence['request']['model'])
            if success and success[0] == step:
                shutil.copytree(success[1], step)
            else:
                step.mkdir()
                immutable(step / 'input.json', evidence['request']['input'])
            target = amendment / 'original-attempts' / failure.relative_to(root)
            failure.rename(target)
        (root / 'controller-hold.json').rename(amendment / 'controller-hold.json')
        for name in ['progress.json', 'process.json', 'summary.json', 'SUMMARY.txt']:
            if (root / name).exists(): shutil.copy2(root / name, amendment / name)
        save(amendment / 'retry-status.json', dict(status='resuming', usage_denied_decisions_reviewed=len(reviewed),
            captured_trial_decisions=len(trial_successes), original_attempts_preserved=True))
    codex.call = recovered_call
    try:
        await launch(root, prior['concurrency'])
        verification = verify(root)
        print(json.dumps({k:v for k,v in verification.items() if k != 'episodes'}), flush=True)
    finally:
        print(json.dumps(report(root)), flush=True)


def config_models(root):
    return json.loads((root / 'configuration.json').read_text())['models']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.attempt))
