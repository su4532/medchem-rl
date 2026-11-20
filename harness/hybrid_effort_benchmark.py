"""Version 7: hybrid inputs with explicitly pinned reasoning effort."""
from __future__ import annotations

import argparse
import ast
import asyncio
import fcntl
from importlib.metadata import version as package_version
import json
from pathlib import Path
import shutil

from benchmark import digest, save
import hybrid_effort_codex as codex
import state_tool_qwen as qwen
from hybrid_effort_protocol import (VERSION, ASSAY_COST, REWARD_VERSION, CleanContextEpisode, InvalidToolCall, decision,
    MODES, canonical, fingerprint, public_input, qwen_request, render_input, strict_json)

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / 'decile-start-under100um-20261116/manifest.private.json'


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError('Saved evidence differs: ' + str(path))
    else:
        save(path, value)


def source_paths():
    pending = [Path(__file__), HERE / 'hybrid_effort_preflight.py',
               HERE / 'hybrid_effort_launch.py', HERE / 'hybrid_effort_verify.py',
               HERE / 'hybrid_effort_run.py', HERE / 'hybrid_effort_panel.py', HERE / 'tests/test_hybrid_effort_panel.py']
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([n.name for n in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                candidate = HERE / (name.split('.')[0] + '.py')
                if candidate.exists():
                    pending.append(candidate)
    # The runtime lives in pilot, not harness.
    visited.update((HERE.parent / 'pilot/medchem_env').glob('*.py'))
    return sorted(visited)


def prepare(root, manifest=DEFAULT_MANIFEST, provider='codex', models=None, repeats=3,
            references='none', base_url=None, max_tokens=8192, enable_thinking=True, mode='rationale_only', audit=None, effort='high'):
    root = root.resolve()
    if (root / 'configuration.json').exists():
        raise RuntimeError('Prepared protocol is immutable; choose a new run directory')
    if effort not in ('low', 'medium', 'high'):
        raise ValueError('Unsupported benchmark reasoning effort')
    if repeats < 1 or max_tokens < 1:
        raise ValueError('Repeat and token budgets must be positive')
    if provider == 'qwen' and not base_url:
        raise ValueError('Local Qwen runs need an explicit --base-url')
    models = models or (['gpt-6-astra', 'gpt-6-luna'] if provider == 'codex' else ['Qwen/Qwen3.6-35B-A3B'])
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest, root / 'manifest.private.json')
    codex.prepare_runtime(root / 'runtime')
    paths = source_paths()
    source_hashes = {str(p): digest(p) for p in paths}
    audit_evidence = None
    if audit is not None:
        report = json.loads(audit.read_text())
        if (report.get('status') != 'PASS' or report.get('source_files') != source_hashes
                or report.get('sdk_executable_sha256') != digest(codex.sdk.executable())):
            raise RuntimeError('Offline audit must pass against this exact implementation/runtime')
        if provider == 'codex' and any({'model': m, 'effort': effort} not in report.get('conditions', []) for m in models):
            raise RuntimeError('Model/effort condition was not covered by the wire audit')
        shutil.copy2(audit, root / 'wire-audit.json')
        audit_evidence = dict(path=str(audit.resolve()), sha256=digest(root / 'wire-audit.json'))
    source = root / 'source'
    source.mkdir(exist_ok=True)
    for path in paths:
        target = source / path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    config = dict(protocol=VERSION, status='prepared_not_run', provider=provider, models=models,
        modes=list(MODES) if mode == 'both' else [mode],
        effort=effort if provider == 'codex' else 'native', repeats=repeats, references=references,
        base_url=base_url, max_tokens=max_tokens, enable_thinking=enable_thinking,
        history=dict(rationale_only='Fresh state and all prior brief rationales; prior internal reasoning is excluded.',
                     continuous='One native conversation retaining reasoning, calls and results.'),
        invalid_action='Terminate as protocol failure with no assay charge; no application repair or retry.',
        comparison_note='Version 7 pins model reasoning effort separately for each arm; the hybrid prompt is unchanged from version 6. It renders v5 public data as prose instructions/context plus JSON state. The environment, reward, numeric IDs, action validation and history are unchanged. Compare with matched starts and reference settings. Historical runs remain frozen.',
        assay_cost_per_measurement=ASSAY_COST, reward_protocol=REWARD_VERSION,
        source_files=source_hashes, wire_audit=audit_evidence, sdk_version=package_version('openai-codex'),
        runtime_files={str(p): digest(p) for p in (root / 'runtime').glob('*') if p.is_file()},
        manifest_sha256=digest(root / 'manifest.private.json'), sdk_executable_sha256=digest(codex.sdk.executable()))
    config['compound_ids'] = dict(type='integer', scope='environment', assignment='environment-integer-permutation-v1',
        stable_across=['decisions', 'models', 'reference conditions', 'repeats'],
        assignment_inputs=['environment_id', 'id_key', 'existing opaque IDs'],
        maximum='Number of compounds in the environment; no 1000 cap')
    save(root / 'configuration.json', config)
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    save(root / 'numeric-id-maps.private.json', {eid: CleanContextEpisode(r).numeric_by_opaque for eid, r in rows.items()})
    row = next(iter(rows.values()))
    obs = CleanContextEpisode(row).observation()
    save(root / 'example-input.json', public_input(obs, row['all_references'] if references == 'all' else []))
    for history_mode in config['modes']:
        save(root / f'example-input-{history_mode}.json',
             public_input(obs, row['all_references'] if references == 'all' else [], mode=history_mode))
    (root / 'example-input.txt').write_text(render_input(public_input(obs, row['all_references'] if references == 'all' else [])))
    print(json.dumps(dict(status='prepared_not_run', environments=len(rows),
        episodes=len(rows)*len(models)*repeats*len(config['modes']), directory=str(root))))
    return config


def check(root):
    config = json.loads((root / 'configuration.json').read_text())
    if config['protocol'] != VERSION or digest(root / 'manifest.private.json') != config['manifest_sha256']:
        raise RuntimeError('Protocol or manifest changed')
    for group in ('source_files', 'runtime_files'):
        for path, sha in config[group].items():
            if digest(path) != sha:
                raise RuntimeError('Frozen code/runtime changed: ' + path)
    if config['provider'] == 'codex' and digest(codex.sdk.executable()) != config['sdk_executable_sha256']:
        raise RuntimeError('Codex runtime changed')
    if config['provider'] == 'codex':
        if not config.get('wire_audit') or digest(root / 'wire-audit.json') != config['wire_audit']['sha256']:
            raise RuntimeError('A matching offline SDK audit is required before inference')
        if package_version('openai-codex') != config['sdk_version']:
            raise RuntimeError('Codex SDK changed')
    return config


def usage_record(index, usage, *, provider):
    """Keep reported token counts; do not substitute characters or estimates."""
    usage = usage or {}
    if provider == 'codex':
        last = usage.get('last', {})
        return dict(decision=index, input_tokens=last.get('inputTokens'),
            cached_input_tokens=last.get('cachedInputTokens'), output_tokens=last.get('outputTokens'),
            reasoning_output_tokens=last.get('reasoningOutputTokens'),
            context_window=usage.get('modelContextWindow'))
    return dict(decision=index, input_tokens=usage.get('prompt_tokens'),
        cached_input_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
        output_tokens=usage.get('completion_tokens'),
        reasoning_output_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
        context_window=None)


async def episode(root, row, model, repeat, config, *, mode='rationale_only', policy=None):
    """Deterministic replay makes each recorded assay apply exactly once on resume."""
    directory = root / 'episodes' / mode / f'repeat-{repeat}' / model.replace('/', '_') / row['environment_id']
    directory.mkdir(parents=True, exist_ok=True)
    if mode == 'continuous' and config['provider'] == 'codex' and policy is None:
        return await continuous_episode(root, directory, row, model, repeat, config)
    ep = CleanContextEpisode(row)
    refs = row['all_references'] if config['references'] == 'all' else []
    index = 0
    rationales = []
    messages = None
    usage = []
    while not ep.observation()['terminated']:
        obs = ep.observation()
        public = public_input(obs, refs, rationales, mode=mode)
        step = directory / f'decision-{index:03d}'
        step.mkdir(exist_ok=True)
        immutable(step / 'input.json', public)
        prompt = render_input(public)
        prompt_path = step / 'input.txt'
        if prompt_path.exists() and prompt_path.read_text() != prompt:
            raise RuntimeError('Saved rendered input differs')
        if not prompt_path.exists():
            prompt_path.write_text(prompt)
        if (step / 'protocol-failure.json').exists():
            failure = json.loads((step / 'protocol-failure.json').read_text())
            result = dict(status='protocol_failure', failure=failure, metrics=ep.evaluation())
            immutable(directory / 'evaluation.private.json', result)
            return result
        # Transport response caching is read-only on resume. Unknown in-flight
        # outcomes are blocked for review instead of silently re-querying.
        try:
            if policy is not None:
                response_path = step / 'test-response.json'
                if response_path.exists():
                    response = json.loads(response_path.read_text())
                else:
                    response = await policy(public, step)
                    immutable(response_path, response)
            elif config['provider'] == 'codex':
                response = await codex.call(root / 'runtime', step, public, model, effort=config['effort'])
            else:
                request = qwen_request(obs, refs, model, prior_rationales=rationales, mode=mode, max_tokens=config['max_tokens'],
                                       enable_thinking=config['enable_thinking'])
                if mode == 'continuous':
                    if messages is None:
                        messages = request['messages']
                    request['messages'] = list(messages)
                response = await asyncio.to_thread(qwen.call, config['base_url'], request, step)
            chosen = decision(response['calls'], obs)
        except InvalidToolCall as exc:
            failure = dict(kind='invalid_model_action', message=str(exc), decision=index)
            immutable(step / 'protocol-failure.json', failure)
            result = dict(status='protocol_failure', failure=failure, metrics=ep.evaluation())
            immutable(directory / 'evaluation.private.json', result)
            return result
        transition = ep.step({'action': chosen['action']})
        immutable(step / 'transition.private.json', dict(input_sha256=fingerprint(public),
            response_sha256=fingerprint(response), decision=chosen, transition=transition))
        save(directory / 'state.private.json', ep.state())
        index += 1
        usage.append(usage_record(index, response.get('token_usage' if config['provider'] == 'codex' else 'usage'),
                                  provider=config['provider']))
        save(directory / 'context-usage.json', dict(mode=mode, decisions=usage))
        rationales.append(dict(decision=index, action=chosen['action'], rationale=chosen['rationale']))
        if messages is not None and not ep.observation()['terminated']:
            # Keep the full original assistant message, including reasoning_content
            # when returned by the local server. Do not synthesize thinking text.
            messages.append(response['assistant_message'])
            messages.append(dict(role='tool', tool_call_id=response['calls'][0]['call_id'],
                content=canonical(tool_observation(ep.observation(), refs, rationales))))
    result = dict(status='complete', model=model, repeat=repeat, metrics=ep.evaluation())
    immutable(directory / 'evaluation.private.json', result)
    return result


def tool_observation(obs, refs, rationales):
    if obs['terminated']:
        return dict(terminated=True, termination_reason=obs['termination_reason'],
                    best_activity=obs['best_p_activity'], assay_cost=obs['reward_state']['assay_cost_paid'])
    snapshot = public_input(obs, refs, rationales, mode='continuous')
    # The initial task remains in native history. Each current state supplies the joined assay history.
    return {key: value for key, value in snapshot.items() if key not in ('original_prompt', 'prior_rationales')}


async def continuous_episode(root, directory, row, model, repeat, config, overrides=None):
    ep = CleanContextEpisode(row)
    refs = row['all_references'] if config['references'] == 'all' else []
    initial = public_input(ep.observation(), refs, mode='continuous')
    rationales = []

    def on_call(call):
        index = len(rationales)
        obs = ep.observation()
        parsed = decision([call], obs)
        step = directory / f'decision-{index:03d}'
        step.mkdir(exist_ok=True)
        immutable(step / 'public-state.json', public_input(obs, refs, rationales, mode='continuous'))
        normalized = dict(call, arguments=strict_json(call['arguments']) if isinstance(call['arguments'], str) else call['arguments'])
        immutable(step / 'tool-call.json', normalized)
        transition = ep.step({'action': parsed['action']})
        immutable(step / 'transition.private.json', dict(decision=parsed, transition=transition))
        rationales.append(dict(decision=index+1, action=parsed['action'], rationale=parsed['rationale']))
        save(directory / 'state.private.json', ep.state())
        obs = ep.observation()
        return tool_observation(obs, refs, rationales), obs['terminated']

    session = directory / 'session'
    if (session / 'response.json').exists():
        receipt = codex.cached_result(session)
        for call in receipt['accepted_calls']:
            on_call(call)
    else:
        receipt = await codex.continuous(root / 'runtime', session, initial, model, on_call, overrides, effort=config.get('effort', 'high'))
    result = dict(status=receipt['status'], failure=receipt.get('failure'),
                  model=model, repeat=repeat, metrics=ep.evaluation())
    if result['status'] == 'complete' and not ep.observation()['terminated']:
        raise RuntimeError('Session completed without a terminal environment')
    immutable(directory / 'context-usage.json', dict(mode='continuous', decisions=[
        usage_record(i, value, provider='codex') for i, value in enumerate(receipt['token_usage'], 1)]))
    immutable(directory / 'evaluation.private.json', result)
    return result


async def run(root, limit=None):
    root = root.resolve()
    config = check(root)
    if config['provider'] == 'codex':
        codex.require_isolation()
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    jobs = [(r, m, n, mode) for n in range(1, config['repeats']+1) for r in rows.values()
            for m in config['models'] for mode in config['modes']]
    if limit is not None:
        if limit < 1:
            raise ValueError('Episode limit must be positive')
        jobs = jobs[:limit]
    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row, model, repeat, mode in jobs:
            result = await episode(root, row, model, repeat, config, mode=mode)
            print(json.dumps(dict(environment=row['environment_id'], model=model, repeat=repeat, mode=mode,
                status=result['status'], net_reward=result['metrics']['net_reward'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    prep.add_argument('--provider', choices=['codex', 'qwen'], default='codex')
    prep.add_argument('--model', action='append')
    prep.add_argument('--effort', choices=['low', 'medium', 'high'], default='high')
    prep.add_argument('--repeats', type=int, default=3)
    prep.add_argument('--references', choices=['all', 'none'], default='none')
    prep.add_argument('--base-url')
    prep.add_argument('--max-tokens', type=int, default=8192)
    prep.add_argument('--no-thinking', action='store_true')
    prep.add_argument('--mode', choices=['both', *MODES], default='rationale_only')
    prep.add_argument('--audit', type=Path, help='Passing offline wire audit for this exact implementation')
    launch = commands.add_parser('run')
    launch.add_argument('--output', type=Path, required=True)
    launch.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output, args.manifest, args.provider, args.model, args.repeats,
                args.references, args.base_url, args.max_tokens, not args.no_thinking, args.mode, args.audit, args.effort)
    else:
        asyncio.run(run(args.output, args.limit))


if __name__ == '__main__':
    main()
