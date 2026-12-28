"""Two serial ROR-gamma training arms and fixed paired evaluation."""
import asyncio
import fcntl
import json
from pathlib import Path
import random
import shutil
import statistics
import time
from collections import Counter

import tinker

from common import observation, read
from credit import turn_advantages
from environment import Episode, digest, save
from integration import update as native_update
from provider import Backend, FREE_MODEL, advance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
C = read(ROOT / 'configuration.json')
PLAN = read(ROOT / 'plan.json')


class Meter:
    def __init__(self, path, call_limit):
        self.path = path
        self.call_limit = call_limit
        self.state = read(path) if path.exists() else {
            'started_at': time.time(), 'sample_calls': 0,
            'completion_tokens': 0, 'reserved_tokens': 0}
        self.state['completion_tokens'] += self.state['reserved_tokens']
        self.state['reserved_tokens'] = 0
        save(path, self.state)

    def check(self):
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError('Insufficient local disk headroom')

    async def wait(self, operation):
        return await asyncio.wait_for(operation, timeout=C['operation_timeout_seconds'])

    def reserve(self, tokens):
        self.check()
        if self.state['sample_calls'] >= self.call_limit:
            raise RuntimeError('Sampling call allowance exhausted')
        self.state['sample_calls'] += 1
        self.state['reserved_tokens'] += tokens
        save(self.path, self.state)

    def settle(self, reserved, used):
        self.state['reserved_tokens'] -= reserved
        self.state['completion_tokens'] += used
        save(self.path, self.state)


class NativeBackend(Backend):
    update = native_update


class SamplingBackend(Backend):
    async def connect(self, *args, **kwargs):
        raise RuntimeError('Evaluation only supports sampling')

    update = save_state = connect


def status(phase, **details):
    body = dict(phase=phase, updated_at=time.time(), **details)
    save(RESULTS / 'progress.json', body)
    print(json.dumps(body), flush=True)


def check_stop():
    if (ROOT / 'operations/STOP').exists():
        raise RuntimeError('Experiment stop requested')


def tier_at(arm, committed):
    remaining = committed
    for tier, updates in PLAN['stages'][arm]:
        if remaining < updates:
            return tier
        remaining -= updates
    raise ValueError('No stage after the final committed update')


def train_seeds(group):
    return [PLAN['train_seed_base'] + group * 100 + i for i in range(C['group_size'])]


def metrics(rows):
    return dict(
        rollouts=len(rows),
        mean_elite_recall_percent=statistics.mean(r['elite_recall_percent'] for r in rows),
        mean_new_assays=statistics.mean(r['measurements'] - 1 for r in rows),
        early_elite_rate=statistics.mean(early_hit(r) for r in rows),
        terminations=dict(Counter(r['termination'] for r in rows)),
    )


def early_hit(row):
    first = row['first_hit_measurement']
    return first is not None and first - 1 <= PLAN['first_hit_new_assay_cutoff']


async def train_arm(arm, initial_state, base_row, data, starts):
    folder = RESULTS / arm
    folder.mkdir(exist_ok=True)
    final = folder / 'final.json'
    if final.is_file():
        return read(final)

    progress_path = folder / 'progress.json'
    p = read(progress_path) if progress_path.exists() else None
    # A decision can take two correction retries before it ends the episode.
    limit = C['max_groups'] * C['group_size'] * base_row['additional_budget'] * 3 + 32
    meter = Meter(folder / 'usage.json', limit)
    backend = NativeBackend(dict(C, display_name=f"ROR-gamma 24 assays training: {arm}"), meter)
    ok = False
    try:
        status('connecting-trainer', arm=arm, updates=p['updates'] if p else 0)
        checkpoint = p['checkpoint'] if p else initial_state
        save(folder / 'provider-info.json', await backend.connect(checkpoint))
        if p is None:
            local_initial = await backend.save_state('initial')
            p = dict(updates=0, completed_groups=0, checkpoint=local_initial,
                     initial_checkpoint=local_initial, restored_from=initial_state)
            save(progress_path, p)
        while p['updates'] < C['target_updates']:
            check_stop()
            group = p['completed_groups']
            if group >= C['max_groups']:
                raise RuntimeError(f'{arm} used its group allowance before reaching 20 updates')
            tier = tier_at(arm, p['updates'])
            row = dict(base_row, start_id=starts[tier])
            group_dir = folder / 'training' / f'group-{group:03d}'
            group_dir.mkdir(parents=True, exist_ok=True)
            group_plan = dict(tier=tier, start_id=row['start_id'], seeds=train_seeds(group),
                              checkpoint=p['checkpoint'], preceding_updates=p['updates'])
            f = group_dir / 'group-plan.json'
            if f.exists():
                assert read(f) == group_plan
            else:
                save(f, group_plan)
            status('sampling', arm=arm, updates=p['updates'], group=group, tier=tier)
            client = await backend.sampler()
            rows, episodes = await backend.batch(client, group_dir, group_plan['seeds'],
                                                 p['checkpoint'], row, data)
            assert all(r['measured_node_ids'][0] == row['start_id'] for r in rows)
            advantages, audit = turn_advantages(rows, episodes, gamma=C['gamma'],
                assignment=C['credit_assignment'], normalization=C['advantage_normalization'])
            save(group_dir / 'credit.json', audit)
            mixed = any(a != 0. for lane in advantages for a in lane)
            if mixed:
                check_stop()
                status('backward', arm=arm, updates=p['updates'], group=group, tier=tier)
                await backend.update(episodes, advantages, group_dir)
                p['checkpoint'] = await backend.save_state(f'group-{group + 1:03d}')
                p['updates'] += 1
            p.update(completed_groups=group + 1, updated_at=time.time())
            save(group_dir / 'metrics.json', dict(tier=tier, optimizer_step=mixed,
                    group=group, updates=p['updates'], checkpoint=p['checkpoint'],
                    summary=metrics(rows)))
            save(progress_path, p)
            await backend.prune({p['initial_checkpoint'], p['checkpoint']}, final=True)
        status('publishing-final-sampler', arm=arm, updates=p['updates'])
        await backend.sampler_at(p['checkpoint'])
        result = dict(p, sampler=backend.sampler_paths[p['checkpoint']])
        # The competing training arm may only start after this client closes.
        ok = True
    finally:
        await backend.close(ok)
    save(final, result)
    return result


def replay(folder, seed, state, row, data):
    result = read(folder / 'result.json')
    assert result['seed'] == seed and result['behavior_version'] == state
    assert result['environment_id'] == row['environment_id'] and result['total_budget'] == row['total_budget']
    ep = Episode(row, data)
    feedback, rejected, rewards = [], 0, []
    files = sorted(folder.glob('turn-*.json'))
    assert len(files) == result['turns']
    for i, path in enumerate(files):
        record = read(path)
        assert record['turn'] == i and record['seed'] == seed and record['behavior_version'] == state
        assert record['observation'] == observation(ep, feedback, C['contract'])
        assert len(record['output_ids']) <= C['max_new_tokens']
        previous = dict(record)
        feedback, rejected = advance(ep, record, feedback, rejected, C['auxiliary_progress_weight'])
        assert record == previous
        if record['assay_committed']:
            rewards.append(record['immediate_reward'])
    score = ep.score()
    for name in ('elite_recovered', 'elite_recall_percent', 'first_hit_measurement',
                 'measurements', 'termination', 'measured_node_ids'):
        assert score[name] == result[name]
    assert ep.terminal and rewards == result['immediate_rewards']
    return result


def paired_bootstrap(delta):
    rng = random.Random(831249)
    draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(20000))
    return [draws[499], draws[19499]]


async def evaluate(finals, row, data):
    out = RESULTS / 'evaluation'
    size = PLAN['eval_batch_size']
    seeds = PLAN['eval_seeds']
    meter = Meter(out / 'usage.json', len(seeds) * 2 * row['additional_budget'] * 3 + 32)
    backend = SamplingBackend(C, meter)
    backend.service = tinker.ServiceClient(display_name='ROR-gamma 24 assay curriculum paired evaluation')
    rest = tinker.RestClient()
    ok = False
    all_results = {arm: [] for arm in PLAN['arms']}
    try:
        clients = {}
        for arm, final in finals.items():
            info = await meter.wait(rest.get_weights_info_by_tinker_path(final['sampler']))
            assert info.base_model == FREE_MODEL
            sampler = await meter.wait(backend.service.create_sampling_client(model_path=final['sampler']))
            clients[arm] = backend.limit(sampler)
        for i in range(0, len(seeds), size):
            block = i // size
            order = PLAN['arms'] if block % 2 == 0 else PLAN['arms'][::-1]
            for arm in order:
                check_stop()
                batch_seeds = seeds[i:i+size]
                folder = out / arm / f'batch-{block:02d}'
                state = finals[arm]['checkpoint']
                status('paired-evaluation', arm=arm, block=block, completed={k:len(v) for k,v in all_results.items()})
                await backend.batch(clients[arm], folder, batch_seeds, state, row, data)
                all_results[arm].extend(replay(folder / f'sample-{j:02d}', seed, state, row, data)
                                        for j, seed in enumerate(batch_seeds))
        ok = True
    finally:
        await backend.close(ok)
    a, b = all_results['curriculum'], all_results['fixed_start']
    assert [r['seed'] for r in a] == [r['seed'] for r in b] == seeds
    recall = [x['elite_recall_percent'] - y['elite_recall_percent'] for x,y in zip(a,b,strict=True)]
    early = [100 * (early_hit(x) - early_hit(y)) for x,y in zip(a,b,strict=True)]
    row_metrics = ('elite_recall_percent', 'elite_recovered', 'first_hit_measurement', 'measurements', 'termination')
    save(RESULTS / 'report.json', dict(
        status='complete', checkpoints=finals, paired_seeds=seeds,
        arm_metrics={arm:metrics(rows) for arm,rows in all_results.items()},
        final_recall_difference_pp=statistics.mean(recall),
        final_recall_descriptive_paired_interval_pp=paired_bootstrap(recall),
        early_hit_difference_pp=statistics.mean(early),
        early_hit_descriptive_paired_interval_pp=paired_bootstrap(early),
        per_seed=[dict(seed=s, curriculum={key:x[key] for key in row_metrics},
                             fixed_start={key:y[key] for key in row_metrics})
                  for s,x,y in zip(seeds,a,b,strict=True)],
        scope='Canonical start only. Both endpoints fixed at 20 optimizer updates. '
              'One training replicate per arm; the paired intervals quantify rollout uncertainty within this environment.'))
    status('complete', paired_seeds=len(seeds))


async def main():
    with (RESULTS / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RESULTS / 'report.json').is_file():
            return
        for file, expected in read(ROOT / 'frozen-hashes.json').items():
            assert digest(ROOT / file) == expected, file
        assert C['model'] == FREE_MODEL and C['target_updates'] == 20
        assert C['max_new_tokens'] == 8192 and PLAN['arms'] == ['curriculum', 'fixed_start']
        assert len(set(PLAN['eval_seeds'])) == len(PLAN['eval_seeds']) == 64
        r = read(ROOT / 'private/row.json')
        g = read(ROOT / 'private/environment.json')
        starts = read(ROOT / 'private/starts.json')
        assert r['start_id'] == starts['canonical'] and r['additional_budget'] == 24
        a = await train_arm('curriculum', None, r, g, starts)
        b = await train_arm('fixed_start', a['initial_checkpoint'], r, g, starts)
        assert a['updates'] == b['updates'] == 20 and b['restored_from'] == a['initial_checkpoint']
        await evaluate({'curriculum':a, 'fixed_start':b}, r, g)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except BaseException as error:
        save(RESULTS / 'interruption.json', dict(type=type(error).__name__, reason=str(error), updated_at=time.time()))
        raise
