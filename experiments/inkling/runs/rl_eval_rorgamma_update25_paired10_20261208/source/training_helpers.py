"""Single-environment RL overfit check. All labels remain evaluator-owned."""
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import statistics
import time

from environment import Episode, canonical, digest, save
from common import read
from credit import turn_advantages
from schedule import training_seeds, stopping_decision

ROOT = Path(__file__).resolve().parents[1]


class Meter:
    def __init__(self, path, config):
        self.path, self.config = path, config
        self.state = read(path) if path.exists() else dict(started_at=time.time(), sample_calls=0, completion_tokens=0, reserved_tokens=0)
        self.state['completion_tokens'] += self.state['reserved_tokens']
        self.state['reserved_tokens'] = 0
        save(path, self.state)

    def check(self):
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError('Insufficient local disk headroom')

    async def wait(self, operation):
        return await asyncio.wait_for(operation, timeout=self.config['operation_timeout_seconds'])

    def reserve(self, tokens):
        self.check()
        self.state['sample_calls'] += 1
        self.state['reserved_tokens'] += tokens
        save(self.path, self.state)

    def settle(self, reserved, used):
        self.state['reserved_tokens'] -= reserved
        self.state['completion_tokens'] += used
        save(self.path, self.state)


def summary(results):
    keys = ['elite_recall_percent', 'starting_elite_recall_percent', 'training_reward',
            'elite_training_reward', 'auxiliary_reward', 'pactivity_gain', 'elite_recovered', 'measurements']
    return dict(episodes=len(results), **{k: statistics.mean(r[k] for r in results) for k in keys},
                terminations={k: sum(r['termination'] == k for r in results) for k in sorted({r['termination'] for r in results})})


def paired(base, trained):
    if [r['seed'] for r in base] != [r['seed'] for r in trained]:
        raise ValueError('Unpaired evaluation seeds')
    import random
    rng = random.Random(61205)
    delta = [b['elite_recall_percent']-a['elite_recall_percent'] for a, b in zip(base, trained, strict=True)]
    draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return dict(mean_delta_pp=statistics.mean(delta), paired_seed_deltas_pp=delta,
                descriptive_paired_bootstrap_95_percent_interval_pp=[draws[249], draws[9749]],
                limitation='Same environment and fixed start used for training; seeds are rollout repetitions, not independent environments.')


async def main():
    from provider import Backend as TinkerBackend
    from integration import update as native_update

    class Backend(TinkerBackend):
        update = native_update

    c = read(ROOT/'configuration.json')
    for rel, expected in read(ROOT/'frozen-hashes.json').items():
        if digest(ROOT/rel) != expected:
            raise ValueError('Frozen file changed: '+rel)
    row, data = read(ROOT/'private/row.json'), read(ROOT/'private/environment.json')
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    lock = (out/'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'report.json').exists():
        print('Already complete', flush=True); lock.close(); return
    meter = Meter(out/'usage.json', c)
    backend = Backend(c, meter)
    progress = read(out/'progress.json') if (out/'progress.json').exists() else None
    history = read(out/'evaluation-history.json') if (out/'evaluation-history.json').exists() else []

    def commit(**updates):
        progress.update(updates, updated_at=time.time())
        save(out/'progress.json', progress)
        print(json.dumps({k: progress.get(k) for k in ['phase','completed_groups','updates','last_evaluation','updated_at']}), flush=True)

    async def evaluate(label, checkpoint, seeds):
        folder = out/'evaluations'/label
        save(out/'operation.json', dict(phase='evaluation', label=label, checkpoint=checkpoint, updated_at=time.time()))
        client = await backend.sampler_at(checkpoint)
        results, _ = await backend.batch(client, folder, seeds, checkpoint, row, data)
        value = summary(results)
        save(folder/'summary.json', value)
        return results, value

    async def evaluate_if_scheduled(base_summary):
        update=progress['updates']
        if update not in c['eval_checkpoints'] or progress.get('last_evaluated_update')==update:
            return
        results,score=await evaluate(f'update-{update:03d}',progress['checkpoint'],c['selection_seeds'])
        row=dict(update=update,checkpoint=progress['checkpoint'],seeds=[r['seed'] for r in results],
                 per_seed_recall_percent=[r['elite_recall_percent'] for r in results],
                 mean_recall_percent=score['elite_recall_percent'])
        history[:]=sorted([r for r in history if r['update']!=update]+[row],key=lambda r:r['update'])
        save(out/'evaluation-history.json',history)
        best=progress.get('best_trained')
        if best is None or row['mean_recall_percent'] > best['mean_recall_percent']:
            progress['best_trained']={k:row[k] for k in ['update','checkpoint','mean_recall_percent']}
        decision=stopping_decision(history,c,base_summary['elite_recall_percent'])
        save(out/'stopping-decision.json',decision)
        commit(phase='training',last_evaluation=score,last_evaluated_update=update,
               early_stop=decision['stop'],stop_reason=decision['reason'])

    def protected_checkpoints():
        keep={progress['checkpoint'],progress['initial_checkpoint']}
        if progress.get('best_trained'):
            keep.add(progress['best_trained']['checkpoint'])
        return keep

    async def delete_initial_optimizer_state():
        # The initial sampler stays available for paired base evaluation.
        if progress['checkpoint'] == progress['initial_checkpoint']:
            return
        import tinker
        for item in backend.owned:
            if item['path'] == progress['initial_checkpoint'] and not item['deleted']:
                await meter.wait(tinker.RestClient().delete_checkpoint_from_tinker_path(item['path']))
                item.update(deleted=True, deleted_at=time.time())
                save(backend.owned_path, backend.owned)

    ok = False
    try:
        info = await backend.connect(progress['checkpoint'] if progress else None)
        save(out/'provider-info.json', info)
        if progress is None:
            initial = await backend.save_state('initial')
            await backend.sampler()
            progress = dict(initial_checkpoint=initial, checkpoint=initial, completed_groups=0, updates=0, phase='baseline')
            commit()
        baseline, base_summary = await evaluate('base-selection', progress['initial_checkpoint'], c['selection_seeds'])
        commit(phase='training', baseline=base_summary)
        await evaluate_if_scheduled(base_summary)
        # After an uncertain optimizer/save, reconnect restored the last committed
        # weights AND optimizer; replay saved behavior samples and redo that update.
        for group in range(progress['completed_groups'], c['max_groups']):
            if progress['updates'] >= c['target_updates'] or progress.get('early_stop'):
                break
            folder = out/'training'/f'group-{group:03d}'
            save(out/'operation.json', dict(phase='sampling', group=group, updated_at=time.time()))
            seeds = training_seeds(c,group)
            client = await backend.sampler()
            results, episodes = await backend.batch(client, folder, seeds, progress['checkpoint'], row, data)
            advantages, audit = turn_advantages(results, episodes, gamma=1., assignment='reward_to_go', normalization='none')
            save(folder/'credit.json', audit)
            mixed = any(a != 0 for lane in advantages for a in lane)
            if mixed:
                save(out/'pending-update.json', dict(group=group, previous_checkpoint=progress['checkpoint']))
                await backend.update(episodes, advantages, folder)
                checkpoint = await backend.save_state(f'group-{group+1:03d}')
                progress.update(checkpoint=checkpoint, updates=progress['updates']+1)
            metric = dict(group=group+1, optimizer_step=mixed, checkpoint=progress['checkpoint'],
                          updates=progress['updates'], rewards=[r['training_reward'] for r in results], summary=summary(results))
            save(folder/'metrics.json', metric)
            commit(completed_groups=group+1)
            (out/'pending-update.json').unlink(missing_ok=True)
            await delete_initial_optimizer_state()
            await evaluate_if_scheduled(base_summary)
            await backend.prune(protected_checkpoints(),final=True)
        stop_reason=progress.get('stop_reason') or ('target_updates' if progress['updates']>=c['target_updates'] else 'group_cap_before_target')
        selected=progress.get('best_trained',dict(update=progress['updates'],checkpoint=progress['checkpoint'],mean_recall_percent=None))
        commit(phase='fresh-seed-confirmation',stop_reason=stop_reason,selected_trained=selected)
        base, bs = await evaluate('base-confirmation', progress['initial_checkpoint'], c['confirmation_seeds'])
        trained, ts = await evaluate('trained-confirmation', selected['checkpoint'], c['confirmation_seeds'])
        comparison = paired(base, trained)
        report = dict(status='complete' if stop_reason!='group_cap_before_target' else stop_reason,
                      environment_id=row['environment_id'], target=row['target'],
                      pool_compounds=len(data['nodes']), elite_count=Episode(row,data).score()['elite_count'],
                      measurement_allowance=row['total_budget'], additional_assays=row['total_budget']-1,
                      baseline=bs, trained=ts, comparison=comparison, progress=progress,
                      selected_trained_checkpoint=selected,final_training_checkpoint=progress['checkpoint'],
                      stop_reason=stop_reason,evaluation_history=history,
                      passes_predeclared_sanity_check=ts['elite_recall_percent'] >= c['success_threshold_mean_recall'] and comparison['mean_delta_pp'] >= c['success_threshold_gain_pp'],
                      usage=meter.state, scope=c['experiment'])
        save(out/'report.json', report)
        commit(phase='complete')
        await backend.prune(protected_checkpoints(),final=True)
        ok = True
    except BaseException as exc:
        save(out/'interruption.json', dict(type=type(exc).__name__, reason=str(exc), updated_at=time.time()))
        raise
    finally:
        try:
            await backend.close(ok)
        finally:
            lock.close()


if __name__ == '__main__':
    asyncio.run(main())
