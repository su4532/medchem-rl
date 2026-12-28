"""Add two fixed pairs to a selected ROR-gamma checkpoint evaluation."""
import asyncio
import fcntl
from pathlib import Path
import shutil
import time

import tinker

from common import observation, read
from environment import Episode, digest, save
from provider import Backend, FREE_MODEL, advance, render
from training_helpers import Meter, paired, summary


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
PLAN = read(ROOT / 'plan.json')
PARENT = Path(PLAN['parent_run']) / 'results'
CONFIG = read(ROOT / 'configuration.json')
EXTRA = PLAN['extra_seeds']
ORIGINAL = PLAN['original_seeds']
TARGET = PLAN['target_update']
LABEL = f'checkpoint{TARGET}'
BASELINE_SOURCE = Path(PLAN['baseline_extension_run']) / 'results'


class SamplingOnlyBackend(Backend):
    async def connect(self, *args, **kwargs):
        raise RuntimeError('This evaluation only creates sampling clients')

    update = save_state = connect


def status(phase, **details):
    save(RESULTS / 'progress.json', dict(phase=phase, paired_seeds=10,
         extra_seeds=EXTRA, training_clients_created=0, updated_at=time.time(), **details))


def extra_folders(label):
    return [RESULTS / 'extra' / label / f'seed-{seed}' for seed in EXTRA]


def validate_episode(folder, seed, state, row, data):
    path = folder / 'result.json'
    result = read(path)
    assert result['seed'] == seed and result['behavior_version'] == state
    assert result['environment_id'] == row['environment_id'] and result['total_budget'] == 29
    ep = Episode(row, data)
    feedback, rejected, measured_rewards = [], 0, []
    files = sorted(folder.glob('turn-*.json'))
    assert len(files) == result['turns']
    for index, turn in enumerate(files):
        record = read(turn)
        assert record['turn'] == index and record['seed'] == seed and record['behavior_version'] == state
        assert record['observation'] == observation(ep, feedback, CONFIG['contract'])
        previous = dict(record)
        feedback, rejected = advance(ep, record, feedback, rejected, CONFIG['auxiliary_progress_weight'])
        assert record == previous
        if record['assay_committed']:
            measured_rewards.append(record['immediate_reward'])
    score = ep.score()
    for key in ('measurements', 'termination', 'elite_recovered', 'elite_recall_percent', 'measured_node_ids'):
        assert score[key] == result[key]
    assert ep.terminal and result['immediate_rewards'] == measured_rewards
    return result, {'seed': seed, 'path': str(path.resolve()), 'sha256': digest(path),
                    'elite_recovered': result['elite_recovered'],
                    'elite_recall_percent': result['elite_recall_percent'],
                    'measurements': result['measurements'], 'termination': result['termination']}


def collect(label, original_dir, state, row, data, added=None):
    source = [original_dir / f'sample-{i:02d}' for i in range(len(ORIGINAL))]
    folders = source + (extra_folders(label) if added is None else added)
    results, provenance = zip(*(validate_episode(folder, seed, state, row, data)
        for folder, seed in zip(folders, ORIGINAL + EXTRA, strict=True)), strict=True)
    report = dict(label=label, policy_checkpoint=state, paired_seeds=ORIGINAL + EXTRA,
                  original_rollouts=8, added_rollouts=2, total_measurement_allowance=29,
                  elite_count=16, summary=summary(results), per_seed=list(provenance))
    save(RESULTS / f'{label}-10.json', report)
    return list(results), report


def snapshot_if_ready():
    progress = read(PARENT / 'progress.json')
    if progress['updates'] < PLAN['target_update']:
        return None
    # Count optimizer updates from committed receipts even if a mixed-free group
    # was skipped. Group folder number alone is not the policy update number.
    candidates = []
    for i in range(progress['completed_groups']):
        d = read(PARENT / 'training' / f'group-{i:03d}' / 'metrics.json')
        if d['optimizer_step'] and d['updates'] == PLAN['target_update']:
            candidates.append(d['checkpoint'])
    assert len(candidates) == 1
    state = candidates[0]
    sampler = read(PARENT / 'sampler-paths.json').get(state)
    if sampler:
        return state, sampler
    if progress['updates'] > PLAN['target_update']:
        raise RuntimeError(f'The update {TARGET} sampler was pruned before it could be captured')
    return None


async def require_free_storage(meter):
    usage = await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())
    assert usage.effective_rate_usd_per_gigabyte_month == 0
    assert sum(x.checkpoint_count for x in usage.data) < 95
    assert sum(x.size_bytes for x in usage.data) < 97_000_000_000


async def pin_checkpoint(rest, meter):
    receipt = RESULTS / f'{LABEL}-sampler.json'
    if receipt.exists():
        entry = read(receipt)
        return entry['checkpoint_state'], entry['copy']
    deadline = time.monotonic() + 10 * 60 * 60
    while time.monotonic() < deadline:
        if (ROOT / 'operations/STOP').exists():
            raise RuntimeError('Evaluation stop requested')
        snapshot = snapshot_if_ready()
        if snapshot:
            state, source = snapshot
            await require_free_storage(meter)
            session_id = state.split('://', 1)[1].split(':train:', 1)[0]
            query = tinker.types.SessionSearchRequest(session_id=session_id)
            page = await meter.wait(rest.search_sessions(query))
            project = next(s.project_id for s in page.sessions if s.session_id == session_id)
            request = RESULTS / 'copy-request.json'
            if request.exists():
                raise RuntimeError(f'Unresolved request to copy the update {TARGET} sampler')
            save(request, dict(source=source, project_id=project, submitted_at=time.time()))
            copied = await meter.wait(rest.copy_weights(source, project, ttl_seconds=PLAN['sampler_copy_ttl_seconds']))
            save(receipt, dict(checkpoint_state=state, source=source, copy=copied, copied_at=time.time(),
                               ttl_seconds=PLAN['sampler_copy_ttl_seconds']))
            return state, copied
        supervisor = read(PARENT / 'supervisor.json')
        if supervisor['status'] in ('needs_attention', 'stopped_by_request', 'complete'):
            raise RuntimeError(f'The parent run stopped before publishing the update {TARGET} sampler')
        await asyncio.sleep(10)
    raise RuntimeError(f'No update {TARGET} sampler appeared within ten hours')


async def sample_two(label, state, sampler, row, data, meter, rest):
    folders = extra_folders(label)
    if all((f / 'result.json').exists() for f in folders):
        return
    status(f'collecting-{label}-extras')
    info = await meter.wait(rest.get_weights_info_by_tinker_path(sampler))
    assert info.base_model == FREE_MODEL
    backend = SamplingOnlyBackend(CONFIG, meter)
    backend.semaphore = asyncio.Semaphore(PLAN['maximum_new_concurrent_rollouts'])
    backend.service = tinker.ServiceClient(display_name=f'ROR-gamma paired 10 eval: {label}')
    ok = False
    tasks = []
    try:
        client = backend.limit(await meter.wait(backend.service.create_sampling_client(model_path=sampler)))
        for folder, seed in zip(folders, EXTRA, strict=True):
            if not (folder / 'result.json').exists():
                tasks.append(asyncio.create_task(backend.episode(client, folder, seed, state, row, data)))
        await asyncio.gather(*tasks)
        ok = True
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await backend.close(ok)


async def obtain_baseline(row, data, meter, rest):
    prior = [BASELINE_SOURCE / 'extra/baseline' / f'seed-{seed}' for seed in EXTRA]
    local = extra_folders('baseline')
    status('waiting-for-already-running-baseline-extras')
    deadline = time.monotonic() + 45 * 60
    while time.monotonic() < deadline:
        if all((folder / 'result.json').is_file() for folder in prior):
            return prior
        supervisor = read(BASELINE_SOURCE / 'supervisor.json')
        if supervisor['pid'] is None and supervisor['status'] in ('needs_attention', 'stopped_by_request', 'complete'):
            # A stopped worker may have committed the first rollout or a prefix.
            # Carry those files forward without overwriting any newer resume work.
            for src, dst in zip(prior, local, strict=True):
                dst.mkdir(parents=True, exist_ok=True)
                for file in src.glob('*.json'):
                    if not (dst / file.name).exists():
                        shutil.copy2(file, dst / file.name)
            await sample_two('baseline', PLAN['baseline_state'], PLAN['baseline_sampler'], row, data, meter, rest)
            return local
        await asyncio.sleep(10)
    raise RuntimeError('The original baseline extension did not finish within 45 minutes')


async def main():
    if (RESULTS / 'report.json').is_file():
        return
    with (RESULTS / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path, expected in read(ROOT / 'frozen-hashes.json').items():
            assert digest(ROOT / path) == expected, path
        for path, expected in PLAN['parent_input_sha256'].items():
            assert digest(PARENT.parent / path) == expected, path
        assert CONFIG['model'] == FREE_MODEL and len(ORIGINAL) == 8 and len(EXTRA) == 2
        row, data = read(ROOT / 'private/row.json'), read(ROOT / 'private/environment.json')
        meter = Meter(RESULTS / 'usage.json', CONFIG)
        rest = tinker.RestClient()
        caps = await meter.wait(rest.get_server_capabilities())
        assert FREE_MODEL in str(caps)
        await require_free_storage(meter)
        # Check the actual renderer against an original decision before sampling.
        baseline_dir = PARENT / 'evaluations/base-selection'
        old = read(baseline_dir / 'sample-00/turn-000.json')
        renderer = SamplingOnlyBackend(CONFIG, meter).renderer
        obs = observation(Episode(row, data), [], CONFIG['contract'])
        messages, prompt, _ = render(renderer, obs, CONFIG)
        assert obs == old['observation'] and messages == old['messages'] and prompt.to_ints() == old['input_ids']
        added = await obtain_baseline(row, data, meter, rest)
        base_results, base = collect('baseline', baseline_dir, PLAN['baseline_state'], row, data, added=added)
        status(f'waiting-for-update-{TARGET}', baseline_rollouts=10)
        state, sampler = await pin_checkpoint(rest, meter)
        await sample_two(LABEL, state, sampler, row, data, meter, rest)
        original_dir = PARENT / 'evaluations' / f'update-{TARGET:03d}'
        status(f'waiting-for-eight-original-{LABEL}-rollouts', baseline_rollouts=10, extra_checkpoint_rollouts=2)
        deadline = time.monotonic() + 2 * 60 * 60
        while not (original_dir / 'summary.json').exists():
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Original checkpoint {TARGET} evaluation has not completed after two hours')
            await asyncio.sleep(10)
        trained_results, trained = collect(LABEL, original_dir, state, row, data)
        comparison = paired(base_results, trained_results)
        save(RESULTS / 'report.json', dict(status='complete', scope=PLAN['metrics_scope'], paired_seeds=10,
             baseline=base, comparison=comparison, fresh_added_pairs=2, **{LABEL: trained}))
        status('complete', baseline_rollouts=10, checkpoint_rollouts=10, checkpoint_update=TARGET)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except BaseException as error:
        save(RESULTS / 'interruption.json', dict(type=type(error).__name__, reason=str(error), updated_at=time.time()))
        raise
