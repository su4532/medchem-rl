"""Finish the frozen 100-update evaluation using its original Policy.rollouts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'source'))
import torch
from common import canonical, read, replay, save
from worker import Policy

OP = ROOT / 'operations/eval100-recovery'
RESULTS = ROOT / 'results'
PREFIX = os.environ['RUN_S3_PREFIX']


def sync():
    subprocess.run(['aws', 's3', 'sync', str(RESULTS), PREFIX + '/results/',
                    '--only-show-errors'], check=True)


def cached_outputs(directory, items):
    outputs = []
    for lane, item in enumerate(items):
        folder = directory / f'lane-{lane:02d}'
        result = read(folder / 'result.json')
        turns = [read(p) for p in sorted(folder.glob('turn-*.json'))]
        assert result['item'] == item
        assert result['adapter'] == 'shaped-100' and result['contract'] == 'shaped'
        assert result['turns'] == len(turns)
        replay(item, result, turns, 'shaped')
        outputs.append(dict(result=result, trace=[dict(
            observation=t['observation'], response=t['text'],
            action=t.get('action'), error=t.get('error')) for t in turns]))
    return outputs


def main():
    RESULTS.mkdir(exist_ok=True)
    request = read(OP / 'request.json')
    training = read(ROOT / 'training/snapshots/updates-100/summary.json')
    assert request['op'] == 'finish_training' and len(request['items']) == 50
    assert training['additional_optimizer_updates'] == 100
    weights = ROOT / 'training/snapshots/updates-100/adapter/adapter_model.safetensors'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == training['final_adapter_file_sha256']
    assert hashlib.sha256((ROOT / 'original-adapter/adapter_model.safetensors').read_bytes()).hexdigest() == 'e4559bc12339fa2a44076680a6770b5172d9b15ebd5ac069716010378b38826a'
    for name, expected in read(ROOT / 'source-checksums.json').items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    policy = Policy(ROOT)
    save(RESULTS / 'probe.json', policy.probe(RESULTS / 'probe'))
    outputs = []
    stage = RESULTS / 'updates-100'
    stage.mkdir(exist_ok=True)
    for offset in range(0, 50, 8):
        items = request['items'][offset:offset + 8]
        folder = stage / f'batch-{offset:03d}'
        if offset == 0 and not folder.exists():
            shutil.copytree(OP / 'previous-results/batch-000', folder)
        if all((folder / f'lane-{i:02d}/result.json').exists() for i in range(len(items))):
            outputs.extend(cached_outputs(folder, items))
        else:
            if folder.exists():
                folder.rename(folder.with_name(folder.name + '-interrupted-' + str(time.time_ns())))
            timer = dict(line.split('=', 1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
            if int(timer['USEC']) / 1e6 - time.time() < 900:
                raise TimeoutError('Saving before the live instance shutdown deadline')
            batch = dict(op='rollout', items=items, adapter='shaped-100',
                         contract='shaped', strategy=request['strategy'])
            outputs.extend(policy.rollouts(batch, folder)['outputs'])
        progress = dict(completed_episodes=len(outputs), total_episodes=50,
                        hits=sum(o['result']['success'] for o in outputs),
                        training_updates=100, time=time.time(), complete=False)
        save(RESULTS / 'progress.json', progress)
        sync()
        print(canonical(progress), flush=True)
    assert [o['result']['item'] for o in outputs] == request['items']
    save(stage / 'summary.json', dict(target_updates=100, training=training, outputs=outputs))
    save(RESULTS / 'progress.json', dict(completed_episodes=50, total_episodes=50,
         hits=sum(o['result']['success'] for o in outputs), training_updates=100,
         time=time.time(), complete=True))
    sync()


if __name__ == '__main__':
    main()
