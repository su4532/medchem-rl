"""Bounded episode scheduling around the hybrid effort v7 native-tool benchmark.

This does not change model calls, prompts, history, or retry behavior. Any new
infrastructure interruption holds unstarted work for inspection. Finished and
interrupted jobs are not automatically reissued on restart.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import traceback

from benchmark import digest, save
from hybrid_effort_benchmark import check, episode, immutable
from hybrid_effort_codex import require_isolation


def now():
    return datetime.now(timezone.utc).isoformat()


async def launch(root, concurrency=4, panel_hold=None):
    root = root.resolve()
    config = check(root)
    home = require_isolation()
    if not 1 <= concurrency <= 8:
        raise ValueError('Concurrency must be between 1 and 8')
    immutable(root / 'launch.json', dict(
        launcher=str(Path(__file__).resolve()), launcher_sha256=digest(Path(__file__)),
        configuration_sha256=digest(root / 'configuration.json'),
        codex_home=str(home), concurrency=concurrency,
        retry_policy='Never automatically reissue an interrupted episode or decision.'))
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    jobs = [(row, model, repeat, mode)
            for repeat in range(1, config['repeats'] + 1)
            for row in rows.values() for model in config['models'] for mode in config['modes']]
    queue = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    states = {}
    hold = root / 'controller-hold.json'
    def held():
        return hold.exists() or (panel_hold is not None and panel_hold.exists())

    def report():
        counts = {}
        for value in states.values():
            counts[value['status']] = counts.get(value['status'], 0) + 1
        save(root / 'progress.json', dict(updated=now(), pid=os.getpid(), total=len(jobs),
            concurrency=concurrency, counts=counts, queued=queue.qsize(),
            held=held(), episodes=states))

    async def worker():
        while not queue.empty() and not held():
            row, model, repeat, mode = queue.get_nowait()
            key = f"{mode}/repeat-{repeat}/{model.replace('/', '_')}/{row['environment_id']}"
            directory = root / 'episodes' / key
            completed = directory / 'evaluation.private.json'
            interrupted = directory / 'infrastructure-interruption.json'
            if completed.exists():
                value = json.loads(completed.read_text())
                states[key] = dict(status=value['status'], reused=True)
                report()
                continue
            if interrupted.exists():
                states[key] = dict(status='interrupted', reused=True)
                report()
                continue
            states[key] = dict(status='running', started=now())
            report()
            print(json.dumps(dict(event='started', episode=key, time=now())), flush=True)
            try:
                value = await episode(root, row, model, repeat, config, mode=mode)
            except Exception as exc:
                failure = dict(kind='infrastructure_interruption', error_type=type(exc).__name__,
                    message=str(exc), traceback=traceback.format_exc(), episode=key, time=now())
                directory.mkdir(parents=True, exist_ok=True)
                save(interrupted, failure)
                if not hold.exists():
                    save(hold, failure)
                if panel_hold is not None and not panel_hold.exists():
                    save(panel_hold, failure)
                states[key].update(status='interrupted', finished=now(), error=str(exc))
            else:
                states[key].update(status=value['status'], finished=now(),
                    assays=value['metrics']['query_count'], reward=value['metrics']['net_reward'])
            report()
            print(json.dumps(dict(event='finished', episode=key, **states[key])), flush=True)

    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(root / 'process.json', dict(pid=os.getpid(), started=now(), codex_home=str(home)))
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        report()
        print(json.dumps(dict(event='scheduler_finished', held=held(), remaining=queue.qsize(), time=now())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=4)
    args = parser.parse_args()
    asyncio.run(launch(args.output, args.concurrency))
