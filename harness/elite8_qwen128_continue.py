"""Finish unstarted Qwen rollouts; capped calls await a separate scoring choice."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from benchmark import digest, save
from gap95_run import immutable
import elite8_qwen128_run as run
from elite8_qwen128_limit import inspect_limit, adjudicate

ROOT = Path(__file__).resolve().parent / 'elite8-qwen128-20261126'


async def main():
    run.freeze(ROOT)
    lock = (ROOT / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert 'INFRASTRUCTURE HOLD' in (ROOT / 'controller.log').read_text()
    rows = json.loads((ROOT / 'manifest.private.json').read_text())['environments']
    plan_path = ROOT / 'continuation-plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        jobs, capped = [], []
        for rep in range(1, 9):
            for eid in rows:
                folder = ROOT / 'episodes/qwen-native' / f'repeat-{rep}' / eid
                if (folder / 'evaluation.private.json').exists():
                    continue
                if folder.exists():
                    _, evidence = inspect_limit(ROOT, folder)
                    capped.append(str(folder))
                    immutable(folder / 'output-limit-evidence.json', evidence)
                else:
                    jobs.append(dict(rep=rep, eid=eid))
        files = [Path(__file__).resolve(), Path(__file__).with_name('elite8_qwen128_limit.py').resolve()]
        plan = dict(jobs=jobs, initially_capped=capped, concurrency=4,
                    source_files={str(p): digest(p) for p in files},
                    inference_transport_changed=False, capped_calls_resampled=False)
        immutable(plan_path, plan)
    assert all(digest(p) == h for p, h in plan['source_files'].items())
    for p, h in plan['source_files'].items():
        dest = ROOT / 'continuation-source' / Path(p).name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copy2(p, dest)
        assert digest(dest) == h
    pending = set(plan['initially_capped'])
    queue, hold = asyncio.Queue(), asyncio.Event()
    for job in plan['jobs']:
        queue.put_nowait(job)

    def resolve_approved_caps():
        if not (ROOT / 'output-limit-policy-approved.json').exists():
            return
        for name in sorted(pending):
            folder = Path(name)
            if not (folder / 'evaluation.private.json').exists():
                adjudicate(ROOT, folder)
                print('ADJUDICATED OUTPUT LIMIT', name, flush=True)

    async def worker():
        while not queue.empty() and not hold.is_set():
            job = queue.get_nowait()
            folder = ROOT / 'episodes/qwen-native' / f"repeat-{job['rep']}" / job['eid']
            if (folder / 'evaluation.private.json').exists():
                continue
            try:
                result = await run.base.episode(ROOT, rows[job['eid']], run.ARM, job['rep'])
                print(json.dumps(dict(repeat=job['rep'], target=rows[job['eid']]['target'],
                                      passed=result['pass'], assays=result['metrics']['additional_assays'])), flush=True)
            except Exception as error:
                try:
                    _, evidence = inspect_limit(ROOT, folder)
                except Exception:
                    hold.set()
                    save(folder / 'continuation-interruption.json',
                         dict(type=type(error).__name__, message=str(error), time=time.time()))
                    print('CONTINUATION HOLD', type(error).__name__, str(error), flush=True)
                else:
                    pending.add(str(folder))
                    immutable(folder / 'output-limit-evidence.json', evidence)
                    print('OUTPUT LIMIT AWAITS SCORING', str(folder), flush=True)
            resolve_approved_caps()
            run.report(ROOT)

    save(ROOT / 'continuation-controller.json', dict(pid=os.getpid(), started_at_unix=time.time()))
    resolve_approved_caps()
    await asyncio.gather(*(worker() for _ in range(4)))
    resolve_approved_caps()
    run.base.verify(run.COMPARISON)
    summary = run.report(ROOT)
    save(ROOT / 'continuation-finished.json', dict(held=hold.is_set(), queued=queue.qsize(),
        completed=summary['completed'], pending_caps=[p for p in sorted(pending)
        if not (Path(p) / 'evaluation.private.json').exists()], finished_at_unix=time.time()))


if __name__ == '__main__':
    asyncio.run(main())
