"""Backfill an untouched suffix using the frozen, audited single-call transport.

The primary dispatcher skips already completed responses. If dispatchers ever
meet at an unfinished call, the original runner holds rather than duplicating it.
The suffix is processed in reverse order to keep the active sets apart.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

from openai_codex import AsyncCodex
import pose_contacts_llm as frozen
from pose_contacts_prepare import save


async def run(root, count=80, workers=16):
    rt = frozen.runtime(root)
    audit = json.loads((root/'audit/audit.json').read_text())
    assert audit['status'] == 'PASS'
    assert audit['source_sha256'] == hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()
    manifest = root/'backfill-dispatch.json'
    if manifest.exists():
        jobs = json.loads(manifest.read_text())['jobs']
    else:
        tasks = json.loads((root/'prompt-preparation.json').read_text())['prepared_tasks'][-count:]
        jobs = [(tid, n) for tid in reversed(tasks) for n in [0, 1, 10, 100]]
        assert all(not (root/'llm'/f'{tid}-n{n:03}').exists() for tid, n in jobs)
        save(manifest, dict(jobs=jobs, workers=workers, created_unix=time.time(),
                           transport_sha256=audit['source_sha256'], additional_conditions=0))
    done = []; errors = []; skipped = []; gate = asyncio.Semaphore(workers); halt = asyncio.Event()
    async with AsyncCodex(frozen.sdk.configuration(rt)) as client:
        async def one(tid, n):
            async with gate:
                if halt.is_set():
                    skipped.append((tid, n)); return
                try:
                    await frozen.one(root, client, tid, n)
                    done.append((tid, n))
                except Exception as exc:
                    errors.append(dict(task_id=tid, assay_count=n, error=repr(exc)))
                    halt.set()
                save(root/'backfill-progress.json', dict(scheduled=len(jobs), completed=len(done),
                    errors=errors, held=halt.is_set(), updated_unix=time.time()))
                print(f'{len(done)}/{len(jobs)} complete; {len(errors)} errors', flush=True)
        await asyncio.gather(*(one(*job) for job in jobs))
    save(root/'backfill-progress.json', dict(scheduled=len(jobs), completed=len(done),
        errors=errors, held=halt.is_set(), unstarted=len(skipped), updated_unix=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=80)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    asyncio.run(run(args.output.resolve(), args.count, args.workers))
