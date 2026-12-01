"""Resume unchanged scientific settings after a documented Mac sleep interruption.

Only the operational deadline is extended, as recorded in recovery.json.
The original source/configuration, target update300, seeds, and rewards stay frozen.
"""
import asyncio
import fcntl
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
sys.path.insert(0, str(RUN / 'source'))
from fixed_budget import FixedBudget
from common import read, save
from run import CONFIG


def main():
    recovery = read(HERE / 'recovery.json')
    assert CONFIG['target_updates'] == recovery['target_updates'] == 300
    with (RUN / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = FixedBudget()
        assert runner.progress['updates'] >= recovery['resume_updates']
        runner.deadline = time.monotonic() + recovery['deadline_epoch'] - time.time()
        try:
            asyncio.run(runner.execute())
        except BaseException as exc:
            save(RUN / 'interruptions' / f'{time.time_ns()}.json', dict(
                type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
                operation='resume_after_sleep', recovery=str(HERE / 'recovery.json')))
            runner.state('interrupted', error_type=type(exc).__name__, error=str(exc))
            raise


if __name__ == '__main__':
    main()
