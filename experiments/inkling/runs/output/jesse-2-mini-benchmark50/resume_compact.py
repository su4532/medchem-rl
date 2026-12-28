"""Resume the frozen suite evaluation with a guard for compressed evidence."""
import asyncio
import fcntl
import shutil
import time

import evaluate as benchmark

OUT = benchmark.OUT
MINIMUM_FREE_BYTES = 512 * 1024**2


if __name__ == "__main__":
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases, plan = benchmark.prepare()
        assert plan == benchmark.read(OUT/"preflight.json")
        if not (OUT/"report.json").exists():
            available = shutil.disk_usage(OUT).free
            if available < MINIMUM_FREE_BYTES:
                raise RuntimeError("Insufficient space to resume writing compressed evidence")
            receipt = dict(time=time.time(), old_minimum_free_bytes=benchmark.DISK_HEADROOM,
                           minimum_free_bytes=MINIMUM_FREE_BYTES, available_on_resume=available,
                           archived_calls=sum(1 for _ in OUT.glob("episodes/*/turns/*.json.gz")),
                           earlier_status=benchmark.read(OUT/"progress.json"))
            benchmark.save(OUT/f"storage-resume-{time.time_ns()}.json",receipt)
            benchmark.DISK_HEADROOM = MINIMUM_FREE_BYTES
            asyncio.run(benchmark.run(cases,plan))
