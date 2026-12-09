"""Advance each benchmark phase only after all of its recorded results are complete."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import launch
from panel import ARMS, OUT, SEEDS, plan, read, save
from run import DISK_HEADROOM, complete, key


def progress(state, **fields):
    save(OUT / "supervisor.private.json", dict(status=state, pid=os.getpid(), time=time.time(), **fields))


def liveness(pid):
    result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True, timeout=5)
    state = result.stdout.strip()
    return state[:1] if state and not state.startswith("Z") else ""


def latest_launch(seed, phase):
    for path in sorted((OUT / "launches").glob(f"seed-{seed}-*.json"), reverse=True):
        record = read(path)
        if record["seed"] == seed and record["phase"] == phase:
            return record["arms"]
    return []


def run_phase(seed, phase, ids, reclaim):
    expected = len(ids) * len(ARMS)
    while True:
        done = {arm: sum(complete(seed, arm, eid) for eid in ids) for arm in ARMS}
        arms = latest_launch(seed, phase)
        live = {arm["arm"]: state for arm in arms if (state := liveness(arm["pid"]))}
        fields = dict(seed=seed, phase=phase, expected=expected, complete_by_arm=done,
                      free_bytes=shutil.disk_usage(OUT).free)
        if sum(done.values()) == expected and not live:
            progress("phase_complete", **fields)
            return
        if live:
            progress("waiting_on_paused_worker" if "T" in live.values() else "running", workers=live, **fields)
            time.sleep(20)
            continue
        if not arms:
            reclaim()
            progress("launching", **fields)
            launch.launch(seed, ARMS)
            time.sleep(5)
            continue
        records = {}
        for arm in arms:
            path = OUT / "status" / f"seed-{seed}-{arm['arm']}.json"
            if path.is_file():
                records[arm["arm"]] = read(path)
        progress("interrupted", worker_status=records, **fields)
        raise RuntimeError(f"Seed {seed} {phase} stopped before all {expected} results were committed")


def run():
    from spill import reclaim_if_needed

    value = plan()
    phases = (("familiar", value["familiar_first"]), ("canonical", value["remaining_canonical"]))
    (OUT / "locks").mkdir(parents=True, exist_ok=True)
    with (OUT / "locks/supervisor").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed_seeds = []

        def reclaim():
            reclaim_if_needed(value, completed_seeds)
            if shutil.disk_usage(OUT).free < DISK_HEADROOM:
                raise RuntimeError("Free storage remains below the benchmark's 4 GiB limit")

        try:
            for seed in SEEDS:
                for phase, ids in phases:
                    run_phase(seed, phase, ids, reclaim)
                completed_seeds.append(seed)
        except (Exception, SystemExit) as error:
            status = OUT / "supervisor.private.json"
            if not status.is_file() or read(status)["status"] != "interrupted":
                progress("blocked", error=str(error), completed_seeds=completed_seeds)
            raise
        progress("complete", completed_seeds=completed_seeds, completed_rollouts=value["nominal_rollouts"],
                 free_bytes=shutil.disk_usage(OUT).free)


if __name__ == "__main__":
    run()
