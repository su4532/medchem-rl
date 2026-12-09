"""Start one durable wave of an authorized seed, retaining launch receipts."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time

from panel import ARMS, OUT, RUN_ID, SEEDS, WORKSPACE, check_context_holds, plan, save, source_hashes
from run import DISK_HEADROOM, cohort, complete, input_audited, key


def preflight():
    value = plan()
    audited = {}
    for arm in ARMS:
        sources = source_hashes(arm)
        audited[arm] = sum(
            input_audited(arm, eid, item["input_sha256"], sources)
            for eid, item in value["inputs"].items()
        )
    free = shutil.disk_usage(OUT).free
    print(json.dumps({
        "run_id": RUN_ID, "canonical_environments": len(value["canonical_roster"]),
        "scheduled_environments_per_seed": len(value["canonical_included"]),
        "familiar_first": len(value["familiar_first"]), "nominal_rollouts": value["nominal_rollouts"],
        "assay_context_holds": len(value["assay_context_holds"]), "audited_by_arm": audited,
        "free_bytes": free, "disk_headroom_bytes": DISK_HEADROOM, "output_root": str(OUT),
    }, indent=2))


def launch(seed, arms):
    value = plan()
    check_context_holds(value)
    free = shutil.disk_usage(OUT).free
    if free < DISK_HEADROOM:
        raise SystemExit(f"Storage hold: {free / 1024**3:.2f} GiB free")
    phase, ids = cohort(value, seed)
    seconds = time.time_ns()
    wave = OUT / "launches" / f"seed-{seed}-{seconds}.json"
    data = dict(seed=seed, phase=phase, free_bytes_at_launch=free, arms=[])
    (OUT / "locks").mkdir(parents=True, exist_ok=True)
    with (OUT / "locks/launcher").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in arms:
            ready = [eid for eid in ids if not complete(seed, arm, eid)]
            if not ready:
                continue
            if any(p for eid in ready for p in key(seed, arm, eid).glob("turn-*/pending.json")
                   if not (p.parent / "receipt.json").is_file()):
                raise RuntimeError(f"{arm} has an unresolved request")
            sources = source_hashes(arm)
            for eid in ready:
                if not input_audited(arm, eid, value["inputs"][eid]["input_sha256"], sources):
                    raise RuntimeError(f"{arm} still requires an offline audit for {eid}")
            with (OUT / "locks" / arm).open("a") as arm_lock:
                fcntl.flock(arm_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in arms:
            if all(complete(seed, arm, eid) for eid in ids):
                continue
            python = WORKSPACE / (".venv-tinker/bin/python" if arm == "inkling" else "pilot/.venv/bin/python")
            runner = Path(__file__).with_name("run.py")
            command = [str(python), "-B", str(runner), arm, "run", "--seed", str(seed)]
            if arm != "inkling":
                state = OUT / "codex-state" / arm
                command = [
                    str(python), "-B", str(WORKSPACE / "harness/isolated_codex.py"), "--state-dir", str(state),
                    "--exclude-instructions", "--freeze-config", "--", *command,
                ]
            log = OUT / "logs" / f"seed-{seed}-{seconds}-{arm}.log"
            log.parent.mkdir(exist_ok=True)
            with log.open("ab") as handle:
                child = subprocess.Popen(["/usr/bin/caffeinate", "-is", *command], cwd=WORKSPACE,
                                         stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            data["arms"].append(dict(arm=arm, pid=child.pid, log=str(log)))
            save(wave, data)
    if not data["arms"]:
        raise SystemExit("No audited unfinished environments are ready")
    print(wave)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.seed is None:
        parser.error("Specify --seed for a launch or --preflight for an offline check")
    else:
        launch(args.seed, tuple(dict.fromkeys(args.arms)))
