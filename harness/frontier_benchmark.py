"""Reproducible paired Codex-only evaluation with transactional per-step artifacts."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import platform
import random
import sys
import threading
import time
import traceback
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from benchmark import save, digest
from frontier_codex import ARMS, call, check
from menu import MeasuredPool, MenuEpisode
from run import load_manifest
from frontier_protocol import BUDGET, ASSAY_COST, VERSION, StopEpisode, request_for, validate_response, decision_record

HERE = Path(__file__).resolve().parent
MEMORY = "Latest complete public observation only: all acquired structures/results, current menu, remaining budget. Prior unselected menus and rationales are not replayed."


def create_episode(row):
    pool = MeasuredPool.load(row["path"])
    if digest(row["path"]) != row["sha256"]:
        raise ValueError("Environment changed after panel freeze")
    return StopEpisode(MenuEpisode(pool, seed=row["seed"], start_id=row["start_id"], id_key=row["id_key"],
                       budget=BUDGET, menu_size=8, task_context=row["task_context"]))


def step_request(observation, model, effort):
    return request_for(observation, model, effort)


def run_episode(root, row, arm, model, effort):
    path = root / "runs" / arm / row["environment_id"]
    path.mkdir(parents=True, exist_ok=True)
    episode = create_episode(row)
    started = time.time()
    # Rebuild from immutable response/transition transactions. A saved response is
    # always reused; an interruption after inference cannot change the decision.
    while not episode.observation()["terminated"]:
        if (root / "PAUSE_REQUESTED").exists():
            return {"status": "paused", "environment": row["environment_id"], "arm": arm}
        obs = episode.observation()
        index = obs["query_count"]
        prefix = path / f"step-{index:03d}"
        req = step_request(obs, model, effort)
        request_path = Path(str(prefix) + ".request.json")
        if request_path.exists():
            if json.loads(request_path.read_text()) != req:
                raise ValueError("Saved prompt does not match replayed observation")
        else:
            save(request_path, req)
        rec = call(root / "runtime", req, prefix)
        action = validate_response(rec["response"], obs)
        decision = decision_record(rec['response'],obs)['rationale']
        transition = episode.step(action)
        record = {"decision_index": index, "query_count_before": index,
                  "query_count_after": transition["observation"]["query_count"], "observation": obs, "action": action,
                  "rationale": decision, "transition": transition,
                  "response_sha256": digest(Path(str(prefix) + ".response.json"))}
        transition_path = Path(str(prefix) + ".transition.json")
        if transition_path.exists():
            if json.loads(transition_path.read_text()) != record:
                raise ValueError("Saved transition differs from deterministic replay")
        else:
            save(transition_path, record)
        save(path / "state.private.json", {"episode": episode.state(), "status": "running", "updated_at_unix": time.time()})
    result = episode.evaluation()
    result.update(status="complete", arm=arm, model=model, effort=effort,
                  provenance_group=row["provenance_group"], environment=row["environment_id"])
    save(path / "evaluation.private.json", result)
    save(path / "state.private.json", {"episode": episode.state(), "status": "complete", "updated_at_unix": time.time()})
    save(path / "menus.private.json", episode._menu_history)
    return result


def config(root, manifest):
    dependencies = ["frontier_benchmark.py", "frontier_protocol.py", "frontier_codex.py", "frontier_report.py", "frontier_panel.py", "frontier_execute.py", "frontier_snapshot.py", "benchmark.py", "codex_client.py", "menu.py", "run.py", "context.py"]
    preflight=json.loads((root/'preflight/panel-and-reward-scan.json').read_text())
    if (preflight['manifest_sha256'] != digest(root/'manifest.private.json') or preflight['budget'] != BUDGET
        or preflight['selected_assay_cost'] != ASSAY_COST or preflight['code_sha256'] != digest(HERE/'frontier_panel.py')):
        raise ValueError('Requested panel/reward preflight is missing or stale')
    return {"protocol": VERSION, "manifest_sha256": digest(root / "manifest.private.json"),
        "arms": [dict(zip(("arm", "model", "effort"), a)) for a in ARMS],
        "environments": list(manifest["environments"]), "budget": BUDGET, "menu_size": 8,
        "voluntary_stop": True, "turn_cap": BUDGET, "unused_budget_reward": 0, "assay_cost": ASSAY_COST,
        "memory": MEMORY, "rationale": "One prospective sentence, <=60 words and <=600 characters, saved before feedback and not replayed; not an internal reasoning trace.",
        "primary_metric": "Mean final net reward: best exact pActivity improvement minus 0.01 per assay, at most 75 decisions with voluntary STOP, paired by provenance group.",
        "secondary_metrics": ["Raw best potency improvement", "Net reward and raw gain at query allowances 20, 50, and 75", "Mean terminal net reward across allowances 1..75", "Queries used", "Voluntary STOP rate", "Fraction reaching exact pool optimum", "Latency", "Token usage", "Failure rate"],
        "early_stop_scoring": "Carry terminal best potency AND paid cost unchanged after STOP; preserve actual measured trajectories. No phantom measurements, extra costs, or unused-budget bonus.",
        "baseline_replicates": {'random':20,'knn-sar':20,'immediate-stop':1}, "baseline_policies": ["random", "knn-sar", "immediate-stop"],
        "baseline_description": "Random and online 3-nearest-neighbor SAR both exhaust the assay budget; SAR uses Morgan radius-2/2048-bit Tanimoto, similarity^4 weights, exact acquired labels, random ties. Immediate STOP is a separate zero-reward baseline. Fixed-budget baselines do not optimize stopping.",
        "uncertainty": "10,000 paired bootstrap draws over the 100 provenance groups; one model trajectory per group/arm. Simultaneous 95% Bonferroni intervals across 15 model comparisons.",
        "reproducibility": "Data, prompts, settings, starts, ID keys, sampler and baseline seeds are fixed. Remote model sampling and mutable backend weights are not bitwise reproducible; no server snapshot ID is exposed.",
        "preflight_sha256":digest(root/'preflight/panel-and-reward-scan.json'),
        "runtime": check(root / "runtime"), "code_sha256": {n: digest(HERE / n) for n in dependencies},
        "python": platform.python_version(), "subscription_only": True}


def run(root, workers):
    # One controller owns this suite; never race duplicate calls in the same run.
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = load_manifest(root / "manifest.private.json")
        settings = config(root, manifest)
        cfg_path = root / "benchmark.json"
        if cfg_path.exists():
            if json.loads(cfg_path.read_text()) != settings:
                raise ValueError("Configuration or code changed; cannot resume frozen suite")
        else:
            save(cfg_path, settings)
        save(root / "runner.json", {"pid": os.getpid(), "workers": workers, "started_at_unix": time.time()})
        jobs = [(row, arm, model, effort) for row in manifest["environments"].values() for arm, model, effort in ARMS]
        # Interleave environments/models with a fixed order independent of outcomes.
        jobs.sort(key=lambda j: hashlib.sha256(f"run-order:20261106:{j[0]['environment_id']}:{j[1]}".encode()).hexdigest())
        results, errors = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_episode, root, *job): job for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                row, arm, model, effort = futures[future]
                try:
                    result = future.result()
                    if result["status"] == "complete":
                        results.append(result)
                    event = {"arm": arm, "environment": row["environment_id"], "status": result["status"], "completed": len(results)}
                except Exception as exc:
                    event = {"arm": arm, "environment": row["environment_id"], "status": "failed", "error": str(exc)}
                    errors.append(event)
                    (root / "runs" / arm / row["environment_id"] / "error.txt").write_text(traceback.format_exc())
                print(json.dumps(event), flush=True)
                save(root / "progress.json", {"expected": len(jobs), "completed": len(results), "errors": errors, "updated_at_unix": time.time()})
        save(root / "completion.json", {"expected": len(jobs), "completed": len(results), "errors": errors,
            "status": "complete" if not errors and len(results) == len(jobs) else "incomplete", "finished_at_unix": time.time()})
        if errors:
            raise RuntimeError(f"{len(errors)} episodes failed; retained for diagnosis, no replacement environments")


def choose_baseline(observation, policy, rng, fingerprints):
    candidates = observation["candidates"]
    if policy == "random":
        return rng.choice(candidates)["id"]
    observed = [n for n in observation["observed"] if n["measurement"].get("p_activity") is not None]
    predictions = []
    for candidate in candidates:
        similarities = [(DataStructs.TanimotoSimilarity(fingerprints[candidate["smiles"]], fingerprints[n["smiles"]]),
                         n["smiles"], n["measurement"]["p_activity"]) for n in observed]
        nearest = sorted(similarities, key=lambda x: (-x[0], x[1]))[:3]
        weights = [max(s, 1e-8)**4 for s, _, _ in nearest]
        predictions.append(sum(w*v for w, (_, _, v) in zip(weights, nearest))/sum(weights))
    best = max(predictions)
    return rng.choice([c for c, p in zip(candidates, predictions) if abs(p-best) < 1e-12])["id"]


def baseline_environment(root, row):
    root=Path(root)
    if (root/'PAUSE_REQUESTED').exists():
        return 'paused:'+row['environment_id']
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    path=root/'baselines'/(row['environment_id']+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix('.partial.json')
    provenance=dict(environment=row['environment_id'],manifest_sha256=digest(root/'manifest.private.json'),code_sha256=digest(__file__))
    existing=path if path.exists() else partial if partial.exists() else None
    records=[]
    if existing:
        saved=json.loads(existing.read_text())
        if any(saved.get(k)!=v for k,v in provenance.items()):
            raise ValueError('Baseline provenance changed')
        records=saved['records']
        if existing==path:
            return row['environment_id']
    template=create_episode(row)
    # Structures only are precomputed; predictions use acquired exact labels.
    fingerprints={n['smiles']:generator.GetFingerprint(Chem.MolFromSmiles(n['smiles'])) for n in template.pool.nodes.values()}
    completed={(r['policy'],r['replicate']) for r in records}
    for policy in ('random','knn-sar','immediate-stop'):
        for replicate in range(1 if policy=='immediate-stop' else 20):
            if (policy,replicate) in completed:
                continue
            episode=StopEpisode(MenuEpisode(template.pool,seed=row['seed'],start_id=row['start_id'],id_key=row['id_key'],
                                budget=BUDGET,menu_size=8,task_context=row['task_context']))
            seed=f"baseline:{row['environment_id']}:{policy}:{replicate}:20261106"
            rng=random.Random(seed);actions=[]
            while not episode.observation()['terminated']:
                if (root/'PAUSE_REQUESTED').exists():
                    return 'paused:'+row['environment_id']
                action='STOP' if policy=='immediate-stop' else choose_baseline(episode.observation(),policy,rng,fingerprints)
                actions.append(action);episode.step({'action':action})
            records.append(dict(policy=policy,replicate=replicate,policy_seed=seed,actions=actions,metrics=episode.evaluation()))
            save(partial,dict(**provenance,records=records))
    save(path,dict(**provenance,records=records))
    partial.unlink(missing_ok=True)
    return row['environment_id']


def baselines(root, workers=4):
    manifest=load_manifest(root/'manifest.private.json')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(baseline_environment,str(root),row) for row in manifest['environments'].values()]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            print(json.dumps(dict(baseline_environment=i,environment=future.result(),episodes=41)),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "baselines"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        raise ValueError("Use 1..24 workers")
    if args.command == "run":
        run(args.root.resolve(), args.workers)
    else:
        baselines(args.root.resolve(),args.workers)


if __name__ == "__main__":
    main()
