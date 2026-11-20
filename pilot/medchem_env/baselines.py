"""Blinded policies and paired-seed evaluation for measured-pool environments.

Policies receive only runtime observations. The evaluator alone accesses hidden
assay values for post-episode regret. Run with --help for the batch CLI.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

try:
    from .runtime import Episode, MeasuredPool, _dump
except ImportError:
    from runtime import Episode, MeasuredPool, _dump


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def choose(self, observation: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return self.rng.choice(observation["available_actions"])["id"], {"acquisition": "uniform_random"}


class DegreePolicy(RandomPolicy):
    """Full-pool degree is deliberate public topology leakage, with no assay labels."""
    name = "degree"

    def choose(self, observation: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        actions = observation["available_actions"]
        degree = max(item["pool_degree"] for item in actions)
        chosen = self.rng.choice([item for item in actions if item["pool_degree"] == degree])
        return chosen["id"], {"acquisition": "maximum_full_pool_degree", "degree": degree}


class MorganRFPolicy(RandomPolicy):
    name = "rf_ucb"

    def __init__(self, seed: int = 0, beta: float = 1.0, trees: int = 128):
        super().__init__(seed)
        import numpy as np
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        from sklearn.ensemble import RandomForestRegressor
        self.np, self.Chem, self.DataStructs = np, Chem, DataStructs
        self.RandomForestRegressor = RandomForestRegressor
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
        self.seed, self.beta, self.trees = seed, beta, trees
        self.cache: dict[str, Any] = {}

    def fingerprint(self, smiles: str):
        if smiles not in self.cache:
            molecule = self.Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"Invalid candidate SMILES: {smiles!r}")
            vector = self.np.zeros(2048, dtype=self.np.uint8)
            self.DataStructs.ConvertToNumpyArray(self.generator.GetFingerprint(molecule), vector)
            self.cache[smiles] = vector
        return self.cache[smiles]

    def choose(self, observation: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        observed = [item for item in observation["observed"] if item["measurement"].get("p_activity") is not None]
        if len(observed) < 2:
            action, _ = super().choose(observation)
            return action, {"acquisition": "random_warmup", "exact_training_samples": len(observed)}
        candidates = observation["available_actions"]
        x = self.np.stack([self.fingerprint(item["smiles"]) for item in observed])
        y = self.np.array([item["measurement"]["p_activity"] for item in observed])
        model = self.RandomForestRegressor(
            n_estimators=self.trees, max_features=1.0, min_samples_leaf=1,
            bootstrap=True, n_jobs=1, random_state=self.seed + observation["query_count"],
        )
        model.fit(x, y)
        candidate_x = self.np.stack([self.fingerprint(item["smiles"]) for item in candidates])
        predictions = self.np.stack([tree.predict(candidate_x) for tree in model.estimators_])
        mean, std = predictions.mean(axis=0), predictions.std(axis=0, ddof=0)
        acquisition = mean + self.beta * std
        best = float(acquisition.max())
        indices = self.np.flatnonzero(self.np.isclose(acquisition, best, rtol=0, atol=1e-12)).tolist()
        selected = self.rng.choice(indices)
        return candidates[selected]["id"], {
            "acquisition": "rf_mean_plus_beta_tree_std", "beta": self.beta,
            "predicted_mean": float(mean[selected]), "tree_std": float(std[selected]),
            "acquisition_value": float(acquisition[selected]), "exact_training_samples": len(observed),
            "uncertainty_note": "Tree disagreement is a heuristic, not a calibrated posterior.",
        }


def run_episode(pool: MeasuredPool, policy_name: str, seed: int, budget: int,
                start_id: str | None = None, beta: float = 1.0, trees: int = 128,
                trajectory_path: str | Path | None = None) -> dict[str, Any]:
    if policy_name == "random":
        policy = RandomPolicy(seed)
    elif policy_name == "degree":
        policy = DegreePolicy(seed)
    elif policy_name == "rf_ucb":
        policy = MorganRFPolicy(seed, beta, trees)
    else:
        raise ValueError(f"Unknown policy {policy_name!r}")
    episode = Episode(pool, budget, seed, start_id)
    stream = None
    if trajectory_path is not None:
        path = Path(trajectory_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("w")
    try:
        observation = episode.observation()
        if stream:
            stream.write(json.dumps({"event": "initial", "policy": policy_name, "observation": observation}, sort_keys=True) + "\n")
        while not observation["terminated"]:
            action, policy_info = policy.choose(observation)
            transition = episode.step(action)
            if stream:
                stream.write(json.dumps({"event": "step", "query": episode.query_count,
                                         "policy_info": policy_info, **transition}, sort_keys=True) + "\n")
            observation = transition["observation"]
    finally:
        if stream:
            stream.close()
    return {"policy": policy_name, **episode.evaluation()}


def aggregate_metrics(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in metrics:
        groups.setdefault((row["environment_id"], row["policy"], row["budget"]), []).append(row)
    summary = []
    for (environment_id, policy, budget), rows in sorted(groups.items()):
        result = {"environment_id": environment_id, "policy": policy, "budget": budget, "episodes": len(rows)}
        for field in ("query_count", "best_p_activity", "improvement", "mean_improvement_over_observed_steps", "reachable_simple_regret", "full_pool_simple_regret"):
            values = [row[field] for row in rows if row[field] is not None]
            result[field + "_mean"] = statistics.mean(values) if values else None
            result[field + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0 if values else None
        result["reachable_optimum_hit_fraction"] = sum(row["queries_to_reachable_optimum"] is not None for row in rows) / len(rows)
        summary.append(result)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", action="append", required=True, help="Repeat for multiple environment JSON files")
    parser.add_argument("--output", required=True)
    parser.add_argument("--policies", nargs="+", default=["random", "degree", "rf_ucb"], choices=["random", "degree", "rf_ucb"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--budgets", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--start", help="Fixed declared starting node (otherwise paired random choice from starts)")
    parser.add_argument("--rf-beta", type=float, default=1.0)
    parser.add_argument("--rf-trees", type=int, default=128)
    parser.add_argument("--no-trajectories", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.rf_beta) or args.rf_beta < 0 or args.rf_trees < 1:
        parser.error("RF beta must be finite/nonnegative and trees must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pools = [MeasuredPool.load(path) for path in args.environment]
    _dump(output / "configuration.json", {
        "environment_files": args.environment,
        "environments": [{"id": pool.environment_id, "sha256": pool.fingerprint} for pool in pools],
        "policies": args.policies, "seeds": args.seeds, "budgets": args.budgets, "start": args.start,
        "rf": {"fingerprint": "Morgan radius=2, 2048 bits, chirality=True", "n_estimators": args.rf_trees,
               "max_features": 1.0, "min_samples_leaf": 1, "bootstrap": True, "n_jobs": 1,
               "acquisition": "mean + beta * population_std(tree_predictions)", "beta": args.rf_beta,
               "warmup": "uniform random until 2 exact observations", "random_state": "seed + query_count"},
        "budget_semantics": "One free initial measured seed, then budget unique compound queries.",
        "degree_semantics": "Full-pool degree is deliberately visible to every policy; degree policy is a topology-leakage control.",
        "evaluation_semantics": "Hidden reachable/full-pool optima used only after episodes; censored labels excluded from exact optimum and reward.",
    })
    metrics = []
    with (output / "metrics.jsonl").open("w") as stream:
        for pool in pools:
            for budget in args.budgets:
                for seed in args.seeds:
                    for policy in args.policies:
                        filename = f"{pool.environment_id}__{policy}__budget{budget}__seed{seed}.jsonl"
                        trajectory = None if args.no_trajectories else output / "trajectories" / filename
                        result = run_episode(pool, policy, seed, budget, args.start, args.rf_beta, args.rf_trees, trajectory)
                        metrics.append(result)
                        stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
                        stream.flush()
                        print(json.dumps({key: result[key] for key in ("environment_id", "policy", "budget", "seed", "improvement", "reachable_simple_regret")}))
    summaries = aggregate_metrics(metrics)
    _dump(output / "summary.json", summaries)
    if summaries:
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
