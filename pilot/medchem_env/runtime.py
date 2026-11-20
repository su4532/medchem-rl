"""A measured-compound acquisition environment; no predicted assay rewards.

Run directly or as ``python -m medchem_env.runtime``. Environment JSON is the
private assay lookup. Give policies only ``observation()`` or its JSON file.
The initial compound is free; budget counts additional unique compounds.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
PUBLIC_METADATA_KEYS = (
    "title", "target", "organism", "variant", "assay", "assay_description",
    "endpoint", "unit", "objective", "source_type", "chronology_status",
)
PUBLIC_EDIT_KEYS = (
    "type", "kind", "edit_class", "position", "removed_fragment", "added_fragment",
    "core_smiles", "attachment", "description", "core_heavy_atoms",
    "source_heavy_atoms", "target_heavy_atoms", "removed_heavy_atoms",
    "added_heavy_atoms", "fragment_a", "fragment_b", "core",
    "source_fragment", "target_fragment", "site", "witness_id",
    "core_fraction_source", "core_fraction_target", "stereo_center",
    "involves_hydrogen", "reconstruction_verified", "source_atom_index", "target_atom_index",
)
PUBLIC_WITNESS_KEYS = (
    "shared_core", "source_variable", "target_variable", "core_heavy_atoms",
    "source_variable_heavy_atoms", "target_variable_heavy_atoms",
)


class InvalidEnvironment(ValueError):
    pass


class InvalidAction(ValueError):
    pass


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidEnvironment(f"{name} must be a finite number")
    return float(value)


def _dump(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace atomically so interrupted file-based policy interaction is recoverable.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


class MeasuredPool:
    """Immutable lookup data plus validated undirected, structural edit edges.

    Required schema: environment_id, nodes[{id, smiles, measurement}],
    edges[{source, target, edit}], starts[node_id]. Exact measurements provide
    p_activity and relation '='. Censored measurements instead provide one or
    both p_activity_lower / p_activity_upper; their original relation and values
    are preserved. Only exact p_activity participates in the pilot reward.
    """

    def __init__(self, data: dict[str, Any]):
        self.data = copy.deepcopy(data)
        if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise InvalidEnvironment("Unsupported schema_version")
        if not isinstance(data.get("environment_id"), str) or not data["environment_id"]:
            raise InvalidEnvironment("environment_id must be a nonempty string")
        self.environment_id = data["environment_id"]
        self.fingerprint = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        self.nodes: dict[str, dict[str, Any]] = {}
        for raw in self.data.get("nodes", []):
            node_id = raw.get("id")
            if not isinstance(node_id, str) or not node_id or node_id in self.nodes:
                raise InvalidEnvironment(f"Missing or duplicate string node id: {node_id!r}")
            if not isinstance(raw.get("smiles"), str) or not raw["smiles"]:
                raise InvalidEnvironment(f"Node {node_id} has no SMILES")
            measurement = raw.get("measurement")
            if not isinstance(measurement, dict):
                raise InvalidEnvironment(f"Node {node_id} has no experimental measurement")
            value = measurement.get("p_activity")
            if value is not None:
                _finite(value, f"{node_id}.p_activity")
                if measurement.get("relation", "=") != "=":
                    raise InvalidEnvironment(f"Censored node {node_id} cannot have an exact p_activity")
            lower, upper = measurement.get("p_activity_lower"), measurement.get("p_activity_upper")
            for name, bound in (("lower", lower), ("upper", upper)):
                if bound is not None:
                    _finite(bound, f"{node_id}.p_activity_{name}")
            if lower is not None and upper is not None and lower > upper:
                raise InvalidEnvironment(f"Reversed p_activity interval for {node_id}")
            if value is not None and ((lower is not None and value < lower) or
                                      (upper is not None and value > upper)):
                raise InvalidEnvironment(f"Exact p_activity lies outside supplied bounds for {node_id}")
            if value is None and lower is None and upper is None:
                raise InvalidEnvironment(f"Node {node_id} lacks an exact value or censoring bound")
            self.nodes[node_id] = raw
        if not self.nodes:
            raise InvalidEnvironment("Empty node table")
        self.adjacency: dict[str, set[str]] = {node_id: set() for node_id in self.nodes}
        self.edges: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for edge in self.data.get("edges", []):
            source, target = edge.get("source"), edge.get("target")
            if source not in self.nodes or target not in self.nodes or source == target:
                raise InvalidEnvironment(f"Invalid edge endpoints: {source!r}, {target!r}")
            self.adjacency[source].add(target)
            self.adjacency[target].add(source)
            self.edges.setdefault(tuple(sorted((source, target))), []).append(edge)
        self.starts = self.data.get("starts", [])
        if not isinstance(self.starts, list) or not self.starts or len(set(self.starts)) != len(self.starts):
            raise InvalidEnvironment("starts must contain distinct, allowed seed node IDs")
        if any(start not in self.nodes for start in self.starts):
            raise InvalidEnvironment("A start is absent from the node table")

    @classmethod
    def load(cls, path: str | Path) -> "MeasuredPool":
        return cls(json.loads(Path(path).read_text()))

    def reachable(self, start: str) -> set[str]:
        visited, todo = {start}, [start]
        while todo:
            node_id = todo.pop()
            for neighbor in self.adjacency[node_id] - visited:
                visited.add(neighbor)
                todo.append(neighbor)
        return visited

    def public_node(self, node_id: str) -> dict[str, Any]:
        node = self.nodes[node_id]
        # Never forward arbitrary source/node/public dictionaries to the policy.
        return {"id": node_id, "smiles": node["smiles"], "pool_degree": len(self.adjacency[node_id])}

    def public_edge(self, source: str, target: str) -> list[dict[str, Any]]:
        result = []
        for edge in self.edges[tuple(sorted((source, target)))]:
            edit = edge.get("edit", {})
            safe = {key: copy.deepcopy(edit[key]) for key in PUBLIC_EDIT_KEYS if key in edit}
            if "witnesses" in edit:
                safe["witnesses"] = [
                    {key: copy.deepcopy(witness[key]) for key in PUBLIC_WITNESS_KEYS if key in witness}
                    for witness in edit["witnesses"]
                ]
            if edge["source"] != source:
                for left, right in (
                    ("removed_fragment", "added_fragment"), ("source_fragment", "target_fragment"),
                    ("source_heavy_atoms", "target_heavy_atoms"), ("removed_heavy_atoms", "added_heavy_atoms"),
                    ("core_fraction_source", "core_fraction_target"), ("source_atom_index", "target_atom_index"),
                ):
                    left_value, right_value = safe.pop(left, None), safe.pop(right, None)
                    if right_value is not None:
                        safe[left] = right_value
                    if left_value is not None:
                        safe[right] = left_value
                for witness in safe.get("witnesses", []):
                    for left, right in (("source_variable", "target_variable"), ("source_variable_heavy_atoms", "target_variable_heavy_atoms")):
                        left_value, right_value = witness.pop(left, None), witness.pop(right, None)
                        if right_value is not None:
                            witness[left] = right_value
                        if left_value is not None:
                            witness[right] = left_value
            result.append({"source": source, "target": target, "edit": safe})
        return result


class Episode:
    def __init__(self, pool: MeasuredPool, budget: int = 40, seed: int = 0, start_id: str | None = None):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        self.pool = pool
        self.budget = budget
        self.seed = seed
        self.start_id = start_id if start_id is not None else random.Random(seed).choice(pool.starts)
        if self.start_id not in pool.starts:
            raise ValueError("start_id must be one of the environment's declared starts")
        self.selected_ids = [self.start_id]

    @property
    def query_count(self) -> int:
        return len(self.selected_ids) - 1

    @property
    def frontier(self) -> list[str]:
        seen = set(self.selected_ids)
        candidates = set().union(*(self.pool.adjacency[node_id] for node_id in seen))
        return sorted(candidates - seen)

    @property
    def termination_reason(self) -> str | None:
        if self.query_count >= self.budget:
            return "budget_exhausted"
        if not self.frontier:
            return "frontier_empty"
        return None

    @property
    def best_p_activity(self) -> float | None:
        values = [self.pool.nodes[node_id]["measurement"].get("p_activity") for node_id in self.selected_ids]
        exact = [float(value) for value in values if value is not None]
        return max(exact) if exact else None

    def observation(self) -> dict[str, Any]:
        observed = []
        for node_id in self.selected_ids:
            item = self.pool.public_node(node_id)
            item["measurement"] = copy.deepcopy(self.pool.nodes[node_id]["measurement"])
            observed.append(item)
        available = []
        if self.termination_reason is None:
            for node_id in self.frontier:
                item = self.pool.public_node(node_id)
                item["edits_from_observed"] = [
                    witness
                    for source in sorted(self.pool.adjacency[node_id] & set(self.selected_ids))
                    for witness in self.pool.public_edge(source, node_id)
                ]
                available.append(item)
        metadata = self.pool.data.get("metadata", {})
        return {
            "schema_version": SCHEMA_VERSION,
            "environment_id": self.pool.environment_id,
            "metadata": {key: copy.deepcopy(metadata[key]) for key in PUBLIC_METADATA_KEYS if key in metadata},
            "seed": self.seed, "start_id": self.start_id,
            "budget": self.budget, "query_count": self.query_count,
            "remaining_budget": self.budget - self.query_count,
            "best_p_activity": self.best_p_activity,
            "reward_definition": "Increase in best observed exact pActivity; censored values are preserved but not imputed or rewarded.",
            "observed": observed, "available_actions": available,
            "terminated": self.termination_reason is not None,
            "termination_reason": self.termination_reason,
        }

    def step(self, action: str) -> dict[str, Any]:
        # Validate everything before mutation. Invalid and repeated actions consume no budget.
        if self.termination_reason is not None:
            raise InvalidAction(f"Episode is terminated: {self.termination_reason}")
        if action not in self.pool.nodes:
            raise InvalidAction(f"Unknown compound: {action!r}")
        if action in self.selected_ids:
            raise InvalidAction(f"Compound already observed: {action}")
        if action not in self.frontier:
            raise InvalidAction(f"Compound is not in the current frontier: {action}")
        before = self.best_p_activity
        self.selected_ids.append(action)
        after = self.best_p_activity
        # If no exact initial observation existed, the first exact observation
        # establishes the baseline; no artificial gain is fabricated.
        reward = max(0.0, after - before) if before is not None and after is not None else 0.0
        return {"action": action, "reward": reward, "observation": self.observation()}

    def state(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION, "environment_id": self.pool.environment_id,
            "environment_sha256": self.pool.fingerprint, "budget": self.budget,
            "seed": self.seed, "start_id": self.start_id,
            "selected_ids": list(self.selected_ids),
        }

    @classmethod
    def restore(cls, pool: MeasuredPool, state: dict[str, Any]) -> "Episode":
        if state.get("environment_sha256") != pool.fingerprint or state.get("environment_id") != pool.environment_id:
            raise ValueError("Saved state does not match this environment")
        episode = cls(pool, state["budget"], state["seed"], state["start_id"])
        if not state.get("selected_ids") or state["selected_ids"][0] != episode.start_id:
            raise ValueError("Invalid saved initial observation")
        for action in state["selected_ids"][1:]:
            episode.step(action)
        return episode

    def evaluation(self) -> dict[str, Any]:
        """Private, post-episode metrics. Never send this output to an active policy."""
        reachable = self.pool.reachable(self.start_id)
        exact = {node_id: float(node["measurement"]["p_activity"])
                 for node_id, node in self.pool.nodes.items() if node["measurement"].get("p_activity") is not None}
        reachable_values = [value for node_id, value in exact.items() if node_id in reachable]
        unreachable_values = [value for node_id, value in exact.items() if node_id not in reachable]
        best = self.best_p_activity
        optimum = max(reachable_values) if reachable_values else None
        full_optimum = max(exact.values()) if exact else None
        initial = self.pool.nodes[self.start_id]["measurement"].get("p_activity")
        observed_values = [self.pool.nodes[node_id]["measurement"].get("p_activity") for node_id in self.selected_ids]
        running, curve = None, []
        for value in observed_values:
            if value is not None:
                running = max(running, value) if running is not None else float(value)
            curve.append(running)
        # Average improvement includes the seed point; no extrapolation after early termination.
        improvement_curve = [value - initial for value in curve if value is not None] if initial is not None else []
        first_optimum = next((i for i, value in enumerate(curve) if optimum is not None and value is not None and value >= optimum), None)
        return {
            "environment_id": self.pool.environment_id, "seed": self.seed, "start_id": self.start_id,
            "budget": self.budget, "query_count": self.query_count,
            "termination_reason": self.termination_reason,
            "initial_p_activity": initial, "best_p_activity": best,
            "improvement": best - initial if best is not None and initial is not None else None,
            "mean_improvement_over_observed_steps": sum(improvement_curve) / len(improvement_curve) if improvement_curve else None,
            "best_p_activity_curve": curve,
            "reachable_node_count": len(reachable), "full_pool_node_count": len(self.pool.nodes),
            "reachable_exact_count": len(reachable_values), "full_pool_exact_count": len(exact),
            "reachable_optimum_p_activity": optimum,
            "unreachable_optimum_p_activity": max(unreachable_values) if unreachable_values else None,
            "full_pool_optimum_p_activity": full_optimum,
            "reachable_simple_regret": optimum - best if optimum is not None and best is not None else None,
            "full_pool_simple_regret": full_optimum - best if full_optimum is not None and best is not None else None,
            "queries_to_reachable_optimum": first_optimum,
            "censored_node_count": len(self.pool.nodes) - len(exact),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("init", "observe", "step", "evaluate"):
        item = sub.add_parser(command)
        item.add_argument("--environment", required=True)
        item.add_argument("--state", required=True)
        item.add_argument("--output", help="Write observation/result/metrics JSON here; otherwise stdout")
        if command == "init":
            item.add_argument("--budget", type=int, default=40)
            item.add_argument("--seed", type=int, default=0)
            item.add_argument("--start")
        if command == "step":
            item.add_argument("--action", required=True, help="Candidate node ID from current observation")
            item.add_argument("--trajectory", help="Append successful transition to JSONL")
    args = parser.parse_args(argv)
    try:
        pool = MeasuredPool.load(args.environment)
        if args.command == "init":
            episode = Episode(pool, args.budget, args.seed, args.start)
            _dump(args.state, episode.state())
            result = episode.observation()
        else:
            episode = Episode.restore(pool, json.loads(Path(args.state).read_text()))
            if args.command == "step":
                before = episode.observation()
                result = episode.step(args.action)
                _dump(args.state, episode.state())
                if args.trajectory:
                    path = Path(args.trajectory)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a") as stream:
                        stream.write(json.dumps({"before": before, **result}, sort_keys=True, allow_nan=False) + "\n")
            elif args.command == "evaluate":
                result = episode.evaluation()
            else:
                result = episode.observation()
        if args.output:
            _dump(args.output, result)
        else:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (InvalidEnvironment, InvalidAction, ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
