"""Evaluator-owned assay worlds for the Figure 7 scrambling controls.

This module has no model or transport dependencies.  It transforms only the
private measurement records on potency-only environment dictionaries whose
nodes contain ``id``, ``smiles``, and ``measurement`` fields.  Graph structure,
structures, public context, and the supplied starting measurement are retained.

The runner adapter must use ``observation_data`` to reveal purchased records and
``evaluation_data`` only inside the evaluator.  In particular, never serialize
``evaluation_data`` into a model request.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import random
from collections import Counter
from typing import Any, Iterable, Mapping


CONDITIONS = ("original", "shuffled_world", "misleading_feedback")
ELITE_TOLERANCE = 1e-10


@dataclasses.dataclass(frozen=True)
class AssayWorlds:
    """Private observation/evaluation worlds for one experimental condition."""

    condition: str
    seed: int | None
    start_id: str
    observation_data: dict[str, Any]
    evaluation_data: dict[str, Any]
    # Destination compound -> source compound whose complete record it receives.
    permutation: dict[str, str]


def _nodes(data: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = data.get("nodes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Environment must contain a nonempty nodes list")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("id"), str):
            raise ValueError("Every node requires a string id")
        if row["id"] in result:
            raise ValueError(f"Duplicate node id: {row['id']}")
        if not isinstance(row.get("measurement"), Mapping):
            raise ValueError(f"Node {row['id']} requires a measurement record")
        result[row["id"]] = row
    return result


def _freeze(value: Any) -> Any:
    """Hashable structural representation used only for multiset validation."""
    if isinstance(value, Mapping):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def shuffled_assay_world(
    data: Mapping[str, Any], start_id: str, seed: int
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return a deep-copied world with one fixed non-start record permutation.

    A complete measurement dictionary moves as an indivisible record, retaining
    exact/censored relations, values, strictness flags, and any source fields.
    The input object is never mutated.
    """
    original = _nodes(data)
    if start_id not in original:
        raise ValueError("Starting compound is absent from the environment")
    non_start = sorted(node_id for node_id in original if node_id != start_id)
    sources = list(non_start)
    random.Random(seed).shuffle(sources)
    permutation = {start_id: start_id, **dict(zip(non_start, sources))}

    shuffled = copy.deepcopy(dict(data))
    output = _nodes(shuffled)
    for destination, source in permutation.items():
        output[destination]["measurement"] = copy.deepcopy(original[source]["measurement"])

    before = Counter(_freeze(original[node_id]["measurement"]) for node_id in non_start)
    after = Counter(_freeze(output[node_id]["measurement"]) for node_id in non_start)
    if before != after:
        raise AssertionError("Non-start assay record distribution changed")
    if output[start_id]["measurement"] != original[start_id]["measurement"]:
        raise AssertionError("Starting assay record changed")
    return shuffled, permutation


def build_worlds(
    data: Mapping[str, Any], start_id: str, condition: str, seed: int | None = None
) -> AssayWorlds:
    """Build evaluator-private worlds for original, Figure 7A, or Figure 7B."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; choose one of {CONDITIONS}")
    if condition == "original":
        if seed is not None:
            raise ValueError("The original condition does not use a permutation seed")
        _nodes(data)
        if start_id not in _nodes(data):
            raise ValueError("Starting compound is absent from the environment")
        original = copy.deepcopy(dict(data))
        return AssayWorlds(condition, None, start_id, original, copy.deepcopy(original), {})
    if seed is None or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Scrambling controls require an integer permutation seed")
    shuffled, permutation = shuffled_assay_world(data, start_id, seed)
    evaluation = shuffled if condition == "shuffled_world" else copy.deepcopy(dict(data))
    return AssayWorlds(
        condition=condition,
        seed=seed,
        start_id=start_id,
        observation_data=shuffled,
        evaluation_data=copy.deepcopy(evaluation),
        permutation=permutation,
    )


def exact_pactivities(data: Mapping[str, Any]) -> dict[str, float]:
    """Return finite exact pActivities; censored records are not exact labels."""
    exact: dict[str, float] = {}
    for node_id, node in _nodes(data).items():
        measurement = node["measurement"]
        value = measurement.get("p_activity")
        if measurement.get("relation", "=") != "=" or value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Exact pActivity for {node_id} must be finite")
        exact[node_id] = float(value)
    if not exact:
        raise ValueError("Elite recall requires at least one exact pActivity")
    return exact


def elite_ids(data: Mapping[str, Any]) -> set[str]:
    """Full-pool exact elite set, inclusive within log10(3) of the best exact."""
    exact = exact_pactivities(data)
    threshold = max(exact.values()) - math.log10(3)
    return {node_id for node_id, value in exact.items() if value >= threshold - ELITE_TOLERANCE}


def score_elite_recall(
    evaluation_data: Mapping[str, Any], measured_ids: Iterable[str], start_id: str
) -> dict[str, Any]:
    """Score distinct measured identities against the evaluator-owned world."""
    nodes = _nodes(evaluation_data)
    if start_id not in nodes:
        raise ValueError("Starting compound is absent from the evaluation world")
    measured = set(measured_ids)
    unknown = measured - nodes.keys()
    if unknown:
        raise ValueError(f"Unknown measured compound ids: {sorted(unknown)}")
    if start_id not in measured:
        raise ValueError("Measured identities must include the supplied start")
    elites = elite_ids(evaluation_data)
    recovered = measured & elites
    starting_recovered = {start_id} & elites
    starting_recall = 100.0 * len(starting_recovered) / len(elites)
    final_recall = 100.0 * len(recovered) / len(elites)
    return {
        "elite_count": len(elites),
        "elite_recovered": len(recovered),
        "starting_elite_recovered": len(starting_recovered),
        "starting_elite_recall_percent": starting_recall,
        "final_elite_recall_percent": final_recall,
        "elite_recall_change_pp": final_recall - starting_recall,
        "measured_distinct": len(measured),
    }
