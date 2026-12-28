"""Verify the 20% protocol against the existing LeadOptBench bundle, offline."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "runs" / "rl_rorgamma_three_assay_dense_20261209" / "source"
# Resolve the recorded experiment modules before importing the training stack.
# ruff: noqa: E402
sys.path[:0] = [str(SOURCE), str(REPO)]
from canonical_frontier30_final_20261207.bundle import Bundle
from environment import Episode
from prepare import elite_nodes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def protocol():
    return json.loads((HERE / "panel.json").read_text())


def witness(ep, elites):
    """Replay one sufficient route, without ever adding the route to prompts."""
    root = ep.measured[0]
    queue = deque([root])
    parent = {root: None}
    while queue:
        node = queue.popleft()
        for other in sorted(ep.adj[node], key=ep.to_id.get):
            if other not in parent:
                parent[other] = node
                queue.append(other)
    require(elites <= parent.keys(), "Disconnected elite")
    needed = set()
    for node in elites:
        while node != root:
            needed.add(node)
            node = parent[node]
    require(len(needed) <= ep.row["additional_budget"], "Route exceeds budget")
    for node in parent:
        if node in needed:
            ep.step(
                dict(
                    action="assay",
                    compound_id=ep.to_id[node],
                    rationale="Verify a legal assay.",
                )
            )
    require(ep.score()["elite_recall_percent"] == 100, "Route failed")
    return len(needed)


def load_cases(plan):
    bundle = Bundle(REPO)
    selected = plan["group_order"]
    candidates, held = plan["training_candidates"], plan["heldout"]
    require(
        len(set(selected)) == len(selected) == len(set(held)) == len(held) == 8,
        "Eight distinct targets per split required",
    )
    require(
        len(set(candidates)) == len(candidates) == 10
        and set(selected) <= set(candidates)
        and set(candidates).isdisjoint(held),
        "Invalid training roster",
    )
    require(
        list(plan["cases"]) == candidates + held,
        "Case order determines evaluation seeds",
    )
    proteins, ligands = (set(), set()), (set(), set())
    sources = set()
    cases = {}
    for name, spec in plan["cases"].items():
        eid = spec["environment_id"]
        entry = bundle.index["environments"][eid]
        require(
            spec["input_sha256"] == sha256(bundle.checked(entry["row"])).hexdigest()
            and spec["canonical_graph_sha256"] == entry["original_pool_sha256"],
            name,
        )
        raw, graph = bundle.load_environment(eid)
        group = int(name in held)
        require(spec["split"] == ("candidate", "heldout")[group], name)
        require(raw["provenance_group"] not in sources, "Duplicate source group")
        sources.add(raw["provenance_group"])
        protein = raw["public_context"]["assayed_protein"]
        chains = sorted(
            sha256(c["amino_acid_sequence"].encode()).hexdigest()
            for c in protein["chains"]
        )
        require(chains and chains == spec["protein_sequence_sha256"], name)
        proteins[group].update(chains)
        ligands[group].update(x["smiles"] for x in graph["nodes"])
        n = len(graph["nodes"])
        budget = n * 20 // 100
        require(
            plan["assay_budget_percent"] == 20
            and n == spec["compounds"]
            and budget == spec["total_budget"]
            and budget - 1 == spec["new_assays"],
            name,
        )
        row = dict(
            raw,
            prefix_actions=[],
            budget_percent=20,
            total_budget=budget,
            additional_budget=budget - 1,
        )
        ep = Episode(row, graph)
        elites = elite_nodes(ep)
        require(
            len(elites) == spec["elite_count"] >= 3 and ep.measured[0] not in elites,
            name,
        )
        require(witness(ep, elites) == spec["all_elites_reachable_in"], name)
        cases[name] = row, graph
    require(
        not proteins[0] & proteins[1] and not ligands[0] & ligands[1],
        "Exact protein-chain or ligand overlap across splits",
    )
    return cases


if __name__ == "__main__":
    plan = protocol()
    load_cases(plan)
    print(
        "20% budget, supplied start included. Last column counts new assays on one verified route."
    )
    print("Target          Split       Compounds   Budget    Elites    Route")
    for name, r in plan["cases"].items():
        kind = "train" if name in plan["group_order"] else r["split"]
        print(
            f"{name:16}{kind:12}{r['compounds']:9}{r['total_budget']:9}"
            f"{r['elite_count']:10}{r['all_elites_reachable_in']:9}"
        )
