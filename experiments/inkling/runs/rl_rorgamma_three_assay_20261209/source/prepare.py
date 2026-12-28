"""Select distinct recorded assay histories, and verify three-assay oracle routes."""
import math
from pathlib import Path
from itertools import combinations

from common import read
from environment import Episode, InvalidAction, digest, parse, save

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
ROUTE = WORKSPACE / "rl_rorgamma_late_prefix_sft_20261209/results/perfect-route-two-stage"
BUDGET = 3


def elite_nodes(ep):
    exact = {n: x["measurement"]["p_activity"] for n, x in ep.nodes.items()
             if x["measurement"].get("relation", "=") == "="
             and x["measurement"].get("p_activity") is not None}
    cutoff = max(exact.values()) - math.log10(3)
    return {n for n, v in exact.items() if v >= cutoff - 1e-10}


def best_suffix(ep, missing):
    """Find a three-hit route, which requires an elite at each of three steps."""
    def walk(frontier, remaining, route):
        if len(route) == BUDGET:
            return route
        for node in sorted(frontier & remaining, key=ep.to_id.get):
            found = walk(frontier | ep.adj[node], remaining - {node}, (*route, node))
            if found:
                return found
        return ()
    return walk(set(ep.frontier()), missing, ())


def prepare():
    row = read(ROOT / "private/row.json")
    data = read(ROOT / "private/environment.json")
    ep = Episode(row, data)
    elites = elite_nodes(ep)
    assert len(elites) == 16
    confirmation, = ROUTE.rglob("fresh-confirmation")
    candidates = {}
    for summary in sorted(confirmation.rglob("summary.json")):
        source = read(summary)
        ep = Episode(row, data)
        actions, provenance = [], []
        for entry in source["measured"]:
            file = summary.parent / f"assay-{entry['assay']:02d}" / f"attempt-{entry['attempt']}" / f"{entry['seed']}.json"
            recorded = read(file)
            action = parse(recorded["text"])
            assert action["compound_id"] == entry["compound"] == recorded["picked"]
            ep.step(action)
            actions.append(action)
            provenance.append(dict(path=str(file.relative_to(WORKSPACE)), sha256=digest(file)))
            missing = elites - set(ep.measured)
            key = tuple(sorted(ep.measured))
            immediate = missing & set(ep.frontier())
            if not 3 <= len(missing) <= 5 or len(immediate) < 2 or key in candidates:
                continue
            route = best_suffix(ep, missing)
            if len(route) != BUDGET:
                continue
            candidates[key] = dict(
                actions=list(actions), source=list(provenance), starting_elites=16-len(missing),
                frontier=len(ep.frontier()), unmeasured_elites=sorted(ep.to_id[n] for n in missing),
                immediately_legal_elites=sorted(ep.to_id[n] for n in immediate),
                oracle_suffix=[ep.to_id[n] for n in route], oracle_new_elites=len(route),
            )
    choices = list(candidates.values())
    if len(choices) < 4:
        raise RuntimeError(f"Only {len(choices)} distinct recorded states passed feasibility")
    def diversity(group):
        return (len(set().union(*(set(h["unmeasured_elites"]) for h in group))),
                len({tuple(h["unmeasured_elites"]) for h in group}),
                sum(len(set(a["unmeasured_elites"]) ^ set(b["unmeasured_elites"])) for a,b in combinations(group, 2)))
    selected = max(combinations(choices, 4), key=diversity)
    histories = {}
    for index, item in enumerate(selected, 1):
        label = f"history-{index}"
        item["split"] = "train" if index < 4 else "eval_only"
        test_row = dict(row, total_budget=len(item["actions"])+1+BUDGET)
        ep = Episode(test_row, data)
        for action in item["actions"]:
            ep.step(action)
        assert ep.observation()["measurements_remaining"] == BUDGET
        try:
            ep.step(item["actions"][-1])
        except InvalidAction:
            pass
        else:
            raise AssertionError("Reassaying an observed compound must fail")
        for compound in item["oracle_suffix"]:
            ep.step(dict(action="assay", compound_id=compound, rationale="Verify a legal next assay."))
        assert ep.terminal == "budget_exhausted"
        assert ep.score()["elite_recovered"] == item["starting_elites"] + item["oracle_new_elites"]
        histories[label] = item
        print(label, item["split"], len(item["actions"]), item["frontier"],
              len(item["unmeasured_elites"]), len(item["immediately_legal_elites"]), item["oracle_new_elites"])
    save(ROOT / "private/histories.json", histories)


if __name__ == "__main__":
    prepare()
