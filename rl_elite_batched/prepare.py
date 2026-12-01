"""Freeze a small five-target panel without consulting model outcomes."""
import json
import math
from pathlib import Path

from environment import Episode, VERSION, digest, distances, graph, random_episode, save

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    dest = HERE / "panel"
    if (dest / "manifest.json").exists():
        raise SystemExit("Panel already frozen; do not overwrite")
    source = ROOT / "harness/gap95-panel-20261122/manifest.private.json"
    candidates = json.loads(source.read_text())["environments"].values()
    selected, audit, targets, groups = [], [], set(), set()
    for r in sorted(candidates, key=lambda r: (r["nodes"], r["environment_id"])):
        if r["stratum"] != "gap95" or r["nodes"] < 80:
            continue
        data = json.loads(Path(r["path"]).read_text())
        assert digest(r["path"]) == r["sha256"]
        exact = [n["measurement"]["p_activity"] for n in data["nodes"] if n["measurement"].get("p_activity") is not None]
        upper = sorted(n["measurement"]["p_activity"] if n["measurement"].get("p_activity") is not None else
                       n["measurement"].get("p_activity_upper") if n["measurement"].get("p_activity_upper") is not None else math.inf for n in data["nodes"])
        best, p95 = max(exact), upper[math.ceil(.95*len(upper))-1]
        valid = upper[-1] <= best+1e-10 and best-p95 > math.log10(3)+1e-10
        elite = [n["id"] for n in data["nodes"] if n["measurement"].get("p_activity") is not None and n["measurement"]["p_activity"] >= best-math.log10(3)-1e-10]
        dist = distances(graph(data), r["start_id"])
        min_assays = min(math.ceil(dist[n]/3) for n in elite if n in dist)
        eligible = valid and 1 <= min_assays <= r["additional_budget"]
        distinct = r["target"] not in targets and r["provenance_group"] not in groups
        audit.append(dict(environment_id=r["environment_id"], target=r["target"], nodes=r["nodes"],
                          gap_fold=10**(best-p95), elite_count=len(elite), min_assays_to_elite=min_assays,
                          eligible=eligible, distinct=distinct))
        if not eligible or not distinct:
            continue
        name = r["environment_id"] + ".json"
        # Preserve full evaluator evidence, but it is never sent to the policy.
        save(dest / "environments" / name, data)
        row = {k: r[k] for k in ("environment_id", "target", "provenance_group", "start_id", "id_key", "public_context", "nodes", "total_budget", "additional_budget")}
        row.update(file="environments/"+name, sha256=digest(dest/"environments"/name),
                   original_sha256=r["sha256"], gap_fold=10**(best-p95), elite_count=len(elite),
                   min_assays_to_elite=min_assays)
        selected.append(row)
        targets.add(r["target"]); groups.add(r["provenance_group"])
        if len(selected) == 5:
            break
    assert len(selected) == 5
    manifest = dict(protocol=VERSION, source_sha256=digest(source),
        selection="Ascending N then environment ID; N>=80 gives at least three new assays; first five distinct targets/provenance groups with certified gap>3x and elite reachable within budget. No model outcomes used.",
        elite_rule="Any exact measured pActivity >= optimum-log10(3); censored values are never point-imputed.",
        gap_rule="Best exact dominates all censored upper bounds and exceeds nearest-rank all-compound P95 upper bounds by strictly more than log10(3).",
        budget_rule="floor(N/20) total distinct measurements, including one supplied non-elite weak-decile start.",
        reward="Binary terminal success only; no cost or format bonus.",
        history="Exact measured ledger plus one sentence per prior branch/assay/STOP decision; no prior detailed reasoning.",
        evaluation="Same five environments and same starts as training; fresh rollouts, intentionally in-sample.",
        environments=selected)
    save(dest/"manifest.json", manifest)
    save(dest/"selection-audit.private.json", audit)
    baseline = []
    for row in selected:
        data = json.loads((dest/row["file"]).read_text())
        save(dest/"previews"/(row["environment_id"]+".json"), Episode(row, data).observation())
        scores = [random_episode(row, data, 2026112600+i)["reward"] for i in range(1000)]
        baseline.append(dict(environment_id=row["environment_id"], target=row["target"], trials=1000, successes=sum(scores), pass_rate=sum(scores)/1000))
    save(dest/"random-baseline.json", dict(policy="Uniform legal (branch,distance) pair then uniform endpoint; always spend budget.", per_target=baseline, macro_pass_rate=sum(x["pass_rate"] for x in baseline)/5))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
