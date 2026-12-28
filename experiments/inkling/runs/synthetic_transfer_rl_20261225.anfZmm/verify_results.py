"""Independent arithmetic cross-check from the raw environment and events."""

import csv, sys
from results import *


def check():
    res = get("summary.json")
    worlds = get("worlds.json.gz")["worlds"]
    table = list(csv.DictReader(open("per-target.csv")))
    assert len(table) == 26
    totals = {}
    for arm in ["parent", "trained"]:
        paths = get(arm + "/paths.json")
        assert len(paths) == 52
        for j, row in enumerate(paths):
            t = row["name"]
            w = worlds[t]
            vals = [v for v in w["values"] if v != None]
            elite_indices = {
                i
                for i, v in enumerate(w["values"])
                if v != None and 10 ** (max(vals) - v) <= 3 * 10**1e-10
            }
            assert elite_indices == set(w["elite"])
            seen = set(row["h"])
            assert len(seen) == len(w["values"]) // 5
            hits = seen.intersection(elite_indices)
            assert len(hits) == row["recovered"]
            key = arm + ("_masked" if row["mask"] else "")
            v = len(hits) / len(elite_indices)
            totals[t, key] = v
            assert v == float(table[j // 2][key])
            assert table[j // 2]["target"] == t

    def vec(k):
        return np.array([totals[t, k] for t in NAMES])

    observed = vec("trained") - vec("parent")
    withheld = vec("trained_masked") - vec("parent_masked")
    assert np.allclose(
        [observed.mean(), withheld.mean(), (observed - withheld).mean()],
        [
            res["groups"]["chemistry"][x]["mean"]
            for x in ("gain", "masked_gain", "interaction")
        ],
    )
    print(
        "All 104 paired test paths match the independently recomputed threshold and results."
    )
    from statistics import mean

    for name in ("parent", "trained"):
        cases = get("swap-cases.json")
        assert len(cases) == 24
        values = []
        for j, c in enumerate(cases):

            def contrast(tag):
                r = get(f"sensitivity/{name}/{j:02d}-{tag}.json.gz")
                act = r["input"]["menu"]
                lps = r["output"]["lp"]
                Z = sum(math.exp(v) for v in lps)
                return (
                    sum(
                        math.exp(lp) * ((a in c["left"]) - (a in c["right"]))
                        for a, lp in zip(act, lps)
                    )
                    / Z
                )

            values.append((contrast("true") - contrast("swap")) / 2)
        assert abs(mean(values) - res["swaps"]["summary"]["follows"][name]) < 1e-9
    assert sum(q["actions"] for q in res["training"]) == 1920
    print("Swap effects recomputed directly from raw likelihoods.")
    assert (
        get("verified/checkpoints.json")["sampler"]["tinker_path"]
        == get("resume.json")["sampler"]
    )
    import re

    for path in ("README.md", "RESULTS.md", "within.md"):
        for link in re.findall(r"\]\(([^\)]+)\)", Path(path).read_text()):
            if not link.startswith("https://"):
                assert (Path(path).parent / link).exists(), link
    print("Local links checked.")


if __name__ == "__main__":
    check()
