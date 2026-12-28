"""Post hoc evaluator-only check of local structure in the eight existing assay pools."""

from environment import *


def measure(w, j):
    d = np.array([len(v) for v in w["adj"]])
    exact = [i for i, v in enumerate(w["values"]) if v != None]
    edges = [
        (u, v) for u in exact for v in w["adj"][u] if u < v and w["values"][v] != None
    ]
    i, k = np.array(edges).T
    bins = np.digitize(
        d, np.unique(np.quantile(d[exact], [0.25, 0.5, 0.75])), right=True
    )
    blocks = [np.array(exact)[bins[exact] == m] for m in np.unique(bins[exact])]
    assert sum(len(x) for x in blocks) == len(exact)
    rng = np.random.default_rng(301911 + j)
    scores = np.asarray(w["values"], dtype=float)
    a = np.tile(scores, (1024, 1))
    for b in blocks:
        a[:, b] = rng.permuted(a[:, b], axis=1)
    dif = np.abs(a[:, i] - a[:, k]).mean(axis=1)
    delta = float(abs(scores[i] - scores[k]).mean())
    return dict(
        exact=len(exact),
        exact_edges=len(i),
        observed=delta,
        shuffled=float(np.mean(dif)),
        relative_reduction=1 - delta / float(np.mean(dif)),
        shuffled_reference=np.quantile(dif, [0.025, 0.975]).tolist(),
        shuffle_bins=[len(x) for x in blocks],
    )


worlds = json.load(gzip.open("worlds.json.gz"))["worlds"]
z = {t: measure(worlds[t], j) for j, t in enumerate(NAMES)}
Path("within.json").write_text(json.dumps(z, indent=2) + "\n")
out = [
    "# How much locality is present inside each assay?",
    "",
    "Exploratory diagnostic added after training began. Only the evaluator reads the score table. The graph, measurement status and per-pool score distributions are fixed. For each target I compared the mean absolute pActivity difference across edges with two exact measurements to 1,024 random label permutations within groups defined by graph degree quartiles. Group boundaries use exact nodes, tied degrees stay together, and censored nodes retain their status. Each undirected edge is counted once.",
    "",
    "| Assay | Exact nodes | Exact edges | Observed mean gap | Shuffled mean gap | Relative reduction |",
    "|---|---:|---:|---:|---:|---:|",
]
for t, row in z.items():
    out.append(
        f"| {t} | {row['exact']} | {row['exact_edges']} | {row['observed']:.3f} | {row['shuffled']:.3f} | {100 * row['relative_reduction']:+.1f}% |"
    )
out += [
    "",
    "This tests similarity within a source, without any external negatives. A smaller gap can reflect series selection, assay processing or underlying chemistry. The calculation does not establish that local search recovers elites, that training worked, or why a different paper obtained its results. Edges share nodes. The permutation distribution describes an artificial null, not an interval for out-of-sample efficacy.",
    "",
    "[Code](within.py) · [Reference distributions](within.json)",
]
Path("within.md").write_text("\n".join(out) + "\n")
print("\n".join(out[6:14]))
