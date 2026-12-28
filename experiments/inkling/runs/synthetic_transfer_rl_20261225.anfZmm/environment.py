"""Only visible() constructs observations. Graph and oracle files remain local."""

from pathlib import Path
import numpy as np
import math, hashlib, gzip, json
from collections import Counter
from itertools import product

D = Path(__file__).resolve().parent
PANEL = D.parent / "rl_multitarget20_ppo400_20261223"
NAMES = ["CatS", "TYK2", "GSK3B", "LIPG", "NaV1.5", "KCNK3", "PRMT5-MEP50", "IRAK4"]
TRAIN = ["linear", "interaction", "clusters", "bumps"]
TEST = ["ridge", "cliff", "null"]
DELTA = math.log10(3)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def finish(name, neighbors, values, shown, first, budget, prefix, provenance, seed):
    n = len(values)
    assert n <= 200 and 1 < budget <= n and len(shown) == len(neighbors) == n
    top = max(v for v in values if v is not None)
    elite = [
        i for i, v in enumerate(values) if v is not None and v >= top - DELTA - 1e-10
    ]
    assert elite and values[first] != None
    return dict(
        name=name,
        adj=[sorted(set(j)) for j in neighbors],
        values=values,
        shown=shown,
        first=int(first),
        budget=budget,
        elite=elite,
        prefix=prefix,
        private=provenance,
        ids=np.random.default_rng(seed).permutation(np.arange(1, n + 1)).tolist(),
    )


def chemistry(t, j):
    data = json.loads((PANEL / "panel-plan.json").read_text())["cases"][t]
    assert data["split"] == "heldout"
    p = PANEL / "panel" / t
    row = p / "canonical-row.json"
    graph = p / "graph.json.gz"
    assert digest(row) == data["input_sha256"] and digest(graph) == data["graph_sha256"]
    r = json.loads(row.read_text())
    g = json.load(gzip.open(graph))
    assert r["environment_id"] == g["environment_id"] == data["environment_id"]
    ix = {x["id"]: i for i, x in enumerate(g["nodes"])}
    adj = [set() for x in ix]
    for e in g["edges"]:
        a, b = ix[e["source"]], ix[e["target"]]
        adj[a].add(b)
        adj[b].add(a)
    m = [x["measurement"] for x in g["nodes"]]
    values = [x["p_activity"] if x["relation"] == "=" else None for x in m]
    shown = []
    for v, x in zip(values, m):
        if v != None:
            shown.append(f"{v:.2f}")
        else:
            assert x["relation"] == "<" and x["p_activity_upper"] != None
            shown.append("<" + format(x["p_activity_upper"], ".2f"))
    pub = r["public_context"]
    ass = pub["assayed_protein"]
    chains = [c["amino_acid_sequence"] for c in ass["chains"]]
    assert (
        chains
        and sorted(hashlib.sha256(c.encode()).hexdigest() for c in chains)
        == data["protein_sequence_sha256"]
    )
    prefix = (
        "Target "
        + r["target"]
        + "\n"
        + pub["assay_description"]
        + "\n"
        + ass["organism"]
        + ". "
        + ass["construct"]
        + "\n"
        + "\n".join("Protein sequence " + c for c in chains)
        + "\n"
    )
    world = finish(
        t,
        adj,
        values,
        shown,
        ix[r["start_id"]],
        len(ix) // 5,
        prefix,
        {
            k: data[k]
            for k in [
                "input_sha256",
                "graph_sha256",
                "protein_sequence_sha256",
                "source_group",
                "protein_sequence_status",
                "environment_id",
            ]
        },
        524100 + j,
    )
    assert (
        len(world["elite"]) == data["elite_count"]
        and world["budget"] == data["total_budget"]
        and world["first"] not in world["elite"]
    )
    assert all(len(v) > 0 for v in adj)
    return world


def fake(f, seed):
    rng = np.random.default_rng(seed)
    n = 105
    if f in ("linear", "interaction"):
        points = np.array(list(product(range(5), range(7), range(3))))
        rng.shuffle(points)
        x, y, z = points.T
        v = sum(rng.normal(size=m)[q] for q, m in zip((x, y, z), (5, 7, 3)))
        if f == "interaction":
            v = (
                0.55 * v
                + rng.normal(size=(5, 7))[x, y]
                + rng.normal(size=(7, 3))[y, z]
                + rng.normal(size=(5, 3))[x, z]
            )
        dist = (points[None, :, :] != points[:, None, :]).sum(axis=2) + rng.random(
            (n, n)
        ) * 0.3
    elif f in ("clusters", "bumps"):
        points = rng.normal(size=(n, 3))
        if f == "clusters":
            c = rng.integers(0, 9, n)
            points = 0.18 * points + rng.normal(size=(9, 3))[c]
            v = rng.normal(size=9)[c] + 0.18 * rng.normal(size=n)
        else:
            v = np.cos(
                points @ rng.normal(size=(3, 6)) * 0.8 + rng.uniform(0, 6.28, 6)
            ).sum(axis=1)
        dist = ((points[None, :, :] - points[:, None, :]) ** 2).sum(axis=2)
    else:
        assert f in TEST
        # Unseen topology and score law. Periodic rectangular grid, with diagonal links.
        u = np.array(list(product(range(7), range(15))))
        rng.shuffle(u)
        delta = abs(u[None, :, :] - u[:, None, :])
        d = np.minimum(delta, np.array([7, 15]) - delta)
        dist = (d**2).sum(axis=2) + rng.random((n, n)) * 0.1
        center = rng.integers(n)
        v = -np.sqrt((d[center] ** 2).sum(axis=1))
        if f == "cliff":
            v = 0.7 * v + np.where((u[:, 0] + u[:, 1]) % 2, 2.0, -2.0)
        if f == "null":
            v = rng.normal(size=n)
    adj = [set() for _ in range(n)]
    # Kruskal via greedy connected expansion, then add local links. Uses distances only.
    done = np.zeros(n, dtype=bool)
    done[0] = True

    def add(a, b):
        a, b = int(a), int(b)
        if a != b:
            adj[a].add(b)
            adj[b].add(a)

    for _ in range(n - 1):
        a, b = np.unravel_index(
            np.argmin(np.where(done[:, None] & ~done[None, :], dist, np.inf)),
            dist.shape,
        )
        add(a, b)
        done[b] = True
    for a, row in enumerate(dist.argsort(axis=1)[:, 1 : int(rng.integers(5, 9))]):
        for b in row:
            add(a, b)
    v = (v - v.mean()) / v.std() + rng.uniform(0.03, 0.30) * rng.normal(size=n)
    v = np.round(rng.uniform(5, 7.3) + v * rng.uniform(0.55, 1.0), 2)
    return finish(
        f + "-" + str(seed),
        adj,
        v.tolist(),
        [format(x, ".2f") for x in v],
        rng.integers(n),
        21,
        "",
        dict(family=f, seed=seed),
        seed + 99000000,
    )


def legal(w, h):
    assert h and len(set(h)) == len(h) and h[0] == w["first"]
    if len(h) >= w["budget"]:
        return []
    return sorted(
        set().union(*(w["adj"][i] for i in h)) - set(h), key=w["ids"].__getitem__
    )


def apply(w, h, a):
    if type(a) != int or a not in legal(w, h):
        raise ValueError("invalid assay")
    return h + [a]


def score(w, h):
    return len(set(h) & set(w["elite"])) / len(w["elite"])


def visible(w, h, mask):
    allowed = legal(w, h)
    assert allowed
    obs = [w["shown"][i] if not mask or k == 0 else "?" for k, i in enumerate(h)]
    # Expose only already measured links, without unseen connectivity, degree or descriptors.
    msg = [
        w["prefix"]
        + "Find as many distinct elite compounds as possible. An elite has exact pActivity within 0.477121 of the highest exact pActivity in the full pool. Higher is better. Bounds do not count. Each test reveals one result and unlocks neighbors. Only tested compounds count. Use all tests.",
        f"Pool {len(w['adj'])}. Budget {w['budget']} including the start. Tests left {w['budget'] - len(h)}.",
        "Tested ID=pActivity in order (? withheld)",
        " ".join(f"{w['ids'][i]}={y}" for i, y in zip(h, obs)),
        "All legal IDs followed by their tested neighbors. Similar compounds may have similar scores.",
    ]
    for a in allowed:
        links = [str(w["ids"][i]) for i in h if i in w["adj"][a]]
        msg.append(str(w["ids"][a]) + " | " + ",".join(links))
    msg.append("Which compound will you test next? Reply with one legal ID only.")
    return "\n".join(msg), allowed


def ctrl(w, h, rand, greedy):
    items = legal(w, h)
    if greedy:
        # Maximum observed exact neighbor. Uninformative when tied or censored.
        estimates = [
            max(
                [
                    float(w["shown"][i])
                    for i in h
                    if i in w["adj"][a] and not w["shown"][i].startswith("<")
                ],
                default=-math.inf,
            )
            for a in items
        ]
        items = [a for a, v in zip(items, estimates) if v == max(estimates)]
    return items[int(rand.integers(len(items)))]


def prepare():
    worlds = {}
    tests = []
    for j, t in enumerate(NAMES):
        worlds[t] = chemistry(t, j)
        tests.append(t)
    for j, f in enumerate(TEST):
        for k in range(6):
            w = fake(f, 112712 + j * 100 + k)
            worlds[w["name"]] = w
            tests.append(w["name"])
    for i in range(6):
        for j, f in enumerate(TRAIN):
            w = fake(f, 491008 + i * 4 + j)
            worlds[w["name"]] = w
    assert len(worlds) == len(tests) + 24
    assert len(set(worlds[t]["private"]["source_group"] for t in NAMES)) == len(NAMES)
    return dict(worlds=worlds, tests=tests)
