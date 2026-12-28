"""Rebuild prompts, compare every frontier, and replay the original project's independent oracle."""

from policy import *

sys.path.insert(0, str(D.parent / "rl_rorgamma_three_assay_dense_20261209/source"))
import parent_environment as ref


def verify_paths(data, dest, specs):
    paths = read(dest / "paths.json")
    count = 0
    maximum = 0
    num_tokens = 0
    assert len(paths) == len(specs)
    for j, ((w, masked, seed), path) in enumerate(zip(specs, paths)):
        t = w["name"]
        assert path["seed"] == seed and path["name"] == t and path["mask"] == masked
        if t in NAMES:
            g = read(PANEL / "panel" / t / "graph.json.gz")
            labels = [x["id"] for x in g["nodes"]]
            e = ref.Episode(
                dict(
                    read(PANEL / "panel" / t / "canonical-row.json"),
                    total_budget=w["budget"],
                    additional_budget=w["budget"] - 1,
                ),
                g,
            )
            assert labels[w["first"]] == e.measured[0]
            assert len(labels) // 5 == w["budget"]
        else:
            e = None
        h = [w["first"]]
        for k, a in enumerate(path["h"][1:]):
            r = read(dest / f"{k:02d}" / f"{j:03d}.json.gz")
            b = r["input"]
            m = b["menu"]
            o = r["output"]
            assert b == act_input(w, h, masked) and r["name"] == t and r["h"] == h
            assert len(m) == len(set(m)) and not set(m) & set(h)
            F = {
                node
                for node, adj in enumerate(w["adj"])
                if node not in h and set(adj).intersection(h)
            }
            assert F == set(m)
            assert (
                o["shape"] == [len(b["tokens"]), len(m)] and np.isfinite(o["lp"]).all()
            )
            assert abs(o["lp"][0] - o["anchor"]) < 0.02
            assert len(o["lp"]) == len(m) == len(b["options"])
            assert [R.tokenizer.decode([z]) for z in b["options"]] == [
                str(w["ids"][i]) for i in m
            ]
            assert r["masked"] == masked and r["noise"] == seed + k
            gumbel = np.random.default_rng(seed + k).gumbel(size=200)
            pred = m[np.argmax(np.array(o["lp"]) + gumbel[m])]
            assert pred == a == r["action"]
            if e is not None:
                legal_ids = set().union(*(e.adj[i] for i in e.measured)) - set(
                    e.measured
                )
                assert {labels[i] for i in m} == legal_ids and labels[a] in legal_ids
                e.measured.append(labels[a])
            h.append(a)
            count += 1
            num_tokens += len(b["tokens"])
            maximum = max(maximum, len(m))
        assert len(h) == len(set(h)) == w["budget"] == path["budget"]
        assert len(set(h) & set(w["elite"])) == path["recovered"]
        assert path["end"] == "budget_exhausted" and path["recall"] == score(w, h)
        if e:
            other = e.score()
            assert (
                other["elite_recovered"] == path["recovered"]
                and other["elite_count"] == path["elite_count"]
            )
            assert abs(other["elite_recall_percent"] - 100 * path["recall"]) < 1e-7
    return dict(
        episodes=len(paths),
        actions=count,
        rendered_tokens=num_tokens,
        largest_frontier=maximum,
        paths_sha=digest(dest / "paths.json"),
    )


def check_update(data, step):
    i = step["step"] - 1
    specs = train_specs(data, i)
    dest = Path(step["evidence"])
    paths = read(dest / "paths.json")
    stats = verify_paths(data, dest, specs)
    records = read(dest / "gradient.json.gz")
    batch = Path("sessions") / step["model"].replace(":", "-") / f"update-{i + 1:02d}"
    total = 0
    current = 0
    assert len(records) == 320
    selected = []
    gains = np.array(
        [
            [float(a in set(w["elite"])) / len(w["elite"]) for a in x["h"][1:]]
            for x, (w, _, _) in zip(paths, specs)
        ]
    )
    g = gains[:, ::-1].cumsum(1)[:, ::-1].reshape(4, 4, 20)
    adv = ((g - g.mean(axis=1, keepdims=True)) * 4 / 3).reshape(-1)
    assert np.allclose([r["advantage"] for r in records], adv, atol=1e-8)
    for row in records:
        x = read(row["path"])
        y = np.array(x["output"]["lp"])
        p = soft(y)
        a = x["input"]["menu"].index(x["action"])
        wt = row["advantage"] * (np.eye(len(p))[a] - p)
        assert np.allclose(row["weights"], wt) and abs(wt.sum()) < 1.0e-7
        if abs(row["advantage"]) >= 1.0e-10 and len(p) > 1:
            selected.append((p, wt, x))
    assert len(selected) == step["active"]
    total_tv = []
    loss_err = []
    for f in sorted(batch.glob("backward-*.npz")):
        jmeta = read(f.with_suffix(".json"))
        loss = 0.0
        with np.load(f) as z:
            for j in range(jmeta["rows"]):
                p, wt, x = selected[current]
                arr = z[f"{j}_logprobs"]
                lp = arr[-1]
                assert arr.shape == (len(x["input"]["tokens"]), len(p))
                total_tv.append(float(abs(soft(lp) - p).sum() / 2))
                loss += float(-np.dot(lp, wt))
                current += 1
        err = abs(loss - jmeta["metrics"]["loss:sum"])
        assert err < 0.01 + 0.003 * abs(loss), (loss, jmeta["metrics"])
        loss_err.append(err)
    assert (
        current == step["active"] and abs(np.mean(total_tv) - step["mean_tv"]) < 1.0e-7
    )
    opt = read(batch / "optimizer.json")
    assert opt["metrics"]["unclipped_grad_l2:mean"] == step["norm"] > 0
    stats.update(
        active=current,
        observed_max_tv=max(total_tv),
        loss_sum_max_error=max(loss_err),
        norm=step["norm"],
    )
    return stats


if __name__ == "__main__":
    data = setup()
    assert prepare() == data
    assert read("optimizer-plan.json")["hash"] == digest("train.py")
    for arm in ("parent", "trained"):
        if (Path(arm) / "paths.json").exists():
            stats = verify_paths(data, Path(arm), eval_specs(data))
            pin(f"verified/{arm}.json", stats)
            print(arm, stats, flush=True)
    for step in read("resume.json")["steps"]:
        stats = check_update(data, step)
        pin(f"verified/training-{step['step']}.json", stats)
        print(step["step"], stats, flush=True)
