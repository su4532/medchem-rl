from api import *
from environment import *
import random, fcntl, sys

T = read(D / "tokens.json")
SEED = 620410
CONFIG = dict(
    base=FREE,
    rank=8,
    lora_seed=94721,
    steps=6,
    rollouts=4,
    temperature=1.0,
    learning_rate=0.00008,
    train_steps_per_path=20,
    targets=NAMES,
    train=TRAIN,
    heldout=TEST,
    seed=SEED,
    eval_runs=1,
    effort=0.0,
)


def lock(name):
    f = open(D / (name + ".lock"), "a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def pin(p, x):
    if Path(p).exists():
        assert read(p) == x, p
    else:
        write(p, x)


def act_input(w, h, masked):
    text, legal_nodes = visible(w, h, masked)
    ids = inp(text) + T["prefix"]
    opts = [T["options"][w["ids"][i] - 1] for i in legal_nodes]
    assert max(ids) < 300000 and len(ids) < 65535 and len(set(opts)) == len(opts)
    return dict(text=text, tokens=ids, options=opts, menu=legal_nodes)


def run_request(sc, b):
    ids, opts = b["tokens"], b["options"]
    target = datum(ids, opts).loss_fn_inputs["target_tokens"]
    return sc.sample(
        prompt=tinker.ModelInput.from_ints(ids + [opts[0]]),
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            seed=314159, max_tokens=1, temperature=0.0
        ),
        include_prompt_logprobs=True,
        prompt_logprobs_last_n=1,
        target_prompt_logprobs=target,
    )


def finish_request(fut, b):
    out = fut.result(timeout=600)
    z = out.target_prompt_logprobs
    assert list(z.shape) == [len(b["tokens"]), len(b["options"])]
    a = z.to_numpy()[-1].astype(float)
    assert np.isfinite(a).all() and max(a) <= 1e-5
    anchor = float(out.prompt_logprobs[-1])
    assert abs(a[0] - anchor) < 0.02
    assert len(out.prompt_logprobs) == len(b["tokens"]) + 1
    return dict(
        lp=a.tolist(),
        shape=z.shape,
        anchor=anchor,
        extra=[
            dict(tokens=x.tokens, logprobs=x.logprobs, stop=x.stop_reason)
            for x in out.sequences
        ],
    )


def soft(lp):
    x = np.array(lp, dtype=float) / CONFIG["temperature"]
    y = np.exp(x - x.max())
    return y / y.sum()


def choose(record):
    p = soft(record["output"]["lp"])
    m = record["input"]["menu"]
    # Same independent Gumbel per candidate, by world, seed and turn across arms.
    g = np.random.default_rng(record["noise"]).gumbel(size=200)
    return int(m[np.argmax(np.log(np.maximum(p, 1.0e-300)) + g[m])])


def rollout(sc, specs, dest, label):
    dest = Path(dest)
    tasks = [
        dict(world=w, h=[w["first"]], mask=mask, seed=seed) for w, mask, seed in specs
    ]
    horizon = max(len(x["world"]["adj"]) // 5 for x in tasks) - 1
    for turn in range(horizon):
        active = [i for i, x in enumerate(tasks) if legal(x["world"], x["h"])]
        futures = {}
        for j in active:
            x = tasks[j]
            w = x["world"]
            p = dest / f"{turn:02d}" / f"{j:03d}.json.gz"
            b = act_input(w, x["h"], x["mask"])
            r = dict(
                name=w["name"],
                masked=x["mask"],
                noise=x["seed"] + turn,
                h=x["h"],
                input=b,
            )
            if p.exists():
                prev = read(p)
                assert all(r[k] == prev[k] for k in r)
                x["h"] = apply(w, x["h"], choose(prev))
                assert x["h"][-1] == prev["action"]
                continue
            key = tuple(b["tokens"]), tuple(b["options"])
            if key not in futures:
                futures[key] = [run_request(sc, b), []]
            futures[key][1].append((j, p, r))
        for fut, rows in futures.values():
            output = finish_request(fut, rows[0][2]["input"])
            for j, p, r in rows:
                x = tasks[j]
                r["output"] = output
                r["action"] = choose(r)
                x["h"] = apply(x["world"], x["h"], r["action"])
                write(p, r)
        if futures:
            log(
                "rollout",
                label=label,
                step=turn + 1,
                horizon=horizon,
                paths=len(active),
                unique_prompts=len(futures),
            )
    paths = []
    for x in tasks:
        w = x["world"]
        h = x["h"]
        assert len(h) == w["budget"] and len(set(h)) == len(h)
        paths.append(
            dict(
                name=w["name"],
                mask=x["mask"],
                seed=x["seed"],
                h=h,
                recall=score(w, h),
                elite_count=len(w["elite"]),
                recovered=len(set(h) & set(w["elite"])),
                budget=w["budget"],
                end="budget_exhausted",
            )
        )
    pin(dest / "paths.json", paths)
    return paths


def eval_specs(data):
    return [
        (data["worlds"][t], mask, SEED + 3000 * j)
        for j, t in enumerate(data["tests"])
        for mask in [False, True]
    ]


def train_specs(data, i):
    return [
        (
            data["worlds"][f + "-" + str(491008 + i * 4 + j)],
            False,
            3000000 + 100000 * i + 10000 * j + k * 100,
        )
        for j, f in enumerate(TRAIN)
        for k in range(CONFIG["rollouts"])
    ]


def preflight():
    data = prepare()
    assert audit("Choose one legal option.\n1 | 2\n3 | 2") == (
        T["prefix"],
        T["options"],
    )
    maxlen = 0
    rr = np.random.default_rng(604)
    for name, w in data["worlds"].items():
        h = [w["first"]]
        while len(h) < w["budget"]:
            links = set()
            for i, jj in enumerate(w["adj"]):
                if i not in h and any(v in jj for v in h):
                    links.add(i)
            assert links and set(legal(w, h)) == links
            assert not set(h) & links
            txt, acts = visible(w, h, False)
            assert "AGENTS.md" not in txt and "provenance_group" not in txt
            if len(h) in [1, 3, w["budget"] - 1]:
                b = act_input(w, h, False)
                maxlen = max(maxlen, len(b["tokens"]))
                assert R.tokenizer.decode(b["tokens"]).endswith(
                    txt + "<|end_message|><|message_model|><|content_text|>"
                ) or txt in R.tokenizer.decode(b["tokens"])
                assert all(
                    R.tokenizer.decode([v]) == str(w["ids"][a])
                    for v, a in zip(b["options"], acts)
                )
                wrong = dict(
                    w,
                    shown=[y if i in h else "secret" for i, y in enumerate(w["shown"])],
                    elite=[],
                    values=[],
                )
                assert visible(wrong, h, False) == (txt, acts)
                wrong["shown"] = [
                    y if i == h[0] else "secret" for i, y in enumerate(w["shown"])
                ]
                assert visible(wrong, h, True) == visible(w, h, True)
            for a in [h[-1], -1, None, True]:
                try:
                    apply(w, h, a)
                except ValueError:
                    pass
                else:
                    raise AssertionError("illegal accepted")
            h = apply(w, h, ctrl(w, h, rr, False))
        assert not legal(w, h)
    assert not set(data["tests"]) & {
        x[0]["name"] for i in range(CONFIG["steps"]) for x in train_specs(data, i)
    }
    pin("worlds.json.gz", data)
    pin(
        "config.json",
        dict(
            params=CONFIG,
            hashes={
                x: digest(x)
                for x in [
                    "api.py",
                    "access.py",
                    "policy.py",
                    "tokens.json",
                    "environment.py",
                    "worlds.json.gz",
                    "DESIGN.md",
                ]
            },
        ),
    )
    log("audit_pass", worlds=len(data["worlds"]), max_tested_tokens=maxlen)


def setup():
    file = read("config.json")
    assert file["params"] == CONFIG
    for k, v in file["hashes"].items():
        assert digest(k) == v, k
    return read("worlds.json.gz")


if __name__ == "__main__":
    guard = lock("parent")
    if sys.argv[1] == "audit":
        preflight()
    else:
        data = setup()
        log("parent_start", access=check())
        service = tinker.ServiceClient(
            display_name="Transfer | parent | full frontier",
            user_metadata={"experiment": D.name},
        )
        try:
            sc = service.create_sampling_client(base_model=FREE).result(timeout=200)
            rollout(sc, eval_specs(data), "parent", "parent")
        except BaseException:
            service.close("errored").result(timeout=60)
            raise
        else:
            service.close("success").result(timeout=90)
        log("parent_done")
