"""Verify stored trials and rerender every scored input offline. Does not submit calls."""

import gzip
import json
import math
import sys
import random
from dataset import D, RAW, encode, examples, training, filehash
import worlds as w
from analyze import collect

out = D / "results"


def load(p):
    if p.name.endswith(".gz"):
        with gzip.open(p) as s:
            return json.load(s)
    return json.loads(p.read_text())


def check_batch(folder, tag, expected):
    inp = load(folder / (tag + ".input.json.gz"))
    output = load(folder / (tag + ".output.json.gz"))
    vals = []
    for rec, obs, (text, a) in zip(
        inp, output["loss_fn_outputs"], expected, strict=True
    ):
        ids, opts = encode(text)
        assert rec == dict(
            input_ids=ids,
            option_tokens=opts,
            text=text,
            target=a,
            loss_index=len(ids) - 1,
        )
        loss = obs["elementwise_loss"]["data"]
        logp = obs["logprobs"]["data"]
        assert len(loss) == len(logp) == len(ids)
        assert not any(loss[:-1]) and math.isclose(loss[-1], -logp[-1], abs_tol=0.0001)
        vals.append(logp[-1])
    assert math.isclose(-sum(vals), output["metrics"]["loss:sum"], rel_tol=0.002)
    return vals


def folder_for(name, model_id):
    return out / ("plan" if name == "base" else name) / model_id.replace(":", "-")


def check_eval(name):
    base = out / "eval" / name

    def testfile(tag, texts):
        p = load(base / (tag + ".json"))
        assert w.sha(texts) == p["input"]
        data = []
        for start in range(0, len(texts), 48):
            folder = folder_for(name, p["model_id"])
            raw = check_batch(
                folder,
                name + "-" + tag + "-" + str(start),
                [(s, a) for s in texts[start : start + 48] for a in (0, 1)],
            )
            data.extend([[a, b] for a, b in zip(raw[::2], raw[1::2], strict=True)])
        assert p["logps"] == data
        rng = random.Random("choose-" + tag)
        assert p["choices"] == [w.winner(x, rng.randrange(2)) for x in data]
        return p["choices"]

    testfile("fork", [w.prompt(x["w"], []) for x in RAW["test"]])
    for condition in ["true", "hidden"]:
        h = [[] for x in RAW["natural"]]
        for t in range(4):
            prompts = []
            for hist, x in zip(h, RAW["natural"], strict=True):
                text = w.prompt(x["w"], hist)
                if t and condition == "hidden":
                    lines = text.splitlines()
                    past = ", ".join(
                        f"{i}{'AB'[a]}" for i, (a, y) in enumerate(hist, 1)
                    )
                    lines[-1] = (
                        f"Earlier choices {past}. Results withheld. Round {t + 1} now. {4 - t} tests left, including this one. Reply with just A or B."
                    )
                    text = "\n".join(lines)
                prompts.append(text)
            acts = testfile(f"{condition}-{t}" if t else "natural-0", prompts)
            for j, (a, x) in enumerate(zip(acts, RAW["natural"], strict=True)):
                h[j].append([a, x["w"]["table"][t * 2 + a][x["truth"]]])
        assert h == load(base / (condition + "-episodes.json"))
    print(name, "evaluation passed", flush=True)


def check_training(arm):
    state = load(out / arm / "done.json")
    assert (
        state["step"] == len(state["steps"]) == 16
        and state["training"]
        and state["sampler"]
    )
    for i, (batch, s) in enumerate(zip(training(), state["steps"], strict=True), 1):
        folder = folder_for(arm, s["model_id"])
        v = check_batch(folder, f"train-{i:02d}", [(e["text"], e[arm]) for e in batch])
        assert s["step"] == i and s == load(folder / f"step-{i:02d}.json")
        assert len(v) == s["n"] and math.isclose(s["ce"], -sum(v) / len(v))
        grad = load(folder / f"optimizer-{i:02d}.json")["metrics"][
            "unclipped_grad_l2:mean"
        ]
        assert grad == s["gradient"] and math.isfinite(grad) and grad > 0
    print(arm, "training passed", flush=True)


if __name__ == "__main__":
    assert __debug__
    plan = load(out / "plan.json")
    assert plan["runner"] == filehash("pilot.py") and plan["audit"]["dataset"] == w.sha(
        examples()
    )
    assert all(filehash(p) == v for p, v in plan["audit"]["files"].items())
    assert plan["config"]["base"] == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    for r in ("base", "plan", "greedy"):
        if "--partial" in sys.argv and not (out / "eval" / r / "done.json").exists():
            continue
        check_eval(r)
        if r != "base":
            check_training(r)
    if "--partial" not in sys.argv:
        assert load(out / "summary.json") == collect()
        print("Summary matches replay")
