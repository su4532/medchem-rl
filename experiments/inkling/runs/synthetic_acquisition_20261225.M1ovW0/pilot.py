"""Bounded synthetic acquisition experiment. Run only on the free Inkling route."""

import os
import time
import gzip
import random
import json
import math
import fcntl
import importlib.metadata
from datetime import datetime, timezone
import tinker
import worlds as w
from dataset import D, RAW, encode, datum, filehash, training, examples

assert __debug__
os.umask(0o077)
os.chdir(D)
OUT = D / "results"
OUT.mkdir(exist_ok=True)
FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SCHEDULE = 16
CONFIG = dict(
    base=FREE,
    rank=8,
    seed=252612,
    train_attn=True,
    train_mlp=True,
    train_unembed=False,
    learning_rate=0.0001,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    grad_clip_norm=1.0,
    weight_decay=0.0,
    steps=SCHEDULE,
    epochs=1,
    effort=0.0,
    arms=["plan", "greedy"],
    keep_days=7,
    evaluation="Constrained A/B logprob argmax, random deterministic tie by trial index. Same initial model for baseline. No generation.",
    primary="288 three-way initial forks, exact one-sided McNemar for plan > greedy on optimal first action",
    diagnostic="96 natural four-round campaigns, 48 in each family, true and hidden feedback, best including start 2",
)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(w.dump(data) + "\n")
    os.replace(tmp, p)


def store(p, data):
    tmp = p.with_suffix(p.suffix + ".partial")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, p)


def pin(p, data):
    if p.exists():
        assert w.dump(read(p)) == w.dump(data), f"changed {p}"
    else:
        save(p, data)


def log(stage, **kw):
    row = dict(at=stamp(), stage=stage, **kw)
    print(w.dump(row), flush=True)
    save(OUT / "progress.json", row)
    with (OUT / "events.jsonl").open("a") as f:
        f.write(w.dump(row) + "\n")


def storage(extra):
    u = tinker.AdminClient().get_current_checkpoint_storage_usage().result(timeout=90)
    n = sum(x.checkpoint_count for x in u.data)
    size = sum(x.size_bytes for x in u.data)
    if (
        u.effective_rate_usd_per_gigabyte_month != 0
        or n + extra >= 100
        or size + extra * 3_000_000_000 >= 96_000_000_000
    ):
        raise RuntimeError("Free checkpoint headroom unavailable")
    return dict(count=n, bytes=size, rate=u.effective_rate_usd_per_gigabyte_month)


def verify():
    audit = read(D / "audit.json")
    assert audit["dataset"] == w.sha(examples()) and audit["active"] == 591
    assert all(filehash(f) == h for f, h in audit["files"].items())
    assert sum(len(b) for b in training()) == 591
    versions = {
        x: importlib.metadata.version(x)
        for x in ("tinker", "tml-renderers", "numpy", "torch")
    }
    pin(
        OUT / "plan.json",
        dict(
            config=CONFIG, audit=audit, versions=versions, runner=filehash("pilot.py")
        ),
    )
    c = tinker.RestClient()
    (model,) = [
        x
        for x in c.get_server_capabilities().result(timeout=90).supported_models
        if x.model_name == FREE
    ]
    assert model.trainable and model.sampleable and model.max_context_length == 65536
    log("preflight-ok", model=model.model_dump(mode="json"), storage=storage(8))
    return c


def wire_record(s, a):
    ids, opts = encode(s)
    return {
        "text": s,
        "input_ids": ids,
        "option_tokens": opts,
        "target": a,
        "loss_index": len(ids) - 1,
    }


def call(tr, folder, tag, pairs, train):
    request = [wire_record(text, a) for text, a in pairs]
    datums = [datum(text, a) for text, a in pairs]
    store(folder / (tag + ".input.json.gz"), request)
    # Persist exact shifted likelihood inputs and generated API output. The
    # input contains all but the answer. Only the final next-token weight is one.
    op = tr.forward_backward if train else tr.forward
    res = op(datums, loss_fn="cross_entropy").result(timeout=900)
    store(
        folder / (tag + ".output.json.gz"),
        dict(
            loss_fn_output_type=res.loss_fn_output_type,
            metrics=res.metrics,
            loss_fn_outputs=[
                {
                    k: dict(data=v.tolist(), shape=v.shape, dtype=str(v.dtype))
                    for k, v in o.items()
                }
                for o in res.loss_fn_outputs
            ],
        ),
    )
    assert len(res.loss_fn_outputs) == len(datums)
    logps = []
    for d, o in zip(datums, res.loss_fn_outputs, strict=True):
        arr = o["logprobs"].tolist()
        assert len(arr) == len(d.model_input.to_ints())
        lp = float(arr[-1])
        assert math.isfinite(lp) and lp <= 1e-6
        logps.append(lp)
    ce = -sum(logps)
    assert ce > 0 and math.isclose(
        res.metrics["loss:sum"], ce, rel_tol=0.002, abs_tol=0.005
    ), (res.metrics, ce)
    return logps


def predict(tr, run, name, tag, texts):
    file = OUT / "eval" / name / (tag + ".json")
    inp = w.sha(texts)
    if file.exists():
        z = read(file)
        assert z["input"] == inp
        return z["choices"]
    scores = []
    for start in range(0, len(texts), 48):
        log("scoring", arm=name, batch=tag, start=start, total=len(texts))
        pairs = [(s, a) for s in texts[start : start + 48] for a in (0, 1)]
        res = call(tr, run, name + "-" + tag + "-" + str(start), pairs, False)
        scores.extend([res[i : i + 2] for i in range(0, len(res), 2)])
    rng = random.Random("choose-" + tag)
    choices = [w.winner(ab, rng.randrange(2)) for ab in scores]
    save(file, dict(input=inp, logps=scores, choices=choices, model_id=tr.model_id))
    return choices


def evaluate(tr, run, name):
    rows = RAW["test"]
    pred = predict(tr, run, name, "fork", [w.prompt(r["w"], []) for r in rows])
    assert len(pred) == 288
    natural = RAW["natural"]
    for hide in (False, True):
        mode = "hidden" if hide else "true"
        h = [[] for r in natural]
        for t in range(4):
            texts = []
            for r, hist in zip(natural, h, strict=True):
                s = w.prompt(r["w"], hist)
                if hide and t:
                    s = (
                        s.split("Observed results ")[0]
                        + "Earlier choices "
                        + ", ".join(
                            f"{j + 1}{'AB'[a]}" for j, (a, y) in enumerate(hist)
                        )
                        + ". Results withheld. Round "
                        + str(t + 1)
                        + f" now. {4 - t} tests left, including this one. Reply with just A or B."
                    )
                texts.append(s)
            tag = "natural-0" if not t else mode + "-" + str(t)
            actions = predict(tr, run, name, tag, texts)
            h = [
                w.step(r["w"], hist, a, r["truth"])
                for r, hist, a in zip(natural, h, actions, strict=True)
            ]
        pin(OUT / "eval" / name / (mode + "-episodes.json"), h)
    save(OUT / "eval" / name / "done.json", dict(at=stamp(), model_id=tr.model_id))
    log("evaluation-complete", arm=name)


def checkpoint(tr, arm, step, state, folder, kind="training"):
    storage(1)
    ttl = 604800 if step == SCHEDULE else 86400
    title = f"synth-{arm}-{step:02d}"
    log("saving", arm=arm, step=step, kind=kind)
    op = tr.save_state if kind == "training" else tr.save_weights_for_sampler
    res = op(
        title,
        ttl_seconds=ttl,
        user_metadata={"arm": arm, "task": "synthetic-acquisition", "step": str(step)},
    ).result(timeout=900)
    save(folder / f"{kind}-{step:02d}.json", res.model_dump(mode="json"))
    assert res.path.startswith("tinker://" + tr.model_id + "/")
    state[kind] = res.path
    state["step"] = step
    save(OUT / arm / "resume.json", state)
    log("saved", arm=arm, kind=kind, step=step, path=res.path)


def work(arm):
    dest = OUT / arm
    if (dest / "done.json").exists():
        return
    log("opening", arm=arm)
    state = (
        read(dest / "resume.json")
        if (dest / "resume.json").exists()
        else dict(step=0, steps=[], training=None, sampler=None)
    )
    s = tinker.ServiceClient(
        display_name=f"Synthetic acquisition | {arm} | 256 worlds | LoRA 8",
        user_metadata={"experiment": D.name, "arm": arm},
    )
    try:
        if state["training"]:
            assert state["training"].endswith(
                f"/weights/synth-{arm}-{state['step']:02d}"
            )
            tr = s.create_training_client_from_state_with_optimizer(
                state["training"], base_model=FREE
            ).result(timeout=600)
        else:
            tr = s.create_lora_training_client(
                base_model=FREE,
                **{
                    k: CONFIG[k]
                    for k in (
                        "rank",
                        "seed",
                        "train_mlp",
                        "train_attn",
                        "train_unembed",
                    )
                },
            ).result(timeout=600)
        info = tr.get_info().model_dump(mode="json")
        run = dest / tr.model_id.replace(":", "-")
        save(run / "provider.json", info)
        assert (
            info["model_data"]["model_name"] == FREE
            and info["lora_rank"] == 8
            and info["is_lora"]
        )
        log("opened", arm=arm, model_id=tr.model_id, step=state["step"])
        if arm == "plan" and not (OUT / "eval" / "base" / "done.json").exists():
            assert state["step"] == 0
            evaluate(tr, run, "base")
        batches = training()
        for i, batch in enumerate(batches, 1):
            if i <= state["step"]:
                continue
            log("train", arm=arm, step=i)
            begin = time.monotonic()
            pairs = [(e["text"], e[arm]) for e in batch]
            lp = call(tr, run, f"train-{i:02d}", pairs, True)
            params = tinker.AdamParams(
                **{
                    k: CONFIG[k]
                    for k in (
                        "learning_rate",
                        "beta1",
                        "beta2",
                        "eps",
                        "grad_clip_norm",
                        "weight_decay",
                    )
                }
            )
            opt = tr.optim_step(params).result(timeout=900)
            save(run / f"optimizer-{i:02d}.json", opt.model_dump(mode="json"))
            norm = opt.metrics["unclipped_grad_l2:mean"]
            assert math.isfinite(norm) and norm > 0
            step = dict(
                step=i,
                model_id=tr.model_id,
                ce=-sum(lp) / len(lp),
                gradient=norm,
                n=len(lp),
                seconds=round(time.monotonic() - begin, 2),
                ids=[[e["i"], e["turn"]] for e in batch],
            )
            state["steps"].append(step)
            save(run / f"step-{i:02d}.json", step)
            log("updated", arm=arm, **{k: v for k, v in step.items() if k != "ids"})
            if i in (1, 8, SCHEDULE):
                checkpoint(tr, arm, i, state, run)
        assert len(state["steps"]) == state["step"] == SCHEDULE
        if not state["sampler"]:
            checkpoint(tr, arm, SCHEDULE, state, run, "sampler")
        evaluate(tr, run, arm)
        save(dest / "done.json", state)
    except BaseException:
        s.close("errored").result(timeout=60)
        raise
    else:
        s.close("success").result(timeout=90)


if __name__ == "__main__":
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verified = verify()
        for arm in CONFIG["arms"]:
            work(arm)
        log("complete", storage=storage(0))
