"""RLOO with exact categorical score-function derivatives. No teacher or demonstration labels."""

from policy import *
import traceback

OPT = dict(
    learning_rate=CONFIG["learning_rate"],
    beta1=0.9,
    beta2=0.999,
    eps=1.0e-8,
    weight_decay=0.0,
    grad_clip_norm=1.0,
)


def derivatives(paths, specs, dest):
    n = CONFIG["rollouts"]
    assert len(specs) == len(paths) == 4 * n
    gradient = []
    stats = []
    records = []
    for j, (path, (w, mask, seed)) in enumerate(zip(paths, specs)):
        assert w["name"] == path["name"] and path["seed"] == seed and not mask
        assert w["private"]["family"] in TRAIN and w["budget"] == len(path["h"]) == 21
        elites = set(w["elite"])
        h = [w["first"]]
        group = paths[j // n * n : j // n * n + n]
        for k in range(20):
            f = Path(dest) / f"{k:02d}" / f"{j:03d}.json.gz"
            r = read(f)
            assert r["h"] == h and r["input"] == act_input(w, h, False)
            assert r["action"] == choose(r) == path["h"][k + 1]
            h = apply(w, h, r["action"])
            # Suffix counts AFTER the state, including the current action.
            gains = [len(set(s["h"][k + 1 :]) & elites) / len(elites) for s in group]
            rtg = gains[j % n]
            adv = rtg - (sum(gains) - rtg) / (n - 1)
            p = soft(r["output"]["lp"])
            weights = -p.copy()
            weights[r["input"]["menu"].index(r["action"])] += 1
            weights *= adv / CONFIG["temperature"]
            assert abs(weights.sum()) < 1.0e-8 and np.isfinite(weights).all()
            records.append(
                dict(path=str(f), advantage=adv, rtg=rtg, weights=weights.tolist())
            )
            if abs(adv) < 1.0e-10 or len(p) == 1:
                continue
            b = r["input"]
            gradient.append((datum(b["tokens"], b["options"], weights.tolist()), p))
            stats.append(float(abs(adv)))
        assert abs(score(w, h) - path["recall"]) < 1.0e-9
    assert len(gradient) > 0
    pin(Path(dest) / "gradient.json.gz", records)
    return gradient, dict(
        active=len(gradient),
        tokens=sum(z.model_input.length for z, _ in gradient),
        advantage=float(np.mean(stats)),
        recall=float(np.mean([p["recall"] for p in paths])),
    )


def update(tr, grad, dest, step):
    # Accumulate a single optimizer update over all nonzero contributions.
    batches = []
    current = []
    budget = 0
    for d, p in grad:
        if current and budget + d.model_input.length > 45000:
            batches.append(current)
            current = []
            budget = 0
        current.append((d, p))
        budget += d.model_input.length
    if current:
        batches.append(current)
    tasks = []
    for batch in batches:
        tasks.append(
            tr.forward_backward([d for d, p in batch], loss_fn="cross_entropy")
        )
    log("backward_submitted", step=step, chunks=len(tasks))
    tv = []
    for i, (batch, f) in enumerate(zip(batches, tasks)):
        res = f.result(timeout=1100)
        assert len(res.loss_fn_outputs) == len(batch)
        # Preserve dense server tensors verbatim in compressed binary for replay.
        arrays = {}
        for j, (o, (d, p)) in enumerate(zip(res.loss_fn_outputs, batch)):
            for key, value in o.items():
                a = value.to_numpy()
                arrays[f"{j}_{key}"] = a
            observed = o["logprobs"].to_numpy()[-1]
            assert len(observed) == len(p) and np.all(np.isfinite(observed))
            tv.append(float(np.abs(soft(observed) - p).sum() / 2))
        np.savez_compressed(dest / f"backward-{i}.npz", **arrays)
        write(
            dest / f"backward-{i}.json",
            dict(metrics=res.metrics, rows=len(batch), kind=res.loss_fn_output_type),
        )
        log(
            "backward_complete",
            step=step,
            chunk=i,
            mean_tv=float(np.mean(tv)),
            max_tv=max(tv),
        )
    if not np.isfinite(tv).all() or np.mean(tv) > 0.08:
        raise RuntimeError("Sampler and trainer diverged before the optimizer step")
    write(
        dest / "pending.json",
        dict(step=step, id=tr.model_id, time=utc(), optimizer=OPT),
    )
    opt = tr.optim_step(tinker.AdamParams(**OPT)).result(timeout=1000)
    raw = opt.model_dump(mode="json")
    write(dest / "optimizer.json", raw)
    norm = raw["metrics"]["unclipped_grad_l2:mean"]
    assert math.isfinite(norm) and norm > 0
    log("updated", step=step, norm=norm, mean_tv=float(np.mean(tv)), max_tv=max(tv))
    return dict(
        model=tr.model_id,
        step=step,
        norm=norm,
        mean_tv=float(np.mean(tv)),
        max_tv=max(tv),
    )


def checkpoint(tr, step, state, folder, sampler=False):
    access = check()
    kind = "sampler" if sampler else "training"
    fn = tr.save_weights_for_sampler if sampler else tr.save_state
    name = "transfer-rl-" + str(step)
    log("saving", step=step, kind=kind)
    response = fn(
        name,
        ttl_seconds=604800 if step == CONFIG["steps"] else 86400,
        user_metadata={"experiment": D.name, "step": str(step)},
    ).result(timeout=800)
    write(folder / f"{kind}-{step}.json", response.model_dump(mode="json"))
    assert response.path.startswith("tinker://" + tr.model_id + "/")
    state[kind] = response.path
    write("resume.json", state)
    log("checkpoint", step=step, kind=kind, path=response.path)


def train(s, data):
    state = (
        read("resume.json")
        if Path("resume.json").exists()
        else dict(steps=[], training=None, sampler=None)
    )
    if state["sampler"]:
        return state
    if state["training"]:
        tr = s.create_training_client_from_state_with_optimizer(
            state["training"], base_model=FREE
        ).result(timeout=500)
    else:
        tr = s.create_lora_training_client(
            base_model=FREE,
            rank=CONFIG["rank"],
            seed=CONFIG["lora_seed"],
            train_attn=True,
            train_mlp=True,
            train_unembed=False,
        ).result(timeout=500)
    folder = D / "sessions" / tr.model_id.replace(":", "-")
    info = tr.get_info().model_dump(mode="json")
    write(folder / "info.json", info)
    assert info["model_data"]["model_name"] == FREE and info["lora_rank"] == 8
    log("opened_rl", model_id=tr.model_id, step=len(state["steps"]))
    for i in range(len(state["steps"]), CONFIG["steps"]):
        if i == 0:
            with open("initial.lock", "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
            data_dir = Path("train/00")
            paths = read(data_dir / "paths.json")
        else:
            # Rollouts after restore are kept separately to avoid mixing model snapshots.
            data_dir = folder / f"train-{i:02d}"
            log("sampling_sync", step=i)
            sc = tr.save_weights_and_get_sampling_client().result(timeout=700)
            paths = rollout(sc, train_specs(data, i), data_dir, f"training-{i + 1}")
        gradient, stats = derivatives(paths, train_specs(data, i), data_dir)
        log("gradient", step=i + 1, **stats)
        dest = folder / f"update-{i + 1:02d}"
        dest.mkdir()
        outcome = update(tr, gradient, dest, i + 1)
        state["steps"].append(
            dict(
                **stats,
                **outcome,
                evidence=str(
                    data_dir.relative_to(D) if data_dir.is_absolute() else data_dir
                ),
            )
        )
        write(dest / "stats.json", state["steps"][-1])
        if i + 1 in (1, 3, 6):
            checkpoint(tr, i + 1, state, folder)
    assert len(state["steps"]) == CONFIG["steps"]
    checkpoint(tr, CONFIG["steps"], state, folder, sampler=True)
    return state


def main():
    guard = lock("train")
    data = setup()
    pin(
        "optimizer-plan.json",
        dict(
            hash=digest("train.py"),
            initial=digest("initial.py"),
            optimizer=OPT,
            config=digest("config.json"),
        ),
    )
    log("training_start", access=check())
    s = tinker.ServiceClient(
        display_name="Synthetic transfer | 6 RLOO updates | full frontier",
        user_metadata={"experiment": D.name},
    )
    try:
        state = train(s, data)
        log("begin_transfer", path=state["sampler"])
        sc = s.create_sampling_client(
            model_path=state["sampler"], base_model=FREE
        ).result(timeout=700)
        rollout(sc, eval_specs(data), "trained", "trained")
    except BaseException:
        log("interrupted", details=traceback.format_exc()[-650:])
        s.close("errored").result(timeout=120)
        raise
    else:
        s.close("success").result(timeout=120)
    log("transfer_done")


if __name__ == "__main__":
    main()
