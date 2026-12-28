"""Offline prompt preflight and bounded single-hop PPO / evaluation entry points.

A new research run owns a private output directory. The release contains no
account identifiers, existing optimizer state, or credentials.
"""

import argparse
import asyncio
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile

from panel import HERE, REPO, SOURCE, load_cases, protocol, require

if not __debug__:
    raise RuntimeError(
        "Run without Python optimization so all replay checks are active"
    )
STACK = HERE / "runs" / "rl_repeat40_450_20261227"
# Resolve the recorded experiment modules before importing the training stack.
# ruff: noqa: E402
sys.path.insert(0, str(STACK))
import pilot
import verify
import continue500
from shared import digest, pin, save, tinker, parent, orig, provider

require(
    Path(pilot.__file__).resolve().parent == STACK
    and verify.pilot is pilot
    and Path(provider.__file__).resolve().parent == SOURCE,
    "Wrong training stack",
)


def sources():
    paths = [Path(__file__).resolve(), HERE / "panel.py", HERE / "panel.json"]
    paths += [
        p
        for folder in (
            STACK,
            SOURCE,
            orig.ROOT,
            parent.ROOT,
            pilot.t.ROOT,
            Path(parent.engine.__file__).parent,
        )
        for p in folder.glob("*.py")
    ]
    return {str(p.relative_to(HERE)): digest(p) for p in sorted(set(paths))}


def prepare(out, protocol_data):
    cases = load_cases(protocol_data)
    # The original runner binds its meter and prompt renderer at module level.
    parent.engine.ROOT = parent.engine.OUT = orig.OUT = pilot.ROOT = out
    pilot.POLICY_NAMESPACE = "portable-repeat40"
    provider.observation = orig.observe
    cfg = dict(
        protocol_data["config"],
        display_name="LeadOptBench repeat40 pilot",
        target_updates=4,
        max_groups=8,
    )
    require(cfg["model"] == orig.BASE == provider.FREE_MODEL, "Unexpected model")
    require(protocol_data["repetition"] == pilot.repeat_cost.RULE, "Penalty drift")
    backend = parent.Backend(cfg, parent.engine.Meter(cfg))
    if not backend.owned_path.exists():
        save(backend.owned_path, [])
    backend.bounds = protocol_data["bounds"]
    backend.semaphore = asyncio.Semaphore(pilot.CAP)
    pilot.t.cost.verify_tokenizer(backend.renderer.tokenizer)
    for label, (row, graph) in cases.items():
        ep = parent.Episode(row, graph)
        obs = orig.observe(ep, (), cfg["contract"])
        require(not obs["prior_decisions"] and obs["measurements_used"] == 1, label)
        require(
            all(set(c) == {"compound_id", "smiles"} for c in obs["available_choices"]),
            label,
        )
        messages, prompt, _ = parent.render(backend.renderer, obs, cfg)
        path = out / "initial-prompts" / f"{label}.json"
        pin(path, dict(messages=messages, token_ids=prompt.to_ints()))
        require(
            digest(path) == protocol_data["initial_prompt_sha256"][label],
            f"Initial prompt changed for {label}",
        )
    return backend, cases


def train_plan(data, config, origin):
    return dict(
        stage=1,
        groups=8,
        groups_per_update=2,
        group_order=data["group_order"],
        group_seed0=data["group_seed0"],
        config=config,
        start=0,
        origin=origin,
        max_active_requests=32,
        bounds=data["bounds"],
        assay_budget_percent=20,
        pipeline_depth=4,
        repetition=data["repetition"],
        sources=sources(),
    )


def eval_seeds(data):
    names = list(data["cases"])
    start = data["seed_domains"]["evaluation"]
    return {
        label: [start + 32 * names.index(label) + i for i in range(8)]
        for label in data["heldout"]
    }


async def evaluate(backend, cases, data, out, model, width):
    """Keep the original two waves of 32 by default. Width 64 is opt-in."""
    backend.semaphore = asyncio.Semaphore(width)
    seeds = eval_seeds(data)
    held = data["heldout"]
    if model:
        await backend.connect(model)
        sampler = await backend.meter.wait(
            backend.training.save_weights_and_get_sampling_client(kind="snapshot")
        )
    else:
        caps = await backend.meter.wait(tinker.RestClient().get_server_capabilities())
        require(orig.BASE in str(caps), "Free model missing")
        backend.service = tinker.ServiceClient(display_name="LeadOptBench frozen base")
        sampler = await backend.meter.wait(
            backend.service.create_sampling_client(base_model=orig.BASE)
        )
    client = backend.limit(sampler)
    policy = model or orig.BASE
    for i in range(0, len(held), width // 8):
        results = await asyncio.gather(
            *(
                orig.collect(
                    backend, client, cases, data, label, "heldout", policy, seeds[label]
                )
                for label in held[i : i + width // 8]
            ),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
    summary = await orig.evaluate(
        backend,
        client,
        cases,
        data,
        {"heldout_targets": held},
        "heldout",
        policy,
        False,
    )
    root = out / "evaluation" / "heldout"
    for label in held:
        scores, lanes = [], []
        for j, seed in enumerate(seeds[label]):
            score, lane = verify.replay(
                backend, *cases[label], root / label / f"sample-{j:02d}", policy, seed
            )
            scores.append(score)
            lanes.append(lane)
        require(
            summary["targets"][label]
            == dict(
                policy=policy, episodes=scores, **orig.score_summary(scores, lanes)
            ),
            f"Replay failed for {label}",
        )
    result = continue500.aggregate(summary, held)
    pin(
        out / "verified.json",
        dict(
            metrics=result,
            summary_sha256=digest(root / "summary.json"),
            plan_sha256=digest(out / "plan.json"),
        ),
    )
    print(json.dumps(result, indent=2))


def check_run(out):
    if (out / "STOP").exists() or any(out.rglob("reject.json")):
        raise RuntimeError(
            "Stopped or rejected. Review the evidence before starting a new experiment."
        )


async def execute(args, out):
    data = protocol()
    check_run(out)
    backend, cases = prepare(out, data)
    if args.mode == "check":
        print(
            "Verified 18 prompt hashes, renderer channels, full legal routes and split identities."
        )
        return
    versions = {k: version(k) for k in data["runtime"]}
    require(
        all(versions[k].split("+")[0] == v for k, v in data["runtime"].items()),
        f"Restore the recorded packages before live use. Detected {versions}",
    )
    pin(out / "runtime.json", versions)
    origin = os.environ.get("INKLING_START_STATE") or None
    if origin:
        require(
            origin.startswith("tinker://") and "/weights/" in origin,
            "Supply a training checkpoint with optimizer state",
        )
    complete = False
    try:
        if args.mode == "train":
            plan = train_plan(data, backend.config, origin)
            pin(out / "plan.json", plan)
            if not (out / "verified.json").exists():
                # This bounded run keeps all four state saves on their original
                # seven-day lifetime. Never shorten or delete a caller's state.
                await pilot.run(backend, cases, plan, out, pilot.Status(), retire=None)
            verify.verify_records(out, backend, cases, plan)
            pilot.check_report(out)
        else:
            pin(
                out / "plan.json",
                dict(
                    mode="evaluate",
                    policy=origin or orig.BASE,
                    max_active_requests=args.width,
                    seeds=eval_seeds(data),
                    sources=sources(),
                    assay_budget_percent=20,
                    config=backend.config,
                ),
            )
            await evaluate(backend, cases, data, out, origin, args.width)
        complete = True
    finally:
        await pilot.close(backend, complete, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="check", choices=("check", "train", "evaluate")
    )
    parser.add_argument(
        "--live", action="store_true", help="Enable Tinker calls on the free route"
    )
    parser.add_argument(
        "--out", type=Path, help="Private directory outside this checkout"
    )
    parser.add_argument(
        "--width", type=int, choices=(32, 64), default=32, help="Evaluation only"
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "check":
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(execute(args, Path(tmp)))
        return
    if not args.live or not args.out or (args.mode == "train" and args.width != 32):
        parser.error(
            "Train/evaluate require --live and --out. Width 64 is evaluation only."
        )
    out = args.out.expanduser().resolve()
    require(not out.is_relative_to(REPO), "Keep evidence outside the Git checkout")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (out / "plan.json").exists() and any(
            child.name
            not in {
                "run.lock",
                "initial-prompts",
                "runtime.json",
                "STOP",
                "owned-checkpoints.json",
            }
            for child in out.iterdir()
        ):
            raise RuntimeError("Choose a new directory or restore the original plan")
        asyncio.run(execute(args, out))


if __name__ == "__main__":
    main()
