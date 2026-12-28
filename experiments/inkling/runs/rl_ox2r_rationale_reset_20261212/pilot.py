"""Pilot a completed model rationale as part of a replayed assay state."""
import asyncio
from collections import Counter
import fcntl
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean
import time

import tinker

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OUT = ROOT / "results"
PRIOR = WORK / "rl_cross_target_budgets_20261211"
spec = spec_from_file_location("prior_train10", PRIOR / "train10.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)

SEEDS = list(range(847760000, 847760008))


def prepare():
    plan = prior.read(PRIOR / "results/train10/plan.json")
    saved = plan["cases"]["OX2R"]
    assert saved["split"] == "train"
    item = prior.read(prior.CANONICAL / "manifest.private.json")["environments"][saved["environment_id"]]
    ipath, gpath = (Path(item[key]) for key in ("input_path", "graph_path"))
    assert prior.digest(ipath) == saved["input_sha256"] and prior.digest(gpath) == saved["graph_sha256"]
    raw = gpath.read_bytes()
    graph = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    row = dict(prior.read(ipath), prefix_actions=[], total_budget=6, additional_budget=5, budget_percent=10)
    cfg = dict(plan["config"], display_name="OX2R rationale as rollout context")
    assert cfg["model"] == prior.FREE_MODEL
    prior.engine.ROOT = ROOT
    prior.engine.OUT = OUT
    backend = prior.Backend(cfg, prior.engine.Meter(cfg))
    source = PRIOR / "results/train10/eval/base/OX2R/sample-01/turn-000.json.gz"
    from provider import read_trace
    trace = read_trace(source)
    assert trace["behavior_version"] == prior.FREE_MODEL and trace["assay_committed"]
    action = trace["action"]
    assert action["compound_id"] == 12
    start = prior.Episode(row, graph)
    _, starting_prompt, _ = prior.render(backend.renderer, prior.observation(start, (), cfg["contract"]), cfg)
    assert starting_prompt.to_ints() == trace["input_ids"]
    with_history = dict(row, prefix_actions=[action])
    reset = prior.Episode(with_history, graph)
    assert reset.measured[:-1] == start.measured and reset.score()["new_elites"] == 0
    obs = prior.observation(reset, (), cfg["contract"])
    assert obs["measurements_remaining"] == 4 and obs["measurements_used"] == 2
    assert obs["prior_decisions"] == [{"rationale": action["rationale"]}]
    messages, prompt, _ = prior.render(backend.renderer, obs, cfg)
    prior.save(OUT / "reset-prompt.json", dict(messages=messages, tokens=prompt.to_ints()))
    elites = prior.elite_nodes(start)
    opened = (set(reset.frontier()) - set(start.frontier())) & elites
    assert len(opened) == 2 and reset.measured[-1] not in elites
    record = dict(
        settings=cfg, seeds=SEEDS, original_new_assays=5, continuation_new_assays=4,
        archived_action=action, source=str(source.relative_to(WORK)), source_sha256=prior.digest(source),
        runner_sha256=prior.digest(__file__), input_sha256=prior.digest(ipath), graph_sha256=prior.digest(gpath),
        newly_accessible_elites=len(opened), starting_elites=reset.score()["elite_recovered"],
        scope="One OX2R training environment. The assisted arm fixes the first action and its rationale."
    )
    path = OUT / "plan.json"
    if path.exists():
        assert prior.read(path) == record
    prior.save(path, record)
    return backend, row, with_history, graph


async def run():
    backend, row, reset, graph = prepare()
    sampler_service = tinker.ServiceClient(display_name=backend.config["display_name"])
    success = False
    try:
        raw = await backend.meter.wait(sampler_service.create_sampling_client(base_model=prior.FREE_MODEL))
        sampler = backend.limit(raw)
        arms = {}
        for label, case in (("rationale_reset", reset), ("original_start", row)):
            prior.save(OUT / "progress.json", dict(phase=label, at=time.time()))
            scores, traces = await backend.batch(sampler, OUT / label, SEEDS, prior.FREE_MODEL, case, graph)
            advantages, _ = prior.turn_advantages(scores, traces, assignment="reward_to_go")
            arms[label] = dict(
                new_elites=[x["new_elites"] for x in scores],
                counts=dict(Counter(str(x["new_elites"]) for x in scores)),
                mean_new_elites=mean(x["new_elites"] for x in scores),
                mean_recall_percent=mean(x["elite_recall_percent"] for x in scores),
                nonzero_advantage_turns=sum(a != 0 for lane in advantages for a in lane),
                remaining_new_assays=case["total_budget"]-1-len(case["prefix_actions"]),
                terminations=dict(Counter(x["termination"] for x in scores)),
            )
        prior.save(OUT / "report.json", dict(status="complete", arms=arms,
            scope="Matched seed diagnostic. Fixing the first assay changes both the observed state and its rationale."))
        prior.save(OUT / "progress.json", dict(phase="complete", at=time.time()))
        success = True
    finally:
        await asyncio.wait_for(sampler_service.close("success" if success else "errored"), timeout=30)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "report.json").exists():
            asyncio.run(run())
