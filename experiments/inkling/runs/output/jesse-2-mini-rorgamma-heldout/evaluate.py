"""Evaluate a frozen RORγ adapter on a separate canonical ThermoFluor assay."""
import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path
from statistics import mean
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "rl_rorgamma_late_prefix_sft_20261209"))
import route_confirm_perfect as trained

route, rl, tinker = trained.route, trained.rl, trained.tinker
choice_for = trained.trained.numbered.choice_for
MANIFEST = ROOT / "research/2026-12-07-canonical-patent-audit/canonical-revision-124-20261207/manifest.private.json"
ENVIRONMENT = "bindingdb_patents_2be92c1081f010a9__e81757f544af"
SEEDS = (840008000, 840009000)
TEMPERATURE = 0.2


def prepare():
    training_row, training_graph, _, checkpoint = trained.prepare()
    source = rl.read(MANIFEST)["environments"][ENVIRONMENT]
    graph_path, row_path = Path(source["graph_path"]), Path(source["input_path"])
    assert rl.digest(graph_path) == source["graph_sha256"]
    assert rl.digest(row_path) == source["input_sha256"]
    row, graph = rl.read(row_path), rl.read(graph_path)
    assert row["environment_id"] == graph["environment_id"] == ENVIRONMENT
    assert row["provenance_group"] != training_row["provenance_group"]
    assert row["additional_budget"] == 23 and row["total_budget"] == 24
    assert len(graph["nodes"]) == 80
    assert not {node["smiles"] for node in graph["nodes"]}.intersection(
        node["smiles"] for node in training_graph["nodes"])
    protein = row["public_context"]["assayed_protein"]
    assert protein["chains"] == training_row["public_context"]["assayed_protein"]["chains"]
    ep = rl.Episode(row, graph)
    assert ep.score()["elite_count"] == 2 and ep.score()["elite_recovered"] == 0
    choice = choice_for(route.observation(ep), [], True)
    assert len(choice.legal) == len(ep.frontier()) and not choice.prefill
    original = trained.rl.read(trained.OUT / "verification.json")
    assert set(SEEDS).isdisjoint(run["seed"] for run in original["runs"])
    receipt = dict(source=checkpoint, environment=ENVIRONMENT, graph_sha256=source["graph_sha256"],
                   row_sha256=source["input_sha256"], environment_source=str(MANIFEST.relative_to(ROOT)),
                   training_environment=training_row["environment_id"], arms=["untrained", "overfit"],
                   seeds=list(SEEDS), added_assay_budget=row["additional_budget"], temperature=TEMPERATURE,
                   reasoning_effort=route.EFFORT, output_cap=route.CAP, prompt="numbered; no prefill",
                   source_sha256=rl.digest(__file__),
                   first_prompt_sha256=hashlib.sha256(",".join(map(str, choice.ids)).encode("ascii")).hexdigest())
    return row, graph, receipt


async def rollout(sampler, version, row, graph, label, seed):
    ep = rl.Episode(row, graph)
    directory = OUT / "rollouts" / label / str(seed)
    runs = []
    while not ep.terminal:
        step = len(ep.measured)
        feedback = []
        for attempt in range(1, 4):
            obs = route.observation(ep)
            if feedback:
                obs["correction_feedback"] = feedback
            prompt = choice_for(obs, [], True)
            assert not prompt.prefill
            call_seed = seed + step + (attempt - 1)*1000
            folder = directory / f"assay-{step:02d}" / f"attempt-{attempt}"
            sample, = await rl.collect(sampler, prompt, [call_seed], version, folder)
            record = trained.trained.evaluation.record_for(sample, step, attempt)
            record["source"] = str((folder / f"{call_seed}.json").relative_to(OUT))
            runs.append(record)
            if sample["failure"] == "output_limit":
                ep.ending = "output_limit"
                break
            if sample["picked"] is not None:
                ep.step(rl.parse(sample["text"]))
                break
            feedback.append(dict(error=sample["failure"], remaining_corrections=3-attempt))
        else:
            ep.ending = "protocol_failure"
        rl.save(directory / "progress.json", dict(assays=len(ep.measured)-1, terminal=ep.terminal, score=ep.score()))
    score = ep.score()
    result = dict(arm=label, seed=seed, assays_used=len(ep.measured)-1, score=score, records=runs,
                  thinking_turns=sum(r["has_reasoning_text"] and r["compound"] is not None for r in runs))
    rl.save(directory / "summary.json", result)
    return result


async def run(row, graph, setup):
    started = time.monotonic()
    route.OUT = OUT
    rest = tinker.RestClient()
    capabilities = await rl.wait(rest.get_server_capabilities())
    if rl.FREE_MODEL not in str(capabilities):
        raise RuntimeError("The configured free model is unavailable")
    search = tinker.types.SessionSearchRequest(owner=tinker.types.AccessibleSearchOwner(),
        statuses=[tinker.types.ActiveSessionStatusQuery()], limit=100)
    sessions = await rl.wait(rest.search_sessions(search))
    if sessions.next_cursor is not None:
        raise RuntimeError("Unable to verify active trainers")
    for session in sessions.sessions:
        info = await rl.wait(rest.get_session(session.session_id))
        if info.training_run_ids:
            raise RuntimeError("Another Tinker trainer is already active")
    # The evaluation restores existing weights and publishes an ephemeral snapshot.
    # It does not create a durable checkpoint.
    service = tinker.ServiceClient(display_name="RORgamma held-out paired checkpoint evaluation")
    success = False
    try:
        route.status("restoring-frozen-weights")
        trainer = await rl.wait(service.create_training_client_from_state(setup["source"]))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        overfit = await rl.wait(trainer.save_weights_and_get_sampling_client())
        untrained = await rl.wait(service.create_sampling_client(base_model=rl.FREE_MODEL))
        rl.C["temperature"] = TEMPERATURE
        route.status("evaluating", pairs=len(SEEDS), assay_budget=row["additional_budget"])
        evaluations = await asyncio.gather(
            *(rollout(sampler, version, row, graph, label, seed)
              for label, sampler, version in [("untrained", untrained, rl.FREE_MODEL),
                                               ("overfit", overfit, setup["source"])]
              for seed in SEEDS))
        means = {label: mean(e["score"]["elite_recall_percent"] for e in evaluations if e["arm"] == label)
                 for label in setup["arms"]}
        pairs = [{"seed": seed, **{e["arm"]:e["score"]["elite_recovered"] for e in evaluations if e["seed"] == seed}}
                 for seed in SEEDS]
        rl.save(OUT / "report.json", dict(plan=setup, evaluations=evaluations, mean_elite_recall_percent=means, pairs=pairs,
                change_percentage_points=means["overfit"]-means["untrained"], seconds=time.monotonic()-started))
        route.status("complete", pairs=len(SEEDS))
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"), 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "report.json").exists():
            return
        row, graph, setup = prepare()
        receipt = OUT / "preflight.json"
        if not args.run:
            rl.save(receipt, setup)
            return
        assert rl.read(receipt) == setup
        route.OUT = OUT
        try:
            asyncio.run(run(row, graph, setup))
        except Exception as exc:
            route.status("interrupted", reason=str(exc), error_type=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
