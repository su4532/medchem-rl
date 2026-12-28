"""Paired transfer pilot of the frozen RORγ adapter on two human targets."""
import argparse
import asyncio
import fcntl
import gzip
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "output/jesse-2-mini-rorgamma-transfer"))
import confirm_66 as checker

prior, rl, route, tinker = checker.prior, checker.rl, checker.route, checker.prior.tinker
TARGETS = {
    "cats": ("GC4_CatS_f2046a8fb04a__693632996641", 8, 842010000),
    "pde10a": ("bindingdb_patents_0b30d535e0cc6cc1__40b68a4dc1ba", 4, 842110000),
}
BUDGET = 18
ARMS = ("untrained", "overfit")


def graph_from(receipt):
    path = Path(receipt["graph_path"])
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == receipt["graph_sha256"]
    return json.loads(gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload)


def prepare():
    training_row, training_graph, _, checkpoint = prior.trained.prepare()
    manifest = rl.read(prior.MANIFEST)["environments"]
    training_smiles = {node["smiles"] for node in training_graph["nodes"]}
    cases = {}
    for label, (environment, min_assays, first_seed) in TARGETS.items():
        receipt = manifest[environment]
        graph = graph_from(receipt)
        row_path = Path(receipt["input_path"])
        assert rl.digest(row_path) == receipt["input_sha256"]
        row = rl.read(row_path)
        row.update(additional_budget=BUDGET, total_budget=BUDGET+1,
                   budget_percent=100*(BUDGET+1)/len(graph["nodes"]))
        assert row["environment_id"] == graph["environment_id"] == environment
        assert row["provenance_group"] != training_row["provenance_group"]
        assert not training_smiles.intersection(node["smiles"] for node in graph["nodes"])
        protein = row["public_context"]["assayed_protein"]
        assert protein["chains"] and protein["chains"] != training_row["public_context"]["assayed_protein"]["chains"]
        episode = rl.Episode(row, graph)
        assert episode.score()["elite_count"] == 4 and episode.score()["elite_recovered"] == 0
        choice = prior.choice_for(route.observation(episode), [], True)
        assert not choice.prefill and len(choice.legal) == len(episode.frontier())
        sequence_receipt = row_path.parent/"sequence-receipt.private.json"
        plan = dict(source=checkpoint, environment=environment, target=row["target"], compounds=len(graph["nodes"]),
                    total_elites=4, graph_sha256=receipt["graph_sha256"],
                    canonical_input_sha256=receipt["input_sha256"], added_assay_budget=BUDGET,
                    minimum_assays_for_all_elites=min_assays, seeds=[first_seed+10000*i for i in range(4)],
                    arms=list(ARMS), temperature=prior.TEMPERATURE, reasoning_effort=route.EFFORT,
                    output_cap=route.CAP, prompt="numbered, no prefill", start_id=row["start_id"],
                    training_environment=training_row["environment_id"],
                    protein_context=protein["construct"], sequence_receipt_sha256=rl.digest(sequence_receipt),
                    first_prompt_sha256=hashlib.sha256(",".join(map(str,choice.ids)).encode("ascii")).hexdigest())
        cases[label] = row, graph, plan
    return cases


def evaluator_for(label):
    # Each evaluator holds its own output path, while both share the same samplers.
    spec = spec_from_file_location(f"rollouts_{label}", prior.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT/label
    return module


def summarize(label, row, graph, plan, results):
    checker.OUT = OUT/label
    results_by_pair = {(run["seed"],run["arm"]):run for run in results}
    assert len(results_by_pair) == len(results) == 2*len(plan["seeds"])
    scores = []
    for seed in plan["seeds"]:
        base, fitted = (results_by_pair[seed,arm] for arm in ARMS)
        x, y = (checker.audit(row,graph,plan,r) for r in (base,fitted))
        common = min(base["assays_used"],fitted["assays_used"])
        scores.append(dict(seed=seed, untrained=x[-1], overfit=y[-1], untrained_assays=base["assays_used"],
                           overfit_assays=fitted["assays_used"], matched_assays=common,
                           matched_untrained=x[common], matched_overfit=y[common],
                           untrained_termination=base["score"]["termination"],
                           overfit_termination=fitted["score"]["termination"]))
    scale = 100/plan["total_elites"]
    means = {arm:scale*mean(score[arm] for score in scores) for arm in ARMS}
    report = dict(plan=plan, evaluations=results, verified_pairs=scores, mean_elite_recall_percent=means,
                  gain_percentage_points=means["overfit"]-means["untrained"],
                  matched_assay_gain_percentage_points=scale*mean(
                      x["matched_overfit"]-x["matched_untrained"] for x in scores))
    rl.save(OUT/label/"report.json",report)
    return report


async def run(cases):
    route.OUT = OUT
    rest = tinker.RestClient()
    capabilities = await rl.wait(rest.get_server_capabilities())
    assert rl.FREE_MODEL in str(capabilities)
    search = tinker.types.SessionSearchRequest(owner=tinker.types.AccessibleSearchOwner(),
        statuses=[tinker.types.ActiveSessionStatusQuery()],limit=100)
    sessions = await rl.wait(rest.search_sessions(search))
    if sessions.next_cursor is not None:
        raise RuntimeError("Unable to verify active trainers")
    for session in sessions.sessions:
        info = await rl.wait(rest.get_session(session.session_id))
        if info.training_run_ids:
            raise RuntimeError("Another Tinker trainer is already active")
    started = time.monotonic()
    service = tinker.ServiceClient(display_name="JESSE 2 Mini unrelated target transfer pilot")
    success = False
    try:
        route.status("restoring-frozen-weights")
        checkpoint = next(iter(cases.values()))[2]["source"]
        trainer = await rl.wait(service.create_training_client_from_state(checkpoint))
        assert trainer.get_info().model_data.model_name == rl.FREE_MODEL
        samplers = {
            "overfit": (await rl.wait(trainer.save_weights_and_get_sampling_client()),checkpoint),
            "untrained": (await rl.wait(service.create_sampling_client(base_model=rl.FREE_MODEL)),rl.FREE_MODEL),
        }
        rl.C["temperature"] = prior.TEMPERATURE
        limits = {"untrained":asyncio.Semaphore(8),"overfit":asyncio.Semaphore(6)}

        async def target_report(label,row,graph,plan):
            assert plan["source"] == checkpoint
            evaluator = evaluator_for(label)

            async def sample(arm,seed):
                async with limits[arm]:
                    sampler, version = samplers[arm]
                    return await evaluator.rollout(sampler,version,row,graph,arm,seed)

            results = await asyncio.gather(*(sample(arm,seed) for seed in plan["seeds"] for arm in ARMS))
            return summarize(label,row,graph,plan,results)

        route.status("evaluating", targets=list(cases), pairs_per_target=4, assay_budget=BUDGET)
        results = await asyncio.gather(*(target_report(label,*case) for label,case in cases.items()))
        rl.save(OUT/"report.json",dict(targets=dict(zip(cases,results)),seconds=time.monotonic()-started))
        route.status("complete", targets=list(cases))
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"),30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = prepare()
        plan = dict(source_sha256=rl.digest(__file__), evaluator_sha256=rl.digest(prior.__file__),
                    targets={label:case[2] for label,case in cases.items()})
        preflight = OUT/"preflight.json"
        if not args.run:
            rl.save(preflight,plan)
        elif not (OUT/"report.json").exists():
            assert rl.read(preflight) == plan
            route.OUT = OUT
            try:
                asyncio.run(run(cases))
            except Exception as exc:
                route.status("interrupted", reason=str(exc), error_type=type(exc).__name__)
                raise
