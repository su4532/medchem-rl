"""Compare a frozen JESSE 2 Mini checkpoint and base model on a separate RORγ pool."""
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "output/jesse-2-mini-rorgamma-heldout"))
import evaluate as prior

rl, route = prior.rl, prior.route
POOLS = {
    "86": ("bindingdb_patents_62083dda64d75e3f__acfda7b9de9d", 24, 1, (840108000, 840109000)),
    "76": ("bindingdb_patents_62083dda64d75e3f__a8a12d72ebac", 21, 1, (840208000, 840209000)),
    "66": ("bindingdb_patents_2be92c1081f010a9__6347830dde5f", 18, 8, (840308000, 840309000)),
}


def load_graph(source):
    graph_path = Path(source["graph_path"])
    assert rl.digest(graph_path) == source["graph_sha256"]
    return rl.read(graph_path)


def prepare(pool):
    environment, budget, elite_count, seeds = POOLS[pool]
    training_row, training_graph, _, checkpoint = prior.trained.prepare()
    manifest = rl.read(prior.MANIFEST)["environments"]
    canonical = environment in manifest
    if canonical:
        receipt = manifest[environment]
        graph = load_graph(receipt)
        row_path = Path(receipt["input_path"])
        assert rl.digest(row_path) == receipt["input_sha256"]
        row = rl.read(row_path)
        context_source = row_path.parent / "sequence-receipt.private.json"
    else:
        receipt = rl.read(OUT / "candidate-66.json")
        graph = load_graph(receipt)
        reference = manifest[prior.ENVIRONMENT]
        base_path = Path(reference["input_path"])
        assert rl.digest(base_path) == reference["input_sha256"]
        reference_graph = load_graph(reference)
        assert graph["metadata"]["source_metadata"]["assay_key"] == reference_graph["metadata"]["source_metadata"]["assay_key"]
        assert graph["metadata"]["source_metadata"]["document"] == reference_graph["metadata"]["source_metadata"]["document"]
        context_source = base_path.parent / "sequence-receipt.private.json"
        row = dict(rl.read(base_path), environment_id=environment, path=str(receipt["graph_path"]),
                   sha256=receipt["graph_sha256"], start_id=receipt["start_id"],
                   id_key=hashlib.sha256(f"gap95:{environment}".encode()).hexdigest(),
                   total_budget=budget + 1, additional_budget=budget)
    assert row["environment_id"] == graph["environment_id"] == environment
    assert row["additional_budget"] == budget and row["total_budget"] == budget + 1
    assert row["provenance_group"] != training_row["provenance_group"]
    assert len(graph["nodes"]) == int(pool)
    assert not {node["smiles"] for node in graph["nodes"]}.intersection(
        node["smiles"] for node in training_graph["nodes"])
    protein = row["public_context"]["assayed_protein"]
    assert protein["chains"] == training_row["public_context"]["assayed_protein"]["chains"]
    episode = rl.Episode(row, graph)
    assert episode.score()["elite_count"] == elite_count and episode.score()["elite_recovered"] == 0
    prompt = prior.choice_for(route.observation(episode), [], True)
    assert not prompt.prefill and len(prompt.legal) == len(episode.frontier())
    plan = dict(source=checkpoint, environment=environment, canonical=canonical, compounds=int(pool),
                total_elites=elite_count, graph_sha256=receipt["graph_sha256"],
                input_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),
                training_environment=training_row["environment_id"], arms=["untrained", "overfit"],
                seeds=list(seeds), added_assay_budget=budget, temperature=prior.TEMPERATURE,
                reasoning_effort=route.EFFORT, output_cap=route.CAP, prompt="numbered, no prefill",
                sequence_receipt=str(context_source.relative_to(ROOT)),
                sequence_receipt_sha256=rl.digest(context_source),
                source_sha256=rl.digest(__file__), evaluator_sha256=rl.digest(prior.__file__),
                first_prompt_sha256=hashlib.sha256(",".join(map(str,prompt.ids)).encode("ascii")).hexdigest())
    return row, graph, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", choices=POOLS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    directory = OUT / args.pool
    directory.mkdir(exist_ok=True)
    prior.OUT = route.OUT = directory
    prior.SEEDS = POOLS[args.pool][-1]
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "report.json").exists():
            return
        row, graph, plan = prepare(args.pool)
        receipt = directory / "preflight.json"
        if not args.run:
            rl.save(receipt, plan)
            return
        assert rl.read(receipt) == plan
        try:
            asyncio.run(prior.run(row, graph, plan))
        except Exception as exc:
            route.status("interrupted", reason=str(exc), error_type=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
