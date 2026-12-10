"""Compare retrospective nearest-neighbor predictions on the Human TLR9 IC50 pilot."""

import argparse
from collections import defaultdict
import json
from math import log10
from pathlib import Path
from statistics import median

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from leakage_ablations.assay_recall import score, sha256
from leakage_ablations.assay_requests import sample_digest
from leakage_ablations.assay_run import validated_jobs, write_json
from leakage_ablations.compare_assay_context import endpoint_kind, source_path, SCREEN_SHA256
from leakage_ablations.prepare_figure4 import SOURCES, exact
from leakage_ablations.report_figure4 import MODELS, collect
from pilot.medchem_env.graph import canonical_structure


TARGET = "Human TLR9"


def read(path):
    return json.loads(path.read_bytes())


def molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid normalized structure in the frozen archive")
    return mol


def run(panel, experiment, references):
    manifest = (panel / "manifest.json").read_bytes()
    screen = (experiment / "baseline-candidate-screen.private.json").read_bytes()
    sample = read(experiment / "evaluation/sample.private.json")
    original = read(experiment / "evaluation/requests.json")
    if (sha256(manifest) != sample["panel_sha256"] or sha256(screen) != SCREEN_SHA256
            or original["sample_sha256"] != sample_digest(sample)):
        raise ValueError("Panel, candidate screen or sample differs from the frozen inputs")
    test_view, target, endpoint, organism = SOURCES[TARGET]
    test_ids = {row["node_id"] for row in sample["records"].values()}
    test_groups = {row["provenance_group"] for row in sample["records"].values()}
    prompts = {key: molecule(json.loads(messages[1]["content"])["smiles"])
               for key, messages in validated_jobs(original, 50)}
    exclude_structures = {canonical_structure(mol) for mol in prompts.values()}
    metadata = {row["environment_id"]: row for row in json.loads(screen)["candidates"]}
    by_structure = defaultdict(list)
    fingerprints = {}
    source_groups = set()
    verified_views = {}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    for row in json.loads(manifest)["environments"]:
        view = row["environment_id"]
        if row["provenance_group"] in test_groups:
            continue
        meta = metadata[view]
        if meta["target"] != target or endpoint_kind(meta["endpoint"]) != endpoint_kind(endpoint):
            continue
        blob = (references / f"{view}.source.private.json").read_bytes()
        if ((source_path(meta), meta["sha256"]) != (row["source_path"], row["source_sha256"])
                or sha256(blob) != row["source_sha256"]):
            raise ValueError(f"Reference source changed for {view}")
        source = json.loads(blob)
        actual = source["metadata"]
        if actual["target"] != target or endpoint_kind(actual["endpoint"]) != endpoint_kind(endpoint):
            raise ValueError(f"Reference assay metadata differs for {view}")
        if actual.get("organism") != organism:
            continue
        verified_views[view] = row["source_sha256"]
        source_groups.add(row["provenance_group"])
        for node in source["nodes"]:
            if node["id"] in test_ids or not exact(node["measurement"]):
                continue
            mol = molecule(node["smiles"])
            key = canonical_structure(mol)
            if key in exclude_structures:
                continue
            if key not in fingerprints:
                fingerprints[key] = generator.GetFingerprint(mol)
            by_structure[key].append(node["measurement"]["p_activity"])
    if not fingerprints:
        raise ValueError("No eligible same-target reference structures")
    keys = list(fingerprints)
    population = list(fingerprints.values())
    values = [median(by_structure[key]) for key in keys]
    paired = {"records": {key: value for key, value in sample["records"].items() if value["view_id"] == test_view}}
    predictions, similarities = {}, {}
    for key in paired["records"]:
        similarity = DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(prompts[key]), population)
        best = max(similarity)
        ties = [value for value, match in zip(values, similarity) if match == best]
        predictions[key] = median(ties)
        similarities[key] = {"max_similarity": best, "ties": len(ties)}

    results = {model: collect(original, sample, experiment / "results" / model, model)["predictions"]
               for model in MODELS}
    all_values = [value for records in by_structure.values() for value in records]
    methods = {"nearest_neighbor": predictions, "target_assay_median": dict.fromkeys(predictions, median(all_values))}
    for model, model_predictions in results.items():
        methods[model] = {key: model_predictions[key] for key in paired["records"] if key in model_predictions}
    metrics = {}
    for method, guesses in methods.items():
        result = score(paired, guesses)
        if result["exact_scored"] != len(paired["records"]):
            raise ValueError(f"{method} does not cover all ten test compounds")
        errors = [row["absolute_error"] for row in result["rows"]]
        metrics[method] = {**result, "within_threefold": sum(x <= log10(3) for x in errors),
                           "within_tenfold": sum(x <= 1 for x in errors)}
    return {
        "target": TARGET, "endpoint": "IC50", "test_view": test_view,
        "test_questions": len(paired["records"]), "sample_sha256": original["sample_sha256"],
        "reference_views": verified_views, "reference_groups": len(source_groups),
        "reference_exact_records": len(all_values), "reference_unique_structures": len(fingerprints),
        "rdkit_version": rdBase.rdkitVersion, "fingerprint": "Morgan radius 2, 2048 bits, with chirality",
        "ties": "Median of tied structures; each structure uses the median of its exact reference records",
        "excluded": "All five test source groups and any matching test compound ID or canonical structure",
        "similarities": similarities, "metrics": metrics,
    }


def plot(result, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, ax = plt.subplots(figsize=(6.1, 4), layout="constrained")
    for key, label, color, style in (
        ("nearest_neighbor", "Nearest neighbor", "#007b6a", "-"),
        ("target_assay_median", "Target-and-assay median", "#765789", "--"),
        ("qwen", "Qwen3.6-35B-A3B", "#266892", "-"),
        ("inkling", "Inkling 2 Mini", "#ac5525", "-"),
    ):
        errors = sorted(row["absolute_error"] for row in result["metrics"][key]["rows"])
        ax.step([0, *errors], [index / len(errors) for index in range(len(errors) + 1)],
                where="post", color=color, linestyle=style, linewidth=1.8, label=label)
    ax.axvline(log10(3), color="0.65", linestyle=":", linewidth=1)
    ax.axvline(1, color="0.65", linestyle=":", linewidth=1)
    ax.set(title=f"Human TLR9 IC50 | {result['test_questions']} compounds",
           xlabel="Absolute pActivity error (log10 units)", ylabel="Cumulative fraction",
           ylim=(0, 1.02), xlim=(0, None))
    ax.legend(loc="lower right", frameon=False)
    finish(figure, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("panel", "experiment", "references", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.panel, args.experiment, args.references)
    write_json(args.output, result)
    plot(result, args.output.with_suffix(""))
    print(json.dumps({name: {
        "mae": row["exact_view_macro_mae"], "within_threefold": row["within_threefold"],
        "within_tenfold": row["within_tenfold"],
    } for name, row in result["metrics"].items()}))


if __name__ == "__main__":
    main()
