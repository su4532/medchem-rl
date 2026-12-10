"""Build and score the three-environment Figure 4 reference-baseline follow-up."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from leakage_ablations.assay_recall import score, sha256
from leakage_ablations.assay_requests import FIGURE4_FOLLOWUP_SCHEMA, FIGURE4_FOLLOWUP_VIEWS, SYSTEM, sample_digest
from leakage_ablations.assay_run import validated_jobs, write_json
from leakage_ablations.compare_assay_context import SCREEN_SHA256, endpoint_kind, source_path
from leakage_ablations.figure4_no_structure import compare, plot, prepare, read
from leakage_ablations.prepare_figure4 import exact


SEED = 20261208
VIEWS = {
    "Human PDE10A": ("bindingdb_articles_e9335a0f93df3e7c__efe7e798db70",
                     "cAMP and cAMP-inhibited cGMP 3',5'-cyclic phosphodiesterase 10A"),
    "Human GSK3B": ("bindingdb_patents_54d3b0d66615e7e5__c5df3a76b3c1",
                    "Glycogen synthase kinase-3 beta"),
    "Human ROR-gamma": ("bindingdb_patents_62083dda64d75e3f__a8a12d72ebac",
                       "Nuclear receptor ROR-gamma"),
}


def build(panel, previous, references):
    from rdkit import DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    from leakage_ablations.figure4_nearest_neighbor import molecule
    from pilot.medchem_env.graph import canonical_structure

    manifest = (panel / "manifest.json").read_bytes()
    screened = (previous / "baseline-candidate-screen.private.json").read_bytes()
    old_sample = read(previous / "evaluation/sample.private.json")
    if sha256(manifest) != old_sample["panel_sha256"] or sha256(screened) != SCREEN_SHA256:
        raise ValueError("Expected the frozen Figure 4 archive")
    roster = {row["environment_id"]: row for row in json.loads(manifest)["environments"]}
    screen = {row["environment_id"]: row for row in json.loads(screened)["candidates"]}

    def source(view):
        row = roster[view]
        blob = (references / f"{view}.source.private.json").read_bytes()
        if ((source_path(screen[view]), screen[view]["sha256"]) != (row["source_path"], row["source_sha256"])
                or sha256(blob) != row["source_sha256"]):
            raise ValueError(f"Source digest differs for {view}")
        return json.loads(blob)

    old_groups = {row["provenance_group"] for row in old_sample["records"].values()}
    held_out = {view: source(view) for view, _ in VIEWS.values()}
    test_groups = {roster[view]["provenance_group"] for view in held_out}
    if len(test_groups) != len(VIEWS) or test_groups & old_groups:
        raise ValueError("Follow-up holdouts must be independent of one another and the original pilot")
    excluded = {canonical_structure(molecule(node["smiles"]))
                for data in held_out.values() for node in data["nodes"]}
    excluded.update(canonical_structure(molecule(json.loads(messages[1]["content"])["smiles"]))
                    for _, messages in validated_jobs(read(previous / "evaluation/requests.json"), 50))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    records, jobs, fits, predictions = {}, {}, {}, {}
    baselines = {"nearest_neighbor": {}, "target_assay_median": {}}

    def compatible(data, target, kind):
        meta = data["metadata"]
        return (meta["target"] == target and endpoint_kind(meta["endpoint"]) == kind
                and (meta.get("organism") or "").casefold() in {"human", "homo sapiens"}
                and not (meta.get("variant") or "").strip())

    for label, (view, target) in VIEWS.items():
        endpoint = FIGURE4_FOLLOWUP_VIEWS[label]
        kind = endpoint.casefold()
        test = held_out[view]
        if not compatible(test, target, kind):
            raise ValueError(f"Test view metadata changed for {label}")
        pool = [(node, molecule(node["smiles"])) for node in test["nodes"] if exact(node["measurement"])]
        # Hash identity, independent of potency, and require unique test structures.
        pool.sort(key=lambda item: sha256(f"{SEED}:{view}:{item[0]['id']}".encode()))
        unique = {}
        for node, mol in pool:
            unique.setdefault(canonical_structure(mol), (node, mol))
        if len(unique) < 10:
            raise ValueError(f"Too few exact test compounds for {label}")
        references_by_structure, source_hashes, groups = defaultdict(list), {}, set()
        for other, row in roster.items():
            if row["provenance_group"] in test_groups | old_groups:
                continue
            meta = screen[other]
            if meta["target"] != target or endpoint_kind(meta["endpoint"]) != kind:
                continue
            data = source(other)
            if not compatible(data, target, kind):
                continue
            used = False
            for node in data["nodes"]:
                if exact(node["measurement"]):
                    key = canonical_structure(molecule(node["smiles"]))
                    if key not in excluded:
                        references_by_structure[key].append(node["measurement"]["p_activity"])
                        used = True
            if used:
                groups.add(row["provenance_group"])
                source_hashes[other] = row["source_sha256"]
        if len(groups) < 2 or len(references_by_structure) < 30:
            raise ValueError(f"Insufficient independent reference compounds for {label}")
        fingerprints = [generator.GetFingerprint(molecule(key)) for key in references_by_structure]
        values = [median(outcomes) for outcomes in references_by_structure.values()]
        pooled = median(value for outcomes in references_by_structure.values() for value in outcomes)
        for node, mol in list(unique.values())[:10]:
            question = f"q{len(records) + 1:05d}"
            records[question] = {"view_id": view, "provenance_group": roster[view]["provenance_group"],
                                 "node_id": node["id"], "measurement": {
                                     "relation": "=", "p_activity": node["measurement"]["p_activity"],
                                 }}
            content = {"target": label, "endpoint": endpoint, "smiles": node["smiles"]}
            jobs[question] = [{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": json.dumps(content, sort_keys=True, ensure_ascii=False)}]
            similarities = DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(mol), fingerprints)
            best = max(similarities)
            baselines["nearest_neighbor"][question] = median(
                value for value, similarity in zip(values, similarities) if similarity == best)
            baselines["target_assay_median"][question] = pooled
            predictions[question] = best
        fits[view] = {"target": label, "endpoint": endpoint, "source_sha256": roster[view]["source_sha256"],
                      "reference_groups": len(groups), "unique_reference_compounds": len(references_by_structure),
                      "reference_source_hashes": source_hashes}
    sample = {"schema": "figure4-followup-sample-v1", "panel_sha256": sha256(manifest),
              "seed": SEED, "views": fits, "records": records}
    structured = {"schema": FIGURE4_FOLLOWUP_SCHEMA, "sample_sha256": sample_digest(sample), "requests": jobs}
    validated_jobs(structured, 30)
    baseline = {"sample_sha256": sample_digest(sample), "rdkit": rdBase.rdkitVersion,
                "fingerprint": "Morgan radius 2, 2048 bits, with chirality", "max_similarity": predictions,
                "predictions": baselines, "results": {name: score(sample, values) for name, values in baselines.items()}}
    return structured, sample, baseline


def package(root, structured, sample, baseline):
    root.mkdir(parents=True)
    write_json(root / "requests.json", structured)
    write_json(root / "sample.private.json", sample)
    write_json(root / "baselines.private.json", baseline)
    code = Path(__file__).parent
    with ZipFile(root.parent / "figure4-followup.zip", "x", ZIP_DEFLATED) as archive:
        for name, bundle in (("with-structure", structured), ("without-structure", prepare(structured))):
            payload = (json.dumps(bundle, indent=2) + "\n").encode()
            archive.writestr(f"{name}/requests.json", payload)
            archive.writestr(f"{name}/requests.sha256", sha256(payload) + "  requests.json\n")
            archive.writestr(f"{name}/run_figure4_hyak.sh", (code / "run_figure4_hyak.sh").read_text())
            for item in ("__init__.py", "assay_recall.py", "assay_requests.py", "assay_run.py"):
                archive.write(code / item, f"{name}/leakage_ablations/{item}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("package")
    for arg in ("panel", "previous", "references", "evaluation"):
        make.add_argument(f"--{arg}", type=Path, required=True)
    report = commands.add_parser("report")
    for arg in ("evaluation", "transferred", "output"):
        report.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "package":
        bundle, sample, baselines = build(args.panel, args.previous, args.references)
        package(args.evaluation, bundle, sample, baselines)
        print(json.dumps({name: row["exact_view_macro_mae"] for name, row in baselines["results"].items()}))
        return
    original, sample = (read(args.evaluation / name) for name in ("requests.json", "sample.private.json"))
    baseline = read(args.evaluation / "baselines.private.json")
    if baseline["sample_sha256"] != sample_digest(sample):
        raise ValueError("Baseline sample differs from the live cohort")
    results = compare(original, sample, args.transferred / "with-structure/results",
                      args.transferred / "without-structure/results")
    summary = {}
    for model, row in results["models"].items():
        ids = {entry["sample_id"] for entry in row["with_structure"]["rows"]}
        paired = {"records": {key: value for key, value in sample["records"].items() if key in ids}}
        for name, guesses in baseline["predictions"].items():
            row[name] = score(paired, {key: guesses[key] for key in ids})
        summary[model] = {"paired": len(ids), **{
            name: row[name]["exact_view_macro_mae"]
            for name in ("with_structure", "without_structure", *baseline["predictions"])
        }}
    results["views"] = sample["views"]
    write_json(args.output, results)
    if all(row["paired_count"] for row in results["models"].values()):
        plot(results, args.output.with_suffix(""))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
