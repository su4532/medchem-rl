"""Pin the launch roster after removing the unresolved mutant GSK3β assay."""

import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.append(str(REPO))
from canonical_frontier30_eligibility_20261207 import panel as eligibility

ARMS, SEEDS, BUDGET = eligibility.ARMS, eligibility.SEEDS, eligibility.BUDGET
PREVIEW, WORKSPACE = eligibility.PREVIEW, eligibility.WORKSPACE
read, digest, load_pool, save = eligibility.read, eligibility.digest, eligibility.load_pool, eligibility.save
check_context_holds = eligibility.check_context_holds
stage = eligibility.prior.stage_unchanged
RUN_ID = "canonical-frontier30-final-20261207"
PREVIOUS = REPO / "output" / eligibility.RUN_ID
OUT = Path(os.environ.get("MEDCHEM_CANONICAL_RUN_ROOT", str(REPO / "output" / RUN_ID))).expanduser().resolve()
MANIFEST = OUT / "manifest.private.json"


def source_hashes(arm):
    sources = eligibility.source_hashes(arm)
    sources.update({str(HERE / name): digest(HERE / name) for name in ("panel.py", "run.py", "launch.py")})
    return sources


def plan():
    value = read(OUT / "plan.private.json")
    if value["run_id"] != RUN_ID or value["output_root"] != str(OUT):
        raise ValueError("The run plan does not match this run and output directory")
    if value["canonical_manifest_sha256"] != digest(MANIFEST):
        raise ValueError("The approved canonical manifest changed")
    return value


def prepare():
    older = (PREVIOUS, eligibility.PRIOR, eligibility.prior.PARENT, eligibility.prior.parent.ORIGINAL)
    if any(OUT == p or OUT.is_relative_to(p) or p.is_relative_to(OUT) for p in older):
        raise ValueError("Choose an output directory separate from the prior benchmark revisions")
    if (OUT / "plan.private.json").is_file():
        plan()

    previous_plan = PREVIOUS / "plan.private.json"
    previous_manifest = PREVIOUS / "manifest.private.json"
    baseline = read(previous_plan)
    if (baseline["run_id"] != eligibility.RUN_ID or baseline["output_root"] != str(PREVIOUS)
            or baseline["canonical_manifest_sha256"] != digest(previous_manifest)
            or tuple(baseline["arms"]) != ARMS or tuple(baseline["seeds"]) != SEEDS
            or baseline["assay_budget_percent"] != BUDGET):
        raise ValueError("Unexpected parent run definition")
    manifest = read(previous_manifest)
    removed, = baseline["assay_context_holds"]
    entry = manifest["environments"][removed]
    if (entry["target"] != "Human GSK3β (supplier-designated H350L)" or entry["compounds"] != 249
            or removed in baseline["familiar_first"] or len(manifest["environments"]) != 122
            or len(baseline["inputs"]) != 118):
        raise ValueError("The sole held input does not match the approved GSK3β exclusion")
    receipt = read(PREVIOUS / "inputs" / removed / "context-receipt.private.json")
    exclusions = dict(baseline["assay_qc_exclusions"])
    exclusions[removed] = {
        "target": entry["target"], "compound_count": entry["compounds"],
        "reason": "User removed this assay because the supplier's H350L designation could not be mapped to the verified sequence.",
        "sources": [source["url"] for source in receipt["sources"]],
    }
    del manifest["environments"][removed]

    inputs = {}
    for eid, record in baseline["inputs"].items():
        if eid == removed:
            continue
        folder = PREVIOUS / "inputs" / eid
        staged = OUT / "inputs" / eid / "row.private.json"
        stage(folder / staged.name, staged, record["input_sha256"])
        if digest(staged) != record["input_sha256"]:
            raise ValueError(f"Staged input does not match the audited parent: {eid}")
        receipt = folder / "context-receipt.private.json"
        if receipt.exists():
            stage(receipt, staged.with_name(receipt.name), digest(receipt))
        manifest["environments"][eid]["input_path"] = str(staged)
        inputs[eid] = dict(record, approved_input=str(staged))

    manifest.update(scope="Canonical roster after the approved GSK3β construct exclusion",
                    canonical_count=len(manifest["environments"]), planned_canonical_run_count=len(inputs),
                    omitted=sorted(set(manifest["omitted"]) | {removed}), parent_sha256=digest(previous_manifest),
                    assay_qc_exclusions=exclusions)
    save(MANIFEST, manifest, immutable=True)
    save(OUT / "plan.private.json", dict(
        baseline, run_id=RUN_ID, output_root=str(OUT), canonical_manifest=str(MANIFEST),
        canonical_manifest_sha256=digest(MANIFEST), previous_plan_sha256=digest(previous_plan),
        canonical_roster=sorted(manifest["environments"]), canonical_included=sorted(inputs),
        remaining_canonical=sorted(set(inputs) - set(baseline["familiar_first"])),
        nominal_rollouts=len(inputs) * len(ARMS) * len(SEEDS), inputs=inputs,
        assay_qc_exclusions=exclusions, assay_context_holds={},
    ), immutable=True)
    print(OUT / "plan.private.json")


def stage_offline_replay():
    value = plan()
    origin = PREVIOUS / "offline-audit"
    receipts = {}
    for arm in ARMS:
        if arm == "inkling":
            continue
        receipts[arm] = {}
        sources = eligibility.source_hashes(arm)
        for eid, record in value["inputs"].items():
            audit = origin / arm / eid / "audit.json"
            proof = read(audit)
            if (proof["status"] != "PASS" or proof["live_calls"] != 0 or proof["steps"] != 2
                    or proof["input"] != record["input_sha256"] or proof["sources"] != sources):
                raise ValueError(f"Invalid parent audit receipt: {audit}")
            receipts[arm][eid] = digest(audit)
            for turn in ("0", "1"):
                source = audit.parent / turn / "provider"
                destination = OUT / "offline-audit" / arm / eid / turn / "provider"
                if not read(source / "request.json")["offline_mock"]:
                    raise ValueError(f"Parent audit request is not an offline mock: {source}")
                evidence = read(source / "response.json")["evidence_sha256"]
                evidence.update({name: digest(source / name) for name in ("request.json", "response.json")})
                for name, checksum in evidence.items():
                    if Path(name).name != name or digest(source / name) != checksum:
                        raise ValueError(f"Invalid replay evidence: {source / name}")
                    stage(source / name, destination / name, checksum)
    save(OUT / "offline-replay.private.json", {
        "prior_plan_sha256": value["previous_plan_sha256"],
        "prior_audit_receipt_sha256": receipts,
        "prior_audit_directory": str(origin),
        "transport": "validated replay of prior offline Codex SDK wire evidence",
        "inkling": "fresh offline tokenization in the successor seed namespace",
    }, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-offline", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.replay_offline:
        stage_offline_replay()
