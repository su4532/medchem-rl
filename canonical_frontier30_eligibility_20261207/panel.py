"""Freeze the approved cellular endpoints and remove the unresolved PA assay."""

import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(1, str(REPO / "canonical_frontier30_assay_qc_20261207"))
sys.path.append(str(REPO))
from canonical_frontier30_assay_qc_20261207 import panel as prior

ARMS, SEEDS, BUDGET = prior.ARMS, prior.SEEDS, prior.BUDGET
PREVIEW, WORKSPACE = prior.PREVIEW, prior.WORKSPACE
read, digest, load_pool, save = prior.read, prior.digest, prior.load_pool, prior.save
check_context_holds = prior.check_context_holds
RUN_ID = "canonical-frontier30-eligibility-20261207"
PRIOR = REPO / "output" / prior.RUN_ID
OUT = Path(os.environ.get("MEDCHEM_CANONICAL_RUN_ROOT", str(REPO / "output" / RUN_ID))).expanduser().resolve()
MANIFEST = OUT / "manifest.private.json"


def source_hashes(arm):
    sources = prior.source_hashes(arm)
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
    for frozen in (PRIOR, prior.PARENT, prior.parent.ORIGINAL):
        if OUT == frozen or OUT.is_relative_to(frozen) or frozen.is_relative_to(OUT):
            raise ValueError("Choose a separate output directory for the eligibility revision")
    if (OUT / "plan.private.json").is_file():
        plan()

    previous = PRIOR / "plan.private.json"
    baseline = read(previous)
    prior_manifest = PRIOR / "manifest.private.json"
    if (baseline["run_id"] != prior.RUN_ID or baseline["output_root"] != str(PRIOR)
            or baseline["canonical_manifest_sha256"] != digest(prior_manifest)
            or tuple(baseline["arms"]) != ARMS or tuple(baseline["seeds"]) != SEEDS
            or baseline["assay_budget_percent"] != BUDGET):
        raise ValueError("Unexpected assay QC run definition")
    manifest = read(prior_manifest)
    holds = dict(baseline["assay_context_holds"])
    by_name = {findings[0]["target"]: eid for eid, findings in holds.items()}
    approvals = {
        by_name["RSV A2 cellular plaque reduction"]: {
            "target": "RSV A2 cellular plaque reduction",
            "decision": "User approved retention with the cellular plaque-reduction context.",
            "data_caveat": "Eight deposited example names omit identifying suffixes.",
        },
        by_name["Influenza cellular cytopathic-effect inhibition"]: {
            "target": "Influenza cellular cytopathic-effect inhibition",
            "decision": "User approved retention with the cellular cytopathic-effect context.",
        },
    }
    pa = by_name["Influenza A PA endonuclease"]
    if (len(holds) != 4 or len(manifest["environments"]) != 123 or len(baseline["inputs"]) != 119
            or pa in baseline["familiar_first"] or pa not in baseline["inputs"]):
        raise ValueError("Unexpected roster for the reviewed eligibility decisions")
    exclusions = dict(baseline["assay_qc_exclusions"])
    pa_folder = PRIOR / "inputs" / pa
    exclusions[pa] = {
        "target": "Influenza A PA endonuclease", "compound_count": manifest["environments"][pa]["compounds"],
        "reason": "User removed the view. The deposit labels PB2, and the PA assay source does not assign a strain to these measurements.",
        "sources": [source["url"] for source in read(pa_folder / "context-receipt.private.json")["sources"]],
    }
    del manifest["environments"][pa]
    for eid in (*approvals, pa):
        del holds[eid]

    inputs = {}
    for eid, record in baseline["inputs"].items():
        if eid == pa:
            continue
        folder = PRIOR / "inputs" / eid
        staged = OUT / "inputs" / eid / "row.private.json"
        prior.stage_unchanged(folder / "row.private.json", staged, record["input_sha256"])
        if digest(staged) != record["input_sha256"]:
            raise ValueError(f"Staged input does not match the audited parent: {eid}")
        receipt = folder / "context-receipt.private.json"
        if eid in approvals:
            context = read(staged)["public_context"]
            evidence = read(receipt)
            if (evidence["updated_input_sha256"] != record["input_sha256"] or evidence["protein_sequences"]
                    or {"assayed_protein", "program_target"} & context.keys()):
                raise ValueError(f"Approved cellular input is not the audited assay-only context: {eid}")
            save(staged.with_name(receipt.name), dict(
                evidence, status="approved_cellular_assay", context_hold=None,
                eligibility_decision=approvals[eid], prior_receipt_sha256=digest(receipt),
            ), immutable=True)
            record = dict(record, status="approved_cellular_assay")
        elif receipt.exists():
            prior.stage_unchanged(receipt, staged.with_name(receipt.name), digest(receipt))
        entry = manifest["environments"][eid]
        entry.update(input_path=str(staged), input_status=record["status"])
        inputs[eid] = dict(record, approved_input=str(staged))

    manifest.update(scope="Canonical roster after the approved cellular assay decisions",
                    canonical_count=len(manifest["environments"]), planned_canonical_run_count=len(inputs),
                    omitted=sorted(set(manifest["omitted"]) | {pa}), parent_sha256=digest(prior_manifest),
                    assay_qc_exclusions=exclusions, cellular_assay_approvals=approvals)
    save(MANIFEST, manifest, immutable=True)
    retained = sorted(inputs)
    familiar = baseline["familiar_first"]
    save(OUT / "plan.private.json", dict(
        baseline, run_id=RUN_ID, output_root=str(OUT), canonical_manifest=str(MANIFEST),
        canonical_manifest_sha256=digest(MANIFEST), previous_plan_sha256=digest(previous),
        canonical_roster=sorted(manifest["environments"]), canonical_included=retained,
        remaining_canonical=sorted(set(retained) - set(familiar)),
        nominal_rollouts=len(retained) * len(ARMS) * len(SEEDS), inputs=inputs,
        assay_qc_exclusions=exclusions, cellular_assay_approvals=approvals, assay_context_holds=holds,
    ), immutable=True)
    print(OUT / "plan.private.json")


if __name__ == "__main__":
    prepare()
