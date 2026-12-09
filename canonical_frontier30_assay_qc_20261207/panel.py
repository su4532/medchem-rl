"""Stage assay-context corrections as a successor to the frozen revised plan."""

import os
from pathlib import Path
import sys

from contexts import assay_updates, sequence_checksums

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.append(str(REPO))
from canonical_frontier30_revised_20261207 import panel as parent

ARMS, SEEDS, BUDGET = parent.ARMS, parent.SEEDS, parent.BUDGET
PREVIEW, WORKSPACE = parent.PREVIEW, parent.WORKSPACE
read, digest, load_pool, save, check_context_holds = (
    parent.read, parent.digest, parent.load_pool, parent.save, parent.check_context_holds,
)
RUN_ID = "canonical-frontier30-assay-qc-20261207"
PARENT = REPO / "output" / parent.RUN_ID
OUT = Path(os.environ.get("MEDCHEM_CANONICAL_RUN_ROOT", str(REPO / "output" / RUN_ID))).expanduser().resolve()
MANIFEST = OUT / "manifest.private.json"


def source_hashes(arm):
    sources = parent.source_hashes(arm)
    sources.update({str(HERE / name): digest(HERE / name)
                    for name in ("panel.py", "run.py", "launch.py", "contexts.py")})
    return sources


def plan():
    value = read(OUT / "plan.private.json")
    if value["run_id"] != RUN_ID or value["output_root"] != str(OUT):
        raise ValueError("The run plan does not match this run and output directory")
    if value["canonical_manifest_sha256"] != digest(MANIFEST):
        raise ValueError("The assay-QC canonical manifest changed")
    return value


def stage_unchanged(source, staged, expected):
    raw = source.read_bytes()
    if staged.is_file():
        if staged.read_bytes() != raw:
            raise ValueError(f"Frozen staged input changed: {staged}")
    else:
        staged.parent.mkdir(parents=True, exist_ok=True)
        temporary = staged.with_suffix(".tmp")
        temporary.write_bytes(raw)
        if digest(temporary) != expected:
            raise ValueError(f"Parent input changed while staging: {source}")
        temporary.replace(staged)


def prepare():
    if any(OUT == frozen or OUT.is_relative_to(frozen) or frozen.is_relative_to(OUT)
           for frozen in (PARENT, parent.ORIGINAL)):
        raise ValueError("Choose a separate directory for assay-QC inputs")
    if (OUT / "plan.private.json").is_file():
        plan()
    previous = PARENT / "plan.private.json"
    baseline = read(previous)
    if (baseline["run_id"] != parent.RUN_ID or baseline["output_root"] != str(PARENT)
            or baseline["canonical_manifest_sha256"] != digest(parent.MANIFEST)
            or tuple(baseline["arms"]) != ARMS or tuple(baseline["seeds"]) != SEEDS
            or baseline["assay_budget_percent"] != BUDGET):
        raise ValueError("Unexpected parent run definition")
    manifest = read(parent.MANIFEST)
    claims = {claim["claim_id"]: claim for claim in read(parent.AUDIT / "claims.json")}

    rows = {}
    base_rows = {}
    excluded = {}
    for eid, approved in baseline["inputs"].items():
        path = PARENT / "inputs" / eid / "row.private.json"
        if digest(path) != approved["input_sha256"]:
            raise ValueError(f"Parent input bytes changed: {eid}")
        row = read(path)
        if row["environment_id"] != eid or row["sha256"] != approved["graph_sha256"]:
            raise ValueError(f"Parent graph identity changed: {eid}")
        rows[eid] = row
        findings = baseline["assay_context_holds"].get(eid, [])
        if not findings:
            continue
        if len(findings) != 1:
            raise ValueError(f"Unexpected assay findings for {eid}")
        claim = findings[0]["claim"]
        urls = tuple(evidence["url"] for evidence in claims[claim]["evidence"])
        if claim == "A07":
            excluded[eid] = {
                "target": row["target"], "compound_count": manifest["environments"][eid]["compounds"],
                "reason": "User removed the GluA1–γ8 fusion assay because the exact cloned sequences are unverified.",
                "sources": urls,
            }
        else:
            base_rows[eid] = (claim, row, urls)

    if (len(rows) != 120 or len(excluded) != 1 or len(base_rows) != 13
            or set(rows) != set(baseline["canonical_included"])):
        raise ValueError("Assay-QC changes do not match the reviewed scope")
    flap_row = next(rows[eid] for eid in baseline["familiar_first"]
                    if rows[eid]["target"].endswith("(FLAP, ALOX5AP)"))
    flap = flap_row["public_context"]["assayed_protein"]["chains"][0]["amino_acid_sequence"]
    updates = assay_updates(REPO, base_rows, flap)

    holds = {}
    inputs = {}
    retained = sorted(set(rows) - set(excluded))
    for eid in retained:
        approved = baseline["inputs"][eid]
        entry = manifest["environments"][eid]
        row = rows[eid]
        path = PARENT / "inputs" / eid / "row.private.json"
        staged = OUT / "inputs" / eid / "row.private.json"
        graph = load_pool(row["path"], row["sha256"])
        count = len(graph["nodes"])
        if (count, row["budget_percent"], row["total_budget"], row["additional_budget"]) != (
            entry["compounds"], BUDGET, count * BUDGET // 100, count * BUDGET // 100 - 1
        ):
            raise ValueError(f"Graph size or assay budget changed for {eid}")
        if eid in updates:
            label, context, hold, sources = updates[eid]
            save(staged, dict(row, target=label, public_context=context), immutable=True)
            if hold:
                holds[eid] = [{"finding": hold, "target": label}]
            status = "corrected_context_on_hold" if hold else "corrected_context"
            checksum = digest(staged)
            save(staged.with_name("context-receipt.private.json"), {
                "status": status, "historical_target": row["target"], "target": label,
                "prior_input_sha256": approved["input_sha256"], "updated_input_sha256": checksum,
                "graph_sha256": row["sha256"], "protein_sequences": sequence_checksums(context),
                "context_hold": hold, "sources": [
                    {"url": source} if source.startswith("https://")
                    else {"path": source, "sha256": digest(Path(source))} for source in sources
                ],
            }, immutable=True)
            inputs[eid] = dict(approved, approved_input=str(staged), input_sha256=checksum, status=status)
            entry.update(target=label, input_path=str(staged), input_sha256=checksum, input_status=status)
        else:
            stage_unchanged(path, staged, approved["input_sha256"])
            inputs[eid] = approved

    for eid in excluded:
        del manifest["environments"][eid]
    manifest.update(
        scope="Deduplicated canonical roster after assay and protein-context review",
        canonical_count=len(manifest["environments"]), planned_canonical_run_count=len(retained),
        omitted=sorted(set(manifest["omitted"]) | set(excluded)),
        parent_sha256=baseline["canonical_manifest_sha256"], assay_qc_exclusions=excluded,
    )
    save(MANIFEST, manifest, immutable=True)
    familiar = [eid for eid in baseline["familiar_first"] if eid in inputs]
    successor = dict(baseline, run_id=RUN_ID, output_root=str(OUT), canonical_manifest=str(MANIFEST),
                     canonical_manifest_sha256=digest(MANIFEST), previous_plan_sha256=digest(previous),
                     canonical_roster=sorted(manifest["environments"]), canonical_included=retained,
                     familiar_first=familiar, remaining_canonical=sorted(set(retained) - set(familiar)),
                     nominal_rollouts=len(retained) * len(ARMS) * len(SEEDS), inputs=inputs,
                     assay_qc_exclusions=excluded, assay_context_holds=holds)
    save(OUT / "plan.private.json", successor, immutable=True)
    print(OUT / "plan.private.json")


if __name__ == "__main__":
    prepare()
