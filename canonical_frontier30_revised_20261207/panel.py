"""Prepare the approved, deduplicated canonical roster in a new run directory."""
import gzip
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
RUN_ID = "canonical-frontier30-revised-20261207"
PREVIEW = REPO / "output/canonical-frontier30-prompt-preview-20261207-v2"
AUDIT = WORKSPACE / "research/2026-12-07-canonical-patent-audit"
MANIFEST = AUDIT / "canonical-revision-124-20261207/manifest.private.json"
ORIGINAL = REPO / "output/canonical-frontier30-20261207"
OUT = Path(os.environ.get("MEDCHEM_CANONICAL_RUN_ROOT", str(REPO / "output" / RUN_ID))).expanduser().resolve()
ARMS = ("astra-low", "astra-high", "luna-low", "inkling")
SEEDS = (1, 2, 3)
BUDGET = 30

# These audit findings still conflict with the prepared target, construct, or assay description.
# The coupled p38/MK2 view already uses the approved assay-only prompt.
CONTEXT_HOLD_CLAIMS = {
    "A01", "A02", "A03", "A04", "A05", "A07", "A08",
    "R1B-05", "R1B-06", "R1B-07", "R1B-10", "R1B-11",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pool(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Pool hash changed: {path}")
    return json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)


def save(path, value, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if immutable and path.exists():
        if path.read_text() != body:
            raise ValueError(f"Frozen record changed: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(body)
    temporary.replace(path)


def source_hashes(arm):
    sources = [Path(__file__).resolve().with_name(name) for name in ("panel.py", "run.py", "launch.py")]
    sources.append(WORKSPACE / "harness/isolated_codex.py")
    sources.extend(path for path in (PREVIEW / "source" / arm).iterdir() if path.is_file())
    if arm != "inkling":
        template = REPO / "gepa_elite_recall5_20261202_v2"
        sources.extend(template / name for name in ("reviewer-model-catalog.json", "reviewer-settings.json"))
    return {str(path): digest(path) for path in sorted(sources)}


def plan():
    value = read(OUT / "plan.private.json")
    if value.get("run_id") != RUN_ID or value.get("output_root") != str(OUT):
        raise ValueError("The run plan does not match this run and output directory")
    if value["canonical_manifest_sha256"] != digest(MANIFEST):
        raise ValueError("The approved canonical manifest changed")
    return value


def check_context_holds(value):
    if value["assay_context_holds"]:
        raise ValueError(f"{len(value['assay_context_holds'])} retained environments still need assay-context review")


def prepare():
    if OUT == ORIGINAL.resolve() or OUT.is_relative_to(ORIGINAL.resolve()):
        raise ValueError("Choose an output directory outside the paused original run")
    if (OUT / "plan.private.json").is_file():
        plan()
    manifest = read(MANIFEST)
    entries = manifest["environments"]
    if len(entries) != 124 or manifest["planned_canonical_run_count"] != 120:
        raise ValueError("Expected the approved 124-environment canonical manifest")
    excluded = sorted(eid for eid, item in entries.items() if item["prior_inference_exclusion"])
    retained = set(entries) - set(excluded)
    old_plan = read(ORIGINAL / "plan.private.json")
    if (len(excluded) != 4 or tuple(old_plan["arms"]) != ARMS
            or tuple(old_plan["seeds"]) != SEEDS or old_plan["assay_budget_percent"] != BUDGET):
        raise ValueError("Approved run settings disagree with the original plan")
    familiar = [eid for eid in old_plan["familiar_first"] if eid in retained]
    expected_inputs = {}
    holds = {}
    for claim in read(AUDIT / "claims.json"):
        if claim["claim_id"] not in CONTEXT_HOLD_CLAIMS:
            continue
        for eid in sorted(set(claim["views"]) & retained):
            holds.setdefault(eid, []).append({"claim": claim["claim_id"], "finding": claim["text"]})
    rows = {}
    for eid in sorted(retained):
        entry = entries[eid]
        path = Path(entry["input_path"])
        if digest(path) != entry["input_sha256"]:
            raise ValueError(f"Approved input changed: {eid}")
        row = read(path)
        if row["sha256"] != entry["graph_sha256"] or row["environment_id"] != eid:
            raise ValueError(f"Input disagrees with approved graph: {eid}")
        graph = load_pool(row["path"], row["sha256"])
        count = len(graph["nodes"])
        if (count != entry["compounds"] or row["budget_percent"] != BUDGET
                or row["total_budget"] != count * BUDGET // 100
                or row["additional_budget"] != row["total_budget"] - 1):
            raise ValueError(f"Input disagrees with approved assay budget: {eid}")
        rows[eid] = path
        expected_inputs[eid] = {"approved_input": str(path), "input_sha256": entry["input_sha256"],
                                "graph_sha256": row["sha256"], "status": entry["input_status"]}
    for eid, source in rows.items():
        staged = OUT / "inputs" / eid / "row.private.json"
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_inputs[eid]["input_sha256"]:
            raise ValueError(f"Approved input changed during preparation: {eid}")
        if staged.is_file():
            if staged.read_bytes() != raw:
                raise ValueError(f"Frozen staged input changed: {eid}")
        else:
            staged.parent.mkdir(parents=True, exist_ok=True)
            temporary = staged.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(staged)
    value = {
        "run_id": RUN_ID, "output_root": str(OUT), "canonical_manifest": str(MANIFEST),
        "canonical_manifest_sha256": digest(MANIFEST), "original_plan_sha256": digest(ORIGINAL / "plan.private.json"),
        "arms": list(ARMS), "seeds": list(SEEDS), "assay_budget_percent": BUDGET,
        "canonical_roster": sorted(entries), "canonical_included": sorted(retained), "user_exclusions": excluded,
        "deduplicated_environments": manifest["deduplication_omissions"],
        "protein_context_exclusions": manifest["context_exclusions"],
        "familiar_first": familiar, "remaining_canonical": sorted(retained - set(familiar)),
        "nominal_rollouts": len(retained) * len(ARMS) * len(SEEDS),
        "inputs": expected_inputs, "assay_context_holds": holds,
    }
    save(OUT / "plan.private.json", value, immutable=True)
    print(OUT / "plan.private.json")


if __name__ == "__main__":
    prepare()
