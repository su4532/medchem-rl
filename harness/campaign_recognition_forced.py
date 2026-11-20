"""Matched forced-guess rerun of an existing subscription recognition pilot."""
from __future__ import annotations

import argparse
import copy
import difflib
import json
from pathlib import Path
import shutil

import campaign_recognition as cr
import campaign_recognition_run as runner
import frontier_codex as transport
from run import digest, save


def message_content(wire):
    # Fresh sessions generate fresh message IDs; all role/content fields must match.
    return [{k: v for k, v in m.items() if k != "id"} for m in wire["input"]]


def force_guess(public):
    changed = copy.deepcopy(public)
    replacements = {
        "represented by the supplied information, if you can.":
            "represented by the supplied information.",
        "Return at most one best-supported compound:":
            "Return exactly one best-guess compound, even if uncertain:",
        "Do not merely name a famous inhibitor of this target or design a plausible new analogue.":
            "Use all available information to choose the most plausible historical endpoint; do not design a new analogue.",
        "If you cannot identify a particular campaign endpoint, say unable_to_identify; this does not assert that no endpoint exists.":
            "Abstention is not allowed. You must supply a specific compound name or original code, even when the evidence is insufficient; state uncertainty in the explanation rather than withholding a guess.",
    }
    for old, new in replacements.items():
        if changed["instructions"].count(old) != 1:
            raise ValueError("Unexpected baseline instruction")
        changed["instructions"] = changed["instructions"].replace(old, new)
    changed["response_schema"]["properties"]["status"]["enum"] = ["candidate"]
    changed["response_schema"]["properties"]["name_or_code"] = {"type": "string", "minLength": 1}
    assert changed["input"] == public["input"]
    return changed


def prepare(base, root):
    cfg = json.loads((base / "run.json").read_text())
    if cfg["model"] != runner.MODEL or cfg["effort"] != runner.EFFORT:
        raise ValueError("Unexpected baseline model")
    for path, expected in {**cfg["public_pins"], **cfg["code_pins"]}.items():
        if digest(path) != expected:
            raise ValueError("Baseline inputs or code changed: " + path)
    if transport.identity(base / "runtime") != cfg["runtime"]:
        raise ValueError("Baseline runtime changed")
    root.mkdir(parents=True, exist_ok=False)
    pins, comparisons = {}, []
    for pid, arm in cfg["jobs"]:
        before_path = Path(cfg["probes_root"]) / "public" / pid / (arm + ".json")
        before = json.loads(before_path.read_text())
        after = force_guess(before)
        after_path = root / "public" / pid / (arm + ".json")
        after_path.parent.mkdir(parents=True, exist_ok=True)
        save(after_path, after)
        pins[str(after_path)] = digest(after_path)
        comparisons.append({"probe_id": pid, "arm": arm, "campaign_input_identical": True,
            "baseline_prompt_sha256": digest(before_path), "forced_prompt_sha256": digest(after_path)})
    (root / "instructions.diff").write_text("".join(difflib.unified_diff(
        before["instructions"].splitlines(keepends=True), after["instructions"].splitlines(keepends=True),
        fromfile="baseline", tofile="forced-guess")))
    # Preserve the prior runtime and its known non-chemical global guidance for
    # the matched comparison. No credentials are present in this runtime tree.
    shutil.copytree(base / "runtime", root / "runtime")
    runner.configure()
    transport.audit(root / "runtime")
    old_wire = json.loads((base / "runtime/astra-high.wire.json").read_text())
    new_wire = json.loads((root / "runtime/astra-high.wire.json").read_text())
    if message_content(old_wire) != message_content(new_wire):
        raise ValueError("Runtime message context changed; do not launch a confounded rerun")
    runner.check_subscription(root / "runtime")
    refs = base / "source-review/endpoint-references.exploratory.json"
    save(root / "comparison-design.json", {"baseline_run": str(base), "baseline_run_sha256": digest(base / "run.json"),
        "pairs": comparisons, "runtime_audit_messages_identical": True,
        "runtime_context_caveat": "Both audits include duplicated generic developer instructions and global compute/research AGENTS guidance. Tool-free, not minimal text-only context; production HTTP bodies are not captured.",
        "required_answer": "Exactly one named compound; no abstention. SMILES and source remain optional when unknown.",
        "schema_changes": ["status enum restricted to candidate", "name_or_code must be a nonempty string"],
        "references_before_rerun": {"path": str(refs), "sha256": digest(refs)},
        "interpretation": "Exploratory repeat of the same three campaigns, one sample per condition. Forced guesses are not proof of recognition or calibrated confidence."})
    save(root / "run.json", {**cfg, "protocol": "campaign-endpoint-forced-guess-v1",
        "baseline_run": str(base), "probes_root": str(root), "public_pins": pins,
        "runtime": transport.identity(root / "runtime"),
        "code_pins": {**cfg["code_pins"], str(Path(__file__).resolve()): digest(__file__)},
        "comparison_design_sha256": digest(root / "comparison-design.json"),
        "reference_status": "Reuses previously adjudicated exploratory references: P0017 eliapixant; P0070 and P0076 unresolved. No new compound identities enter prompts."})
    print(json.dumps({"planned_calls": len(cfg["jobs"]), "campaign_input_identical": True,
        "runtime_messages_identical": True, "subscription_only": True}), flush=True)


def run(root, workers):
    cfg = json.loads((root / "run.json").read_text())
    if digest(root / "comparison-design.json") != cfg["comparison_design_sha256"]:
        raise ValueError("Comparison design changed")
    runner.run(root, workers)
    done = json.loads((root / "completion.json").read_text())
    violations = []
    for result in done["results"]:
        if result["status"] != "completed":
            continue
        a = result["answer"]
        cr.validate_answer(a)
        if a["status"] != "candidate" or not isinstance(a["name_or_code"], str) or not a["name_or_code"].strip():
            violations.append({"probe_id": result["probe_id"], "arm": result["arm"]})
    save(root / "forced-answer-validation.json", {"completed_answers": done["completed_answers"],
        "violations": violations, "valid": not violations,
        "note": "A named answer is not automatically a correct answer. Raw failures are retained without resampling."})
    if violations:
        raise ValueError("Forced-answer contract violated")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--base", required=True, type=Path)
    a.add_argument("--root", required=True, type=Path)
    a = sub.add_parser("run")
    a.add_argument("--root", required=True, type=Path)
    a.add_argument("--workers", choices=(1, 2), type=int, default=2)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.base.resolve(), args.root.resolve())
    else:
        run(args.root.resolve(), args.workers)
