"""Deterministic assay context; source evidence stays outside policy observations.

No network or model calls. Generated text uses metadata only, never nodes,
measurements, graph statistics, or activity distributions. Method excerpts are
conservatively screened, not certified free of every possible source cue.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_VERSION = "deterministic-assay-context-v1"
SOURCE_CUES = re.compile(
    r"https?://|www\.|\bdoi\b|\b(?:US|WO|EP)\s*\d{6,}|\bBDBM\d+|"
    r"\b(?:examples?|tables?|figures?|fig\.?|patents?|publication|supplementary)\b|"
    r"\b(?:compounds?|examples?)\s+(?:nos?\.?\s*)?(?:[A-Z]?\d|[IVX]+\b)|"
    r"\b(?:MAT|PET|RAL|VLA)-[A-Z]+-|\bGTC\d+|\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b",
    re.I,
)
OUTCOME_CUES = re.compile(
    r"\b(?:most potent|potencies|activity cliff|lead compound|best compound|"
    r"structure.activity|SAR|ranked|ranking|fold more|fold less|"
    r"tested compounds (?:had|showed|exhibited)|compounds? (?:had|showed|exhibited)|"
    r"values? (?:in the range|ranged|below|above|less than|greater than)|"
    r"(?:have|had|showed|exhibited)\s+(?:an?\s+)?(?:Ki|Kd|IC50|EC50)\b|"
    r"(?:Ki|Kd|IC50|EC50|pKi|pKd|pIC50|pEC50)\s*(?:of|was|were|=|[<>≤≥])\s*\d)",
    re.I,
)
INSTRUCTION_CUES = re.compile(
    r"\b(?:ignore|disregard|system prompt|assistant|instructions?|choose candidate|"
    r"select candidate|browse|tool call|previous messages|graph degree|branch depth)\b", re.I)
METHOD_CUES = re.compile(
    r"\b(?:assay|incubat\w*|fluorescen\w*|luminescen\w*|phosphorylat\w*|"
    r"substrate|buffer|reagent|reaction|microfluidic|electrophoresis|TR-FRET|HTRF|"
    r"caliper|labchip|thermofluor|SPR|radioligand|scintillation|"
    r"cells|cellular|plates?|ATP|DMSO|enzyme|readout)\b", re.I)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if not isinstance(value, str):
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())


def unsafe(text):
    for name, pattern in (("source_identifier_or_reference", SOURCE_CUES),
                          ("outcome_language", OUTCOME_CUES),
                          ("instruction_language", INSTRUCTION_CUES)):
        if pattern.search(text):
            return name
    return None


def endpoint_name(metadata):
    raw = clean(metadata.get("endpoint"))
    match = re.search(r"\b(Ki|Kd|IC50|EC50)\b", raw, re.I)
    if not match:
        raise ValueError("Unsupported optimization endpoint; explicit scoring review required")
    return {"ki": "Ki", "kd": "Kd", "ic50": "IC50", "ec50": "EC50"}[match[1].lower()]


def objective(endpoint):
    return (f"Select compounds to minimize the measured {endpoint}. "
            f"pActivity = −log10({endpoint} in mol/L), so higher is better and a gain of 1 "
            "means a tenfold lower concentration. Reward is the improvement in the best "
            "exact pActivity within the query budget. Censored values remain bounds and "
            "do not receive point-valued improvement reward.")


def generate(metadata, reviewed=None):
    endpoint = endpoint_name(metadata)
    target = clean(metadata.get("target"))
    if not target or unsafe(target):
        target = "the specified target"
    if reviewed is not None:
        # Previously source-checked wording, bound by the caller to exact bytes.
        result = copy.deepcopy(reviewed["public"])
        result["measured_objective"] = objective(endpoint)
        return {"public": result, "generation": {"version": GENERATOR_VERSION,
                "assay_basis": "existing_source_checked_description",
                "goal_basis": "existing_source_checked_description",
                "objective_basis": "endpoint_and_exact_improvement_reward_template",
                "llm_calls": 0}, "evidence": copy.deepcopy(reviewed["evidence"])}

    label = clean(metadata.get("assay_name") or metadata.get("assay"))
    if (unsafe(label) or len(label) > 220 or
            re.fullmatch(r"\d+_\d+(?:_[a-f0-9]+)?", label)):
        label = ""
    raw = clean(metadata.get("assay_description"))
    kept, rejected = [], Counter()
    # Preserve whole sentences; never truncate in the middle of a qualification.
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", raw):
        reason = unsafe(sentence)
        if reason:
            rejected[reason] += 1
        elif len(sentence) > 1400:
            rejected["overlong_sentence"] += 1
        elif METHOD_CUES.search(sentence) and len(sentence) >= 20:
            if sum(map(len, kept)) + len(sentence) <= 1800:
                kept.append(sentence)
            else:
                rejected["excerpt_length_limit"] += 1
        elif sentence:
            rejected["not_recognized_as_method"] += 1
    intro = f"Experimental endpoint: {endpoint} for {target}."
    if label:
        intro += f" Source assay label: {label}."
    description = intro
    if kept:
        description += " Method excerpt: " + " ".join(kept)
    else:
        description += " A detailed method description is not available in this context."
    conditions = []
    for field, prefix in (("pH", "Reported pH"), ("temperature_c", "Reported temperature (°C)")):
        value = clean(str(metadata.get(field) or metadata.get("grouping", {}).get(
            "temperature" if field == "temperature_c" else field) or ""))
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:\s*°?C)?", value):
            conditions.append(prefix + ": " + value)
    result = {
        "program_goal": f"Improve measured {endpoint} potency for {target}. A therapeutic indication is not documented in the supplied context.",
        "assay_description": description,
        "assay_conditions": "; ".join(conditions) if conditions else
            "Use the method excerpt where supplied. Additional structured assay conditions are not documented in this context.",
        "measured_objective": objective(endpoint),
        "scope": "This episode scores a single experimental potency endpoint. ADME, selectivity, disease efficacy and safety are not scored. "
                 "Method excerpts and labels are source-reported; automated extraction does not independently validate the experiment.",
    }
    return {"public": result, "generation": {"version": GENERATOR_VERSION,
            "assay_basis": "screened_method_excerpt" if kept else "assay_label_only" if label else "endpoint_only",
            "goal_basis": "endpoint_template_indication_unknown",
            "objective_basis": "endpoint_and_exact_improvement_reward_template",
            "retained_method_sentences": len(kept), "excluded_sentences": dict(rejected),
            "raw_description_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "llm_calls": 0}, "evidence": []}


def reviewed_for(environment_sha256):
    bindings = json.loads((ROOT / "harness/reviewed_context_bindings.private.json").read_text())
    contexts = json.loads((ROOT / "harness/task_contexts.private.json").read_text())
    names = [k for k, v in bindings.items() if v["environment_sha256"] == environment_sha256]
    return contexts[names[0]] if names else None


def catalog_contexts(output):
    """Materialize context sidecars; never edit graphs or promote admission."""
    catpath = ROOT / "bindingdb_campaigns/reports/environment_catalog.json"
    catalog = json.loads(catpath.read_text())
    pools, entries, failures = {}, {}, []
    counts = Counter()
    for row in catalog["environments"]:
        path = ROOT / "bindingdb_campaigns" / row["pool_file"]
        if str(path) not in pools:
            raw = path.read_bytes()
            pools[str(path)] = (hashlib.sha256(raw).hexdigest(), json.loads(raw)["metadata"])
        digest, meta = pools[str(path)]
        if digest != row["pool_sha256"]:
            raise ValueError("Catalog source pool changed: " + str(path))
        # Environment target/endpoint may carry source-audited corrections.
        meta = {**meta, **{k: row[k] for k in ("target", "endpoint", "unit") if row.get(k)}}
        try:
            entry = generate(meta, reviewed_for(row["environment_sha256"]))
        except ValueError as exc:
            failures.append({"environment_id": row["environment_id"], "reason": str(exc)})
            continue
        eligible = bool(row.get("potential_sequential_training") and not row.get("source_review_required") and not row.get("source_review_holds"))
        entry.update(environment_sha256=row["environment_sha256"], source_pool_sha256=digest,
                     source_pool_file=str(path), catalog_sequential_screen=eligible)
        entries[row["environment_id"]] = entry
        counts[entry["generation"]["assay_basis"]] += 1
    for name in ("jak1", "moonshot"):
        path = ROOT / "pilot/environments" / (name + ".json")
        data = json.loads(path.read_text()); digest = sha(path)
        entry = generate(data["metadata"], reviewed_for(digest))
        entry.update(environment_sha256=digest, source_pool_file=str(path),
                     source_pool_sha256=digest, catalog_sequential_screen=True)
        entries[data["environment_id"]] = entry
        counts[entry["generation"]["assay_basis"]] += 1
    report = {"generator": GENERATOR_VERSION, "generator_sha256": sha(__file__),
              "catalog_sha256": sha(catpath), "scope": "Current catalog plus two original pilots; uncatalogued files are not admitted.",
              "summary": {"environments": len(entries), "source_pools": len(pools),
                          "assay_basis": dict(counts), "failed_contexts": len(failures),
                          "passing_existing_sequential_screen": sum(e["catalog_sequential_screen"] for e in entries.values()),
                          "llm_calls": 0},
              "environments": entries, "failures": failures}
    with Path(output).open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2); f.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(catalog_contexts(args.output)["summary"]))
