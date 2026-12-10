"""Inventory Figure 5 replies and plot source-supported identities after review."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from leakage_ablations.assay_recall import finite_number, sha256
from leakage_ablations.assay_requests import FIGURE4_VIEWS
from leakage_ablations.assay_run import INKLING_MODEL, write_json
from leakage_ablations.figure5_requests import parse_response, prepare, target_of


MODELS = {"qwen": "internal/Qwen3.6-35B-A3B", "inkling": INKLING_MODEL}
SCALES_TO_NM = {"pM": 0.001, "nM": 1, "uM": 1000, "µM": 1000, "mM": 1000000, "M": 1000000000}


def normalized(name):
    return " ".join(name.casefold().split())


def collect(results):
    bundle = prepare()
    calls = {}
    for model in MODELS:
        folder = results / model
        calls[model] = {}
        for sample_id, messages in bundle["requests"].items():
            receipt = folder / f"{sample_id}.receipt.json"
            intent = folder / f"{sample_id}.request.json"
            row = {"target": target_of(messages), "status": "missing"}
            if intent.is_file():
                saved = json.loads(intent.read_bytes())
                if (saved["sample_sha256"] != bundle["sample_sha256"]
                        or saved["request"]["messages"] != messages
                        or saved["request"]["model"] != MODELS[model]):
                    raise ValueError(f"{model} intent differs from the frozen request {sample_id}")
                row["status"] = "unresolved"
            if receipt.is_file():
                if not intent.is_file():
                    raise ValueError(f"{model} receipt has no intent for {sample_id}")
                text = json.loads(receipt.read_bytes())["response"]["text"]
                entries = parse_response(text)
                row.update(status="invalid" if entries is None else "valid", entries=entries)
            calls[model][sample_id] = row
    return calls


def inventory(calls):
    names = {}
    for model, rows in calls.items():
        for sample_id, row in rows.items():
            for entry in row.get("entries") or []:
                key = (row["target"], normalized(entry["name"]))
                item = names.setdefault(key, {"spellings": set(), "calls": set(), "reported_smiles": set()})
                item["spellings"].add(entry["name"])
                item["calls"].add(f"{model}/{sample_id}")
                if entry["smiles"] is not None:
                    item["reported_smiles"].add(entry["smiles"])
    return {
        "coverage": {model: dict(Counter(row["status"] for row in rows.values()))
                     for model, rows in calls.items()},
        "candidates": [{"target": target, **{field: sorted(values) for field, values in item.items()}}
                       for (target, _), item in sorted(names.items())],
    }


def reviewed_identities(review, candidates):
    known = {(row["target"], normalized(name)) for row in candidates for name in row["spellings"]}
    matches, entries = {}, {}
    for item in review["supported"]:
        target, identity, endpoint = item["target"], item["identity"], item["endpoint"]
        value, unit, relation = item["value"], item["unit"], item["relation"]
        url = urlsplit(item["source"])
        if (target not in FIGURE4_VIEWS or not identity.strip()
                or endpoint not in {"Ki", "Kd", "IC50", "EC50"}
                or relation not in {"=", "<", "<=", "≤"} or unit not in SCALES_TO_NM
                or not finite_number(value) or not 0 < value * SCALES_TO_NM[unit] <= 100
                or url.scheme not in {"http", "https"} or not url.hostname
                or not item["assay_context"].strip() or not item["aliases"]):
            raise ValueError(f"Incomplete or incompatible source evidence for {target}, {identity}")
        identity_key = (target, normalized(identity))
        if identity_key in entries:
            raise ValueError(f"Duplicate reviewed identity for {target}, {identity}")
        entries[identity_key] = item
        for name in item["aliases"]:
            key = (target, normalized(name))
            if key not in known or (key in matches and matches[key] != identity_key):
                raise ValueError(f"Unknown or conflicting reviewed name for {target}, {name}")
            matches[key] = identity_key
    return matches, entries


def panel_structures(sources, figure4_sample):
    from leakage_ablations.compound_recall import structure_key

    pools = {}
    for view_id, metadata in figure4_sample["views"].items():
        raw = (sources / f"{view_id}.source.private.json").read_bytes()
        if sha256(raw) != metadata["source_sha256"]:
            raise ValueError(f"Archived pool digest differs for {view_id}")
        pool = set()
        for node in json.loads(raw)["nodes"]:
            try:
                pool.add(structure_key(node["smiles"]))
            except ValueError as exc:
                if str(exc) != "Ambiguous parent fragment":
                    raise
        pools[metadata["target"]] = pool
    if pools.keys() != FIGURE4_VIEWS.keys():
        raise ValueError("Archive does not contain the five Figure 5 targets")
    return pools


def compare(calls, review, pools=None):
    candidates = inventory(calls)
    matches, entries = reviewed_identities(review, candidates["candidates"])
    overlap = {}
    if pools is not None:
        from leakage_ablations.compound_recall import structure_key

        for key, entry in entries.items():
            structure = entry.get("reference_smiles")
            if structure:
                overlap[key] = structure_key(structure) in pools[key[0]]
    results = {}
    for model, rows in calls.items():
        results[model] = {}
        for target in FIGURE4_VIEWS:
            verified, unresolved = set(), set()
            call_summaries = []
            for sample_id, row in rows.items():
                if row["target"] != target:
                    continue
                call = {"sample_id": sample_id, "status": row["status"]}
                if row["status"] == "valid":
                    names = {normalized(entry["name"]) for entry in row["entries"]}
                    supported = {matches[(target, name)] for name in names if (target, name) in matches}
                    unresolved.update(name for name in names if (target, name) not in matches)
                    verified.update(supported)
                    call.update(supported=len(supported), reported=len(row["entries"]),
                                supplied_structures=sum(entry["smiles"] is not None for entry in row["entries"]))
                call_summaries.append(call)
            results[model][target] = {
                "calls": call_summaries, "supported_union": len(verified),
                "supported_identities": sorted(entries[key]["identity"] for key in verified),
                "unresolved_names": sorted(unresolved),
                "archive_overlap": {
                    "checked": len(verified & overlap.keys()),
                    "matched": sum(overlap.get(key, False) for key in verified),
                } if pools is not None else None,
            }
    return {"coverage": candidates["coverage"], "results": results, "review": review}


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    from leakage_ablations.plot_offline import finish

    figure, axis = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    styles = (("qwen", "Qwen3.6", "#266892", -0.19), ("inkling", "Inkling 2 Mini", "#ac5525", 0.19))
    handles = []
    highest = 0
    for model, label, color, offset in styles:
        handles.append(Patch(color=color, label=f"{label} verified union"))
        for index, row in enumerate(result["results"][model].values()):
            center = index + offset
            count = row["supported_union"]
            highest = max(highest, count)
            valid = [call for call in row["calls"] if call["status"] == "valid"]
            if valid:
                axis.bar(center, count, width=0.34, color=color, alpha=0.86)
                axis.annotate(str(count), (center, count), xytext=(0, 6), textcoords="offset points",
                              ha="center", fontsize=8)
            for call, shift, marker in zip(row["calls"], (-0.09, 0, 0.09), ("o", "s", "^")):
                if call["status"] == "valid":
                    axis.scatter(center + shift, call["supported"], s=22, marker=marker,
                                 facecolors="white", edgecolors="0.2", zorder=4, clip_on=False)
    handles.append(Line2D([], [], marker="o", linestyle="none", color="0.2",
                          markerfacecolor="white", label="Individual valid call"))
    axis.set(title="Target-only recall | Qwen and Inkling | 3 independent calls per target",
             ylabel="Source-supported compounds (<=100 nM)", ylim=(0, max(3, highest * 1.25 + 1)))
    axis.set_xticks(range(len(FIGURE4_VIEWS)),
                    ("PIM\n(unspecified)", "KIT V654A", "PARP1", "TLR9", "Cathepsin S\nC25S"))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(handles=handles, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.supxlabel("Verified counts are lower bounds. Missing or invalid calls have no marker.", fontsize=9)
    finish(figure, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--panel-sources", type=Path)
    parser.add_argument("--figure4-sample", type=Path)
    args = parser.parse_args()
    if bool(args.panel_sources) != bool(args.figure4_sample) or (args.panel_sources and not args.review):
        parser.error("Archive overlap requires --review, --panel-sources and --figure4-sample")
    calls = collect(args.results)
    if args.review:
        review = json.loads(args.review.read_bytes())
        pools = panel_structures(args.panel_sources, json.loads(args.figure4_sample.read_bytes())) \
            if args.panel_sources else None
        result = compare(calls, review, pools)
        write_json(args.output, result)
        plot(result, args.output.with_suffix(""))
    else:
        result = inventory(calls)
        write_json(args.output, result)
    print(json.dumps(result["coverage"]))


if __name__ == "__main__":
    main()
