"""Fit a target-and-endpoint median on out-of-group Figure 4 reference records."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median

from leakage_ablations.assay_recall import score, sha256
from leakage_ablations.assay_requests import FIGURE4_VIEWS, sample_digest
from leakage_ablations.assay_run import write_json
from leakage_ablations.prepare_figure4 import SOURCES, exact
from leakage_ablations.report_figure4 import plot
from leakage_ablations.restore_figure7_panel import (
    RELEASE, SCREEN_SHA256, archive_files, fetch, github_token, index_members, source_path,
)


MIN_GROUPS = 2
MIN_RECORDS = 10


def endpoint_kind(endpoint):
    match = re.fullmatch(r"(IC50|EC50|Ki|Kd)(?:\s*\([^)]+\))?", endpoint.strip(), re.IGNORECASE)
    return match[1].casefold() if match else None


def verified_sources(rows):
    """Yield requested view IDs and original source bytes after archive verification."""
    if not rows:
        return
    token = github_token()
    with fetch(token, f"/releases/tags/{RELEASE}", "application/vnd.github+json") as response:
        assets = {item["name"]: item for item in json.load(response)["assets"]}
    index_name = "bindingdb_campaigns.manifest.tar.gz"
    index = json.loads(Path("docs/snapshot-20261201/bundle-index.json").read_bytes())
    index_digest = next(asset["sha256"] for group in index["groups"] for asset in group["assets"]
                        if asset["name"] == index_name)
    wanted = {row["source_path"]: row for row in rows}
    chunks = defaultdict(dict)
    for item in index_members(token, assets[index_name], index_digest):
        path = item["path"]
        if path in wanted:
            if item["sha256"] != wanted[path]["source_sha256"]:
                raise ValueError("Species evidence disagrees with the frozen source digest")
            chunks[item["asset"]][path] = item["sha256"]
    if {path for paths in chunks.values() for path in paths} != wanted.keys():
        raise ValueError("Could not locate all requested sources in the archive index")
    for asset, paths in chunks.items():
        for path, blob in archive_files(token, assets[asset], paths):
            yield wanted[path]["environment_id"], blob


def source_organisms(rows):
    """Read species from hash-verified source records, where the screen omits it."""
    return {view: json.loads(blob)["metadata"].get("organism") for view, blob in verified_sources(rows)}


def fit(panel, screen_path, sample):
    manifest = (panel / "manifest.json").read_bytes()
    screen = screen_path.read_bytes()
    if sha256(manifest) != sample["panel_sha256"] or sha256(screen) != SCREEN_SHA256:
        raise ValueError("Expected the frozen panel and candidate screen")
    metadata = {row["environment_id"]: row for row in json.loads(screen)["candidates"]}
    test_ids = {row["node_id"] for row in sample["records"].values()}
    test_groups = {row["provenance_group"] for row in sample["records"].values()}
    eligible = []
    need_species = []
    for row in json.loads(manifest)["environments"]:
        if row["provenance_group"] in test_groups:
            continue
        view = row["environment_id"]
        meta = metadata[view]
        if source_path(meta) != row["source_path"] or meta["sha256"] != row["source_sha256"]:
            raise ValueError(f"Frozen screen and manifest disagree for {view}")
        kind = endpoint_kind(meta["endpoint"])
        eligible.append((row, meta["target"], kind))
        if any(species and meta["target"] == target and kind == endpoint_kind(endpoint)
               for _, target, endpoint, species in SOURCES.values()):
            need_species.append(row)
    organisms = source_organisms(need_species)
    by_endpoint, by_target = defaultdict(list), defaultdict(list)
    for row, target, kind in eligible:
        blob = (panel / row["file"]).read_bytes()
        if sha256(blob) != row["sha256"]:
            raise ValueError(f"Frozen assay records changed for {row['environment_id']}")
        values = [node["measurement"]["p_activity"] for node in json.loads(gzip.decompress(blob))["nodes"]
                  if node["id"] not in test_ids and exact(node["measurement"])]
        if not values:
            continue
        batch = (row["environment_id"], row["provenance_group"], values)
        by_endpoint[kind].append(batch)
        by_target[(target, kind)].append(batch)

    def summary(batches):
        values = [value for _, _, batch in batches for value in batch]
        return {"groups": len({group for _, group, _ in batches}), "records": len(values),
                "p_activity": median(values) if values else None}

    fits = {}
    for label, (view, target, endpoint, species) in SOURCES.items():
        kind = endpoint_kind(endpoint)
        if view not in sample["views"] or kind != FIGURE4_VIEWS[label].casefold():
            raise ValueError("Figure 4 target and endpoint do not match the test roster")
        specific = summary([batch for batch in by_target[(target, kind)]
                            if not species or organisms[batch[0]] == species])
        fallback = summary(by_endpoint[kind])
        if not fallback["records"]:
            raise ValueError(f"No out-of-group records for {endpoint}")
        use_specific = specific["groups"] >= MIN_GROUPS and specific["records"] >= MIN_RECORDS
        fits[view] = {"target": label, "endpoint": FIGURE4_VIEWS[label],
                      "rule": "target_endpoint" if use_specific else "endpoint_only",
                      "p_activity": (specific if use_specific else fallback)["p_activity"],
                      "target_endpoint_fit": specific, "endpoint_only_fit": fallback}
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "screen", "sample", "comparison", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sample = json.loads(args.sample.read_bytes())
    result = json.loads(args.comparison.read_bytes())
    if result["sample_sha256"] != sample_digest(sample):
        raise ValueError("Comparison and test sample do not match")
    ids = {row["sample_id"] for row in result["results"]["qwen"]["rows"] if row["status"] == "scored"}
    if len(ids) != result["paired_count"]:
        raise ValueError("Comparison does not contain the claimed paired rows")
    fits = fit(args.panel, args.screen, sample)
    paired = {"records": {key: row for key, row in sample["records"].items() if key in ids}}
    methods = {
        "context_median": {key: fits[row["view_id"]]["p_activity"] for key, row in paired["records"].items()},
        "endpoint_median": {key: fits[row["view_id"]]["endpoint_only_fit"]["p_activity"]
                            for key, row in paired["records"].items()},
    }
    result["context_baseline_fit"] = {
        "min_target_groups": MIN_GROUPS, "min_target_records": MIN_RECORDS,
        "excluded": "All five test provenance groups and any compound ID matching a test sample",
        "views": fits,
    }
    result["results"].update({name: score(paired, predictions) for name, predictions in methods.items()})
    write_json(args.output, result)
    plot(result, args.output.with_suffix(""), show_baseline=True)
    print(json.dumps({name: row["exact_view_macro_mae"] for name, row in result["results"].items()}))


if __name__ == "__main__":
    main()
