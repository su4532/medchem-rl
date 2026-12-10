"""Prepare the single live Figure 7 smoke view from the paper archive."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re

from leakage_ablations.assay_run import write_json
from leakage_ablations.figure7_live import SCHEMA, VIEW_ID, VIEW_SPECS, validate_bundle
from leakage_ablations.restore_figure7_panel import (
    RELEASE, archive_files, digest, fetch, github_token, index_members,
)


def prepare_views(panel, view_ids):
    manifest = json.loads((panel / "manifest.json").read_bytes())
    if (manifest["views"], manifest["budget_percent"], manifest["provenance_groups"]) != (139, 10, 112):
        raise ValueError("Expected the paper's 139-view evaluator panel")
    by_id = {row["environment_id"]: row for row in manifest["environments"]}
    selected = {}
    for view_id in view_ids:
        row = by_id[view_id]
        source_sha, _, count, group = VIEW_SPECS[view_id]
        if (row["source_sha256"], row["compound_count"], row["provenance_group"]) != (source_sha, count, group):
            raise ValueError(f"Paper view provenance differs: {view_id}")
        compressed = (panel / row["file"]).read_bytes()
        if digest(compressed) != row["sha256"]:
            raise ValueError(f"Prepared graph digest differs: {view_id}")
        selected[row["source_path"]] = (row, json.loads(gzip.decompress(compressed)))

    token = github_token()
    with fetch(token, f"/releases/tags/{RELEASE}", "application/vnd.github+json") as response:
        assets = {item["name"]: item for item in json.load(response)["assets"]}
    local = json.loads(Path("docs/snapshot-20261201/bundle-index.json").read_bytes())
    index_asset = next(asset for group in local["groups"] for asset in group["assets"]
                       if asset["name"] == "bindingdb_campaigns.manifest.tar.gz")
    chunks = defaultdict(dict)
    for item in index_members(token, assets[index_asset["name"]], index_asset["sha256"]):
        if item["path"] in selected:
            row, _ = selected[item["path"]]
            if item["sha256"] != row["source_sha256"]:
                raise ValueError("Published archive index disagrees on source digest")
            chunks[item["asset"]][item["path"]] = item["sha256"]
    if {path for files in chunks.values() for path in files} != selected.keys():
        raise ValueError("A pinned view is missing from the archive index")

    def restore_chunk(item):
        asset_name, paths = item
        result = {}
        for path, raw in archive_files(token, assets[asset_name], paths):
            row, data = selected[path]
            result[row["environment_id"]] = bundle_for(row, data, raw)
        print(f"Verified {len(result)} live pilot view(s) from {asset_name}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        return {key: value for chunk in pool.map(restore_chunk, sorted(chunks.items()))
                for key, value in chunk.items()}


def bundle_for(row, data, raw):
    view_id = row["environment_id"]
    source_sha, target, _, _ = VIEW_SPECS[view_id]
    original = json.loads(raw)
    structures = {node["id"]: node["smiles"] for node in original["nodes"]}
    if structures.keys() != {node["id"] for node in data["nodes"]}:
        raise ValueError("Structure identities do not match the evaluator graph")
    for node in data["nodes"]:
        node["smiles"] = structures[node["id"]]
    archived_endpoint = original["metadata"]["endpoint"]
    endpoint = re.fullmatch(r"\s*(IC50|Ki|Kd|EC50)(?:\s*\([^)]+\))?\s*",
                            archived_endpoint, re.IGNORECASE)
    if not endpoint:
        raise ValueError(f"Unexpected archived endpoint label: {archived_endpoint!r}")
    canonical = {"ic50": "IC50", "ki": "Ki", "kd": "Kd", "ec50": "EC50"}
    return validate_bundle({
        "schema": SCHEMA, "view_id": view_id, "source_sha256": source_sha,
        "target": target, "endpoint": canonical[endpoint[1].lower()],
        "start_id": row["start_id"], "budget": row["total_budget"], "data": data,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--additional-views", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new evaluator bundle path")
    if args.additional_views:
        bundles = prepare_views(args.panel, [view for view in VIEW_SPECS if view != VIEW_ID])
        args.output.mkdir(parents=True)
        for index, view in enumerate(VIEW_SPECS, start=1):
            if view in bundles:
                write_json(args.output / f"view-{index:02d}.private.json", bundles[view])
    else:
        write_json(args.output, prepare_views(args.panel, [VIEW_ID])[VIEW_ID])
    print(args.output)


if __name__ == "__main__":
    main()
