"""Restore the paper's 139-view evaluator panel from the private GitHub snapshot."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
from urllib.request import Request, urlopen


API = "https://api.github.com/repos/su4532/medchem-rl"
RELEASE = "workspace-20261201"
SCREEN = "harness/gap95-panel-20261122/candidate-screen.private.json"
SCREEN_SHA256 = "01eb220c0c38ba6a439183ede1cf523dcccbd895c5f4df344b84417a698e743d"
FIELDS = ("relation", "p_activity", "p_activity_lower", "p_activity_upper",
          "p_activity_lower_strict", "p_activity_upper_strict")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def github_token():
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    credential = subprocess.run(
        ["git", "credential", "fill"], env=env, check=True, capture_output=True,
        input=b"protocol=https\nhost=github.com\n\n",
    ).stdout
    fields = dict(line.split(b"=", 1) for line in credential.splitlines() if b"=" in line)
    return fields[b"password"].decode()


def fetch(token, path, accept):
    request = Request(API + path, headers={"Accept": accept, "User-Agent": "medchem-figure7-restore"})
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return urlopen(request, timeout=45)


def archive_files(token, asset, requested):
    remaining = dict(requested)
    with fetch(token, f"/releases/assets/{asset['id']}", "application/octet-stream") as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                path = member.name.removeprefix("./")
                if path not in remaining or not member.isfile():
                    continue
                value = archive.extractfile(member).read()
                if digest(value) != remaining.pop(path):
                    raise ValueError(f"Archive source hash mismatch: {path}")
                yield path, value
                if not remaining:
                    return
    raise ValueError(f"{asset['name']} is missing {len(remaining)} expected files")


def source_path(row):
    marker = "bindingdb_campaigns/"
    path = row["path"].replace("\\", "/")
    if marker not in path:
        raise ValueError("Archived source path is outside bindingdb_campaigns")
    return marker + path.split(marker, 1)[1]


def index_members(token, asset, expected_sha):
    with fetch(token, f"/releases/assets/{asset['id']}", "application/octet-stream") as response:
        blob = response.read()
    if digest(blob) != expected_sha:
        raise ValueError("Archive index hash mismatch")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith((".jsonl", ".jsonl.gz")):
                continue
            stream = archive.extractfile(member)
            if member.name.endswith(".gz"):
                stream = gzip.GzipFile(fileobj=stream)
            for line in stream:
                yield json.loads(line)


def start_id(view_id, nodes):
    # Preserve the gap95 weakest-exact-decile policy from decile_start_prepare.py.
    eligible = sorted(
        (node for node in nodes if node["measurement"].get("relation", "=") == "="
         and node["measurement"].get("p_activity") is not None
         and math.isfinite(node["measurement"]["p_activity"])
         and node["measurement"]["p_activity"] > 4),
        key=lambda node: node["measurement"]["p_activity"],
    )
    if not eligible:
        raise ValueError(f"No exact eligible start: {view_id}")
    cutoff = eligible[(len(eligible) + 9) // 10 - 1]["measurement"]["p_activity"]

    def rank(node):
        material = json.dumps(["weakest-exact-decile-below-100uM-v1", 20261116,
                               view_id, node["smiles"]], ensure_ascii=False, separators=(",", ":"))
        return digest(material.encode("utf-8")), node["id"]

    return min((node for node in eligible if node["measurement"]["p_activity"] <= cutoff),
               key=rank)["id"]


def compact(row, raw):
    view = json.loads(raw)
    nodes = view["nodes"]
    name = row["environment_id"]
    if len(nodes) != row["nodes"] or len({node["id"] for node in nodes}) != len(nodes):
        raise ValueError(f"Archived node roster does not match: {name}")
    ids = {node["id"] for node in nodes}
    edges = [{key: edge[key] for key in ("source", "target")} for edge in view["edges"]]
    if any(edge["source"] not in ids or edge["target"] not in ids for edge in edges):
        raise ValueError(f"Archived graph has unknown endpoints: {name}")
    trimmed = [{
        "id": node["id"],
        "measurement": {key: node["measurement"][key] for key in FIELDS if key in node["measurement"]},
    } for node in nodes]
    data = {"environment_id": name, "nodes": trimmed, "edges": edges}
    blob = gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    exact = sum(node["measurement"].get("relation", "=") == "="
                and node["measurement"].get("p_activity") is not None for node in nodes)
    return {
        "environment_id": name, "provenance_group": row["provenance_group"],
        "start_id": start_id(name, nodes), "total_budget": len(nodes) // 10,
        "compound_count": len(nodes), "exact_count": exact,
        "file": f"environments/{name}.json.gz", "sha256": digest(blob),
        "source_path": source_path(row), "source_sha256": row["sha256"],
    }, blob


def restore(output, *, inventory_only=False):
    token = github_token()
    with fetch(token, f"/releases/tags/{RELEASE}", "application/vnd.github+json") as response:
        release = json.load(response)
    assets = {row["name"]: row for row in release["assets"]}
    local_index = json.loads(Path("docs/snapshot-20261201/bundle-index.json").read_bytes())
    index_name = "bindingdb_campaigns.manifest.tar.gz"
    asset_hashes = {asset["name"]: asset["sha256"]
                    for group in local_index["groups"] for asset in group["assets"]}
    _, screen = next(archive_files(token, assets["harness_4.part-002.tar.gz"], {SCREEN: SCREEN_SHA256}))
    roster = [row for row in json.loads(screen)["candidates"]
              if row["gap95_certified_strict"] and row["start_available"]]
    rows_by_path = {source_path(row): row for row in roster}
    counts = (len(roster), len({row["provenance_group"] for row in roster}),
              sum(row["nodes"] for row in roster))
    if counts != (139, 112, 34604) or len(rows_by_path) != 139:
        raise ValueError(f"Unexpected archived roster: {counts}")
    targets = defaultdict(dict)
    for member in index_members(token, assets[index_name], asset_hashes[index_name]):
        row = rows_by_path.get(member["path"])
        if row:
            if member["sha256"] != row["sha256"]:
                raise ValueError(f"Catalog and manifest disagree on {member['path']}")
            targets[member["asset"]][member["path"]] = row["sha256"]
    if {path for files in targets.values() for path in files} != rows_by_path.keys():
        raise ValueError("Some qualifying environment graphs are absent from the release index")
    print("Archive chunks for 139 views:", {name: len(files) for name, files in sorted(targets.items())},
          flush=True)
    if inventory_only:
        return

    def read_chunk(item):
        name, files = item
        restored = [compact(rows_by_path[path], raw)
                    for path, raw in archive_files(token, assets[name], files)]
        print(f"Verified {len(restored)} source graphs in {name}", flush=True)
        return restored

    with ThreadPoolExecutor(max_workers=3) as pool:
        compacted = [entry for group in pool.map(read_chunk, sorted(targets.items())) for entry in group]
    compacted.sort(key=lambda entry: entry[0]["environment_id"])
    rows = [row for row, _ in compacted]
    if sum(row["exact_count"] for row in rows) != 33830:
        raise ValueError("Exact/censored counts differ from the paper")
    manifest = {
        "schema": "figure7-evaluator-panel-v1", "release": RELEASE,
        "candidate_screen": SCREEN, "candidate_screen_sha256": SCREEN_SHA256,
        "budget_percent": 10, "budget_rule": "floor(0.10*N) including start",
        "start_policy": "weakest-exact-decile-below-100uM-v1",
        "views": 139, "provenance_groups": 112,
        "compound_view_entries": 34604, "exact_entries": 33830, "censored_entries": 774,
        "scope": "Offline graph and measurement evaluation", "environments": rows,
    }
    output.mkdir(parents=True)
    (output / "environments").mkdir()
    for row, blob in compacted:
        (output / row["file"]).write_bytes(blob)
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    if not args.inventory_only and (args.output is None or args.output.exists()):
        parser.error("A fresh --output directory is required")
    restore(args.output, inventory_only=args.inventory_only)


if __name__ == "__main__":
    main()
