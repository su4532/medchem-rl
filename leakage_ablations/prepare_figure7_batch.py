"""Build the five-view Figure 7 Hyak package from the pinned evaluator bundles."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from leakage_ablations.assay_recall import sha256
from leakage_ablations.figure7_batch import audit, read, validate_bundle, VIEW_SPECS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.panel / "manifest.json")
    if (manifest["views"], manifest["provenance_groups"], manifest["budget_percent"]) != (139, 112, 10):
        raise ValueError("Expected the 139-view archive at the 10% allowance")
    roster = {row["environment_id"]: row for row in manifest["environments"]}
    bundles = {}
    for index, view in enumerate(VIEW_SPECS, start=1):
        name = f"view-{index:02d}.private.json"
        source = args.panel / ("qwen-smoke-bundle.json" if index == 1 else f"qwen-additional-views/{name}")
        raw = source.read_bytes()
        bundle = validate_bundle(json.loads(raw))
        row = roster[view]
        blob = (args.panel / row["file"]).read_bytes()
        data = json.loads(gzip.decompress(blob))
        reduced = {**bundle["data"], "nodes": [
            {key: value for key, value in node.items() if key != "smiles"} for node in bundle["data"]["nodes"]
        ]}
        if (bundle["view_id"] != view or row["source_sha256"] != bundle["source_sha256"]
                or row["start_id"] != bundle["start_id"] or row["total_budget"] != bundle["budget"]
                or sha256(blob) != row["sha256"] or data != reduced):
            raise ValueError(f"Bundle differs from archived evaluator data for {view}")
        audit(bundle)
        bundles[f"bundles/{name}"] = raw
    package = Path(__file__).parent
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", ZIP_DEFLATED) as archive:
        for name in ("__init__.py", "assay_recall.py", "assay_requests.py", "assay_run.py",
                     "worlds.py", "offline_experiments.py", "figure7_live.py", "figure7_batch.py"):
            archive.write(package / name, f"leakage_ablations/{name}")
        for name, raw in bundles.items():
            archive.writestr(name, raw)
        archive.writestr("bundles.sha256", "".join(f"{sha256(raw)}  {name}\n" for name, raw in bundles.items()))
        archive.writestr("run_figure7_hyak.sh", (package / "run_figure7_hyak.sh").read_text())
    print(f"Audited and packed {len(bundles)} matched views.")


if __name__ == "__main__":
    main()
