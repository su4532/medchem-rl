"""Package the Figure 5 inference runner and public target-only requests for Hyak."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from leakage_ablations.assay_recall import sha256
from leakage_ablations.figure5_requests import audit, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package = Path(__file__).parent
    bundle = prepare()
    counts = audit(bundle)
    payload = (json.dumps(bundle, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", ZIP_DEFLATED) as archive:
        for name in ("__init__.py", "assay_recall.py", "assay_requests.py",
                     "assay_run.py", "figure5_requests.py"):
            archive.write(package / name, f"leakage_ablations/{name}")
        archive.writestr("run_figure5_hyak.sh", (package / "run_figure5_hyak.sh").read_text())
        archive.writestr("requests.json", payload)
        archive.writestr("requests.sha256", sha256(payload) + "  requests.json\n")
    print(json.dumps({"questions": len(bundle["requests"]), "calls_per_target": counts}))


if __name__ == "__main__":
    main()
