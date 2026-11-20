"""Recreate measured environments from frozen, audited pool and series files.

This does not rerun source extraction or choose new scaffolds. The source audit
and structure-only graph artifacts are preserved separately for inspection.
Never overwrite the final environments or completed evaluation directories.
"""
import argparse
import json
from pathlib import Path

from curate_environment import build
from medchem_env.runtime import MeasuredPool

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory must be new to preserve previous runs")
    output.mkdir(parents=True)
    selected = {
        "jak1": ("patent_audit/jak1-strict-input.json", "screening/series/jak1_strict.json"),
        "moonshot": ("screening/inputs/moonshot_achiral_enantiopure.json",
                     "screening/series/moonshot_achiral_enantiopure.json"),
    }
    report = {}
    for name, (pool, graph) in selected.items():
        original = MeasuredPool.load(ROOT / "environments" / f"{name}.json")
        metadata = original.data["metadata"]
        destination = output / f"{name}.json"
        build(ROOT / pool, ROOT / graph, destination, metadata["title"], metadata["target"])
        reproduced = MeasuredPool.load(destination)
        report[name] = {"original_sha256": original.fingerprint,
                        "reproduced_sha256": reproduced.fingerprint,
                        "identical": original.fingerprint == reproduced.fingerprint}
    (output / "reproduction-check.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(row["identical"] for row in report.values()):
        raise SystemExit("Reproduction differs: inspect reproduction-check.json")
    print(json.dumps({"reproduced_identically": list(report)}))


if __name__ == "__main__":
    main()
