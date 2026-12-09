"""Read the frozen canonical dataset from a checkout, without model calls.

Original rows remain byte-for-byte archived, including historical absolute paths.
Only the relative paths in bundle.private.json are used to open dataset files.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path("output/canonical-frontier30-final-20261207/bundle.private.json")
SOURCE = Path("output/canonical-frontier30-prompt-preview-20261207-v2/source/astra-low")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Bundle:
    def __init__(self, root=REPO):
        self.root = Path(root).resolve()
        self.index = json.loads((self.root / BUNDLE).read_text())
        if self.index["schema_version"] != 1:
            raise ValueError("Unsupported canonical bundle schema")

    @property
    def environment_ids(self):
        return tuple(sorted(self.index["environments"]))

    @property
    def prepared_ids(self):
        return tuple(eid for eid in self.environment_ids
                     if self.index["environments"][eid]["approved_for_sequence_run"])

    def checked(self, relative):
        record = self.index["files"][relative]
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Bundle file must remain inside its checkout")
        raw = path.read_bytes()
        if len(raw) != record["bytes"] or digest(raw) != record["sha256"]:
            raise ValueError(f"Bundle file changed: {relative}")
        return raw

    def load_graph(self, environment_id):
        entry = self.index["environments"][environment_id]
        raw = self.checked(entry["pool"])
        if entry["storage_transform"] == "gzip":
            original = gzip.decompress(raw)
        elif entry["storage_transform"] == "identity":
            original = raw
        else:
            raise ValueError("Unknown graph storage transform")
        if digest(original) != entry["original_pool_sha256"]:
            raise ValueError(f"Original graph hash mismatch: {environment_id}")
        data = json.loads(gzip.decompress(original) if original.startswith(b"\x1f\x8b") else original)
        if data["environment_id"] != environment_id or len(data["nodes"]) != entry["compounds"]:
            raise ValueError(f"Graph identity or size mismatch: {environment_id}")
        return data

    def load_environment(self, environment_id):
        """Return the unchanged frozen row and decoded graph for an approved input."""
        entry = self.index["environments"][environment_id]
        if not entry["approved_for_sequence_run"]:
            raise ValueError(f"Environment excluded by the prior sequence decision: {environment_id}")
        row = json.loads(self.checked(entry["row"]))
        if row["environment_id"] != environment_id or row["sha256"] != entry["original_pool_sha256"]:
            raise ValueError(f"Prepared input identity mismatch: {environment_id}")
        return row, self.load_graph(environment_id)

    @lru_cache(maxsize=1)
    def environment_module(self):
        """Load the unchanged one-hop environment without importing provider code."""
        def load(name, filename):
            relative = str(SOURCE / filename)
            self.checked(relative)
            spec = importlib.util.spec_from_file_location(name, self.root / relative)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        parent = load("canonical_bundle_parent", "parent_environment.py")
        prior = sys.modules.get("parent_environment")
        sys.modules["parent_environment"] = parent
        try:
            return load("canonical_bundle_environment", "environment.py")
        finally:
            if prior is None:
                sys.modules.pop("parent_environment", None)
            else:
                sys.modules["parent_environment"] = prior

    def episode(self, environment_id):
        row, data = self.load_environment(environment_id)
        return self.environment_module().Episode(row, data)

    def validate(self):
        for path in self.index["files"]:
            self.checked(path)
        manifest = json.loads(self.checked(self.index["original_manifest"]))
        plan = json.loads(self.checked(self.index["original_plan"]))
        if digest(self.checked(self.index["original_manifest"])) != plan["canonical_manifest_sha256"]:
            raise ValueError("Frozen plan/manifest mismatch")
        if (set(self.environment_ids) != set(manifest["environments"])
                or set(self.environment_ids) != set(plan["canonical_roster"])
                or set(self.prepared_ids) != set(plan["inputs"])
                or set(self.prepared_ids) != set(plan["canonical_included"])
                or len(self.environment_ids) != self.index["canonical_count"]
                or len(self.prepared_ids) != self.index["prepared_input_count"]
                or plan["assay_context_holds"]):
            raise ValueError("Canonical roster or eligibility mismatch")
        for eid in self.environment_ids:
            entry = self.index["environments"][eid]
            source = manifest["environments"][eid]
            expected = source.get("graph_sha256", source["original_graph_sha256"])
            if entry["original_pool_sha256"] != expected:
                raise ValueError(f"Manifest graph mismatch: {eid}")
            if eid not in self.prepared_ids:
                self.load_graph(eid)
                continue
            row, data = self.load_environment(eid)
            if digest(self.checked(entry["row"])) != plan["inputs"][eid]["input_sha256"]:
                raise ValueError(f"Frozen row mismatch: {eid}")
            context = row["public_context"]
            encoded = json.dumps(context, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode()
            if digest(encoded) != entry["public_context_sha256"]:
                raise ValueError(f"Frozen public context mismatch: {eid}")
            for record in entry["sequence_checksums"]:
                sequence = context
                for key in record["field"]:
                    sequence = sequence[key]
                if len(sequence) != record["length"] or digest(sequence.encode()) != record["sha256"]:
                    raise ValueError(f"Frozen protein sequence mismatch: {eid}")
            ids = {node["id"] for node in data["nodes"]}
            if (row["start_id"] not in ids or len(ids) != len(data["nodes"])
                    or row["budget_percent"] != 30
                    or row["total_budget"] != len(ids) * 30 // 100
                    or row["additional_budget"] != row["total_budget"] - 1):
                raise ValueError(f"Start or assay allowance mismatch: {eid}")
            for edge in data["edges"]:
                if edge["source"] not in ids or edge["target"] not in ids:
                    raise ValueError(f"Unknown graph endpoint: {eid}")
        return {"status": "PASS", "canonical_environments": len(self.environment_ids),
                "prepared_inputs": len(self.prepared_ids), "files_verified": len(self.index["files"]),
                "live_model_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Verify all packaged files, rows and graphs")
    parser.add_argument("--list", action="store_true", help="List roster IDs and sequence-run eligibility")
    args = parser.parse_args()
    bundle = Bundle()
    if args.validate:
        print(json.dumps(bundle.validate(), indent=2))
    elif args.list:
        for eid in bundle.environment_ids:
            entry = bundle.index["environments"][eid]
            print(eid, "prepared" if entry["approved_for_sequence_run"] else "excluded", entry["target"], sep="\t")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
