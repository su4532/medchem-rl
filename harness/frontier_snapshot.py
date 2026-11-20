"""Package explicit benchmark inputs, or rebase a frozen panel into a fresh run."""
from __future__ import annotations
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from benchmark import digest, save
from frontier_prepare import CRITERIA

PROJECT = Path(__file__).resolve().parents[1]


def package(root, archive):
    manifest = json.loads((root/"manifest.private.json").read_text())
    paths = {Path(p) for p in manifest["pins"]}
    for path, expected in manifest["pins"].items():
        if digest(path) != expected:
            raise ValueError("Changed frozen input: "+path)
    # Also preserve the entire screened candidate frame so panel selection can
    # be re-executed, including candidates that were excluded after screening.
    census_path = PROJECT/"research/2026-10-28-proposal/campaign_counts.json"
    census = json.loads(census_path.read_text())
    base = PROJECT/"bindingdb_campaigns"
    for row in census["environments"]:
        if not (row["nodes"] >= CRITERIA["min_nodes"] and row["diameter"] >= CRITERIA["min_diameter"]
                and row["exact_nodes"]/row["nodes"] >= CRITERIA["min_exact_fraction"]
                and row["saved_independent_audit_status"] == "passed"):
            continue
        report_path = base/"reports/pool_builds"/(row["pool_id"]+".json")
        report = json.loads(report_path.read_text())
        paths.update([base/row["file"],report_path,base/report["input_file"],
                      base/"audits/chemistry/full"/(row["environment_id"]+".validation.json")])
    paths.update((PROJECT/"harness").glob("*.py"))
    paths.update((PROJECT/"harness/tests").glob("*.py"))
    paths.update([PROJECT/"harness/FRONTIER100.txt",root/"manifest.private.json",root/"admission.json",
                  root/"panel_summary.json",root/"contexts.private.json",root/"requirements-frontier.txt"])
    for filename in ("benchmark.json", "benchmark.pre-transport-repair.json", "transport-amendment.json",
                     "transport-repair.json", "global-instructions.sha256.json", "panel_diagnostics.json",
                     "user_revision.json", "effective-transport.json", "PROTOCOL.txt"):
        if (root/filename).exists():
            paths.add(root/filename)
    if (root/'preflight').exists():
        paths.update(p for p in (root/'preflight').iterdir() if p.is_file())
    paths.update((root/"runtime").glob("*.json"));paths.add(root/"runtime/instructions.txt")
    # Dependencies used by context.py / transport setup; no user credentials.
    for relative in ("harness/task_contexts.private.json", "harness/reviewed_context_bindings.private.json",
                     "harness/codex-runtime/settings.json", "harness/codex-runtime/instructions.txt"):
        paths.add(PROJECT/relative)
    records=[]
    for path in sorted(paths):
        if not path.is_relative_to(PROJECT):
            raise ValueError("Unexpected external input: "+str(path))
        records.append({"file":str(path.relative_to(PROJECT)),"size":path.stat().st_size,"sha256":digest(path)})
    index_path=root/"snapshot-files.json"
    save(index_path,{"original_project_root":str(PROJECT),"files":records,"scope":"Frozen inputs and code, including all screened candidates. Results are stored separately."})
    archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,"w:gz") as tar:
        for path in sorted(paths):
            tar.add(path,arcname=str(path.relative_to(PROJECT)),recursive=False)
        tar.add(index_path,arcname=str(index_path.relative_to(PROJECT)),recursive=False)
    save(root/"snapshot-receipt.json",{"archive":str(archive),"sha256":digest(archive),
                                     "bytes":archive.stat().st_size,"input_files":len(records)})
    print(json.dumps({"archive":str(archive),"bytes":archive.stat().st_size,"files":len(records)}))


def rebase(root, destination):
    original=json.loads((root/"manifest.private.json").read_text())
    original_project=Path(next(iter(original["environments"].values()))["path"]).parents[2]
    old_prefix=str(original_project)
    def remap(value):
        if isinstance(value,str) and value.startswith(old_prefix+"/"):
            return str(PROJECT/value[len(old_prefix)+1:])
        if isinstance(value,list):return [remap(v) for v in value]
        if isinstance(value,dict):return {remap(k):remap(v) for k,v in value.items()}
        return value
    updated=remap(original)
    for path,expected in updated["pins"].items():
        if digest(path)!=expected:raise ValueError("Snapshot bytes differ: "+path)
    destination.mkdir(parents=True,exist_ok=False)
    save(destination/"manifest.private.json",updated)
    save(destination/"relocation.json",{"source_manifest_sha256":digest(root/"manifest.private.json"),
        "source_project":old_prefix,"destination_project":str(PROJECT),
        "scope":"Only absolute manifest paths rebased; all pinned file hashes unchanged."})
    print(str(destination/"manifest.private.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=["package","rebase"])
    p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();globals()[a.command](a.root.resolve(),a.output.resolve())
